"""TP sharded store/load through KvPoolWorker on real GPUs and a real daemon.

Emulates DeepSeek-V4.1-Flash's pooled group 8: one packed 116,928-byte page
per 64-token block, replicated over the TP ranks. Every rank fills the same
source blocks; a sharded store writes 1/ranks of the slots per rank; rank 0
checks every host slot byte for byte; sharded loads (stage, NVLink
all-gather, scatter) and full per-rank loads then fill fresh blocks on every
rank, which are compared with the source and timed.

The all-gather runs on the compute stream through vLLM's PyNccl
communicator, as in vLLM. The ``*_tp_traffic`` modes run engine steps in
lockstep: each step enqueues model-like TP all-reduces on the compute stream
(PyNccl), then calls ``get_finished``, which gathers there; ``_torch`` gathers
through the torch NCCL group instead, a second communicator on the same
stream. ``--compute-stream side`` makes a non-default stream current, as
vLLM's model runner may.

    python tp_shard_check.py --socket /tmp/kv.sock --schema schema.json \
        --daemon "kvpool-node --socket /tmp/kv.sock --schema schema.json ..." \
        --ranks 4 --slots 4096 16384 --iters 5 --restart 1024

With ``--restart N`` the daemon is restarted after the runs; the same
workers must reconnect, remap to the new pool epoch and pass an N-slot run,
and a load naming the old epoch must fail.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shlex
import signal
import statistics
import subprocess
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import kvpool
from kvpool_vllm.collective import TpCollective
from kvpool_vllm.config import PoolGroup, Settings
from kvpool_vllm.spec_types import KvPoolSlots
from kvpool_vllm.worker import KvPoolWorker, build_layout
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.v1.kv_offload.base import CanonicalKVCacheRef, CanonicalKVCaches, CanonicalKVCacheTensor, GPULoadStoreSpec
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

GROUP = 8
PAGE = 116_928
BLOCK_TOKENS = 64


def pattern(blocks: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Deterministic page contents of source blocks (identical on every rank)."""
    i = blocks.to(device=device, dtype=torch.int64)[:, None]
    j = torch.arange(PAGE, device=device, dtype=torch.int64)[None, :]
    return ((i * 1_000_003 + j * 2_654_435_761 + (i * j) % 97) % 251).to(torch.uint8)


def wait_job(worker: KvPoolWorker, job: int, timeout: float = 120.0) -> Any:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        for r in worker.get_finished():
            if r.job_id == job:
                return r
        time.sleep(0.0002)
    raise TimeoutError(f"job {job}")


def step_until(worker: KvPoolWorker, job: int, model: PyNcclCommunicator, buf: torch.Tensor, per_step: int, cpu_group: Any) -> Any:
    """Engine steps on every rank alike: ``per_step`` TP all-reduces on the
    compute stream, then the connector's ``get_finished``; until the job has
    finished on every rank."""
    result = None
    while True:
        stream = torch.cuda.current_stream()
        for _ in range(per_step):
            model.all_reduce(buf, stream=stream)
        for r in worker.get_finished():
            if r.job_id == job:
                result = r
        flag = torch.tensor([1 if result is not None else 0], dtype=torch.uint8)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=cpu_group)
        if flag.item() == 1:
            return result


def start_daemon(args: argparse.Namespace) -> None:
    proc = subprocess.Popen(shlex.split(args.daemon), stdout=open(args.daemon_log, "a"), stderr=subprocess.STDOUT)
    with open(args.pidfile, "w") as f:
        f.write(str(proc.pid))
    end = time.monotonic() + 30
    while not os.path.exists(args.socket) and time.monotonic() < end:
        time.sleep(0.05)


def stop_daemon(args: argparse.Namespace) -> None:
    try:
        with open(args.pidfile) as f:
            pid = int(f.read())
    except (OSError, ValueError):
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    for _ in range(400):
        try:
            with open(f"/proc/{pid}/stat") as f:
                if f.read().split(") ", 1)[1].startswith("Z"):
                    break
        except OSError:
            break
        time.sleep(0.05)
    try:
        os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        pass


def wait_epoch(session: kvpool.CacheSession, old: int, timeout: float = 60.0) -> int:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        pool = session.pool() if session.state == "connected" else None
        epoch = session.epoch
        if session.state == "connected" and epoch is not None and epoch != old and (pool is None or pool.epoch == epoch):
            return epoch
        time.sleep(0.01)
    raise TimeoutError("session did not reach a new epoch")


def run(rank: int, args: argparse.Namespace) -> None:
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(args.port))
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", rank=rank, world_size=args.ranks, device_id=device)
    cpu_group = dist.new_group(backend="gloo")
    model = PyNcclCommunicator(dist.new_group(backend="gloo"), device)
    assert not model.disabled, "PyNccl is not available"
    if args.compute_stream == "side":
        torch.cuda.set_stream(torch.cuda.Stream(device))  # type: ignore[no-untyped-call]
    traffic = torch.ones(args.traffic_mib << 18, dtype=torch.float32, device=device)
    ranks = args.ranks
    with open(args.schema) as f:
        schema = kvpool.Schema.from_json(f.read())
    max_slots = max(args.slots)
    num_blocks = 2 * max_slots + 8
    kv = torch.zeros((num_blocks, PAGE), dtype=torch.uint8, device=device)
    caches = CanonicalKVCaches([CanonicalKVCacheTensor(kv, PAGE)], [[CanonicalKVCacheRef(0, PAGE)]])
    group = PoolGroup(GROUP, BLOCK_TOKENS, 1, True, ranks, PAGE)
    layout, bases = build_layout(rank, caches, [group])
    extra = {"kvpool_socket": args.socket, "kvpool_fingerprint": hex(schema.fingerprint), "kvpool_gpu_staging_mib": args.gpu_staging_mib}
    sharded = Settings.from_extra(extra)
    full = Settings.from_extra({**extra, "kvpool_sharded_loads": False, "kvpool_sharded_stores": False})
    collective = TpCollective(rank, ranks, dist.group.WORLD, cpu_group, device, model)
    collective_torch = TpCollective(rank, ranks, dist.group.WORLD, cpu_group, device)

    def worker(settings: Settings, hook: Any) -> KvPoolWorker:
        session = kvpool.CacheSession.connect(args.socket, schema, "worker", client_name=f"tp-check/{rank}", connect_timeout_ms=30_000.0)
        assert session.pool() is not None, f"worker session is {session.state} without a pool"
        return KvPoolWorker(session, layout, bases, [group], settings, rank=rank, world_size=ranks, device=device, collective=hook)

    w_sharded = worker(sharded, collective)
    w_torch = worker(sharded, collective_torch)
    w_full = worker(full, None)
    sched = kvpool.CacheSession.connect(args.socket, schema, "scheduler", client_name="tp-check/sched", default_deadline_ms=5000.0) if rank == 0 else None
    report: dict[str, Any] = {"ranks": ranks, "page_bytes": PAGE, "runs": []}
    job = 0
    plan = [(n, False) for n in args.slots] + ([(args.restart, True)] if args.restart else [])
    old: tuple[int, list[int]] | None = None
    for n, restart in plan:
        if restart:
            old_epoch = w_sharded._session.epoch
            dist.barrier(group=cpu_group)
            if rank == 0:
                stop_daemon(args)
                start_daemon(args)
            dist.barrier(group=cpu_group)
            new_epoch = wait_epoch(w_sharded._session, old_epoch)
            wait_epoch(w_full._session, old_epoch)
            wait_epoch(w_torch._session, old_epoch)
            if sched is not None:
                wait_epoch(sched, old_epoch)
            if rank == 0:
                report["restart"] = {"old_epoch": old_epoch, "new_epoch": new_epoch}
        src = torch.arange(n, dtype=torch.int64)
        dst = torch.arange(max_slots, max_slots + n, dtype=torch.int64)
        for k in range(0, n, 256):
            kv[src[k : k + 256].to(device)] = pattern(src[k : k + 256], device)
        torch.cuda.synchronize()
        toks = np.random.default_rng(n).integers(0, 100_000, size=n * BLOCK_TOKENS).tolist()
        payload: list[Any] = [None]
        if rank == 0:
            assert sched is not None
            keys = schema.keys(GROUP, toks)
            parents = (bytes(16) + keys)[: len(keys)]
            res = sched.reserve(GROUP, keys, parents, 60_000)
            assert res.status == "ok" and all(s is not None for s in res.slots), res.status
            payload = [(res.epoch, list(res.slots), keys)]
        dist.broadcast_object_list(payload, src=0, group=cpu_group)
        epoch, slots, keys = payload[0]
        spec = KvPoolSlots(epoch, {GROUP: slots})

        # Sharded store: each rank writes its share of the slots.
        dist.barrier(group=cpu_group)
        t0 = time.perf_counter()
        job += 1
        w_sharded.submit_store(job, resolve_device_pointers(GPULoadStoreSpec(src.tolist(), [n], [0]), caches), spec)
        r = wait_job(w_sharded, job)
        t_store = time.perf_counter() - t0
        assert r.success, "store failed"
        dist.barrier(group=cpu_group)
        t_store_all = time.perf_counter() - t0
        run_report: dict[str, Any] = {"slots": n, "tokens": n * BLOCK_TOKENS, "bytes": n * PAGE}
        if rank == 0:
            assert sched is not None
            sched.commit(res)
            sched.flush()
            pool = w_sharded._session.pool()
            assert pool is not None
            bad = 0
            for k in range(0, n, 256):
                exp = pattern(src[k : k + 256], device).cpu().numpy()
                for i, s in enumerate(slots[k : k + 256]):
                    got = np.frombuffer(ctypes.string_at(pool.slot_addr(GROUP, s), PAGE), dtype=np.uint8)
                    bad += not np.array_equal(got, exp[i])
            run_report["store_bad_slots"] = bad
            run_report["store_s"] = t_store_all
            run_report["store_gbps_all_ranks"] = n * PAGE / t_store_all / 1e9
            assert bad == 0, f"{bad} host slots differ"
            lease = sched.acquire(GROUP, keys, 120_000)
            assert lease.ready == n, (lease.status, lease.ready)
            payload = [list(lease.slots)]
        else:
            payload = [None]
        dist.broadcast_object_list(payload, src=0, group=cpu_group)
        lslots = payload[0]
        assert lslots == slots
        load_spec = KvPoolSlots(epoch, {GROUP: lslots})
        dst_ptrs = resolve_device_pointers(GPULoadStoreSpec(dst.tolist(), [n], [0]), caches)

        modes = (
            ("sharded", w_sharded, False, False),
            ("sharded_expedited", w_sharded, True, False),
            ("sharded_tp_traffic", w_sharded, False, True),
            ("sharded_tp_traffic_torch", w_torch, False, True),
            ("full", w_full, False, False),
        )
        for mode, w, expedited, lockstep in modes:
            times = []
            for _ in range(args.iters):
                kv[dst.to(device)] = 0
                torch.cuda.synchronize()
                dist.barrier(group=cpu_group)
                job += 1
                t0 = time.perf_counter()
                w.submit_load(job, load_spec, dst_ptrs, expedited=expedited)
                if expedited:
                    w.wait({job})
                if lockstep:
                    r = step_until(w, job, model, traffic, args.traffic_per_step, cpu_group)
                else:
                    r = wait_job(w, job)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
                assert r.success, f"{mode} load failed"
                ok = all(
                    torch.equal(kv[max_slots + k : max_slots + min(k + 1024, n)], kv[k : min(k + 1024, n)]) for k in range(0, n, 1024)
                )
                flag = torch.tensor([1 if ok else 0], dtype=torch.uint8)
                dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=cpu_group)
                assert flag.item() == 1, f"{mode} load: GPU blocks differ on some rank"
            t = torch.tensor([max(times[1:] or times), statistics.median(times)], dtype=torch.float64)
            dist.all_reduce(t, op=dist.ReduceOp.MAX, group=cpu_group)
            run_report[mode] = {
                "median_s": t[1].item(),
                "gbps_per_gpu": n * PAGE / t[1].item() / 1e9,
                "ms_per_ktok": t[1].item() * 1e3 / (n * BLOCK_TOKENS / 1000),
            }
        if restart:
            assert old is not None
            job += 1
            w_sharded.submit_load(job, KvPoolSlots(old[0], {GROUP: old[1][:n]}), dst_ptrs, expedited=True)
            w_sharded.wait({job})
            stale = wait_job(w_sharded, job)
            assert not stale.success, "a load of the old epoch must fail"
            if rank == 0:
                report["restart"]["remapped_engine_epoch"] = w_sharded.engine.epoch
                report["restart"]["old_epoch_load_refused"] = True
        old = (epoch, lslots)
        if rank == 0:
            assert sched is not None
            sched.release(lease)
            sched.flush()
            run_report["segment_slots"] = w_sharded._segment_slots[GROUP]
            report["runs"].append(run_report)
            print(json.dumps(run_report), flush=True)
        dist.barrier(group=cpu_group)
    if rank == 0:
        report["engine_stats_rank0"] = {k: v for k, v in w_sharded.engine.stats().items() if "bytes" in k or "jobs" in k}
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)
    w_sharded.shutdown()
    w_torch.shutdown()
    w_full.shutdown()
    if sched is not None:
        sched.close()
    dist.destroy_process_group()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True)
    ap.add_argument("--schema", required=True)
    ap.add_argument("--ranks", type=int, default=4)
    ap.add_argument("--slots", type=int, nargs="+", default=[4096])
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--gpu-staging-mib", type=int, default=512)
    ap.add_argument("--port", type=int, default=29533)
    ap.add_argument("--out", default="tp_shard_check.json")
    ap.add_argument("--daemon", required=True, help="daemon command line")
    ap.add_argument("--daemon-log", default="node.log")
    ap.add_argument("--pidfile", default="node.pid")
    ap.add_argument("--restart", type=int, default=0)
    ap.add_argument("--compute-stream", choices=("default", "side"), default="default")
    ap.add_argument("--traffic-mib", type=int, default=16, help="size of each emulated TP all-reduce")
    ap.add_argument("--traffic-per-step", type=int, default=4)
    args = ap.parse_args()
    start_daemon(args)
    try:
        mp.spawn(run, args=(args,), nprocs=args.ranks, join=True)
    finally:
        stop_daemon(args)


if __name__ == "__main__":
    main()
