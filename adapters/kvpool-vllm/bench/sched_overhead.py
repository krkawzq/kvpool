"""Scheduler-side cost of ``KvPoolManager`` for one long prompt.

Replays the manager calls vLLM's OffloadingConnector makes for a request
whose whole prefix is in the pool (``lookup_prefix`` and
``get_load_sources`` once per request, or with ``--per-key`` one ``lookup``
and ``get_load_source`` per block as without the batch hooks), against a
daemon (the SDK's fake daemon by default), and prints the time spent in
each hook:

    KVPOOL_FAKE_SERVER=.../examples/fake_server python bench/sched_overhead.py --tokens 262144

Needs vLLM's sources on ``PYTHONPATH``. ``--socket`` uses a running daemon
whose schema is the DeepSeek-V4.1 one of the tests (group 8, 64 tokens).
"""

from __future__ import annotations

import argparse
from array import array
import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import kvpool
from vllm.distributed.kv_events import BlockStored
from vllm.v1.kv_offload.base import OffloadKey, ReqContext, ScheduleEndContext, make_offload_key

from kvpool_vllm.config import PoolGroup, Settings
from kvpool_vllm.manager import KvPoolManager

GROUP = 8
BLOCK_TOKENS = 64
SLOT_BYTES = 116_928


class Request(SimpleNamespace):
    @property
    def num_tokens(self) -> int:
        return len(self.all_token_ids)


class Ctx(ReqContext):
    def __init__(self, req_id: str, request: Any) -> None:
        super().__init__(req_id=req_id)
        self._request = request

    @property
    def request(self) -> Any:
        return self._request


def schema() -> kvpool.Schema:
    group = kvpool.GroupSpec(GROUP, "full", SLOT_BYTES, "replicated", 4, cacheable=True)
    return kvpool.Schema("dsv41-flash-tp4", 0xD5F41A64, BLOCK_TOKENS, 192, [group])


def start_fake(sch: kvpool.Schema, nslots: int, tmp: Path) -> tuple[subprocess.Popen[str], str]:
    binary = os.environ.get("KVPOOL_FAKE_SERVER", "")
    if not binary:
        sys.exit("set KVPOOL_FAKE_SERVER to the fake_server binary, or pass --socket")
    schema_file = tmp / "schema.json"
    schema_file.write_text(sch.to_json())
    proc = subprocess.Popen([binary, "daemon", str(tmp / "d.sock"), str(schema_file), str(nslots)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert proc.stdout is not None
    line = proc.stdout.readline().strip()
    assert line.startswith("ready "), line
    return proc, line.split(" ", 1)[1]


def fake_cmd(proc: subprocess.Popen[str], line: str) -> str:
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(line + "\n")
    proc.stdin.flush()
    return proc.stdout.readline().strip()


def timed(out: dict[str, float], name: str, fn: Callable[[], Any]) -> Any:
    t = time.perf_counter()
    r = fn()
    out[name] = out.get(name, 0.0) + (time.perf_counter() - t) * 1e3
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=262_144)
    ap.add_argument("--socket", help="a running daemon instead of the fake one")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--per-key", action="store_true", help="per-block hooks instead of the batch ones")
    args = ap.parse_args()
    blocks = args.tokens // BLOCK_TOKENS
    sch = schema()
    tmp = Path(tempfile.mkdtemp(prefix="kvsched-"))
    proc = None
    endpoint = args.socket
    if endpoint is None:
        proc, endpoint = start_fake(sch, (args.rounds + 1) * blocks + 16, tmp)
    settings = Settings(socket=endpoint, deadline_ms=1000.0)
    session = kvpool.CacheSession.connect(endpoint, sch, "scheduler", default_deadline_ms=1000.0)
    groups = [PoolGroup(GROUP, BLOCK_TOKENS, 1, True, 4, SLOT_BYTES)]
    m = KvPoolManager(session, groups, settings, replica="bench/r0")
    rounds = []
    for rnd in range(args.rounds):
        toks = [(t * 7919 + rnd * 104729) % 100_000 for t in range(blocks * BLOCK_TOKENS)]
        keys = sch.keys(GROUP, toks)
        if proc is not None:
            fake_cmd(proc, "put " + keys.hex())
        # vLLM keeps a request's token ids in an int32 array.
        req = Request(all_token_ids=toks, prefill_token_ids=array("i", toks), cache_salt=None, lora_request=None, mm_features=None, prompt_embeds=None)
        ctx = Ctx(f"r{rnd}", req)
        okeys: list[OffloadKey] = []
        for i in range(blocks):
            k = make_offload_key(f"r{rnd}:{i}".encode(), GROUP)
            ctx.set_offload_key_position(k, (i + 1) * BLOCK_TOKENS)
            okeys.append(k)
        out: dict[str, float] = {}
        timed(out, "on_new_request", lambda: m.on_new_request(ctx))
        # Step 1: the first lookup asks the daemon; the scheduler then scans
        # every block.
        if args.per_key:
            first = timed(out, "lookup (asks)", lambda: m.lookup(okeys[0], ctx))
            hits = [first, *timed(out, "lookup", lambda: [m.lookup(k, ctx) for k in okeys[1:]])]
        else:
            hits = list(timed(out, "lookup_prefix (asks)", lambda: m.lookup_prefix(okeys, ctx)))
        assert len(hits) == blocks and all(h.name == "HIT" for h in hits), {h.name for h in hits}
        timed(out, "on_schedule_end", lambda: m.on_schedule_end(ScheduleEndContext((), (), None)))
        # Step 2: scheduled; looked up again, loaded.
        if args.per_key:
            timed(out, "lookup", lambda: [m.lookup(k, ctx) for k in okeys])
        else:
            timed(out, "lookup_prefix", lambda: m.lookup_prefix(okeys, ctx))
        spec = timed(out, "prepare_load", lambda: m.prepare_load(okeys, ctx))
        assert spec.valid and len(spec.slots[GROUP]) == blocks
        if args.per_key:
            timed(out, "get_load_source", lambda: [m.get_load_source(k, ctx) for k in okeys])
        else:
            timed(out, "get_load_sources", lambda: m.get_load_sources(okeys, ctx))
        timed(out, "on_schedule_end", lambda: m.on_schedule_end(ScheduleEndContext((ctx.req_id,), (), None)))
        invalid = timed(out, "complete_load", lambda: m.complete_load(okeys, ctx))
        assert not invalid
        # The block hashes behind the offload keys: the loaded blocks enter the GPU cache.
        hashes = [f"r{rnd}:{i}".encode() for i in range(blocks)]
        ev = BlockStored(
            block_hashes=hashes, parent_block_hash=None, token_ids=toks, block_size=BLOCK_TOKENS, lora_id=None, medium="GPU", lora_name=None, group_idx=GROUP
        )
        timed(out, "on_gpu_kv_events", lambda: m.on_gpu_kv_events([ev]))
        timed(out, "on_request_finished", lambda: m.on_request_finished(ctx))
        timed(out, "on_schedule_end", lambda: m.on_schedule_end(ScheduleEndContext((), (), None)))
        out["total"] = sum(v for k, v in out.items() if k != "total")
        rounds.append(out)
    best = {k: min(r[k] for r in rounds) for k in rounds[0]}
    if args.json:
        print(json.dumps({"tokens": args.tokens, "blocks": blocks, "per_key": args.per_key, "rounds": rounds, "best": best}))
    else:
        print(f"{args.tokens} tokens = {blocks} blocks; best of {args.rounds} rounds (ms):")
        for k, v in best.items():
            print(f"  {k:20s} {v:8.2f}")
    session.close()
    if proc is not None:
        assert proc.stdin is not None
        proc.stdin.close()
        proc.wait(5)


if __name__ == "__main__":
    main()
