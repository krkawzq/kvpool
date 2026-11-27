"""Worker-side ``OffloadingWorker`` on ``kvpool.TransferEngine``.

Loads and stores go through the engine's own threads and CUDA stream; every
transfer is ordered after the work already queued on vLLM's compute stream
(``after_stream``).

Replicated groups under tensor parallelism are split across the ranks:

- store: rank ``r`` writes only the slots of ``shard_range(n, ranks, r)``
  (the connector submits stores on every rank, see
  ``OffloadingSpec.shards_replicated_stores``);
- load: rank ``r`` stages its shard into a device gather area at submit; at
  the next ``get_finished`` or ``wait`` (which every rank reaches in the same
  order) the ranks agree on which segments staged, all-gather those in place
  over NVLink on a side stream and scatter them into the KV cache. A segment
  that failed to stage on any rank is loaded in full by every rank. Loads
  longer than the gather area are cut into segments.

Collectives therefore depend only on what every rank sees alike (the job
order and the specs), never on one rank's timing or local errors.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import numpy as np
import torch

import kvpool
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    DevicePointers,
    LoadStoreSpec,
    OffloadingWorker,
    TransferResult,
)

from kvpool_vllm.config import PoolGroup, Settings, gather_segment_slots
from kvpool_vllm.spec_types import KvPoolSlots

logger = logging.getLogger(__name__)

_STAGING_EXHAUSTED = 107


def build_layout(device: int, kv_caches: CanonicalKVCaches, groups: Sequence[PoolGroup]) -> tuple[kvpool.KvLayout, list[tuple[int, int]]]:
    """The engine layout of the pooled groups, and per group the (base, block
    stride) of its first tensor, which maps device pointers back to blocks.

    Group ``i`` of ``kv_caches.group_data_refs`` is ``groups[i]``. A group's
    tensors are its distinct referenced tensors in reference order; a slot
    section holds, per tensor, ``page_size_bytes`` of each of the slot's
    blocks.
    """
    if len(kv_caches.group_data_refs) != len(groups):
        raise ValueError(f"vLLM offloads {len(kv_caches.group_data_refs)} groups, the pool schema has {len(groups)}")
    layouts = []
    bases = []
    for g, refs in zip(groups, kv_caches.group_data_refs):
        seen: set[int] = set()
        tensors = []
        page_bytes = 0
        for ref in refs:
            if ref.tensor_idx in seen:
                continue
            seen.add(ref.tensor_idx)
            t = kv_caches.tensors[ref.tensor_idx].tensor
            stride = t.stride(0) * t.element_size()
            tensors.append(kvpool.TensorLayout(t.data_ptr(), t.shape[0], stride, ref.page_size_bytes, 0))
            page_bytes += ref.page_size_bytes
        first = kv_caches.tensors[refs[0].tensor_idx].tensor
        bases.append((first.data_ptr(), first.stride(0) * first.element_size()))
        section = g.blocks_per_slot * page_bytes
        if section != g.section_bytes:
            raise ValueError(
                f"group {g.group_id}: a slot section of this worker is {section} bytes, the schema says {g.section_bytes}"
            )
        layouts.append(
            kvpool.GroupLayout(g.group_id, g.blocks_per_slot, tensors, "replicated" if g.replicated else "per_rank", g.ranks)
        )
    return kvpool.KvLayout(device, layouts), bases


def group_blocks(ptrs: DevicePointers, bases: Sequence[tuple[int, int]]) -> Iterator[tuple[int, int, list[int]]]:
    """(group index, first logical block, GPU block ids) of each non-empty
    group of a transfer."""
    off = 0
    for gi, (count, nrefs, first) in enumerate(zip(ptrs.group_block_counts, ptrs.group_data_ref_counts, ptrs.block_indices)):
        if count == 0:
            continue
        base, stride = bases[gi]
        p = ptrs.ptrs[off : off + count].astype(np.int64)
        yield gi, first, ((p - base) // stride).tolist()
        off += count * nrefs


_FAILED = re.compile(r'^kvpool_transfer_jobs_failed_total\{(?:.*,)?kind="([a-z]+)"')


def transfer_counters(stats: dict[str, float]) -> dict[str, float]:
    """The engine's per-direction bytes, busy time, jobs and failed jobs
    (host to GPU: loads and stages; GPU to host: stores)."""
    out: dict[str, float] = {}
    for d in ("h2d", "d2h"):
        out[f"{d}_bytes"] = stats.get(f'kvpool_transfer_bytes_total{{dir="{d}"}}', 0.0)
        out[f"{d}_busy_us"] = stats.get(f'kvpool_transfer_busy_seconds_total{{dir="{d}"}}', 0.0) * 1e6
        out[f"{d}_jobs"] = stats.get(f'kvpool_transfer_jobs_total{{dir="{d}"}}', 0.0)
    kinds = {"load": "h2d", "stage": "h2d", "store": "d2h"}
    out["h2d_failures"] = out["d2h_failures"] = 0.0
    for k, v in stats.items():
        m = _FAILED.match(k)
        if m and m.group(1) in kinds:
            out[f"{kinds[m.group(1)]}_failures"] += v
    return out


@dataclass(eq=False)
class _Job:
    job_id: int
    started: float
    # Engine jobs not reported yet, and sharded segments not submitted yet.
    parts: set[int] = field(default_factory=set)
    segments: int = 0
    ok: bool = True
    bytes: int = 0
    elapsed_us: int = 0


@dataclass(eq=False)
class _Segment:
    job: _Job
    group: int
    epoch: int
    slots: list[int]
    blocks: list[int]
    expedited: bool
    staged: Any = None
    # Outcome of the staging job once reported (by poll or wait).
    stage_ok: bool | None = None


class KvPoolWorker(OffloadingWorker):
    def __init__(
        self,
        session: kvpool.CacheSession,
        layout: kvpool.KvLayout,
        bases: Sequence[tuple[int, int]],
        groups: Sequence[PoolGroup],
        settings: Settings,
        *,
        rank: int,
        world_size: int,
        device: torch.device,
        collective: Any = None,
    ):
        self._session = session
        self._layout = layout
        self._bases = list(bases)
        self._groups = list(groups)
        self._settings = settings
        self._rank = rank
        self._world = world_size
        self._device = device
        self._collective = collective if collective is not None and collective.world_size > 1 else None
        self._engine: kvpool.TransferEngine | None = None
        self._jobs: dict[int, _Job] = {}
        self._parts: dict[int, _Job] = {}
        # Sharded-load segments: staged (at most two), and waiting for room.
        self._pending: list[_Segment] = []
        self._deferred: list[_Segment] = []
        self._groups_by_id = {g.group_id: g for g in groups}
        self._stage_jobs: dict[int, _Segment] = {}
        self._retry: list[tuple[_Job, Callable[[], int]]] = []
        self._finished: list[TransferResult] = []
        self._side: Any = None
        self._segment_slots = {
            g.group_id: gather_segment_slots(settings, g.section_bytes, g.ranks) for g in groups if g.replicated
        }
        self._ensure_engine()

    # ---- engine and epochs -------------------------------------------------

    def _ensure_engine(self) -> kvpool.TransferEngine | None:
        if self._engine is None:
            pool = self._session.pool()
            if pool is None:
                return None
            s = self._settings
            self._engine = kvpool.TransferEngine(
                pool,
                self._layout,
                rank=self._rank,
                ranks=self._world,
                staging_mib=s.staging_mib,
                chunk_mib=s.chunk_mib,
                copy_threads=s.copy_threads,
                numa=s.numa,
                gpu_staging_mib=s.gpu_staging_mib,
                zero_copy=s.zero_copy,  # type: ignore[arg-type]
            )
            logger.info("kvpool: transfer engine of rank %d up on pool epoch %d", self._rank, self._engine.epoch)
        return self._engine

    def _ready(self, epoch: int) -> bool:
        eng = self._ensure_engine()
        if eng is None:
            return False
        if eng.epoch != epoch:
            pool = self._session.pool()
            if pool is not None and pool.epoch == epoch:
                eng.remap(pool)
                logger.info("kvpool: rank %d remapped to pool epoch %d", self._rank, epoch)
        return eng.epoch == epoch

    @property
    def engine(self) -> kvpool.TransferEngine | None:
        return self._engine

    def _compute_stream(self) -> Any:
        return torch.cuda.current_stream(self._device)

    def _side_stream(self) -> Any:
        """The stream sharded loads all-gather on, after the compute stream's
        work so far."""
        if self._side is None:
            self._side = torch.cuda.Stream(self._device)  # type: ignore[no-untyped-call]
        self._side.wait_stream(self._compute_stream())
        return self._side

    def _stream(self) -> int:
        return int(self._compute_stream().cuda_stream)

    # ---- jobs --------------------------------------------------------------

    def _new_job(self, job_id: int) -> _Job:
        job = _Job(job_id, time.monotonic())
        self._jobs[job_id] = job
        return job

    def _submit(self, job: _Job, call: Callable[[], int]) -> None:
        try:
            jid = call()
        except kvpool.KvpoolError as e:
            if getattr(e, "code", None) == _STAGING_EXHAUSTED:
                self._retry.append((job, call))
                return
            logger.warning("kvpool: transfer of job %d failed to submit: %s", job.job_id, e)
            job.ok = False
            return
        job.parts.add(jid)
        self._parts[jid] = job

    def _maybe_done(self, job: _Job) -> None:
        if job.parts or job.segments or any(j is job for j, _ in self._retry):
            return
        if self._jobs.pop(job.job_id, None) is None:
            return
        self._finished.append(
            TransferResult(job_id=job.job_id, success=job.ok, transfer_size=job.bytes, transfer_time=job.elapsed_us / 1e6 if job.ok else None)
        )

    def _on_result(self, r: kvpool.JobResult) -> None:
        seg = self._stage_jobs.pop(r.job, None)
        if seg is not None:
            seg.stage_ok = r.ok
            return
        job = self._parts.pop(r.job, None)
        if job is None:
            return
        job.parts.discard(r.job)
        if r.ok:
            job.bytes += r.bytes
            job.elapsed_us = max(job.elapsed_us, r.elapsed_us)
        else:
            job.ok = False
            logger.warning("kvpool: transfer of job %d failed: %s", job.job_id, r.error)
        self._maybe_done(job)

    def _fail(self, job: _Job) -> None:
        job.ok = False
        self._maybe_done(job)

    def _groups_of(self, ptrs: DevicePointers, slots: KvPoolSlots) -> Iterator[tuple[PoolGroup, list[int], list[int]]] | None:
        out = []
        for gi, first, blocks in group_blocks(ptrs, self._bases):
            g = self._groups[gi]
            group_slots = list(slots.slots.get(g.group_id, ()))
            if first % g.blocks_per_slot or len(blocks) != len(group_slots) * g.blocks_per_slot:
                logger.warning(
                    "kvpool: group %d transfer of %d blocks from block %d does not cover %d whole slots",
                    g.group_id,
                    len(blocks),
                    first,
                    len(group_slots),
                )
                return None
            out.append((g, group_slots, blocks))
        return iter(out)

    # ---- OffloadingWorker --------------------------------------------------

    def submit_load(self, job_id: int, src_spec: LoadStoreSpec, device_ptrs: DevicePointers, expedited: bool = False) -> bool:
        job = self._new_job(job_id)
        if not isinstance(src_spec, KvPoolSlots) or not src_spec.valid:
            self._fail(job)
            return True
        groups = self._groups_of(device_ptrs, src_spec)
        if groups is None:
            self._fail(job)
            return True
        ready = self._ready(src_spec.epoch)
        stream = self._stream()
        for g, slots, blocks in groups:
            if not slots:
                continue
            if g.replicated and self._collective is not None and self._settings.sharded_loads:
                self._stage(job, g, src_spec.epoch, slots, blocks, expedited)
            elif not ready:
                job.ok = False
            else:
                eng = self._engine
                assert eng is not None
                self._submit(job, partial(eng.load, g.group_id, src_spec.epoch, slots, blocks, after_stream=stream, expedited=expedited))
        if expedited:
            self._advance()
        self._maybe_done(job)
        return True

    def submit_store(self, job_id: int, device_ptrs: DevicePointers, dst_spec: LoadStoreSpec) -> bool:
        job = self._new_job(job_id)
        if not isinstance(dst_spec, KvPoolSlots) or not dst_spec.valid:
            self._fail(job)
            return True
        groups = self._groups_of(device_ptrs, dst_spec)
        if groups is None or not self._ready(dst_spec.epoch):
            self._fail(job)
            return True
        eng = self._engine
        assert eng is not None
        stream = self._stream()
        for g, slots, blocks in groups:
            if g.replicated and self._world > 1 and self._settings.sharded_stores:
                a, b = kvpool.shard_range(len(slots), self._world, self._rank)
                slots, blocks = slots[a:b], blocks[a * g.blocks_per_slot : b * g.blocks_per_slot]
            if slots:
                self._submit(job, partial(eng.store, g.group_id, dst_spec.epoch, blocks, slots, after_stream=stream))
        self._maybe_done(job)
        return True

    def get_finished(self) -> list[TransferResult]:
        self._advance()
        self._retry_now()
        if self._engine is not None:
            for r in self._engine.poll():
                self._on_result(r)
        out, self._finished = self._finished, []
        return out

    def wait(self, job_ids: set[int]) -> None:
        self._advance(force=True)
        while True:
            self._retry_now()
            jobs = [self._jobs[j] for j in job_ids if j in self._jobs]
            if not jobs or self._engine is None:
                return
            parts = [p for job in jobs for p in job.parts]
            if not parts:
                # Only retries are left: wait for any transfer to free staging.
                parts = list(self._parts)
                if not parts:
                    for job in jobs:
                        self._retry = [(j, c) for j, c in self._retry if j is not job]
                        self._fail(job)
                    return
            for r in self._engine.wait(parts):
                self._on_result(r)

    def get_backend_stats(self) -> dict[str, float] | None:
        """Cumulative transfer counters of this rank's engine, for the
        scheduler's load reports (the router calibrates on them)."""
        if self._engine is None:
            return None
        return transfer_counters(self._engine.stats())

    def shutdown(self) -> None:
        if self._engine is not None:
            self._engine.shutdown()
        self._session.close()

    # ---- retries -----------------------------------------------------------

    def _retry_now(self) -> None:
        if not self._retry:
            return
        retry, self._retry = self._retry, []
        for job, call in retry:
            self._submit(job, call)
            self._maybe_done(job)

    # ---- sharded loads -----------------------------------------------------

    def _stage(self, job: _Job, g: PoolGroup, epoch: int, slots: list[int], blocks: list[int], expedited: bool) -> None:
        seg = self._segment_slots.get(g.group_id, 0) or len(slots)
        bps = g.blocks_per_slot
        for k in range(0, len(slots), seg):
            self._deferred.append(_Segment(job, g.group_id, epoch, slots[k : k + seg], blocks[k * bps : (k + seg) * bps], expedited))
            job.segments += 1
        self._stage_some()

    def _stage_some(self) -> None:
        """Stages deferred segments while fewer than two are staged; the
        segment size lets two gather areas fit the device staging."""
        while self._deferred and len(self._pending) < 2:
            s = self._deferred.pop(0)
            g = self._groups_by_id[s.group]
            if self._ready(s.epoch) and self._engine is not None:
                a, b = kvpool.shard_range(len(s.slots), g.ranks, self._rank)
                try:
                    s.staged = self._engine.stage(s.group, s.epoch, s.slots[a:b], len(s.slots), expedited=s.expedited)
                    self._stage_jobs[s.staged.job] = s
                except kvpool.KvpoolError as e:
                    if getattr(e, "code", None) != _STAGING_EXHAUSTED:
                        logger.warning("kvpool: staging for job %d failed: %s", s.job.job_id, e)
            self._pending.append(s)

    def _advance(self, force: bool = False) -> None:
        """Completes the staged segments, then stages the next ones.

        Every rank calls this at the same points with the same segments, so
        the collectives line up. A long load moves two segments per call; when
        a segment of an expedited load is queued, this runs until the queue is
        empty."""
        while self._pending:
            submitted = self._gather_and_scatter()
            if not self._deferred:
                return
            # The next gather areas are free once these scatters are done.
            if self._engine is not None and submitted:
                for r in self._engine.wait(submitted):
                    self._on_result(r)
            self._stage_some()
            if not force and not any(s.expedited for s in (*self._pending, *self._deferred)):
                return

    def _gather_and_scatter(self) -> list[int]:
        segs, self._pending = self._pending, []
        assert self._collective is not None
        eng = self._engine
        oks = []
        for s in segs:
            if s.staged is not None and eng is not None and s.stage_ok is None:
                for r in eng.wait([s.staged.job]):
                    self._on_result(r)
            self._stage_jobs.pop(s.staged.job if s.staged is not None else -1, None)
            oks.append(bool(s.stage_ok))
        agreed = self._collective.agree(oks)
        side = self._side_stream()
        compute_stream = self._stream()
        submitted: list[int] = []
        for s, ok in zip(segs, agreed):
            s.job.segments -= 1
            before = set(s.job.parts)
            if eng is None:
                s.job.ok = False
            elif ok:
                self._collective.all_gather(s.staged, int(side.cuda_stream))
                st = s.staged
                self._submit(
                    s.job,
                    partial(
                        eng.scatter,
                        s.group,
                        st.gather_ptr,
                        st.gather_bytes,
                        len(s.slots),
                        s.blocks,
                        after_stream=int(side.cuda_stream),
                        release=st.id,
                        expedited=s.expedited,
                    ),
                )
            else:
                if s.staged is not None:
                    eng.release_staging(s.staged.id)
                self._submit(s.job, partial(eng.load, s.group, s.epoch, s.slots, s.blocks, after_stream=compute_stream, expedited=s.expedited))
            submitted.extend(s.job.parts - before)
            self._maybe_done(s.job)
        return submitted
