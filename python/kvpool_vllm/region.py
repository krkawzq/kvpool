"""Worker-side view of the daemon's host pool.

The CPU offloading worker addresses chunk `c` of a worker's slot at
`base + c * row_stride + rank * cpu_page_size`. Mapping the daemon's pool
with `row_stride = slot_bytes` makes vLLM chunk ids equal daemon slot ids, and
block data starts at offset 0 of every slot, as the daemon's header layout
promises. The last `header_bytes` of each slot belong to the daemon; the views
never reach them because `data_len + header_bytes <= slot_bytes`.

The pool arrives as several memfd segments (the daemon allocates them in
parallel); they are mapped back to back over one reserved range, so the
region is a single contiguous buffer like vLLM's own multi-file region.
"""

from __future__ import annotations

import ctypes
import fcntl
import mmap
import os
import time
from contextlib import contextmanager

import torch

from vllm.logger import init_logger
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion

_MAP_FIXED = 0x10
logger = init_logger(__name__)


def _libc_mmap():
    fn = ctypes.CDLL(None, use_errno=True).mmap
    fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    fn.restype = ctypes.c_void_p
    return fn


class KvPoolRegion(SharedOffloadRegion):
    """A `SharedOffloadRegion` backed by the daemon's memfds instead of
    /dev/shm files. It reuses the parent's worker views, pinning ranges and
    cleanup; each worker process maps (and host-registers) its own copy."""

    def __init__(
        self,
        fds: list[int],
        num_chunks: int,
        slot_bytes: int,
        segment_slots: int,
        cpu_page_size: int,
        rank: int,
    ) -> None:
        """Takes ownership of `fds`: they are closed once mapped, or on error."""
        self._registration_fd: int | None = None
        try:
            self._init(fds, num_chunks, slot_bytes, segment_slots, cpu_page_size, rank)
            # SCM_RIGHTS duplicates share an open file description. Reopen the
            # memfd so flock actually excludes the other worker processes.
            self._registration_fd = os.open(f"/proc/self/fd/{fds[0]}", os.O_RDONLY | os.O_CLOEXEC)
        except BaseException:
            if getattr(self, "_base", None) is not None:
                self.cleanup()
            raise
        finally:
            for fd in fds:
                os.close(fd)
        # The mappings keep the segments alive; the parent's cleanup has no fd to close.
        self.fd = None

    @contextmanager
    def registration_guard(self, timeout_s: float = 1800.0):
        """Serialize CUDA registration of this pool across local processes."""
        fd = self._registration_fd
        if fd is None:
            raise RuntimeError("kvpool region has been released")
        started = time.monotonic()
        deadline = started + timeout_s
        next_log = started
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                now = time.monotonic()
                if now >= deadline:
                    raise TimeoutError(f"kvpool: timed out after {timeout_s:g}s waiting to register the host pool")
                if now >= next_log:
                    logger.info("kvpool: waiting for host registration, pid=%d pool=%.2f GiB waited=%.1fs", os.getpid(), self.total_size_bytes / 2**30, now - started)
                    next_log = now + 30.0
                time.sleep(min(0.1, deadline - now))
        try:
            logger.info("kvpool: acquired host registration lock, pid=%d waited=%.1fs", os.getpid(), time.monotonic() - started)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)

    def cleanup(self) -> None:
        try:
            super().cleanup()
        finally:
            if self._registration_fd is not None:
                os.close(self._registration_fd)
                self._registration_fd = None

    def _init(self, fds, num_chunks, slot_bytes, segment_slots, cpu_page_size, rank) -> None:
        self.page_size = mmap.PAGESIZE
        if slot_bytes % self.page_size or segment_slots <= 0:
            raise ValueError(f"unusable kvpool geometry: slot_bytes={slot_bytes}, segment_slots={segment_slots}")
        self.num_chunks = num_chunks
        self._row_stride = slot_bytes
        self.total_size_bytes = num_chunks * slot_bytes
        self.cpu_page_size = cpu_page_size
        self.mmap_path = "memfd:kvpool-host"
        self._segments = [
            (f"{self.mmap_path}/{i}", first * slot_bytes, min(segment_slots, num_chunks - first) * slot_bytes)
            for i, first in enumerate(range(0, num_chunks, segment_slots))
        ]
        if len(self._segments) != len(fds):
            raise ValueError(f"kvpool sent {len(fds)} pool segments, its geometry needs {len(self._segments)}")
        for fd, (_, _, length) in zip(fds, self._segments):
            if os.fstat(fd).st_size < length:
                raise ValueError(f"kvpool pool segment is {os.fstat(fd).st_size} bytes, expected {length}")
        self._creator = False
        self.rank = rank
        self._worker_offset = rank * cpu_page_size
        self._worker_area_end = (rank + 1) * cpu_page_size
        self.fd = None
        # Reserve the whole range, then put each segment in its place.
        self.mmap_obj: mmap.mmap | None = mmap.mmap(
            -1, self.total_size_bytes, flags=mmap.MAP_PRIVATE, prot=mmap.PROT_READ | mmap.PROT_WRITE
        )
        try:
            base = ctypes.addressof(ctypes.c_char.from_buffer(self.mmap_obj))
            libc_mmap = _libc_mmap()
            for fd, (path, offset, length) in zip(fds, self._segments):
                address = libc_mmap(
                    base + offset, length, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED | _MAP_FIXED, fd, 0
                )
                if address != base + offset:
                    raise OSError(ctypes.get_errno(), f"failed to map {path}")
        except BaseException:
            self.mmap_obj.close()
            self.mmap_obj = None
            raise
        # Where the kernel allows huge shmem pages, ask for them here as well,
        # or this process maps the pool in 4 KiB pages (slow to pin).
        if hasattr(mmap, "MADV_HUGEPAGE"):
            try:
                self.mmap_obj.madvise(mmap.MADV_HUGEPAGE)
            except OSError:
                pass
        self._base = torch.frombuffer(memoryview(self.mmap_obj), dtype=torch.int8)
        self._views: list[torch.Tensor] = []
        self._canonical_offset = 0
        self.is_pinned = False
        self.pinned_addresses: list[int] = []
