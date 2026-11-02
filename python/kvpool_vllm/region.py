"""Worker-side view of the daemon's host pool.

The CPU offloading worker addresses chunk `c` of a worker's slot at
`base + c * row_stride + rank * cpu_page_size`. Mapping the daemon's memfd
with `row_stride = slot_bytes` makes vLLM chunk ids equal daemon slot ids, and
block data starts at offset 0 of every slot, as the daemon's header layout
promises. The last `header_bytes` of each slot belong to the daemon; the views
never reach them because `data_len + header_bytes <= slot_bytes`.
"""

from __future__ import annotations

import mmap
import os

import torch

from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion


class KvPoolRegion(SharedOffloadRegion):
    """A `SharedOffloadRegion` backed by the daemon's memfd instead of a
    /dev/shm file. It reuses the parent's worker views, pinning ranges and
    cleanup; each worker process maps (and host-registers) its own copy."""

    def __init__(
        self,
        fd: int,
        num_chunks: int,
        slot_bytes: int,
        cpu_page_size: int,
        rank: int,
    ) -> None:
        self.page_size = mmap.PAGESIZE
        assert slot_bytes % self.page_size == 0
        self.num_chunks = num_chunks
        self._row_stride = slot_bytes
        self.total_size_bytes = num_chunks * slot_bytes
        self.cpu_page_size = cpu_page_size
        self.mmap_path = f"memfd:kvpool-host/{fd}"
        # One "segment": the whole pool, which the parent's slot-range
        # iterator reads.
        self._segments = [(self.mmap_path, 0, self.total_size_bytes)]
        self._creator = False
        self.rank = rank
        self._worker_offset = rank * cpu_page_size
        self._worker_area_end = (rank + 1) * cpu_page_size
        if os.fstat(fd).st_size < self.total_size_bytes:
            raise ValueError(
                f"kvpool host pool fd is {os.fstat(fd).st_size} bytes, "
                f"expected at least {self.total_size_bytes}"
            )
        self.fd: int | None = fd
        self.mmap_obj: mmap.mmap | None = mmap.mmap(
            fd,
            self.total_size_bytes,
            flags=mmap.MAP_SHARED,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
        )
        self._base = torch.frombuffer(memoryview(self.mmap_obj), dtype=torch.int8)
        self._views: list[torch.Tensor] = []
        self._canonical_offset = 0
        self.is_pinned = False
        self.pinned_addresses: list[int] = []
