"""`KvPoolSpec`: vLLM offloading spec whose CPU tier is the node's kvpool
daemon.

Select it with
    "spec_name": "KvPoolSpec", "spec_module_path": "kvpool_vllm.spec",
    "kvpool_socket": "/run/kvpool.sock", "kvpool_fingerprint": "d5f41a64"
in kv_connector_extra_config. The scheduler talks to the daemon through
`KvPoolManager`; every worker maps the daemon's host pool itself and copies
with the stock `CPUOffloadingWorker`, so slot ids are chunk ids.
"""

from __future__ import annotations

import os

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    OffloadingManager,
    OffloadingSpec,
    OffloadingWorker,
)
from vllm.v1.kv_offload.config import OffloadingConfig
from vllm.v1.kv_offload.cpu.gpu_worker import CPUOffloadingWorker

from kvpool_vllm.client import KvPoolClient, PoolInfo
from kvpool_vllm.manager import GroupLayout, KvPoolManager
from kvpool_vllm.region import KvPoolRegion

logger = init_logger(__name__)


class KvPoolSpec(OffloadingSpec):
    def __init__(self, config: OffloadingConfig):
        super().__init__(config)
        extra = self.extra_config
        self.socket_path = extra.get("kvpool_socket")
        raw_fingerprint = extra.get("kvpool_fingerprint")
        if not self.socket_path or raw_fingerprint is None:
            raise ValueError("KvPoolSpec needs kvpool_socket and kvpool_fingerprint (hex) in kv_connector_extra_config")
        self.fingerprint = int(str(raw_fingerprint).removeprefix("0x"), 16)
        self.promote_timeout_s = float(extra.get("kvpool_promote_timeout_s", 20.0))
        if config.canonical_layout:
            raise ValueError("KvPoolSpec stores the direct worker layout; set canonical_layout to false")
        if config.worker_kv_bytes_per_block <= 0:
            raise ValueError("KvPoolSpec needs a known per-block KV size; this KV cache configuration reports none")

        # With the replicated layout every TP rank holds the same bytes, so one
        # copy per block is stored (by rank 0) and all ranks load it.
        self.replicated_layout = config.replicated_layout
        num_copies = 1 if self.replicated_layout else config.parallel.world_size
        self.cpu_page_size = config.worker_kv_bytes_per_block * self.blocks_per_chunk
        self.row_bytes = self.cpu_page_size * num_copies

        with self._connect("check") as client:
            info = self._check(client.info)
        logger.info(
            "kvpool: %s holds %d slots of %d bytes; rows of %d bytes (%s layout, %d copy per block)",
            self.socket_path,
            info.nslots,
            info.slot_bytes,
            self.row_bytes,
            "replicated" if self.replicated_layout else "per-rank",
            num_copies,
        )
        self._manager: KvPoolManager | None = None
        self._worker: CPUOffloadingWorker | None = None

    def _connect(self, role: str, populate: bool = False) -> KvPoolClient:
        name = f"vllm/{self.config.engine_id}/{role}/rank{self.config.parallel.rank}"
        return KvPoolClient(self.socket_path, name=name, populate=populate)

    def _check(self, info: PoolInfo) -> PoolInfo:
        if info.fingerprint != self.fingerprint:
            raise ValueError(
                f"kvpool daemon at {self.socket_path} serves fingerprint {info.fingerprint:x}, "
                f"but this engine is configured for {self.fingerprint:x}"
            )
        if info.data_len != self.row_bytes:
            raise ValueError(
                f"kvpool daemon at {self.socket_path} stores {info.data_len} data bytes per block, "
                f"but this engine offloads rows of {self.row_bytes} bytes "
                f"({self.cpu_page_size} per worker, replicated_layout={self.replicated_layout}); "
                f"start the daemon with --data-bytes {self.row_bytes}"
            )
        if info.data_len + info.header_bytes > info.slot_bytes or info.slot_bytes % os.sysconf("SC_PAGE_SIZE"):
            raise ValueError(f"kvpool daemon reports an unusable slot layout: {info}")
        if info.nslots == 0:
            raise ValueError(f"kvpool daemon at {self.socket_path} has an empty host pool")
        return info

    def get_manager(self) -> OffloadingManager:
        if self._manager is None:
            client = self._connect("scheduler")
            try:
                self._check(client.info)
                # The scheduler only handles slot ids, never block data.
                for fd in client.take_pool_fds():
                    os.close(fd)
            except BaseException:
                client.close()
                raise
            groups = {
                g.group_id: GroupLayout(
                    tokens_per_chunk=g.tokens_per_block * self.blocks_per_chunk,
                    prefix_lookup=g.sliding_window_size_in_chunks is None,
                )
                for g in self.config.groups
            }
            self._manager = KvPoolManager(
                client,
                self.fingerprint,
                groups,
                promote_timeout_s=self.promote_timeout_s,
                engine_id=self.config.engine_id,
            )
        return self._manager

    def get_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        if self._worker is None:
            if not current_platform.is_cuda_alike() or current_platform.is_rocm():
                raise RuntimeError("KvPoolSpec workers need CUDA memory transfers")
            # Populate once in the daemon before exposing slots to GPU copies.
            with self._connect("worker", populate=True) as client:
                info = self._check(client.info)
                fds = client.take_pool_fds()
            rank = 0 if self.replicated_layout else self.config.parallel.rank
            region = KvPoolRegion(fds, info.nslots, info.slot_bytes, info.segment_slots, self.cpu_page_size, rank)
            try:
                self._worker = CPUOffloadingWorker(
                    kv_caches=kv_caches,
                    blocks_per_chunk=self.blocks_per_chunk,
                    num_cpu_chunks=info.nslots,
                    mmap_region=region,
                    # Cache capacity must not multiply CUDA registration
                    # resources across all GPU processes on the node.
                    pin_memory=False,
                )
            except BaseException:
                region.cleanup()
                raise
        return self._worker
