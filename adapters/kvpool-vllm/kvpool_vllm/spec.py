"""``KvPoolSpec``: vLLM offloading spec whose tier is the node's kvpool daemon.

Select it in ``kv_connector_extra_config``::

    "spec_name": "KvPoolSpec", "spec_module_path": "kvpool_vllm.spec",
    "kvpool_socket": "/run/kvpool/node.sock",
    "kvpool_schema_file": ".../kvpool/schema.json",
    "kvpool_replica_name": "n0/r1", "kvpool_node_name": "n0",
    "kvpool_replica_attrs": {"dynamo.instance_id": "...", "dynamo.dp_rank": "0"}

The other ``kvpool_*`` keys are listed in ``kvpool_vllm.config.Settings``.
The scheduler talks to the daemon through ``KvPoolManager``; every worker
maps the pool itself and copies with ``kvpool.TransferEngine``.
"""

from __future__ import annotations

import kvpool
from vllm.logger import init_logger
from vllm.v1.kv_offload.base import CanonicalKVCaches, OffloadingManager, OffloadingSpec, OffloadingWorker
from vllm.v1.kv_offload.config import OffloadingConfig

from kvpool_vllm.config import Settings, build_schema, check_engine, pool_groups

logger = init_logger(f"vllm.{__name__}")

# Python logger prefix of the SDK's native log events: under ``vllm`` they
# go to vLLM's handler, next to this adapter's own records.
SDK_LOGGER = "vllm.kvpool"

# The frontend's names for a replica's data-parallel rank and the number of
# replicas its Dynamo instance serves (``kvpool_dynamo.directory``).
ATTR_DP_RANK = "dynamo.dp_rank"
ATTR_DP_SIZE = "dynamo.dp_size"


class KvPoolSpec(OffloadingSpec):
    def __init__(self, config: OffloadingConfig):
        super().__init__(config)
        self.settings = Settings.from_extra(self.extra_config)
        kvpool.init_logging(logger=SDK_LOGGER, level=self.settings.log_level)
        check_engine(config)
        self.groups = pool_groups(config, self.settings)
        self.schema = build_schema(config, self.settings)
        self.replicated_layout = bool(config.replicated_layout)
        self.shards_replicated_stores = (
            self.replicated_layout and self.settings.sharded_stores and config.parallel.world_size > 1
        )
        self._manager: OffloadingManager | None = None
        self._worker: OffloadingWorker | None = None

    def _client_name(self, role: str) -> str:
        return f"vllm/{self.config.engine_id}/{role}/rank{self.config.parallel.rank}"

    def replica_name(self) -> str | None:
        name = self.settings.replica_name
        if name and self.config.parallel.data_parallel_size > 1:
            name = f"{name}/dp{self.config.parallel.data_parallel_index}"
        return name

    def replica_spec(self) -> kvpool.ReplicaSpec | None:
        name = self.replica_name()
        if not name:
            return None
        cache = self.config.cache
        g = self.groups[0]
        gpu_blocks = int(getattr(cache, "num_gpu_blocks", 0)) // max(1, g.blocks_per_slot)
        attrs = {"vllm.engine_id": str(self.config.engine_id), **self.settings.replica_attrs}
        parallel = self.config.parallel
        if parallel.data_parallel_size > 1 and ATTR_DP_RANK not in attrs:
            # Without a rank from the deployment, the instance serves every
            # DP rank of this engine; each rank is its own replica and target.
            attrs[ATTR_DP_RANK] = str(parallel.data_parallel_index)
            attrs.setdefault(ATTR_DP_SIZE, str(parallel.data_parallel_size))
        return kvpool.ReplicaSpec(name, self.settings.node(), self.schema.fingerprint, gpu_blocks, attrs)

    def get_manager(self) -> OffloadingManager:
        if self._manager is None:
            from kvpool_vllm.manager import KvPoolManager

            s = self.settings
            replica = self.replica_spec()
            session = kvpool.CacheSession.connect(
                s.socket,
                self.schema,
                "scheduler",
                client_name=self._client_name("scheduler"),
                numa=s.numa,
                default_deadline_ms=s.deadline_ms,
                deadline_per_key_us=s.deadline_per_key_us,
                max_deadline_ms=s.max_deadline_ms,
                connect_timeout_ms=s.connect_timeout_ms,
                lease_ttl_ms=s.lease_ttl_ms,
                reservation_ttl_ms=s.reservation_ttl_ms,
                replica=replica,
                want_pool=False,
            )
            if session.state != "connected":
                logger.warning("kvpool: daemon at %s not reachable yet; serving without the pool until it is", s.socket)
            groups = len(self.groups)
            blocks = s.gpu_event_map_blocks or max(2 * groups * int(getattr(self.config.cache, "num_gpu_blocks", 0)), 1 << 16)
            self._manager = KvPoolManager(
                session,
                self.groups,
                s,
                replica=replica.name if replica is not None else None,
                gpu_event_blocks=blocks,
            )
            logger.info(
                "kvpool: scheduler session %s (schema %s, fingerprint %x, min useful hit %d tokens, replica %s)",
                session.state,
                self.schema.name,
                self.schema.fingerprint,
                self.schema.min_useful_hit_tokens,
                replica.name if replica is not None else "-",
            )
        return self._manager

    def get_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        if self._worker is None:
            import torch

            from kvpool_vllm.collective import vllm_tp_collective
            from kvpool_vllm.worker import KvPoolWorker, build_layout

            s = self.settings
            device = kv_caches.tensors[0].tensor.device
            if device.type != "cuda":
                raise RuntimeError("KvPoolSpec workers need CUDA KV caches")
            index = device.index if device.index is not None else torch.cuda.current_device()
            layout, bases = build_layout(index, kv_caches, self.groups)
            parallel = self.config.parallel
            collective = None
            if self.replicated_layout and s.sharded_loads and parallel.world_size > 1:
                collective = vllm_tp_collective(torch.device("cuda", index))
                if collective is None:
                    logger.warning("kvpool: no tensor-parallel group; every rank loads replicated groups in full")
            session = kvpool.CacheSession.connect(
                s.socket,
                self.schema,
                "worker",
                client_name=self._client_name("worker"),
                numa=s.numa,
                connect_timeout_ms=s.connect_timeout_ms,
                populate=s.populate,
            )
            self._worker = KvPoolWorker(
                session,
                layout,
                bases,
                self.groups,
                s,
                rank=parallel.rank,
                world_size=parallel.world_size,
                device=torch.device("cuda", index),
                collective=collective,
            )
        return self._worker
