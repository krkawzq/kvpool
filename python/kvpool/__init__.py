"""kvpool v2 client: cache sessions, router client, transfer engine and the
block key rule.

Everything native lives in ``kvpool._native`` (see ``_native.pyi``); this
package re-exports it (and starts the bridge of native log events to
``logging``) and adds the pure-Python pieces: the
``CollectiveHook`` and ``Fallback`` protocols, the sharded-load helper and
asyncio wrappers. Nothing here imports an inference backend.
"""

import warnings as _warnings

from kvpool._native import (
    PROTO_MAJOR,
    SHARDS,
    BadRequest,
    CacheSession,
    CudaError,
    EpochChanged,
    GpuEvent,
    GroupLayout,
    GroupSpec,
    JobResult,
    KeyChain,
    KvLayout,
    KvpoolError,
    Lease,
    LeaseState,
    LeastInflight,
    LoadReport,
    PoolHandle,
    Prefix,
    Random,
    ReplicaSpec,
    Reservation,
    RouteDecision,
    RouteRequest,
    RouterClient,
    Schema,
    SchemaMismatch,
    SessionBatch,
    Staged,
    TensorLayout,
    TransferEngine,
    VersionMismatch,
    Wakeup,
    chain_keys,
    combine_extra,
    init_logging,
    multimodal_block_extras,
    multimodal_extra,
    namespace,
    padded_shard_slots,
    shard_range,
)
from kvpool.collective import CollectiveHook, load_sharded
from kvpool.fallback import Fallback

__version__ = "2.1.0"

# Native log events reach Python logging from the start; an embedding
# backend calls init_logging again to place them under its own loggers.
try:
    init_logging()
except ValueError as _e:
    _warnings.warn(f"kvpool: {_e}; logging at info", stacklevel=1)
    init_logging(level="info")

__all__ = [
    "PROTO_MAJOR",
    "SHARDS",
    "BadRequest",
    "CacheSession",
    "CollectiveHook",
    "CudaError",
    "EpochChanged",
    "Fallback",
    "GpuEvent",
    "GroupLayout",
    "GroupSpec",
    "JobResult",
    "KeyChain",
    "KvLayout",
    "KvpoolError",
    "Lease",
    "LeaseState",
    "LeastInflight",
    "LoadReport",
    "PoolHandle",
    "Prefix",
    "Random",
    "ReplicaSpec",
    "Reservation",
    "RouteDecision",
    "RouteRequest",
    "RouterClient",
    "Schema",
    "SchemaMismatch",
    "SessionBatch",
    "Staged",
    "TensorLayout",
    "TransferEngine",
    "VersionMismatch",
    "Wakeup",
    "__version__",
    "chain_keys",
    "combine_extra",
    "init_logging",
    "load_sharded",
    "multimodal_block_extras",
    "multimodal_extra",
    "namespace",
    "padded_shard_slots",
    "shard_range",
]
