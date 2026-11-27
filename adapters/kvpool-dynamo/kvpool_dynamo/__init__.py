"""Dynamo frontend adapter for kvpool v2 (package G).

``Placer`` places frontend requests through ``kvpool.RouterClient`` and maps
replica names to Dynamo instances (``directory``); ``identity`` holds the
cache-identity rules shared with the engine-side adapter. See README.md.
"""

from kvpool_dynamo.directory import (
    ATTR_COMPONENT,
    ATTR_DP_RANK,
    ATTR_DP_SIZE,
    ATTR_ENDPOINT,
    ATTR_INSTANCE_ID,
    ATTR_NAMESPACE,
    LearnedDirectory,
    ReplicaDirectory,
    Target,
    endpoint_path,
    parse_attrs,
    replica_attrs,
)
from kvpool_dynamo.identity import MediaSpan, adapter_id, block_extras, tenant_bytes
from kvpool_dynamo.placement import TIERS, Placement, Placer

__version__ = "2.0.0"

__all__ = [
    "ATTR_COMPONENT",
    "ATTR_DP_RANK",
    "ATTR_DP_SIZE",
    "ATTR_ENDPOINT",
    "ATTR_INSTANCE_ID",
    "ATTR_NAMESPACE",
    "TIERS",
    "LearnedDirectory",
    "MediaSpan",
    "Placement",
    "Placer",
    "ReplicaDirectory",
    "Target",
    "__version__",
    "adapter_id",
    "block_extras",
    "endpoint_path",
    "parse_attrs",
    "replica_attrs",
    "tenant_bytes",
]
