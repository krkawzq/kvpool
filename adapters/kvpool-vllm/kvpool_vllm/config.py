"""Adapter settings and the pool schema.

Settings come from ``kv_connector_extra_config`` keys prefixed ``kvpool_``.
The deployment's schema file (``kvpool_schema_file``) is the one schema the
daemon, the router, the frontend and every engine process use; the adapter
checks it against vLLM's actual KV cache configuration at start-up and
refuses to run on a mismatch, naming every difference. Without a file the
schema is derived from the configuration (tests, single-node experiments),
which then needs ``kvpool_fingerprint``.
"""

from __future__ import annotations

import json
import math
import socket as _socket
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import kvpool

# Engine defaults (kvpool-cuda): chunk floor, device chunks and gather-area
# alignment, used to size sharded-load segments the way the engine does.
_MIN_CHUNK = 64 << 10
_MAX_DEV_CHUNKS = 8
_GATHER_ALIGN = 256


def _parse_int(value: Any, what: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{what} must be an integer, got {value!r}")
    if isinstance(value, int):
        return value
    text = str(value).strip().lower()
    try:
        return int(text, 16) if text.startswith("0x") else int(text)
    except ValueError:
        raise ValueError(f"{what} must be an integer, got {value!r}") from None


def _parse_fingerprint(value: Any) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    text = str(value).strip().lower().removeprefix("0x")
    try:
        return int(text, 16)
    except ValueError:
        raise ValueError(f"kvpool_fingerprint must be hex, got {value!r}") from None


def _parse_bool(value: Any, what: str) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{what} must be a boolean, got {value!r}")


@dataclass(frozen=True)
class Settings:
    socket: str
    fingerprint: int | None = None
    schema_name: str = "vllm"
    schema_file: str | None = None
    min_useful_hit_tokens: int | None = None
    # bytes_per_block of each pooled group, for configs with several groups
    # (vLLM reports only the per-block total).
    group_bytes: Mapping[int, int] = field(default_factory=dict)
    # Stable replica identity (e.g. "n0/r1"); without it the scheduler session
    # registers no replica, so it reports neither load nor GPU events.
    replica_name: str | None = None
    node_name: str | None = None
    replica_attrs: Mapping[str, str] = field(default_factory=dict)
    # A synchronous call waits deadline_ms plus deadline_per_key_us per key
    # it carries, the extension capped at max_deadline_ms (SDK semantics).
    deadline_ms: float = 5.0
    deadline_per_key_us: float = 5.0
    max_deadline_ms: float = 50.0
    # Lookup batches of a request that may time out in a row, each answered
    # RETRY (asked again next step), before the prefix counts as a miss.
    lookup_retries: int = 3
    connect_timeout_ms: float = 1000.0
    lease_ttl_ms: int = 30_000
    reservation_ttl_ms: int = 30_000
    # A request that missed is asked again after this long, not every step.
    miss_recheck_ms: float = 200.0
    numa: int | None = None
    report_load: bool = True
    # Bound of the vLLM block hash -> pool key map behind GPU events; 0 sizes
    # it from the GPU KV cache.
    gpu_event_map_blocks: int = 0
    # Level of the SDK's native log events, which appear in the vLLM output
    # under ``vllm.kvpool``: a Python level name or a tracing filter
    # directive (``kvpool_sdk::session=debug``); unset, ``KVPOOL_LOG`` or
    # info.
    log_level: str | None = None
    # Worker side.
    # Ask the daemon to fault the pool in before this worker maps it. Off:
    # with a large pool that delays the worker's session by minutes; the
    # daemon's --prefault-host does it once at start instead.
    populate: bool = False
    staging_mib: int = 128
    chunk_mib: int = 8
    copy_threads: int = 3
    gpu_staging_mib: int = 512
    zero_copy: str = "auto"
    sharded_loads: bool = True
    sharded_stores: bool = True
    # A store (or unsharded load) for a pool epoch this worker has not
    # mapped yet (the scheduler reconnected to a restarted daemon first)
    # waits this long for the worker session to catch up, then fails.
    epoch_wait_ms: float = 5000.0

    @classmethod
    def from_extra(cls, extra: Mapping[str, Any]) -> Settings:
        sock = extra.get("kvpool_socket")
        fp = extra.get("kvpool_fingerprint")
        if not sock:
            raise ValueError("KvPoolSpec needs kvpool_socket in kv_connector_extra_config")
        if fp is None and not extra.get("kvpool_schema_file"):
            raise ValueError("KvPoolSpec needs kvpool_schema_file (or kvpool_fingerprint to derive a schema)")
        attrs = extra.get("kvpool_replica_attrs") or {}
        if isinstance(attrs, str):
            attrs = json.loads(attrs)
        if not isinstance(attrs, Mapping):
            raise ValueError("kvpool_replica_attrs must map strings to strings")
        group_bytes = extra.get("kvpool_group_bytes") or {}
        if isinstance(group_bytes, str):
            group_bytes = json.loads(group_bytes)
        kw: dict[str, Any] = {
            "socket": str(sock),
            "fingerprint": None if fp is None else _parse_fingerprint(fp),
            "replica_attrs": {str(k): str(v) for k, v in attrs.items()},
            "group_bytes": {_parse_int(k, "kvpool_group_bytes key"): _parse_int(v, "kvpool_group_bytes") for k, v in group_bytes.items()},
        }
        strings = {"schema_name", "schema_file", "replica_name", "node_name", "zero_copy", "log_level"}
        floats = {"deadline_ms", "deadline_per_key_us", "max_deadline_ms", "connect_timeout_ms", "miss_recheck_ms", "epoch_wait_ms"}
        ints = {
            "min_useful_hit_tokens",
            "lookup_retries",
            "lease_ttl_ms",
            "reservation_ttl_ms",
            "numa",
            "gpu_event_map_blocks",
            "staging_mib",
            "chunk_mib",
            "copy_threads",
            "gpu_staging_mib",
        }
        bools = {"report_load", "populate", "sharded_loads", "sharded_stores"}
        for name in strings | floats | ints | bools:
            value = extra.get(f"kvpool_{name}")
            if value is None:
                continue
            if name in strings:
                kw[name] = str(value)
            elif name in floats:
                kw[name] = float(value)
                if not math.isfinite(kw[name]) or kw[name] < 0:
                    raise ValueError(f"kvpool_{name} must be a non-negative number")
            elif name in ints:
                kw[name] = _parse_int(value, f"kvpool_{name}")
            else:
                kw[name] = _parse_bool(value, f"kvpool_{name}")
        if kw.get("zero_copy", "auto") not in ("auto", "off", "force"):
            raise ValueError("kvpool_zero_copy must be auto, off or force")
        return cls(**kw)

    def node(self) -> str:
        return self.node_name or _socket.gethostname().split(".")[0]


@dataclass(frozen=True)
class PoolGroup:
    """How one vLLM offloading group maps to a pool group."""

    group_id: int
    # Tokens of one pool block (one vLLM offload chunk).
    block_tokens: int
    # GPU blocks per pool slot.
    blocks_per_slot: int
    replicated: bool
    ranks: int
    # Bytes one worker reads or writes per slot (one section).
    section_bytes: int


def check_engine(config: Any) -> None:
    """Refuses engine features whose loads a lost lease turns into an engine
    error rather than a recomputation.

    - ``sync_load_budget_bytes > 0``: a sync load is used in the step that
      issues it, so a load whose lease ended while it was read cannot be
      undone and the scheduler raises.
    - HiSparse: its indexer groups are what the connector offloads, not the
      full-attention KV the pool schema describes, and the scheduler delays
      its async loads by a step.
    """
    problems = []
    budget = config.extra_config.get("sync_load_budget_bytes", 0) or 0
    if int(budget) > 0:
        problems.append(f"sync_load_budget_bytes is {budget}; KvPoolSpec loads asynchronously only, set it to 0")
    if getattr(config.cache, "hisparse", False):
        problems.append("HiSparse host offloading is enabled; KvPoolSpec does not pool HiSparse indexer groups")
    if problems:
        raise ValueError("KvPoolSpec cannot run on this engine: " + "; ".join(problems))


def pool_groups(config: Any, settings: Settings) -> list[PoolGroup]:
    """The pooled groups of an ``OffloadingConfig``, in its group order.

    Only full-attention groups are pooled: the SDK answers prefixes, and a
    sliding-window lookup scans from the end of the hit.
    """
    if config.canonical_layout:
        raise ValueError("KvPoolSpec stores the direct worker layout; set canonical_layout to false")
    groups = list(config.groups)
    if not groups:
        raise ValueError("KvPoolSpec found no offloadable KV cache group")
    windowed = [g.group_id for g in groups if g.sliding_window_size_in_chunks is not None]
    if windowed:
        raise ValueError(f"KvPoolSpec pools full-attention groups only; groups {windowed} are windowed or recurrent")
    bpc = int(config.cache.blocks_per_chunk)
    parallel = config.parallel
    replicated = bool(config.replicated_layout)
    ranks = int(parallel.tp_size if replicated else parallel.world_size)
    out = []
    for g in groups:
        if g.group_id in settings.group_bytes:
            section = settings.group_bytes[g.group_id]
            if not replicated:
                if section % ranks:
                    raise ValueError(f"kvpool_group_bytes[{g.group_id}] = {section} is not a multiple of {ranks} ranks")
                section //= ranks
        elif len(groups) == 1:
            if config.worker_kv_bytes_per_block <= 0:
                raise ValueError("KvPoolSpec needs a known per-block KV size; this KV cache configuration reports none")
            section = config.worker_kv_bytes_per_block * bpc
        else:
            raise ValueError("with several offloaded groups, kvpool_group_bytes must give each group's bytes per pool block")
        out.append(
            PoolGroup(
                group_id=g.group_id,
                block_tokens=g.tokens_per_block * bpc,
                blocks_per_slot=bpc,
                replicated=replicated,
                ranks=ranks,
                section_bytes=section,
            )
        )
    return out


def min_useful_hit_tokens(config: Any, settings: Settings, block_tokens: int) -> int:
    """A hit no longer than the replayed tail saves nothing: it must cover
    the replay window plus one block."""
    if settings.min_useful_hit_tokens is not None:
        return settings.min_useful_hit_tokens
    replay = int(getattr(config.cache, "prefix_replay_tokens", 0))
    return replay + block_tokens if replay else block_tokens


def derive_schema(config: Any, settings: Settings, fingerprint: int) -> kvpool.Schema:
    """The schema vLLM's KV cache configuration implies."""
    groups = pool_groups(config, settings)
    block_tokens = groups[0].block_tokens
    specs = [
        kvpool.GroupSpec(
            g.group_id,
            "full",
            g.section_bytes * (1 if g.replicated else g.ranks),
            "replicated" if g.replicated else "per_rank",
            g.ranks,
            cacheable=True,
            block_tokens=None if g.block_tokens == block_tokens else g.block_tokens,
        )
        for g in groups
    ]
    return kvpool.Schema(settings.schema_name, fingerprint, block_tokens, min_useful_hit_tokens(config, settings, block_tokens), specs)


def schema_differences(config: Any, settings: Settings, schema: kvpool.Schema) -> list[str]:
    """Where ``schema`` disagrees with vLLM's KV cache configuration.

    Every group vLLM offloads must be a cacheable full group of the schema
    with the same block size, slot bytes and replication; the schema may list
    further groups only as not cacheable. ``min_useful_hit_tokens`` must make
    a hit outlast the replayed tail.
    """
    out = []
    groups = pool_groups(config, settings)
    by_id = {g.id: g for g in schema.groups}
    for g in groups:
        spec = by_id.pop(g.group_id, None)
        if spec is None:
            out.append(f"vLLM offloads group {g.group_id}, the schema has no such group")
            continue
        replication = "replicated" if g.replicated else "per_rank"
        expect = {
            "kind": "full",
            "cacheable": True,
            "block tokens": g.block_tokens,
            "bytes_per_block": g.section_bytes * (1 if g.replicated else g.ranks),
            "replication": replication,
            "ranks": g.ranks,
        }
        have = {
            "kind": spec.kind,
            "cacheable": spec.cacheable,
            "block tokens": schema.group_block_tokens(spec.id),
            "bytes_per_block": spec.bytes_per_block,
            "replication": spec.replication,
            "ranks": spec.ranks,
        }
        for k, v in expect.items():
            if have[k] != v:
                out.append(f"group {g.group_id}: {k} is {have[k]!r} in the schema, vLLM has {v!r}")
    for spec in by_id.values():
        if spec.cacheable:
            out.append(f"the schema's group {spec.id} is cacheable, but vLLM does not offload it")
    replay = int(getattr(config.cache, "prefix_replay_tokens", 0))
    if schema.min_useful_hit_tokens <= replay:
        out.append(
            f"min_useful_hit_tokens is {schema.min_useful_hit_tokens}, but vLLM recomputes the last {replay} tokens "
            f"of a hit; use at least {replay + 1} (recommended {min_useful_hit_tokens(config, settings, groups[0].block_tokens)})"
        )
    if settings.fingerprint is not None and settings.fingerprint != schema.fingerprint:
        out.append(f"fingerprint is {schema.fingerprint:x} in the schema, kvpool_fingerprint says {settings.fingerprint:x}")
    return out


def build_schema(config: Any, settings: Settings) -> kvpool.Schema:
    """The deployment's schema file, checked against vLLM; or, without one,
    the derived schema."""
    if not settings.schema_file:
        assert settings.fingerprint is not None
        return derive_schema(config, settings, settings.fingerprint)
    with open(settings.schema_file) as f:
        schema = kvpool.Schema.from_json(f.read())
    diffs = schema_differences(config, settings, schema)
    if diffs:
        raise kvpool.SchemaMismatch(f"kvpool schema {settings.schema_file} does not match this engine: " + "; ".join(diffs))
    return schema


def gather_segment_slots(settings: Settings, section_bytes: int, ranks: int) -> int:
    """Most slots one sharded-load segment may cover so that two segments'
    gather areas fit the engine's device staging at once."""
    chunk = max(settings.chunk_mib << 20, _MIN_CHUNK)
    chunk += -chunk % 4096
    gpu_staging = settings.gpu_staging_mib << 20
    npinned = (settings.staging_mib << 20) // chunk
    ndev = min(npinned, _MAX_DEV_CHUNKS, gpu_staging // chunk)
    arena = gpu_staging - ndev * chunk
    budget = arena // 2 - _GATHER_ALIGN
    per_rank = budget // (ranks * section_bytes)
    return max(per_rank * ranks, 0)
