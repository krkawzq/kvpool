"""Native kvpool module (PyO3, crates/kvpool-py).

Conventions:
- Keys are ``bytes`` of concatenated 16-byte little-endian keys; one key is
  ``bytes`` of length 16.
- Pointers and CUDA streams are ``int``.
- Calls that may wait release the GIL.
- Cache calls never raise for transient conditions; they return a miss
  whose ``status`` says why ("timeout", "detached", "busy", ...).
"""

from collections.abc import Mapping, Sequence
from typing import Any, Literal, final

__version__: str
PROTO_MAJOR: int
SHARDS: int

GroupKindName = Literal["full", "sliding", "state"]
ReplicationName = Literal["replicated", "per_rank"]
Status = Literal[
    "ok",
    "skipped",
    "busy",
    "overloaded",
    "timeout",
    "detached",
    "closed",
    "gone",
    "expired",
    "epoch_changed",
    "bad_request",
    "unsupported",
    "internal",
]
Extras = Sequence[tuple[int, bytes]]
"""Per-block extra hashes: ``(absolute block index, 16-byte hash)``, sorted by block."""
Tokens = Sequence[int] | bytes
"""Token ids: ints, or bytes of little-endian 32-bit ids (e.g. ``array("i").tobytes()``),
which convert in one copy."""

class KvpoolError(Exception):
    code: int
    """Numeric code shared with the C ABI (``kvpool_status_t``)."""

class SchemaMismatch(KvpoolError): ...
class VersionMismatch(KvpoolError): ...
class BadRequest(KvpoolError): ...
class EpochChanged(KvpoolError): ...
class CudaError(KvpoolError): ...

# ---- schema and keys --------------------------------------------------------

@final
class GroupSpec:
    def __init__(
        self,
        id: int,
        kind: GroupKindName,
        bytes_per_block: int,
        replication: ReplicationName,
        ranks: int,
        cacheable: bool = True,
        window_tokens: int | None = None,
        block_tokens: int | None = None,
    ) -> None: ...
    @property
    def id(self) -> int: ...
    @property
    def kind(self) -> GroupKindName: ...
    @property
    def window_tokens(self) -> int | None: ...
    @property
    def bytes_per_block(self) -> int: ...
    @property
    def replication(self) -> ReplicationName: ...
    @property
    def ranks(self) -> int: ...
    @property
    def cacheable(self) -> bool: ...
    @property
    def block_tokens(self) -> int | None: ...

@final
class Schema:
    def __init__(
        self,
        name: str,
        fingerprint: int,
        block_tokens: int,
        min_useful_hit_tokens: int,
        groups: Sequence[GroupSpec],
    ) -> None:
        """Raises ``BadRequest`` if the schema is invalid."""
    @property
    def name(self) -> str: ...
    @property
    def fingerprint(self) -> int: ...
    @property
    def block_tokens(self) -> int: ...
    @property
    def min_useful_hit_tokens(self) -> int: ...
    @property
    def groups(self) -> list[GroupSpec]: ...
    def group(self, id: int) -> GroupSpec: ...
    def route_group(self) -> GroupSpec | None: ...
    def group_block_tokens(self, id: int) -> int: ...
    def min_useful_blocks(self, group: int) -> int: ...
    def check_compatible(self, other: Schema) -> None:
        """Raises ``SchemaMismatch`` naming the first difference."""
    def namespace(self, group: int, tenant: bytes = b"", adapter: bytes | None = None) -> int: ...
    def keys(
        self,
        group: int,
        tokens: Tokens,
        tenant: bytes = b"",
        adapter: bytes | None = None,
        extras: Extras = (),
    ) -> bytes:
        """Keys of every full block of ``tokens`` in ``group``."""
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(s: str) -> Schema: ...

def namespace(fingerprint: int, group_id: int, tenant: bytes = b"", adapter: bytes | None = None) -> int: ...
def chain_keys(
    ns: int,
    tokens: Tokens,
    block_tokens: int,
    extras: Extras = (),
    parent: bytes = b"",
    first_block: int = 0,
) -> bytes:
    """Keys of the full blocks of ``tokens``, continuing after ``parent``
    (empty to start) which already has ``first_block`` blocks."""
def combine_extra(parts: Sequence[bytes]) -> bytes:
    """16-byte content hash of several parts, for ``Extras``."""
def multimodal_extra(items: Sequence[tuple[bytes, int]]) -> bytes:
    """Extra hash of one block from the multimodal items it overlaps, given
    in prompt order as ``(content hash, item start - block start)``:
    ``combine_extra`` of ``[hash, offset as 8-byte LE signed, ...]``."""
def multimodal_block_extras(
    items: Sequence[tuple[bytes, int, int]],
    block_tokens: int,
    num_tokens: int | None = None,
) -> list[tuple[int, bytes]]:
    """``Extras`` of a prompt with multimodal ``items`` = ``(content hash,
    start token, length)``: every full block overlapping an item gets
    ``multimodal_extra`` of the items it overlaps, in prompt order (by start,
    ties in the given order). Only blocks with items are listed, by block.
    Zero-length items add nothing; with ``num_tokens``, blocks past its last
    full block are left out. Raises ``ValueError`` for an empty content hash
    or ``block_tokens == 0``; ``OverflowError`` for a negative start or
    length."""

@final
class KeyChain:
    def __init__(self, ns: int, block_tokens: int, parent: bytes = b"", blocks: int = 0) -> None: ...
    @property
    def parent(self) -> bytes: ...
    @property
    def blocks(self) -> int: ...
    def extend(self, tokens: Tokens, extras: Extras = ()) -> bytes: ...

# ---- records ----------------------------------------------------------------

@final
class ReplicaSpec:
    def __init__(
        self,
        name: str,
        node: str,
        schema_fp: int,
        gpu_capacity_blocks: int,
        attrs: Mapping[str, str] | None = None,
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def node(self) -> str: ...
    @property
    def attrs(self) -> dict[str, str]: ...

@final
class LoadReport:
    def __init__(
        self,
        replica: str,
        seq: int,
        *,
        waiting: Sequence[tuple[str, int, int]] = (),
        prefilling: Sequence[tuple[str, int, int]] = (),
        decoding: int = 0,
        decoding_kv_tokens: int = 0,
        kv_usage: float = 0.0,
        step_tokens: int = 0,
        step_ms: float = 0.0,
        step_prefill_tokens: int = 0,
        h2d_bytes: int = 0,
        h2d_busy_us: int = 0,
        h2d_jobs: int = 0,
        d2h_bytes: int = 0,
        d2h_busy_us: int = 0,
        d2h_jobs: int = 0,
        h2d_failures: int = 0,
        d2h_failures: int = 0,
    ) -> None:
        """Queue entries are ``(request_id, prompt_tokens, computed_tokens)``;
        transfer counters are cumulative for the session (failures: failed
        loads and stages for ``h2d``, failed stores for ``d2h``)."""
    @property
    def transfer(self) -> dict[str, int]:
        """``{h2d,d2h}_{bytes,busy_us,jobs}`` as given."""

@final
class GpuEvent:
    @staticmethod
    def stored(group: int, parent: bytes, keys: bytes) -> GpuEvent: ...
    @staticmethod
    def removed(group: int, keys: bytes) -> GpuEvent: ...
    @staticmethod
    def cleared() -> GpuEvent: ...
    @staticmethod
    def snapshot(group: int, keys: bytes) -> GpuEvent:
        """Every block of ``group`` held in GPU memory, answering a
        ``gpu_resync_requested`` wakeup."""

# ---- cache session ----------------------------------------------------------

@final
class Prefix:
    @property
    def ready(self) -> int: ...
    @property
    def pending(self) -> int: ...
    @property
    def eta_ms(self) -> int: ...
    @property
    def tiers(self) -> dict[str, int]:
        """``{"gpu", "host", "disk", "remote"}`` block counts."""
    @property
    def busy_retry_ms(self) -> int:
        """Non-zero (with status ``ok``): the fill of the key after
        ``ready + pending`` was refused because the daemon's fill budget is
        exhausted, and for this many ms queries of this group do not ask for
        that key and the ones after it again (they are cut there). The
        engine may wait for the back-off or compute the rest."""
    @property
    def status(self) -> Status: ...
    @property
    def state(self) -> Literal["ready", "pending", "absent"]: ...

@final
class LeaseState:
    @property
    def ready(self) -> int: ...
    @property
    def pending(self) -> int: ...
    @property
    def slots(self) -> list[int]:
        """Slots of the ``ready`` leading keys (a copy)."""
    def slots_range(self, start: int, end: int) -> list[int]:
        """Slots of the ready keys ``[start, end)``, clamped to ``ready``."""
    @property
    def expires_in_ms(self) -> int: ...
    @property
    def lost(self) -> Status | None:
        """Why the lease ended without a release, if it did."""

@final
class Lease:
    @property
    def id(self) -> int: ...
    @property
    def group(self) -> int: ...
    @property
    def epoch(self) -> int | None: ...
    @property
    def ready(self) -> int: ...
    @property
    def pending(self) -> int: ...
    @property
    def slots(self) -> list[int]:
        """Slots of the ``ready`` leading keys, valid in ``epoch``."""
    @property
    def status(self) -> Status: ...
    @property
    def state(self) -> LeaseState | None:
        """Latest state from the owning session (updated by events)."""

@final
class Reservation:
    @property
    def id(self) -> int: ...
    @property
    def group(self) -> int: ...
    @property
    def epoch(self) -> int | None: ...
    @property
    def slots(self) -> list[int | None]:
        """Slot to fill per key, ``None`` for keys counted in ``present`` or
        ``full``."""
    @property
    def present(self) -> int:
        """Keys without a slot because they are already present (or being
        written by someone else): nothing to store for them."""
    @property
    def full(self) -> int:
        """Keys without a slot because the pool had no room."""
    @property
    def status(self) -> Status: ...

@final
class Wakeup:
    @property
    def kind(self) -> Literal["lease_updated", "lease_lost", "query_ready", "reservation_lost", "state_changed", "gpu_resync_requested"]: ...
    @property
    def id(self) -> int:
        """Lease id, query notify tag or reservation id; 0 for state changes."""
    @property
    def reason(self) -> Status | None: ...

@final
class PoolHandle:
    @property
    def epoch(self) -> int: ...
    def slot_addr(self, group: int, slot: int) -> int: ...
    def classes(self) -> list[dict[str, Any]]:
        """Slot classes: id, slot_bytes, data_bytes, nslots, groups, segments."""

@final
class SessionBatch:
    def query(self, group: int, keys: bytes, *, prefetch: bool = True, notify: int = 0) -> int:
        """Queues a query; returns its index in ``send``'s result."""
    def acquire(self, group: int, keys: bytes, ttl_ms: int | None = None, *, notify: bool = True) -> int: ...
    def reserve(self, group: int, keys: bytes, parents: bytes, ttl_ms: int | None = None) -> int: ...
    def send(self, deadline_ms: float | None = None) -> list[Prefix | Lease | Reservation]: ...

@final
class CacheSession:
    @staticmethod
    def connect(
        socket: str,
        schema: Schema,
        role: Literal["scheduler", "worker"] = "scheduler",
        *,
        client_name: str = "",
        numa: int | None = None,
        default_deadline_ms: float = 5.0,
        deadline_per_key_us: float = 5.0,
        max_deadline_ms: float = 50.0,
        connect_timeout_ms: float = 1000.0,
        reconnect_max_ms: float = 1000.0,
        lease_ttl_ms: int = 30_000,
        reservation_ttl_ms: int = 30_000,
        replica: ReplicaSpec | None = None,
        want_pool: bool | None = None,
        populate: bool = False,
        map_populate: bool = True,
    ) -> CacheSession:
        """Raises only for invalid configuration, ``SchemaMismatch``,
        ``VersionMismatch``, and ``KvpoolError`` (code 10, ``internal``) when
        the daemon fails to populate the pool a ``populate`` worker asked for.
        An unreachable daemon gives a detached session.

        A synchronous call waits its deadline (``deadline_ms`` or
        ``default_deadline_ms``) plus ``deadline_per_key_us`` per key of the
        round trip; the extension stops at ``max(deadline, max_deadline_ms)``.

        Workers map the pool with ``MAP_POPULATE`` on the connection attempt
        ``connect`` waits for, unless ``map_populate`` is false: first
        transfers do not fault per page, at the cost of time proportional to
        the pool size, which ``connect`` waits for beyond
        ``connect_timeout_ms``. Reconnections map without it. ``populate`` asks
        the daemon to touch every pool page before it answers."""
    @property
    def state(self) -> Literal["connecting", "connected", "detached", "closed"]: ...
    @property
    def epoch(self) -> int | None: ...
    @property
    def schema(self) -> Schema: ...
    @property
    def wakeup_fd(self) -> int: ...
    def query(
        self, group: int, keys: bytes, *, prefetch: bool = True, notify: int = 0, deadline_ms: float | None = None
    ) -> Prefix: ...
    def acquire(
        self, group: int, keys: bytes, ttl_ms: int | None = None, *, notify: bool = True, deadline_ms: float | None = None
    ) -> Lease: ...
    def lease_state(self, lease: Lease | int) -> LeaseState | None: ...
    def extend(self, lease: Lease | int, ttl_ms: int) -> None: ...
    def release(self, lease: Lease | int, start: int = 0) -> None:
        """Deferred. Unpins keys from position ``start`` on; 0 ends the lease."""
    def reserve(
        self, group: int, keys: bytes, parents: bytes, ttl_ms: int | None = None, *, deadline_ms: float | None = None
    ) -> Reservation: ...
    def commit(self, reservation: Reservation | int, ok: bool = True, failed: Sequence[int] = ()) -> None: ...
    def touch(self, group: int, keys: bytes) -> None: ...
    def pin_prefix(self, group: int, keys: bytes, ttl_ms: int) -> None: ...
    def report(self, load: LoadReport | None = None, gpu_events: Sequence[GpuEvent] = ()) -> None: ...
    def flush(self) -> None: ...
    def batch(self) -> SessionBatch: ...
    def drain_wakeups(self) -> list[Wakeup]: ...
    def pool(self) -> PoolHandle | None: ...
    def stats(self) -> dict[str, float]: ...
    def close(self) -> None: ...
    def __enter__(self) -> CacheSession: ...
    def __exit__(self, *exc: object) -> None: ...

# ---- router client ----------------------------------------------------------

@final
class RouteRequest:
    def __init__(
        self,
        id: str,
        schema: str,
        *,
        tokens: Sequence[int] | None = None,
        keys: bytes | None = None,
        group: int | None = None,
        tenant: bytes = b"",
        adapter: bytes | None = None,
        extra_block_hashes: Extras = (),
        cacheable: bool = True,
        candidates: Sequence[str] = (),
        prompt_tokens: int | None = None,
        session: str | None = None,
    ) -> None:
        """Exactly one of ``tokens`` and ``keys`` (with ``group``)."""
    @property
    def id(self) -> str: ...
    @property
    def candidates(self) -> list[str]: ...

@final
class RouteDecision:
    @property
    def id(self) -> str: ...
    @property
    def replica(self) -> str: ...
    @property
    def node(self) -> str | None: ...
    @property
    def attrs(self) -> dict[str, str]: ...
    @property
    def cached(self) -> dict[str, int]:
        """Cached prompt tokens by tier: ``{"gpu", "host", "disk", "remote"}``."""
    @property
    def cached_tokens(self) -> int: ...
    @property
    def held_ms(self) -> int: ...
    @property
    def est_ttft_ms(self) -> float | None: ...
    @property
    def keys(self) -> bytes | None: ...
    @property
    def source(self) -> Literal["router", "fallback"]: ...
    @property
    def fallback_reason(self) -> str | None: ...

@final
class LeastInflight:
    def __init__(self) -> None: ...

@final
class Random:
    def __init__(self, seed: int | None = None) -> None: ...

@final
class RouterClient:
    def __init__(
        self,
        endpoints: Sequence[str],
        *,
        timeout_ms: float = 50.0,
        failover_after: int = 2,
        probe_interval_ms: float = 1000.0,
        client_name: str = "",
        schemas: Sequence[Schema] = (),
        fallback: object | None = None,
    ) -> None:
        """``fallback``: ``LeastInflight()`` (default), ``Random()``, or any
        object implementing ``kvpool.Fallback``. Token input of a schema in
        ``schemas`` is keyed locally; other schemas' tokens go to the router
        unchanged for it to key."""
    def route(self, request: RouteRequest) -> RouteDecision:
        """Blocking (GIL released); use ``kvpool.aio.route`` from asyncio."""
    def lookup(
        self,
        schema: str,
        *,
        tokens: Sequence[int] | None = None,
        token_bytes: bytes | None = None,
        keys: bytes | None = None,
        group: int | None = None,
        tenant: bytes = b"",
        adapter: bytes | None = None,
        extra_block_hashes: Sequence[tuple[int, bytes]] = (),
        prompt_tokens: int = 0,
        candidates: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Reusable prefix and load per replica; changes nothing on the router.
        Blocking (GIL released); use ``kvpool.aio.lookup`` from asyncio."""
    def started(self, id: str) -> None: ...
    def finished(self, id: str, outcome: Literal["completed", "failed", "cancelled"] = "completed") -> None: ...
    @property
    def active_endpoint(self) -> int | None: ...
    def stats(self) -> dict[str, float]:
        """``kvpool_sdk_route_*`` and ``kvpool_sdk_router_*`` series."""
    def close(self) -> None: ...

# ---- transfer engine --------------------------------------------------------

@final
class TensorLayout:
    def __init__(self, base_ptr: int, num_blocks: int, block_stride_bytes: int, page_bytes: int, page_offset: int = 0) -> None: ...

@final
class GroupLayout:
    def __init__(
        self,
        group_id: int,
        blocks_per_slot: int,
        tensors: Sequence[TensorLayout],
        replication: ReplicationName = "replicated",
        ranks: int = 1,
    ) -> None: ...
    @property
    def section_bytes(self) -> int: ...

@final
class KvLayout:
    def __init__(self, device: int, groups: Sequence[GroupLayout]) -> None: ...

@final
class JobResult:
    @property
    def job(self) -> int: ...
    @property
    def ok(self) -> bool: ...
    @property
    def error(self) -> str | None: ...
    @property
    def bytes(self) -> int: ...
    @property
    def elapsed_us(self) -> int: ...

@final
class Staged:
    """A device gather area; usable with ``torch.as_tensor(staged, device="cuda")``."""

    @property
    def id(self) -> int: ...
    @property
    def job(self) -> int: ...
    @property
    def gather_ptr(self) -> int: ...
    @property
    def gather_bytes(self) -> int: ...
    @property
    def shard_offset(self) -> int: ...
    @property
    def shard_bytes(self) -> int: ...
    @property
    def shard_slots(self) -> int: ...
    @property
    def __cuda_array_interface__(self) -> dict[str, Any]: ...

@final
class TransferEngine:
    def __init__(
        self,
        pool: PoolHandle,
        layout: KvLayout,
        *,
        rank: int = 0,
        ranks: int = 1,
        staging_mib: int = 128,
        chunk_mib: int = 8,
        copy_threads: int = 3,
        numa: int | None = None,
        cpus: Sequence[int] | None = None,
        gpu_staging_mib: int = 256,
        zero_copy: Literal["auto", "off", "force"] = "auto",
        prefault_write: bool = True,
        prefault_mib_per_s: int = 4096,
    ) -> None:
        """``prefault_write``: make the pool's page tables writable in a
        background thread (contents unchanged), so first stores into a fresh
        mapping take no write fault per page; restarted on ``remap``.
        ``prefault_mib_per_s``: its pace while no job is in flight (a
        sixteenth of it while jobs are); 0: unlimited."""
    @property
    def epoch(self) -> int: ...
    def remap(self, pool: PoolHandle) -> None: ...
    def load(
        self,
        group: int,
        epoch: int,
        slots: Sequence[int],
        gpu_blocks: Sequence[int],
        *,
        after_stream: int | None = None,
        expedited: bool = False,
    ) -> int:
        """Returns a job id; raises ``EpochChanged``, ``CudaError`` or
        ``BadRequest`` (``StagingExhausted`` is ``CudaError`` with code 107).
        ``after_stream`` (here and for ``store``, ``stage`` and ``scatter``):
        a ``cudaStream_t`` as an integer whose work submitted so far must
        finish before the engine touches the GPU blocks (or the gather area);
        0 is the legacy default stream, ordered like any other; ``None``: no
        dependency."""
    def store(self, group: int, epoch: int, gpu_blocks: Sequence[int], slots: Sequence[int], *, after_stream: int | None = None) -> int: ...
    def stage(
        self, group: int, epoch: int, slots: Sequence[int], total_slots: int, *, after_stream: int | None = None, expedited: bool = False
    ) -> Staged:
        """``expedited`` as for ``load``; a sharded load the step waits for
        stages and scatters expedited."""
    def scatter(
        self,
        group: int,
        gathered_ptr: int,
        gathered_bytes: int,
        total_slots: int,
        gpu_blocks: Sequence[int],
        *,
        after_stream: int | None = None,
        release: int | None = None,
        expedited: bool = False,
    ) -> int: ...
    def release_staging(self, staging: int) -> None: ...
    def poll(self) -> list[JobResult]: ...
    def wait(self, jobs: Sequence[int], timeout_ms: float | None = None) -> list[JobResult]: ...
    def stats(self) -> dict[str, float]:
        """Every ``kvpool_transfer_*`` series (``docs/metrics.md``);
        histograms as ``_bucket{...,le=...}``, ``_sum`` and ``_count``."""
    def shutdown(self) -> None: ...

def shard_range(total: int, ranks: int, rank: int) -> tuple[int, int]: ...
def padded_shard_slots(total: int, ranks: int) -> int: ...
def init_logging(logger: str = "kvpool", level: str | None = None) -> bool:
    """Forwards the native ``tracing`` events to Python ``logging``, under
    ``<logger>.<crate>.<module>`` (``kvpool.sdk.session``), from a
    background thread. ``level`` is a tracing filter directive (``info``,
    ``kvpool_sdk::session=debug``) or a Python level name; without it,
    ``KVPOOL_LOG``, else ``info``. Calling it again changes the prefix and
    the level. Returns whether this call installed the bridge."""
