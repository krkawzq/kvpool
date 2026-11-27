# vLLM integration: `kvpool_vllm`

The adapter lives in `adapters/kvpool-vllm` (package `kvpool_vllm`) and
depends on `kvpool` at the same version. It only maps vLLM's interfaces onto
the SDK. It does not compute the key rule, manage slots, back off, reconnect
or implement transfers. The full hook mapping and the startup checks are in
the adapter's [README](../../adapters/kvpool-vllm/README.md).

## Engine requirements

The adapter plugs into vLLM's offloading connector (`OffloadingConnector`
with an `OffloadingSpec`, `OffloadingManager` and `OffloadingWorker`). It
needs a vLLM build that provides these extension points:

| Extension point | Used for |
| --- | --- |
| An `OffloadingSpec` that can supply its own offloading worker | Running transfers through `TransferEngine` instead of vLLM's CPU offloading worker |
| The TP group, available on the worker side | The in-stream all-gather of TP-sharded loads |
| `lookup_prefix` / `get_load_sources` (batched forms of `lookup` / `get_load_source`) | Answering a prefix scan per lease instead of per block |
| `ReqContext.get_offload_key_positions` | Confirming that a batch of keys is a contiguous run of one group |
| `LookupResult.RETRY` and `HIT_PENDING` | Deferring a request by one step instead of treating a slow lookup as a miss; reporting blocks still in flight |
| `on_gpu_prefix_hit` | Refreshing recency (`touch`) of blocks hit on the GPU |
| `on_gpu_kv_events` (BlockPool KV events, on the scheduler side) | Reporting the GPU prefix cache to the router |
| `get_backend_stats` / `on_worker_stats` | Carrying transfer statistics from the workers back to the scheduler for load reports |
| `on_schedule_end` / `has_pending_work` | Flushing once per step; waking up only when there is work |
| `kv_load_failure_policy = "recompute"` | Recomputing instead of failing a request whose pool load was lost |

Usage accounting should count the same thing everywhere. `cached_tokens` in
the usage and any billing figure should both count GPU hits plus the tokens
actually loaded from an external tier (host, disk or remote) and reused. They
should exclude the recomputed tail and any failed or invalidated loads.

## Configuration

```json
{"kv_connector": "OffloadingConnector", "kv_role": "kv_both",
 "kv_load_failure_policy": "recompute",
 "kv_connector_extra_config": {
   "spec_name": "KvPoolSpec", "spec_module_path": "kvpool_vllm.spec",
   "kvpool_socket": "<daemon socket>", "kvpool_schema_file": "<path>/schema.json",
   "kvpool_replica_name": "n0/r1", "kvpool_node_name": "n0",
   "kvpool_replica_attrs": {"deployment.name": "..."},
   "blocks_per_chunk": 1, "canonical_layout": false}}
```

### Schema validation

`kvpool_schema_file` is the single authoritative schema, shared with the
daemon, the router and the frontend. At startup, the adapter checks it against
vLLM's actual KV configuration:

- every offloaded group must be a cacheable full-attention group of the
  schema;
- block size, bytes per block and replication must match;
- `min_useful_hit_tokens` must exceed vLLM's recompute window.

Any mismatch raises `SchemaMismatch`, listing every difference. Without a
schema file (in tests), the schema is derived from the configuration and needs
`kvpool_fingerprint`.

### Rejected configurations

The adapter refuses at startup:

- `sync_load_budget_bytes > 0`, because a lease lost during a synchronous load
  cannot be undone;
- HiSparse host offload.

`kv_load_failure_policy = "recompute"` is recommended. When a pool load fails
(a lost lease, or a new epoch after a daemon restart), the request is
recomputed instead of failing.

### Settings

Every other setting is `kvpool_<field>`; see
`kvpool_vllm/config.py::Settings`. The common ones:

| Setting | Default | Effect |
| --- | ---: | --- |
| `kvpool_deadline_ms` / `kvpool_deadline_per_key_us` / `kvpool_max_deadline_ms` | 5 / 5 / 50 | A synchronous call waits 5 ms plus 5 µs per key; the per-key extension is capped at 50 ms |
| `kvpool_lookup_retries` | 3 | A timed-out lookup answers `RETRY`, so vLLM defers the request by one step. It counts as a miss only after this many consecutive timeouts |
| `kvpool_miss_recheck_ms` | 200 | A request that missed is not asked again within this window |
| `kvpool_lease_ttl_ms` / `kvpool_reservation_ttl_ms` | 30000 | TTL of leases and reservations kept across steps; renewed automatically after 1/3 of the TTL |
| `kvpool_epoch_wait_ms` | 5000 | After a daemon restart, how long a store in the new epoch waits for the worker to map the new pool |
| `kvpool_staging_mib` / `kvpool_gpu_staging_mib` / `kvpool_copy_threads` / `kvpool_chunk_mib` | 128 / 512 / 3 / 8 | Transfer engine resources |
| `kvpool_sharded_loads` / `kvpool_sharded_stores` | true | TP-sharded loads and stores |
| `kvpool_zero_copy` | `auto` | `auto`, `off` or `force` |
| `kvpool_populate` | false | Ask the daemon to prefault the whole pool before this worker maps it; prefer the daemon's `--prefault-host` |
| `kvpool_log_level` | unset | Native SDK log level: a Python level name or a tracing directive (for example `kvpool_sdk::session=debug`). When unset, `KVPOOL_LOG` applies, then `info` |

## Mapping

| vLLM | kvpool |
| --- | --- |
| `KvPoolSpec` | Validates or derives the `Schema`. On the scheduler side it opens one `CacheSession` and registers the replica `ReplicaSpec{name, node, attrs}`; `attrs` also gets `vllm.engine_id`, and with DP > 1 the name gets `/dp<i>` and attrs get `dynamo.dp_rank` / `dynamo.dp_size`. On the worker side it opens one worker session and `TransferEngine` per TP rank, with the `KvLayout` generated from vLLM's KV tensors |
| `lookup` / `lookup_prefix` | A request's first lookup in a group sends one batch, `query(prefetch)` plus `acquire(notify)`. Later lookups answer `HIT` / `HIT_PENDING` from the local lease state, with no round trip. Each lease's state is read at most once per step, and the block positions of keys are cached per request. Tokens are handed to the SDK as int32 bytes for keying |
| `prepare_load` / `complete_load` | Reads each lease's state once and takes only the slot range it uses (`LeaseState.slots_range`). If the lease is lost while the data is read (disconnect, TTL, epoch change, truncation), `complete_load` returns those keys, and vLLM treats the load as failed and recomputes the whole request |
| `prepare_store` / `complete_store` | One `reserve` per group, then `commit(ok, failed)` once every key is done |
| `on_gpu_prefix_hit` | A deferred, batched `touch`; each request touches each block of a group only once |
| `on_gpu_kv_events` | BlockPool events become `GpuEvent.stored / removed / cleared`. The adapter reuses keys already computed for the request, matching on the last 8 bytes of the block hash. It sends a per-group `snapshot` after registering and on `gpu_resync_requested` |
| `get_backend_stats` / `on_worker_stats` | Each rank's `TransferEngine.stats()` (h2d / d2h bytes, busy time, jobs, failures) goes back to the scheduler and into the `LoadReport`, so the router can calibrate |
| `on_schedule_end` | Releases unused leases, renews leases, calls `report(load, gpu_events)` and `flush()`: at most one round trip per step |
| `has_pending_work` | True only while ops wait for a flush, events wait to be sent, or `wakeup_fd` is readable |
| `OffloadingWorker` | `TransferEngine.load / store / stage / scatter / poll / wait`. `after_stream` is the handle of vLLM's compute stream |
| TP-replicated groups | Store: rank r writes only `shard_range(n, ranks, r)`. Load: each rank stages its own shard, all-gathers in place on the compute stream through the TP group's communicator, then scatters. If any rank fails to stage, all ranks fall back to a full load. Loads larger than the gather area are split |
| Epochs | A worker remaps as soon as its session reports a new pool; jobs of the old epoch fail and are recomputed |

During a prefix scan, vLLM calls the batched hooks `lookup_prefix` and
`get_load_sources`. The adapter answers them as follows:

1. The first key goes through `lookup`, which reads or acquires the step's
   lease.
2. If `ReqContext.get_offload_key_positions` confirms that the remaining keys
   are contiguous blocks of the same group, the adapter answers them all at
   once from the lease's ready / pending counts and records their positions
   in one go.
3. Otherwise it answers key by key.

Reverse scans of sliding-window groups still call `lookup` per block.

## Keys and accounting

The key rule matches the frontend's `kvpool_dynamo.identity` bit for bit:

- the tenant is the engine's `cache_salt`, in the exact form the engine sees
  it;
- the adapter id is `lora_name\0lora_path`;
- the extras of full multimodal blocks are computed by the core's
  `kvpool.multimodal_block_extras` and `kvpool.multimodal_extra`.

## Observability

- **Transfer metrics.** vLLM's flat names
  `vllm:kv_offload_{load,store}_{bytes,time,size}`. `transfer_time` runs from
  job submission to the end of the last part; for sharded loads that includes
  stage, all-gather and scatter. SDK and transfer engine metrics are in
  [metrics.md](../metrics.md) (`kvpool_sdk_*`, `kvpool_transfer_*`).
- **Logs.**
  - The adapter's own loggers are `vllm.kvpool_vllm.*`.
  - `KvPoolSpec` calls `kvpool.init_logging(logger="vllm.kvpool",
    level=kvpool_log_level)` (the constant `kvpool_vllm.spec.SDK_LOGGER`). As
    a result, the Rust `tracing` events of the SDK and the transfer engine
    show up in vLLM's output under loggers such as `vllm.kvpool.sdk.session`
    and `vllm.kvpool.sdk.router`.
  - vLLM's own logging configuration (`VLLM_LOGGING_LEVEL` and so on)
    controls all of them.

## Failure behaviour

- **Daemon exit or restart.**
  - The SDK reconnects in the background with exponential back-off (at most
    1 s). Meanwhile, calls return `Detached` misses and raise nothing.
  - Leases and reservations already held are marked lost at once, and the
    loads that depend on them fail and are recomputed.
  - When reconnection yields a new epoch, the worker remaps without
    `MAP_POPULATE`: the transfer engine prefaults page tables in the
    background, and background threads unmap the old mapping in segments.
  - The replica re-registers on its own; vLLM does not need a restart.
- **While disconnected**, the replica is detached, and the router prices it
  as if it had no pool.

## Tests and benchmarks

- `adapters/kvpool-vllm/tests` run on CPU against the SDK's fake daemon
  (`KVPOOL_FAKE_SERVER`) and vLLM sources.
- `bench/sched_overhead.py` replays long-prefix requests in vLLM's call order
  and prints the scheduler-side time of each hook.
- `bench/tp_shard_check.py` uses a real daemon and N GPUs. It verifies and
  times TP-sharded stores and loads, and checks reconnection and remapping
  after a daemon restart.
