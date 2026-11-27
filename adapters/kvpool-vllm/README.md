# kvpool-vllm (vLLM adapter)

This adapter maps vLLM's offloading interfaces onto the kvpool SDK and contains
no pool logic of its own. It depends on `kvpool` at the same version and on a
vLLM build that provides the extension points listed in
[docs/integrations/vllm.md](../../docs/integrations/vllm.md#engine-requirements).
The core package `kvpool` never imports this package.

## Configuration (`kv_connector_extra_config`)

```json
{"spec_name": "KvPoolSpec", "spec_module_path": "kvpool_vllm.spec",
 "kvpool_socket": "/run/kvpool/node.sock",
 "kvpool_schema_file": "/etc/kvpool/schema.json",
 "kvpool_replica_name": "n0/r1", "kvpool_node_name": "n0",
 "kvpool_replica_attrs": {"dynamo.instance_id": "..."},
 "blocks_per_chunk": 1, "canonical_layout": false}
```

### Schema validation

`kvpool_schema_file` is the single authoritative schema, shared with the
daemon, the router and the frontend. At startup, the adapter checks it against
vLLM's actual KV configuration:

- every offloaded group must be a cacheable full-attention group of the
  schema, with the same `block_tokens`, `bytes_per_block` and
  replication / ranks;
- every other group of the schema must be uncacheable;
- `min_useful_hit_tokens` must exceed the tail vLLM recomputes (the sliding
  window).

Any mismatch raises `SchemaMismatch` at startup, listing every difference.
Without a schema file (in tests), the schema is derived from the
configuration and needs `kvpool_fingerprint`.

### Replica attributes

`kvpool_replica_attrs` is passed unchanged to `register_replica`, with
`vllm.engine_id` added. With DP > 1:

- `/dp{index}` is appended to the replica name;
- unless the attrs already contain `dynamo.dp_rank`, the adapter adds
  `dynamo.dp_rank = data_parallel_index` and
  `dynamo.dp_size = data_parallel_size`.

These are the names `kvpool_dynamo.directory` uses, for an instance that
serves all of the engine's DP ranks; a rank set by the deployment or the
serving framework is kept. Without these attributes, several DP replicas would
map to the same frontend target.

### Other settings

See `kvpool_vllm/config.py::Settings`. Among them:

- `kvpool_deadline_ms` (default 5), with `kvpool_deadline_per_key_us` (5) and
  `kvpool_max_deadline_ms` (50): a synchronous call waits 5 ms plus 5 µs per
  key, with the extension capped at 50 ms;
- `kvpool_lookup_retries` (3);
- `kvpool_epoch_wait_ms` (5000);
- `kvpool_lease_ttl_ms`;
- `kvpool_gpu_staging_mib` (default 512);
- `kvpool_sharded_loads` / `kvpool_sharded_stores`;
- `kvpool_populate` (off by default; prefer the daemon's `--prefault-host`);
- `kvpool_log_level`, the native SDK log level.

### Logging

- The adapter's loggers are named `vllm.kvpool_vllm.*`.
- `KvPoolSpec` calls `kvpool.init_logging(logger="vllm.kvpool",
  level=kvpool_log_level)`, which routes the Rust logs of the SDK and the
  transfer engine to loggers such as `vllm.kvpool.sdk.*`.
- All of them follow vLLM's logging configuration (`VLLM_LOGGING_LEVEL` and so
  on). When `kvpool_log_level` is unset, `KVPOOL_LOG` applies, then `info`.

## Rejected configurations

At startup (`KvPoolSpec.__init__` → `config.check_engine`), the adapter
rejects the following with an error instead of silently degrading:

- **`kv_connector_extra_config.sync_load_budget_bytes > 0`.** A synchronous
  load is used in the same step that starts it. If the lease is lost during
  the read (session disconnect, TTL, epoch change), that cannot be undone;
  vLLM could only raise `RuntimeError`, which stops the whole engine. kvpool
  supports only asynchronous loads, so this must be 0 (the default).
- **HiSparse host offload** (`hisparse_host_num_blocks` set; on the vLLM side,
  `OffloadingCacheConfig.hisparse`). The connector would then offload the
  HiSparse indexer group rather than the full-attention KV described by the
  schema, and the scheduler would defer asynchronous loads by one step.

`kv_load_failure_policy="recompute"` is also recommended.

## Mapping

| vLLM | kvpool |
|---|---|
| `KvPoolSpec` | Validates or derives the `Schema`. On the worker side, `CanonicalKVCaches` produces the `KvLayout`: base, `num_blocks`, `block_stride` and `page_bytes` of each group's tensors, with `blocks_per_slot = blocks_per_chunk`. `shards_replicated_stores` makes every TP rank submit stores |
| `lookup` | See [Lookups](#lookups) below |
| Lease renewal | A held lease (ready or pending, queued or loading) is `extend`ed once more than 1/3 of its TTL has passed since the last acquire or extend. This is checked in `lookup`, and `on_schedule_end` scans again, because requests behind a blocked queue head are not looked up. The local deadline counts from the time of **sending**, which is earlier than when the daemon receives it, so it is conservative |
| `prepare_load` / `complete_load` | Reads each lease's current state once, takes only the slot range it uses (`LeaseState.slots_range`), hands over the slots (with their epoch) and releases the tail. After completion it calls `release`. If the lease is already lost at preparation, `valid=False` makes the worker fail the job. If the lease is lost while the data is read (session disconnect / `Gone`, TTL expiry, epoch change, truncation before the block), `complete_load` returns those keys, and vLLM treats the load as failed and recomputes the whole request |
| `prepare_store` / `complete_store` | One `reserve` per group, and `commit(ok, failed)` once every key of a reservation is done. A store carries a single epoch: with a multi-group schema, a later group's reservation that lands in another epoch (the daemon restarted meanwhile) is returned at once with `commit(ok=False)` |
| `on_gpu_prefix_hit` | A deferred, batched `touch`. Each request touches each block of a group only once, because queued requests report the same GPU hit every step |
| `on_gpu_kv_events` | BlockPool events become `GpuEvent.stored / removed / cleared`, following kvpool's chain rule (including the same multimodal extras as the frontend), through a bounded map from vLLM block hash to pool key. A per-group `snapshot` is sent after registering and on `gpu_resync_requested` |
| `get_backend_stats` / `on_worker_stats` | Each rank's cumulative `TransferEngine.stats()` (h2d / d2h bytes, busy time, jobs, failures) travels back to the scheduler in the worker metadata. The `LoadReport` carries the byte totals and the busy time of the busiest rank |
| `on_schedule_end` | Releases leases that scheduled requests did not use, sends the `LoadReport` and GPU events with `report`, and calls `flush()` once |
| `has_pending_work` | True only while deferred ops wait for a flush, events wait to be sent, or `wakeup_fd` is readable |
| `OffloadingWorker` | See [Transfers](#transfers) below |
| TP-replicated groups | See [TP-replicated groups](#tp-replicated-groups) below |
| Epochs | Every spec carries an epoch. A worker remaps as soon as its session reports a new pool, and jobs of the old epoch fail. While the worker session is still reconnecting, stores (and unsharded loads) for the new epoch wait up to `kvpool_epoch_wait_ms` before submitting, since after a daemon restart the scheduler may reconnect first |

### Lookups

- **First lookup.** A request's first lookup in each group sends one batch,
  `query(prefetch)` plus `acquire(notify)`.
- **Later lookups.** The lease is kept across steps (with a TTL), and pending
  blocks are answered `HIT_PENDING` from the local lease state, with no round
  trip. Each lease's state is read once per step, and the block positions of
  keys are cached per request.
- **Prefix scans.** vLLM calls `lookup_prefix`. The first key goes through
  `lookup`. If vLLM's key positions confirm that the following keys are
  contiguous blocks of the same group, the adapter answers the whole run at
  once from the lease's ready / pending counts and records the block
  positions; `get_load_sources` works the same way.
- **Timeouts.** A batch that times out answers `RETRY`, so vLLM defers the
  request to the next step. It counts as a miss only after
  `kvpool_lookup_retries` consecutive timeouts.
- **Misses** are not asked again within `kvpool_miss_recheck_ms`.
- **Short hits.** The SDK skips hits shorter than `min_useful_hit_tokens`.

### Transfers

`OffloadingWorker` maps onto `TransferEngine.load / store / stage / scatter /
poll / wait`.

- `after_stream` is the actual handle of vLLM's compute stream. The legacy
  default stream is 0, which is also a dependency.
- Calls with no dependency (stage only reads host memory) pass `None`.
- GPU block numbers are derived from `DevicePointers`.

### TP-replicated groups

- **Store.** Rank r writes only its `shard_range`.
- **Load.**
  1. At submit, each rank stages its own shard.
  2. At the next `get_finished` / `wait` / expedited `submit_load`, which all
     ranks reach in the same order, the ranks confirm agreement over gloo.
  3. They then all-gather in place on **vLLM's compute stream**, preferring
     the TP group's PyNccl communicator (the one the model's own all-gathers
     use) and otherwise torch's `device_group`.
  4. Each rank calls `scatter`.

  Running on the same stream as the model's TP collectives keeps the order
  identical on every rank, so two communicators can never interleave on
  concurrent streams and deadlock.
- **Fallbacks.** If any rank fails to stage, all ranks fall back to a full
  load. Loads larger than half the gather area are split into segments.

### Key rule

The key rule matches the frontend's `kvpool_dynamo.identity` bit for bit:

- the tenant is `cache_salt`;
- the adapter id is `lora_name\0lora_path`;
- the extra of a full multimodal block is `combine_extra([mm_hash,
  i64le(offset), ...])`.

The core computes the extras: `kvpool.multimodal_block_extras` on the request
side, and `kvpool.multimodal_extra` on the GPU event side (per block, from
`(mm_hash, offset)`).

## Out of scope

This adapter does not compute the key rule (it calls `Schema.keys` /
`KeyChain`), manage slots, back off, reconnect or implement transfers. It
pools only full-attention groups; offloading a sliding-window or recurrent
group is an error at startup.

## Tests

- `tests/` run on CPU, against the SDK's fake daemon
  (`KVPOOL_FAKE_SERVER=.../examples/fake_server`) and vLLM imported from
  source.
- `bench/sched_overhead.py` replays one long-prefix request in vLLM's call
  order and prints the scheduler-side time of each hook:
  - the order is `lookup_prefix`, `prepare_load`, `get_load_sources`,
    `complete_load`, then GPU events;
  - `--per-key` uses the per-block `lookup` / `get_load_source` instead;
  - it runs against the fake daemon, or a real daemon with `--socket`.
- `bench/tp_shard_check.py` uses a real daemon and N GPUs (`--ranks`). It:
  - checks that the bytes of TP-sharded stores and loads are correct;
  - times them, interleaving the all-gathers with simulated TP collectives on
    the compute stream;
  - restarts the daemon to verify reconnection and remapping.
