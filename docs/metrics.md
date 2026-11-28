# Metrics registry

This document is the authoritative list of metric names, with their types,
labels and meaning.

**Where metrics are exposed.**

- The daemon and the router each serve Prometheus `/metrics` on their own
  port.
- SDK and transfer engine metrics are exposed by `CacheSession.stats()`,
  `TransferEngine.stats()` and `RouterClient`. An adapter merges them into the
  engine's own metrics, for example vLLM's Prometheus endpoint.
- The Dynamo frontend plugin's metrics come from `kvpool_dynamo.Placer.stats()`,
  together with the SDK router client's.

**The `stats` RPC** (`StatsReply.counters`) uses the same names:

- an unlabelled key holds the total;
- a labelled key is `name{label="v",...}`, with labels in alphabetical order
  and without the common label `node`;
- a histogram contributes only `_count` and `_sum`.

## Conventions

- **Prefixes**:

  | Prefix | Component |
  | --- | --- |
  | `kvpool_daemon_` | Node daemon |
  | `kvpool_router_` | Router |
  | `kvpool_sdk_` | SDK session and router client |
  | `kvpool_transfer_` | Transfer engine |
  | `kvpool_dynamo_` | Dynamo frontend plugin |

- **Tests check this registry against the implementation:**
  - Daemon, router, SDK session and router client:
    `tests/e2e/test_metrics_registry.py`. Every name a running process exports
    must be listed here. Every daemon and router name listed here must be
    exported. SDK series appear only when their first event happens, so for
    the SDK only the first direction is checked.
  - Transfer engine: `metrics_match_the_registry` in `kvpool-cuda`.
  - Dynamo plugin: the test of the same name in `adapters/kvpool-dynamo/tests`.
- **Unit suffixes**: `_seconds`, `_bytes`, `_total` (counters); bandwidths use
  `_bytes_per_second`.
- **Common labels**: every daemon metric carries `node`; every SDK and
  transfer metric carries `client` (the `client_name`) and `role`. The tables
  list only the additional labels.
- **Label cardinality is bounded**:
  - `replica` has at most 256 values;
  - `peer`, `rail` and `dev` have as many values as are configured;
  - request ids and keys are never used as labels.
- **Histogram buckets**:
  - latencies: `[50us, 100us, 250us, 500us, 1ms, 2.5ms, 5ms, 10ms, 25ms,
    50ms, 100ms, 250ms, 1s, 5s]`;
  - bandwidths: `[0.5, 1, 2, 5, 10, 20, 40, 60, 80, 120] GB/s`.
- **Network plane metrics.** The daemon's network plane reports its metrics
  through `NetPlane::metrics()` as `name{labels}`, and the local plane merges
  them unchanged into `/metrics` and the stats reply. Names ending in
  `_total` are counters. The `_bucket` / `_sum` / `_count` series of
  `_seconds` names are histograms. Everything else is a gauge.
- **Adding a metric.** A new metric must follow these conventions and be added
  to this registry in the same change.

## Daemon

| Name | Type | Labels | Meaning |
|---|---|---|---|
| `kvpool_daemon_info` | gauge | `version`, `epoch`, `schema` | Always 1 |
| `kvpool_daemon_host_slots` | gauge | `class`, `numa` | Host slot capacity |
| `kvpool_daemon_host_populate_seconds` | gauge | | Elapsed time to populate the host pool, or 0 before population |
| `kvpool_daemon_numa_free_bytes` | gauge | `numa` | Current NUMA node `MemFree` from sysfs |
| `kvpool_daemon_admission_headroom_bytes` | gauge | `scope` (`memcg`, `numa0`, `numa1`, … or `host`) | Available memory minus required bytes at startup. Can be negative in warn mode. Samples are emitted only for scopes with a finite measured headroom when admission is enabled |
| `kvpool_daemon_host_used_slots` | gauge | `class`, `numa` | Used host slots |
| `kvpool_daemon_host_filling_slots` | gauge | `class` | Host slots being filled |
| `kvpool_daemon_host_pinned_slots` | gauge | `class` | Host slots pinned by leases |
| `kvpool_daemon_host_protected_slots` | gauge | `class` | SLRU protected segment |
| `kvpool_daemon_disk_slots` | gauge | `class`, `dev` | Disk slot capacity |
| `kvpool_daemon_disk_used_slots` | gauge | `class`, `dev` | Used disk slots (from `ClassStats.disks`; 0 for an offline device) |
| `kvpool_daemon_disk_device_up` | gauge | `dev` | Device online (0/1) |
| `kvpool_daemon_disk_io_errors_total` | counter | `dev`, `op`(`read`/`write`) | I/O errors |
| `kvpool_daemon_blocks_held` | gauge | | Held blocks |
| `kvpool_daemon_evictions_total` | counter | `class`, `tier`(`host`/`disk`), `kind`(`copy`/`last_copy`) | Evicted copies (`copy`: the block still has another copy; `last_copy`: the block is no longer held) |
| `kvpool_daemon_subtree_reclaimed_total` | counter | | Descendant blocks reclaimed together with a damaged or lost block |
| `kvpool_daemon_retired_slots` | gauge | `class` | Host slots retired after a failed RDMA release and never allocated again (included in `host_used_slots`) |
| `kvpool_daemon_quarantined_slots` | gauge | `class` | Host slots of reservations abandoned without a commit (TTL expired, session closed) that are still in quarantine: the worker's D2H may still be writing them, so they are reclaimed only after `--quarantine-ms` (default 30 s) (included in `host_used_slots`) |
| `kvpool_daemon_writeback_candidates_total` | counter | | Candidates offered to write-back admission |
| `kvpool_daemon_writeback_admitted_total` | counter | `reason`(`hit`/`chain`/`pressure`) | Admitted write-backs (admission rate = admitted / candidates) |
| `kvpool_daemon_writeback_blocks_total` | counter | `result`(`ok`/`error`) | Completed write-backs |
| `kvpool_daemon_writeback_bytes_total` | counter | | Bytes written back |
| `kvpool_daemon_writeback_backlog` | gauge | | Host-ready blocks without a disk copy |
| `kvpool_daemon_promotions_total` | counter | `result`(`ok`/`error`/`rejected`) | Promotions (`rejected` = refused by admission) |
| `kvpool_daemon_promotion_seconds` | histogram | | Latency of one promotion |
| `kvpool_daemon_promote_bytes_total` | counter | | Bytes promoted |
| `kvpool_daemon_fills_total` | counter | `origin`(`query`/`gather`), `result`(`ok`/`failed`/`rejected`) | Remote fills |
| `kvpool_daemon_rdma_pull_bytes_total` | counter | `peer` | Bytes this node read from a peer |
| `kvpool_daemon_rdma_pull_seconds` | histogram | `peer` | Latency of one pull (acquire → release) |
| `kvpool_daemon_rdma_granted_bytes_total` | counter | | Bytes granted to peers for reading (source side) |
| `kvpool_daemon_rdma_read_bytes_total` | counter | | Bytes peers report having actually read (source side) |
| `kvpool_daemon_rdma_pull_failures_total` | counter | `scope`(`key`/`run`/`rail`/`peer`) | Failures by granularity |
| `kvpool_daemon_rail_up` | gauge | `index`, `rail` | Rail online (0/1). `index` is the rail's position in the configuration (one device can back several rails). A rail that could not be opened or registered at startup is 0; the daemon starts with the others and exits only if every rail fails |
| `kvpool_daemon_rail_registered_bytes` | gauge | `index`, `rail` | Host pool bytes registered at startup, minus bytes explicitly deregistered |
| `kvpool_daemon_rail_registration_seconds` | gauge | `index`, `rail` | Time spent registering host segments at startup |
| `kvpool_daemon_rail_deregistration_seconds` | gauge | `index`, `rail` | Time spent explicitly deregistering host segments at shutdown. Starts at 0 |
| `kvpool_daemon_rails_up` | gauge | | Rails online (`NodeStats.rails_up`) |
| `kvpool_daemon_peer_up` | gauge | `peer` | Peer available (0/1) |
| `kvpool_daemon_peers_up` | gauge | | Available peers |
| `kvpool_daemon_peer_read_leases` | gauge | | Read leases this node granted to peers as a source and that are not yet released |
| `kvpool_daemon_peer_backoff_seconds` | gauge | `peer` | Current back-off |
| `kvpool_daemon_shard_lock_wait_seconds_total` | counter | | Total time spent waiting for shard locks |
| `kvpool_daemon_dir_snapshot_lock_seconds` | histogram | | Time a shard lock is held while taking a snapshot |
| `kvpool_daemon_leases` | gauge | | Live leases |
| `kvpool_daemon_lease_expired_total` | counter | | Leases reclaimed when their TTL expired |
| `kvpool_daemon_query_busy_total` | counter | | Prefetch queries answered with `busy_retry_ms` (fills rejected because the budget was full, [contract](contract.md) §4.4) |
| `kvpool_daemon_reservations` | gauge | | Live reservations |
| `kvpool_daemon_reservation_expired_total` | counter | | Expired reservations |
| `kvpool_daemon_soft_pins` | gauge | | Soft-pinned blocks |
| `kvpool_daemon_sessions` | gauge | `role` | Connections |
| `kvpool_daemon_requests_total` | counter | `op` | Requests and ops within batches |
| `kvpool_daemon_op_errors_total` | counter | `op`, `code` | Op errors (`code` is the `WireError` name) |
| `kvpool_daemon_batch_seconds` | histogram | | Server-side processing time of one batch |
| `kvpool_daemon_events_sent_total` | counter | `event` | Session events |
| `kvpool_daemon_replicas` | gauge | `state`(`attached`/`detached`) | Registered replicas |
| `kvpool_daemon_dir_flips_total` | counter | | Held-state flips |
| `kvpool_daemon_dir_subscribers` | gauge | | Subscribers |
| `kvpool_daemon_dir_resets_total` | counter | `reason`(`backlog`/`requested`/`overflow`) | Shard resets (publisher side) |
| `kvpool_daemon_dir_resyncs_total` | counter | `peer` | Shard resyncs this node requested as a subscriber |
| `kvpool_daemon_directory_entries` | gauge | | Entries of the peer directory |
| `kvpool_daemon_peer_promoting_blocks_total` | counter | | Source side: blocks after a peer read lease that are being promoted or filled and were reported as `promoting` (remote disk-only blocks are promoted, then pulled); the promotions themselves count in `kvpool_daemon_promotions_total` |
| `kvpool_daemon_rdma_pull_reacquires_total` | counter | | Puller side: extra `peer_acquire` rounds because the source reported `promoting` |

## SDK session and router client

| Name | Type | Labels | Meaning |
|---|---|---|---|
| `kvpool_sdk_rpc_seconds` | histogram | `op` | Latency of synchronous calls (including the deferred ops sent with them) |
| `kvpool_sdk_round_trips_total` | counter | | Round trips (target: at most one per engine step) |
| `kvpool_sdk_timeouts_total` | counter | `op` | Deadlines that expired |
| `kvpool_sdk_busy_total` | counter | `op` | Busy answers, including calls made during a local back-off; for `op="query"` this also counts `busy_retry_ms` reported by the daemon and queries not sent because of it |
| `kvpool_sdk_query_cuts_total` | counter | | Prefetch queries cut before the rejected key (or not sent) during a fill-budget back-off |
| `kvpool_sdk_overloaded_total` | counter | `op` | Overloaded answers |
| `kvpool_sdk_skipped_queries_total` | counter | | Queries skipped because of `min_useful_hit_tokens` |
| `kvpool_sdk_query_blocks_total` | counter | `result`(`ready`/`pending`/`absent`) | Queried blocks |
| `kvpool_sdk_session_state` | gauge | `state`(`connecting`/`connected`/`detached`/`closed`) | Current state (one-hot) |
| `kvpool_sdk_epoch` | gauge | | Current pool epoch |
| `kvpool_sdk_pool_populate_seconds` | gauge | | Time to attach the pool on the most recent successful attach with population enabled |
| `kvpool_sdk_reconnects_total` | counter | | Reconnections |
| `kvpool_sdk_deferred_ops_total` | counter | `op` | Deferred ops |
| `kvpool_sdk_leases` | gauge | | Live local leases |
| `kvpool_sdk_leases_lost_total` | counter | `reason` | Leases that ended other than by release |
| `kvpool_sdk_reservations` | gauge | | Live local reservations |
| `kvpool_sdk_late_grants_total` | counter | `kind`(`lease`/`reservation`) | Grants that arrived after their deadline (leases are released automatically, reservations dropped) |
| `kvpool_sdk_dropped_ops_total` | counter | | Queued deferred ops dropped when the connection broke (including those already taken for sending) |
| `kvpool_sdk_wakeups_dropped_total` | counter | | `LeaseUpdated` / `QueryReady` wakeups dropped beyond `SessionConfig.max_wakeups` (replaced by one `StateChanged`) |
| `kvpool_sdk_deferred_errors_total` | counter | `op` | Error replies to deferred ops, including a single op too large for a frame |
| `kvpool_sdk_route_seconds` | histogram | | `route` latency (excluding holds) |
| `kvpool_sdk_lookups_total` | counter | `result`(`ok`/`timeout`/`error`) | `lookup` calls |
| `kvpool_sdk_lookup_seconds` | histogram | | `lookup` latency of answered calls |
| `kvpool_sdk_route_hold_seconds` | histogram | | Time spent held |
| `kvpool_sdk_route_fallback_total` | counter | `reason`(`timeout`/`unreachable`/`rejected`/`no_router`) | Fallback placements |
| `kvpool_sdk_router_failovers_total` | counter | | Endpoint switches |
| `kvpool_sdk_router_active_endpoint` | gauge | | Index of the current endpoint (-1 if none is available) |

## Transfer engine

| Name | Type | Labels | Meaning |
|---|---|---|---|
| `kvpool_transfer_bytes_total` | counter | `dir`(`h2d`/`d2h`) | Bytes transferred |
| `kvpool_transfer_jobs_total` | counter | `dir` | Completed jobs (load and stage count as `h2d`, store as `d2h`; scatter is a device-local copy, see `kvpool_transfer_job_seconds{kind}`) |
| `kvpool_transfer_busy_seconds_total` | counter | `dir` | Time with at least one job in flight (effective bandwidth = bytes / busy) |
| `kvpool_transfer_bandwidth_bytes_per_second` | histogram | `dir` | Effective bandwidth of each job |
| `kvpool_transfer_job_seconds` | histogram | `kind`(`load`/`store`/`stage`/`scatter`) | Job latency |
| `kvpool_transfer_jobs_failed_total` | counter | `kind`, `reason`(`epoch`/`cuda`/`invalid`/`shutdown`) | Failed jobs |
| `kvpool_transfer_staging_bytes` | gauge | | Pinned staging capacity |
| `kvpool_transfer_registered_host_bytes` | gauge | | Engine-owned host staging registered with CUDA, including copy descriptors and alignment padding |
| `kvpool_transfer_staging_in_use_bytes` | gauge | | Pinned staging in use |
| `kvpool_transfer_gpu_staging_in_use_bytes` | gauge | | Device staging (including the gather area) in use |
| `kvpool_transfer_staging_exhausted_total` | counter | | `StagingExhausted` occurrences |
| `kvpool_transfer_inflight_jobs` | gauge | | Jobs in flight |
| `kvpool_transfer_zero_copy` | gauge | | Whether the zero-copy path is in use (0/1) |
| `kvpool_transfer_prefault_bytes_total` | counter | | Pool bytes processed by background write prefaulting (over all views) |
| `kvpool_transfer_prefault_view_bytes` | gauge | | Mapped bytes of the current pool view |
| `kvpool_transfer_prefault_pending_bytes` | gauge | | Bytes of the current view not yet prefaulted (0 when disabled or abandoned) |
| `kvpool_transfer_prefault_complete` | gauge | | Write prefaulting of the current view is complete (0/1) |
| `kvpool_transfer_prefault_method` | gauge | `method`(`off`/`pending`/`madvise`/`touch`/`failed`) | Current write prefault method (the series with value 1) |

## Router

| Name | Type | Labels | Meaning |
|---|---|---|---|
| `kvpool_router_info` | gauge | `version`, `role`(`primary`/`standby`) | Always 1 |
| `kvpool_router_active` | gauge | | Whether this router is active ([contract](contract.md) §4.9) |
| `kvpool_router_route_seconds` | histogram | | Route processing latency (excluding holds; target p99 < 1 ms) |
| `kvpool_router_lookups_total` | counter | `result`(`ok`/`error`) | Lookups answered and refused |
| `kvpool_router_lookup_seconds` | histogram | | Lookup processing latency |
| `kvpool_router_routes_total` | counter | `result`(`routed`/`held`/`error`), `cacheable` | Routes |
| `kvpool_router_prompt_tokens_total` | counter | | Prompt tokens routed |
| `kvpool_router_cached_tokens_total` | counter | `tier`(`gpu`/`host`/`disk`/`remote`) | Cached tokens per tier |
| `kvpool_router_inflight` | gauge | | Requests in flight |
| `kvpool_router_held` | gauge | | Requests being held |
| `kvpool_router_hold_seconds` | histogram | | Hold duration |
| `kvpool_router_hold_expired_total` | counter | | Holds whose deadline passed |
| `kvpool_router_hold_released_total` | counter | | Holds released and placed because the awaited blocks appeared (predecessor's first token or directory publication) |
| `kvpool_router_hold_cancelled_total` | counter | | Holds ended by `finished` or by the connection closing (the route stream ends with `error{gone}`) |
| `kvpool_router_bookings_dropped_total` | counter | | Bookings no longer counted as load because the replica's load reports never showed the request |
| `kvpool_router_implicit_starts_total` | counter | | Requests inferred from load reports to be decoding without a `started` |
| `kvpool_router_gathers_total` | counter | `result`(`ok`/`error`) | Gather requests |
| `kvpool_router_gather_blocks_total` | counter | `kind`(`promote`/`pull`) | Gathered blocks |
| `kvpool_router_calibrated_bandwidth_bytes_per_second` | gauge | `node`, `path`(`h2d`/`disk`/`rdma`) | Calibrated bandwidth |
| `kvpool_router_calibrated_prefill_tokens_per_second` | gauge | `replica` | Calibrated prefill rate |
| `kvpool_router_estimated_ttft_seconds` | gauge | `replica` | Latest TTFT estimate for the replica |
| `kvpool_router_ttft_error_seconds` | histogram | | Actual TTFT − estimated TTFT (when `started` arrives) |
| `kvpool_router_replica_state` | gauge | `replica`, `state`(`attached`/`detached`) | Replica state (one-hot) |
| `kvpool_router_replica_generation` | gauge | `replica` | Current generation |
| `kvpool_router_replica_reregistrations_total` | counter | | Re-registrations under the same name |
| `kvpool_router_gpu_view_mode` | gauge | `replica`, `mode`(`events`/`speculative`) | Source of the GPU view (one-hot) |
| `kvpool_router_gpu_event_gaps_total` | counter | `replica` | Gaps in GPU event sequence numbers |
| `kvpool_router_gpu_view_error_tokens` | histogram | | Estimated GPU hit − actual reuse (reconciled from `replica_load`) |
| `kvpool_router_directory_entries` | gauge | `node` | Directory entries |
| `kvpool_router_dir_resyncs_total` | counter | `node` | Shard resyncs |
| `kvpool_router_dir_resets_total` | counter | `node`, `reason`(`backlog`/`requested`/`overflow`) | `dir_reset` frames received |
| `kvpool_router_gpu_resync_requests_total` | counter | | `gpu_resync` requests sent (after GPU event gaps) |
| `kvpool_router_gpu_visibility_blocks_total` | counter | | Speculative entries newly added to the chosen replica's GPU view at `finished{completed}` (the visibility window, `--gpu-visibility-ms`; entries already in the view are not counted) |
| `kvpool_router_daemon_connected` | gauge | `node` | Daemon subscription online |

## Dynamo frontend plugin

`Placer.stats()` returns a flat `series → value` map (keys in the same format
as the SDK's). It also includes the `RouterClient`'s `kvpool_sdk_route_*` and
`kvpool_sdk_router_*` series.

| Name | Type | Labels | Meaning |
|---|---|---|---|
| `kvpool_dynamo_placements_total` | counter | `source`(`router`/`fallback`/`local`) | Placements |
| `kvpool_dynamo_lookups_total` | counter | `result`(`ok`/`error`) | `Placer.lookup` calls |
| `kvpool_dynamo_route_misses_total` | counter | `reason`(`unknown_replica`/`unreachable_replica`) | The router chose a replica this frontend cannot use |
| `kvpool_dynamo_uncacheable_total` | counter | `reason`(`media_without_hash`/`media_without_schema`/`no_tokens`/`caller`) | Requests sent with `cacheable=False` |
| `kvpool_dynamo_reuse_compared_total` | counter | | Router decisions with an actual worker value to compare against |
| `kvpool_dynamo_cached_tokens_total` | counter | `source`(`router`/`worker`) | Estimated and actually reused tokens of those requests |
| `kvpool_dynamo_cached_tokens_error_total` | counter | `direction`(`over`/`under`) | Tokens by which the estimate exceeded / fell short of the actual reuse |
| `kvpool_dynamo_inflight` | gauge | | Placed and not yet finished |
| `kvpool_dynamo_directory_replicas` | gauge | | Replicas learned (`LearnedDirectory`) |

## Sampled traces

Sampled traces are emitted to tracing target `kvpool::trace`. Each record's
message is a JSON object.

- **Sampling.** The default rate is 1% (`--trace-sample`; 0 disables tracing).
  The daemon's sampled records are emitted regardless of the `KVPOOL_LOG`
  level.
- **Per-request records** have these fields:

| Field | Source |
| --- | --- |
| `id`, `schema`, `prompt_tokens`, `cacheable` | Router |
| `candidates: [{replica, est_ttft_ms, queue_ms, transfer_ms, prefill_ms}]`, `chosen`, `held_ms` | Router |
| `cached: {gpu, host, disk, remote}` | Router |
| `gather: {promote_blocks, pull_blocks, sources}` | Router |
| `transfer: {h2d_bytes, h2d_ms, rdma_bytes, rdma_ms}` | Daemon / engine (correlated by `id`; each emits under the same target) |
| `actual_ttft_ms` | Router (when `started` arrives) |

- **Daemon records.** The daemon also emits sampled `kvpool::trace` records:
  - pulls: `event: "pull"`, with `node`, `peer`, `origin`, `blocks`, `ok`,
    `rdma_bytes`, and the phase timings `acquire_ms` / `rdma_ms` /
    `release_ms`;
  - disk promotions: `event: "promote"`, with `node`, `dev`, `blocks`, `ok`,
    `ms`.

  Everything else only updates metrics.
