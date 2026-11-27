# kvpool-router

The router places every request in the deployment and keeps a view of the
cluster's KV cache topology.

It is soft state. Everything it knows can be rebuilt from the daemons'
subscription streams and the replicas' reports, so nothing is persisted, and
a restarted router recovers in a few seconds.

- Source: `crates/kvpool-router` (`src/lib.rs` gives an overview of the
  modules).
- Wire protocol: [contract.md](contract.md) §4.7–4.9 and §8.
- Metrics: [metrics.md](metrics.md).

## Rules

1. **Never recompute a cached prefix.** A block on any replica's GPU, any
   node's host pool or any disk is loaded instead of recomputed. If another
   request is computing the same prefix, the router *holds* the new request
   until that prefix is published, within a deadline.
2. **Prefill speed does not decide whether to compute or fetch.** It is used
   only to convert each replica's queue into an expected waiting time. A short
   stretch is recomputed locally only when the remote blocks extend the local
   prefix so little that fetching them would save less than
   `--recompute-threshold-ms` (5 ms).
3. **Place by estimated TTFT.** Every candidate is scored the same way and the
   minimum wins. The router does not consider only the replicas with the
   longest prefix, because that creates hot spots.
4. **Cache location matters only through bandwidth.**
   - A GPU hit is nearly free.
   - A node pool hit costs PCIe time.
   - A remote hit costs RDMA time, plus disk promotion time at the source.

   When a link nears saturation, the replica that holds more of the prefix
   locally wins on its own. Session stickiness is not a rule: only a tie goes
   to the replica that served the session's previous turn.

## Cluster view

| State | Source |
| --- | --- |
| Blocks held by each node (host or disk) | Daemon directory subscription: per-shard snapshots plus `(shard, seq)` deltas; a gap resyncs only that shard |
| Replicas (name, generation, node, attached, GPU capacity, attrs) | The daemons' `replicas` telemetry |
| Replica load (queued and prefilling requests, decoding requests and their KV tokens, last step's token count and duration, transfer counters) | `report_load` from each replica's scheduler every step, forwarded by its daemon as `replica_load` |
| GPU prefix cache of each replica | `gpu_events` reported by the replica (stored / removed / cleared / snapshot). A replica that reports no events falls back to speculative mode |
| In-flight requests (placed, prefilling, decoding) | The router's own bookkeeping of route / started / finished |
| Node bandwidths (promotion, RDMA pull) and host usage | The daemons' per-second `node_stats` |

### Replica identity

- A replica is identified by a stable name assigned by the deployment (for
  example `n<node>/r<slot>`, 1–64 bytes) plus a generation assigned by the
  daemon.
- Re-registering the same name replaces the replica in place and clears the
  old generation's GPU view, load and bookings.
- If the same name is registered on several nodes, the router prefers an
  attached registration, then the newer one.
- Holder sets for nodes and replicas are dynamic bitsets, so the number of
  replicas is not capped at 64.

### Attached state

A replica is **detached** while its scheduler session is disconnected. The
router then prices it as having no pool, since it cannot load from one. The
replica becomes attached again when the session reconnects.

### Daemon addresses

- When a daemon's subscription drops, the router removes that node's replicas
  and directory entries.
- In `--daemons ADDR=PEER_ADDR`, `PEER_ADDR` is the address that gather plans
  use for that daemon. It must be spelled exactly as in the other daemons'
  `--peers`.
- A daemon accepts only loopback and the IPs in its peer list, so the router
  usually reaches the daemon on its own node through loopback.

## Scoring

```text
TTFT(r) = queue_wait(r) + max(publish_wait, transfer(r)) + prefill(uncached, context) + decode_interference(r)
```

- **`queue_wait`**: the last load report plus the requests placed since then,
  converted to seconds at the calibrated prefill rate. Each queued request
  also adds a fixed `--request-overhead-s`.
- **`transfer`** is priced per tier:
  - the part already on the GPU at `--gpu-ms-per-ktok` (0.1);
  - host → GPU at `--h2d-ms-per-ktok` (0.06, about 31 GB/s per GPU);
  - blocks that are only on disk add their promotion time (prior
    `--disk-gbps` 6);
  - remote blocks are priced per gather stripe, as the larger of two
    quantities: the total bytes over the destination's available receive
    bandwidth, and each source's share over that source's available send
    bandwidth. Each source also adds the promotion time of its disk-only part.
    The priors are `--pull-gbps` 36 and `--nic-gbps` 200.
- **`prefill`**: computing the uncached tokens, including the quadratic
  attention term for long contexts (prior `--prefill-ms-per-ktok` 26.8).
- **`decode_interference`**: `--decode-s-per-mtok` (0.25) times the KV tokens
  the replica is currently decoding.
- **Online calibration.**
  - Bandwidths come from `bytes / busy_us` in `node_stats` and from the h2d /
    d2h counters in load reports.
  - Prefill rates come from `step_prefill_tokens / step_ms`.
  - Each value is an EWMA, bounded within a few multiples of its prior
    (`kvpool_router_calibrated_*`).

  The defaults above are priors only; set them close to your hardware and
  model so that placement is good before calibration converges.
- **Policies.** `--policy ttft` is the default. `longest-prefix` (the minimum
  among only the longest-prefix candidates) and `load-only` (queue only) are
  available for comparison.
- **Uncacheable requests.** A request with `RouteRequest.cacheable = false`
  (for example, multimodal input without content hashes, or no tokens) gets no
  prefix matching, no hold and no gather. It is placed by load only.

## Holds, gathers and bookkeeping

- **Holds.**
  - **When**: another request that is still in prefill holds a longer
    prefix (longer by more than the threshold) than what is already cached.
    The router then answers the route with `held{until_ms}` first, and places
    the request once the predecessor has produced its first token and the
    blocks are published in the directory.
  - **Deadline**: derived from the scores, as the predecessor's expected first
    token plus a margin. A hold lasts at most `--max-hold-s` (30), and may cost
    at most `--hold-slack-s` more than recomputing.
  - **End**: the predecessor fails, the deadline passes, or the held request
    receives `finished` (which ends the route stream with `error{gone}`).

  `--no-holds` disables holds.
- **Gathers.**
  - Once a replica is chosen, the router sends `gather` to that replica's
    node daemon. Blocks that are only on disk are promoted. Remote blocks are
    pulled in stripes split by each source's available send bandwidth, with
    a minimum of `min_stripe_blocks` per stripe.
  - The replica's later `query` sees those blocks as in flight or ready.
  - Only the active router sends gathers. `--no-gather` disables them.
- **Bookings.**
  - After placement, the request counts toward the replica's queue until the
    replica's load report includes it. A booking that never shows up in a
    report (within 5 s) stops counting.
  - When a load report arrives after `started` or `finished`, the request is
    not added back to the queue.
- **Reply.** `routed{replica{name, node, generation, attrs}, cached{gpu, host,
  disk, remote}, prompt_tokens, held_ms, est_ttft_ms, keys, gathering}`.
  - `cached` gives, per tier, the tokens the chosen replica is expected to
    reuse. `disk` is estimated from the node's host usage in `node_stats`.
  - With token input, `keys` returns the route group's keys so the engine can
    reuse them.
  - Accounting should use what the worker actually reused; `cached` is for
    observation only.

## GPU view

- **Events.** When a replica reports `gpu_events`, its view comes from real
  events. If the event sequence has a gap, the router keeps applying later
  events, marks the view as suspect (priced like speculative entries), sends
  `gpu_resync`, and replaces the view entirely when the `snapshot` arrives.
- **Speculative entries.** At the first token (`started`) and at
  `finished{completed}`, the router records the request's route-group keys on
  the chosen replica.
  - For replicas that report events, these entries have a short TTL: 3 s
    from the first token, and `--gpu-visibility-ms` (default 2000) after
    completion. This covers the gap before the `stored` event arrives, so the
    conversation's next turn can still find the replica that holds its
    history.
  - For replicas that report no events, entries are kept in an LRU bounded by
    TTL and capacity (`--default-gpu-capacity-blocks`).
- **Updates.** `stored` confirms an entry; `removed` and `cleared` delete
  entries; `snapshot` replaces only the confirmed entries.

## High availability

- **Two routers.** Run two router processes on different nodes; both
  subscribe to every daemon.
- **Failover.** `RouterClient` uses its endpoints in order. After
  `failover_after` consecutive timeouts it moves to the next one. It probes
  the earlier endpoints every second and switches back as soon as one answers.
- **Active router.** A router that has handled a route in the last 5 seconds
  is *active*, and only the active router sends gathers.
  `HelloReply.active` and `kvpool_router_active` report this state. During a
  switchover both routers may send gathers; this is harmless because a gather
  is an idempotent prefetch. `--standby` only sets a metrics label.
- **No router.** If no router is reachable, the SDK's `Fallback` (default
  `LeastInflight`) places requests among the candidates, so service continues.

## Interfaces

- **Frontend port.** A Unix socket `--socket` (default
  `/tmp/kvpool-router.sock`; `""` disables it) and an optional TCP `--tcp`.
  A connection can carry many requests at once, and replies may come out of
  order. Each connection may have at most `--max-inflight` routes in flight.
- **Frontend requests**: `route`, `started`,
  `finished{outcome: completed|failed|cancelled}`, and `stats` (the keys are
  metric names).
- **Daemon side.** The router connects to each daemon's peer port with
  `role = router`. On that one connection it sends `subscribe` (directory and
  telemetry), `resync`, `gather` and `gpu_resync`.
- **Metrics.** Prometheus on `--metrics` (for example `0.0.0.0:9465`).
- **Traces.** Sampled traces go to target `kvpool::trace` at the rate set by
  `--trace-sample` (0.01). Each request's record holds the candidates'
  estimated cost breakdown, the chosen replica, hits per tier, the gather and
  the actual TTFT.

## Offline evaluation

`kvpool-router-sim` runs simulated scenarios on the same placement core. Any
failing scenario makes it exit non-zero.

| Scenario | What it covers |
| --- | --- |
| `restarts` | 1000 restarts of a replica under the same name |
| `multimodal` | Multimodal requests |
| `scale` | 64 nodes, 256 replicas and 1000 requests in flight, with a route p99 budget of 1 ms |
| `gpu-gap` | Gaps in GPU event sequences |
| `expiry` | Expiry of holds and bookings |
| `failover` | Router failover |
| `agentic` | Synthetic multi-turn sessions, comparing hit rate and TTFT of `ttft`, `longest-prefix` and `load-only` |
