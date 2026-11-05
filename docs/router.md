# kvpool-router

One router places every request of the deployment (8 aggregated TP4 replicas
on 4 nodes today) and owns the cluster's KV cache topology. It replaces the
Dynamo KV router.

The public API is served by vllm-wzq's own OpenAI/Anthropic serving stack
(its API profile, the DeepSeek-V4.1 renderer and parsers), so prompts come
from the model's chat template and nothing else, and responses follow the
profile. That frontend renders and tokenizes, asks kvpool-router which
replica serves the request, and sends token ids to the replica's Dynamo
vLLM worker over the Dynamo runtime (discovery, request plane, streaming,
cancellation). Dynamo's Rust HTTP layer, preprocessor and KV router have been
removed from dynamo-wzq.

## Rules

1. **Never recompute a cached prefix.** Every block of a request that exists
   anywhere in the cluster (a replica's GPU, a node's host pool or disk) is
   loaded, wherever the request runs. A prefix that another request is
   computing right now is waited for, not computed a second time.
2. **GPU prefill speed never decides between computing and loading.** The
   router never weighs "prefill these tokens" against "fetch these blocks";
   loading always wins. Prefill speed is only used to turn a replica's queue
   into an expected wait when comparing replicas.
3. **Load decides where.** Because any replica can load any cached block, the
   choice between replicas is a load decision: the replica that will start
   (and finish) this request's prefill soonest, without hurting the decode
   speed of what it already runs.
4. **Cache location matters only through bandwidth.** Loading from the
   replica's own GPU is free, from its node's pool costs PCIe time, from
   another node costs RDMA time. These costs are small next to queueing until
   a NIC (or a node's PCIe) nears saturation; then replicas that already hold
   more of the prefix locally win. Session stickiness is never a rule; it
   falls out of these costs.

## Processes

```
     wzq frontend (n0: vllm-wzq serving)       kvpool-router (n0)
  HTTP ─▶ profile + template + tokens ─▶ route(tokens, candidates) ──────┐
     Dynamo runtime to chosen worker ◀── instance id ◀───────────────────┤
          first token / finish ──────────▶ lifecycle ───────────────────▶│
                                                                         │ TCP
        ┌──────────── kvpool-node (every node) ◀── gather plan ◀─────────┤
        │ host pool, disks, directory, RDMA        directory, loads ────▶┘
        │ ◀── per-step load report ── vLLM replica (KvPoolManager)
```

- `kvpool-node` (one per node, existing) additionally collects a load report
  from each local replica every scheduler step and streams it, together with
  its RDMA throughput, to subscribed routers next to the directory deltas.
- `kvpool-router` (new crate and binary) holds the cluster view and makes
  every placement decision. It is soft state: on restart it rebuilds from
  the daemons in seconds.
- The frontend talks to the router over a Unix socket (same framing as the
  daemon protocol: u32 little-endian length + MessagePack). If the router is
  unreachable or slow, the frontend falls back to its own least-loaded
  choice so serving never stops.

## Cluster view

| State | Source | Freshness |
| --- | --- | --- |
| Blocks per node (host or disk) | daemon directory stream (snapshot + deltas) | ~1 s batches |
| Blocks per replica GPU | router's own record of what it placed, LRU-bounded by the replica's GPU KV capacity | at placement |
| Replica load: waiting requests and their uncached tokens, running requests and their KV tokens, step time, GPU KV usage | KvPoolManager report via the node daemon | every step (coalesced to ≥20 ms) |
| Requests in flight (placed, not yet reported by the replica; prefilling; decoding) | router bookkeeping from route/lifecycle calls | exact |
| NIC throughput per node, PCIe load | daemon counters | ~1 s |

Replicas are identified by Dynamo instance id + dp rank. Each node daemon
streams the replicas its local Dynamo vLLM workers registered (instance id,
dp rank, vLLM `engine_id`, GPU KV capacity), so the router learns which
replicas exist and which node serves each from the daemons alone; replica
load reports carry the `engine_id`.

A lost daemon subscription removes that node's replicas from the candidates
and clears their GPU-cache estimates and load reports. Removing or replacing
a replica also discards its old bookings and wakes requests waiting for its
prefill. Late lifecycle events for those bookings are ignored; discovery
alone cannot re-enable a replica before the daemon registers it again.

## Placement

For request R with pool block keys K (64-token blocks of KV group 8, key rule
in `kvpool-core::key`):

1. **Cached prefix.** `P` = leading blocks held by some node, or by some
   replica GPU. Every candidate will load all of `P`. Per candidate the
   loadable blocks are those in any node's pool, those in its own GPU prefix,
   and those another replica computed within the last few seconds and is
   publishing (usable once the publishing node's directory shows them; until
   then the candidate's expected time includes that wait, and a request
   placed there is held until then). Only candidates that reach the longest
   such prefix are considered, so a cached block is never computed again.
2. **In-flight prefix.** If a request still prefilling holds a longer run of
   `K` than `P` (it is computing exactly these blocks), R is held until that
   request's first token and the blocks are published, then placed (rule 1).
   A hold has a deadline (the predecessor's expected remaining prefill plus a
   margin); a predecessor that fails releases it.
3. **Per candidate r**, expected time until R's first token:
   - `queue(r)`: work ahead of R on r, from the latest load report plus
     requests placed since, converted to seconds with r's measured prefill
     rate (rule 2: this rate never decides compute-vs-load);
   - `load(r)`: bytes of `P` not on r's GPU, split into node-local and
     remote parts. Remote transfer time uses the same source stripes as the
     gather plan: the maximum of total remote bytes divided by destination
     receive bandwidth / pull capacity, and each source's assigned bytes
     divided by its free transmit bandwidth. A fast source cannot compensate
     for blocks only a slow source holds. This is small unless a link is
     nearly saturated. Host-to-GPU copies use the measured default
     `--pool-load-ms-per-ktok 0.9`, while GPU hits cost 0.1 ms per 1K tokens.
     A GPU-resident prefix therefore avoids the measured copy cost even
     when network bandwidth is ample;
   - `decode(r)`: slowdown R causes to r's running decodes, a small term that
     keeps per-request decode speed (≥100 tok/s target).
   Choose the minimum of `max(queue, publication wait) + load + decode`;
   R's own prefill is left out (it is the same everywhere, since every
   candidate loads `P`). Ties (within 2 ms) go to the replica holding more
   of `P` on GPU.
4. **Gather plan.** For the chosen r, tell its node daemon to start loading
   now: disk blocks are promoted, remote blocks are pulled, striped across
   the nodes that hold them in proportion to their NIC headroom. The
   replica's own lookup finds them in flight (HIT_PENDING) or done.
5. **Book.** Add R to r's queue estimate until the replica's report shows it,
   and register its uncached blocks as being computed (what step 2 holds on).
   At R's first token its prompt blocks become GPU-resident on r in the
   router's LRU estimate (bounded by `gpu_kv_tokens`).

Reports reconcile with bookings by request id: a reported `req_id` matches
the router's longest in-flight id that equals it or is its prefix ending
right before an ASCII non-alphanumeric character (vLLM appends `-<suffix>`).
A matched waiting entry counts the booked uncached tokens (waiting requests
report no cache hits yet); an entry that leaves both queues is treated as
started; a booking no report shows within 5 s stops counting even if the
report stream is silent, and requests waiting on its prefix are released.
A late report restores both its queued work and its in-flight prefix; a late
first token records its GPU cache and decode load normally.
A hold on a predecessor that a fresh report shows queued or prefilling is
extended at its deadline; otherwise the deadline releases it.

## Wire protocol

All three links use the daemon framing: a u32 little-endian length, then a
MessagePack map with named fields (`rmp_serde::to_vec_named`). Requests are
tagged by `op`, replies and stream frames by `kind`, both snake_case. Block
keys travel as one byte string of 16-byte little-endian keys; token ids as
one byte string of u32 little-endian values.

### Replica → its node daemon (control Unix socket)

The Dynamo vLLM worker process and the replica's scheduler each hold their
own daemon session.

- `{op: "register_replica", engine_id: str, instance_id: u64, dp_rank: u32,
  endpoint: str, gpu_kv_tokens: u64}` → `{kind: "ok"}`. Sent by the Dynamo
  vLLM worker of an aggregated replica, once per dp rank it serves, after
  its model is registered and right before it serves the endpoint (the
  frontend only offers instances it has discovered, so the router never
  routes to one that is not served yet). `instance_id` is the Dynamo
  instance id the frontend routes to; `engine_id` is the rank's engine id as
  its scheduler reports it (vLLM appends `_dp<rank>` under data
  parallelism); `endpoint` is `namespace.component.endpoint`;
  `gpu_kv_tokens` is vLLM's group-aware GPU KV capacity of the engine
  (`kv_cache_size_tokens`), since all KV groups share one block pool. The
  replica stays registered while that session is open; registering an
  `engine_id` again replaces the entry. The worker re-registers on a new
  session when the daemon restarts.
- `{op: "report_load", engine_id: str, seq: u64, waiting: [[req_id: str,
  prompt_tokens: u32, computed_tokens: u32]], prefilling: [[req_id,
  prompt_tokens, computed_tokens]], decoding: u32, decoding_kv_tokens: u64,
  kv_usage: f32, step_tokens: u32, step_ms: f32}` → `{kind: "ok"}`. Sent by
  the KvPoolManager once per scheduler step from the scheduler's own queues.
  `computed_tokens` counts tokens already in the request's KV (cache hits
  included) before this step runs, so `prompt_tokens - computed_tokens` is
  the prefill left; `prompt_tokens` includes earlier output of a preempted
  request, which is recomputed with its prompt. A running request is
  `prefilling` until it samples its first token since its last admission,
  and decoding afterwards. `kv_usage` is the fraction of GPU KV blocks in
  use. `step_tokens` and `step_ms` are the replica's last measured step: the
  tokens its previous step scheduled and the wall time from that step to
  this one (both 0 on the first step). `req_id` is vLLM's request id, which
  starts with the id the frontend sent. A report that fails is logged once
  and never fails the scheduler step.

### Router → node daemons (peer TCP port)

- `{op: "subscribe", node: str, telemetry: true}`: the existing directory
  stream (`dir_delta` frames: snapshot, then deltas) plus:
  - `{kind: "replicas", node: str, replicas: [{engine_id, instance_id,
    dp_rank, endpoint, gpu_kv_tokens}]}`: the node's registered replicas,
    sent first and on every change;
  - `{kind: "replica_load", engine_id, at_ms: u64, ...report_load fields}`:
    the latest report of a replica, at most every 20 ms per replica;
  - `{kind: "node_stats", node, at_ms, rdma_rx_bytes: u64, rdma_tx_bytes:
    u64, promoted_bytes: u64, host_slots: u32, host_free: u32}`: cumulative
    counters, every second. `rdma_rx_bytes` counts slots this node read from
    peers; RDMA reads are one-sided, so `rdma_tx_bytes` counts the ready
    slots this node granted to peers' pulls (each is read whole).
  `at_ms` is the daemon's wall clock (Unix ms) when the report arrived or
  the counters were read. A replica's load stops arriving when its
  scheduler's session closes; there is no removal frame, so the router keeps
  loads only for replicas in the latest `replicas` frame and ages the rest.
  Telemetry frames are the stream's heartbeat, so a telemetry subscriber
  gets no empty `dir_delta` frames. Peers subscribe without `telemetry` and
  get directory frames only, including the empty ones every second.
- `{op: "gather", keys: bytes, parents: bytes, sources: [[peer: str, from:
  u32, to: u32]]}` → `{kind: "gathered", promoting: u32, pulling: u32}`
  (or `{kind: "error", message}`). `keys` are the cached blocks past the
  replica's GPU prefix, `parents[i]` the chain parent of `keys[i]` (zero for
  the first block of a prompt).
  Starts disk promotions for the listed blocks this node holds only on disk,
  and pulls of `keys[from..to]` from each `peer` (`host:port`) for blocks it
  lacks. It pins nothing on behalf of the caller and is idempotent with the
  replica's later lookup, which finds the blocks ready or in flight. Each
  `peer` must be one of the daemon's `--peers`, spelled the same way (pulled
  bytes are published to every replica, so only trusted daemons supply
  them); otherwise the request fails and starts nothing. The listed blocks
  are also marked recently used, so they are the last host copies evicted.
  The counts are blocks started by this call; blocks already present or in
  flight are not counted again.

The router's connections are accepted only from loopback or the IPs of the
daemon's `--peers`, like any peer connection. `subscribe` and `gather` are
also accepted on the control socket.

### Frontend → router (Unix socket, default `/tmp/kvpool-router.sock`)

One connection carries many requests; replies carry `request_id` and may
arrive out of order (a held request answers later).

- `{op: "route", request_id: str, token_ids: bytes, salt: str | nil,
  lora: str | nil, lora_path: str | nil, session: str | nil,
  candidates: [u64]}` → `{kind: "routed", request_id, instance_id: u64,
  dp_rank: u32, cached_tokens: u32, held_ms: u32}` or `{kind: "error",
  request_id, message}`, possibly preceded by one or more `{kind: "held",
  request_id, until_ms: u32}`: the request waits for a prefix being computed
  or published and is answered within `until_ms` of that frame (a later
  `held` may extend it). `salt` is the engine cache salt exactly as vLLM
  receives it; replicas salt LoRA blocks with the adapter name and path, so
  a LoRA request without `lora_path` is placed by load alone. `candidates`
  are the Dynamo instance ids the frontend can reach now (empty: any).
- `{op: "started", request_id}` at the first output token and
  `{op: "finished", request_id}` at completion, failure or cancellation
  (also of a request still held); no reply.
- `{op: "stats"}` → `{kind: "stats", counters, inflight, held,
  directory_entries, replicas: [...], nodes: [...]}`.

The frontend falls back to its own choice (the candidate with the fewest
requests it has in flight) when the router does not answer a `route` within
its deadline (default 50 ms beyond any hold the router announced) or the
socket is down.

The router reaches every daemon at the address given in `--daemons`
(`ADDR`, or `ADDR=PEER_ADDR` when it must use another address than the
daemons use for each other, e.g. loopback for its own node); gather
sources name daemons by `PEER_ADDR`. A daemon only accepts peer
connections from loopback or its configured `--peers` IPs.

## Offline evaluation

The placement core is a pure library over the cluster view, so the same code
runs in the service and in `kvpool-router-sim`, which replays a request trace
(`requests.jsonl` of `session_replay.py`) against a model of 8 replicas
(prefill queue at the measured rate, GPU LRU, pool load costs, NIC capacity).
A policy change is accepted only if the replay improves TTFT and keeps
per-request decode speed.
