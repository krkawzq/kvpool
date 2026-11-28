# kvpool-dynamo (Dynamo frontend adapter)

This is a placement plugin for Dynamo frontends. It depends on `kvpool` at the
same version and imports neither Dynamo nor vLLM. A frontend calls it to pick
the worker instance for each request; see
[docs/integrations/dynamo.md](../../docs/integrations/dynamo.md) for the
integration as a whole.

## Structure

| Module | Contents |
|---|---|
| `placement` | `Placer`: builds a `kvpool.RouterClient`; `place()` builds the `RouteRequest` and maps the `RouteDecision` to a Dynamo instance; `started` / `finished` / `observe_reused`; `stats()` |
| `directory` | Replica names ↔ Dynamo instances: `replica_attrs()` (filled in on the worker side), `parse_attrs()`, `LearnedDirectory` (the default), and the `ReplicaDirectory` protocol (replaceable) |
| `identity` | Cache identity rules shared with the engine side: `tenant_bytes`, `adapter_id`, `block_extras`, `MediaSpan` |
| `testing` | A fake router in Python (v2 wire protocol over a Unix socket), for this package's tests and for frontend tests; needs `msgpack` |

## Usage

```python
placer = kvpool_dynamo.Placer(
    ["n0:/tmp/kvpool-router.sock", "n1:7710"],   # primary, standby
    schema=kvpool.Schema.from_json(text),          # or only the schema name
    timeout_ms=50, failover_after=2,
    endpoint="dynamo.backend.generate",
    route_threads=128,                             # dedicated pool; or executor=...; with neither, kvpool.aio.route (default executor)
)
p = await placer.place(attempt_id, instance_ids, tokens=prompt, tenant=engine_salt,
                       lora=(name, path), media=[MediaSpan(offset, length, mm_hash)],
                       session=session_id)
# p.instance_id / p.dp_rank → Dynamo direct(); p.cached (router estimate); p.keys
placer.started(attempt_id)                      # first token
placer.observe_reused(attempt_id, worker_cached_tokens)
placer.finished(attempt_id, "completed" | "failed" | "cancelled")
```

`place()` always returns one of `instance_ids`:

- **`source="router"`**: the router chose; `cached` is its estimate per tier.
- **`source="fallback"`**: the router timed out, rejected the request or was
  unreachable. The SDK's `Fallback` (default `kvpool.LeastInflight`; any
  `kvpool.Fallback` can be injected) chose among the candidate replica names.
  Candidates are sent in random order, so ties are broken at random.
- **`source="local"`**: there were no usable candidate names and no router,
  or the router chose a replica this frontend cannot reach. The request goes
  to the instance with the fewest requests in flight from this frontend, with
  ties broken at random. A request that the router placed but the frontend
  does not use is reported to the router as `cancelled` at once.

**Threads.**

- A held route occupies a thread until the router answers. Give the plugin
  its own thread pool (`route_threads` or `executor`) so that it does not
  crowd out the default pool of `asyncio.to_thread`.
- `RouteRequest`s for long prompts (≥ 16384 tokens by default) are also built
  in that pool.
- If the coroutine is cancelled during a route, the plugin calls
  `finished(id, "cancelled")` automatically when the decision arrives.

## Keys and cache identity

- **Where keys are computed.** Given a `kvpool.Schema`,
  `RouterClient(schemas=[schema])` computes the route group's keys locally on
  the frontend, so the router does not hash, and `Placement.keys` returns
  them. Given only the schema name, the router computes the keys and returns
  them in its decision.
- **Tenant**: the engine's cache salt, in exactly the form the engine sees.
  If the worker rewrites the salt (for example by adding a prefix), pass the
  rewritten form.
- **Adapter**: `lora_name ‖ "\0" ‖ lora_path`.
- **Multimodal.**
  - Each full block of the route group that overlaps a multimodal item's
    placeholder range gets the extra `combine_extra(parts)`.
  - `parts` lists, for each overlapping item in prompt order (ascending
    offset; equal offsets in request order), the item's content hash (vLLM
    `mm_hash`, UTF-8) and the item's offset relative to the block start (an
    8-byte little-endian signed integer).
  - This corresponds to vLLM's own extra block hash key
    `("mm", mm_hash, offset - block_start)`.
  - The rule is implemented by the core's `kvpool.multimodal_block_extras`.
    `block_extras` only converts `MediaSpan`s to items, and returns `None`
    (the whole prompt cannot be keyed) when an item lacks a content hash.
- **Uncacheable requests.** Requests that cannot be keyed are sent with
  `cacheable=False` and placed by load only:
  - any multimodal item lacks a content hash;
  - a multimodal request when only the schema name, and not the block size
    (`block_tokens`), is known;
  - a request without tokens (for example, prompt embeddings).
- **The engine side must use the same rule.** Otherwise the frontend's keys do
  not match the daemon's. If the frontend sends the worker `mm_hash or
  identifier`, the worker should use `mm_feature.mm_hash` (the identifier
  without a LoRA prefix) as the content hash.

## Replica names ↔ Dynamo instances (published by the worker)

Replica names (for example `n0/r1`) are assigned by the deployment and survive
restarts, while a Dynamo instance id changes every time the worker starts. The
`ReplicaSpec.attrs` a worker registers its replica with provide the mapping,
and the router returns them unchanged with every decision:

| Attr | Value | Required |
|---|---|---|
| `dynamo.instance_id` | `Endpoint.connection_id()`, in decimal (`0x` hexadecimal is accepted too) | Yes |
| `dynamo.namespace`, `dynamo.component`, `dynamo.endpoint` | The three parts of the endpoint path the instance serves (for example `dynamo` / `backend` / `generate`) | Recommended: the frontend uses them to ignore replicas of other endpoints. With only `dynamo.endpoint`, the full path is compared |
| `dynamo.dp_rank` | The replica's DP rank | When DP > 1 |
| `dynamo.dp_size` | Number of replicas the instance registers (its local DP size), default 1 | When DP > 1 |

**Where the attrs come from.**

- **Deployment.** The deployment puts the replica name, the node name and the
  static attrs (for example `dynamo.namespace/component/endpoint`) into the
  worker's engine configuration. With the vLLM adapter, these are
  `kvpool_replica_name`, `kvpool_node_name` and `kvpool_replica_attrs` in
  `kv_connector_extra_config`.
- **Worker runtime.** `dynamo.instance_id` is known only once the Dynamo
  worker is running, so the worker must merge it (and the DP rank) into the
  replica attrs before it creates the engine. The engine adapter passes them
  unchanged to `ReplicaSpec.attrs`.
- **Helper.** `kvpool_dynamo.replica_attrs(instance_id,
  "ns.component.endpoint", dp_rank=..., dp_size=...)` builds the Dynamo part
  of the attrs.

**`LearnedDirectory`** learns `name → (instance, rank)` from router decisions:

- Once every instance this frontend can currently reach is fully learned
  (number of names ≥ `dynamo.dp_size`), requests carry the exact candidate
  names. Until then they carry no candidates (any replica), the router
  introduces new replicas, and the plugin checks that their instance is
  reachable.
- When a name re-registers with a new instance, or an instance changes its
  name, the old mapping is replaced. `retain(instances)` drops instances that
  have deregistered.
- `directory.publish(name, attrs)` can pre-populate it from another source
  (for example Dynamo discovery metadata), or you can inject your own
  `ReplicaDirectory`.

## Observability and accounting

- **Accounting.** Billing and the `cached_tokens` of the usage should follow
  the tokens the worker reports it actually reused. The engine side makes
  sure that figure includes tokens from the GPU and from every kvpool tier.
  `Placement.cached` is for observation only.
- **Metrics.** `observe_reused(id, n)` compares the router's estimate with the
  worker's actual value and feeds the metrics below. `Placer.stats()` returns
  the SDK's metrics (`kvpool_sdk_route_*` and `kvpool_sdk_router_*`, that is
  `RouterClient.stats()`) together with this plugin's, in the SDK's flat
  `series → value` format:

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `kvpool_dynamo_placements_total` | counter | `source` (`router` / `fallback` / `local`) | Placements |
| `kvpool_dynamo_lookups_total` | counter | `result` (`ok` / `error`) | `Placer.lookup` calls |
| `kvpool_dynamo_route_misses_total` | counter | `reason` (`unknown_replica` / `unreachable_replica`) | The router chose a replica this frontend cannot use |
| `kvpool_dynamo_uncacheable_total` | counter | `reason` (`media_without_hash` / `media_without_schema` / `no_tokens` / `caller`) | Requests sent with `cacheable=False` |
| `kvpool_dynamo_reuse_compared_total` | counter | | Router decisions with an actual worker value to compare |
| `kvpool_dynamo_cached_tokens_total` | counter | `source` (`router` / `worker`) | Estimated and actually reused tokens of those requests |
| `kvpool_dynamo_cached_tokens_error_total` | counter | `direction` (`over` / `under`) | Tokens by which the estimate exceeded / fell short of the actual reuse |
| `kvpool_dynamo_inflight` | gauge | | Placed and not yet finished |
| `kvpool_dynamo_directory_replicas` | gauge | | Replicas learned |

## Tests

```sh
pytest adapters/kvpool-dynamo/tests   # needs the kvpool wheel installed and msgpack
```

The tests run the real `RouterClient` against `kvpool_dynamo.testing.FakeRouter`.
They cover:

- local keys, multimodal extras and uncacheable requests;
- candidate learning;
- fallback on timeout and on an unreachable router, and an injected fallback;
- holds and cancellation;
- failover between endpoints;
- the metrics.

## Out of scope

This plugin does not implement a routing policy, keep a cache view, or compute
any hash other than the key rule. Hashes for billing belong to the serving
stack's billing service.
