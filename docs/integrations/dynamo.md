# Frontend integration: `kvpool_dynamo`

The placement plugin lives in `adapters/kvpool-dynamo` (package
`kvpool_dynamo`). It depends only on `kvpool` and imports neither Dynamo nor
vLLM. A Dynamo frontend calls it to choose the worker instance for each
request. The full API, the attribute conventions and the metrics are in the
adapter's [README](../../adapters/kvpool-dynamo/README.md).

## What the frontend does

A frontend that uses kvpool for placement has to:

1. **Prepare the prompt.** Render the prompt and tokenize it before placement,
   and collect the multimodal items with their content hashes and placeholder
   ranges.
2. **Place the request.** Ask `kvpool_dynamo.Placer` for an instance among the
   instances it can currently reach.
3. **Send the request** to that instance (for example with Dynamo's
   `direct()` routing), with the DP rank the placement returns.
4. **Report the lifecycle.** Call `started` at the first token,
   `observe_reused` with the number of cached tokens the worker reports, and
   `finished` with the outcome.

Typical settings to expose in a frontend:

| Setting | Typical default | Meaning |
| --- | --- | --- |
| Router endpoints | empty | Comma-separated in priority order (`/path`, `label:/path`, `host:port`); later entries are standbys. Empty means local placement |
| Schema file | — | The schema JSON the workers use. With it, the frontend computes keys locally, once per request |
| Schema name | — | Only the schema's name; the router computes the keys and returns them in its decision |
| Router timeout | 50 ms | How long to wait beyond any hold the router announced before the fallback places the request |
| Failover threshold | 2 | Consecutive timeouts before switching to the next endpoint |
| Route threads | 128 | A dedicated thread pool for waiting on routing decisions; a held request occupies one thread |

When router endpoints are configured, either the schema file or the schema
name must be given.

## Placer

```python
placer = kvpool_dynamo.Placer(endpoints, schema=kvpool.Schema.from_json(text),
                              timeout_ms=50, failover_after=2,
                              endpoint="dynamo.backend.generate", route_threads=128)
p = await placer.place(attempt_id, instance_ids, tokens=prompt, tenant=engine_salt,
                       lora=(name, path), media=[MediaSpan(offset, length, mm_hash)], session=sid)
placer.started(attempt_id); placer.observe_reused(attempt_id, worker_cached_tokens)
placer.finished(attempt_id, "completed" | "failed" | "cancelled")
```

`place()` always returns one of `instance_ids`, and `p.source` says how it was
chosen:

| `source` | Meaning |
| --- | --- |
| `"router"` | The router chose the instance; `cached` is its estimate per tier |
| `"fallback"` | The router timed out, rejected the request or was unreachable. The SDK's `Fallback` (default `kvpool.LeastInflight`) chose among the candidate replica names |
| `"local"` | There were no usable candidate names and no router, or the router chose a replica this frontend cannot reach. A request the router placed but the frontend does not use is reported to the router as `cancelled` at once |

### Mapping replica names to instances

- **Worker side.** When a worker registers its replica, `ReplicaSpec.attrs`
  must carry:
  - `dynamo.instance_id`, the Dynamo instance id;
  - `dynamo.namespace`, `dynamo.component` and `dynamo.endpoint`;
  - with DP > 1, also `dynamo.dp_rank` and `dynamo.dp_size`.

  The instance id is known only once the Dynamo worker is running, so the
  worker must merge it into the replica attrs before it creates the engine.
  `kvpool_dynamo.replica_attrs()` builds the Dynamo part of the attrs.
- **Router.** The router returns the attrs unchanged in every decision.
- **Frontend side.** `LearnedDirectory` learns `name → (instance, rank)` from
  the decisions. Once every instance the frontend can reach has been learned,
  requests carry the exact candidate names. Until then they carry no
  candidates: the router introduces new replicas, and the plugin checks that
  their instance is reachable.

### Cancellation and threads

- If the coroutine is cancelled during a route, the plugin calls
  `finished(id, "cancelled")` automatically when the decision arrives.
- `finished` on a request that is still held makes the router end that route
  (`Gone`), with no fallback.
- Give the plugin its own thread pool (`route_threads` or `executor`) so that
  held routes do not use up the default pool of `asyncio.to_thread`.

## Keys and cache identity

- **Tenant.** The cache salt exactly as the engine sees it. If the worker
  rewrites the salt (for example by adding a prefix), use the rewritten form.
- **Adapter.** `lora_name ‖ "\0" ‖ lora_path`.
- **Multimodal.** Each full block of the route group that overlaps a
  multimodal item's placeholder range gets the extra
  `combine_extra([mm_hash, i64le(offset of the item relative to the block
  start), ...])`. The core's `kvpool.multimodal_block_extras` implements this
  rule, and it matches the engine side bit for bit.
- **Uncacheable requests.** These are sent with `cacheable=False` and placed
  by load only:
  - any multimodal item lacks a content hash;
  - a multimodal request when only the schema name, and not the block size, is
    known;
  - a request without tokens.
- **Accounting.** Billing and the `cached_tokens` of the usage should follow
  what the worker reports it actually reused. `Placement.cached` is for
  observation only; `observe_reused` compares the two
  (`kvpool_dynamo_cached_tokens_*`).

## Observability

- **Metrics.** `Placer.stats()` returns a flat `series → value` map that
  combines the SDK router client's metrics (`kvpool_sdk_route_*`,
  `kvpool_sdk_router_*`) and the plugin's own (`kvpool_dynamo_*`). The names
  are in [metrics.md](../metrics.md).
- **Logs.** The plugin's loggers are `kvpool_dynamo.*`. When `kvpool` is
  imported, the SDK's native logs are bridged to Python `logging` as
  `kvpool.sdk.*` (`kvpool.init_logging`; the level defaults to `KVPOOL_LOG`).

## Tests

`adapters/kvpool-dynamo/tests` use `kvpool_dynamo.testing.FakeRouter`, a fake
router that speaks the v2 wire protocol. They cover:

- local keys, multimodal extras and uncacheable requests;
- candidate learning;
- fallback on timeout and on an unreachable router, and an injected fallback;
- holds and cancellation;
- failover between endpoints;
- the metrics registry check.
