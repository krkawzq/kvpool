# Mapping SGLang HiCache L3 storage onto kvpool

kvpool does not ship an SGLang adapter. This document shows how SGLang's
HiCache L3 storage interface maps onto the kvpool public API, and the
end-to-end tests check the mapping with a mock implementation
(`tests/e2e/hicache_kvpool.py`, `tests/e2e/test_sglang_hicache.py`).

It is based on these SGLang sources:

- `python/sglang/srt/mem_cache/hicache_storage.py`: `HiCacheStorage`,
  `HiCacheStorageConfig`, `HiCacheStorageExtraInfo`, `PoolTransfer`;
- `python/sglang/srt/managers/cache_controller.py`: prefetch, backup, TP
  synchronization;
- `python/sglang/srt/mem_cache/utils.py`: page hashes.

Check them against the SGLang version you integrate with.

## 1. Summary

- **Every `HiCacheStorage` method can be implemented with the public API
  alone**, that is a worker `CacheSession` plus its `PoolHandle`, **with no
  change to the core**. The mock implementation is pure Python and runs
  against a real daemon. It covers:
  - `exists`, `get`, `set` and their `batch_*` forms;
  - the zero-copy `batch_get_v1` / `batch_set_v1`;
  - MLA with a single writing rank;
  - TP alignment of hit lengths with `all_reduce(MIN)`;
  - the `best_effort` and `wait_complete` prefetch policies across nodes;
  - treating an unreachable daemon as a miss.
- **Four semantic differences** need attention:
  - the key rule (§3);
  - page size and layout (§4);
  - how the host pool is shared, and what "zero-copy" means (§6);
  - on writes, "already present" and "no space" are reported only as counts,
    not per key (§5.3).
- **Routing** (`RouterClient`, GPU events) also needs no core change, provided
  the frontend uses SGLang's page hashes as keys and passes them as
  `RouteRequest(keys=..., group=...)` (§8).

## 2. How SGLang calls the L3 store

| Situation | SGLang call | Notes |
| --- | --- | --- |
| Hit query | Prefetch thread `_storage_hit_query` → `batch_exists(hashes[i:i+128], extra_info)` | Returns the number of leading pages that exist; queries 128 pages at a time and stops at the first incomplete batch |
| TP alignment | `_sync_prefetch_hit_query`: `all_reduce(MIN)` over hit token counts | Every rank takes the shortest hit, so all ranks read the same number of pages |
| Read | `_page_transfer` → `page_get_func`: zero-copy backends use `batch_get_v1(keys, host_indices)`, others `batch_get(keys, dummy_pages)` followed by a copy into the host pool | Stops at the first failed page; the completed token count is reduced again with `all_reduce(MIN)` (`_reduce_prefetch_ack`) |
| Prefetch termination | `operation.mark_terminate()`; policies `best_effort` / `wait_complete` / `timeout` (`--hicache-storage-prefetch-policy`) | `best_effort` may stop as soon as the request is scheduled and uses what has arrived; `wait_complete` waits for everything; `timeout` stops after a timeout |
| Write | Backup thread `_page_backup` → `batch_set_v1(keys, host_indices)` or `batch_set(keys, pages)` | Only the `is_storage_writer` rank writes (rank 0 for MLA; otherwise each rank writes its own head shard) |
| Auxiliary pools | `batch_exists_v2 / batch_get_v2 / batch_set_v2(PoolTransfer)` | Sidecar pools such as Mamba, SWA or indexer; `hit_policy` is `all_pages` or `trailing_pages` |

## 3. Key rule

| Aspect | SGLang | kvpool | Mapping |
| --- | --- | --- | --- |
| Form | Page hash: a hex SHA-256 string, chained (`get_hash_str(tokens, prior_hash)`), with a namespace seed from `extra_key` / `cache_salt` | A 16-byte `BlockKey`, `xxh3_128(ns ‖ parent ‖ tokens ‖ extra)`, computed only by the SDK ([contract](../contract.md) §2.1) | **Opaque keys**: `key = sha256_bytes[:16]`; if that is all zeros, set the first byte to 1 so that the key is not 0. The daemon treats keys as opaque 128-bit values, and `parents` gives the chain |
| Chain and parents | Keys come in chain order; `extra_info.prefix_keys` holds every page hash before the batch | The `parents` of `reserve(keys, parents)` run parallel to `keys` | Within a batch, a page's parent is the previous key; the first page's parent is `prefix_keys[-1]` (0 if there is none) |
| Rank dimension | Without MLA, the legacy keys carry a `tp_config_suffix` (each rank stores its own head shard); with MLA all ranks share keys | One key, one slot; a PerRank group needs all sections of a slot to be reserved and committed at once | Without MLA: `key = sha256(hash ‖ "tp:r/R")[:16]`. Each rank reserves and commits its own keys, in a group of `Replicated{ranks: 1}` with `bytes_per_block` set to one rank's page bytes. PerRank groups are not used because the ranks call `HiCacheStorage` independently, with no point of coordination |
| Isolation | Model name and configuration suffix | Different schema fingerprints never share; a mismatch is rejected at `hello` | Derive the schema fingerprint from the model, quantization, KV layout, `page_size` and (without MLA) `tp_size` |
| Multimodal | `extra_key` goes into the namespace seed | Per-block `extra` hashes | Already absorbed by SGLang's page hashes; no extras on the kvpool side |

One difference follows from this. On this path, kvpool's "keys are computed
only by the SDK" does not hold, because the keys come from SGLang's hashes.
That is harmless for L3 alone, since the daemon never interprets keys. For
router prefix matching, see §8.

## 4. Page size and layout

- **Sizes.**
  - `page_size` (in tokens) must equal the group's `block_tokens`
    (`GroupSpec.block_tokens` can override the schema default).
  - `bytes_per_block` is all the bytes of one page: K and V of every layer, or
    the MLA latent.
  - A kvpool slot holds the page data from offset 0, followed by the 512-byte
    header ([contract](../contract.md) §2.5).
- **SGLang host pool layouts.**
  - With `page_first` or `page_first_direct`, a page is contiguous in the
    host pool, so `batch_get_v1` / `batch_set_v1` move it with a single
    `memcpy`.
  - With `layer_first`, a page is scattered across layers. Only
    `get_data_page` / `set_from_flat_data_page` (where SGLang packs the page
    itself) work, which corresponds to `batch_get` / `batch_set`.

  kvpool does not care about the layout inside a page. It only requires that
  readers and writers of one schema use the same layout, so include the
  layout in the fingerprint.
- **Unified suffixes.** `HiCacheStorageConfig.unified_suffixes` (unified keys
  per layer or head chunk) gives each chunk its own key. That amounts to
  splitting a page into smaller blocks and needs a separate group whose
  `bytes_per_block` is the chunk size. This mapping does not cover it.
- **MLA** (`is_mla_model`, or `rank_replicated`).
  - Pages are identical on every rank, and only the `is_storage_writer` rank
    (rank 0) writes; the other ranks' `set` returns success directly.
  - All ranks read the same keys. kvpool slots can be pinned for reading by
    many sessions at once.

## 5. Method by method

| `HiCacheStorage` | kvpool | Notes |
| --- | --- | --- |
| `__init__(storage_config)` | `CacheSession.connect(socket, schema, "worker", numa=...)`; `sess.pool()` returns the `PoolHandle` | One worker session per TP rank, on the NUMA node of that rank's GPU. An unreachable daemon gives a detached session, not an exception |
| `register_mem_pool_host(host_pool)` | Record the SGLang host pool's base address and `page_bytes` | Validation only: the page size must equal `bytes_per_block` |
| `batch_exists(keys, extra_info)` | `sess.query(group, keys, prefetch=True, notify=tag)` → `ready + pending` | `pending` counts only admitted disk promotions and remote pulls, so the promise of existence can be kept. The query itself starts the prefetch, which gives L3 a built-in prefetch stage |
| `exists(key)` | Same, with one key | |
| `batch_get_v1(keys, host_indices)` | Wait for `query_ready{tag}` (on `wakeup_fd`) according to the policy → `acquire(keys)` → `memcpy(slot address → host page)` for the first `lease.ready` slots → check that the lease is not lost → `release` | Returns per-page success, false from the first page that is not ready (matching SGLang's "stop at the first failure"). If the lease expired or was lost with the session during the copy (`lease_state().lost`), the whole batch is discarded |
| `batch_get(keys, target_locations)` / `get` | Same, into the caller's buffers | Misses are `None` |
| `batch_set_v1(keys, host_indices)` | `reserve(keys, parents)` → `memcpy(host page → slot)` for keys that got a slot → `commit` | Returns per-page success; pages without a slot are judged by `Reservation.present` / `full` (§5.3). On commit, the daemon writes the slot header and crc32c and publishes |
| `batch_set(keys, values)` / `set` | Same, from the caller's pages | |
| `batch_exists_v2 / batch_get_v2 / batch_set_v2` | One kvpool group per sidecar pool (`PoolName.MAMBA / SWA / INDEXER`): a State group, or a Sliding group | `all_pages` is the same page-by-page chain; `trailing_pages` needs only the last pages, which matches a `Sliding{window}` group. `kv_hit_pages` is the minimum over pools, as with a multi-group query in kvpool |
| `clear()` | Not provided | The daemon owns eviction; an L3 client cannot delete other clients' blocks |
| `close()` | `sess.close()` | Closing the session releases all its pins and reservations |
| `get_stats()` | `sess.stats()` (`kvpool_sdk_*`) plus the adapter's own hit counters | |

### 5.1 Prefetch policies

| Policy | kvpool side |
| --- | --- |
| `best_effort` | No waiting: `batch_get` calls `acquire` directly and takes only the prefix that is ready now. Pending blocks keep filling into the local host pool in the background, so the next query hits them |
| `wait_complete` | Wait for `query_ready{tag}` (the daemon pushes it after at most `--query-notify-timeout-ms`, default 10 s), then `acquire` |
| `timeout` | Wait for `query_ready{tag}` for at most SGLang's prefetch timeout, then take what is ready, as with `best_effort` |

When `operation.is_terminated()`, return the part that is done. Unused
pending blocks need no cleanup, because daemon fills belong to no session.

### 5.2 TP alignment (`all_reduce(MIN)`)

The ranks' sessions query and read independently, so their hit counts can
differ: without MLA every rank has different keys, and a block may be evicted
or a pull rejected during one rank's query. SGLang reduces with `MIN` after
the hit query and again after the read, so kvpool needs no coordination. Each
rank reads only the pages within the minimum, and pins and releases its own
leases.

The test `test_tp_ranks_agree_on_the_minimum_hit` covers both cases:

- **MLA**: rank 0 writes, and both ranks read the same 6 pages.
- **Without MLA**: rank 1 stored only 4 pages, so both ranks take 4.

### 5.3 "Already present" and "no space" on writes

A `None` in `Reservation.slots` has one of two causes. The key may already
exist (or be in the middle of being written by someone else), or the pool may
have no space. `Reservation.present` and `Reservation.full` count each cause
([contract](../contract.md) §4.4).

An L3 `set` should count the first cause as success and the second as
failure. The mapping decides from the counts alone, without an extra query:

- `full == 0`: every key without a slot already exists, so the whole batch
  succeeded.
- `full > 0`: every key without a slot is reported as failed. This is exact
  only when `present == 0`. When both causes occur in one batch, the counts
  cannot be attributed to individual keys, so pages that do exist are also
  reported as failed.

  SGLang may then write those pages again. The second `reserve` counts them
  as `present`, so the outcome is still correct; it only costs one more
  `reserve`.

A per-slot reason on `Reservation` would make mixed batches exact. It is not
required.

## 6. Host pool sharing and zero-copy

- **Two separate memories.** SGLang's L2 host pool (`HostKVCache`) is memory
  that SGLang allocates itself. kvpool's host pool is the daemon's memfd,
  mapped into the process by the worker session (`PoolHandle.slot_addr`).
  - On the L3 path, `batch_get_v1` / `batch_set_v1` are therefore one
    host-to-host `memcpy` between a kvpool slot and an SGLang host page.
  - No data goes through the daemon, and no RPC moves data.
  - SGLang's "zero-copy interface" means that the backend writes the host
    pool directly, without an intermediate tensor, and that still holds.
- **Removing the copy.** Saving that copy would take either making kvpool
  slots the L2 itself, or using `TransferEngine` to move data directly
  between kvpool slots and the GPU, bypassing SGLang's L2. Both require
  changes to SGLang's HiCache controller.
- **Sharing.** Several SGLang instances on one node share a single kvpool
  host pool, one session per instance. Across nodes, data moves by the
  daemons' RDMA pulls. SGLang's L2 pools stay private.
- **NUMA.** A session declares `numa` at `hello`, and writes land in that
  NUMA partition. Each SGLang rank should connect with the NUMA node of its
  GPU.

## 7. Failures and lifecycle

| Situation | kvpool behaviour | What SGLang sees |
| --- | --- | --- |
| Daemon unreachable or restarting | The session is detached; every call returns a miss (`status="detached"`); it reconnects in the background | `batch_exists` returns 0, `get` returns `None`, `set` returns `False`; no exceptions |
| Daemon restart (new epoch) | On disconnect, every lease and reservation is lost with `gone`; after reconnecting, `pool()` returns a new `PoolHandle` | The adapter takes `sess.pool()` before each read or write and gives up when its epoch differs from the lease's or reservation's |
| Lease expiry | The session marks it `lost="expired"` locally, by TTL | Checked after the read; a lost lease discards the whole batch |
| Remote block only on the peer's disk | The source promotes it first, then it is pulled ([contract](../contract.md) §4.5) | Transparent to `batch_exists`; shows up as pending |

## 8. Routing and GPU events (optional)

- **Key input.** `RouterClient.route(RouteRequest(id, schema, keys=...,
  group=...))` accepts keys, and the router does not need to know how they
  were computed. If the frontend computes page hashes with the same
  `get_hash_str` chain as SGLang and converts them as in §3, they match the
  keys written through L3.
- **GPU view.** SGLang's KV events (BlockStored / BlockRemoved, carrying page
  hashes) are converted as in §3 to `GpuEvent.stored(group, parent, keys)` /
  `removed`, and reported through the session's `report`. On
  `gpu_resync_requested`, report a `GpuEvent.snapshot`. This needs a
  scheduler session with a `ReplicaSpec`, separate from the L3 worker
  sessions.
- **Without SGLang hashes.** If the frontend cannot compute SGLang's hashes
  and keys requests from tokens with the kvpool rule, the router's prefix
  matching does not line up with the L3 keys. Only load-based placement is
  then possible, which is the same as `cacheable=False`.

## 9. Summary table

| Category | Items |
| --- | --- |
| No core change needed | Every `HiCacheStorage` method; the three prefetch policies; MLA with a single writer; TP `MIN` alignment; cross-node hits (a query also pulls); disk-tier hits (a query also promotes); misses on failure; key input and GPU events for the router |
| Semantic differences to handle in the adapter | Keys come from SGLang's hashes, not the SDK (§3). Without MLA, use per-rank keys instead of PerRank groups (§3). `page_size` must equal `block_tokens`, the page bytes must equal `bytes_per_block`, and the layout belongs in the fingerprint (§4). An L3 read or write is one host-to-host copy (§6). `clear` is not provided |
| Optional improvement | A per-slot reason on `Reservation`, so mixed batches are exact (§5.3) |
