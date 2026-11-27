/*
 * libkvpool — C ABI of the kvpool v2 client SDK and transfer engine.
 *
 * Built from crates/kvpool-sdk (cdylib/staticlib); the transfer engine part
 * (kvpool_engine_*) is present when built with the `cuda` feature.
 *
 * Conventions
 *  - Every function returning kvpool_status_t returns KVPOOL_OK on success.
 *    On failure, kvpool_last_error() returns a thread-local message valid
 *    until the next call on the same thread.
 *  - Cache calls (query, acquire, reserve) do not fail for transient
 *    conditions: they return KVPOOL_OK and report the outcome in the result's
 *    `status` field (KVPOOL_TIMEOUT, KVPOOL_DETACHED, KVPOOL_BUSY, ...),
 *    with zero counts.
 *  - Keys are 16-byte little-endian 128-bit values (kvpool_key_t).
 *  - Pointers and CUDA streams are passed as uint64_t.
 *  - Handles are thread-safe; a handle must not be used after its free/close.
 *  - Output arrays are caller-allocated with a capacity; a too-small buffer
 *    yields KVPOOL_BUFFER_TOO_SMALL with the required length in *out_len.
 *  - Complex records (load reports, replica specs, GPU events) are passed as
 *    MessagePack bodies with the field names of the wire protocol
 *    (crates/kvpool-proto, docs/v2/contract.md).
 */
#ifndef KVPOOL_H
#define KVPOOL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KVPOOL_VERSION_MAJOR 2
#define KVPOOL_VERSION_MINOR 0
#define KVPOOL_VERSION_PATCH 0
#define KVPOOL_PROTO_MAJOR 2

typedef enum kvpool_status {
    KVPOOL_OK = 0,
    KVPOOL_BUSY = 1,
    KVPOOL_OVERLOADED = 2,
    KVPOOL_GONE = 3,
    KVPOOL_EXPIRED = 4,
    KVPOOL_EPOCH_CHANGED = 5,
    KVPOOL_SCHEMA_MISMATCH = 6,
    KVPOOL_VERSION_MISMATCH = 7,
    KVPOOL_BAD_REQUEST = 8,
    KVPOOL_UNSUPPORTED = 9,
    KVPOOL_INTERNAL = 10,
    KVPOOL_TIMEOUT = 100,
    KVPOOL_DETACHED = 101,
    KVPOOL_CLOSED = 102,
    KVPOOL_SKIPPED = 103,
    KVPOOL_INVALID_ARGUMENT = 104,
    KVPOOL_BUFFER_TOO_SMALL = 105,
    KVPOOL_CUDA_ERROR = 106,
    KVPOOL_STAGING_EXHAUSTED = 107
} kvpool_status_t;

typedef struct kvpool_key {
    uint8_t bytes[16];
} kvpool_key_t;

const char *kvpool_status_str(kvpool_status_t status);
const char *kvpool_last_error(void);
const char *kvpool_version(void);

/* ---- schema ------------------------------------------------------------ */

typedef enum kvpool_group_kind {
    KVPOOL_GROUP_FULL = 0,
    KVPOOL_GROUP_SLIDING = 1,
    KVPOOL_GROUP_STATE = 2
} kvpool_group_kind_t;

typedef enum kvpool_replication {
    KVPOOL_REPLICATED = 0,
    KVPOOL_PER_RANK = 1
} kvpool_replication_t;

typedef struct kvpool_group_spec {
    uint32_t id;
    kvpool_group_kind_t kind;
    uint32_t window_tokens;      /* KVPOOL_GROUP_SLIDING only */
    uint64_t bytes_per_block;
    kvpool_replication_t replication;
    uint32_t ranks;
    uint32_t cacheable;          /* 0 or 1 */
    uint32_t block_tokens;       /* 0: the schema's */
} kvpool_group_spec_t;

typedef struct kvpool_schema {
    const char *name;
    uint64_t fingerprint;
    uint32_t block_tokens;
    uint32_t min_useful_hit_tokens;
    const kvpool_group_spec_t *groups;
    size_t n_groups;
} kvpool_schema_t;

/* ---- keys ---------------------------------------------------------------- */

typedef struct kvpool_block_extra {
    uint32_t block;              /* absolute block index in the sequence */
    kvpool_key_t hash;           /* 16-byte content hash */
} kvpool_block_extra_t;

/* ns = H(fingerprint, group_id, tenant_salt, adapter_id); adapter may be NULL. */
uint64_t kvpool_namespace(uint64_t fingerprint, uint32_t group_id,
                          const uint8_t *tenant_salt, size_t tenant_len,
                          const uint8_t *adapter_id, size_t adapter_len);

/* Keys of the full blocks of `tokens`, continuing the chain after `parent`
 * (NULL to start) which already has `first_block` blocks. `extras` sorted by
 * strictly increasing block. Writes min(n_tokens / block_tokens, ...) keys. */
kvpool_status_t kvpool_chain_keys(uint64_t ns, const kvpool_key_t *parent, uint32_t first_block,
                                  const uint32_t *tokens, size_t n_tokens, uint32_t block_tokens,
                                  const kvpool_block_extra_t *extras, size_t n_extras,
                                  kvpool_key_t *out, size_t out_cap, size_t *out_len);

/* Content hash of several parts (length-prefixed), for kvpool_block_extra_t. */
void kvpool_combine_extra(const uint8_t *const *parts, const size_t *lens, size_t n_parts, kvpool_key_t *out);

/* ---- cache session ------------------------------------------------------- */

typedef struct kvpool_session kvpool_session_t;

typedef enum kvpool_role {
    KVPOOL_ROLE_SCHEDULER = 0,
    KVPOOL_ROLE_WORKER = 1
} kvpool_role_t;

typedef struct kvpool_session_config {
    const char *socket_path;
    const kvpool_schema_t *schema;
    kvpool_role_t role;
    const char *client_name;
    int32_t numa;                       /* -1: unknown */
    uint32_t default_deadline_us;       /* 0: 5000 */
    uint32_t connect_timeout_ms;        /* 0: 1000 */
    uint32_t reconnect_backoff_max_ms;  /* 0: 1000 */
    uint32_t lease_ttl_ms;              /* 0: 30000 */
    uint32_t reservation_ttl_ms;        /* 0: 30000 */
    const uint8_t *replica_msgpack;     /* ReplicaSpec, or NULL */
    size_t replica_len;
    uint32_t want_pool;                 /* workers: map the pool */
    uint32_t populate;                  /* workers: the daemon touches every pool page before hello completes */
    /* Workers: 1 maps the pool without MAP_POPULATE. By default the mapping
     * of the first connection attempt is populated so first transfers do not
     * fault per page; this costs time proportional to the pool size, which
     * kvpool_session_connect waits for beyond connect_timeout_ms.
     * Reconnections never populate (the transfer engine prefaults). */
    uint32_t no_map_populate;
    /* A synchronous call waits its deadline plus this per key of the round
     * trip, the extension capped at max(deadline, max_deadline_us). */
    uint32_t deadline_per_key_ns;       /* 0: 5000 */
    uint32_t max_deadline_us;           /* 0: 50000 */
} kvpool_session_config_t;

typedef enum kvpool_session_state {
    KVPOOL_SESSION_CONNECTING = 0,
    KVPOOL_SESSION_CONNECTED = 1,
    KVPOOL_SESSION_DETACHED = 2,
    KVPOOL_SESSION_CLOSED = 3
} kvpool_session_state_t;

kvpool_status_t kvpool_session_connect(const kvpool_session_config_t *cfg, kvpool_session_t **out);
void kvpool_session_close(kvpool_session_t *s);
kvpool_session_state_t kvpool_session_state(const kvpool_session_t *s, uint64_t *epoch /* nullable */);
int kvpool_session_wakeup_fd(const kvpool_session_t *s);

typedef struct kvpool_tiers {
    uint32_t gpu, host, disk, remote;
} kvpool_tiers_t;

typedef struct kvpool_prefix {
    kvpool_status_t status;
    uint32_t ready;
    uint32_t pending;
    uint32_t eta_ms;
    kvpool_tiers_t tiers;
    /* Non-zero: fills past ready + pending were refused for budget; for this
     * many ms the group's queries are cut before the refused key. */
    uint32_t busy_retry_ms;
} kvpool_prefix_t;

/* deadline_us 0: the session default. */
kvpool_status_t kvpool_session_query(kvpool_session_t *s, uint32_t group, const kvpool_key_t *keys, size_t n_keys,
                                     int prefetch, uint64_t notify, uint32_t deadline_us, kvpool_prefix_t *out);

typedef struct kvpool_lease {
    kvpool_status_t status;
    uint64_t id;
    uint64_t epoch;
    uint32_t ready;
    uint32_t pending;
    uint32_t *slots;      /* caller buffer, capacity slots_cap; ready entries written */
    size_t slots_cap;
} kvpool_lease_t;

kvpool_status_t kvpool_session_acquire(kvpool_session_t *s, uint32_t group, const kvpool_key_t *keys, size_t n_keys,
                                       uint32_t ttl_ms, int notify, uint32_t deadline_us, kvpool_lease_t *inout);
/* Latest local state of a lease (slots as in kvpool_lease_t); KVPOOL_GONE if unknown,
 * the loss reason (e.g. KVPOOL_EXPIRED) in out->status if it was lost. */
kvpool_status_t kvpool_session_lease_state(kvpool_session_t *s, uint64_t lease, kvpool_lease_t *inout);
void kvpool_session_extend(kvpool_session_t *s, uint64_t lease, uint32_t ttl_ms);
void kvpool_session_release(kvpool_session_t *s, uint64_t lease, uint32_t from);

typedef struct kvpool_reservation {
    kvpool_status_t status;
    uint64_t id;
    uint64_t epoch;
    int64_t *slots;       /* caller buffer of n_keys entries; -1 where nothing is reserved */
    uint32_t present;     /* keys without a slot: already present or being written */
    uint32_t full;        /* keys without a slot: no room */
} kvpool_reservation_t;

/* parents[i] is the parent key of keys[i] (the zero key for the first block
 * of a sequence); both arrays have n_keys entries and must not be NULL when
 * n_keys > 0, nor may inout->slots. */
kvpool_status_t kvpool_session_reserve(kvpool_session_t *s, uint32_t group, const kvpool_key_t *keys,
                                       const kvpool_key_t *parents, size_t n_keys, uint32_t ttl_ms,
                                       uint32_t deadline_us, kvpool_reservation_t *inout);
void kvpool_session_commit(kvpool_session_t *s, uint64_t reservation, int ok, const uint32_t *failed, size_t n_failed);
void kvpool_session_touch(kvpool_session_t *s, uint32_t group, const kvpool_key_t *keys, size_t n_keys);
void kvpool_session_pin_prefix(kvpool_session_t *s, uint32_t group, const kvpool_key_t *keys, size_t n_keys, uint32_t ttl_ms);
/* load: LoadReport (may be NULL); gpu_events: array of GpuEvent (may be NULL). */
kvpool_status_t kvpool_session_report(kvpool_session_t *s, const uint8_t *load_msgpack, size_t load_len,
                                      const uint8_t *gpu_events_msgpack, size_t events_len);
kvpool_status_t kvpool_session_flush(kvpool_session_t *s);

typedef enum kvpool_wakeup_kind {
    KVPOOL_WAKEUP_LEASE_UPDATED = 0,
    KVPOOL_WAKEUP_LEASE_LOST = 1,
    KVPOOL_WAKEUP_QUERY_READY = 2,
    KVPOOL_WAKEUP_RESERVATION_LOST = 3,
    KVPOOL_WAKEUP_STATE_CHANGED = 4,
    KVPOOL_WAKEUP_GPU_RESYNC_REQUESTED = 5   /* report a GPU snapshot of every cacheable group */
} kvpool_wakeup_kind_t;

typedef struct kvpool_wakeup {
    kvpool_wakeup_kind_t kind;
    uint64_t id;               /* lease, notify tag or reservation */
    kvpool_status_t reason;    /* for *_LOST */
} kvpool_wakeup_t;

/* Drains up to cap wakeups; *n receives the count. Resets wakeup_fd when all are drained. */
kvpool_status_t kvpool_session_drain_wakeups(kvpool_session_t *s, kvpool_wakeup_t *out, size_t cap, size_t *n);

/* ---- router client ------------------------------------------------------- */

typedef struct kvpool_router kvpool_router_t;

typedef enum kvpool_fallback {
    KVPOOL_FALLBACK_LEAST_INFLIGHT = 0,
    KVPOOL_FALLBACK_RANDOM = 1
} kvpool_fallback_t;

typedef struct kvpool_router_config {
    const char *const *endpoints;  /* "/path", "label:/path" or "host:port" */
    size_t n_endpoints;
    uint32_t timeout_ms;           /* 0: 50 */
    uint32_t failover_after;       /* 0: 2 */
    const char *client_name;
    const kvpool_schema_t *schemas;
    size_t n_schemas;              /* token input of these schemas is keyed locally; other schemas' tokens go to the router */
    kvpool_fallback_t fallback;
    uint32_t probe_interval_ms;    /* 0: 1000; how often endpoints before the active one are probed */
} kvpool_router_config_t;

typedef struct kvpool_route_request {
    const char *id;
    const char *schema;
    const uint8_t *tenant;
    size_t tenant_len;
    const uint8_t *adapter;        /* NULL: none */
    size_t adapter_len;
    const uint32_t *tokens;        /* tokens or keys */
    size_t n_tokens;
    const kvpool_key_t *keys;
    size_t n_keys;
    uint32_t keys_group;
    uint32_t prompt_tokens;
    const kvpool_block_extra_t *extras;
    size_t n_extras;
    int cacheable;
    const char *const *candidates;
    size_t n_candidates;
} kvpool_route_request_t;

typedef struct kvpool_route_decision {
    char replica[65];
    char node[65];
    uint32_t cached_gpu, cached_host, cached_disk, cached_remote;
    uint32_t held_ms;
    float est_ttft_ms;             /* < 0: unknown */
    int from_fallback;
    uint8_t *attrs_msgpack;        /* map<string,string>; free with kvpool_route_decision_free */
    size_t attrs_len;
    kvpool_key_t *keys;            /* route-group keys; may be NULL */
    size_t n_keys;
} kvpool_route_decision_t;

kvpool_status_t kvpool_router_new(const kvpool_router_config_t *cfg, kvpool_router_t **out);
void kvpool_router_free(kvpool_router_t *r);
kvpool_status_t kvpool_router_route(kvpool_router_t *r, const kvpool_route_request_t *req, kvpool_route_decision_t *out);
void kvpool_route_decision_free(kvpool_route_decision_t *d);
void kvpool_router_started(kvpool_router_t *r, const char *id);
/* outcome: 0 completed, 1 failed, 2 cancelled */
void kvpool_router_finished(kvpool_router_t *r, const char *id, int outcome);

/* ---- transfer engine (cuda feature) -------------------------------------- */

typedef struct kvpool_engine kvpool_engine_t;

typedef struct kvpool_tensor_layout {
    uint64_t base_ptr;
    uint32_t num_blocks;
    uint64_t block_stride_bytes;
    uint64_t page_bytes;
    uint64_t page_offset;
} kvpool_tensor_layout_t;

typedef struct kvpool_group_layout {
    uint32_t group_id;
    uint32_t blocks_per_slot;
    kvpool_replication_t replication;
    uint32_t ranks;
    const kvpool_tensor_layout_t *tensors;
    size_t n_tensors;
} kvpool_group_layout_t;

typedef struct kvpool_kv_layout {
    int32_t device;
    const kvpool_group_layout_t *groups;
    size_t n_groups;
} kvpool_kv_layout_t;

typedef struct kvpool_engine_config {
    uint32_t rank;
    uint32_t ranks;
    uint64_t staging_bytes;      /* 0: 128 MiB */
    uint64_t chunk_bytes;        /* 0: 8 MiB */
    uint32_t copy_threads;       /* 0: 3 */
    int32_t numa;                /* -1: from the pool segments */
    uint64_t gpu_staging_bytes;  /* 0: 256 MiB */
    int zero_copy;               /* 0 auto, 1 off, 2 force */
    int32_t device;              /* CUDA device; must equal layout->device; -1: layout->device */
    const uint32_t *cpus;        /* CPUs the copy threads are pinned to; NULL/0: the CPUs of numa */
    size_t n_cpus;
    int prefault;                /* 0: make the pool's page tables writable in a background thread
                                    without changing its contents (first stores then take no write
                                    fault per page; restarted on remap), 1: off */
    uint64_t prefault_bytes_per_sec; /* pace while no job is in flight, a sixteenth of it while jobs
                                        are; 0: 4 GiB/s, UINT64_MAX: unlimited */
} kvpool_engine_config_t;

typedef struct kvpool_staged {
    uint64_t id;
    uint64_t job;
    uint64_t gather_ptr;
    uint64_t gather_bytes;
    uint64_t shard_offset;
    uint64_t shard_bytes;
    uint32_t shard_slots;
} kvpool_staged_t;

typedef struct kvpool_job_result {
    uint64_t job;
    kvpool_status_t status;
    uint64_t bytes;
    uint64_t elapsed_us;
} kvpool_job_result_t;

/* after_stream of load, store, stage and scatter: a cudaStream_t as an
 * integer; the engine touches the GPU blocks (or the gather area) only after
 * the work submitted to it before the call. 0 is the legacy default stream,
 * ordered like any other stream (the engine's own streams do not synchronize
 * with it implicitly). KVPOOL_NO_STREAM: no dependency. */
#define KVPOOL_NO_STREAM UINT64_MAX

/* Takes the pool of a worker session's current epoch. cfg may be NULL for
 * the defaults. */
kvpool_status_t kvpool_engine_new(const kvpool_session_t *worker, const kvpool_kv_layout_t *layout,
                                  const kvpool_engine_config_t *cfg, kvpool_engine_t **out);
void kvpool_engine_free(kvpool_engine_t *e);
uint64_t kvpool_engine_epoch(const kvpool_engine_t *e);
/* After KVPOOL_WAKEUP_STATE_CHANGED with a new epoch. */
kvpool_status_t kvpool_engine_remap(kvpool_engine_t *e, const kvpool_session_t *worker);
kvpool_status_t kvpool_engine_load(kvpool_engine_t *e, uint32_t group, uint64_t epoch,
                                   const uint32_t *slots, size_t n_slots, const uint32_t *gpu_blocks, size_t n_blocks,
                                   uint64_t after_stream, int expedited, uint64_t *job);
kvpool_status_t kvpool_engine_store(kvpool_engine_t *e, uint32_t group, uint64_t epoch,
                                    const uint32_t *gpu_blocks, size_t n_blocks, const uint32_t *slots, size_t n_slots,
                                    uint64_t after_stream, uint64_t *job);
/* expedited (load, stage, scatter): never queued behind normal jobs; use it
 * for transfers the current step waits for, including both halves of a
 * sharded load. */
kvpool_status_t kvpool_engine_stage(kvpool_engine_t *e, uint32_t group, uint64_t epoch,
                                    const uint32_t *slots, size_t n_slots, uint32_t total_slots,
                                    uint64_t after_stream, int expedited, kvpool_staged_t *out);
/* release_staging: 0 for none. */
kvpool_status_t kvpool_engine_scatter(kvpool_engine_t *e, uint32_t group, uint64_t gathered_ptr, uint64_t gathered_bytes,
                                      uint32_t total_slots, const uint32_t *gpu_blocks, size_t n_blocks,
                                      uint64_t after_stream, uint64_t release_staging, int expedited, uint64_t *job);
void kvpool_engine_release_staging(kvpool_engine_t *e, uint64_t staging);
/* Every job's result is reported exactly once, by the poll or wait that sees
 * it first; both may run concurrently from several threads. poll: up to cap
 * finished results; those that do not fit are kept for later calls. */
kvpool_status_t kvpool_engine_poll(kvpool_engine_t *e, kvpool_job_result_t *out, size_t cap, size_t *n);
/* Results of the given jobs (cap >= n_jobs); *n is less than n_jobs on a
 * timeout, or for jobs that are unknown or were reported by another call.
 * Results of other jobs stay for poll. timeout_ms 0: wait forever. */
kvpool_status_t kvpool_engine_wait(kvpool_engine_t *e, const uint64_t *jobs, size_t n_jobs, uint32_t timeout_ms,
                                   kvpool_job_result_t *out, size_t cap, size_t *n);

void kvpool_shard_range(uint32_t total, uint32_t ranks, uint32_t rank, uint32_t *start, uint32_t *end);

#ifdef __cplusplus
}
#endif

#endif /* KVPOOL_H */
