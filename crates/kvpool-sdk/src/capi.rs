//! C ABI, mirroring `include/kvpool.h` declaration for declaration. The key
//! and helper functions are complete; session, router and engine functions
//! are implemented by package E on top of the Rust API.

#![allow(non_camel_case_types, clippy::missing_safety_doc, clippy::too_many_arguments)]

use std::ffi::{c_char, c_int};

use kvpool_core::key::{self, BlockExtra, BlockKey, Namespace};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum kvpool_status_t {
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
    KVPOOL_STAGING_EXHAUSTED = 107,
}

use kvpool_status_t::*;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct kvpool_key_t {
    pub bytes: [u8; 16],
}

impl From<BlockKey> for kvpool_key_t {
    fn from(k: BlockKey) -> Self {
        kvpool_key_t { bytes: k.to_le_bytes() }
    }
}

impl From<kvpool_key_t> for BlockKey {
    fn from(k: kvpool_key_t) -> Self {
        BlockKey::from_le_bytes(k.bytes)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct kvpool_block_extra_t {
    pub block: u32,
    pub hash: kvpool_key_t,
}

unsafe fn slice<'a, T>(p: *const T, n: usize) -> &'a [T] {
    if n == 0 || p.is_null() {
        &[]
    } else {
        std::slice::from_raw_parts(p, n)
    }
}

#[no_mangle]
pub extern "C" fn kvpool_status_str(status: kvpool_status_t) -> *const c_char {
    let s: &'static [u8] = match status {
        KVPOOL_OK => b"ok\0",
        KVPOOL_BUSY => b"busy\0",
        KVPOOL_OVERLOADED => b"overloaded\0",
        KVPOOL_GONE => b"gone\0",
        KVPOOL_EXPIRED => b"expired\0",
        KVPOOL_EPOCH_CHANGED => b"epoch changed\0",
        KVPOOL_SCHEMA_MISMATCH => b"schema mismatch\0",
        KVPOOL_VERSION_MISMATCH => b"version mismatch\0",
        KVPOOL_BAD_REQUEST => b"bad request\0",
        KVPOOL_UNSUPPORTED => b"unsupported\0",
        KVPOOL_INTERNAL => b"internal error\0",
        KVPOOL_TIMEOUT => b"timeout\0",
        KVPOOL_DETACHED => b"detached\0",
        KVPOOL_CLOSED => b"closed\0",
        KVPOOL_SKIPPED => b"skipped\0",
        KVPOOL_INVALID_ARGUMENT => b"invalid argument\0",
        KVPOOL_BUFFER_TOO_SMALL => b"buffer too small\0",
        KVPOOL_CUDA_ERROR => b"cuda error\0",
        KVPOOL_STAGING_EXHAUSTED => b"staging exhausted\0",
    };
    s.as_ptr().cast()
}

#[no_mangle]
pub extern "C" fn kvpool_last_error() -> *const c_char {
    todo!("package E: thread-local last error message")
}

#[no_mangle]
pub extern "C" fn kvpool_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_namespace(
    fingerprint: u64,
    group_id: u32,
    tenant_salt: *const u8,
    tenant_len: usize,
    adapter_id: *const u8,
    adapter_len: usize,
) -> u64 {
    let adapter = (!adapter_id.is_null()).then(|| slice(adapter_id, adapter_len));
    key::namespace(fingerprint, group_id, slice(tenant_salt, tenant_len), adapter).0
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_chain_keys(
    ns: u64,
    parent: *const kvpool_key_t,
    first_block: u32,
    tokens: *const u32,
    n_tokens: usize,
    block_tokens: u32,
    extras: *const kvpool_block_extra_t,
    n_extras: usize,
    out: *mut kvpool_key_t,
    out_cap: usize,
    out_len: *mut usize,
) -> kvpool_status_t {
    if block_tokens == 0 || out_len.is_null() {
        return KVPOOL_INVALID_ARGUMENT;
    }
    let need = n_tokens / block_tokens as usize;
    *out_len = need;
    if need > out_cap || (need > 0 && out.is_null()) {
        return KVPOOL_BUFFER_TOO_SMALL;
    }
    let parent = if parent.is_null() { BlockKey::NONE } else { (*parent).into() };
    let extras: Vec<BlockExtra> = slice(extras, n_extras).iter().map(|e| BlockExtra { block: e.block, hash: u128::from_le_bytes(e.hash.bytes) }).collect();
    match key::extend_keys(Namespace(ns), parent, first_block, slice(tokens, n_tokens), block_tokens, &extras) {
        Ok(keys) => {
            for (i, k) in keys.into_iter().enumerate() {
                *out.add(i) = k.into();
            }
            KVPOOL_OK
        }
        Err(_) => KVPOOL_INVALID_ARGUMENT,
    }
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_combine_extra(parts: *const *const u8, lens: *const usize, n_parts: usize, out: *mut kvpool_key_t) {
    let ptrs = slice(parts, n_parts);
    let lens = slice(lens, n_parts);
    let parts: Vec<&[u8]> = ptrs.iter().zip(lens).map(|(&p, &n)| slice(p, n)).collect();
    if !out.is_null() {
        (*out).bytes = key::combine_extra(&parts).to_le_bytes();
    }
}

// ---- schema ------------------------------------------------------------

#[repr(C)]
pub struct kvpool_group_spec_t {
    pub id: u32,
    pub kind: u32,
    pub window_tokens: u32,
    pub bytes_per_block: u64,
    pub replication: u32,
    pub ranks: u32,
    pub cacheable: u32,
    pub block_tokens: u32,
}

#[repr(C)]
pub struct kvpool_schema_t {
    pub name: *const c_char,
    pub fingerprint: u64,
    pub block_tokens: u32,
    pub min_useful_hit_tokens: u32,
    pub groups: *const kvpool_group_spec_t,
    pub n_groups: usize,
}

// ---- session -----------------------------------------------------------

/// Opaque.
pub struct kvpool_session_t {
    _private: (),
}

#[repr(C)]
pub struct kvpool_session_config_t {
    pub socket_path: *const c_char,
    pub schema: *const kvpool_schema_t,
    pub role: u32,
    pub client_name: *const c_char,
    pub numa: i32,
    pub default_deadline_us: u32,
    pub connect_timeout_ms: u32,
    pub reconnect_backoff_max_ms: u32,
    pub lease_ttl_ms: u32,
    pub reservation_ttl_ms: u32,
    pub replica_msgpack: *const u8,
    pub replica_len: usize,
    pub want_pool: u32,
    pub populate: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct kvpool_tiers_t {
    pub gpu: u32,
    pub host: u32,
    pub disk: u32,
    pub remote: u32,
}

#[repr(C)]
pub struct kvpool_prefix_t {
    pub status: kvpool_status_t,
    pub ready: u32,
    pub pending: u32,
    pub eta_ms: u32,
    pub tiers: kvpool_tiers_t,
}

#[repr(C)]
pub struct kvpool_lease_t {
    pub status: kvpool_status_t,
    pub id: u64,
    pub epoch: u64,
    pub ready: u32,
    pub pending: u32,
    pub slots: *mut u32,
    pub slots_cap: usize,
}

#[repr(C)]
pub struct kvpool_reservation_t {
    pub status: kvpool_status_t,
    pub id: u64,
    pub epoch: u64,
    pub slots: *mut i64,
}

#[repr(C)]
pub struct kvpool_wakeup_t {
    pub kind: u32,
    pub id: u64,
    pub reason: kvpool_status_t,
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_session_connect(cfg: *const kvpool_session_config_t, out: *mut *mut kvpool_session_t) -> kvpool_status_t {
    let _ = (cfg, out);
    todo!("package E")
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_session_close(s: *mut kvpool_session_t) {
    let _ = s;
    todo!("package E")
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_session_state(s: *const kvpool_session_t, epoch: *mut u64) -> u32 {
    let _ = (s, epoch);
    todo!("package E")
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_session_wakeup_fd(s: *const kvpool_session_t) -> c_int {
    let _ = s;
    todo!("package E")
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_session_query(
    s: *mut kvpool_session_t,
    group: u32,
    keys: *const kvpool_key_t,
    n_keys: usize,
    prefetch: c_int,
    notify: u64,
    deadline_us: u32,
    out: *mut kvpool_prefix_t,
) -> kvpool_status_t {
    let _ = (s, group, keys, n_keys, prefetch, notify, deadline_us, out);
    todo!("package E")
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_session_acquire(
    s: *mut kvpool_session_t,
    group: u32,
    keys: *const kvpool_key_t,
    n_keys: usize,
    ttl_ms: u32,
    notify: c_int,
    deadline_us: u32,
    inout: *mut kvpool_lease_t,
) -> kvpool_status_t {
    let _ = (s, group, keys, n_keys, ttl_ms, notify, deadline_us, inout);
    todo!("package E")
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_session_lease_state(s: *mut kvpool_session_t, lease: u64, inout: *mut kvpool_lease_t) -> kvpool_status_t {
    let _ = (s, lease, inout);
    todo!("package E")
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_session_extend(s: *mut kvpool_session_t, lease: u64, ttl_ms: u32) {
    let _ = (s, lease, ttl_ms);
    todo!("package E")
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_session_release(s: *mut kvpool_session_t, lease: u64, from: u32) {
    let _ = (s, lease, from);
    todo!("package E")
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_session_reserve(
    s: *mut kvpool_session_t,
    group: u32,
    keys: *const kvpool_key_t,
    parents: *const kvpool_key_t,
    n_keys: usize,
    ttl_ms: u32,
    deadline_us: u32,
    inout: *mut kvpool_reservation_t,
) -> kvpool_status_t {
    let _ = (s, group, keys, parents, n_keys, ttl_ms, deadline_us, inout);
    todo!("package E")
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_session_commit(s: *mut kvpool_session_t, reservation: u64, ok: c_int, failed: *const u32, n_failed: usize) {
    let _ = (s, reservation, ok, failed, n_failed);
    todo!("package E")
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_session_touch(s: *mut kvpool_session_t, group: u32, keys: *const kvpool_key_t, n_keys: usize) {
    let _ = (s, group, keys, n_keys);
    todo!("package E")
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_session_pin_prefix(s: *mut kvpool_session_t, group: u32, keys: *const kvpool_key_t, n_keys: usize, ttl_ms: u32) {
    let _ = (s, group, keys, n_keys, ttl_ms);
    todo!("package E")
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_session_report(
    s: *mut kvpool_session_t,
    load_msgpack: *const u8,
    load_len: usize,
    gpu_events_msgpack: *const u8,
    events_len: usize,
) -> kvpool_status_t {
    let _ = (s, load_msgpack, load_len, gpu_events_msgpack, events_len);
    todo!("package E")
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_session_flush(s: *mut kvpool_session_t) -> kvpool_status_t {
    let _ = s;
    todo!("package E")
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_session_drain_wakeups(s: *mut kvpool_session_t, out: *mut kvpool_wakeup_t, cap: usize, n: *mut usize) -> kvpool_status_t {
    let _ = (s, out, cap, n);
    todo!("package E")
}

// ---- router ------------------------------------------------------------

/// Opaque.
pub struct kvpool_router_t {
    _private: (),
}

#[repr(C)]
pub struct kvpool_router_config_t {
    pub endpoints: *const *const c_char,
    pub n_endpoints: usize,
    pub timeout_ms: u32,
    pub failover_after: u32,
    pub client_name: *const c_char,
    pub schemas: *const kvpool_schema_t,
    pub n_schemas: usize,
    pub fallback: u32,
}

#[repr(C)]
pub struct kvpool_route_request_t {
    pub id: *const c_char,
    pub schema: *const c_char,
    pub tenant: *const u8,
    pub tenant_len: usize,
    pub adapter: *const u8,
    pub adapter_len: usize,
    pub tokens: *const u32,
    pub n_tokens: usize,
    pub keys: *const kvpool_key_t,
    pub n_keys: usize,
    pub keys_group: u32,
    pub prompt_tokens: u32,
    pub extras: *const kvpool_block_extra_t,
    pub n_extras: usize,
    pub cacheable: c_int,
    pub candidates: *const *const c_char,
    pub n_candidates: usize,
}

#[repr(C)]
pub struct kvpool_route_decision_t {
    pub replica: [c_char; 65],
    pub node: [c_char; 65],
    pub cached_gpu: u32,
    pub cached_host: u32,
    pub cached_disk: u32,
    pub cached_remote: u32,
    pub held_ms: u32,
    pub est_ttft_ms: f32,
    pub from_fallback: c_int,
    pub attrs_msgpack: *mut u8,
    pub attrs_len: usize,
    pub keys: *mut kvpool_key_t,
    pub n_keys: usize,
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_router_new(cfg: *const kvpool_router_config_t, out: *mut *mut kvpool_router_t) -> kvpool_status_t {
    let _ = (cfg, out);
    todo!("package E")
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_router_free(r: *mut kvpool_router_t) {
    let _ = r;
    todo!("package E")
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_router_route(r: *mut kvpool_router_t, req: *const kvpool_route_request_t, out: *mut kvpool_route_decision_t) -> kvpool_status_t {
    let _ = (r, req, out);
    todo!("package E")
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_route_decision_free(d: *mut kvpool_route_decision_t) {
    let _ = d;
    todo!("package E")
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_router_started(r: *mut kvpool_router_t, id: *const c_char) {
    let _ = (r, id);
    todo!("package E")
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_router_finished(r: *mut kvpool_router_t, id: *const c_char, outcome: c_int) {
    let _ = (r, id, outcome);
    todo!("package E")
}

// ---- helpers -----------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn kvpool_shard_range(total: u32, ranks: u32, rank: u32, start: *mut u32, end: *mut u32) {
    if ranks == 0 || rank >= ranks || start.is_null() || end.is_null() {
        return;
    }
    // Same partition as kvpool_cuda::shard_range, which the engine uses.
    let base = total / ranks;
    let extra = total % ranks;
    let s = rank * base + rank.min(extra);
    *start = s;
    *end = s + base + u32::from(rank < extra);
}

/// Engine part of the C ABI.
#[cfg(feature = "cuda")]
pub mod engine {
    use super::*;

    /// Opaque.
    pub struct kvpool_engine_t {
        _private: (),
    }

    #[repr(C)]
    pub struct kvpool_tensor_layout_t {
        pub base_ptr: u64,
        pub num_blocks: u32,
        pub block_stride_bytes: u64,
        pub page_bytes: u64,
        pub page_offset: u64,
    }

    #[repr(C)]
    pub struct kvpool_group_layout_t {
        pub group_id: u32,
        pub blocks_per_slot: u32,
        pub replication: u32,
        pub ranks: u32,
        pub tensors: *const kvpool_tensor_layout_t,
        pub n_tensors: usize,
    }

    #[repr(C)]
    pub struct kvpool_kv_layout_t {
        pub device: i32,
        pub groups: *const kvpool_group_layout_t,
        pub n_groups: usize,
    }

    #[repr(C)]
    pub struct kvpool_engine_config_t {
        pub rank: u32,
        pub ranks: u32,
        pub staging_bytes: u64,
        pub chunk_bytes: u64,
        pub copy_threads: u32,
        pub numa: i32,
        pub gpu_staging_bytes: u64,
        pub zero_copy: c_int,
    }

    #[repr(C)]
    pub struct kvpool_staged_t {
        pub id: u64,
        pub job: u64,
        pub gather_ptr: u64,
        pub gather_bytes: u64,
        pub shard_offset: u64,
        pub shard_bytes: u64,
        pub shard_slots: u32,
    }

    #[repr(C)]
    pub struct kvpool_job_result_t {
        pub job: u64,
        pub status: kvpool_status_t,
        pub bytes: u64,
        pub elapsed_us: u64,
    }

    #[no_mangle]
    pub unsafe extern "C" fn kvpool_engine_new(
        worker: *const kvpool_session_t,
        layout: *const kvpool_kv_layout_t,
        cfg: *const kvpool_engine_config_t,
        out: *mut *mut kvpool_engine_t,
    ) -> kvpool_status_t {
        let _ = (worker, layout, cfg, out);
        todo!("package E")
    }

    #[no_mangle]
    pub unsafe extern "C" fn kvpool_engine_free(e: *mut kvpool_engine_t) {
        let _ = e;
        todo!("package E")
    }

    #[no_mangle]
    pub unsafe extern "C" fn kvpool_engine_epoch(e: *const kvpool_engine_t) -> u64 {
        let _ = e;
        todo!("package E")
    }

    #[no_mangle]
    pub unsafe extern "C" fn kvpool_engine_remap(e: *mut kvpool_engine_t, worker: *const kvpool_session_t) -> kvpool_status_t {
        let _ = (e, worker);
        todo!("package E")
    }

    #[no_mangle]
    pub unsafe extern "C" fn kvpool_engine_load(
        e: *mut kvpool_engine_t,
        group: u32,
        epoch: u64,
        slots: *const u32,
        n_slots: usize,
        gpu_blocks: *const u32,
        n_blocks: usize,
        after_stream: u64,
        expedited: c_int,
        job: *mut u64,
    ) -> kvpool_status_t {
        let _ = (e, group, epoch, slots, n_slots, gpu_blocks, n_blocks, after_stream, expedited, job);
        todo!("package E")
    }

    #[no_mangle]
    pub unsafe extern "C" fn kvpool_engine_store(
        e: *mut kvpool_engine_t,
        group: u32,
        epoch: u64,
        gpu_blocks: *const u32,
        n_blocks: usize,
        slots: *const u32,
        n_slots: usize,
        after_stream: u64,
        job: *mut u64,
    ) -> kvpool_status_t {
        let _ = (e, group, epoch, gpu_blocks, n_blocks, slots, n_slots, after_stream, job);
        todo!("package E")
    }

    #[no_mangle]
    pub unsafe extern "C" fn kvpool_engine_stage(
        e: *mut kvpool_engine_t,
        group: u32,
        epoch: u64,
        slots: *const u32,
        n_slots: usize,
        total_slots: u32,
        after_stream: u64,
        out: *mut kvpool_staged_t,
    ) -> kvpool_status_t {
        let _ = (e, group, epoch, slots, n_slots, total_slots, after_stream, out);
        todo!("package E")
    }

    #[no_mangle]
    pub unsafe extern "C" fn kvpool_engine_scatter(
        e: *mut kvpool_engine_t,
        group: u32,
        gathered_ptr: u64,
        gathered_bytes: u64,
        total_slots: u32,
        gpu_blocks: *const u32,
        n_blocks: usize,
        after_stream: u64,
        release_staging: u64,
        job: *mut u64,
    ) -> kvpool_status_t {
        let _ = (e, group, gathered_ptr, gathered_bytes, total_slots, gpu_blocks, n_blocks, after_stream, release_staging, job);
        todo!("package E")
    }

    #[no_mangle]
    pub unsafe extern "C" fn kvpool_engine_release_staging(e: *mut kvpool_engine_t, staging: u64) {
        let _ = (e, staging);
        todo!("package E")
    }

    #[no_mangle]
    pub unsafe extern "C" fn kvpool_engine_poll(e: *mut kvpool_engine_t, out: *mut kvpool_job_result_t, cap: usize, n: *mut usize) -> kvpool_status_t {
        let _ = (e, out, cap, n);
        todo!("package E")
    }

    #[no_mangle]
    pub unsafe extern "C" fn kvpool_engine_wait(
        e: *mut kvpool_engine_t,
        jobs: *const u64,
        n_jobs: usize,
        timeout_ms: u32,
        out: *mut kvpool_job_result_t,
        cap: usize,
        n: *mut usize,
    ) -> kvpool_status_t {
        let _ = (e, jobs, n_jobs, timeout_ms, out, cap, n);
        todo!("package E")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_functions_match_the_rust_rule() {
        let tokens: Vec<u32> = (0..130).collect();
        let salt = b"tenant";
        let ns = unsafe { kvpool_namespace(0xd5f41a64, 8, salt.as_ptr(), salt.len(), std::ptr::null(), 0) };
        assert_eq!(ns, 0x3e58e93b1d329332);
        let mut out = [kvpool_key_t::default(); 2];
        let mut n = 0;
        let st = unsafe {
            kvpool_chain_keys(ns, std::ptr::null(), 0, tokens.as_ptr(), tokens.len(), 64, std::ptr::null(), 0, out.as_mut_ptr(), 2, &mut n)
        };
        assert_eq!((st, n), (KVPOOL_OK, 2));
        let want = key::chain_keys(Namespace(ns), &tokens, 64, &[]).unwrap();
        assert_eq!(BlockKey::from(out[1]), want[1]);
        let st = unsafe {
            kvpool_chain_keys(ns, std::ptr::null(), 0, tokens.as_ptr(), tokens.len(), 64, std::ptr::null(), 0, out.as_mut_ptr(), 1, &mut n)
        };
        assert_eq!((st, n), (KVPOOL_BUFFER_TOO_SMALL, 2));
        let (mut a, mut b) = (0, 0);
        unsafe { kvpool_shard_range(10, 4, 3, &mut a, &mut b) };
        assert_eq!((a, b), (8, 10));
    }
}
