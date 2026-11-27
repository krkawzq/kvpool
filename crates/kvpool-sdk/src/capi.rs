//! C ABI, mirroring `include/kvpool.h` declaration for declaration, on top
//! of the Rust API. Handles are boxed Rust objects; every entry point checks
//! its pointers, reports failures through the status and a thread-local
//! message (`kvpool_last_error`), and never unwinds into C.

#![allow(non_camel_case_types, clippy::missing_safety_doc, clippy::too_many_arguments)]

use std::cell::RefCell;
use std::ffi::{c_char, c_int, CStr, CString};
use std::time::Duration;

use kvpool_core::key::{self, BlockExtra, BlockKey, Namespace};
use kvpool_core::{GpuEvent, GroupKind, GroupSpec, LeaseId, LoadReport, ReplicaName, ReplicaSpec, Replication, ReservationId, Schema};
use kvpool_proto::frame::{decode_body, encode_body};
use kvpool_proto::front::Outcome;
use kvpool_proto::hello::Role;
use kvpool_proto::ErrorCode;

use crate::router::{DecisionSource, RouteInput};
use crate::session::{AcquireOptions, QueryOptions};
use crate::{CacheSession, CallStatus, Endpoint, Fallback, LeastInflight, Random, RouteRequest, RouterClient, RouterConfig, SdkError, SessionConfig, SessionState, Wakeup};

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
    LAST_ERROR.with(|e| e.borrow().as_ptr())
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

// ---- errors ------------------------------------------------------------

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn set_error(msg: impl Into<String>) {
    let msg = msg.into().replace('\0', " ");
    LAST_ERROR.with(|e| *e.borrow_mut() = CString::new(msg).unwrap_or_default());
}

fn fail(status: kvpool_status_t, msg: impl Into<String>) -> kvpool_status_t {
    set_error(msg);
    status
}

fn status_of_code(code: ErrorCode) -> kvpool_status_t {
    match code {
        ErrorCode::Ok => KVPOOL_OK,
        ErrorCode::Busy => KVPOOL_BUSY,
        ErrorCode::Overloaded => KVPOOL_OVERLOADED,
        ErrorCode::Gone => KVPOOL_GONE,
        ErrorCode::Expired => KVPOOL_EXPIRED,
        ErrorCode::EpochChanged => KVPOOL_EPOCH_CHANGED,
        ErrorCode::SchemaMismatch => KVPOOL_SCHEMA_MISMATCH,
        ErrorCode::VersionMismatch => KVPOOL_VERSION_MISMATCH,
        ErrorCode::BadRequest => KVPOOL_BAD_REQUEST,
        ErrorCode::Unsupported => KVPOOL_UNSUPPORTED,
        ErrorCode::Internal => KVPOOL_INTERNAL,
        ErrorCode::Timeout => KVPOOL_TIMEOUT,
        ErrorCode::Detached => KVPOOL_DETACHED,
        ErrorCode::Closed => KVPOOL_CLOSED,
    }
}

fn sdk_fail(e: &SdkError) -> kvpool_status_t {
    let status = match e {
        SdkError::Config(_) => KVPOOL_INVALID_ARGUMENT,
        e => status_of_code(e.code()),
    };
    fail(status, e.to_string())
}

fn call_status(st: &CallStatus) -> kvpool_status_t {
    match st {
        CallStatus::Ok => KVPOOL_OK,
        CallStatus::Skipped => KVPOOL_SKIPPED,
        CallStatus::Busy { .. } => KVPOOL_BUSY,
        CallStatus::Overloaded { .. } => KVPOOL_OVERLOADED,
        CallStatus::Timeout => KVPOOL_TIMEOUT,
        CallStatus::Detached => KVPOOL_DETACHED,
        CallStatus::Closed => KVPOOL_CLOSED,
        CallStatus::Error(e) => status_of_code(e.code()),
    }
}

unsafe fn cstr<'a>(p: *const c_char, what: &str) -> Result<&'a str, String> {
    if p.is_null() {
        return Err(format!("{what} is NULL"));
    }
    CStr::from_ptr(p).to_str().map_err(|_| format!("{what} is not UTF-8"))
}

unsafe fn opt_cstr<'a>(p: *const c_char, what: &str) -> Result<&'a str, String> {
    if p.is_null() {
        Ok("")
    } else {
        cstr(p, what)
    }
}

unsafe fn keys_of(p: *const kvpool_key_t, n: usize) -> Vec<BlockKey> {
    slice(p, n).iter().map(|&k| k.into()).collect()
}

unsafe fn extras_of(p: *const kvpool_block_extra_t, n: usize) -> Vec<BlockExtra> {
    slice(p, n).iter().map(|e| BlockExtra { block: e.block, hash: u128::from_le_bytes(e.hash.bytes) }).collect()
}

fn deadline(us: u32) -> Option<Duration> {
    (us != 0).then(|| Duration::from_micros(us as u64))
}

fn ttl(ms: u32) -> Option<Duration> {
    (ms != 0).then(|| Duration::from_millis(ms as u64))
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

unsafe fn schema_of(p: *const kvpool_schema_t) -> Result<Schema, String> {
    if p.is_null() {
        return Err("schema is NULL".into());
    }
    let s = &*p;
    let mut groups = Vec::with_capacity(s.n_groups);
    for g in slice(s.groups, s.n_groups) {
        let kind = match g.kind {
            0 => GroupKind::Full,
            1 => GroupKind::Sliding { window_tokens: g.window_tokens },
            2 => GroupKind::State,
            k => return Err(format!("group {}: unknown kind {k}", g.id)),
        };
        let replication = match g.replication {
            0 => Replication::Replicated { ranks: g.ranks },
            1 => Replication::PerRank { ranks: g.ranks },
            r => return Err(format!("group {}: unknown replication {r}", g.id)),
        };
        groups.push(GroupSpec {
            id: g.id,
            kind,
            bytes_per_block: g.bytes_per_block,
            replication,
            cacheable: g.cacheable != 0,
            block_tokens: (g.block_tokens != 0).then_some(g.block_tokens),
        });
    }
    let schema = Schema {
        name: cstr(s.name, "schema name")?.to_string(),
        fingerprint: s.fingerprint,
        block_tokens: s.block_tokens,
        min_useful_hit_tokens: s.min_useful_hit_tokens,
        groups,
    };
    schema.validate().map_err(|e| e.to_string())?;
    Ok(schema)
}

// ---- session -----------------------------------------------------------

/// Opaque.
pub struct kvpool_session_t {
    session: CacheSession,
}

impl kvpool_session_t {
    /// The Rust session behind a C handle.
    pub fn session(&self) -> &CacheSession {
        &self.session
    }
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
    pub no_map_populate: u32,
    pub deadline_per_key_ns: u32,
    pub max_deadline_us: u32,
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
    pub busy_retry_ms: u32,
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
    pub present: u32,
    pub full: u32,
}

#[repr(C)]
pub struct kvpool_wakeup_t {
    pub kind: u32,
    pub id: u64,
    pub reason: kvpool_status_t,
}

pub const KVPOOL_WAKEUP_LEASE_UPDATED: u32 = 0;
pub const KVPOOL_WAKEUP_LEASE_LOST: u32 = 1;
pub const KVPOOL_WAKEUP_QUERY_READY: u32 = 2;
pub const KVPOOL_WAKEUP_RESERVATION_LOST: u32 = 3;
pub const KVPOOL_WAKEUP_STATE_CHANGED: u32 = 4;
pub const KVPOOL_WAKEUP_GPU_RESYNC_REQUESTED: u32 = 5;

pub(crate) unsafe fn session_config(c: &kvpool_session_config_t) -> Result<SessionConfig, String> {
    let socket = cstr(c.socket_path, "socket_path")?;
    let schema = schema_of(c.schema)?;
    let role = match c.role {
        0 => Role::Scheduler,
        1 => Role::Worker,
        r => return Err(format!("unknown role {r}")),
    };
    let mut cfg = SessionConfig::new(socket, schema, role, opt_cstr(c.client_name, "client_name")?);
    cfg.numa = match c.numa {
        n if n < 0 => None,
        n => Some(u16::try_from(n).map_err(|_| format!("numa {n} out of range"))?),
    };
    if c.default_deadline_us != 0 {
        cfg.default_deadline = Duration::from_micros(c.default_deadline_us as u64);
    }
    if c.connect_timeout_ms != 0 {
        cfg.connect_timeout = Duration::from_millis(c.connect_timeout_ms as u64);
    }
    if c.reconnect_backoff_max_ms != 0 {
        cfg.reconnect_backoff_max = Duration::from_millis(c.reconnect_backoff_max_ms as u64);
    }
    if c.lease_ttl_ms != 0 {
        cfg.lease_ttl = Duration::from_millis(c.lease_ttl_ms as u64);
    }
    if c.reservation_ttl_ms != 0 {
        cfg.reservation_ttl = Duration::from_millis(c.reservation_ttl_ms as u64);
    }
    if !c.replica_msgpack.is_null() && c.replica_len > 0 {
        let spec: ReplicaSpec = decode_body(slice(c.replica_msgpack, c.replica_len)).map_err(|e| format!("replica spec: {e}"))?;
        cfg.replica = Some(spec);
    }
    cfg.want_pool = c.want_pool != 0;
    cfg.populate = c.populate != 0;
    cfg.map_populate = c.no_map_populate == 0;
    if c.deadline_per_key_ns != 0 {
        cfg.deadline_per_key = Duration::from_nanos(c.deadline_per_key_ns as u64);
    }
    if c.max_deadline_us != 0 {
        cfg.max_deadline = Duration::from_micros(c.max_deadline_us as u64);
    }
    Ok(cfg)
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_session_connect(cfg: *const kvpool_session_config_t, out: *mut *mut kvpool_session_t) -> kvpool_status_t {
    if cfg.is_null() || out.is_null() {
        return fail(KVPOOL_INVALID_ARGUMENT, "cfg and out must not be NULL");
    }
    *out = std::ptr::null_mut();
    let cfg = match session_config(&*cfg) {
        Ok(c) => c,
        Err(e) => return fail(KVPOOL_INVALID_ARGUMENT, e),
    };
    match CacheSession::connect(cfg) {
        Ok(session) => {
            *out = Box::into_raw(Box::new(kvpool_session_t { session }));
            KVPOOL_OK
        }
        Err(e) => sdk_fail(&e),
    }
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_session_close(s: *mut kvpool_session_t) {
    if s.is_null() {
        return;
    }
    let s = Box::from_raw(s);
    s.session.close();
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_session_state(s: *const kvpool_session_t, epoch: *mut u64) -> u32 {
    if s.is_null() {
        return 3;
    }
    let s = &(*s).session;
    let state = s.state();
    if !epoch.is_null() {
        *epoch = s.epoch().map_or(0, |e| e.0);
    }
    match state {
        SessionState::Connecting => 0,
        SessionState::Connected { .. } => 1,
        SessionState::Detached => 2,
        SessionState::Closed => 3,
    }
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_session_wakeup_fd(s: *const kvpool_session_t) -> c_int {
    if s.is_null() {
        return -1;
    }
    (*s).session.wakeup_fd()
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
    if s.is_null() || out.is_null() || (keys.is_null() && n_keys > 0) {
        return fail(KVPOOL_INVALID_ARGUMENT, "session, keys and out must not be NULL");
    }
    let opts = QueryOptions { prefetch: prefetch != 0, notify, deadline: deadline(deadline_us) };
    let p = (*s).session.query(group, &keys_of(keys, n_keys), &opts);
    *out = kvpool_prefix_t {
        status: call_status(&p.status),
        ready: p.ready,
        pending: p.pending,
        eta_ms: p.eta_ms,
        tiers: kvpool_tiers_t { gpu: p.tiers.gpu, host: p.tiers.host, disk: p.tiers.disk, remote: p.tiers.remote },
        busy_retry_ms: p.busy_retry_ms,
    };
    KVPOOL_OK
}

unsafe fn write_lease(out: &mut kvpool_lease_t, status: kvpool_status_t, id: u64, epoch: u64, ready: u32, pending: u32, slots: &[u32]) -> kvpool_status_t {
    out.status = status;
    out.id = id;
    out.epoch = epoch;
    out.ready = ready;
    out.pending = pending;
    if slots.len() > out.slots_cap || (!slots.is_empty() && out.slots.is_null()) {
        return fail(KVPOOL_BUFFER_TOO_SMALL, format!("lease has {} slots, buffer holds {}", slots.len(), out.slots_cap));
    }
    if !slots.is_empty() {
        std::ptr::copy_nonoverlapping(slots.as_ptr(), out.slots, slots.len());
    }
    KVPOOL_OK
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
    if s.is_null() || inout.is_null() || (keys.is_null() && n_keys > 0) {
        return fail(KVPOOL_INVALID_ARGUMENT, "session, keys and inout must not be NULL");
    }
    let out = &mut *inout;
    // Checked up front: a grant that does not fit would have to be undone.
    if n_keys > out.slots_cap || (n_keys > 0 && out.slots.is_null()) {
        return fail(KVPOOL_BUFFER_TOO_SMALL, format!("{n_keys} keys need a slot buffer of {n_keys}, have {}", out.slots_cap));
    }
    let opts = AcquireOptions { ttl: ttl(ttl_ms), notify: notify != 0, deadline: deadline(deadline_us) };
    let l = (*s).session.acquire(group, &keys_of(keys, n_keys), &opts);
    write_lease(out, call_status(&l.status), l.id.0, l.epoch.map_or(0, |e| e.0), l.ready, l.pending, &l.slots)
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_session_lease_state(s: *mut kvpool_session_t, lease: u64, inout: *mut kvpool_lease_t) -> kvpool_status_t {
    if s.is_null() || inout.is_null() {
        return fail(KVPOOL_INVALID_ARGUMENT, "session and inout must not be NULL");
    }
    let out = &mut *inout;
    match (*s).session.lease_state(LeaseId(lease)) {
        None => {
            out.status = KVPOOL_GONE;
            out.id = lease;
            fail(KVPOOL_GONE, format!("lease {lease} is not known"))
        }
        Some(snap) => {
            let status = snap.lost.as_ref().map_or(KVPOOL_OK, |e| status_of_code(e.code()));
            write_lease(out, status, lease, snap.epoch.0, snap.ready, snap.pending, &snap.slots)
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_session_extend(s: *mut kvpool_session_t, lease: u64, ttl_ms: u32) {
    if let Some(s) = s.as_ref() {
        s.session.extend(LeaseId(lease), Duration::from_millis(ttl_ms as u64));
    }
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_session_release(s: *mut kvpool_session_t, lease: u64, from: u32) {
    if let Some(s) = s.as_ref() {
        s.session.release(LeaseId(lease), from);
    }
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
    if s.is_null() || inout.is_null() || (n_keys > 0 && (keys.is_null() || parents.is_null() || (*inout).slots.is_null())) {
        return fail(KVPOOL_INVALID_ARGUMENT, "session, keys, parents, inout and inout->slots must not be NULL");
    }
    let r = (*s).session.reserve(group, &keys_of(keys, n_keys), &keys_of(parents, n_keys), ttl(ttl_ms), deadline(deadline_us));
    let out = &mut *inout;
    out.status = call_status(&r.status);
    out.id = r.id.0;
    out.epoch = r.epoch.map_or(0, |e| e.0);
    out.present = r.present;
    out.full = r.full;
    for i in 0..n_keys {
        *out.slots.add(i) = r.slots.get(i).copied().flatten().map_or(-1, i64::from);
    }
    KVPOOL_OK
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_session_commit(s: *mut kvpool_session_t, reservation: u64, ok: c_int, failed: *const u32, n_failed: usize) {
    if let Some(s) = s.as_ref() {
        s.session.commit(ReservationId(reservation), ok != 0, slice(failed, n_failed));
    }
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_session_touch(s: *mut kvpool_session_t, group: u32, keys: *const kvpool_key_t, n_keys: usize) {
    if let Some(s) = s.as_ref() {
        s.session.touch(group, &keys_of(keys, n_keys));
    }
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_session_pin_prefix(s: *mut kvpool_session_t, group: u32, keys: *const kvpool_key_t, n_keys: usize, ttl_ms: u32) {
    if let Some(s) = s.as_ref() {
        s.session.pin_prefix(group, &keys_of(keys, n_keys), Duration::from_millis(ttl_ms as u64));
    }
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_session_report(
    s: *mut kvpool_session_t,
    load_msgpack: *const u8,
    load_len: usize,
    gpu_events_msgpack: *const u8,
    events_len: usize,
) -> kvpool_status_t {
    let Some(s) = s.as_ref() else { return fail(KVPOOL_INVALID_ARGUMENT, "session is NULL") };
    let load = if load_msgpack.is_null() || load_len == 0 {
        None
    } else {
        match decode_body::<LoadReport>(slice(load_msgpack, load_len)) {
            Ok(l) => Some(l),
            Err(e) => return fail(KVPOOL_INVALID_ARGUMENT, format!("load report: {e}")),
        }
    };
    let events = if gpu_events_msgpack.is_null() || events_len == 0 {
        Vec::new()
    } else {
        match decode_body::<Vec<GpuEvent>>(slice(gpu_events_msgpack, events_len)) {
            Ok(e) => e,
            Err(e) => return fail(KVPOOL_INVALID_ARGUMENT, format!("gpu events: {e}")),
        }
    };
    s.session.report(load, events);
    KVPOOL_OK
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_session_flush(s: *mut kvpool_session_t) -> kvpool_status_t {
    let Some(s) = s.as_ref() else { return fail(KVPOOL_INVALID_ARGUMENT, "session is NULL") };
    match s.session.flush() {
        Ok(()) => KVPOOL_OK,
        Err(e) => sdk_fail(&e),
    }
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_session_drain_wakeups(s: *mut kvpool_session_t, out: *mut kvpool_wakeup_t, cap: usize, n: *mut usize) -> kvpool_status_t {
    let Some(s) = s.as_ref() else { return fail(KVPOOL_INVALID_ARGUMENT, "session is NULL") };
    if n.is_null() || (cap > 0 && out.is_null()) {
        return fail(KVPOOL_INVALID_ARGUMENT, "out and n must not be NULL");
    }
    let ws = s.session.drain_wakeups_upto(cap);
    for (i, w) in ws.iter().enumerate() {
        let (kind, id, reason) = match w {
            Wakeup::LeaseUpdated(l) => (KVPOOL_WAKEUP_LEASE_UPDATED, l.0, KVPOOL_OK),
            Wakeup::LeaseLost(l, e) => (KVPOOL_WAKEUP_LEASE_LOST, l.0, status_of_code(e.code())),
            Wakeup::QueryReady(tag) => (KVPOOL_WAKEUP_QUERY_READY, *tag, KVPOOL_OK),
            Wakeup::ReservationLost(r, e) => (KVPOOL_WAKEUP_RESERVATION_LOST, r.0, status_of_code(e.code())),
            Wakeup::StateChanged => (KVPOOL_WAKEUP_STATE_CHANGED, 0, KVPOOL_OK),
            Wakeup::GpuResyncRequested => (KVPOOL_WAKEUP_GPU_RESYNC_REQUESTED, 0, KVPOOL_OK),
        };
        *out.add(i) = kvpool_wakeup_t { kind, id, reason };
    }
    *n = ws.len();
    KVPOOL_OK
}

// ---- router ------------------------------------------------------------

/// Opaque.
pub struct kvpool_router_t {
    client: RouterClient,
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
    pub probe_interval_ms: u32,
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

pub(crate) unsafe fn router_config(c: &kvpool_router_config_t) -> Result<(RouterConfig, Box<dyn Fallback>), String> {
    let mut endpoints = Vec::with_capacity(c.n_endpoints);
    for &p in slice(c.endpoints, c.n_endpoints) {
        endpoints.push(cstr(p, "endpoint")?.parse::<Endpoint>().map_err(|e| e.to_string())?);
    }
    let mut cfg = RouterConfig::new(endpoints, opt_cstr(c.client_name, "client_name")?);
    if c.timeout_ms != 0 {
        cfg.timeout = Duration::from_millis(c.timeout_ms as u64);
    }
    if c.failover_after != 0 {
        cfg.failover_after = c.failover_after;
    }
    if c.probe_interval_ms != 0 {
        cfg.probe_interval = Duration::from_millis(c.probe_interval_ms as u64);
    }
    for i in 0..c.n_schemas {
        if c.schemas.is_null() {
            return Err("schemas is NULL".into());
        }
        cfg.schemas.push(schema_of(c.schemas.add(i))?);
    }
    let fallback: Box<dyn Fallback> = match c.fallback {
        0 => Box::new(LeastInflight::new()),
        1 => Box::new(Random::new(seed_from_clock())),
        f => return Err(format!("unknown fallback {f}")),
    };
    Ok((cfg, fallback))
}

pub(crate) fn seed_from_clock() -> u64 {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    (t.as_nanos() as u64) ^ ((std::process::id() as u64) << 32)
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_router_new(cfg: *const kvpool_router_config_t, out: *mut *mut kvpool_router_t) -> kvpool_status_t {
    if cfg.is_null() || out.is_null() {
        return fail(KVPOOL_INVALID_ARGUMENT, "cfg and out must not be NULL");
    }
    *out = std::ptr::null_mut();
    let (cfg, fallback) = match router_config(&*cfg) {
        Ok(c) => c,
        Err(e) => return fail(KVPOOL_INVALID_ARGUMENT, e),
    };
    match RouterClient::new(cfg, fallback) {
        Ok(client) => {
            *out = Box::into_raw(Box::new(kvpool_router_t { client }));
            KVPOOL_OK
        }
        Err(e) => sdk_fail(&e),
    }
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_router_free(r: *mut kvpool_router_t) {
    if !r.is_null() {
        let r = Box::from_raw(r);
        r.client.close();
    }
}

unsafe fn route_request(r: &kvpool_route_request_t) -> Result<RouteRequest, String> {
    let input = if r.n_keys > 0 {
        if r.keys.is_null() {
            return Err("keys is NULL".into());
        }
        RouteInput::Keys { group: r.keys_group, keys: keys_of(r.keys, r.n_keys) }
    } else {
        if r.tokens.is_null() && r.n_tokens > 0 {
            return Err("tokens is NULL".into());
        }
        RouteInput::Tokens(slice(r.tokens, r.n_tokens).to_vec())
    };
    let mut candidates = Vec::with_capacity(r.n_candidates);
    for &c in slice(r.candidates, r.n_candidates) {
        candidates.push(ReplicaName::new(cstr(c, "candidate")?).map_err(|e| e.to_string())?);
    }
    Ok(RouteRequest {
        id: cstr(r.id, "id")?.to_string(),
        schema: cstr(r.schema, "schema")?.to_string(),
        tenant: slice(r.tenant, r.tenant_len).to_vec(),
        adapter: (!r.adapter.is_null()).then(|| slice(r.adapter, r.adapter_len).to_vec()),
        input,
        prompt_tokens: r.prompt_tokens,
        extra_block_hashes: extras_of(r.extras, r.n_extras),
        cacheable: r.cacheable != 0,
        candidates,
        session: None,
    })
}

fn fill_name(dst: &mut [c_char; 65], s: &str) {
    let b = s.as_bytes();
    let n = b.len().min(64);
    for (d, &c) in dst.iter_mut().zip(&b[..n]) {
        *d = c as c_char;
    }
    dst[n] = 0;
}

fn boxed<T>(v: Vec<T>) -> (*mut T, usize) {
    if v.is_empty() {
        return (std::ptr::null_mut(), 0);
    }
    let n = v.len();
    (Box::into_raw(v.into_boxed_slice()).cast::<T>(), n)
}

unsafe fn unbox<T>(p: *mut T, n: usize) {
    if !p.is_null() {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, n)));
    }
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_router_route(r: *mut kvpool_router_t, req: *const kvpool_route_request_t, out: *mut kvpool_route_decision_t) -> kvpool_status_t {
    if r.is_null() || req.is_null() || out.is_null() {
        return fail(KVPOOL_INVALID_ARGUMENT, "router, req and out must not be NULL");
    }
    let o = &mut *out;
    o.replica[0] = 0;
    o.node[0] = 0;
    o.attrs_msgpack = std::ptr::null_mut();
    o.attrs_len = 0;
    o.keys = std::ptr::null_mut();
    o.n_keys = 0;
    let request = match route_request(&*req) {
        Ok(r) => r,
        Err(e) => return fail(KVPOOL_INVALID_ARGUMENT, e),
    };
    let d = match (*r).client.route(request) {
        Ok(d) => d,
        Err(e) => return sdk_fail(&e),
    };
    fill_name(&mut o.replica, d.replica.as_str());
    fill_name(&mut o.node, d.node.as_deref().unwrap_or(""));
    o.cached_gpu = d.cached.gpu;
    o.cached_host = d.cached.host;
    o.cached_disk = d.cached.disk;
    o.cached_remote = d.cached.remote;
    o.held_ms = d.held_ms;
    o.est_ttft_ms = d.est_ttft_ms.unwrap_or(-1.0);
    o.from_fallback = c_int::from(matches!(d.source, DecisionSource::Fallback(_)));
    let attrs = encode_body(&d.attrs).unwrap_or_default();
    (o.attrs_msgpack, o.attrs_len) = boxed(attrs);
    let keys: Vec<kvpool_key_t> = d.keys.unwrap_or_default().into_iter().map(Into::into).collect();
    (o.keys, o.n_keys) = boxed(keys);
    KVPOOL_OK
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_route_decision_free(d: *mut kvpool_route_decision_t) {
    let Some(d) = d.as_mut() else { return };
    unbox(d.attrs_msgpack, d.attrs_len);
    unbox(d.keys, d.n_keys);
    d.attrs_msgpack = std::ptr::null_mut();
    d.attrs_len = 0;
    d.keys = std::ptr::null_mut();
    d.n_keys = 0;
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_router_started(r: *mut kvpool_router_t, id: *const c_char) {
    if let (Some(r), Ok(id)) = (r.as_ref(), cstr(id, "id")) {
        r.client.started(id);
    }
}

#[no_mangle]
pub unsafe extern "C" fn kvpool_router_finished(r: *mut kvpool_router_t, id: *const c_char, outcome: c_int) {
    let outcome = match outcome {
        1 => Outcome::Failed,
        2 => Outcome::Cancelled,
        _ => Outcome::Completed,
    };
    if let (Some(r), Ok(id)) = (r.as_ref(), cstr(id, "id")) {
        r.client.finished(id, outcome);
    }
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
    use std::collections::VecDeque;

    use kvpool_cuda::{
        CudaError, EngineConfig, GroupLayout, JobId, JobResult, KvLayout, LoadRequest, Priority, ScatterRequest, StageRequest, StagingId, StoreRequest,
        TensorLayout, TpRank, TransferEngine, ZeroCopy,
    };
    use kvpool_core::PoolEpoch;
    use parking_lot::Mutex;

    use super::*;

    /// `after_stream` meaning no dependency.
    pub const KVPOOL_NO_STREAM: u64 = u64::MAX;

    fn after(stream: u64) -> Option<u64> {
        (stream != KVPOOL_NO_STREAM).then_some(stream)
    }

    /// Opaque.
    pub struct kvpool_engine_t {
        engine: TransferEngine,
        /// Results taken from the engine and not yet reported. Moves from
        /// the engine into it happen under its lock.
        backlog: Mutex<VecDeque<JobResult>>,
    }

    /// Up to `cap` unreported results: the backlog's, then everything the
    /// engine has finished (`poll`), whose remainder stays in the backlog.
    fn poll_results(backlog: &Mutex<VecDeque<JobResult>>, cap: usize, poll: impl FnOnce() -> Vec<JobResult>) -> Vec<JobResult> {
        let mut b = backlog.lock();
        b.extend(poll());
        let k = cap.min(b.len());
        b.drain(..k).collect()
    }

    /// Takes the results of `ids` out of the backlog into `found`.
    fn take_backlog(backlog: &Mutex<VecDeque<JobResult>>, ids: &[JobId], found: &mut Vec<JobResult>) {
        let mut b = backlog.lock();
        b.retain(|r| {
            let hit = ids.contains(&r.job) && !found.iter().any(|f| f.job == r.job);
            if hit {
                found.push(r.clone());
            }
            !hit
        });
    }

    /// The results of `ids`, from the backlog and from `wait` (the engine's
    /// blocking wait, which returns only its own targets and stops waiting
    /// for one the engine no longer tracks). A concurrent poll may move a
    /// target from the engine into the backlog while `wait` runs, so the
    /// backlog is searched again afterwards; as such moves happen under the
    /// backlog lock, a target the engine gave up on is in the backlog by
    /// then unless another call already reported it.
    fn wait_results(backlog: &Mutex<VecDeque<JobResult>>, ids: &[JobId], wait: impl FnOnce(&[JobId]) -> Vec<JobResult>) -> Vec<JobResult> {
        let missing = |found: &[JobResult]| -> Vec<JobId> { ids.iter().copied().filter(|j| !found.iter().any(|r| r.job == *j)).collect() };
        let mut found = Vec::new();
        take_backlog(backlog, ids, &mut found);
        let rest = missing(&found);
        if !rest.is_empty() {
            found.extend(wait(&rest));
            let rest = missing(&found);
            if !rest.is_empty() {
                take_backlog(backlog, &rest, &mut found);
            }
        }
        found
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
        pub device: i32,
        pub cpus: *const u32,
        pub n_cpus: usize,
        pub prefault: c_int,
        pub prefault_bytes_per_sec: u64,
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

    pub(crate) fn cuda_status(e: &CudaError) -> kvpool_status_t {
        match e {
            CudaError::InvalidArgument(_) => KVPOOL_INVALID_ARGUMENT,
            CudaError::EpochChanged { .. } => KVPOOL_EPOCH_CHANGED,
            CudaError::StagingExhausted => KVPOOL_STAGING_EXHAUSTED,
            CudaError::Cuda { .. } => KVPOOL_CUDA_ERROR,
            CudaError::Unsupported(_) => KVPOOL_UNSUPPORTED,
            CudaError::ShutDown => KVPOOL_CLOSED,
        }
    }

    fn cuda_fail(e: &CudaError) -> kvpool_status_t {
        fail(cuda_status(e), e.to_string())
    }

    unsafe fn layout_of(p: *const kvpool_kv_layout_t) -> Result<KvLayout, String> {
        let l = p.as_ref().ok_or("layout is NULL")?;
        let mut groups = Vec::with_capacity(l.n_groups);
        for g in slice(l.groups, l.n_groups) {
            let replication = match g.replication {
                0 => Replication::Replicated { ranks: g.ranks },
                1 => Replication::PerRank { ranks: g.ranks },
                r => return Err(format!("group {}: unknown replication {r}", g.group_id)),
            };
            let tensors = slice(g.tensors, g.n_tensors)
                .iter()
                .map(|t| TensorLayout {
                    base_ptr: t.base_ptr,
                    num_blocks: t.num_blocks,
                    block_stride_bytes: t.block_stride_bytes,
                    page_bytes: t.page_bytes,
                    page_offset: t.page_offset,
                })
                .collect();
            groups.push(GroupLayout { group_id: g.group_id, blocks_per_slot: g.blocks_per_slot, replication, tensors });
        }
        Ok(KvLayout { device: l.device, groups })
    }

    /// `layout_device` is the device of a config that names none.
    pub(crate) unsafe fn engine_config(layout_device: i32, c: *const kvpool_engine_config_t) -> Result<EngineConfig, String> {
        let mut cfg = EngineConfig { device: layout_device, ..EngineConfig::default() };
        let Some(c) = c.as_ref() else { return Ok(cfg) };
        if c.device >= 0 {
            cfg.device = c.device;
        }
        if c.n_cpus > 0 && c.cpus.is_null() {
            return Err("cpus is NULL".into());
        }
        cfg.cpus = slice(c.cpus, c.n_cpus).iter().map(|&cpu| cpu as usize).collect();
        cfg.tp = TpRank { rank: c.rank, ranks: c.ranks.max(1) };
        if c.staging_bytes != 0 {
            cfg.staging_bytes = c.staging_bytes;
        }
        if c.chunk_bytes != 0 {
            cfg.chunk_bytes = c.chunk_bytes;
        }
        if c.copy_threads != 0 {
            cfg.copy_threads = c.copy_threads;
        }
        cfg.numa = match c.numa {
            n if n < 0 => None,
            n => Some(u16::try_from(n).map_err(|_| format!("numa {n} out of range"))?),
        };
        if c.gpu_staging_bytes != 0 {
            cfg.gpu_staging_bytes = c.gpu_staging_bytes;
        }
        cfg.zero_copy = match c.zero_copy {
            0 => ZeroCopy::Auto,
            1 => ZeroCopy::Off,
            2 => ZeroCopy::Force,
            z => return Err(format!("unknown zero_copy mode {z}")),
        };
        cfg.prefault_write = match c.prefault {
            0 => true,
            1 => false,
            p => return Err(format!("unknown prefault mode {p}")),
        };
        cfg.prefault_bytes_per_sec = match c.prefault_bytes_per_sec {
            0 => kvpool_cuda::DEFAULT_PREFAULT_BYTES_PER_SEC,
            u64::MAX => 0,
            r => r,
        };
        Ok(cfg)
    }

    fn priority(expedited: c_int) -> Priority {
        if expedited != 0 {
            Priority::Expedited
        } else {
            Priority::Normal
        }
    }

    fn result_of(r: &JobResult) -> kvpool_job_result_t {
        kvpool_job_result_t {
            job: r.job.0,
            status: r.status.as_ref().map_or_else(cuda_status, |_| KVPOOL_OK),
            bytes: r.bytes,
            elapsed_us: r.elapsed_us,
        }
    }

    #[no_mangle]
    pub unsafe extern "C" fn kvpool_engine_new(
        worker: *const kvpool_session_t,
        layout: *const kvpool_kv_layout_t,
        cfg: *const kvpool_engine_config_t,
        out: *mut *mut kvpool_engine_t,
    ) -> kvpool_status_t {
        let (Some(worker), false) = (worker.as_ref(), out.is_null()) else {
            return fail(KVPOOL_INVALID_ARGUMENT, "worker and out must not be NULL");
        };
        *out = std::ptr::null_mut();
        let Some(pool) = worker.session.pool() else {
            return fail(KVPOOL_DETACHED, "the worker session has no pool (not connected yet, or not a worker)");
        };
        let layout = match layout_of(layout) {
            Ok(l) => l,
            Err(e) => return fail(KVPOOL_INVALID_ARGUMENT, e),
        };
        let cfg = match engine_config(layout.device, cfg) {
            Ok(c) => c,
            Err(e) => return fail(KVPOOL_INVALID_ARGUMENT, e),
        };
        match TransferEngine::new(pool.view(), layout, cfg) {
            Ok(engine) => {
                *out = Box::into_raw(Box::new(kvpool_engine_t { engine, backlog: Mutex::new(VecDeque::new()) }));
                KVPOOL_OK
            }
            Err(e) => cuda_fail(&e),
        }
    }

    #[no_mangle]
    pub unsafe extern "C" fn kvpool_engine_free(e: *mut kvpool_engine_t) {
        if !e.is_null() {
            let e = Box::from_raw(e);
            e.engine.shutdown();
        }
    }

    #[no_mangle]
    pub unsafe extern "C" fn kvpool_engine_epoch(e: *const kvpool_engine_t) -> u64 {
        e.as_ref().map_or(0, |e| e.engine.epoch().0)
    }

    #[no_mangle]
    pub unsafe extern "C" fn kvpool_engine_remap(e: *mut kvpool_engine_t, worker: *const kvpool_session_t) -> kvpool_status_t {
        let (Some(e), Some(worker)) = (e.as_ref(), worker.as_ref()) else {
            return fail(KVPOOL_INVALID_ARGUMENT, "engine and worker must not be NULL");
        };
        let Some(pool) = worker.session.pool() else {
            return fail(KVPOOL_DETACHED, "the worker session has no pool");
        };
        match e.engine.remap(pool.view()) {
            Ok(()) => KVPOOL_OK,
            Err(err) => cuda_fail(&err),
        }
    }

    unsafe fn submit(job: *mut u64, r: Result<JobId, CudaError>) -> kvpool_status_t {
        match r {
            Ok(id) => {
                if !job.is_null() {
                    *job = id.0;
                }
                KVPOOL_OK
            }
            Err(e) => cuda_fail(&e),
        }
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
        let Some(e) = e.as_ref() else { return fail(KVPOOL_INVALID_ARGUMENT, "engine is NULL") };
        let req = LoadRequest {
            group,
            epoch: PoolEpoch(epoch),
            slots: slice(slots, n_slots),
            gpu_blocks: slice(gpu_blocks, n_blocks),
            after_stream: after(after_stream),
            priority: priority(expedited),
        };
        submit(job, e.engine.load(&req))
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
        let Some(e) = e.as_ref() else { return fail(KVPOOL_INVALID_ARGUMENT, "engine is NULL") };
        let req = StoreRequest { group, epoch: PoolEpoch(epoch), gpu_blocks: slice(gpu_blocks, n_blocks), slots: slice(slots, n_slots), after_stream: after(after_stream) };
        submit(job, e.engine.store(&req))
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
        expedited: c_int,
        out: *mut kvpool_staged_t,
    ) -> kvpool_status_t {
        let (Some(e), false) = (e.as_ref(), out.is_null()) else {
            return fail(KVPOOL_INVALID_ARGUMENT, "engine and out must not be NULL");
        };
        let req = StageRequest { group, epoch: PoolEpoch(epoch), slots: slice(slots, n_slots), total_slots, after_stream: after(after_stream), priority: priority(expedited) };
        match e.engine.stage(&req) {
            Ok(s) => {
                *out = kvpool_staged_t {
                    id: s.id.0,
                    job: s.job.0,
                    gather_ptr: s.gather_ptr,
                    gather_bytes: s.gather_bytes,
                    shard_offset: s.shard_offset,
                    shard_bytes: s.shard_bytes,
                    shard_slots: s.shard_slots,
                };
                KVPOOL_OK
            }
            Err(err) => cuda_fail(&err),
        }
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
        expedited: c_int,
        job: *mut u64,
    ) -> kvpool_status_t {
        let Some(e) = e.as_ref() else { return fail(KVPOOL_INVALID_ARGUMENT, "engine is NULL") };
        let req = ScatterRequest {
            group,
            gathered_ptr,
            gathered_bytes,
            total_slots,
            gpu_blocks: slice(gpu_blocks, n_blocks),
            after_stream: after(after_stream),
            release: (release_staging != 0).then_some(StagingId(release_staging)),
            priority: priority(expedited),
        };
        submit(job, e.engine.scatter(&req))
    }

    #[no_mangle]
    pub unsafe extern "C" fn kvpool_engine_release_staging(e: *mut kvpool_engine_t, staging: u64) {
        if let Some(e) = e.as_ref() {
            e.engine.release_staging(StagingId(staging));
        }
    }

    #[no_mangle]
    pub unsafe extern "C" fn kvpool_engine_poll(e: *mut kvpool_engine_t, out: *mut kvpool_job_result_t, cap: usize, n: *mut usize) -> kvpool_status_t {
        let Some(e) = e.as_ref() else { return fail(KVPOOL_INVALID_ARGUMENT, "engine is NULL") };
        if n.is_null() || (cap > 0 && out.is_null()) {
            return fail(KVPOOL_INVALID_ARGUMENT, "out and n must not be NULL");
        }
        let results = poll_results(&e.backlog, cap, || e.engine.poll());
        for (i, r) in results.iter().enumerate() {
            *out.add(i) = result_of(r);
        }
        *n = results.len();
        KVPOOL_OK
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
        let Some(e) = e.as_ref() else { return fail(KVPOOL_INVALID_ARGUMENT, "engine is NULL") };
        if n.is_null() {
            return fail(KVPOOL_INVALID_ARGUMENT, "n must not be NULL");
        }
        if n_jobs > cap || (n_jobs > 0 && out.is_null()) {
            *n = n_jobs;
            return fail(KVPOOL_BUFFER_TOO_SMALL, format!("{n_jobs} jobs need a result buffer of {n_jobs}, have {cap}"));
        }
        let ids: Vec<JobId> = slice(jobs, n_jobs).iter().map(|&j| JobId(j)).collect();
        let timeout = (timeout_ms != 0).then(|| Duration::from_millis(timeout_ms as u64));
        let found = wait_results(&e.backlog, &ids, |rest| e.engine.wait(rest, timeout));
        for (i, r) in found.iter().enumerate() {
            *out.add(i) = result_of(r);
        }
        *n = found.len();
        KVPOOL_OK
    }

    #[cfg(test)]
    mod tests {
        use std::collections::{HashMap, HashSet};
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Condvar;

        use super::*;

        /// The engine's completion table: `poll` takes everything finished,
        /// `wait` takes its targets and gives up on ones no longer live.
        #[derive(Default)]
        struct Table {
            state: std::sync::Mutex<(HashMap<JobId, JobResult>, HashSet<JobId>)>,
            cv: Condvar,
        }

        impl Table {
            fn finish(&self, id: JobId) {
                self.state.lock().unwrap().0.insert(id, JobResult { job: id, status: Ok(()), bytes: 0, elapsed_us: 0 });
                self.cv.notify_all();
            }

            fn poll(&self) -> Vec<JobResult> {
                let mut st = self.state.lock().unwrap();
                let (done, live) = &mut *st;
                let out: Vec<JobResult> = done.drain().map(|(_, r)| r).collect();
                for r in &out {
                    live.remove(&r.job);
                }
                out
            }

            fn wait(&self, ids: &[JobId]) -> Vec<JobResult> {
                let mut out = Vec::new();
                let mut pending = ids.to_vec();
                let mut st = self.state.lock().unwrap();
                loop {
                    pending.retain(|id| {
                        let (done, live) = &mut *st;
                        if let Some(r) = done.remove(id) {
                            live.remove(id);
                            out.push(r);
                            false
                        } else {
                            live.contains(id)
                        }
                    });
                    if pending.is_empty() {
                        return out;
                    }
                    st = self.cv.wait(st).unwrap();
                }
            }
        }

        /// Waits without a timeout get every target unless a concurrent
        /// poll reported it, and every result is reported exactly once.
        #[test]
        fn wait_and_poll_report_each_result_once() {
            const JOBS: u64 = 4000;
            const WAITERS: u64 = 4;
            let table = Table::default();
            table.state.lock().unwrap().1.extend((0..JOBS).map(JobId));
            let backlog = Mutex::new(VecDeque::new());
            let stop = AtomicBool::new(false);
            let (polled, waited) = std::thread::scope(|scope| {
                scope.spawn(|| {
                    for j in 0..JOBS {
                        table.finish(JobId(j));
                        if j % 16 == 0 {
                            std::thread::yield_now();
                        }
                    }
                });
                let poller = scope.spawn(|| {
                    let mut got = Vec::new();
                    while !stop.load(Ordering::Acquire) {
                        got.extend(poll_results(&backlog, 1, || table.poll()));
                        std::thread::sleep(Duration::from_micros(50));
                    }
                    got
                });
                let waiters: Vec<_> = (0..WAITERS)
                    .map(|w| {
                        let (table, backlog) = (&table, &backlog);
                        scope.spawn(move || {
                            let mine: Vec<JobId> = (w..JOBS).step_by(WAITERS as usize).map(JobId).collect();
                            let mut got = Vec::new();
                            for batch in mine.chunks(5) {
                                let r = wait_results(backlog, batch, |rest| table.wait(rest));
                                // A target not returned was reported by a poll.
                                let b = backlog.lock();
                                for j in batch.iter().filter(|j| !r.iter().any(|r| r.job == **j)) {
                                    assert!(!b.iter().any(|r| r.job == *j), "wait returned without {j:?}, which is in the backlog");
                                }
                                drop(b);
                                got.extend(r);
                            }
                            got
                        })
                    })
                    .collect();
                let waited: Vec<_> = waiters.into_iter().map(|h| h.join()).collect();
                stop.store(true, Ordering::Release);
                let polled = poller.join().unwrap();
                (polled, waited.into_iter().flat_map(|r| r.unwrap()).collect::<Vec<JobResult>>())
            });
            let mut seen = HashSet::new();
            for r in polled.iter().chain(&waited) {
                assert!(seen.insert(r.job), "{:?} reported twice", r.job);
            }
            assert_eq!(seen.len() as u64, JOBS, "{} results reported by neither poll nor wait", JOBS - seen.len() as u64);
            assert!(backlog.lock().is_empty());
        }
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

