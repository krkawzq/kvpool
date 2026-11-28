//! Python module `kvpool._native`. The authoritative Python signatures are
//! `python/kvpool/_native.pyi`; every class and function there has its
//! counterpart here, as a thin layer over `kvpool-sdk` and `kvpool-cuda`.
//!
//! Every method that may wait releases the GIL (`py.detach`). Python
//! fallbacks injected into `RouterClient` are called on the routing thread
//! with the GIL re-acquired.

#![allow(clippy::too_many_arguments)]

mod logging;

use std::collections::BTreeMap;
use std::time::Duration;

use pyo3::exceptions::{PyException, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};
use pyo3::PyTypeInfo;

use kvpool_core::key::{self, BlockExtra, BlockKey, Namespace};
use kvpool_core::{GroupKind, LeaseId, PoolEpoch, QueuedRequest, ReplicaName, Replication, ReservationId, TransferCounters};
use kvpool_proto::front::Outcome;
use kvpool_proto::hello::Role;
use kvpool_proto::WireError;
use kvpool_sdk::session::{AcquireOptions, BatchItem, BatchResult, QueryOptions};
use kvpool_sdk::{CallStatus, DecisionSource, PrefixKind, RouteInput, SdkError, SessionConfig, SessionState};

pyo3::create_exception!(_native, KvpoolError, PyException);
pyo3::create_exception!(_native, SchemaMismatch, KvpoolError);
pyo3::create_exception!(_native, VersionMismatch, KvpoolError);
pyo3::create_exception!(_native, BadRequest, KvpoolError);
pyo3::create_exception!(_native, EpochChanged, KvpoolError);
pyo3::create_exception!(_native, CudaError, KvpoolError);

// Codes shared with the C ABI (`kvpool_status_t`).
const CODE_EPOCH_CHANGED: u16 = 5;
const CODE_SCHEMA_MISMATCH: u16 = 6;
const CODE_VERSION_MISMATCH: u16 = 7;
const CODE_BAD_REQUEST: u16 = 8;
const CODE_UNSUPPORTED: u16 = 9;
const CODE_INTERNAL: u16 = 10;
const CODE_CLOSED: u16 = 102;
const CODE_INVALID_ARGUMENT: u16 = 104;
const CODE_CUDA_ERROR: u16 = 106;
const CODE_STAGING_EXHAUSTED: u16 = 107;

/// An exception of class `T` with its `code` attribute set.
fn kv_err<T: PyTypeInfo>(code: u16, msg: impl Into<String>) -> PyErr {
    let msg = msg.into();
    Python::attach(|py| {
        let e = PyErr::new::<T, _>(msg);
        let _ = e.value(py).setattr("code", code);
        e
    })
}

fn sdk_err(e: SdkError) -> PyErr {
    let msg = e.to_string();
    match e {
        SdkError::Wire(WireError::SchemaMismatch { .. }) => kv_err::<SchemaMismatch>(CODE_SCHEMA_MISMATCH, msg),
        SdkError::Wire(WireError::VersionMismatch { .. }) => kv_err::<VersionMismatch>(CODE_VERSION_MISMATCH, msg),
        SdkError::Wire(WireError::EpochChanged { .. }) => kv_err::<EpochChanged>(CODE_EPOCH_CHANGED, msg),
        SdkError::Wire(WireError::BadRequest { .. }) | SdkError::Config(_) | SdkError::NoCandidates => kv_err::<BadRequest>(CODE_BAD_REQUEST, msg),
        other => kv_err::<KvpoolError>(other.code() as u16, msg),
    }
}

fn bad_request(msg: impl Into<String>) -> PyErr {
    kv_err::<BadRequest>(CODE_BAD_REQUEST, msg)
}

fn wire_status(e: &WireError) -> &'static str {
    match e {
        WireError::Busy { .. } => "busy",
        WireError::Overloaded { .. } => "overloaded",
        WireError::Gone => "gone",
        WireError::Expired => "expired",
        WireError::EpochChanged { .. } => "epoch_changed",
        WireError::SchemaMismatch { .. } | WireError::VersionMismatch { .. } | WireError::BadRequest { .. } => "bad_request",
        WireError::Unsupported { .. } => "unsupported",
        WireError::Internal { .. } => "internal",
    }
}

fn status_str(s: &CallStatus) -> &'static str {
    match s {
        CallStatus::Ok => "ok",
        CallStatus::Skipped => "skipped",
        CallStatus::Busy { .. } => "busy",
        CallStatus::Overloaded { .. } => "overloaded",
        CallStatus::Timeout => "timeout",
        CallStatus::Detached => "detached",
        CallStatus::Closed => "closed",
        CallStatus::Error(e) => wire_status(e),
    }
}

fn duration_ms(ms: f64, what: &str) -> PyResult<Duration> {
    if !ms.is_finite() || ms < 0.0 {
        return Err(PyValueError::new_err(format!("{what} must be a non-negative number of milliseconds")));
    }
    Ok(Duration::from_secs_f64(ms / 1000.0))
}

/// Token ids given as a sequence of ints or as bytes of little-endian
/// 32-bit ids (an `array("i")` buffer): a long prompt converts in one copy
/// instead of one Python int per token.
fn tokens_of(obj: &Bound<'_, PyAny>) -> PyResult<Vec<u32>> {
    if let Ok(b) = obj.cast::<PyBytes>() {
        let raw = b.as_bytes();
        if raw.len() % 4 != 0 {
            return Err(PyValueError::new_err(format!("token bytes must hold 4 bytes per token, got {}", raw.len())));
        }
        return Ok(raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
    }
    obj.extract()
}

fn opt_duration_ms(ms: Option<f64>, what: &str) -> PyResult<Option<Duration>> {
    ms.map(|m| duration_ms(m, what)).transpose()
}

fn parse_keys(b: &[u8]) -> PyResult<Vec<BlockKey>> {
    key::decode_keys(b).map_err(|e| PyValueError::new_err(e.to_string()))
}

fn key_bytes<'py>(py: Python<'py>, keys: &[BlockKey]) -> Bound<'py, PyBytes> {
    PyBytes::new(py, &key::encode_keys(keys))
}

fn parse_parent(parent: &[u8]) -> PyResult<BlockKey> {
    match parent.len() {
        0 => Ok(BlockKey::NONE),
        16 => Ok(BlockKey::from_le_bytes(parent.try_into().unwrap())),
        n => Err(PyValueError::new_err(format!("parent key must be 16 bytes, got {n}"))),
    }
}

fn parse_extras(extras: Vec<(u32, Vec<u8>)>) -> PyResult<Vec<BlockExtra>> {
    extras
        .into_iter()
        .map(|(block, h)| {
            let arr: [u8; 16] = h.as_slice().try_into().map_err(|_| PyValueError::new_err("extra hashes must be 16 bytes"))?;
            Ok(BlockExtra { block, hash: u128::from_le_bytes(arr) })
        })
        .collect()
}

fn key_err(e: key::KeyError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn replica_name(s: &str) -> PyResult<ReplicaName> {
    ReplicaName::new(s).map_err(|e| bad_request(e.to_string()))
}

fn metrics_dict<'py>(py: Python<'py>, m: BTreeMap<String, f64>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (k, v) in m {
        d.set_item(k, v)?;
    }
    Ok(d)
}

// ---- keys ------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (fingerprint, group_id, tenant = b"".to_vec(), adapter = None))]
fn namespace(fingerprint: u64, group_id: u32, tenant: Vec<u8>, adapter: Option<Vec<u8>>) -> u64 {
    key::namespace(fingerprint, group_id, &tenant, adapter.as_deref()).0
}

#[pyfunction]
#[pyo3(signature = (ns, tokens, block_tokens, extras = Vec::new(), parent = b"".to_vec(), first_block = 0))]
fn chain_keys<'py>(
    py: Python<'py>,
    ns: u64,
    tokens: &Bound<'py, PyAny>,
    block_tokens: u32,
    extras: Vec<(u32, Vec<u8>)>,
    parent: Vec<u8>,
    first_block: u32,
) -> PyResult<Bound<'py, PyBytes>> {
    let tokens = tokens_of(tokens)?;
    let parent = parse_parent(&parent)?;
    let extras = parse_extras(extras)?;
    let keys = py.detach(|| key::extend_keys(Namespace(ns), parent, first_block, &tokens, block_tokens, &extras)).map_err(key_err)?;
    Ok(key_bytes(py, &keys))
}

#[pyfunction]
fn combine_extra<'py>(py: Python<'py>, parts: Vec<Vec<u8>>) -> Bound<'py, PyBytes> {
    let refs: Vec<&[u8]> = parts.iter().map(Vec::as_slice).collect();
    PyBytes::new(py, &key::combine_extra(&refs).to_le_bytes())
}

#[pyfunction]
fn multimodal_extra<'py>(py: Python<'py>, items: Vec<(Vec<u8>, i64)>) -> Bound<'py, PyBytes> {
    let refs: Vec<(&[u8], i64)> = items.iter().map(|(h, o)| (h.as_slice(), *o)).collect();
    PyBytes::new(py, &key::multimodal_extra(&refs).to_le_bytes())
}

#[pyfunction]
#[pyo3(signature = (items, block_tokens, num_tokens = None))]
fn multimodal_block_extras<'py>(
    py: Python<'py>,
    items: Vec<(Vec<u8>, u64, u64)>,
    block_tokens: u32,
    num_tokens: Option<u64>,
) -> PyResult<Vec<(u32, Bound<'py, PyBytes>)>> {
    let refs: Vec<key::MultimodalItem<'_>> = items.iter().map(|(hash, start, length)| key::MultimodalItem { hash, start: *start, length: *length }).collect();
    let extras = key::multimodal_block_extras(&refs, block_tokens, num_tokens.unwrap_or(u64::MAX)).map_err(key_err)?;
    Ok(extras.iter().map(|e| (e.block, PyBytes::new(py, &e.hash.to_le_bytes()))).collect())
}

#[pyclass(module = "kvpool._native")]
struct KeyChain {
    inner: key::KeyChain,
}

#[pymethods]
impl KeyChain {
    #[new]
    #[pyo3(signature = (ns, block_tokens, parent = b"".to_vec(), blocks = 0))]
    fn new(ns: u64, block_tokens: u32, parent: Vec<u8>, blocks: u32) -> PyResult<Self> {
        let parent = parse_parent(&parent)?;
        Ok(KeyChain { inner: key::KeyChain::resume(Namespace(ns), block_tokens, parent, blocks).map_err(key_err)? })
    }

    #[getter]
    fn parent<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.parent().to_le_bytes())
    }

    #[getter]
    fn blocks(&self) -> u32 {
        self.inner.blocks()
    }

    #[pyo3(signature = (tokens, extras = Vec::new()))]
    fn extend<'py>(&mut self, py: Python<'py>, tokens: &Bound<'py, PyAny>, extras: Vec<(u32, Vec<u8>)>) -> PyResult<Bound<'py, PyBytes>> {
        let tokens = tokens_of(tokens)?;
        let extras = parse_extras(extras)?;
        let keys = self.inner.extend(&tokens, &extras).map_err(key_err)?;
        Ok(key_bytes(py, &keys))
    }
}

#[pyfunction]
fn shard_range(total: u32, ranks: u32, rank: u32) -> PyResult<(u32, u32)> {
    if ranks == 0 || rank >= ranks {
        return Err(PyValueError::new_err(format!("rank {rank} out of {ranks}")));
    }
    let r = kvpool_cuda::shard_range(total, ranks, rank);
    Ok((r.start, r.end))
}

#[pyfunction]
fn padded_shard_slots(total: u32, ranks: u32) -> PyResult<u32> {
    if ranks == 0 {
        return Err(PyValueError::new_err("ranks must be positive"));
    }
    Ok(kvpool_cuda::padded_shard_slots(total, ranks))
}

// ---- schema and records --------------------------------------------------

fn replication_of(name: &str, ranks: u32) -> PyResult<Replication> {
    match name {
        "replicated" => Ok(Replication::Replicated { ranks }),
        "per_rank" => Ok(Replication::PerRank { ranks }),
        other => Err(PyValueError::new_err(format!("replication must be 'replicated' or 'per_rank', not {other:?}"))),
    }
}

fn replication_name(r: Replication) -> &'static str {
    match r {
        Replication::Replicated { .. } => "replicated",
        Replication::PerRank { .. } => "per_rank",
    }
}

#[pyclass(module = "kvpool._native", frozen)]
struct GroupSpec {
    inner: kvpool_core::GroupSpec,
}

#[pymethods]
impl GroupSpec {
    #[new]
    #[pyo3(signature = (id, kind, bytes_per_block, replication, ranks, cacheable = true, window_tokens = None, block_tokens = None))]
    fn new(
        id: u32,
        kind: &str,
        bytes_per_block: u64,
        replication: &str,
        ranks: u32,
        cacheable: bool,
        window_tokens: Option<u32>,
        block_tokens: Option<u32>,
    ) -> PyResult<Self> {
        let kind = match (kind, window_tokens) {
            ("full", None) => GroupKind::Full,
            ("state", None) => GroupKind::State,
            ("sliding", Some(w)) => GroupKind::Sliding { window_tokens: w },
            ("sliding", None) => return Err(PyValueError::new_err("sliding groups need window_tokens")),
            ("full" | "state", Some(_)) => return Err(PyValueError::new_err("window_tokens applies to sliding groups only")),
            (other, _) => return Err(PyValueError::new_err(format!("kind must be 'full', 'sliding' or 'state', not {other:?}"))),
        };
        let replication = replication_of(replication, ranks)?;
        Ok(GroupSpec { inner: kvpool_core::GroupSpec { id, kind, bytes_per_block, replication, cacheable, block_tokens } })
    }

    #[getter]
    fn id(&self) -> u32 {
        self.inner.id
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner.kind {
            GroupKind::Full => "full",
            GroupKind::Sliding { .. } => "sliding",
            GroupKind::State => "state",
        }
    }

    #[getter]
    fn window_tokens(&self) -> Option<u32> {
        match self.inner.kind {
            GroupKind::Sliding { window_tokens } => Some(window_tokens),
            _ => None,
        }
    }

    #[getter]
    fn bytes_per_block(&self) -> u64 {
        self.inner.bytes_per_block
    }

    #[getter]
    fn replication(&self) -> &'static str {
        replication_name(self.inner.replication)
    }

    #[getter]
    fn ranks(&self) -> u32 {
        self.inner.replication.ranks()
    }

    #[getter]
    fn cacheable(&self) -> bool {
        self.inner.cacheable
    }

    #[getter]
    fn block_tokens(&self) -> Option<u32> {
        self.inner.block_tokens
    }

    fn __repr__(&self) -> String {
        format!("GroupSpec({:?})", self.inner)
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other.cast::<GroupSpec>().is_ok_and(|o| o.get().inner == self.inner)
    }
}

#[pyclass(module = "kvpool._native", frozen)]
struct Schema {
    inner: kvpool_core::Schema,
}

fn schema_err(e: kvpool_core::SchemaError) -> PyErr {
    match e {
        kvpool_core::SchemaError::Mismatch(m) => kv_err::<SchemaMismatch>(CODE_SCHEMA_MISMATCH, m),
        other => bad_request(other.to_string()),
    }
}

#[pymethods]
impl Schema {
    #[new]
    fn new(name: String, fingerprint: u64, block_tokens: u32, min_useful_hit_tokens: u32, groups: Vec<Py<GroupSpec>>) -> PyResult<Self> {
        let groups = groups.iter().map(|g| g.get().inner.clone()).collect();
        let inner = kvpool_core::Schema { name, fingerprint, block_tokens, min_useful_hit_tokens, groups };
        inner.validate().map_err(schema_err)?;
        Ok(Schema { inner })
    }

    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    #[getter]
    fn fingerprint(&self) -> u64 {
        self.inner.fingerprint
    }

    #[getter]
    fn block_tokens(&self) -> u32 {
        self.inner.block_tokens
    }

    #[getter]
    fn min_useful_hit_tokens(&self) -> u32 {
        self.inner.min_useful_hit_tokens
    }

    #[getter]
    fn groups(&self) -> Vec<GroupSpec> {
        self.inner.groups.iter().map(|g| GroupSpec { inner: g.clone() }).collect()
    }

    fn group(&self, id: u32) -> PyResult<GroupSpec> {
        self.inner.group(id).map(|g| GroupSpec { inner: g.clone() }).ok_or_else(|| bad_request(format!("schema has no group {id}")))
    }

    fn route_group(&self) -> Option<GroupSpec> {
        self.inner.route_group().map(|g| GroupSpec { inner: g.clone() })
    }

    fn group_block_tokens(&self, id: u32) -> PyResult<u32> {
        self.inner.group_block_tokens(id).map_err(schema_err)
    }

    fn min_useful_blocks(&self, group: u32) -> PyResult<u32> {
        self.inner.min_useful_blocks(group).map_err(schema_err)
    }

    fn check_compatible(&self, other: PyRef<'_, Schema>) -> PyResult<()> {
        self.inner.check_compatible(&other.inner).map_err(schema_err)
    }

    #[pyo3(signature = (group, tenant = b"".to_vec(), adapter = None))]
    fn namespace(&self, group: u32, tenant: Vec<u8>, adapter: Option<Vec<u8>>) -> PyResult<u64> {
        Ok(self.inner.namespace(group, &tenant, adapter.as_deref()).map_err(schema_err)?.0)
    }

    #[pyo3(signature = (group, tokens, tenant = b"".to_vec(), adapter = None, extras = Vec::new()))]
    fn keys<'py>(
        &self,
        py: Python<'py>,
        group: u32,
        tokens: &Bound<'py, PyAny>,
        tenant: Vec<u8>,
        adapter: Option<Vec<u8>>,
        extras: Vec<(u32, Vec<u8>)>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let tokens = tokens_of(tokens)?;
        let extras = parse_extras(extras)?;
        let schema = &self.inner;
        let keys = py.detach(|| kvpool_sdk::keys::request_keys(schema, group, &tenant, adapter.as_deref(), &tokens, &extras)).map_err(schema_err)?;
        Ok(key_bytes(py, &keys))
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[staticmethod]
    fn from_json(s: &str) -> PyResult<Schema> {
        let inner: kvpool_core::Schema = serde_json::from_str(s).map_err(|e| bad_request(format!("schema JSON: {e}")))?;
        inner.validate().map_err(schema_err)?;
        Ok(Schema { inner })
    }

    fn __repr__(&self) -> String {
        format!("Schema(name={:?}, fingerprint={:#x}, groups={})", self.inner.name, self.inner.fingerprint, self.inner.groups.len())
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other.cast::<Schema>().is_ok_and(|o| o.get().inner == self.inner)
    }
}

#[pyclass(module = "kvpool._native", frozen)]
struct ReplicaSpec {
    inner: kvpool_core::ReplicaSpec,
}

#[pymethods]
impl ReplicaSpec {
    #[new]
    #[pyo3(signature = (name, node, schema_fp, gpu_capacity_blocks, attrs = None))]
    fn new(name: &str, node: String, schema_fp: u64, gpu_capacity_blocks: u64, attrs: Option<BTreeMap<String, String>>) -> PyResult<Self> {
        Ok(ReplicaSpec { inner: kvpool_core::ReplicaSpec { name: replica_name(name)?, node, schema_fp, gpu_capacity_blocks, attrs: attrs.unwrap_or_default() } })
    }

    #[getter]
    fn name(&self) -> &str {
        self.inner.name.as_str()
    }

    #[getter]
    fn node(&self) -> &str {
        &self.inner.node
    }

    #[getter]
    fn attrs(&self) -> BTreeMap<String, String> {
        self.inner.attrs.clone()
    }

    fn __repr__(&self) -> String {
        format!("ReplicaSpec(name={:?}, node={:?})", self.inner.name.as_str(), self.inner.node)
    }
}

#[pyclass(module = "kvpool._native", frozen)]
struct LoadReport {
    inner: kvpool_core::LoadReport,
}

#[pymethods]
impl LoadReport {
    #[new]
    #[pyo3(signature = (
        replica, seq, *, waiting = Vec::new(), prefilling = Vec::new(), decoding = 0, decoding_kv_tokens = 0, kv_usage = 0.0,
        step_tokens = 0, step_ms = 0.0, step_prefill_tokens = 0, h2d_bytes = 0, h2d_busy_us = 0, h2d_jobs = 0, d2h_bytes = 0, d2h_busy_us = 0,
        d2h_jobs = 0,
        h2d_failures = 0,
        d2h_failures = 0
    ))]
    fn new(
        replica: &str,
        seq: u64,
        waiting: Vec<(String, u32, u32)>,
        prefilling: Vec<(String, u32, u32)>,
        decoding: u32,
        decoding_kv_tokens: u64,
        kv_usage: f32,
        step_tokens: u32,
        step_ms: f32,
        step_prefill_tokens: u32,
        h2d_bytes: u64,
        h2d_busy_us: u64,
        h2d_jobs: u64,
        d2h_bytes: u64,
        d2h_busy_us: u64,
        d2h_jobs: u64,
        h2d_failures: u64,
        d2h_failures: u64,
    ) -> PyResult<Self> {
        let queue = |v: Vec<(String, u32, u32)>| v.into_iter().map(|(id, p, c)| QueuedRequest(id, p, c)).collect();
        Ok(LoadReport {
            inner: kvpool_core::LoadReport {
                replica: replica_name(replica)?,
                seq,
                at_ms: 0,
                waiting: queue(waiting),
                prefilling: queue(prefilling),
                decoding,
                decoding_kv_tokens,
                kv_usage,
                step_tokens,
                step_ms,
                step_prefill_tokens,
                transfer: TransferCounters { h2d_bytes, h2d_busy_us, h2d_jobs, d2h_bytes, d2h_busy_us, d2h_jobs, h2d_failures, d2h_failures },
            },
        })
    }

    /// The cumulative transfer counters carried by this report.
    #[getter]
    fn transfer<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let t = self.inner.transfer;
        let d = PyDict::new(py);
        for (k, v) in [
            ("h2d_bytes", t.h2d_bytes),
            ("h2d_busy_us", t.h2d_busy_us),
            ("h2d_jobs", t.h2d_jobs),
            ("d2h_bytes", t.d2h_bytes),
            ("d2h_busy_us", t.d2h_busy_us),
            ("d2h_jobs", t.d2h_jobs),
            ("h2d_failures", t.h2d_failures),
            ("d2h_failures", t.d2h_failures),
        ] {
            d.set_item(k, v)?;
        }
        Ok(d)
    }
}

#[pyclass(module = "kvpool._native", frozen)]
struct GpuEvent {
    inner: kvpool_core::GpuEvent,
}

#[pymethods]
impl GpuEvent {
    #[staticmethod]
    fn stored(group: u32, parent: Vec<u8>, keys: Vec<u8>) -> PyResult<GpuEvent> {
        Ok(GpuEvent { inner: kvpool_core::GpuEvent::Stored { group, parent: parse_parent(&parent)?, keys: parse_keys(&keys)?.into() } })
    }

    #[staticmethod]
    fn removed(group: u32, keys: Vec<u8>) -> PyResult<GpuEvent> {
        Ok(GpuEvent { inner: kvpool_core::GpuEvent::Removed { group, keys: parse_keys(&keys)?.into() } })
    }

    #[staticmethod]
    fn cleared() -> GpuEvent {
        GpuEvent { inner: kvpool_core::GpuEvent::Cleared }
    }

    /// The complete resident key set of `group` (answer to
    /// `gpu_resync_requested` and after registration).
    #[staticmethod]
    fn snapshot(group: u32, keys: Vec<u8>) -> PyResult<GpuEvent> {
        Ok(GpuEvent { inner: kvpool_core::GpuEvent::Snapshot { group, keys: parse_keys(&keys)?.into() } })
    }

    fn __repr__(&self) -> String {
        format!("GpuEvent({:?})", self.inner)
    }
}

// ---- cache session ---------------------------------------------------------

#[pyclass(module = "kvpool._native", frozen)]
struct Prefix {
    inner: kvpool_sdk::Prefix,
}

#[pymethods]
impl Prefix {
    #[getter]
    fn ready(&self) -> u32 {
        self.inner.ready
    }

    #[getter]
    fn pending(&self) -> u32 {
        self.inner.pending
    }

    #[getter]
    fn eta_ms(&self) -> u32 {
        self.inner.eta_ms
    }

    #[getter]
    fn tiers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let t = self.inner.tiers;
        let d = PyDict::new(py);
        d.set_item("gpu", t.gpu)?;
        d.set_item("host", t.host)?;
        d.set_item("disk", t.disk)?;
        d.set_item("remote", t.remote)?;
        Ok(d)
    }

    /// Non-zero: the fill of the key after `ready + pending` was refused
    /// because the daemon's fill budget is exhausted; for this many ms the
    /// session does not query that key and the ones after it again.
    #[getter]
    fn busy_retry_ms(&self) -> u32 {
        self.inner.busy_retry_ms
    }

    #[getter]
    fn status(&self) -> &'static str {
        status_str(&self.inner.status)
    }

    #[getter]
    fn state(&self) -> &'static str {
        match self.inner.kind() {
            PrefixKind::Ready => "ready",
            PrefixKind::Pending => "pending",
            PrefixKind::Absent => "absent",
        }
    }

    fn __repr__(&self) -> String {
        format!("Prefix(ready={}, pending={}, eta_ms={}, status={:?})", self.inner.ready, self.inner.pending, self.inner.eta_ms, self.status())
    }
}

#[pyclass(module = "kvpool._native", frozen)]
struct LeaseState {
    inner: kvpool_sdk::LeaseSnapshot,
}

#[pymethods]
impl LeaseState {
    #[getter]
    fn ready(&self) -> u32 {
        self.inner.ready
    }

    #[getter]
    fn pending(&self) -> u32 {
        self.inner.pending
    }

    #[getter]
    fn slots(&self) -> Vec<u32> {
        self.inner.slots.to_vec()
    }

    /// Slots of the ready keys `[start, end)` (clamped to `ready`), without
    /// copying the others.
    fn slots_range(&self, start: usize, end: usize) -> Vec<u32> {
        let s = &self.inner.slots;
        let end = end.min(s.len());
        s[start.min(end)..end].to_vec()
    }

    #[getter]
    fn expires_in_ms(&self) -> u32 {
        self.inner.expires_in_ms
    }

    #[getter]
    fn lost(&self) -> Option<&'static str> {
        self.inner.lost.as_ref().map(wire_status)
    }

    fn __repr__(&self) -> String {
        format!("LeaseState(ready={}, pending={}, lost={:?})", self.inner.ready, self.inner.pending, self.lost())
    }
}

#[pyclass(module = "kvpool._native", frozen)]
struct Lease {
    inner: kvpool_sdk::Lease,
    session: kvpool_sdk::CacheSession,
}

#[pymethods]
impl Lease {
    #[getter]
    fn id(&self) -> u64 {
        self.inner.id.0
    }

    #[getter]
    fn group(&self) -> u32 {
        self.inner.group
    }

    #[getter]
    fn epoch(&self) -> Option<u64> {
        self.inner.epoch.map(|e| e.0)
    }

    #[getter]
    fn ready(&self) -> u32 {
        self.inner.ready
    }

    #[getter]
    fn pending(&self) -> u32 {
        self.inner.pending
    }

    #[getter]
    fn slots(&self) -> Vec<u32> {
        self.inner.slots.clone()
    }

    #[getter]
    fn status(&self) -> &'static str {
        status_str(&self.inner.status)
    }

    #[getter]
    fn state(&self) -> Option<LeaseState> {
        self.session.lease_state(self.inner.id).map(|inner| LeaseState { inner })
    }

    fn __repr__(&self) -> String {
        format!("Lease(id={}, ready={}, pending={}, status={:?})", self.inner.id.0, self.inner.ready, self.inner.pending, self.status())
    }
}

#[pyclass(module = "kvpool._native", frozen)]
struct Reservation {
    inner: kvpool_sdk::Reservation,
}

#[pymethods]
impl Reservation {
    #[getter]
    fn id(&self) -> u64 {
        self.inner.id.0
    }

    #[getter]
    fn group(&self) -> u32 {
        self.inner.group
    }

    #[getter]
    fn epoch(&self) -> Option<u64> {
        self.inner.epoch.map(|e| e.0)
    }

    #[getter]
    fn slots(&self) -> Vec<Option<u32>> {
        self.inner.slots.clone()
    }

    /// Keys without a slot because they are already present (or being
    /// written by someone else).
    #[getter]
    fn present(&self) -> u32 {
        self.inner.present
    }

    /// Keys without a slot because the pool had no room.
    #[getter]
    fn full(&self) -> u32 {
        self.inner.full
    }

    #[getter]
    fn status(&self) -> &'static str {
        status_str(&self.inner.status)
    }

    fn __repr__(&self) -> String {
        format!(
            "Reservation(id={}, slots={:?}, present={}, full={}, status={:?})",
            self.inner.id.0,
            self.inner.slots,
            self.inner.present,
            self.inner.full,
            self.status()
        )
    }
}

#[pyclass(module = "kvpool._native", frozen)]
struct Wakeup {
    inner: kvpool_sdk::Wakeup,
}

#[pymethods]
impl Wakeup {
    #[getter]
    fn kind(&self) -> &'static str {
        use kvpool_sdk::Wakeup as W;
        match self.inner {
            W::LeaseUpdated(_) => "lease_updated",
            W::LeaseLost(..) => "lease_lost",
            W::QueryReady(_) => "query_ready",
            W::ReservationLost(..) => "reservation_lost",
            W::StateChanged => "state_changed",
            W::GpuResyncRequested => "gpu_resync_requested",
        }
    }

    #[getter]
    fn id(&self) -> u64 {
        use kvpool_sdk::Wakeup as W;
        match &self.inner {
            W::LeaseUpdated(l) | W::LeaseLost(l, _) => l.0,
            W::QueryReady(tag) => *tag,
            W::ReservationLost(r, _) => r.0,
            W::StateChanged | W::GpuResyncRequested => 0,
        }
    }

    #[getter]
    fn reason(&self) -> Option<&'static str> {
        use kvpool_sdk::Wakeup as W;
        match &self.inner {
            W::LeaseLost(_, e) | W::ReservationLost(_, e) => Some(wire_status(e)),
            _ => None,
        }
    }

    fn __repr__(&self) -> String {
        format!("Wakeup(kind={:?}, id={})", self.kind(), self.id())
    }
}

#[pyclass(module = "kvpool._native", frozen)]
struct PoolHandle {
    inner: kvpool_sdk::PoolHandle,
}

#[pymethods]
impl PoolHandle {
    #[getter]
    fn epoch(&self) -> u64 {
        self.inner.epoch().0
    }

    fn slot_addr(&self, group: u32, slot: u32) -> PyResult<u64> {
        self.inner.slot_addr(group, slot).ok_or_else(|| bad_request(format!("no slot {slot} for group {group} in this pool")))
    }

    fn classes<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let view = self.inner.view();
        let mut out = Vec::with_capacity(view.classes.len());
        for c in &view.classes {
            let d = PyDict::new(py);
            d.set_item("id", c.id.0)?;
            d.set_item("slot_bytes", c.slot_bytes)?;
            d.set_item("data_bytes", c.data_bytes)?;
            d.set_item("nslots", c.nslots)?;
            d.set_item("groups", c.groups.clone())?;
            let mut segs = Vec::with_capacity(c.segments.len());
            for s in &c.segments {
                let sd = PyDict::new(py);
                sd.set_item("numa", s.numa)?;
                sd.set_item("first_slot", s.first_slot)?;
                sd.set_item("nslots", s.nslots)?;
                sd.set_item("base_ptr", s.base_ptr)?;
                sd.set_item("len", s.len)?;
                segs.push(sd);
            }
            d.set_item("segments", segs)?;
            out.push(d);
        }
        Ok(out)
    }

    fn __repr__(&self) -> String {
        format!("PoolHandle(epoch={})", self.inner.epoch().0)
    }
}

fn batch_result(py: Python<'_>, session: &kvpool_sdk::CacheSession, r: BatchResult) -> PyResult<Py<PyAny>> {
    Ok(match r {
        BatchResult::Prefix(inner) => Py::new(py, Prefix { inner })?.into_any(),
        BatchResult::Lease(inner) => Py::new(py, Lease { inner, session: session.clone() })?.into_any(),
        BatchResult::Reservation(inner) => Py::new(py, Reservation { inner })?.into_any(),
    })
}

#[pyclass(module = "kvpool._native")]
struct SessionBatch {
    session: kvpool_sdk::CacheSession,
    items: Vec<BatchItem>,
}

#[pymethods]
impl SessionBatch {
    #[pyo3(signature = (group, keys, *, prefetch = true, notify = 0))]
    fn query(&mut self, group: u32, keys: Vec<u8>, prefetch: bool, notify: u64) -> PyResult<usize> {
        self.items.push(BatchItem::Query { group, keys: parse_keys(&keys)?, opts: QueryOptions { prefetch, notify, deadline: None } });
        Ok(self.items.len() - 1)
    }

    #[pyo3(signature = (group, keys, ttl_ms = None, *, notify = true))]
    fn acquire(&mut self, group: u32, keys: Vec<u8>, ttl_ms: Option<u32>, notify: bool) -> PyResult<usize> {
        let ttl = ttl_ms.map(|t| Duration::from_millis(t as u64));
        self.items.push(BatchItem::Acquire { group, keys: parse_keys(&keys)?, opts: AcquireOptions { ttl, notify, deadline: None } });
        Ok(self.items.len() - 1)
    }

    #[pyo3(signature = (group, keys, parents, ttl_ms = None))]
    fn reserve(&mut self, group: u32, keys: Vec<u8>, parents: Vec<u8>, ttl_ms: Option<u32>) -> PyResult<usize> {
        let ttl = ttl_ms.map(|t| Duration::from_millis(t as u64));
        self.items.push(BatchItem::Reserve { group, keys: parse_keys(&keys)?, parents: parse_keys(&parents)?, ttl });
        Ok(self.items.len() - 1)
    }

    #[pyo3(signature = (deadline_ms = None))]
    fn send(&mut self, py: Python<'_>, deadline_ms: Option<f64>) -> PyResult<Vec<Py<PyAny>>> {
        let deadline = opt_duration_ms(deadline_ms, "deadline_ms")?;
        let items = std::mem::take(&mut self.items);
        let session = self.session.clone();
        let results = py.detach(|| {
            let mut b = session.batch();
            for it in items {
                b.push(it);
            }
            b.send(deadline)
        });
        results.into_iter().map(|r| batch_result(py, &self.session, r)).collect()
    }
}

fn lease_id(obj: &Bound<'_, PyAny>) -> PyResult<LeaseId> {
    if let Ok(l) = obj.cast::<Lease>() {
        return Ok(l.get().inner.id);
    }
    obj.extract::<u64>().map(LeaseId).map_err(|_| PyValueError::new_err("expected a Lease or a lease id"))
}

fn reservation_id(obj: &Bound<'_, PyAny>) -> PyResult<ReservationId> {
    if let Ok(r) = obj.cast::<Reservation>() {
        return Ok(r.get().inner.id);
    }
    obj.extract::<u64>().map(ReservationId).map_err(|_| PyValueError::new_err("expected a Reservation or a reservation id"))
}

#[pyclass(module = "kvpool._native", frozen)]
struct CacheSession {
    inner: kvpool_sdk::CacheSession,
}

#[pymethods]
impl CacheSession {
    #[staticmethod]
    #[pyo3(signature = (
        socket, schema, role = "scheduler", *, client_name = String::new(), numa = None, default_deadline_ms = 5.0,
        deadline_per_key_us = 5.0, max_deadline_ms = 50.0, connect_timeout_ms = 1000.0, reconnect_max_ms = 1000.0, lease_ttl_ms = 30_000, reservation_ttl_ms = 30_000,
        replica = None, want_pool = None, populate = false, map_populate = true
    ))]
    fn connect(
        py: Python<'_>,
        socket: String,
        schema: Py<Schema>,
        role: &str,
        client_name: String,
        numa: Option<u16>,
        default_deadline_ms: f64,
        deadline_per_key_us: f64,
        max_deadline_ms: f64,
        connect_timeout_ms: f64,
        reconnect_max_ms: f64,
        lease_ttl_ms: u32,
        reservation_ttl_ms: u32,
        replica: Option<Py<ReplicaSpec>>,
        want_pool: Option<bool>,
        populate: bool,
        map_populate: bool,
    ) -> PyResult<Self> {
        let role = match role {
            "scheduler" => Role::Scheduler,
            "worker" => Role::Worker,
            other => return Err(PyValueError::new_err(format!("role must be 'scheduler' or 'worker', not {other:?}"))),
        };
        let mut cfg = SessionConfig::new(socket, schema.get().inner.clone(), role, client_name);
        cfg.numa = numa;
        cfg.default_deadline = duration_ms(default_deadline_ms, "default_deadline_ms")?;
        cfg.deadline_per_key = duration_ms(deadline_per_key_us / 1000.0, "deadline_per_key_us")?;
        cfg.max_deadline = duration_ms(max_deadline_ms, "max_deadline_ms")?;
        cfg.connect_timeout = duration_ms(connect_timeout_ms, "connect_timeout_ms")?;
        cfg.reconnect_backoff_max = duration_ms(reconnect_max_ms, "reconnect_max_ms")?;
        cfg.lease_ttl = Duration::from_millis(lease_ttl_ms as u64);
        cfg.reservation_ttl = Duration::from_millis(reservation_ttl_ms as u64);
        cfg.replica = replica.map(|r| r.get().inner.clone());
        cfg.want_pool = want_pool.unwrap_or(role == Role::Worker);
        cfg.populate = populate;
        cfg.map_populate = map_populate;
        let inner = py.detach(|| kvpool_sdk::CacheSession::connect(cfg)).map_err(sdk_err)?;
        Ok(CacheSession { inner })
    }

    #[getter]
    fn state(&self) -> &'static str {
        match self.inner.state() {
            SessionState::Connecting => "connecting",
            SessionState::Connected { .. } => "connected",
            SessionState::Detached => "detached",
            SessionState::Closed => "closed",
        }
    }

    #[getter]
    fn epoch(&self) -> Option<u64> {
        self.inner.epoch().map(|e| e.0)
    }

    #[getter]
    fn schema(&self) -> Schema {
        Schema { inner: self.inner.schema().clone() }
    }

    #[getter]
    fn wakeup_fd(&self) -> i32 {
        self.inner.wakeup_fd()
    }

    #[pyo3(signature = (group, keys, *, prefetch = true, notify = 0, deadline_ms = None))]
    fn query(&self, py: Python<'_>, group: u32, keys: Vec<u8>, prefetch: bool, notify: u64, deadline_ms: Option<f64>) -> PyResult<Prefix> {
        let keys = parse_keys(&keys)?;
        let opts = QueryOptions { prefetch, notify, deadline: opt_duration_ms(deadline_ms, "deadline_ms")? };
        let inner = py.detach(|| self.inner.query(group, &keys, &opts));
        Ok(Prefix { inner })
    }

    #[pyo3(signature = (group, keys, ttl_ms = None, *, notify = true, deadline_ms = None))]
    fn acquire(&self, py: Python<'_>, group: u32, keys: Vec<u8>, ttl_ms: Option<u32>, notify: bool, deadline_ms: Option<f64>) -> PyResult<Lease> {
        let keys = parse_keys(&keys)?;
        let opts = AcquireOptions { ttl: ttl_ms.map(|t| Duration::from_millis(t as u64)), notify, deadline: opt_duration_ms(deadline_ms, "deadline_ms")? };
        let inner = py.detach(|| self.inner.acquire(group, &keys, &opts));
        Ok(Lease { inner, session: self.inner.clone() })
    }

    fn lease_state(&self, lease: &Bound<'_, PyAny>) -> PyResult<Option<LeaseState>> {
        Ok(self.inner.lease_state(lease_id(lease)?).map(|inner| LeaseState { inner }))
    }

    fn extend(&self, lease: &Bound<'_, PyAny>, ttl_ms: u32) -> PyResult<()> {
        self.inner.extend(lease_id(lease)?, Duration::from_millis(ttl_ms as u64));
        Ok(())
    }

    #[pyo3(signature = (lease, start = 0))]
    fn release(&self, lease: &Bound<'_, PyAny>, start: u32) -> PyResult<()> {
        self.inner.release(lease_id(lease)?, start);
        Ok(())
    }

    #[pyo3(signature = (group, keys, parents, ttl_ms = None, *, deadline_ms = None))]
    fn reserve(&self, py: Python<'_>, group: u32, keys: Vec<u8>, parents: Vec<u8>, ttl_ms: Option<u32>, deadline_ms: Option<f64>) -> PyResult<Reservation> {
        let keys = parse_keys(&keys)?;
        let parents = parse_keys(&parents)?;
        let ttl = ttl_ms.map(|t| Duration::from_millis(t as u64));
        let deadline = opt_duration_ms(deadline_ms, "deadline_ms")?;
        let inner = py.detach(|| self.inner.reserve(group, &keys, &parents, ttl, deadline));
        Ok(Reservation { inner })
    }

    #[pyo3(signature = (reservation, ok = true, failed = Vec::new()))]
    fn commit(&self, reservation: &Bound<'_, PyAny>, ok: bool, failed: Vec<u32>) -> PyResult<()> {
        self.inner.commit(reservation_id(reservation)?, ok, &failed);
        Ok(())
    }

    fn touch(&self, group: u32, keys: Vec<u8>) -> PyResult<()> {
        self.inner.touch(group, &parse_keys(&keys)?);
        Ok(())
    }

    fn pin_prefix(&self, group: u32, keys: Vec<u8>, ttl_ms: u32) -> PyResult<()> {
        self.inner.pin_prefix(group, &parse_keys(&keys)?, Duration::from_millis(ttl_ms as u64));
        Ok(())
    }

    #[pyo3(signature = (load = None, gpu_events = Vec::new()))]
    fn report(&self, load: Option<Py<LoadReport>>, gpu_events: Vec<Py<GpuEvent>>) -> PyResult<()> {
        let load = load.map(|l| l.get().inner.clone());
        let events = gpu_events.iter().map(|e| e.get().inner.clone()).collect();
        self.inner.report(load, events);
        Ok(())
    }

    fn flush(&self) -> PyResult<()> {
        self.inner.flush().map_err(sdk_err)
    }

    fn batch(&self) -> SessionBatch {
        SessionBatch { session: self.inner.clone(), items: Vec::new() }
    }

    fn drain_wakeups(&self) -> Vec<Wakeup> {
        self.inner.drain_wakeups().into_iter().map(|inner| Wakeup { inner }).collect()
    }

    fn pool(&self) -> Option<PoolHandle> {
        self.inner.pool().map(|inner| PoolHandle { inner })
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        metrics_dict(py, self.inner.metrics())
    }

    fn close(&self, py: Python<'_>) {
        py.detach(|| self.inner.close());
    }

    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    #[pyo3(signature = (*_exc))]
    fn __exit__(&self, py: Python<'_>, _exc: &Bound<'_, PyTuple>) {
        self.close(py);
    }

    fn __repr__(&self) -> String {
        format!("CacheSession(state={:?}, epoch={:?})", self.state(), self.epoch())
    }
}

// ---- router client ---------------------------------------------------------

#[pyclass(module = "kvpool._native", frozen)]
struct RouteRequest {
    inner: kvpool_sdk::RouteRequest,
}

#[pymethods]
impl RouteRequest {
    #[new]
    #[pyo3(signature = (
        id, schema, *, tokens = None, keys = None, group = None, tenant = b"".to_vec(), adapter = None, extra_block_hashes = Vec::new(),
        cacheable = true, candidates = Vec::new(), prompt_tokens = None, session = None
    ))]
    fn new(
        id: String,
        schema: String,
        tokens: Option<Vec<u32>>,
        keys: Option<Vec<u8>>,
        group: Option<u32>,
        tenant: Vec<u8>,
        adapter: Option<Vec<u8>>,
        extra_block_hashes: Vec<(u32, Vec<u8>)>,
        cacheable: bool,
        candidates: Vec<String>,
        prompt_tokens: Option<u32>,
        session: Option<String>,
    ) -> PyResult<Self> {
        let (input, default_prompt) = match (tokens, keys, group) {
            (Some(t), None, None) => {
                let n = t.len() as u32;
                (RouteInput::Tokens(t), n)
            }
            (None, Some(k), Some(group)) => (RouteInput::Keys { group, keys: parse_keys(&k)? }, 0),
            (None, Some(_), None) => return Err(PyValueError::new_err("keys need their group")),
            (Some(_), None, Some(_)) => return Err(PyValueError::new_err("group applies to keys input only")),
            _ => return Err(PyValueError::new_err("give exactly one of tokens and keys")),
        };
        let candidates = candidates.iter().map(|c| replica_name(c)).collect::<PyResult<Vec<_>>>()?;
        Ok(RouteRequest {
            inner: kvpool_sdk::RouteRequest {
                id,
                schema,
                tenant,
                adapter,
                input,
                prompt_tokens: prompt_tokens.unwrap_or(default_prompt),
                extra_block_hashes: parse_extras(extra_block_hashes)?,
                cacheable,
                candidates,
                session,
            },
        })
    }

    #[getter]
    fn id(&self) -> &str {
        &self.inner.id
    }

    #[getter]
    fn candidates(&self) -> Vec<String> {
        self.inner.candidates.iter().map(|c| c.to_string()).collect()
    }

    fn __repr__(&self) -> String {
        format!("RouteRequest(id={:?}, schema={:?})", self.inner.id, self.inner.schema)
    }
}

#[pyclass(module = "kvpool._native", frozen)]
struct RouteDecision {
    inner: kvpool_sdk::RouteDecision,
}

#[pymethods]
impl RouteDecision {
    #[getter]
    fn id(&self) -> &str {
        &self.inner.id
    }

    #[getter]
    fn replica(&self) -> &str {
        self.inner.replica.as_str()
    }

    #[getter]
    fn node(&self) -> Option<&str> {
        self.inner.node.as_deref()
    }

    #[getter]
    fn attrs(&self) -> BTreeMap<String, String> {
        self.inner.attrs.clone()
    }

    #[getter]
    fn cached<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let c = self.inner.cached;
        let d = PyDict::new(py);
        d.set_item("gpu", c.gpu)?;
        d.set_item("host", c.host)?;
        d.set_item("disk", c.disk)?;
        d.set_item("remote", c.remote)?;
        Ok(d)
    }

    #[getter]
    fn cached_tokens(&self) -> u32 {
        self.inner.cached.total()
    }

    #[getter]
    fn held_ms(&self) -> u32 {
        self.inner.held_ms
    }

    #[getter]
    fn est_ttft_ms(&self) -> Option<f32> {
        self.inner.est_ttft_ms
    }

    #[getter]
    fn keys<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        self.inner.keys.as_deref().map(|k| key_bytes(py, k))
    }

    #[getter]
    fn source(&self) -> &'static str {
        match self.inner.source {
            DecisionSource::Router { .. } => "router",
            DecisionSource::Fallback(_) => "fallback",
        }
    }

    #[getter]
    fn fallback_reason(&self) -> Option<&'static str> {
        match &self.inner.source {
            DecisionSource::Router { .. } => None,
            DecisionSource::Fallback(r) => Some(r.label()),
        }
    }

    fn __repr__(&self) -> String {
        format!("RouteDecision(id={:?}, replica={:?}, source={:?})", self.inner.id, self.inner.replica.as_str(), self.source())
    }
}

#[pyclass(module = "kvpool._native", frozen)]
struct LeastInflight {}

#[pymethods]
impl LeastInflight {
    #[new]
    fn new() -> Self {
        LeastInflight {}
    }
}

#[pyclass(module = "kvpool._native", frozen)]
struct Random {
    seed: Option<u64>,
}

#[pymethods]
impl Random {
    #[new]
    #[pyo3(signature = (seed = None))]
    fn new(seed: Option<u64>) -> Self {
        Random { seed }
    }
}

fn clock_seed() -> u64 {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    (t.as_nanos() as u64) ^ ((std::process::id() as u64) << 32)
}

/// A Python object implementing `kvpool.Fallback`.
struct PyFallback {
    obj: Py<PyAny>,
}

impl kvpool_sdk::Fallback for PyFallback {
    fn pick(&self, req: &kvpool_sdk::RouteRequest, candidates: &[ReplicaName]) -> Option<ReplicaName> {
        Python::attach(|py| {
            let names: Vec<&str> = candidates.iter().map(ReplicaName::as_str).collect();
            let call = Py::new(py, RouteRequest { inner: req.clone() }).and_then(|r| self.obj.call_method1(py, "pick", (r, names)));
            match call {
                Ok(v) if v.is_none(py) => None,
                Ok(v) => match v.extract::<String>(py).ok().and_then(|s| ReplicaName::new(s).ok()) {
                    Some(name) => Some(name),
                    None => {
                        PyValueError::new_err("Fallback.pick returned neither None nor a replica name").write_unraisable(py, Some(self.obj.bind(py)));
                        candidates.first().cloned()
                    }
                },
                Err(e) => {
                    // A failing policy must not fail the request.
                    e.write_unraisable(py, Some(self.obj.bind(py)));
                    candidates.first().cloned()
                }
            }
        })
    }

    fn started(&self, id: &str, replica: &ReplicaName) {
        Python::attach(|py| {
            if let Err(e) = self.obj.call_method1(py, "started", (id, replica.as_str())) {
                e.write_unraisable(py, Some(self.obj.bind(py)));
            }
        })
    }

    fn finished(&self, id: &str) {
        Python::attach(|py| {
            if let Err(e) = self.obj.call_method1(py, "finished", (id,)) {
                e.write_unraisable(py, Some(self.obj.bind(py)));
            }
        })
    }
}

#[pyclass(module = "kvpool._native", frozen)]
struct RouterClient {
    inner: kvpool_sdk::RouterClient,
}

#[pymethods]
impl RouterClient {
    #[new]
    #[pyo3(signature = (
        endpoints, *, timeout_ms = 50.0, failover_after = 2, probe_interval_ms = 1000.0, client_name = String::new(), schemas = Vec::new(),
        fallback = None
    ))]
    fn new(
        py: Python<'_>,
        endpoints: Vec<String>,
        timeout_ms: f64,
        failover_after: u32,
        probe_interval_ms: f64,
        client_name: String,
        schemas: Vec<Py<Schema>>,
        fallback: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let endpoints = endpoints.iter().map(|e| e.parse::<kvpool_sdk::Endpoint>()).collect::<Result<Vec<_>, _>>().map_err(sdk_err)?;
        let mut cfg = kvpool_sdk::RouterConfig::new(endpoints, client_name);
        cfg.timeout = duration_ms(timeout_ms, "timeout_ms")?;
        cfg.failover_after = failover_after;
        cfg.probe_interval = duration_ms(probe_interval_ms, "probe_interval_ms")?;
        cfg.schemas = schemas.iter().map(|s| s.get().inner.clone()).collect();
        let fallback: Box<dyn kvpool_sdk::Fallback> = match fallback {
            None => Box::new(kvpool_sdk::LeastInflight::new()),
            Some(obj) => {
                let b = obj.bind(py);
                if b.cast::<LeastInflight>().is_ok() {
                    Box::new(kvpool_sdk::LeastInflight::new())
                } else if let Ok(r) = b.cast::<Random>() {
                    Box::new(kvpool_sdk::Random::new(r.get().seed.unwrap_or_else(clock_seed)))
                } else if b.hasattr("pick")? {
                    Box::new(PyFallback { obj })
                } else {
                    return Err(PyValueError::new_err("fallback must be LeastInflight(), Random() or implement kvpool.Fallback"));
                }
            }
        };
        let inner = kvpool_sdk::RouterClient::new(cfg, fallback).map_err(sdk_err)?;
        Ok(RouterClient { inner })
    }

    fn route(&self, py: Python<'_>, request: Py<RouteRequest>) -> PyResult<RouteDecision> {
        let req = request.get().inner.clone();
        let inner = py.detach(|| self.inner.route(req)).map_err(sdk_err)?;
        Ok(RouteDecision { inner })
    }

    /// How long a prefix of the prompt the router's replicas can reuse, and
    /// how busy each one is; changes nothing on the router. Give exactly one
    /// of ``tokens`` (ints), ``token_bytes`` (u32 little-endian) and
    /// ``keys`` (with ``group``). Returns ``{"prompt_tokens", "hit_tokens",
    /// "endpoint", "replicas": [{"name", "attached", "hit_tokens",
    /// "gpu_tokens", "queued_tokens", "inflight", "waiting", "prefilling",
    /// "decoding", "decoding_kv_tokens", "kv_usage"}]}``. Raises
    /// ``KvpoolError`` (code timeout) when no router answers in time and
    /// ``BadRequest`` when the router refuses, as one without lookups does.
    #[pyo3(signature = (
        schema, *, tokens = None, token_bytes = None, keys = None, group = None, tenant = b"".to_vec(), adapter = None,
        extra_block_hashes = Vec::new(), prompt_tokens = 0, candidates = Vec::new()
    ))]
    fn lookup<'py>(
        &self,
        py: Python<'py>,
        schema: String,
        tokens: Option<Vec<u32>>,
        token_bytes: Option<Vec<u8>>,
        keys: Option<Vec<u8>>,
        group: Option<u32>,
        tenant: Vec<u8>,
        adapter: Option<Vec<u8>>,
        extra_block_hashes: Vec<(u32, Vec<u8>)>,
        prompt_tokens: u32,
        candidates: Vec<String>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let input = match (tokens, token_bytes, keys, group) {
            (Some(t), None, None, None) => RouteInput::Tokens(t),
            (None, Some(b), None, None) => {
                if b.len() % 4 != 0 {
                    return Err(bad_request(format!("token_bytes length {} is not a multiple of 4", b.len())));
                }
                RouteInput::Tokens(b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
            }
            (None, None, Some(k), Some(group)) => RouteInput::Keys { group, keys: parse_keys(&k)? },
            (None, None, Some(_), None) => return Err(PyValueError::new_err("keys need their group")),
            (_, _, None, Some(_)) => return Err(PyValueError::new_err("group applies to keys input only")),
            _ => return Err(PyValueError::new_err("give exactly one of tokens, token_bytes and keys")),
        };
        let req = kvpool_sdk::LookupRequest {
            schema,
            tenant,
            adapter,
            input,
            prompt_tokens,
            extra_block_hashes: parse_extras(extra_block_hashes)?,
            candidates: candidates.iter().map(|c| replica_name(c)).collect::<PyResult<Vec<_>>>()?,
        };
        let r = py.detach(|| self.inner.lookup(req)).map_err(sdk_err)?;
        let d = PyDict::new(py);
        d.set_item("prompt_tokens", r.prompt_tokens)?;
        d.set_item("hit_tokens", r.hit_tokens)?;
        d.set_item("endpoint", r.endpoint)?;
        let reps = PyList::empty(py);
        for x in &r.replicas {
            let e = PyDict::new(py);
            e.set_item("name", x.name.as_str())?;
            e.set_item("attached", x.attached)?;
            e.set_item("hit_tokens", x.hit_tokens)?;
            e.set_item("gpu_tokens", x.gpu_tokens)?;
            e.set_item("queued_tokens", x.queued_tokens)?;
            e.set_item("inflight", x.inflight)?;
            e.set_item("waiting", x.waiting)?;
            e.set_item("prefilling", x.prefilling)?;
            e.set_item("decoding", x.decoding)?;
            e.set_item("decoding_kv_tokens", x.decoding_kv_tokens)?;
            e.set_item("kv_usage", x.kv_usage)?;
            reps.append(e)?;
        }
        d.set_item("replicas", reps)?;
        Ok(d)
    }

    /// Without the GIL, as `route`: the client may wait for its locks and
    /// endpoints while a thread holding them calls into a Python fallback
    /// policy, which takes the GIL.
    fn started(&self, py: Python<'_>, id: &str) -> PyResult<()> {
        py.detach(|| self.inner.started(id));
        Ok(())
    }

    #[pyo3(signature = (id, outcome = "completed"))]
    fn finished(&self, py: Python<'_>, id: &str, outcome: &str) -> PyResult<()> {
        let outcome = match outcome {
            "completed" => Outcome::Completed,
            "failed" => Outcome::Failed,
            "cancelled" => Outcome::Cancelled,
            other => return Err(PyValueError::new_err(format!("outcome must be 'completed', 'failed' or 'cancelled', not {other:?}"))),
        };
        py.detach(|| self.inner.finished(id, outcome));
        Ok(())
    }

    #[getter]
    fn active_endpoint(&self) -> Option<usize> {
        self.inner.active_endpoint()
    }

    /// SDK router-client metrics (`kvpool_sdk_route_*`, `kvpool_sdk_router_*`).
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        metrics_dict(py, self.inner.metrics())
    }

    fn close(&self, py: Python<'_>) {
        py.detach(|| self.inner.close());
    }
}

// ---- transfer engine -------------------------------------------------------

fn cuda_err(e: kvpool_cuda::CudaError) -> PyErr {
    use kvpool_cuda::CudaError as E;
    let msg = e.to_string();
    match e {
        E::InvalidArgument(_) => kv_err::<BadRequest>(CODE_INVALID_ARGUMENT, msg),
        E::EpochChanged { .. } => kv_err::<EpochChanged>(CODE_EPOCH_CHANGED, msg),
        E::StagingExhausted => kv_err::<CudaError>(CODE_STAGING_EXHAUSTED, msg),
        E::Cuda { .. } => kv_err::<CudaError>(CODE_CUDA_ERROR, msg),
        E::Unsupported(_) => kv_err::<KvpoolError>(CODE_UNSUPPORTED, msg),
        E::ShutDown => kv_err::<KvpoolError>(CODE_CLOSED, msg),
    }
}

fn priority(expedited: bool) -> kvpool_cuda::Priority {
    if expedited {
        kvpool_cuda::Priority::Expedited
    } else {
        kvpool_cuda::Priority::Normal
    }
}

#[pyclass(module = "kvpool._native", frozen)]
struct TensorLayout {
    inner: kvpool_cuda::TensorLayout,
}

#[pymethods]
impl TensorLayout {
    #[new]
    #[pyo3(signature = (base_ptr, num_blocks, block_stride_bytes, page_bytes, page_offset = 0))]
    fn new(base_ptr: u64, num_blocks: u32, block_stride_bytes: u64, page_bytes: u64, page_offset: u64) -> Self {
        TensorLayout { inner: kvpool_cuda::TensorLayout { base_ptr, num_blocks, block_stride_bytes, page_bytes, page_offset } }
    }
}

#[pyclass(module = "kvpool._native", frozen)]
struct GroupLayout {
    inner: kvpool_cuda::GroupLayout,
}

#[pymethods]
impl GroupLayout {
    #[new]
    #[pyo3(signature = (group_id, blocks_per_slot, tensors, replication = "replicated", ranks = 1))]
    fn new(group_id: u32, blocks_per_slot: u32, tensors: Vec<Py<TensorLayout>>, replication: &str, ranks: u32) -> PyResult<Self> {
        Ok(GroupLayout {
            inner: kvpool_cuda::GroupLayout {
                group_id,
                blocks_per_slot,
                replication: replication_of(replication, ranks)?,
                tensors: tensors.iter().map(|t| t.get().inner).collect(),
            },
        })
    }

    #[getter]
    fn section_bytes(&self) -> u64 {
        self.inner.section_bytes()
    }
}

#[pyclass(module = "kvpool._native", frozen)]
struct KvLayout {
    inner: kvpool_cuda::KvLayout,
}

#[pymethods]
impl KvLayout {
    #[new]
    fn new(device: i32, groups: Vec<Py<GroupLayout>>) -> Self {
        KvLayout { inner: kvpool_cuda::KvLayout { device, groups: groups.iter().map(|g| g.get().inner.clone()).collect() } }
    }
}

#[pyclass(module = "kvpool._native", frozen)]
struct JobResult {
    inner: kvpool_cuda::JobResult,
}

#[pymethods]
impl JobResult {
    #[getter]
    fn job(&self) -> u64 {
        self.inner.job.0
    }

    #[getter]
    fn ok(&self) -> bool {
        self.inner.status.is_ok()
    }

    #[getter]
    fn error(&self) -> Option<String> {
        self.inner.status.as_ref().err().map(|e| e.to_string())
    }

    #[getter]
    fn bytes(&self) -> u64 {
        self.inner.bytes
    }

    #[getter]
    fn elapsed_us(&self) -> u64 {
        self.inner.elapsed_us
    }

    fn __repr__(&self) -> String {
        format!("JobResult(job={}, ok={}, bytes={})", self.inner.job.0, self.ok(), self.inner.bytes)
    }
}

#[pyclass(module = "kvpool._native", frozen)]
struct Staged {
    inner: kvpool_cuda::Staged,
}

#[pymethods]
impl Staged {
    #[getter]
    fn id(&self) -> u64 {
        self.inner.id.0
    }

    #[getter]
    fn job(&self) -> u64 {
        self.inner.job.0
    }

    #[getter]
    fn gather_ptr(&self) -> u64 {
        self.inner.gather_ptr
    }

    #[getter]
    fn gather_bytes(&self) -> u64 {
        self.inner.gather_bytes
    }

    #[getter]
    fn shard_offset(&self) -> u64 {
        self.inner.shard_offset
    }

    #[getter]
    fn shard_bytes(&self) -> u64 {
        self.inner.shard_bytes
    }

    #[getter]
    fn shard_slots(&self) -> u32 {
        self.inner.shard_slots
    }

    /// Lets `torch.as_tensor(staged, device="cuda")` view the gather area.
    #[getter]
    fn __cuda_array_interface__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("shape", (self.inner.gather_bytes,))?;
        d.set_item("typestr", "|u1")?;
        d.set_item("data", (self.inner.gather_ptr, false))?;
        d.set_item("version", 3)?;
        d.set_item("strides", py.None())?;
        Ok(d)
    }
}

#[pyclass(module = "kvpool._native", frozen)]
struct TransferEngine {
    inner: kvpool_cuda::TransferEngine,
}

#[pymethods]
impl TransferEngine {
    #[new]
    #[pyo3(signature = (
        pool, layout, *, rank = 0, ranks = 1, staging_mib = 128, chunk_mib = 8, copy_threads = 3, numa = None,
        cpus = None, gpu_staging_mib = 256, zero_copy = "auto", prefault_write = true, prefault_mib_per_s = 4096
    ))]
    fn new(
        py: Python<'_>,
        pool: Py<PoolHandle>,
        layout: Py<KvLayout>,
        rank: u32,
        ranks: u32,
        staging_mib: u64,
        chunk_mib: u64,
        copy_threads: u32,
        numa: Option<u16>,
        cpus: Option<Vec<usize>>,
        gpu_staging_mib: u64,
        zero_copy: &str,
        prefault_write: bool,
        prefault_mib_per_s: u64,
    ) -> PyResult<Self> {
        let zero_copy = match zero_copy {
            "auto" => kvpool_cuda::ZeroCopy::Auto,
            "off" => kvpool_cuda::ZeroCopy::Off,
            "force" => kvpool_cuda::ZeroCopy::Force,
            other => return Err(PyValueError::new_err(format!("zero_copy must be 'auto', 'off' or 'force', not {other:?}"))),
        };
        let layout = layout.get().inner.clone();
        let cfg = kvpool_cuda::EngineConfig {
            device: layout.device,
            tp: kvpool_cuda::TpRank { rank, ranks },
            staging_bytes: staging_mib << 20,
            chunk_bytes: chunk_mib << 20,
            copy_threads,
            numa,
            cpus: cpus.unwrap_or_default(),
            gpu_staging_bytes: gpu_staging_mib << 20,
            zero_copy,
            prefault_write,
            prefault_bytes_per_sec: prefault_mib_per_s << 20,
        };
        let view = pool.get().inner.view();
        let inner = py.detach(|| kvpool_cuda::TransferEngine::new(view, layout, cfg)).map_err(cuda_err)?;
        Ok(TransferEngine { inner })
    }

    #[getter]
    fn epoch(&self) -> u64 {
        self.inner.epoch().0
    }

    fn remap(&self, py: Python<'_>, pool: Py<PoolHandle>) -> PyResult<()> {
        let view = pool.get().inner.view();
        py.detach(|| self.inner.remap(view)).map_err(cuda_err)
    }

    #[pyo3(signature = (group, epoch, slots, gpu_blocks, *, after_stream = None, expedited = false))]
    fn load(&self, group: u32, epoch: u64, slots: Vec<u32>, gpu_blocks: Vec<u32>, after_stream: Option<u64>, expedited: bool) -> PyResult<u64> {
        let req = kvpool_cuda::LoadRequest { group, epoch: PoolEpoch(epoch), slots: &slots, gpu_blocks: &gpu_blocks, after_stream, priority: priority(expedited) };
        self.inner.load(&req).map(|j| j.0).map_err(cuda_err)
    }

    #[pyo3(signature = (group, epoch, gpu_blocks, slots, *, after_stream = None))]
    fn store(&self, group: u32, epoch: u64, gpu_blocks: Vec<u32>, slots: Vec<u32>, after_stream: Option<u64>) -> PyResult<u64> {
        let req = kvpool_cuda::StoreRequest { group, epoch: PoolEpoch(epoch), gpu_blocks: &gpu_blocks, slots: &slots, after_stream };
        self.inner.store(&req).map(|j| j.0).map_err(cuda_err)
    }

    #[pyo3(signature = (group, epoch, slots, total_slots, *, after_stream = None, expedited = false))]
    fn stage(&self, group: u32, epoch: u64, slots: Vec<u32>, total_slots: u32, after_stream: Option<u64>, expedited: bool) -> PyResult<Staged> {
        let req = kvpool_cuda::StageRequest { group, epoch: PoolEpoch(epoch), slots: &slots, total_slots, after_stream, priority: priority(expedited) };
        self.inner.stage(&req).map(|inner| Staged { inner }).map_err(cuda_err)
    }

    #[pyo3(signature = (group, gathered_ptr, gathered_bytes, total_slots, gpu_blocks, *, after_stream = None, release = None, expedited = false))]
    fn scatter(
        &self,
        group: u32,
        gathered_ptr: u64,
        gathered_bytes: u64,
        total_slots: u32,
        gpu_blocks: Vec<u32>,
        after_stream: Option<u64>,
        release: Option<u64>,
        expedited: bool,
    ) -> PyResult<u64> {
        let req = kvpool_cuda::ScatterRequest {
            group,
            gathered_ptr,
            gathered_bytes,
            total_slots,
            gpu_blocks: &gpu_blocks,
            after_stream,
            release: release.map(kvpool_cuda::StagingId),
            priority: priority(expedited),
        };
        self.inner.scatter(&req).map(|j| j.0).map_err(cuda_err)
    }

    fn release_staging(&self, staging: u64) {
        self.inner.release_staging(kvpool_cuda::StagingId(staging));
    }

    fn poll(&self) -> Vec<JobResult> {
        self.inner.poll().into_iter().map(|inner| JobResult { inner }).collect()
    }

    #[pyo3(signature = (jobs, timeout_ms = None))]
    fn wait(&self, py: Python<'_>, jobs: Vec<u64>, timeout_ms: Option<f64>) -> PyResult<Vec<JobResult>> {
        let timeout = opt_duration_ms(timeout_ms, "timeout_ms")?;
        let ids: Vec<kvpool_cuda::JobId> = jobs.into_iter().map(kvpool_cuda::JobId).collect();
        let results = py.detach(|| self.inner.wait(&ids, timeout));
        Ok(results.into_iter().map(|inner| JobResult { inner }).collect())
    }

    /// Transfer metrics (`kvpool_transfer_*` of `docs/metrics.md`).
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        metrics_dict(py, self.inner.stats().metrics())
    }

    fn shutdown(&self, py: Python<'_>) {
        py.detach(|| self.inner.shutdown());
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("PROTO_MAJOR", kvpool_proto::PROTO_MAJOR)?;
    m.add("SHARDS", key::SHARDS)?;
    // Class-level defaults of `code`; raised instances carry their own.
    py.get_type::<KvpoolError>().setattr("code", CODE_INTERNAL)?;
    py.get_type::<SchemaMismatch>().setattr("code", CODE_SCHEMA_MISMATCH)?;
    py.get_type::<VersionMismatch>().setattr("code", CODE_VERSION_MISMATCH)?;
    py.get_type::<BadRequest>().setattr("code", CODE_BAD_REQUEST)?;
    py.get_type::<EpochChanged>().setattr("code", CODE_EPOCH_CHANGED)?;
    py.get_type::<CudaError>().setattr("code", CODE_CUDA_ERROR)?;
    m.add("KvpoolError", py.get_type::<KvpoolError>())?;
    m.add("SchemaMismatch", py.get_type::<SchemaMismatch>())?;
    m.add("VersionMismatch", py.get_type::<VersionMismatch>())?;
    m.add("BadRequest", py.get_type::<BadRequest>())?;
    m.add("EpochChanged", py.get_type::<EpochChanged>())?;
    m.add("CudaError", py.get_type::<CudaError>())?;
    m.add_function(wrap_pyfunction!(namespace, m)?)?;
    m.add_function(wrap_pyfunction!(chain_keys, m)?)?;
    m.add_function(wrap_pyfunction!(combine_extra, m)?)?;
    m.add_function(wrap_pyfunction!(multimodal_extra, m)?)?;
    m.add_function(wrap_pyfunction!(multimodal_block_extras, m)?)?;
    m.add_function(wrap_pyfunction!(shard_range, m)?)?;
    m.add_function(wrap_pyfunction!(padded_shard_slots, m)?)?;
    m.add_function(wrap_pyfunction!(logging::init_logging, m)?)?;
    m.add_class::<KeyChain>()?;
    m.add_class::<GroupSpec>()?;
    m.add_class::<Schema>()?;
    m.add_class::<ReplicaSpec>()?;
    m.add_class::<LoadReport>()?;
    m.add_class::<GpuEvent>()?;
    m.add_class::<Prefix>()?;
    m.add_class::<LeaseState>()?;
    m.add_class::<Lease>()?;
    m.add_class::<Reservation>()?;
    m.add_class::<Wakeup>()?;
    m.add_class::<PoolHandle>()?;
    m.add_class::<SessionBatch>()?;
    m.add_class::<CacheSession>()?;
    m.add_class::<RouteRequest>()?;
    m.add_class::<RouteDecision>()?;
    m.add_class::<LeastInflight>()?;
    m.add_class::<Random>()?;
    m.add_class::<RouterClient>()?;
    m.add_class::<TensorLayout>()?;
    m.add_class::<GroupLayout>()?;
    m.add_class::<KvLayout>()?;
    m.add_class::<JobResult>()?;
    m.add_class::<Staged>()?;
    m.add_class::<TransferEngine>()?;
    Ok(())
}
