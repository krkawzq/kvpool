//! Python module `kvpool._native`. The authoritative Python signatures are
//! `python/kvpool/_native.pyi`; every class and function there has its
//! counterpart here. Key functions are complete; the rest is package E.
//!
//! Every method that may wait releases the GIL (`py.detach`).

#![allow(clippy::too_many_arguments)]

use pyo3::exceptions::{PyException, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use kvpool_core::key::{self, BlockExtra, BlockKey, Namespace};

pyo3::create_exception!(_native, KvpoolError, PyException);
pyo3::create_exception!(_native, SchemaMismatch, KvpoolError);
pyo3::create_exception!(_native, VersionMismatch, KvpoolError);
pyo3::create_exception!(_native, BadRequest, KvpoolError);
pyo3::create_exception!(_native, EpochChanged, KvpoolError);
pyo3::create_exception!(_native, CudaError, KvpoolError);

fn todo<T>() -> PyResult<T> {
    todo!("package E")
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
    tokens: Vec<u32>,
    block_tokens: u32,
    extras: Vec<(u32, Vec<u8>)>,
    parent: Vec<u8>,
    first_block: u32,
) -> PyResult<Bound<'py, PyBytes>> {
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
    fn extend<'py>(&mut self, py: Python<'py>, tokens: Vec<u32>, extras: Vec<(u32, Vec<u8>)>) -> PyResult<Bound<'py, PyBytes>> {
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

#[pyclass(module = "kvpool._native", frozen)]
struct GroupSpec {
    _inner: kvpool_core::GroupSpec,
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
        let _ = (id, kind, bytes_per_block, replication, ranks, cacheable, window_tokens, block_tokens);
        todo()
    }
}

#[pyclass(module = "kvpool._native", frozen)]
struct Schema {
    _inner: kvpool_core::Schema,
}

#[pymethods]
impl Schema {
    #[new]
    fn new(name: String, fingerprint: u64, block_tokens: u32, min_useful_hit_tokens: u32, groups: Vec<Py<GroupSpec>>) -> PyResult<Self> {
        let _ = (name, fingerprint, block_tokens, min_useful_hit_tokens, groups);
        todo()
    }

    #[pyo3(signature = (group, tokens, tenant = b"".to_vec(), adapter = None, extras = Vec::new()))]
    fn keys<'py>(
        &self,
        py: Python<'py>,
        group: u32,
        tokens: Vec<u32>,
        tenant: Vec<u8>,
        adapter: Option<Vec<u8>>,
        extras: Vec<(u32, Vec<u8>)>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let _ = (py, group, tokens, tenant, adapter, extras);
        todo()
    }
}

#[pyclass(module = "kvpool._native", frozen)]
struct ReplicaSpec {
    _inner: kvpool_core::ReplicaSpec,
}

#[pyclass(module = "kvpool._native", frozen)]
struct LoadReport {
    _inner: kvpool_core::LoadReport,
}

#[pyclass(module = "kvpool._native", frozen)]
struct GpuEvent {
    _inner: kvpool_core::GpuEvent,
}

// ---- cache session ---------------------------------------------------------

#[pyclass(module = "kvpool._native", frozen)]
struct Prefix {
    _inner: kvpool_sdk::Prefix,
}

#[pyclass(module = "kvpool._native", frozen)]
struct LeaseState {
    _inner: kvpool_sdk::LeaseSnapshot,
}

#[pyclass(module = "kvpool._native", frozen)]
struct Lease {
    _inner: kvpool_sdk::Lease,
    _session: kvpool_sdk::CacheSession,
}

#[pyclass(module = "kvpool._native", frozen)]
struct Reservation {
    _inner: kvpool_sdk::Reservation,
}

#[pyclass(module = "kvpool._native", frozen)]
struct Wakeup {
    _inner: kvpool_sdk::Wakeup,
}

#[pyclass(module = "kvpool._native", frozen)]
struct PoolHandle {
    _inner: kvpool_sdk::PoolHandle,
}

#[pyclass(module = "kvpool._native")]
struct SessionBatch {
    _session: kvpool_sdk::CacheSession,
}

#[pyclass(module = "kvpool._native", frozen)]
struct CacheSession {
    _inner: kvpool_sdk::CacheSession,
}

#[pymethods]
impl CacheSession {
    #[staticmethod]
    #[pyo3(signature = (
        socket, schema, role = "scheduler", *, client_name = String::new(), numa = None, default_deadline_ms = 5.0,
        connect_timeout_ms = 1000.0, reconnect_max_ms = 1000.0, lease_ttl_ms = 30_000, reservation_ttl_ms = 30_000,
        replica = None, want_pool = None, populate = false
    ))]
    fn connect(
        py: Python<'_>,
        socket: String,
        schema: Py<Schema>,
        role: &str,
        client_name: String,
        numa: Option<u16>,
        default_deadline_ms: f64,
        connect_timeout_ms: f64,
        reconnect_max_ms: f64,
        lease_ttl_ms: u32,
        reservation_ttl_ms: u32,
        replica: Option<Py<ReplicaSpec>>,
        want_pool: Option<bool>,
        populate: bool,
    ) -> PyResult<Self> {
        let _ = (
            py,
            socket,
            schema,
            role,
            client_name,
            numa,
            default_deadline_ms,
            connect_timeout_ms,
            reconnect_max_ms,
            lease_ttl_ms,
            reservation_ttl_ms,
            replica,
            want_pool,
            populate,
        );
        todo()
    }

    #[pyo3(signature = (group, keys, *, prefetch = true, notify = 0, deadline_ms = None))]
    fn query(&self, py: Python<'_>, group: u32, keys: Vec<u8>, prefetch: bool, notify: u64, deadline_ms: Option<f64>) -> PyResult<Prefix> {
        let _ = (py, group, keys, prefetch, notify, deadline_ms);
        todo()
    }

    #[pyo3(signature = (group, keys, ttl_ms = None, *, notify = true, deadline_ms = None))]
    fn acquire(&self, py: Python<'_>, group: u32, keys: Vec<u8>, ttl_ms: Option<u32>, notify: bool, deadline_ms: Option<f64>) -> PyResult<Lease> {
        let _ = (py, group, keys, ttl_ms, notify, deadline_ms);
        todo()
    }

    #[pyo3(signature = (lease, start = 0))]
    fn release(&self, lease: &Bound<'_, PyAny>, start: u32) -> PyResult<()> {
        let _ = (lease, start);
        todo()
    }

    #[pyo3(signature = (group, keys, parents, ttl_ms = None, *, deadline_ms = None))]
    fn reserve(&self, py: Python<'_>, group: u32, keys: Vec<u8>, parents: Vec<u8>, ttl_ms: Option<u32>, deadline_ms: Option<f64>) -> PyResult<Reservation> {
        let _ = (py, group, keys, parents, ttl_ms, deadline_ms);
        todo()
    }

    #[pyo3(signature = (reservation, ok = true, failed = Vec::new()))]
    fn commit(&self, reservation: &Bound<'_, PyAny>, ok: bool, failed: Vec<u32>) -> PyResult<()> {
        let _ = (reservation, ok, failed);
        todo()
    }

    fn flush(&self) -> PyResult<()> {
        todo()
    }

    #[getter]
    fn wakeup_fd(&self) -> PyResult<i32> {
        todo()
    }

    fn drain_wakeups(&self) -> PyResult<Vec<Wakeup>> {
        todo()
    }

    fn pool(&self) -> PyResult<Option<PoolHandle>> {
        todo()
    }

    fn close(&self) -> PyResult<()> {
        todo()
    }
}

// ---- router client ---------------------------------------------------------

#[pyclass(module = "kvpool._native", frozen)]
struct RouteRequest {
    _inner: kvpool_sdk::RouteRequest,
}

#[pyclass(module = "kvpool._native", frozen)]
struct RouteDecision {
    _inner: kvpool_sdk::RouteDecision,
}

#[pyclass(module = "kvpool._native", frozen)]
struct LeastInflight {}

#[pyclass(module = "kvpool._native", frozen)]
struct Random {
    _seed: Option<u64>,
}

#[pyclass(module = "kvpool._native", frozen)]
struct RouterClient {
    _inner: kvpool_sdk::RouterClient,
}

#[pymethods]
impl RouterClient {
    #[new]
    #[pyo3(signature = (endpoints, *, timeout_ms = 50.0, failover_after = 2, client_name = String::new(), schemas = Vec::new(), fallback = None))]
    fn new(
        endpoints: Vec<String>,
        timeout_ms: f64,
        failover_after: u32,
        client_name: String,
        schemas: Vec<Py<Schema>>,
        fallback: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let _ = (endpoints, timeout_ms, failover_after, client_name, schemas, fallback);
        todo()
    }

    fn route(&self, py: Python<'_>, request: Py<RouteRequest>) -> PyResult<RouteDecision> {
        let _ = (py, request);
        todo()
    }

    fn started(&self, id: &str) -> PyResult<()> {
        let _ = id;
        todo()
    }

    #[pyo3(signature = (id, outcome = "completed"))]
    fn finished(&self, id: &str, outcome: &str) -> PyResult<()> {
        let _ = (id, outcome);
        todo()
    }
}

// ---- transfer engine -------------------------------------------------------

#[pyclass(module = "kvpool._native", frozen)]
struct TensorLayout {
    _inner: kvpool_cuda::TensorLayout,
}

#[pyclass(module = "kvpool._native", frozen)]
struct GroupLayout {
    _inner: kvpool_cuda::GroupLayout,
}

#[pyclass(module = "kvpool._native", frozen)]
struct KvLayout {
    _inner: kvpool_cuda::KvLayout,
}

#[pyclass(module = "kvpool._native", frozen)]
struct JobResult {
    _inner: kvpool_cuda::JobResult,
}

#[pyclass(module = "kvpool._native", frozen)]
struct Staged {
    inner: kvpool_cuda::Staged,
}

#[pymethods]
impl Staged {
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
    _inner: kvpool_cuda::TransferEngine,
}

#[pymethods]
impl TransferEngine {
    #[new]
    #[pyo3(signature = (
        pool, layout, *, rank = 0, ranks = 1, staging_mib = 128, chunk_mib = 8, copy_threads = 3, numa = None,
        cpus = None, gpu_staging_mib = 256, zero_copy = "auto"
    ))]
    fn new(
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
    ) -> PyResult<Self> {
        let _ = (pool, layout, rank, ranks, staging_mib, chunk_mib, copy_threads, numa, cpus, gpu_staging_mib, zero_copy);
        todo()
    }

    #[pyo3(signature = (group, epoch, slots, gpu_blocks, *, after_stream = 0, expedited = false))]
    fn load(&self, group: u32, epoch: u64, slots: Vec<u32>, gpu_blocks: Vec<u32>, after_stream: u64, expedited: bool) -> PyResult<u64> {
        let _ = (group, epoch, slots, gpu_blocks, after_stream, expedited);
        todo()
    }

    #[pyo3(signature = (group, epoch, gpu_blocks, slots, *, after_stream = 0))]
    fn store(&self, group: u32, epoch: u64, gpu_blocks: Vec<u32>, slots: Vec<u32>, after_stream: u64) -> PyResult<u64> {
        let _ = (group, epoch, gpu_blocks, slots, after_stream);
        todo()
    }

    #[pyo3(signature = (group, epoch, slots, total_slots, *, after_stream = 0))]
    fn stage(&self, group: u32, epoch: u64, slots: Vec<u32>, total_slots: u32, after_stream: u64) -> PyResult<Staged> {
        let _ = (group, epoch, slots, total_slots, after_stream);
        todo()
    }

    #[pyo3(signature = (group, gathered_ptr, gathered_bytes, total_slots, gpu_blocks, *, after_stream = 0, release = None))]
    fn scatter(
        &self,
        group: u32,
        gathered_ptr: u64,
        gathered_bytes: u64,
        total_slots: u32,
        gpu_blocks: Vec<u32>,
        after_stream: u64,
        release: Option<u64>,
    ) -> PyResult<u64> {
        let _ = (group, gathered_ptr, gathered_bytes, total_slots, gpu_blocks, after_stream, release);
        todo()
    }

    fn poll(&self) -> PyResult<Vec<JobResult>> {
        todo()
    }

    #[pyo3(signature = (jobs, timeout_ms = None))]
    fn wait(&self, py: Python<'_>, jobs: Vec<u64>, timeout_ms: Option<f64>) -> PyResult<Vec<JobResult>> {
        let _ = (py, jobs, timeout_ms);
        todo()
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("PROTO_MAJOR", kvpool_proto::PROTO_MAJOR)?;
    m.add("SHARDS", key::SHARDS)?;
    m.add("KvpoolError", py.get_type::<KvpoolError>())?;
    m.add("SchemaMismatch", py.get_type::<SchemaMismatch>())?;
    m.add("VersionMismatch", py.get_type::<VersionMismatch>())?;
    m.add("BadRequest", py.get_type::<BadRequest>())?;
    m.add("EpochChanged", py.get_type::<EpochChanged>())?;
    m.add("CudaError", py.get_type::<CudaError>())?;
    m.add_function(wrap_pyfunction!(namespace, m)?)?;
    m.add_function(wrap_pyfunction!(chain_keys, m)?)?;
    m.add_function(wrap_pyfunction!(combine_extra, m)?)?;
    m.add_function(wrap_pyfunction!(shard_range, m)?)?;
    m.add_function(wrap_pyfunction!(padded_shard_slots, m)?)?;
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
