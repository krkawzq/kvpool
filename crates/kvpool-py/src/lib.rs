//! Python extension `kvpool_native`: the block-key functions of kvpool-core,
//! so replicas compute exactly the keys that daemons and the router use.

use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// Namespace of a model/layout fingerprint and tenant salt.
#[pyfunction]
fn namespace(fingerprint: u64, salt: &[u8]) -> u64 {
    kvpool_core::key::namespace(fingerprint, salt)
}

/// Keys of every full block of `tokens` as one bytes object of 16-byte
/// little-endian keys (the daemon's wire format).
#[pyfunction]
#[pyo3(signature = (ns, tokens, block_tokens=64))]
fn chain_keys<'py>(py: Python<'py>, ns: u64, tokens: Vec<u32>, block_tokens: usize) -> PyResult<Bound<'py, PyBytes>> {
    if block_tokens == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err("block_tokens must be positive"));
    }
    let keys = py.detach(|| kvpool_core::chain_keys(ns, &tokens, block_tokens));
    let mut out = Vec::with_capacity(keys.len() * 16);
    for k in keys {
        out.extend_from_slice(&k.0.to_le_bytes());
    }
    Ok(PyBytes::new(py, &out))
}

/// Continues a chain from `parent` (16-byte key, or empty for the start), so
/// a request's keys can be extended block by block as tokens arrive.
#[pyfunction]
#[pyo3(signature = (ns, parent, tokens, block_tokens=64))]
fn extend_keys<'py>(py: Python<'py>, ns: u64, parent: &[u8], tokens: Vec<u32>, block_tokens: usize) -> PyResult<Bound<'py, PyBytes>> {
    if block_tokens == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err("block_tokens must be positive"));
    }
    let parent = match parent.len() {
        0 => kvpool_core::BlockKey::NONE,
        16 => kvpool_core::BlockKey(u128::from_le_bytes(parent.try_into().unwrap())),
        n => return Err(pyo3::exceptions::PyValueError::new_err(format!("parent key must be 16 bytes, got {n}"))),
    };
    let keys = py.detach(|| kvpool_core::key::extend_keys(ns, parent, &tokens, block_tokens));
    let mut out = Vec::with_capacity(keys.len() * 16);
    for k in keys {
        out.extend_from_slice(&k.0.to_le_bytes());
    }
    Ok(PyBytes::new(py, &out))
}

#[pymodule]
fn kvpool_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(namespace, m)?)?;
    m.add_function(wrap_pyfunction!(chain_keys, m)?)?;
    m.add_function(wrap_pyfunction!(extend_keys, m)?)?;
    Ok(())
}
