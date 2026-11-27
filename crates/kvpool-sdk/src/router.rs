//! `RouterClient`: the frontend's placement client.
//!
//! Endpoints are tried in order: the first is the primary. A request that
//! gets no first answer (`routed` or `held`) within `timeout` counts as a
//! failure of that endpoint; after `failover_after` consecutive failures the
//! client switches to the next endpoint and probes the earlier ones every
//! `probe_interval`, switching back once one answers. A request the routers
//! cannot answer in time is placed by the [`Fallback`] among its candidates,
//! so `route` only fails when there is nothing to choose from.
//!
//! Keys are computed here, once, when the request's schema is configured
//! (`RouterConfig::schemas`), and travel with the route request; the
//! decision returns them for the engine side.
//!
//! Thread model: `RouterClient` is `Send + Sync`; `route` blocks the calling
//! thread (up to `timeout`, plus the hold the router announces) and is meant
//! to be called from a worker thread (the Python binding releases the GIL;
//! `kvpool.aio` wraps it for asyncio).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Duration;

use kvpool_core::{BlockExtra, BlockKey, ReplicaName, Schema};
use kvpool_proto::front::{CachedTokens, Outcome};
use kvpool_proto::WireError;

use crate::SdkError;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Endpoint {
    /// `[label:]/abs/path` — a Unix socket; the label (e.g. the node name)
    /// is informational.
    Unix { label: Option<String>, path: PathBuf },
    /// `host:port`.
    Tcp { addr: String },
}

impl FromStr for Endpoint {
    type Err = SdkError;

    fn from_str(s: &str) -> Result<Self, SdkError> {
        if s.starts_with('/') {
            return Ok(Endpoint::Unix { label: None, path: s.into() });
        }
        match s.split_once(':') {
            Some((label, path)) if path.starts_with('/') && !label.is_empty() => Ok(Endpoint::Unix { label: Some(label.into()), path: path.into() }),
            Some((host, port)) if !host.is_empty() && port.parse::<u16>().is_ok() => Ok(Endpoint::Tcp { addr: s.into() }),
            _ => Err(SdkError::Config(format!("invalid router endpoint {s:?}: use /path, label:/path or host:port"))),
        }
    }
}

#[derive(Clone, Debug)]
pub struct RouterConfig {
    pub endpoints: Vec<Endpoint>,
    pub timeout: Duration,
    pub failover_after: u32,
    pub probe_interval: Duration,
    pub client_name: String,
    /// Schemas whose keys this client computes itself.
    pub schemas: Vec<Schema>,
}

impl RouterConfig {
    pub fn new(endpoints: Vec<Endpoint>, client_name: impl Into<String>) -> Self {
        RouterConfig {
            endpoints,
            timeout: Duration::from_millis(50),
            failover_after: 2,
            probe_interval: Duration::from_secs(1),
            client_name: client_name.into(),
            schemas: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RouteInput {
    Tokens(Vec<u32>),
    Keys { group: u32, keys: Vec<BlockKey> },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouteRequest {
    pub id: String,
    pub schema: String,
    pub tenant: Vec<u8>,
    pub adapter: Option<Vec<u8>>,
    pub input: RouteInput,
    pub prompt_tokens: u32,
    pub extra_block_hashes: Vec<BlockExtra>,
    pub cacheable: bool,
    /// Reachable replicas; empty means any (then the fallback has nothing to
    /// choose from).
    pub candidates: Vec<ReplicaName>,
    pub session: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FallbackReason {
    Timeout,
    Unreachable,
    Rejected(WireError),
    /// No router endpoint is configured.
    NoRouter,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecisionSource {
    Router { endpoint: usize },
    Fallback(FallbackReason),
}

#[derive(Clone, Debug, PartialEq)]
pub struct RouteDecision {
    pub id: String,
    pub replica: ReplicaName,
    /// Unknown for fallback decisions.
    pub node: Option<String>,
    pub attrs: BTreeMap<String, String>,
    pub cached: CachedTokens,
    pub held_ms: u32,
    pub est_ttft_ms: Option<f32>,
    /// Route-group keys, computed here or by the router.
    pub keys: Option<Vec<BlockKey>>,
    pub source: DecisionSource,
}

/// Placement when no router answers. Implementations must be cheap and
/// thread-safe; `started`/`finished` let stateful policies track load.
pub trait Fallback: Send + Sync {
    fn pick(&self, req: &RouteRequest, candidates: &[ReplicaName]) -> Option<ReplicaName>;
    fn started(&self, id: &str, replica: &ReplicaName) {
        let _ = (id, replica);
    }
    fn finished(&self, id: &str) {
        let _ = id;
    }
}

/// Fewest requests routed and not yet finished (by this client), ties by
/// candidate order.
#[derive(Default)]
pub struct LeastInflight {
    _private: (),
}

impl LeastInflight {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Fallback for LeastInflight {
    fn pick(&self, req: &RouteRequest, candidates: &[ReplicaName]) -> Option<ReplicaName> {
        let _ = (req, candidates);
        todo!("package E")
    }

    fn started(&self, id: &str, replica: &ReplicaName) {
        let _ = (id, replica);
        todo!("package E")
    }

    fn finished(&self, id: &str) {
        let _ = id;
        todo!("package E")
    }
}

/// Uniformly random candidate.
pub struct Random {
    _seed: u64,
}

impl Random {
    pub fn new(seed: u64) -> Self {
        Random { _seed: seed }
    }
}

impl Fallback for Random {
    fn pick(&self, req: &RouteRequest, candidates: &[ReplicaName]) -> Option<ReplicaName> {
        let _ = (req, candidates);
        todo!("package E")
    }
}

pub struct RouterClient {
    _private: (),
}

impl RouterClient {
    pub fn new(cfg: RouterConfig, fallback: Box<dyn Fallback>) -> Result<Self, SdkError> {
        let _ = (cfg, fallback);
        todo!("package E")
    }

    /// Places one request. Fails with `NoCandidates` only when the routers
    /// cannot answer and the request names no candidates, and with `Config`
    /// for an unknown schema given token input.
    pub fn route(&self, req: RouteRequest) -> Result<RouteDecision, SdkError> {
        let _ = req;
        todo!("package E")
    }

    /// First output token of `id`. Fire-and-forget.
    pub fn started(&self, id: &str) {
        let _ = id;
        todo!("package E")
    }

    /// End of `id` (also for requests still held). Fire-and-forget.
    pub fn finished(&self, id: &str, outcome: Outcome) {
        let _ = (id, outcome);
        todo!("package E")
    }

    /// Index of the endpoint currently used, if any is reachable.
    pub fn active_endpoint(&self) -> Option<usize> {
        todo!("package E")
    }

    pub fn close(&self) {
        todo!("package E")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoints_parse() {
        assert_eq!("/tmp/r.sock".parse::<Endpoint>().unwrap(), Endpoint::Unix { label: None, path: "/tmp/r.sock".into() });
        assert_eq!(
            "n0:/tmp/kvpool-router.sock".parse::<Endpoint>().unwrap(),
            Endpoint::Unix { label: Some("n0".into()), path: "/tmp/kvpool-router.sock".into() }
        );
        assert_eq!("n1:7801".parse::<Endpoint>().unwrap(), Endpoint::Tcp { addr: "n1:7801".into() });
        assert!("n1".parse::<Endpoint>().is_err());
        assert!("n1:x".parse::<Endpoint>().is_err());
    }
}
