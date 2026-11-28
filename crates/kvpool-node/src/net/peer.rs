//! Peer request handlers (package C2), the source side of a pull:
//! `net_hello` (rail metadata and the registered geometry of every slot
//! class), `peer_acquire` (an index lease held by the peer's session, with
//! a TTL, over the leading host-ready keys; the disk-only keys right after
//! them are promoted through C1, `LocalPool::promote_for_peer`, and
//! reported as `promoting` for the puller to acquire again) and
//! `peer_release` (reports whether the lease was still intact).
//!
//! Leases are pinned in the index under the peer connection's session, so
//! a closed connection releases them with the session. A puller that stops
//! talking is covered by the TTL: the maintenance sweep releases expired
//! leases itself, and a late `peer_release` of such a lease answers
//! `intact = false`. The shutdown barrier remembers grants on disconnected
//! sessions until their TTL because TCP closure cannot stop remote reads.

use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex, RwLock};

use kvpool_core::{ClassId, IndexError, LeaseId, NowMs, SessionId};
use kvpool_proto::peer::{NetHello, NetHelloReply, PeerAcquire, PeerClass, PeerGrant, PeerRelease, PeerReleased, PeerSlot, RailInfo, RemoteSegment};
use kvpool_proto::{DaemonRequest, DaemonResponse, WireError};

use super::stats::NetCounters;
use crate::iface::{LocalPool, PeerPromotion};

/// Expired leases are remembered this long, so their late release still
/// answers `intact = false` rather than `gone`.
const TOMBSTONE_MS: NowMs = 60_000;
const DRAIN_GRACE_MS: NowMs = 50;

struct Granted {
    bytes: u64,
    expires_at: NowMs,
    /// Released by the sweep after its TTL passed.
    expired_at: Option<NowMs>,
    disconnected: bool,
}

#[derive(Default)]
struct Grants {
    leases: HashMap<(SessionId, LeaseId), Granted>,
    drained: bool,
}

pub(crate) struct Source {
    local: Arc<dyn LocalPool>,
    rails: Vec<RailInfo>,
    classes: Vec<PeerClass>,
    slot_bytes: HashMap<ClassId, u64>,
    max_ttl_ms: u32,
    draining: RwLock<bool>,
    grants: Mutex<Grants>,
    released: Condvar,
    counters: Arc<NetCounters>,
}

impl Source {
    pub fn new(local: Arc<dyn LocalPool>, rails: Vec<RailInfo>, counters: Arc<NetCounters>, max_ttl_ms: u32) -> Source {
        let mut by_class: HashMap<ClassId, Vec<RemoteSegment>> = HashMap::new();
        for s in local.host_segments() {
            by_class.entry(s.class).or_default().push(RemoteSegment { numa: s.numa, first_slot: s.first_slot, nslots: s.nslots, addr: s.base as u64, len: s.len as u64 });
        }
        let mut classes: Vec<PeerClass> = by_class
            .into_iter()
            .filter_map(|(class, mut segments)| {
                let (slot_bytes, data_bytes) = local.class_geometry(class)?;
                segments.sort_by_key(|s| s.first_slot);
                let nslots = segments.iter().map(|s| s.first_slot + s.nslots).max().unwrap_or(0);
                Some(PeerClass { class, slot_bytes, data_bytes, nslots, segments })
            })
            .collect();
        classes.sort_by_key(|c| c.class);
        let slot_bytes = classes.iter().map(|c| (c.class, c.slot_bytes)).collect();
        Source { local, rails, classes, slot_bytes, max_ttl_ms: max_ttl_ms.max(1), draining: RwLock::new(false), grants: Mutex::new(Grants::default()), released: Condvar::new(), counters }
    }

    pub fn handle(&self, session: SessionId, req: DaemonRequest) -> DaemonResponse {
        let r = match req {
            DaemonRequest::NetHello(h) => self.net_hello(h),
            DaemonRequest::PeerAcquire(a) => self.acquire(session, a),
            DaemonRequest::PeerRelease(r) => self.release(session, r),
            _ => Err(WireError::bad_request("not a peer request")),
        };
        r.unwrap_or_else(DaemonResponse::Error)
    }

    fn net_hello(&self, h: NetHello) -> Result<DaemonResponse, WireError> {
        if *self.draining.read() {
            return Err(Self::stopping());
        }
        let n = (h.rails as usize).min(self.rails.len());
        Ok(DaemonResponse::NetHello(NetHelloReply { node: self.local.node_name().to_string(), epoch: self.local.epoch(), rails: self.rails[..n].to_vec(), classes: self.classes.clone() }))
    }

    fn stopping() -> WireError {
        WireError::Unsupported { what: "peer reads during shutdown".into() }
    }

    fn acquire(&self, session: SessionId, a: PeerAcquire) -> Result<DaemonResponse, WireError> {
        let draining = self.draining.read();
        if *draining {
            return Err(Self::stopping());
        }
        if self.rails.is_empty() {
            return Err(WireError::Unsupported { what: "RDMA rails".into() });
        }
        if a.ttl_ms == 0 {
            return Err(WireError::bad_request("ttl_ms must be positive"));
        }
        let ttl_ms = a.ttl_ms.min(self.max_ttl_ms);
        let index = self.local.index();
        let now = self.local.now_ms();
        let grant = index.acquire(session, a.lease, a.keys.as_slice(), ttl_ms, now)?;
        let ready = grant.ready.len();
        if grant.pinned() as usize > ready {
            // Only host-ready blocks can be read; unpin the filling tail.
            index.release(session, a.lease, ready as u32, now)?;
        }
        let mut bytes = 0;
        let slots: Vec<PeerSlot> = grant
            .ready
            .iter()
            .map(|s| {
                bytes += self.slot_bytes.get(&s.class).copied().unwrap_or(0);
                PeerSlot { class: s.class, slot: s.slot, generation: s.generation }
            })
            .collect();
        if !slots.is_empty() {
            self.counters.granted_bytes.fetch_add(bytes, Ordering::Relaxed);
            self.grants.lock().leases.insert((session, a.lease), Granted { bytes, expires_at: grant.expires_at, expired_at: None, disconnected: false });
        }
        drop(draining);
        let promo = if ready < a.keys.len() { self.local.promote_for_peer(&a.keys.as_slice()[ready..]) } else { PeerPromotion::default() };
        if promo.filling > 0 {
            self.counters.promoting_for_peers.fetch_add(promo.filling as u64, Ordering::Relaxed);
        }
        Ok(DaemonResponse::PeerGrant(PeerGrant {
            lease: a.lease,
            epoch: self.local.epoch(),
            slots,
            ttl_ms: (grant.expires_at.saturating_sub(now) as u32).min(ttl_ms),
            promoting: promo.filling,
            retry_after_ms: if promo.filling > 0 { promo.eta_ms.max(1) } else { 0 },
        }))
    }

    fn release(&self, session: SessionId, r: PeerRelease) -> Result<DaemonResponse, WireError> {
        let mut grants = self.grants.lock();
        let record = grants.leases.remove(&(session, r.lease));
        if record.is_some() {
            self.released.notify_all();
        }
        let now = self.local.now_ms();
        // A puller cannot have read more than it was granted.
        let read = r.read_bytes.min(record.as_ref().map_or(0, |g| g.bytes));
        let intact = match (record, self.local.index().release(session, r.lease, 0, now)) {
            (_, Ok(())) => true,
            (_, Err(IndexError::Expired)) => false,
            (Some(_), Err(IndexError::Gone)) => false,
            (None, Err(IndexError::Gone)) => return Err(WireError::Gone),
            (_, Err(e)) => return Err(e.into()),
        };
        self.counters.read_bytes.fetch_add(read, Ordering::Relaxed);
        Ok(DaemonResponse::PeerReleased(PeerReleased { intact }))
    }

    /// Releases leases whose TTL passed and forgets old tombstones.
    pub fn sweep(&self) {
        let now = self.local.now_ms();
        let expired: Vec<(SessionId, LeaseId)> = {
            let mut grants = self.grants.lock();
            grants.leases.retain(|_, g| {
                if g.disconnected {
                    now < g.expires_at + DRAIN_GRACE_MS
                } else {
                    g.expired_at.is_none_or(|t| now < t + TOMBSTONE_MS)
                }
            });
            grants.leases
                .iter_mut()
                .filter(|(_, g)| g.expired_at.is_none() && g.expires_at <= now)
                .map(|(id, g)| {
                    g.expired_at = Some(now);
                    *id
                })
                .collect()
        };
        let index = self.local.index();
        for (session, lease) in expired {
            let _ = index.release(session, lease, 0, now);
        }
    }

    pub fn close_session(&self, session: SessionId) {
        for ((holder, _), grant) in &mut self.grants.lock().leases {
            if *holder == session {
                grant.disconnected = true;
            }
        }
    }

    pub fn stop_granting(&self) {
        *self.draining.write() = true;
    }

    pub fn wait_peer_reads(&self) {
        self.stop_granting();
        let start = Instant::now();
        let deadline = start + Duration::from_millis(u64::from(self.max_ttl_ms) + DRAIN_GRACE_MS);
        let mut grants = self.grants.lock();
        while !grants.drained {
            let now = self.local.now_ms();
            let until = grants.leases.values().map(|g| g.expires_at + DRAIN_GRACE_MS).max().unwrap_or(now);
            if until <= now || Instant::now() >= deadline {
                grants.drained = true;
                tracing::info!(node = self.local.node_name(), secs = start.elapsed().as_secs_f64(), "peer read lease drain finished");
                break;
            }
            self.released.wait_for(&mut grants, Duration::from_millis(until - now).min(deadline.saturating_duration_since(Instant::now())));
        }
    }

    /// Leases currently granted (not expired).
    pub fn live_leases(&self) -> usize {
        self.grants.lock().leases.values().filter(|g| !g.disconnected && g.expired_at.is_none()).count()
    }

    #[cfg(test)]
    pub fn granted(&self, session: SessionId, lease: LeaseId) -> Option<u64> {
        self.grants.lock().leases.get(&(session, lease)).map(|g| g.bytes)
    }
}
