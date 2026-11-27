//! The router's view of one replica's GPU prefix cache, in short keys of the
//! schema's route group.
//!
//! Two sources:
//! - **events**: the replica's adapter reports `stored`/`removed`/`cleared`
//!   and full `snapshot`s, forwarded by its daemon with a per-frame `seq`.
//!   Entries from events are *confirmed*. A gap in `seq` (or a first frame
//!   without a snapshot) makes the view *suspect*: every entry is then priced
//!   like a speculative one, events keep being applied, and the caller sends
//!   `gpu_resync` until a snapshot replaces the view;
//! - **speculation**: at a request's first token its prompt blocks are
//!   assumed resident. A replica that never reported events lives on these
//!   alone (LRU-bounded by its capacity, long TTL). A replica that does report
//!   events gets them too, with a short TTL, covering the time until its own
//!   `stored` events arrive.
//!
//! Every change of membership or kind is returned as a [`Change`] so the
//! cluster-wide key index stays in step.

use std::collections::{HashSet, VecDeque};

use kvpool_core::GpuEvent;

use crate::timers::{key_map, KeyMap, Time};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Speculative,
    Events,
}

impl Mode {
    pub fn as_str(self) -> &'static str {
        match self {
            Mode::Speculative => "speculative",
            Mode::Events => "events",
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Entry {
    confirmed: bool,
    /// When the block became resident (kept across refreshes).
    since: Time,
    stamp: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change {
    Set { key: u64, speculative: bool },
    Remove(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventsOutcome {
    /// A frame at or before the last applied `seq`: skipped.
    Stale,
    /// `gap`: a sequence gap was seen; `resync`: a `gpu_resync` should be sent.
    Applied { gap: bool, resync: bool },
}

pub struct GpuView {
    pub mode: Mode,
    pub suspect: bool,
    /// When the outstanding `gpu_resync` was sent.
    pub resync_at: Option<Time>,
    pub last_seq: Option<u64>,
    pub gaps: u64,
    entries: KeyMap<Entry>,
    /// Use order of speculative-mode entries; stale stamps are skipped.
    lru: VecDeque<(u64, u64)>,
    /// Expiry order of speculative entries (one TTL per mode, so FIFO).
    expiry: VecDeque<(Time, u64, u64)>,
    next_stamp: u64,
    capacity: usize,
}

impl GpuView {
    pub fn new(capacity_blocks: u64) -> Self {
        GpuView {
            mode: Mode::Speculative,
            suspect: false,
            resync_at: None,
            last_seq: None,
            gaps: 0,
            entries: key_map(),
            lru: VecDeque::new(),
            expiry: VecDeque::new(),
            next_stamp: 0,
            capacity: capacity_blocks.max(1) as usize,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn contains(&self, key: u64) -> bool {
        self.entries.contains_key(&key)
    }

    /// `(confirmed, since)` of a resident key.
    pub fn get(&self, key: u64) -> Option<(bool, Time)> {
        self.entries.get(&key).map(|e| (e.confirmed, e.since))
    }

    pub fn confirmed_len(&self) -> usize {
        self.entries.values().filter(|e| e.confirmed).count()
    }

    pub fn next_expiry(&self) -> Option<Time> {
        self.expiry.front().map(|e| e.0)
    }

    fn stamp(&mut self) -> u64 {
        self.next_stamp += 1;
        self.next_stamp
    }

    /// A prompt reached its first token here: its blocks are (assumed)
    /// resident. The head of the chain is touched last, so in speculative
    /// mode a prompt's tail is evicted before its prefix, as engines do.
    pub fn speculate(&mut self, now: Time, keys: &[u64], ttl: Time, out: &mut Vec<Change>) {
        let lru = self.mode == Mode::Speculative;
        for &k in keys.iter().rev() {
            let stamp = self.stamp();
            match self.entries.get_mut(&k) {
                Some(e) if e.confirmed => continue,
                Some(e) => e.stamp = stamp,
                None => {
                    self.entries.insert(k, Entry { confirmed: false, since: now, stamp });
                    out.push(Change::Set { key: k, speculative: true });
                }
            }
            self.expiry.push_back((now + ttl, k, stamp));
            if lru {
                self.lru.push_back((k, stamp));
            }
        }
        if lru {
            while self.entries.len() > self.capacity {
                let Some((k, stamp)) = self.lru.pop_front() else { break };
                if self.entries.get(&k).is_some_and(|e| e.stamp == stamp) {
                    self.entries.remove(&k);
                    out.push(Change::Remove(k));
                }
            }
            if self.lru.len() > 2 * self.entries.len() + 1024 {
                let mut live: Vec<(u64, u64)> = self.entries.iter().map(|(k, e)| (e.stamp, *k)).collect();
                live.sort_unstable();
                self.lru = live.into_iter().map(|(s, k)| (k, s)).collect();
            }
        }
        if self.expiry.len() > 2 * self.entries.len() + 1024 {
            let entries = &self.entries;
            self.expiry.retain(|(_, k, s)| entries.get(k).is_some_and(|e| e.stamp == *s && !e.confirmed));
        }
    }

    /// Drops speculative entries whose TTL passed; returns the next expiry.
    pub fn expire(&mut self, now: Time, out: &mut Vec<Change>) -> Option<Time> {
        while let Some(&(at, k, stamp)) = self.expiry.front() {
            if at > now {
                return Some(at);
            }
            self.expiry.pop_front();
            if self.entries.get(&k).is_some_and(|e| e.stamp == stamp && !e.confirmed) {
                self.entries.remove(&k);
                out.push(Change::Remove(k));
            }
        }
        None
    }

    pub fn clear(&mut self, out: &mut Vec<Change>) {
        out.extend(self.entries.keys().map(|k| Change::Remove(*k)));
        self.entries.clear();
        self.lru.clear();
        self.expiry.clear();
    }

    /// Applies one `gpu_events` frame of this replica generation. Only
    /// events of `group` (the route group) are kept.
    pub fn apply(&mut self, now: Time, seq: u64, events: &[GpuEvent], group: u32, out: &mut Vec<Change>) -> EventsOutcome {
        if self.last_seq.is_some_and(|s| seq <= s) {
            return EventsOutcome::Stale;
        }
        let has_snapshot = events.iter().any(|e| matches!(e, GpuEvent::Snapshot { group: g, .. } if *g == group));
        let gap = self.last_seq.is_some_and(|s| seq != s + 1);
        let missing_history = self.last_seq.is_none() && !has_snapshot;
        if self.mode == Mode::Speculative {
            // Reported state supersedes guesses made before the first report.
            self.mode = Mode::Events;
            let spec: Vec<u64> = self.entries.iter().filter(|(_, e)| !e.confirmed).map(|(k, _)| *k).collect();
            for k in spec {
                self.entries.remove(&k);
                out.push(Change::Remove(k));
            }
            self.lru.clear();
            self.expiry.clear();
        }
        self.last_seq = Some(seq);
        if gap {
            self.gaps += 1;
        }
        if gap || missing_history {
            self.suspect = true;
        }
        for e in events {
            match e {
                GpuEvent::Stored { group: g, keys, .. } if *g == group => {
                    for k in keys.iter() {
                        self.confirm(now, k.short(), out);
                    }
                }
                GpuEvent::Removed { group: g, keys } if *g == group => {
                    for k in keys.iter() {
                        if self.entries.remove(&k.short()).is_some() {
                            out.push(Change::Remove(k.short()));
                        }
                    }
                }
                GpuEvent::Cleared => {
                    out.extend(self.entries.keys().map(|k| Change::Remove(*k)));
                    self.entries.clear();
                    self.expiry.clear();
                }
                GpuEvent::Snapshot { group: g, keys } if *g == group => {
                    let set: HashSet<u64> = keys.iter().map(|k| k.short()).collect();
                    let gone: Vec<u64> = self.entries.iter().filter(|(k, e)| e.confirmed && !set.contains(k)).map(|(k, _)| *k).collect();
                    for k in gone {
                        self.entries.remove(&k);
                        out.push(Change::Remove(k));
                    }
                    for k in set {
                        self.confirm(now, k, out);
                    }
                    self.suspect = false;
                    self.resync_at = None;
                }
                _ => {}
            }
        }
        EventsOutcome::Applied { gap, resync: self.suspect && self.resync_at.is_none() }
    }

    fn confirm(&mut self, now: Time, k: u64, out: &mut Vec<Change>) {
        match self.entries.get_mut(&k) {
            Some(e) if e.confirmed => {}
            Some(e) => {
                e.confirmed = true;
                out.push(Change::Set { key: k, speculative: false });
            }
            None => {
                let stamp = self.stamp();
                self.entries.insert(k, Entry { confirmed: true, since: now, stamp });
                out.push(Change::Set { key: k, speculative: false });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kvpool_core::{BlockKey, KeyList};

    fn kl(r: std::ops::Range<u128>) -> KeyList {
        KeyList(r.map(BlockKey).collect())
    }

    fn shorts(r: std::ops::Range<u64>) -> Vec<u64> {
        r.collect()
    }

    #[test]
    fn speculation_is_lru_bounded_and_expires() {
        let mut g = GpuView::new(4);
        let mut out = Vec::new();
        g.speculate(0, &shorts(1..4), 100, &mut out);
        assert_eq!(out.len(), 3);
        out.clear();
        g.speculate(10, &shorts(10..12), 100, &mut out);
        assert_eq!(g.len(), 4);
        assert_eq!(out.last(), Some(&Change::Remove(3)), "the oldest prompt loses its tail first");
        out.clear();
        assert_eq!(g.expire(99, &mut out), Some(100));
        assert!(out.is_empty());
        g.expire(105, &mut out);
        assert_eq!(g.len(), 2, "the first prompt's blocks expired");
        g.expire(1000, &mut out);
        assert!(g.is_empty());
    }

    #[test]
    fn events_replace_guesses_and_gaps_make_the_view_suspect() {
        let mut g = GpuView::new(100);
        let mut out = Vec::new();
        g.speculate(0, &shorts(1..3), 1_000_000, &mut out);
        out.clear();
        let snap = [GpuEvent::Snapshot { group: 8, keys: kl(5..7) }];
        assert_eq!(g.apply(1, 1, &snap, 8, &mut out), EventsOutcome::Applied { gap: false, resync: false });
        assert_eq!(g.mode, Mode::Events);
        assert!(!g.contains(1) && g.contains(5) && g.contains(6));
        // Another group is ignored; a stale frame is skipped.
        let other = [GpuEvent::Stored { group: 9, parent: BlockKey::NONE, keys: kl(20..21) }];
        g.apply(2, 2, &other, 8, &mut out);
        assert!(!g.contains(20));
        assert_eq!(g.apply(2, 2, &other, 8, &mut out), EventsOutcome::Stale);
        // seq 3 is lost.
        let stored = [GpuEvent::Stored { group: 8, parent: BlockKey::NONE, keys: kl(7..9) }];
        assert_eq!(g.apply(3, 4, &stored, 8, &mut out), EventsOutcome::Applied { gap: true, resync: true });
        assert!(g.suspect && g.contains(8), "events after a gap are still applied");
        g.resync_at = Some(3);
        let removed = [GpuEvent::Removed { group: 8, keys: kl(5..6) }];
        assert_eq!(g.apply(4, 5, &removed, 8, &mut out), EventsOutcome::Applied { gap: false, resync: false });
        let snap = [GpuEvent::Snapshot { group: 8, keys: kl(6..8) }];
        g.apply(5, 6, &snap, 8, &mut out);
        assert!(!g.suspect && g.resync_at.is_none());
        assert!(g.contains(6) && g.contains(7) && !g.contains(8), "the snapshot replaced the view");
        assert_eq!(g.gaps, 1);
    }

    #[test]
    fn a_first_frame_without_snapshot_asks_for_one() {
        let mut g = GpuView::new(100);
        let mut out = Vec::new();
        let stored = [GpuEvent::Stored { group: 8, parent: BlockKey::NONE, keys: kl(1..3) }];
        assert_eq!(g.apply(0, 41, &stored, 8, &mut out), EventsOutcome::Applied { gap: false, resync: true });
        assert!(g.suspect);
        // First-token entries of an events replica expire unless confirmed.
        g.speculate(10, &[1, 50], 5, &mut out);
        assert_eq!(g.get(1), Some((true, 0)));
        g.expire(100, &mut out);
        assert!(g.contains(1) && !g.contains(50));
    }
}
