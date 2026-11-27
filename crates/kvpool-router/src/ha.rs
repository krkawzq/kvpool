//! Primary/standby behaviour (contract §4.9).
//!
//! Both router processes subscribe to every daemon, so either can take over
//! with a complete view; nothing is persisted. There is no election: the
//! router frontends send to is active, i.e. one that handled a route in the
//! last `active_window_s`. Only an active router sends gather plans (a hold
//! released after the frontends moved away sends none). During a switch both
//! may gather for a moment; gathers are idempotent prefetches.

use crate::timers::{secs, Time};

#[derive(Clone, Debug)]
pub struct Activity {
    window: Time,
    last_route: Option<Time>,
    /// Deployment label (`primary`/`standby`), informational.
    pub standby: bool,
}

impl Activity {
    pub fn new(window_s: f64, standby: bool) -> Self {
        Activity { window: secs(window_s), last_route: None, standby }
    }

    pub fn routed(&mut self, now: Time) {
        self.last_route = Some(self.last_route.map_or(now, |t| t.max(now)));
    }

    pub fn active(&self, now: Time) -> bool {
        self.last_route.is_some_and(|t| now < t + self.window)
    }

    pub fn role(&self) -> &'static str {
        if self.standby {
            "standby"
        } else {
            "primary"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_only_after_recent_routes() {
        let mut a = Activity::new(5.0, true);
        assert!(!a.active(0));
        a.routed(secs(1.0));
        assert!(a.active(secs(5.9)));
        assert!(!a.active(secs(6.0)));
        assert_eq!(a.role(), "standby");
    }
}
