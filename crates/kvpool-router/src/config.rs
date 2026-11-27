//! Priors and limits of the router. Every rate here is only a starting point:
//! the router replaces it per node or per replica with what daemons and
//! engines measure (`calib`). Defaults are the measurements of the current
//! deployment (DeepSeek-V4.1 fp8, aggregated TP4 replicas on H200, 8 RDMA
//! rails per node).

use std::fmt;
use std::str::FromStr;

use kvpool_core::{GroupKind, Schema};

/// What decides between candidates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    /// Estimated TTFT of every candidate (queue, publication and transfer,
    /// prefill of what is not cached, decode interference); holds and
    /// gather plans.
    Ttft,
    /// Only the candidates reaching the longest cached prefix, then the
    /// smallest estimate: the earlier placement rule, kept for comparison.
    LongestPrefix,
    /// Expected queue wait only; no prefix matching, holds or gathers.
    LoadOnly,
}

impl Policy {
    pub fn matches_prefixes(self) -> bool {
        self != Policy::LoadOnly
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Policy::Ttft => "ttft",
            Policy::LongestPrefix => "longest-prefix",
            Policy::LoadOnly => "load-only",
        }
    }
}

impl fmt::Display for Policy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Policy {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "ttft" => Ok(Policy::Ttft),
            "longest-prefix" => Ok(Policy::LongestPrefix),
            "load-only" => Ok(Policy::LoadOnly),
            other => Err(format!("unknown policy {other:?} (ttft, longest-prefix, load-only)")),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Config {
    /// Instance name: subscriber name at the daemons, `server_name` in hello.
    pub name: String,
    /// Deployment role, a label only: whether gathers are sent is decided by
    /// traffic (see `ha`).
    pub standby: bool,
    pub policy: Policy,
    /// Send gather plans (prefetch) to the chosen replica's node.
    pub gather: bool,
    /// Holds for prefixes in flight or being published.
    pub holds: bool,

    // Prefill model: `a * n * (1 + (ctx + n / 2) / ctx_scale)` seconds for
    // `n` new tokens after `ctx` cached ones; `a` is learned per replica.
    pub prefill_s_per_token: f64,
    /// Context length at which attention doubles the per-token cost.
    pub prefill_ctx_scale_tokens: f64,
    /// Learned rates stay within these factors of the prior.
    pub prefill_rate_bounds: (f64, f64),
    /// Steps with fewer prefill tokens say nothing about the prefill rate.
    pub rate_min_step_tokens: u32,
    /// Weight of one sample in every running average.
    pub calib_alpha: f64,
    /// Fixed time a request occupies its replica besides its prefill
    /// (scheduling, first decode step).
    pub request_overhead_s: f64,

    /// Host pool to GPU, per 1K cached tokens (0.06 ms: one H200 loads
    /// about 31 GB/s from the pool; calibrated online from reports).
    pub h2d_s_per_ktok: f64,
    /// Already in the replica's GPU, per 1K tokens (0.1 ms).
    pub gpu_s_per_ktok: f64,
    /// Learned host-to-GPU costs stay within these factors of the prior.
    pub h2d_bounds: (f64, f64),
    /// Disk to host promotion bandwidth before a node reports one.
    pub disk_bytes_per_s: f64,
    /// Rate of one cross-node pull on idle links (8 rails).
    pub pull_bytes_per_s: f64,
    /// RDMA capacity of a node in each direction (8 rails x 25 GB/s).
    pub nic_bytes_per_s: f64,
    /// A link never counts as having less than this share of its capacity free.
    pub min_link_fraction: f64,
    /// Transfers the router started count against a link for this long,
    /// until the daemon counters show them.
    pub link_window_s: f64,
    /// Seconds per million KV tokens a replica decodes (or is about to).
    pub decode_s_per_mtok: f64,
    /// Estimates within this many seconds tie; ties go to more GPU-resident
    /// tokens, then to the session's previous replica.
    pub tie_s: f64,
    /// Loading a remote extension of the local prefix must save at least
    /// this much over recomputing it, or the candidate recomputes it.
    pub recompute_threshold_s: f64,
    /// Probability a speculative (or suspect) GPU entry is really resident.
    pub speculative_trust: f64,

    /// An in-flight prefix must exceed the cached one by this many tokens to
    /// hold a request; shorter runs are cheaper to compute again.
    pub hold_min_tokens: u32,
    /// A hold may cost up to this much TTFT over computing the in-flight
    /// run again: waiting saves the duplicate prefill, which every other
    /// request on that replica would pay for.
    pub hold_slack_s: f64,
    /// Hold deadline: predecessor's expected first token plus this margin
    /// plus this fraction of its expected time from placement.
    pub hold_margin_s: f64,
    pub hold_margin_frac: f64,
    /// No request is held longer than this in total.
    pub max_hold_s: f64,

    /// Blocks a replica computed reach its node's directory about this long
    /// after they became GPU resident.
    pub publish_delay_s: f64,
    /// A GPU-only block not published this long after it was computed is
    /// assumed never to be; only its own replica can use it.
    pub publish_timeout_s: f64,
    /// Recheck interval for a publication that is overdue.
    pub publish_poll_s: f64,

    /// Reports older than this are ignored in favour of router bookkeeping.
    pub report_stale_s: f64,
    /// A placement the replica's reports do not show this long after it was
    /// placed stops counting as queued work and as computing its blocks.
    pub unseen_ttl_s: f64,
    /// Placements never finished are forgotten after this long.
    pub inflight_ttl_s: f64,

    /// Lifetime of GPU entries inserted at first token by a replica that
    /// reports no GPU events (bounded by its capacity too).
    pub spec_ttl_s: f64,
    /// Lifetime of first-token entries of a replica that reports events,
    /// until its own `stored` events confirm them.
    pub spec_confirm_s: f64,
    /// Lifetime of the entries a completed request adds to the GPU view of a
    /// replica that reports events: the next turn is often routed before the
    /// replica's `stored` events arrive.
    pub gpu_visibility_s: f64,
    /// A `gpu_resync` that brought no snapshot is repeated after this long.
    pub gpu_resync_retry_s: f64,
    /// A directory `resync` that brought no snapshot is repeated after this long.
    pub dir_resync_retry_s: f64,
    /// GPU capacity of a replica that registered without one, in blocks.
    pub default_gpu_capacity_blocks: u64,

    /// Smallest stripe of a gather plan.
    pub min_stripe_blocks: usize,
    /// A router that handled a route this recently is active (sends gathers).
    pub active_window_s: f64,
    /// Fraction of routes written as `kvpool::trace` records.
    pub trace_sample: f64,
    /// Sessions remembered for affinity tie-breaks.
    pub max_sessions: usize,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            name: "kvpool-router".into(),
            standby: false,
            policy: Policy::Ttft,
            gather: true,
            holds: true,
            prefill_s_per_token: 26.8e-6,
            prefill_ctx_scale_tokens: 262_144.0,
            prefill_rate_bounds: (0.25, 4.0),
            rate_min_step_tokens: 2048,
            calib_alpha: 0.05,
            request_overhead_s: 0.138,
            h2d_s_per_ktok: 0.00006,
            gpu_s_per_ktok: 0.0001,
            h2d_bounds: (0.1, 10.0),
            disk_bytes_per_s: 6e9,
            pull_bytes_per_s: 36e9,
            nic_bytes_per_s: 200e9,
            min_link_fraction: 0.02,
            link_window_s: 1.0,
            decode_s_per_mtok: 0.25,
            tie_s: 0.002,
            recompute_threshold_s: 0.005,
            speculative_trust: 0.8,
            hold_min_tokens: 1024,
            hold_slack_s: 1.0,
            hold_margin_s: 0.5,
            hold_margin_frac: 0.25,
            max_hold_s: 30.0,
            publish_delay_s: 1.0,
            publish_timeout_s: 5.0,
            publish_poll_s: 0.1,
            report_stale_s: 2.0,
            unseen_ttl_s: 5.0,
            inflight_ttl_s: 3600.0,
            spec_ttl_s: 600.0,
            spec_confirm_s: 3.0,
            gpu_visibility_s: 2.0,
            gpu_resync_retry_s: 5.0,
            dir_resync_retry_s: 5.0,
            default_gpu_capacity_blocks: 9_000_000 / 64,
            min_stripe_blocks: 16,
            active_window_s: 5.0,
            trace_sample: 0.01,
            max_sessions: 65_536,
        }
    }
}

/// What the router derives from a schema it serves.
#[derive(Clone, Debug)]
pub struct SchemaInfo {
    pub schema: Schema,
    /// Group prefixes are matched on; `None`: every request is placed by
    /// load only.
    pub route_group: Option<u32>,
    pub block_tokens: u32,
    /// Bytes per block of the route group (gather sizes).
    pub route_bytes_per_block: u64,
    /// Bytes of every cacheable full-attention group per prompt token: what
    /// loading or pulling one cached token moves.
    pub bytes_per_token: f64,
}

impl SchemaInfo {
    pub fn new(schema: Schema) -> Self {
        let rg = schema.route_group().cloned();
        let block_tokens = rg.as_ref().and_then(|g| schema.group_block_tokens(g.id).ok()).unwrap_or(schema.block_tokens).max(1);
        let bytes_per_token = schema
            .groups
            .iter()
            .filter(|g| g.cacheable && g.kind == GroupKind::Full)
            .map(|g| g.bytes_per_block as f64 / schema.group_block_tokens(g.id).unwrap_or(schema.block_tokens).max(1) as f64)
            .sum::<f64>()
            .max(1.0);
        SchemaInfo {
            route_group: rg.as_ref().map(|g| g.id),
            block_tokens,
            route_bytes_per_block: rg.as_ref().map_or(0, |g| g.bytes_per_block),
            bytes_per_token,
            schema,
        }
    }
}
