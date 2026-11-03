//! Placement constants. Defaults are the measurements of the current
//! deployment (DeepSeek-V4.1 fp8, aggregated TP4 replicas on H200, 8 RDMA
//! rails per node).

use std::fmt;
use std::str::FromStr;

/// What the router takes into account.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    /// Every rule of `docs/router.md`: holds, transfer cost, decode term,
    /// GPU tie-break and gather plans.
    Full,
    /// Expected queue wait only; no holds, no transfer term, no gather. The
    /// replicas' own lookups still load every cached block.
    LoadOnly,
    /// Least KV tokens in use (running decodes plus booked prompts), the
    /// configuration the deployment ran before this router.
    KvTokens,
}

impl Policy {
    pub fn holds(self) -> bool {
        self == Policy::Full
    }

    pub fn gathers(self) -> bool {
        self == Policy::Full
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Policy::Full => "full",
            Policy::LoadOnly => "load-only",
            Policy::KvTokens => "kv-tokens",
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
            "full" => Ok(Policy::Full),
            "load-only" | "load" => Ok(Policy::LoadOnly),
            "kv-tokens" | "kvtokens" => Ok(Policy::KvTokens),
            other => Err(format!("unknown policy {other:?} (full, load-only, kv-tokens)")),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Config {
    pub policy: Policy,
    pub block_tokens: u32,
    /// KV bytes of one block (116,928 for 64 tokens of this model at TP4).
    pub block_bytes: u64,
    /// Prefill rate assumed until a replica's reports teach a better one.
    pub default_prefill_tok_s: f64,
    /// Learned rates stay within this factor of the default.
    pub prefill_rate_bounds: (f64, f64),
    /// Weight of one report step in the rate average.
    pub prefill_rate_alpha: f64,
    /// Steps with fewer scheduled tokens are decode-dominated and say nothing
    /// about the prefill rate.
    pub rate_min_step_tokens: u32,
    /// Fixed time a queued request occupies its replica besides its prefill
    /// (scheduling, first decode step), measured 0.138 s.
    pub request_overhead_s: f64,
    /// Cost the policy charges per 1K cached tokens loaded from the node's
    /// host pool into the GPU. The measured time is 0.9 ms, but cache
    /// location may only decide placement when bandwidth runs short, so by
    /// default it equals `gpu_load_s_per_ktok` and only link headroom (the
    /// cross-node pull term) can favour a replica holding the prefix.
    pub pool_load_s_per_ktok: f64,
    /// Time per 1K cached tokens already in the replica's GPU (0.1 ms).
    pub gpu_load_s_per_ktok: f64,
    /// Rate of one cross-node pull when no link is busy (a 150K-token pull,
    /// 274 MB, takes 7.6 ms over 8 rails).
    pub pull_bytes_per_s: f64,
    /// RDMA capacity of a node in each direction (8 rails x 25 GB/s).
    pub nic_bytes_per_s: f64,
    /// A link never counts as having less than this share of its capacity
    /// free, so a saturated estimate yields a large but finite cost.
    pub min_link_fraction: f64,
    /// Transfers the router started count against a link for this long, until
    /// the daemon counters show them.
    pub link_window_s: f64,
    /// Seconds per million KV tokens a replica is decoding (or about to):
    /// the small term that keeps running decodes fast.
    pub decode_s_per_mtok: f64,
    /// Candidates within this many seconds of the best tie; ties go to the
    /// replica holding more of the prefix on its GPU.
    pub tie_s: f64,
    /// An in-flight prefix must exceed the cached one by at least this many
    /// blocks to hold a request.
    pub hold_min_blocks: usize,
    /// Hold deadline: the predecessor's expected first token plus this margin
    /// plus `hold_margin_frac` of its expected time from placement.
    pub hold_margin_s: f64,
    pub hold_margin_frac: f64,
    /// No request is held longer than this in total.
    pub max_hold_s: f64,
    /// Blocks a replica computed reach its node's directory (stored, then
    /// announced in the next ~1 s delta batch) about this long after its
    /// first token.
    pub publish_delay_s: f64,
    /// A GPU-only block not published this long after it was computed is
    /// assumed never to be; only its own replica can use it.
    pub publish_timeout_s: f64,
    /// Recheck interval for a publication that is overdue.
    pub publish_poll_s: f64,
    /// Reports older than this are ignored in favour of router bookkeeping.
    pub report_stale_s: f64,
    /// A placed request that no fresh report has shown after this long stops
    /// counting as queued work and as computing its blocks.
    pub unseen_ttl_s: f64,
    /// Records of requests never finished are dropped after this long.
    pub inflight_ttl_s: f64,
    /// Smallest stripe of a gather plan.
    pub min_stripe_blocks: usize,
    /// GPU KV capacity of a replica that registered without one.
    pub default_gpu_kv_tokens: u64,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            policy: Policy::Full,
            block_tokens: 64,
            block_bytes: 116_928,
            default_prefill_tok_s: 1.0 / 26.8e-6,
            prefill_rate_bounds: (0.25, 4.0),
            prefill_rate_alpha: 0.05,
            rate_min_step_tokens: 2048,
            request_overhead_s: 0.138,
            pool_load_s_per_ktok: 0.0001,
            gpu_load_s_per_ktok: 0.0001,
            pull_bytes_per_s: 36e9,
            nic_bytes_per_s: 200e9,
            min_link_fraction: 0.02,
            link_window_s: 1.0,
            decode_s_per_mtok: 0.25,
            tie_s: 0.002,
            hold_min_blocks: 1,
            hold_margin_s: 0.5,
            hold_margin_frac: 0.25,
            max_hold_s: 30.0,
            publish_delay_s: 1.0,
            publish_timeout_s: 5.0,
            publish_poll_s: 0.1,
            report_stale_s: 2.0,
            unseen_ttl_s: 5.0,
            inflight_ttl_s: 3600.0,
            min_stripe_blocks: 16,
            default_gpu_kv_tokens: 9_000_000,
        }
    }
}
