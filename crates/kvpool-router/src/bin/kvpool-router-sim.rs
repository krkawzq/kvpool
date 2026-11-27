//! kvpool-router-sim: runs the router core against simulated clusters
//! (`kvpool_router::sim`) and prints what each scenario measured. Exits with
//! an error when a scenario's checks fail or route latency misses its budget.

use anyhow::{bail, Result};
use clap::Parser;
use kvpool_router::sim::{self, AgenticParams};
use kvpool_router::Policy;

#[derive(Parser, Debug)]
#[command(version, about)]
struct Args {
    /// Comma-separated: restarts, multimodal, scale, gpu-gap, expiry,
    /// failover, agentic, or all.
    #[arg(long, value_delimiter = ',', default_value = "all")]
    scenario: Vec<String>,
    /// Re-registrations in the restart scenario.
    #[arg(long, default_value_t = 1000)]
    restarts: usize,
    #[arg(long, default_value_t = 64)]
    scale_nodes: usize,
    #[arg(long, default_value_t = 256)]
    scale_replicas: usize,
    #[arg(long, default_value_t = 1000)]
    scale_inflight: usize,
    #[arg(long, default_value_t = 20_000)]
    scale_routes: usize,
    /// Prefix families in the scale directory (512 blocks each).
    #[arg(long, default_value_t = 1024)]
    scale_families: usize,
    /// Route latency budget (p99) for the scale scenario, microseconds.
    #[arg(long, default_value_t = 1000.0)]
    p99_budget_us: f64,
    /// Policies the agentic trace compares.
    #[arg(long, value_delimiter = ',', default_value = "ttft,longest-prefix,load-only")]
    policies: Vec<Policy>,
    #[arg(long, default_value_t = 64)]
    sessions: usize,
    #[arg(long, default_value_t = 900.0)]
    duration_s: f64,
    #[arg(long, default_value_t = 2_000_000)]
    gpu_capacity_tokens: u64,
    #[arg(long, default_value_t = 45_000.0)]
    first_prompt_mean: f64,
    #[arg(long, default_value_t = 1)]
    seed: u64,
}

fn main() -> Result<()> {
    tracing_subscriber::fmt().with_env_filter(tracing_subscriber::EnvFilter::try_from_env("KVPOOL_LOG").unwrap_or_else(|_| "warn".into())).init();
    let a = Args::parse();
    let all = a.scenario.iter().any(|s| s == "all");
    let want = |s: &str| all || a.scenario.iter().any(|x| x == s);
    let mut failed = Vec::new();
    let mut report = |r: Result<sim::Outcome>| match r {
        Ok(o) => {
            println!("[ok]   {}", o.name);
            for l in o.lines {
                println!("       {l}");
            }
        }
        Err(e) => {
            println!("[FAIL] {e:#}");
            failed.push(e.to_string());
        }
    };
    if want("restarts") {
        report(sim::restarts(a.restarts));
    }
    if want("multimodal") {
        report(sim::multimodal());
    }
    if want("gpu-gap") {
        report(sim::gpu_gap());
    }
    if want("expiry") {
        report(sim::expiry());
    }
    if want("failover") {
        report(sim::failover());
    }
    if want("scale") {
        let r = sim::scale(a.scale_nodes, a.scale_replicas, a.scale_inflight, a.scale_routes, a.scale_families).and_then(|(o, p99)| {
            if p99 * 1e6 > a.p99_budget_us {
                bail!("scale: route p99 {:.1} us exceeds {} us ({})", p99 * 1e6, a.p99_budget_us, o.lines.join("; "));
            }
            Ok(o)
        });
        report(r);
    }
    if want("agentic") {
        let p = AgenticParams { sessions: a.sessions, duration_s: a.duration_s, gpu_capacity_tokens: a.gpu_capacity_tokens, first_prompt_mean: a.first_prompt_mean, seed: a.seed, ..Default::default() };
        println!(
            "agentic: {} nodes x {} replicas, {} sessions (~{:.0}-token first prompt, +{:.0}/turn, {:.1} turns, {} shared), GPU {} tokens/replica, {:.0} s ({:.0} s warm-up)",
            p.nodes, p.per_node, p.sessions, p.first_prompt_mean, p.growth_mean, p.turns_mean, p.shared_prefix_tokens, p.gpu_capacity_tokens, p.duration_s, p.warmup_s
        );
        let mut rows = Vec::new();
        for pol in &a.policies {
            match sim::agentic(&p, *pol) {
                Ok(r) => {
                    println!("  {}", sim::agentic_line(&r));
                    rows.push(r);
                }
                Err(e) => {
                    println!("[FAIL] agentic {pol}: {e:#}");
                    failed.push(e.to_string());
                }
            }
        }
        if let Some(t) = rows.iter().find(|r| r.policy == "ttft") {
            for o in rows.iter().filter(|r| r.policy != "ttft") {
                println!("  ttft vs {:<15} hit {:+.1} pt, TTFT mean {:+.1}%, p99 {:+.1}%", o.policy, (t.hit_rate - o.hit_rate) * 100.0, (t.ttft_mean / o.ttft_mean - 1.0) * 100.0, (t.ttft_p99 / o.ttft_p99 - 1.0) * 100.0);
            }
        }
    }
    if !failed.is_empty() {
        bail!("{} scenario(s) failed", failed.len());
    }
    Ok(())
}
