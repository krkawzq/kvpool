//! Fake daemon or router for tests outside Rust (the Python tests drive it).
//!
//! ```text
//! fake_server daemon <socket> <schema.json> [nslots]
//! fake_server router <socket path | tcp>
//! ```
//!
//! Prints `ready <endpoint>` once listening, then executes one command per
//! stdin line and answers each with one stdout line (`ok`, a JSON object, or
//! `error ...`). It exits when stdin closes.
//!
//! Daemon commands: `put <hex keys>`, `fill <hex keys>`, `complete`,
//! `delay <ms>`, `busy <group> <ms>` (0 clears), `overloaded <ms>` (0 clears),
//! `restart`, `kill`, `stop`, `resume`, `event gpu_resync`, `stats`.
//! Router commands: `route <replica> <node> <after ms>`,
//! `hold <until ms> <replica> <after ms>`, `error`, `silent`, `stop`,
//! `resume`, `stats`.

use std::io::{BufRead, Write};
use std::time::Duration;

use kvpool_core::{BlockKey, Schema};
use kvpool_proto::front::RouteInput;
use kvpool_proto::session::SessionEvent;
use kvpool_proto::WireError;
use kvpool_sdk::testing::{FakeDaemon, FakeRouter, RouteBehavior};
use serde_json::json;

fn hex_keys(s: &str) -> Result<Vec<BlockKey>, String> {
    if s.len() % 32 != 0 {
        return Err("hex keys must be 32 hex digits each".into());
    }
    let bytes: Result<Vec<u8>, _> = (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16)).collect();
    let bytes = bytes.map_err(|e| e.to_string())?;
    Ok(bytes.chunks_exact(16).map(|c| BlockKey::from_le_bytes(c.try_into().unwrap())).collect())
}

fn num(args: &[&str], i: usize) -> Result<u64, String> {
    args.get(i).ok_or_else(|| format!("missing argument {i}"))?.parse().map_err(|e| format!("{e}"))
}

fn daemon_cmd(d: &FakeDaemon, args: &[&str]) -> Result<String, String> {
    let ok = || Ok("ok".to_string());
    match args {
        ["put", hex] => {
            d.state().put(&hex_keys(hex)?);
            ok()
        }
        ["fill", hex] => {
            d.state().filling.extend(hex_keys(hex)?);
            ok()
        }
        ["complete"] => {
            d.complete_fills();
            ok()
        }
        ["delay", _] => {
            d.state().reply_delay = Duration::from_millis(num(args, 1)?);
            ok()
        }
        ["busy", _, _] => {
            let (g, ms) = (num(args, 1)? as u32, num(args, 2)? as u32);
            if ms == 0 {
                d.state().busy.remove(&g);
            } else {
                d.state().busy.insert(g, ms);
            }
            ok()
        }
        ["overloaded", _] => {
            let ms = num(args, 1)? as u32;
            d.state().overloaded = (ms > 0).then_some(ms);
            ok()
        }
        ["restart"] => {
            d.restart();
            ok()
        }
        ["kill"] => {
            d.kill_sessions();
            ok()
        }
        ["stop"] => {
            d.stop();
            ok()
        }
        ["resume"] => {
            d.resume();
            ok()
        }
        ["event", "gpu_resync"] => {
            d.push_event(SessionEvent::GpuResyncRequested);
            ok()
        }
        ["stats"] => {
            let st = d.state();
            let generations: serde_json::Map<String, serde_json::Value> = st.generations.iter().map(|(k, v)| (k.to_string(), json!(v))).collect();
            let v = json!({
                "epoch": st.epoch.0,
                "batches": st.batches,
                "hellos": st.hellos,
                "leases": st.leases.len(),
                "reservations": st.reservations.len(),
                "blocks": st.blocks.len(),
                "reports": st.reports.len(),
                "gpu_events": st.gpu_events.len(),
                "ops": st.ops,
                "generations": generations,
            });
            Ok(v.to_string())
        }
        _ => Err(format!("unknown command {args:?}")),
    }
}

fn router_cmd(r: &FakeRouter, args: &[&str]) -> Result<String, String> {
    let ok = || Ok("ok".to_string());
    match args {
        ["route", replica, node, _] => {
            r.state().behavior = RouteBehavior::Route { replica: replica.to_string(), node: node.to_string(), after: Duration::from_millis(num(args, 3)?) };
            ok()
        }
        ["hold", _, replica, _] => {
            r.state().behavior = RouteBehavior::Hold { until_ms: num(args, 1)? as u32, replica: replica.to_string(), after: Duration::from_millis(num(args, 3)?) };
            ok()
        }
        ["error"] => {
            r.state().behavior = RouteBehavior::Error(WireError::bad_request("refused by the fake router"));
            ok()
        }
        ["silent"] => {
            r.state().behavior = RouteBehavior::Silent;
            ok()
        }
        ["stop"] => {
            r.stop();
            ok()
        }
        ["resume"] => {
            r.resume();
            ok()
        }
        ["stats"] => {
            let st = r.state();
            let inputs: Vec<&str> = st.routes.iter().map(|q| if matches!(q.input, RouteInput::Keys { .. }) { "keys" } else { "tokens" }).collect();
            let finished: Vec<serde_json::Value> = st.finished.iter().map(|(id, o)| json!([id, format!("{o:?}").to_lowercase()])).collect();
            let lookups: Vec<&str> = st.lookups.iter().map(|q| if matches!(q.input, RouteInput::Keys { .. }) { "keys" } else { "tokens" }).collect();
            Ok(json!({"routes": st.routes.len(), "inputs": inputs, "lookups": lookups, "started": st.started, "finished": finished, "pings": st.pings}).to_string())
        }
        _ => Err(format!("unknown command {args:?}")),
    }
}

type Command = Box<dyn Fn(&[&str]) -> Result<String, String>>;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let usage = "usage: fake_server daemon <socket> <schema.json> [nslots] | fake_server router <socket path | tcp>";
    let mut out = std::io::stdout();
    let run: Command = match args.get(1).map(String::as_str) {
        Some("daemon") if args.len() >= 4 => {
            let text = std::fs::read_to_string(&args[3]).expect("read schema file");
            let schema: Schema = serde_json::from_str(&text).expect("parse schema JSON");
            let nslots = args.get(4).map_or(256, |n| n.parse().expect("nslots"));
            let d = FakeDaemon::start(&args[2], schema, nslots);
            writeln!(out, "ready {}", d.path().display()).unwrap();
            Box::new(move |a| daemon_cmd(&d, a))
        }
        Some("router") if args.len() >= 3 => {
            let behavior = RouteBehavior::Route { replica: "n0/r0".into(), node: "n0".into(), after: Duration::ZERO };
            let r = if args[2] == "tcp" { FakeRouter::start_tcp(behavior) } else { FakeRouter::start_unix(&args[2], behavior) };
            writeln!(out, "ready {}", r.endpoint()).unwrap();
            Box::new(move |a| router_cmd(&r, a))
        }
        _ => {
            eprintln!("{usage}");
            std::process::exit(2);
        }
    };
    out.flush().unwrap();
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        let words: Vec<&str> = line.split_whitespace().collect();
        if words.is_empty() {
            continue;
        }
        let answer = run(&words).unwrap_or_else(|e| format!("error {e}"));
        writeln!(out, "{answer}").unwrap();
        out.flush().unwrap();
    }
}
