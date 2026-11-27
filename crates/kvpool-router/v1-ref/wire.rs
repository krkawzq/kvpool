//! Framing and message shapes of the router's links (`docs/router.md`, "Wire
//! protocol"): a u32 little-endian length, then a MessagePack map with named
//! fields. Requests are tagged by `op`, replies and stream frames by `kind`.
//!
//! The daemon shapes are written from the protocol, not shared with
//! `kvpool-node`, so the router depends only on what travels on the wire.

use std::io::{Read, Write};

use anyhow::{bail, Context, Result};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::router::RouterStats;

pub const MAX_FRAME: usize = 64 << 20;

pub fn encode_frame<T: Serialize>(msg: &T) -> Result<Vec<u8>> {
    let body = rmp_serde::to_vec_named(msg)?;
    anyhow::ensure!(body.len() <= MAX_FRAME, "outgoing frame of {} bytes exceeds the limit", body.len());
    let mut frame = Vec::with_capacity(4 + body.len());
    frame.extend_from_slice(&(body.len() as u32).to_le_bytes());
    frame.extend_from_slice(&body);
    Ok(frame)
}

pub fn write_frame<T: Serialize, W: Write>(w: &mut W, msg: &T) -> Result<()> {
    w.write_all(&encode_frame(msg)?)?;
    Ok(())
}

/// Reads one frame; `None` on a clean end of stream before a frame starts.
pub fn read_frame<T: DeserializeOwned, R: Read>(r: &mut R) -> Result<Option<T>> {
    let mut len = [0u8; 4];
    match r.read_exact(&mut len[..1]) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e.into()),
    }
    r.read_exact(&mut len[1..])?;
    let n = u32::from_le_bytes(len) as usize;
    if n > MAX_FRAME {
        bail!("frame of {n} bytes exceeds the limit");
    }
    let mut buf = vec![0u8; n];
    r.read_exact(&mut buf)?;
    Ok(Some(rmp_serde::from_slice(&buf).context("decode frame")?))
}

/// Frontend to router.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum FrontRequest {
    Route {
        request_id: String,
        /// u32 little-endian token ids of the rendered prompt.
        #[serde(with = "serde_bytes")]
        token_ids: Vec<u8>,
        /// Engine cache salt exactly as vLLM receives it.
        #[serde(default)]
        salt: Option<String>,
        #[serde(default)]
        lora: Option<String>,
        /// Adapter path; replicas salt LoRA blocks with name and path, so a
        /// LoRA request without it is placed by load alone.
        #[serde(default)]
        lora_path: Option<String>,
        #[serde(default)]
        session: Option<String>,
        /// Dynamo instance ids the frontend can reach now; empty means any.
        #[serde(default)]
        candidates: Vec<u64>,
    },
    /// First output token.
    Started {
        request_id: String,
    },
    /// Completion, failure or cancellation (also of a request still held).
    Finished {
        request_id: String,
    },
    Stats,
}

/// Router to frontend.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FrontReply {
    Routed {
        request_id: String,
        instance_id: u64,
        dp_rank: u32,
        cached_tokens: u32,
        held_ms: u32,
    },
    /// The request waits for a prefix being computed or published; a
    /// `routed` (or `error`) follows within `until_ms`, and a later `held`
    /// may extend it.
    Held {
        request_id: String,
        until_ms: u32,
    },
    Error {
        request_id: String,
        message: String,
    },
    Stats(RouterStats),
}

/// Router to a node daemon (peer TCP port).
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum DaemonRequest {
    Subscribe {
        node: String,
        telemetry: bool,
    },
    Gather {
        #[serde(with = "serde_bytes")]
        keys: Vec<u8>,
        #[serde(with = "serde_bytes")]
        parents: Vec<u8>,
        sources: Vec<GatherSource>,
    },
}

/// Pull `keys[from..to]` from the daemon at `peer` (`host:port`).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct GatherSource(pub String, pub u32, pub u32);

/// Frames a daemon sends to the router: the subscription stream and the
/// replies to `gather`.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DaemonFrame {
    DirDelta {
        #[serde(default, with = "serde_bytes")]
        present: Vec<u8>,
        #[serde(default, with = "serde_bytes")]
        absent: Vec<u8>,
        #[serde(default)]
        snapshot_done: bool,
    },
    Replicas {
        #[serde(default)]
        node: String,
        replicas: Vec<ReplicaInfo>,
    },
    ReplicaLoad(ReplicaLoad),
    NodeStats(NodeCounters),
    Gathered {
        #[serde(default)]
        promoting: u32,
        #[serde(default)]
        pulling: u32,
    },
    Ok,
    Error {
        message: String,
    },
    /// Frame kinds this router does not know; skipped.
    #[serde(other)]
    Other,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct ReplicaInfo {
    pub engine_id: String,
    pub instance_id: u64,
    #[serde(default)]
    pub dp_rank: u32,
    #[serde(default)]
    pub endpoint: String,
    #[serde(default)]
    pub gpu_kv_tokens: u64,
}

/// `[req_id, prompt_tokens, computed_tokens]` of a scheduler queue entry.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct QueuedRequest(pub String, pub u32, pub u32);

/// The latest scheduler report of a replica.
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
pub struct ReplicaLoad {
    pub engine_id: String,
    #[serde(default)]
    pub at_ms: u64,
    #[serde(default)]
    pub seq: u64,
    #[serde(default)]
    pub waiting: Vec<QueuedRequest>,
    #[serde(default)]
    pub prefilling: Vec<QueuedRequest>,
    #[serde(default)]
    pub decoding: u32,
    #[serde(default)]
    pub decoding_kv_tokens: u64,
    #[serde(default)]
    pub kv_usage: f32,
    #[serde(default)]
    pub step_tokens: u32,
    #[serde(default)]
    pub step_ms: f32,
}

/// Cumulative node counters, sent every second.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct NodeCounters {
    #[serde(default)]
    pub node: String,
    #[serde(default)]
    pub at_ms: u64,
    #[serde(default)]
    pub rdma_rx_bytes: u64,
    #[serde(default)]
    pub rdma_tx_bytes: u64,
    #[serde(default)]
    pub promoted_bytes: u64,
    #[serde(default)]
    pub host_slots: u32,
    #[serde(default)]
    pub host_free: u32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::router::Counters;

    fn round_trip<T: Serialize + DeserializeOwned + PartialEq + std::fmt::Debug>(msg: &T) {
        let frame = encode_frame(msg).unwrap();
        assert_eq!(u32::from_le_bytes(frame[..4].try_into().unwrap()) as usize, frame.len() - 4);
        let back: T = read_frame(&mut &frame[..]).unwrap().unwrap();
        assert_eq!(&back, msg);
    }

    #[test]
    fn every_message_round_trips() {
        round_trip(&FrontRequest::Route {
            request_id: "r-1".into(),
            token_ids: crate::keys::encode_tokens(&[1, 2, 3]),
            salt: Some("s".into()),
            lora: None,
            lora_path: None,
            session: Some("sess".into()),
            candidates: vec![7668681961336819045, 1],
        });
        round_trip(&FrontRequest::Started { request_id: "r".into() });
        round_trip(&FrontRequest::Finished { request_id: "r".into() });
        round_trip(&FrontRequest::Stats);
        round_trip(&FrontReply::Routed { request_id: "r".into(), instance_id: u64::MAX, dp_rank: 3, cached_tokens: 128, held_ms: 0 });
        round_trip(&FrontReply::Held { request_id: "r".into(), until_ms: 900 });
        round_trip(&FrontReply::Error { request_id: "r".into(), message: "no".into() });
        round_trip(&FrontReply::Stats(RouterStats { counters: Counters { routed: 5, ..Default::default() }, inflight: 2, ..Default::default() }));
        round_trip(&DaemonRequest::Subscribe { node: "router".into(), telemetry: true });
        round_trip(&DaemonRequest::Gather { keys: vec![1; 32], parents: vec![0; 32], sources: vec![GatherSource("10.0.0.2:7701".into(), 0, 2)] });
        round_trip(&DaemonFrame::DirDelta { present: vec![2; 16], absent: Vec::new(), snapshot_done: true });
        round_trip(&DaemonFrame::Replicas {
            node: "n1".into(),
            replicas: vec![ReplicaInfo { engine_id: "e".into(), instance_id: 9, dp_rank: 0, endpoint: "ep".into(), gpu_kv_tokens: 9_000_000 }],
        });
        round_trip(&DaemonFrame::ReplicaLoad(ReplicaLoad {
            engine_id: "e".into(),
            at_ms: 12,
            seq: 3,
            waiting: vec![QueuedRequest("a-1".into(), 100, 0)],
            prefilling: vec![QueuedRequest("b-2".into(), 200, 64)],
            decoding: 2,
            decoding_kv_tokens: 5000,
            kv_usage: 0.25,
            step_tokens: 4096,
            step_ms: 110.5,
        }));
        round_trip(&DaemonFrame::NodeStats(NodeCounters {
            node: "n".into(),
            at_ms: 1,
            rdma_rx_bytes: 2,
            rdma_tx_bytes: 3,
            promoted_bytes: 4,
            host_slots: 5,
            host_free: 6,
        }));
        round_trip(&DaemonFrame::Gathered { promoting: 1, pulling: 2 });
        round_trip(&DaemonFrame::Ok);
        round_trip(&DaemonFrame::Error { message: "x".into() });
    }

    /// The map a Python frontend (msgpack, `use_bin_type`) builds for `route`.
    #[derive(Serialize)]
    struct PyRoute {
        op: &'static str,
        request_id: &'static str,
        #[serde(with = "serde_bytes")]
        token_ids: Vec<u8>,
        salt: Option<&'static str>,
        lora: Option<&'static str>,
        session: Option<&'static str>,
        candidates: Vec<u64>,
    }

    /// The `replica_load` frame as the daemon forwards a report.
    #[derive(Serialize)]
    struct DaemonLoad {
        kind: &'static str,
        engine_id: &'static str,
        at_ms: u64,
        seq: u64,
        waiting: Vec<(&'static str, u32, u32)>,
        prefilling: Vec<(&'static str, u32, u32)>,
        decoding: u32,
        decoding_kv_tokens: u64,
        kv_usage: f64,
        step_tokens: u32,
        step_ms: f64,
    }

    #[test]
    fn field_names_and_tags_match_the_protocol() {
        let py = PyRoute {
            op: "route",
            request_id: "chatcmpl-1",
            token_ids: crate::keys::encode_tokens(&[5, 6]),
            salt: None,
            lora: None,
            session: None,
            candidates: vec![3],
        };
        let frame = encode_frame(&py).unwrap();
        let got: FrontRequest = read_frame(&mut &frame[..]).unwrap().unwrap();
        assert_eq!(
            got,
            FrontRequest::Route {
                request_id: "chatcmpl-1".into(),
                token_ids: crate::keys::encode_tokens(&[5, 6]),
                salt: None,
                lora: None,
                lora_path: None,
                session: None,
                candidates: vec![3]
            }
        );

        let load = DaemonLoad {
            kind: "replica_load",
            engine_id: "e0",
            at_ms: 1,
            seq: 2,
            waiting: vec![("chatcmpl-1-0a1b2c3d", 1000, 0)],
            prefilling: vec![],
            decoding: 1,
            decoding_kv_tokens: 77,
            kv_usage: 0.5,
            step_tokens: 10,
            step_ms: 20.0,
        };
        let frame = encode_frame(&load).unwrap();
        match read_frame::<DaemonFrame, _>(&mut &frame[..]).unwrap().unwrap() {
            DaemonFrame::ReplicaLoad(l) => {
                assert_eq!(l.waiting, vec![QueuedRequest("chatcmpl-1-0a1b2c3d".into(), 1000, 0)]);
                assert_eq!((l.decoding_kv_tokens, l.kv_usage, l.step_ms), (77, 0.5, 20.0));
            }
            other => panic!("unexpected {other:?}"),
        }

        #[derive(Serialize)]
        struct Future {
            kind: &'static str,
            x: u32,
        }
        let frame = encode_frame(&Future { kind: "something_new", x: 1 }).unwrap();
        assert_eq!(read_frame::<DaemonFrame, _>(&mut &frame[..]).unwrap().unwrap(), DaemonFrame::Other, "unknown frames are skipped");
    }

    #[test]
    fn framing_rejects_partial_and_oversized_frames() {
        assert!(read_frame::<DaemonFrame, _>(&mut &b""[..]).unwrap().is_none());
        assert!(read_frame::<DaemonFrame, _>(&mut &b"\x01\x00"[..]).is_err());
        assert!(read_frame::<DaemonFrame, _>(&mut &(MAX_FRAME as u32 + 1).to_le_bytes()[..]).is_err());
    }
}
