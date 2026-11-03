//! End-to-end check and benchmark for a running kvpool-node.
//!
//! `fill`: store `--prefixes` sequences of `--blocks` blocks with a
//! recognisable pattern, wait for write-back, then promote the oldest
//! sequences from disk and verify every byte. `probe`: after a daemon
//! restart, check that the sequences written by `fill` are found again.
//! `fetch`: pull the sequences written by `fill` on another node (`--peer`)
//! into this node over RDMA, timing each pull, then verify them.

use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context, Result};
use clap::Parser;
use kvpool_core::hostpool::HostPool;
use kvpool_core::key::{chain_keys, namespace};
use kvpool_core::BlockKey;
use kvpool_node::proto::{encode_keys, read_frame, read_frame_with_fd, write_frame, Reply, Request};

#[derive(Parser, Debug)]
struct Args {
    #[arg(long)]
    socket: PathBuf,
    /// fill | probe
    #[arg(long, default_value = "fill")]
    mode: String,
    #[arg(long, default_value_t = 32)]
    prefixes: usize,
    #[arg(long, default_value_t = 2344)]
    blocks: usize,
    /// Sequences promoted from disk and verified after the fill.
    #[arg(long, default_value_t = 4)]
    check: usize,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Peer daemon address for `fetch`.
    #[arg(long, default_value = "")]
    peer: String,
}

struct Client {
    s: UnixStream,
}

impl Client {
    fn call(&mut self, req: Request) -> Result<Reply> {
        write_frame(&mut self.s, &req, None)?;
        match read_frame::<Reply, _>(&mut self.s)?.context("daemon closed the connection")? {
            Reply::Error { message } => bail!("daemon error: {message}"),
            r => Ok(r),
        }
    }

    fn slots(&mut self, req: Request) -> Result<(Vec<i64>, u32)> {
        match self.call(req)? {
            Reply::Slots { slots, ready_prefix } => Ok((slots, ready_prefix)),
            r => bail!("unexpected reply {r:?}"),
        }
    }
}

fn sequence(seed: u64, i: usize, blocks: usize, ns: u64) -> Vec<BlockKey> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (i as u64 + 1);
    let tokens: Vec<u32> = (0..blocks * 64)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % 129_000) as u32
        })
        .collect();
    chain_keys(ns, &tokens, 64)
}

/// Block contents derived from the key, so any misplaced byte is caught.
fn fill_pattern(buf: &mut [u8], key: BlockKey) {
    let mut v = (key.0 as u64) ^ ((key.0 >> 64) as u64);
    for c in buf.chunks_exact_mut(8) {
        v = v.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        c.copy_from_slice(&v.to_le_bytes());
    }
}

fn pattern_matches(buf: &[u8], key: BlockKey) -> bool {
    let mut want = vec![0u8; buf.len() / 8 * 8];
    fill_pattern(&mut want, key);
    buf[..want.len()] == want[..]
}

fn main() -> Result<()> {
    let a = Args::parse();
    let mut c = Client { s: UnixStream::connect(&a.socket)? };
    write_frame(&mut c.s, &Request::Hello { client: "kvpool-bench".into() }, None)?;
    let (hello, fd) = read_frame_with_fd::<Reply>(&mut c.s)?;
    let Reply::Hello { slot_bytes, nslots, data_len, fingerprint, .. } = hello else { bail!("bad hello {hello:?}") };
    let fd = fd.context("hello carried no memfd")?;
    let pool = HostPool::attach(fd, slot_bytes as usize, nslots)?;
    let ns = namespace(fingerprint, b"kvpool-bench");
    let data_len = data_len as usize;
    let seqs: Vec<Vec<BlockKey>> = (0..a.prefixes).map(|i| sequence(a.seed, i, a.blocks, ns)).collect();
    let gb = |blocks: usize| (blocks * data_len) as f64 / 1e9;

    if a.mode == "fetch" {
        for (i, keys) in seqs.iter().take(a.check).enumerate() {
            let parents: Vec<BlockKey> = std::iter::once(BlockKey::NONE).chain(keys[..keys.len() - 1].iter().copied()).collect();
            let t = Instant::now();
            let r = c.call(Request::Fetch { peer: a.peer.clone(), keys: encode_keys(keys), parents: encode_keys(&parents), wait_ms: 10_000 })?;
            let ms = t.elapsed().as_secs_f64() * 1e3;
            println!("{{\"op\":\"fetch\",\"seq\":{i},\"reply\":\"{r:?}\",\"ms\":{ms:.1},\"gb_s\":{:.2}}}", gb(keys.len()) / (ms / 1e3));
        }
        return verify(&mut c, &pool, &seqs[..a.check.min(seqs.len())], data_len, gb);
    }

    if a.mode == "probe" {
        for (i, keys) in seqs.iter().enumerate() {
            let r = c.call(Request::Lookup { keys: encode_keys(keys) })?;
            println!("{{\"op\":\"probe\",\"seq\":{i},\"reply\":\"{r:?}\"}}");
        }
        return verify(&mut c, &pool, &seqs[..a.check.min(seqs.len())], data_len, gb);
    }

    let t0 = Instant::now();
    let mut stored = 0usize;
    for keys in &seqs {
        let parents: Vec<BlockKey> = std::iter::once(BlockKey::NONE).chain(keys[..keys.len() - 1].iter().copied()).collect();
        let (slots, _) = c.slots(Request::Store { keys: encode_keys(keys), parents: encode_keys(&parents) })?;
        let mut ok = Vec::new();
        for (k, &s) in keys.iter().zip(&slots) {
            if s >= 0 {
                fill_pattern(unsafe { &mut pool.slot_mut(s as u32)[..data_len] }, *k);
                ok.push(*k);
            }
        }
        stored += ok.len();
        c.call(Request::Commit { keys: encode_keys(&ok), ok: true })?;
    }
    let store_s = t0.elapsed().as_secs_f64();
    println!("{{\"op\":\"store\",\"blocks\":{stored},\"gb\":{:.2},\"s\":{store_s:.2},\"gb_s\":{:.2}}}", gb(stored), gb(stored) / store_s);

    let t1 = Instant::now();
    loop {
        let Reply::Stats(st) = c.call(Request::Stats)? else { bail!("stats") };
        if st.writeback_queue == 0 && st.written_back_blocks + st.writeback_failures >= stored as u64 {
            let s = t1.elapsed().as_secs_f64() + store_s;
            println!(
                "{{\"op\":\"writeback\",\"blocks\":{},\"failures\":{},\"s_since_start\":{s:.2},\"gb_s\":{:.2}}}",
                st.written_back_blocks,
                st.writeback_failures,
                gb(st.written_back_blocks as usize) / s
            );
            println!("{{\"op\":\"stats\",\"stats\":\"{st:?}\"}}");
            break;
        }
        ensure!(t1.elapsed() < Duration::from_secs(600), "write-back did not finish: {st:?}");
        std::thread::sleep(Duration::from_millis(50));
    }
    verify(&mut c, &pool, &seqs[..a.check.min(seqs.len())], data_len, gb)
}

/// Promotes each sequence (from disk when it left the host pool), timing the
/// promotion and checking every block's data.
fn verify(c: &mut Client, pool: &HostPool, seqs: &[Vec<BlockKey>], data_len: usize, gb: impl Fn(usize) -> f64) -> Result<()> {
    for (i, keys) in seqs.iter().enumerate() {
        let before = c.call(Request::Lookup { keys: encode_keys(keys) })?;
        let t = Instant::now();
        let (slots, ready) = c.slots(Request::Acquire { keys: encode_keys(keys), wait_ms: 10_000 })?;
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let bad = keys.iter().zip(&slots).filter(|(k, &s)| s < 0 || !pattern_matches(unsafe { &pool.slot(s as u32)[..data_len] }, **k)).count();
        c.call(Request::Release { keys: encode_keys(keys) })?;
        println!(
            "{{\"op\":\"promote\",\"seq\":{i},\"before\":\"{before:?}\",\"ready\":{ready},\"blocks\":{},\"ms\":{ms:.1},\"gb_s\":{:.2},\"bad_blocks\":{bad}}}",
            keys.len(),
            gb(keys.len()) / (ms / 1e3)
        );
        ensure!(bad == 0, "{bad} blocks missing or corrupt in sequence {i}");
    }
    Ok(())
}
