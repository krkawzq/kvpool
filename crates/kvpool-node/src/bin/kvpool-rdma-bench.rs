//! RDMA read throughput of the network plane's rail backend (NIXL/UCX),
//! independent of a running daemon.
//!
//! `serve`: register a patterned buffer on every rail and hand its rail
//! metadata to pullers over TCP. `pull`: register a local buffer, load the
//! server's metadata on the paired rails, and keep `--depth` requests of
//! `--batch` slot reads in flight per rail for `--seconds`, then report
//! GB/s per rail and in total and check the bytes read. `loop`: both in
//! one process (one host, e.g. two NICs or UCX over TCP).
//!
//!   kvpool-rdma-bench serve --listen 0.0.0.0:7300 --rails mlx5_0,mlx5_1
//!   kvpool-rdma-bench pull --peer n0:7300 --rails mlx5_0,mlx5_1

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{ensure, Context, Result};
use clap::{Parser, Subcommand};

use kvpool_core::AlignedBuf;
use kvpool_node::net::nixl::NixlRail;
use kvpool_node::net::rails::{RailBackend, ReadOp, Xfer};

#[derive(Parser)]
struct Args {
    #[command(subcommand)]
    mode: Mode,
    /// UCX devices, one rail each (`ucx` lets UCX choose).
    #[arg(long, value_delimiter = ',', global = true, default_value = "ucx")]
    rails: Vec<String>,
    /// Registered buffer size on each side, MiB.
    #[arg(long, global = true, default_value_t = 4096)]
    mib: u64,
    /// Bytes per read (one slot), KiB.
    #[arg(long, global = true, default_value_t = 128)]
    slot_kib: u64,
}

#[derive(Subcommand)]
enum Mode {
    Serve {
        #[arg(long, default_value = "0.0.0.0:7300")]
        listen: String,
    },
    Pull(PullArgs),
    Loop(PullArgs),
}

#[derive(Parser, Clone)]
struct PullArgs {
    #[arg(long, default_value = "127.0.0.1:7300")]
    peer: String,
    #[arg(long, default_value_t = 10.0)]
    seconds: f64,
    /// Requests in flight per rail.
    #[arg(long, default_value_t = 8)]
    depth: usize,
    /// Slot reads per request.
    #[arg(long, default_value_t = 64)]
    batch: usize,
}

fn pattern(off: u64) -> u8 {
    (off.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as u8
}

struct Side {
    buf: AlignedBuf,
    len: u64,
    rails: Vec<Arc<NixlRail>>,
}

fn side(args: &Args, tag: &str, fill: bool) -> Result<Side> {
    let len = args.mib << 20;
    let mut buf = AlignedBuf::new(len as usize);
    if fill {
        for (o, b) in buf.as_mut_slice().iter_mut().enumerate() {
            *b = pattern(o as u64);
        }
    }
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos();
    let mut rails = Vec::new();
    for (i, dev) in args.rails.iter().enumerate() {
        let r = Arc::new(NixlRail::new(&format!("bench-{tag}-{}-{stamp}-{i}", std::process::id()), dev).with_context(|| format!("rail {dev}"))?);
        // SAFETY: the buffer lives as long as the side, which owns the rails.
        unsafe { r.register(buf.as_ptr(), len as usize)? };
        rails.push(r);
    }
    Ok(Side { buf, len, rails })
}

fn write_blob(s: &mut TcpStream, b: &[u8]) -> Result<()> {
    s.write_all(&(b.len() as u32).to_le_bytes())?;
    Ok(s.write_all(b)?)
}

fn read_blob(s: &mut TcpStream) -> Result<Vec<u8>> {
    let mut n = [0u8; 4];
    s.read_exact(&mut n)?;
    let mut b = vec![0u8; u32::from_le_bytes(n) as usize];
    s.read_exact(&mut b)?;
    Ok(b)
}

fn announce(s: &mut TcpStream, side: &Side) -> Result<()> {
    write_blob(s, &(side.buf.as_ptr() as u64).to_le_bytes())?;
    write_blob(s, &side.len.to_le_bytes())?;
    write_blob(s, &(side.rails.len() as u64).to_le_bytes())?;
    for r in &side.rails {
        write_blob(s, &r.metadata()?)?;
    }
    Ok(())
}

fn u64_of(b: &[u8]) -> Result<u64> {
    Ok(u64::from_le_bytes(b.try_into().context("bad integer")?))
}

fn serve(args: &Args, listen: &str) -> Result<()> {
    let side = side(args, "serve", true)?;
    let l = TcpListener::bind(listen)?;
    eprintln!("serving {} MiB on {} rails at {listen}", args.mib, side.rails.len());
    for s in l.incoming() {
        let mut s = s?;
        announce(&mut s, &side)?;
        eprintln!("announced to {}", s.peer_addr()?);
    }
    Ok(())
}

fn pull(args: &Args, p: &PullArgs) -> Result<()> {
    let local = side(args, "pull", false)?;
    let mut s = TcpStream::connect(&p.peer)?;
    let base = u64_of(&read_blob(&mut s)?)?;
    let len = u64_of(&read_blob(&mut s)?)?;
    let n = u64_of(&read_blob(&mut s)?)? as usize;
    let mut remotes = Vec::new();
    for i in 0..n.min(local.rails.len()) {
        remotes.push(local.rails[i].connect(&read_blob(&mut s)?)?);
    }
    ensure!(!remotes.is_empty(), "no paired rails");
    let slot = args.slot_kib << 10;
    let slots = len.min(local.len) / slot;
    ensure!(slots >= (remotes.len() * p.depth * p.batch) as u64, "buffer too small for rails x depth x batch slots");
    let until = Instant::now() + Duration::from_secs_f64(p.seconds);
    let t0 = Instant::now();
    let local_base = local.buf.as_ptr() as u64;
    let results: Vec<Result<u64>> = std::thread::scope(|sc| {
        let hs: Vec<_> = remotes
            .iter()
            .enumerate()
            .map(|(r, remote)| {
                let rail = local.rails[r].clone();
                sc.spawn(move || -> Result<u64> {
                    // Destination windows of `batch` slots, one per request
                    // in flight; windows of different rails do not overlap
                    // as long as the buffer holds rails * depth windows.
                    let mut free: Vec<u64> = (0..p.depth as u64).map(|w| (r as u64 * p.depth as u64 + w) * p.batch as u64).collect();
                    let mut inflight: Vec<(Box<dyn Xfer>, u64)> = Vec::new();
                    let (mut bytes, mut next) = (0u64, r as u64 * 7919);
                    loop {
                        while Instant::now() < until {
                            let Some(window) = free.pop() else { break };
                            let ops: Vec<ReadOp> = (0..p.batch as u64)
                                .map(|j| {
                                    let src = (next + j * 31) % slots;
                                    let dst = (window + j) % slots;
                                    ReadOp { remote: base + src * slot, local: local_base + dst * slot, len: slot }
                                })
                                .collect();
                            next += p.batch as u64;
                            // SAFETY: the window is this request's alone until
                            // it is released; the source stays registered
                            // while the server runs.
                            let x = unsafe { rail.post(remote, &ops)? };
                            inflight.push((x, window));
                        }
                        if inflight.is_empty() {
                            return Ok(bytes);
                        }
                        let mut i = 0;
                        while i < inflight.len() {
                            if inflight[i].0.poll()? {
                                let (x, window) = inflight.swap_remove(i);
                                x.release()?;
                                bytes += p.batch as u64 * slot;
                                free.push(window);
                            } else {
                                i += 1;
                            }
                        }
                    }
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("rail thread panicked")).collect()
    });
    let secs = t0.elapsed().as_secs_f64();
    let mut total = 0;
    for (r, res) in results.into_iter().enumerate() {
        let b = res.with_context(|| format!("rail {}", args.rails[r]))?;
        total += b;
        println!("rail {:<10} {:>8.2} GB/s", args.rails[r], b as f64 / secs / 1e9);
    }
    println!("total {:>8.2} GB/s over {:.1} s ({} KiB reads, {} per request, depth {})", total as f64 / secs / 1e9, secs, args.slot_kib, p.batch, p.depth);
    // A short verification read: slot k of the source into slot k locally.
    let check = slots.min(256);
    let ops: Vec<ReadOp> = (0..check).map(|k| ReadOp { remote: base + k * slot, local: local_base + k * slot, len: slot }).collect();
    let mut x = unsafe { local.rails[0].post(&remotes[0], &ops)? };
    let t = Instant::now();
    while !x.poll()? {
        ensure!(t.elapsed() < Duration::from_secs(10), "verification read timed out");
    }
    x.release()?;
    let buf = local.buf.as_slice();
    for k in 0..check {
        for o in [k * slot, (k + 1) * slot - 1] {
            ensure!(buf[o as usize] == pattern(o), "byte {o} differs after the read");
        }
    }
    println!("verified {check} slots");
    for (r, id) in remotes.iter().enumerate() {
        local.rails[r].disconnect(id);
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    match &args.mode {
        Mode::Serve { listen } => serve(&args, listen),
        Mode::Pull(p) => pull(&args, p),
        Mode::Loop(p) => {
            let l = TcpListener::bind("127.0.0.1:0")?;
            let addr = l.local_addr()?.to_string();
            let server = side(&args, "loop", true)?;
            let t = std::thread::spawn(move || -> Result<Side> {
                let (mut s, _) = l.accept()?;
                announce(&mut s, &server)?;
                Ok(server)
            });
            let p = PullArgs { peer: addr, ..p.clone() };
            let r = pull(&args, &p);
            let server = t.join().expect("server thread panicked")?;
            drop(server);
            r
        }
    }
}
