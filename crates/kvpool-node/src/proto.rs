//! Control protocol between the daemon and its clients.
//!
//! Frames are a little-endian u32 length followed by a MessagePack map.
//! Requests are tagged by `op`, replies by `kind`. Block keys travel as one
//! byte string of 16-byte little-endian keys, which keeps large requests
//! cheap to encode on both sides. The reply to `hello` carries the host pool
//! memfd as SCM_RIGHTS ancillary data.

use std::io::{Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;

use anyhow::{bail, Context, Result};
use kvpool_core::BlockKey;
use serde::{Deserialize, Serialize};

pub const MAX_FRAME: usize = 64 << 20;

#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Request {
    Hello {
        client: String,
    },
    Lookup {
        #[serde(with = "serde_bytes")]
        keys: Vec<u8>,
    },
    /// Pin blocks for reading and start bringing disk-only blocks into the
    /// host pool. With `wait_ms` > 0 the reply waits up to that long for them.
    Acquire {
        #[serde(with = "serde_bytes")]
        keys: Vec<u8>,
        #[serde(default)]
        wait_ms: u32,
    },
    /// Report which of the blocks are in the host pool now, without pinning.
    Poll {
        #[serde(with = "serde_bytes")]
        keys: Vec<u8>,
    },
    Release {
        #[serde(with = "serde_bytes")]
        keys: Vec<u8>,
    },
    /// Reserve host slots for new blocks; `parents` is parallel to `keys`.
    Store {
        #[serde(with = "serde_bytes")]
        keys: Vec<u8>,
        #[serde(with = "serde_bytes")]
        parents: Vec<u8>,
    },
    /// Publish (or abandon) stored blocks once their data is in the slots.
    Commit {
        #[serde(with = "serde_bytes")]
        keys: Vec<u8>,
        ok: bool,
    },
    Touch {
        #[serde(with = "serde_bytes")]
        keys: Vec<u8>,
    },
    Stats,
    TakeEvents,
    /// Peer daemons: exchange RDMA metadata (one blob per rail) and pool geometry.
    NetHello {
        node: String,
    },
    /// Peer daemons: stream this node's block presence (a snapshot, then
    /// changes) as `dir_delta` frames for the rest of the connection.
    Subscribe {
        node: String,
    },
    /// Copy blocks from the host pool of the daemon at `peer` (`host:port`)
    /// into this node's host pool, where they are published as ordinary
    /// blocks. Returns at once unless `wait_ms` > 0; blocks in flight count
    /// as hits for `lookup`.
    Fetch {
        peer: String,
        #[serde(with = "serde_bytes")]
        keys: Vec<u8>,
        #[serde(with = "serde_bytes")]
        parents: Vec<u8>,
        #[serde(default)]
        wait_ms: u32,
    },
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Reply {
    Hello {
        session: u64,
        slot_bytes: u64,
        nslots: u32,
        data_len: u32,
        header_bytes: u32,
        fingerprint: u64,
    },
    Lookup {
        hits: u32,
        host_hits: u32,
    },
    /// Host slot of each block (-1 when not available) and the count of
    /// leading blocks that are available.
    Slots {
        slots: Vec<i64>,
        ready_prefix: u32,
    },
    Ok,
    Stats(Stats),
    Events {
        events: Vec<EventMsg>,
    },
    NetHello {
        node: String,
        rails: Vec<serde_bytes::ByteBuf>,
        base: u64,
        slot_bytes: u64,
        nslots: u32,
    },
    /// Blocks that gained (`present`) or lost (`absent`) their last usable
    /// copy on the sending node. `snapshot_done` marks the end of the initial
    /// snapshot.
    DirDelta {
        #[serde(with = "serde_bytes")]
        present: Vec<u8>,
        #[serde(with = "serde_bytes")]
        absent: Vec<u8>,
        snapshot_done: bool,
    },
    /// Blocks copied (or being copied) by a `fetch`, and how many of the
    /// leading ones have a finished copy on this node when the reply is sent.
    Fetched {
        started: u32,
        ready_prefix: u32,
    },
    Error {
        message: String,
    },
}

#[derive(Debug, Default, Clone, Deserialize, Serialize)]
pub struct Stats {
    pub blocks: u64,
    pub host_used: u32,
    pub host_capacity: u32,
    pub disk_used: u32,
    pub disk_capacity: u32,
    pub writeback_queue: u64,
    pub promoted_blocks: u64,
    pub promote_failures: u64,
    pub written_back_blocks: u64,
    pub writeback_failures: u64,
    pub fetched_blocks: u64,
    pub fetch_failures: u64,
    /// Blocks other nodes hold, as known from their subscriptions.
    pub directory_entries: u64,
    /// Lookups that started a pull from a peer.
    pub auto_fetches: u64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct EventMsg {
    pub stored: bool,
    /// "host" or "disk".
    pub tier: String,
    pub dev: u8,
    #[serde(with = "serde_bytes")]
    pub key: Vec<u8>,
    #[serde(with = "serde_bytes")]
    pub parent: Vec<u8>,
}

pub fn decode_keys(bytes: &[u8]) -> Result<Vec<BlockKey>> {
    if bytes.len() % 16 != 0 {
        bail!("key bytes length {} is not a multiple of 16", bytes.len());
    }
    Ok(bytes.chunks_exact(16).map(|c| BlockKey(u128::from_le_bytes(c.try_into().unwrap()))).collect())
}

pub fn encode_keys(keys: &[BlockKey]) -> Vec<u8> {
    keys.iter().flat_map(|k| k.0.to_le_bytes()).collect()
}

pub fn read_frame<T: for<'de> Deserialize<'de>, S: Read>(s: &mut S) -> Result<Option<T>> {
    let mut len = [0u8; 4];
    match s.read_exact(&mut len[..1]) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e.into()),
    }
    s.read_exact(&mut len[1..])?;
    let n = u32::from_le_bytes(len) as usize;
    if n > MAX_FRAME {
        bail!("frame of {n} bytes exceeds the limit");
    }
    let mut buf = vec![0u8; n];
    s.read_exact(&mut buf)?;
    Ok(Some(rmp_serde::from_slice(&buf).context("decode frame")?))
}

/// Writes one frame; `fd` (Unix sockets only) is attached as SCM_RIGHTS.
pub fn write_frame<T: Serialize, S: Write + AsRawFd>(s: &mut S, msg: &T, fd: Option<RawFd>) -> Result<()> {
    let body = rmp_serde::to_vec_named(msg)?;
    anyhow::ensure!(body.len() <= MAX_FRAME, "outgoing frame exceeds the limit");
    let mut frame = Vec::with_capacity(4 + body.len());
    frame.extend_from_slice(&(body.len() as u32).to_le_bytes());
    frame.extend_from_slice(&body);
    match fd {
        None => s.write_all(&frame)?,
        Some(fd) => send_with_fd(s, &frame, fd)?,
    }
    Ok(())
}

/// Sends `data` with `fd` attached to its first byte.
fn send_with_fd<S: Write + AsRawFd>(s: &mut S, data: &[u8], fd: RawFd) -> Result<()> {
    let mut iov = libc::iovec { iov_base: data.as_ptr() as *mut libc::c_void, iov_len: data.len() };
    let space = unsafe { libc::CMSG_SPACE(std::mem::size_of::<RawFd>() as u32) } as usize;
    let mut cbuf = vec![0usize; space.div_ceil(std::mem::size_of::<usize>())];
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cbuf.as_mut_ptr() as *mut libc::c_void;
    msg.msg_controllen = space as _;
    unsafe {
        let c = libc::CMSG_FIRSTHDR(&msg);
        (*c).cmsg_level = libc::SOL_SOCKET;
        (*c).cmsg_type = libc::SCM_RIGHTS;
        (*c).cmsg_len = libc::CMSG_LEN(std::mem::size_of::<RawFd>() as u32) as _;
        std::ptr::write_unaligned(libc::CMSG_DATA(c) as *mut RawFd, fd);
    }
    let n = loop {
        let n = unsafe { libc::sendmsg(s.as_raw_fd(), &msg, libc::MSG_NOSIGNAL) };
        if n >= 0 || std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
            break n;
        }
    };
    if n < 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    if (n as usize) < data.len() {
        s.write_all(&data[n as usize..])?;
    }
    Ok(())
}

/// Receives one frame whose first byte may carry a file descriptor.
pub fn read_frame_with_fd<T: for<'de> Deserialize<'de>>(s: &mut UnixStream) -> Result<(T, Option<OwnedFd>)> {
    let mut first = [0u8; 4];
    let mut iov = libc::iovec { iov_base: first.as_mut_ptr() as *mut libc::c_void, iov_len: 4 };
    let space = unsafe { libc::CMSG_SPACE(std::mem::size_of::<RawFd>() as u32) } as usize;
    let mut cbuf = vec![0usize; space.div_ceil(std::mem::size_of::<usize>())];
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cbuf.as_mut_ptr() as *mut libc::c_void;
    msg.msg_controllen = space as _;
    let n = loop {
        let n = unsafe { libc::recvmsg(s.as_raw_fd(), &mut msg, libc::MSG_CMSG_CLOEXEC) };
        if n >= 0 || std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
            break n;
        }
    };
    if n <= 0 {
        bail!("connection closed while waiting for reply: {}", std::io::Error::last_os_error());
    }
    let mut fds = Vec::new();
    unsafe {
        let mut c = libc::CMSG_FIRSTHDR(&msg);
        while !c.is_null() {
            if (*c).cmsg_level == libc::SOL_SOCKET && (*c).cmsg_type == libc::SCM_RIGHTS {
                let header = libc::CMSG_LEN(0) as usize;
                anyhow::ensure!((*c).cmsg_len as usize >= header, "invalid descriptor control message");
                let count = ((*c).cmsg_len as usize - header) / std::mem::size_of::<RawFd>();
                for i in 0..count {
                    let raw = std::ptr::read_unaligned((libc::CMSG_DATA(c) as *const RawFd).add(i));
                    fds.push(OwnedFd::from_raw_fd(raw));
                }
            }
            c = libc::CMSG_NXTHDR(&msg, c);
        }
    }
    anyhow::ensure!(msg.msg_flags & libc::MSG_CTRUNC == 0 && fds.len() <= 1, "truncated or multiple file descriptors");
    s.read_exact(&mut first[n as usize..])?;
    let len = u32::from_le_bytes(first) as usize;
    anyhow::ensure!(len <= MAX_FRAME, "frame of {len} bytes exceeds the limit");
    let mut buf = vec![0u8; len];
    s.read_exact(&mut buf)?;
    Ok((rmp_serde::from_slice(&buf)?, fds.pop()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn received_descriptors_are_owned_and_close_on_bad_frames() {
        let pool = kvpool_core::hostpool::HostPool::create("frame-test", 4096, 1, 1).unwrap();
        let (mut tx, mut rx) = UnixStream::pair().unwrap();
        write_frame(&mut tx, &Reply::Ok, Some(pool.fd())).unwrap();
        let (reply, fd) = read_frame_with_fd::<Reply>(&mut rx).unwrap();
        assert!(matches!(reply, Reply::Ok));
        let fd = fd.unwrap();
        assert_ne!(unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_GETFD) } & libc::FD_CLOEXEC, 0);

        for frame in [vec![1, 0, 0, 0, 0xc1], (MAX_FRAME as u32 + 1).to_le_bytes().to_vec(), vec![1, 0]] {
            let mut pipe = [-1; 2];
            assert_eq!(unsafe { libc::pipe2(pipe.as_mut_ptr(), libc::O_NONBLOCK | libc::O_CLOEXEC) }, 0);
            let reader = unsafe { OwnedFd::from_raw_fd(pipe[0]) };
            let writer = unsafe { OwnedFd::from_raw_fd(pipe[1]) };
            let (mut tx, mut rx) = UnixStream::pair().unwrap();
            send_with_fd(&mut tx, &frame, writer.as_raw_fd()).unwrap();
            drop(writer);
            drop(tx);
            assert!(read_frame_with_fd::<Reply>(&mut rx).is_err());
            let mut byte = 0u8;
            // EOF proves the received write end was closed on the error path.
            assert_eq!(unsafe { libc::read(reader.as_raw_fd(), (&mut byte as *mut u8).cast(), 1) }, 0);
        }
    }

    #[test]
    fn partial_headers_are_errors_and_only_clean_eof_is_none() {
        assert!(read_frame::<Reply, _>(&mut &b""[..]).unwrap().is_none());
        assert!(read_frame::<Reply, _>(&mut &b"\x01\x00"[..]).is_err());
        assert!(read_frame::<Reply, _>(&mut &(MAX_FRAME as u32 + 1).to_le_bytes()[..]).is_err());
    }
}
