//! Framing: `[u32 len][u32 flags][u64 req_id][msgpack body]`, little endian,
//! `len` counting body bytes only.
//!
//! Every request carries a client-chosen `req_id` that is unique among the
//! connection's outstanding requests. The server answers with frames that
//! carry the same `req_id` and the `REPLY` flag, in any order relative to
//! other requests: a connection multiplexes many requests and replies may
//! overtake each other. A request answered by several frames (a subscription
//! stream, a held route) sets `MORE` on every frame but the last; a stream
//! that never ends sets `MORE` on every frame. Frames the server sends on its
//! own (session events) carry `EVENT` and `req_id` 0. `FDS` marks a frame
//! whose first byte carries SCM_RIGHTS descriptors (Unix sockets only).
//! Unknown flag bits are a protocol error.

use std::io::{Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;

use serde::de::DeserializeOwned;
use serde::Serialize;

pub const HEADER_LEN: usize = 16;
/// Largest body accepted or produced.
pub const MAX_FRAME: usize = 64 << 20;
/// Most descriptors one frame may carry.
pub const MAX_FDS: usize = 253;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Flags(pub u32);

impl Flags {
    pub const NONE: Flags = Flags(0);
    /// Answers the request with the same `req_id`.
    pub const REPLY: Flags = Flags(1);
    /// More frames follow for this `req_id`.
    pub const MORE: Flags = Flags(2);
    /// Unsolicited server event; `req_id` is 0.
    pub const EVENT: Flags = Flags(4);
    /// SCM_RIGHTS descriptors are attached to the frame's first byte.
    pub const FDS: Flags = Flags(8);
    pub const KNOWN: u32 = 0xf;

    pub fn contains(self, other: Flags) -> bool {
        self.0 & other.0 == other.0
    }

    pub fn is_reply(self) -> bool {
        self.contains(Flags::REPLY)
    }

    pub fn has_more(self) -> bool {
        self.contains(Flags::MORE)
    }

    pub fn is_event(self) -> bool {
        self.contains(Flags::EVENT)
    }
}

impl std::ops::BitOr for Flags {
    type Output = Flags;
    fn bitor(self, o: Flags) -> Flags {
        Flags(self.0 | o.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameHeader {
    pub len: u32,
    pub flags: Flags,
    pub req_id: u64,
}

impl FrameHeader {
    pub fn encode(&self) -> [u8; HEADER_LEN] {
        let mut h = [0u8; HEADER_LEN];
        h[0..4].copy_from_slice(&self.len.to_le_bytes());
        h[4..8].copy_from_slice(&self.flags.0.to_le_bytes());
        h[8..16].copy_from_slice(&self.req_id.to_le_bytes());
        h
    }

    pub fn decode(h: &[u8; HEADER_LEN]) -> Result<Self, FrameError> {
        let len = u32::from_le_bytes(h[0..4].try_into().unwrap());
        let flags = u32::from_le_bytes(h[4..8].try_into().unwrap());
        let req_id = u64::from_le_bytes(h[8..16].try_into().unwrap());
        if len as usize > MAX_FRAME {
            return Err(FrameError::TooLarge(len as usize));
        }
        if flags & !Flags::KNOWN != 0 {
            return Err(FrameError::BadFlags(flags));
        }
        let flags = Flags(flags);
        if flags.is_event() && (flags.is_reply() || req_id != 0) {
            return Err(FrameError::BadFlags(flags.0));
        }
        Ok(FrameHeader { len, flags, req_id })
    }
}

/// A received frame whose body has not been decoded yet, so a reader can
/// route it by `req_id` before choosing the body type.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub flags: Flags,
    pub req_id: u64,
    pub body: Vec<u8>,
}

impl Frame {
    pub fn decode<T: DeserializeOwned>(&self) -> Result<T, FrameError> {
        decode_body(&self.body)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum FrameError {
    #[error("i/o: {0}")]
    Io(#[from] std::io::Error),
    #[error("frame of {0} bytes exceeds the limit")]
    TooLarge(usize),
    #[error("invalid frame flags {0:#x}")]
    BadFlags(u32),
    #[error("connection closed inside a frame")]
    Truncated,
    #[error("encode: {0}")]
    Encode(String),
    #[error("decode: {0}")]
    Decode(String),
    #[error("descriptors: {0}")]
    Fds(String),
}

pub fn encode_body<T: Serialize>(msg: &T) -> Result<Vec<u8>, FrameError> {
    let body = rmp_serde::to_vec_named(msg).map_err(|e| FrameError::Encode(e.to_string()))?;
    if body.len() > MAX_FRAME {
        return Err(FrameError::TooLarge(body.len()));
    }
    Ok(body)
}

pub fn decode_body<T: DeserializeOwned>(body: &[u8]) -> Result<T, FrameError> {
    rmp_serde::from_slice(body).map_err(|e| FrameError::Decode(e.to_string()))
}

/// The bytes of one frame.
pub fn encode_frame<T: Serialize>(flags: Flags, req_id: u64, msg: &T) -> Result<Vec<u8>, FrameError> {
    let body = encode_body(msg)?;
    let header = FrameHeader { len: body.len() as u32, flags, req_id }.encode();
    let mut out = Vec::with_capacity(HEADER_LEN + body.len());
    out.extend_from_slice(&header);
    out.extend_from_slice(&body);
    Ok(out)
}

pub fn write_frame<T: Serialize, W: Write>(w: &mut W, flags: Flags, req_id: u64, msg: &T) -> Result<(), FrameError> {
    w.write_all(&encode_frame(flags, req_id, msg)?)?;
    Ok(())
}

/// Reads one frame; `None` on a clean end of stream before a frame starts.
pub fn read_frame<R: Read>(r: &mut R) -> Result<Option<Frame>, FrameError> {
    let mut h = [0u8; HEADER_LEN];
    match r.read(&mut h[..1]) {
        Ok(0) => return Ok(None),
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => return read_frame(r),
        Err(e) => return Err(e.into()),
    }
    read_exact_or_truncated(r, &mut h[1..])?;
    let header = FrameHeader::decode(&h)?;
    let mut body = vec![0u8; header.len as usize];
    read_exact_or_truncated(r, &mut body)?;
    Ok(Some(Frame { flags: header.flags, req_id: header.req_id, body }))
}

fn read_exact_or_truncated<R: Read>(r: &mut R, buf: &mut [u8]) -> Result<(), FrameError> {
    r.read_exact(buf).map_err(|e| if e.kind() == std::io::ErrorKind::UnexpectedEof { FrameError::Truncated } else { e.into() })
}

/// Incremental decoder for non-blocking readers: push whatever bytes arrived,
/// then pop complete frames.
#[derive(Default)]
pub struct FrameDecoder {
    buf: Vec<u8>,
    start: usize,
}

impl FrameDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, data: &[u8]) {
        if self.start > 0 && self.start == self.buf.len() {
            self.buf.clear();
            self.start = 0;
        }
        self.buf.extend_from_slice(data);
    }

    /// Bytes buffered but not yet returned as frames.
    pub fn pending(&self) -> usize {
        self.buf.len() - self.start
    }

    /// The next complete frame, if any. An error leaves the decoder unusable
    /// (the stream lost framing).
    pub fn next_frame(&mut self) -> Result<Option<Frame>, FrameError> {
        let avail = &self.buf[self.start..];
        if avail.len() < HEADER_LEN {
            return Ok(None);
        }
        let header = FrameHeader::decode(avail[..HEADER_LEN].try_into().unwrap())?;
        let total = HEADER_LEN + header.len as usize;
        if avail.len() < total {
            return Ok(None);
        }
        let body = avail[HEADER_LEN..total].to_vec();
        self.start += total;
        if self.start > (1 << 20) && self.start * 2 > self.buf.len() {
            self.buf.drain(..self.start);
            self.start = 0;
        }
        Ok(Some(Frame { flags: header.flags, req_id: header.req_id, body }))
    }
}

/// Sends a frame with `fds` attached as SCM_RIGHTS to its first byte; the
/// `FDS` flag is set automatically when `fds` is not empty.
pub fn send_frame_with_fds<T: Serialize>(s: &UnixStream, flags: Flags, req_id: u64, msg: &T, fds: &[RawFd]) -> Result<(), FrameError> {
    if fds.len() > MAX_FDS {
        return Err(FrameError::Fds(format!("{} descriptors exceed the limit of {MAX_FDS}", fds.len())));
    }
    let flags = if fds.is_empty() { flags } else { flags | Flags::FDS };
    let data = encode_frame(flags, req_id, msg)?;
    if fds.is_empty() {
        return (&*s).write_all(&data).map_err(Into::into);
    }
    let mut iov = libc::iovec { iov_base: data.as_ptr() as *mut libc::c_void, iov_len: data.len() };
    let fd_bytes = std::mem::size_of_val(fds) as u32;
    let space = unsafe { libc::CMSG_SPACE(fd_bytes) } as usize;
    let mut cbuf = vec![0usize; space.div_ceil(std::mem::size_of::<usize>())];
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cbuf.as_mut_ptr() as *mut libc::c_void;
    msg.msg_controllen = space as _;
    // SAFETY: the control buffer is sized by CMSG_SPACE for exactly `fds`.
    unsafe {
        let c = libc::CMSG_FIRSTHDR(&msg);
        (*c).cmsg_level = libc::SOL_SOCKET;
        (*c).cmsg_type = libc::SCM_RIGHTS;
        (*c).cmsg_len = libc::CMSG_LEN(fd_bytes) as _;
        for (i, &fd) in fds.iter().enumerate() {
            std::ptr::write_unaligned((libc::CMSG_DATA(c) as *mut RawFd).add(i), fd);
        }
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
        (&*s).write_all(&data[n as usize..])?;
    }
    Ok(())
}

/// Receives one frame and any descriptors attached to its first byte. The
/// descriptors are owned (closed on drop, also on every error path).
pub fn recv_frame_with_fds(s: &UnixStream) -> Result<Option<(Frame, Vec<OwnedFd>)>, FrameError> {
    let mut first = [0u8; HEADER_LEN];
    let mut iov = libc::iovec { iov_base: first.as_mut_ptr() as *mut libc::c_void, iov_len: HEADER_LEN };
    let space = unsafe { libc::CMSG_SPACE((MAX_FDS * std::mem::size_of::<RawFd>()) as u32) } as usize;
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
    if n < 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    let mut fds = Vec::new();
    // SAFETY: walks the control messages the kernel wrote into `cbuf`.
    unsafe {
        let mut c = libc::CMSG_FIRSTHDR(&msg);
        while !c.is_null() {
            if (*c).cmsg_level == libc::SOL_SOCKET && (*c).cmsg_type == libc::SCM_RIGHTS {
                let header = libc::CMSG_LEN(0) as usize;
                if ((*c).cmsg_len as usize) < header {
                    return Err(FrameError::Fds("invalid control message".into()));
                }
                let count = ((*c).cmsg_len as usize - header) / std::mem::size_of::<RawFd>();
                for i in 0..count {
                    let raw = std::ptr::read_unaligned((libc::CMSG_DATA(c) as *const RawFd).add(i));
                    fds.push(OwnedFd::from_raw_fd(raw));
                }
            }
            c = libc::CMSG_NXTHDR(&msg, c);
        }
    }
    if n == 0 {
        return Ok(None);
    }
    if msg.msg_flags & libc::MSG_CTRUNC != 0 {
        return Err(FrameError::Fds("descriptor list truncated".into()));
    }
    let mut r = s;
    read_exact_or_truncated(&mut r, &mut first[n as usize..])?;
    let header = FrameHeader::decode(&first)?;
    if !fds.is_empty() && !header.flags.contains(Flags::FDS) {
        return Err(FrameError::Fds("descriptors on a frame without the FDS flag".into()));
    }
    let mut body = vec![0u8; header.len as usize];
    read_exact_or_truncated(&mut r, &mut body)?;
    Ok(Some((Frame { flags: header.flags, req_id: header.req_id, body }, fds)))
}
