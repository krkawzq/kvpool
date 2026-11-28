//! NIXL rail backend (feature `nixl`): one NIXL agent with a UCX backend per
//! rail, pinned to one device (`device_list`), because a single UCX context
//! spreads traffic over only about two NICs. The rail name `ucx` leaves the
//! device choice to UCX (TCP or shared memory on hosts without RDMA NICs),
//! which is how CPU-only tests exercise a real transfer.
//!
//! The host pool is registered once per rail at start-up and a peer's
//! metadata is loaded once per connection (reference counted). Descriptor
//! lists are pooled per rail and refilled for each request, so a pull
//! allocates no NIXL descriptor objects. Declarations follow
//! `src/bindings/rust/wrapper.h` of NIXL v1.5.0 (`libnixl_capi`).
#![cfg(feature = "nixl")]

use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Result};
use parking_lot::Mutex;
use tracing::error;

use super::rails::{RailBackend, ReadOp, RemoteId, UnprovenDma, Xfer};

#[allow(non_camel_case_types)]
mod ffi {
    use std::ffi::{c_char, c_int, c_uint, c_void};

    pub type status = c_int;
    pub const SUCCESS: status = 0;
    pub const IN_PROG: status = 1;
    pub const MEM_DRAM: c_int = 0;
    pub const OP_READ: c_int = 0;
    pub const SYNC_STRICT: c_int = 1;

    pub type agent = *mut c_void;
    pub type params = *mut c_void;
    pub type backend = *mut c_void;
    pub type reg_dlist = *mut c_void;
    pub type xfer_dlist = *mut c_void;
    pub type xfer_req = *mut c_void;
    pub type opt_args = *mut c_void;

    #[repr(C)]
    pub struct agent_config {
        pub enable_prog_thread: bool,
        pub enable_listen_thread: bool,
        pub listen_port: c_int,
        pub thread_sync: c_int,
        pub num_workers: c_uint,
        pub pthr_delay_us: u64,
        pub lthr_delay_us: u64,
        pub capture_telemetry: bool,
    }

    #[link(name = "nixl_capi")]
    extern "C" {
        pub fn nixl_capi_create_configured_agent(name: *const c_char, cfg: *const agent_config, out: *mut agent) -> status;
        pub fn nixl_capi_destroy_agent(a: agent) -> status;
        pub fn nixl_capi_create_params(out: *mut params) -> status;
        pub fn nixl_capi_params_add(p: params, key: *const c_char, value: *const c_char) -> status;
        pub fn nixl_capi_destroy_params(p: params) -> status;
        pub fn nixl_capi_create_backend(a: agent, plugin: *const c_char, p: params, out: *mut backend) -> status;
        pub fn nixl_capi_destroy_backend(b: backend) -> status;
        pub fn nixl_capi_create_reg_dlist(mem: c_int, out: *mut reg_dlist) -> status;
        pub fn nixl_capi_reg_dlist_add_desc(d: reg_dlist, addr: usize, len: usize, dev: u64, meta: *const c_void, meta_len: usize) -> status;
        pub fn nixl_capi_destroy_reg_dlist(d: reg_dlist) -> status;
        pub fn nixl_capi_register_mem(a: agent, d: reg_dlist, o: opt_args) -> status;
        pub fn nixl_capi_deregister_mem(a: agent, d: reg_dlist, o: opt_args) -> status;
        pub fn nixl_capi_get_local_md(a: agent, data: *mut *mut c_void, len: *mut usize) -> status;
        pub fn nixl_capi_load_remote_md(a: agent, data: *const c_void, len: usize, name: *mut *mut c_char) -> status;
        pub fn nixl_capi_invalidate_remote_md(a: agent, name: *const c_char) -> status;
        pub fn nixl_capi_create_xfer_dlist(mem: c_int, out: *mut xfer_dlist) -> status;
        pub fn nixl_capi_xfer_dlist_add_desc(d: xfer_dlist, addr: usize, len: usize, dev: u64) -> status;
        pub fn nixl_capi_xfer_dlist_clear(d: xfer_dlist) -> status;
        pub fn nixl_capi_destroy_xfer_dlist(d: xfer_dlist) -> status;
        pub fn nixl_capi_create_xfer_req(
            a: agent,
            op: c_int,
            local: xfer_dlist,
            remote: xfer_dlist,
            remote_agent: *const c_char,
            out: *mut xfer_req,
            o: opt_args,
        ) -> status;
        pub fn nixl_capi_post_xfer_req(a: agent, r: xfer_req, o: opt_args) -> status;
        pub fn nixl_capi_get_xfer_status(a: agent, r: xfer_req) -> status;
        pub fn nixl_capi_release_xfer_req(a: agent, r: xfer_req) -> status;
        pub fn nixl_capi_destroy_xfer_req(r: xfer_req) -> status;
    }
}

fn check(what: &str, st: ffi::status) -> Result<()> {
    if st != ffi::SUCCESS {
        bail!("{what} failed with NIXL status {st}");
    }
    Ok(())
}

/// An agent handle; destroyed when the last request and the rail drop it.
struct AgentHandle(ffi::agent);

// SAFETY: agents are created with strict thread synchronisation, so NIXL
// serialises calls made from different threads.
unsafe impl Send for AgentHandle {}
unsafe impl Sync for AgentHandle {}

impl Drop for AgentHandle {
    fn drop(&mut self) {
        let st = unsafe { ffi::nixl_capi_destroy_agent(self.0) };
        if st != ffi::SUCCESS {
            error!(status = st, "NIXL agent teardown failed");
        }
    }
}

struct Dlist(ffi::xfer_dlist);

// SAFETY: a descriptor list is plain data owned by one user at a time (it
// sits in the pool or in the hands of one `post`).
unsafe impl Send for Dlist {}

impl Dlist {
    fn new() -> Result<Dlist> {
        let mut d = std::ptr::null_mut();
        check("create xfer dlist", unsafe { ffi::nixl_capi_create_xfer_dlist(ffi::MEM_DRAM, &mut d) })?;
        Ok(Dlist(d))
    }

    fn fill(&mut self, addrs: impl Iterator<Item = (u64, u64)>) -> Result<()> {
        check("clear xfer dlist", unsafe { ffi::nixl_capi_xfer_dlist_clear(self.0) })?;
        for (addr, len) in addrs {
            check("add descriptor", unsafe { ffi::nixl_capi_xfer_dlist_add_desc(self.0, addr as usize, len as usize, 0) })?;
        }
        Ok(())
    }
}

impl Drop for Dlist {
    fn drop(&mut self) {
        unsafe { ffi::nixl_capi_destroy_xfer_dlist(self.0) };
    }
}

/// One rail: a NIXL agent with a UCX backend on one device.
pub struct NixlRail {
    device: String,
    agent: Arc<AgentHandle>,
    /// Loaded remote agents: connections using each and its metadata.
    remotes: Mutex<HashMap<String, (usize, Vec<u8>)>>,
    /// Reusable `(local, remote)` descriptor lists.
    dlists: Mutex<Vec<(Dlist, Dlist)>>,
}

impl NixlRail {
    /// `device` is an IB device such as `mlx5_0` (a `:port` suffix is
    /// dropped; NIXL picks the port), or `ucx` to let UCX choose.
    pub fn new(agent_name: &str, device: &str) -> Result<NixlRail> {
        let cname = CString::new(agent_name)?;
        let plugin = CString::new("UCX")?;
        let cfg = ffi::agent_config {
            enable_prog_thread: true,
            enable_listen_thread: false,
            listen_port: 0,
            thread_sync: ffi::SYNC_STRICT,
            num_workers: 1,
            // The progress thread's poll() timeout; it still wakes at once on
            // UCX events, and zero would spin a core per rail.
            pthr_delay_us: 1_000,
            lthr_delay_us: 100_000,
            capture_telemetry: false,
        };
        let mut raw = std::ptr::null_mut();
        check("create agent", unsafe { ffi::nixl_capi_create_configured_agent(cname.as_ptr(), &cfg, &mut raw) })?;
        let agent = Arc::new(AgentHandle(raw));
        let mut params = std::ptr::null_mut();
        check("create params", unsafe { ffi::nixl_capi_create_params(&mut params) })?;
        let nic = device.split(':').next().unwrap_or(device);
        let added = if nic == "ucx" {
            ffi::SUCCESS
        } else {
            let (key, value) = (CString::new("device_list")?, CString::new(nic)?);
            unsafe { ffi::nixl_capi_params_add(params, key.as_ptr(), value.as_ptr()) }
        };
        let mut backend = std::ptr::null_mut();
        let created = if added == ffi::SUCCESS { unsafe { ffi::nixl_capi_create_backend(agent.0, plugin.as_ptr(), params, &mut backend) } } else { added };
        unsafe { ffi::nixl_capi_destroy_params(params) };
        if !backend.is_null() {
            // The agent owns the engine; this is only the C API's handle.
            unsafe { ffi::nixl_capi_destroy_backend(backend) };
        }
        check("set device_list", added)?;
        check("create UCX backend", created)?;
        Ok(NixlRail { device: device.to_string(), agent, remotes: Mutex::new(HashMap::new()), dlists: Mutex::new(Vec::new()) })
    }

    unsafe fn memory_op(
        &self,
        base: *mut u8,
        len: usize,
        op: unsafe extern "C" fn(ffi::agent, ffi::reg_dlist, ffi::opt_args) -> ffi::status,
        name: &str,
    ) -> Result<()> {
        let mut d = std::ptr::null_mut();
        check("create reg dlist", unsafe { ffi::nixl_capi_create_reg_dlist(ffi::MEM_DRAM, &mut d) })?;
        let added = unsafe { ffi::nixl_capi_reg_dlist_add_desc(d, base as usize, len, 0, std::ptr::null(), 0) };
        let result = if added == ffi::SUCCESS { unsafe { op(self.agent.0, d, std::ptr::null_mut()) } } else { added };
        unsafe { ffi::nixl_capi_destroy_reg_dlist(d) };
        check(name, result)
    }
}

impl RailBackend for NixlRail {
    fn device(&self) -> &str {
        &self.device
    }

    unsafe fn register(&self, base: *mut u8, len: usize) -> Result<()> {
        unsafe { self.memory_op(base, len, ffi::nixl_capi_register_mem, "register memory") }
    }

    unsafe fn deregister(&self, base: *mut u8, len: usize) -> Result<()> {
        unsafe { self.memory_op(base, len, ffi::nixl_capi_deregister_mem, "deregister memory") }
    }

    fn metadata(&self) -> Result<Vec<u8>> {
        let mut data: *mut c_void = std::ptr::null_mut();
        let mut len = 0usize;
        check("get local metadata", unsafe { ffi::nixl_capi_get_local_md(self.agent.0, &mut data, &mut len) })?;
        ensure!(!data.is_null() && len <= isize::MAX as usize, "invalid NIXL metadata buffer");
        let out = unsafe { std::slice::from_raw_parts(data as *const u8, len) }.to_vec();
        unsafe { libc::free(data) };
        Ok(out)
    }

    fn connect(&self, metadata: &[u8]) -> Result<RemoteId> {
        let mut remotes = self.remotes.lock();
        if let Some((name, entry)) = remotes.iter_mut().find(|(_, e)| e.1 == metadata) {
            entry.0 += 1;
            return Ok(Arc::from(name.as_str()));
        }
        let mut name: *mut c_char = std::ptr::null_mut();
        let st = unsafe { ffi::nixl_capi_load_remote_md(self.agent.0, metadata.as_ptr() as *const c_void, metadata.len(), &mut name) };
        check("load remote metadata", st)?;
        ensure!(!name.is_null(), "NIXL returned a null remote name");
        let s = unsafe { CStr::from_ptr(name) }.to_string_lossy().into_owned();
        unsafe { libc::free(name as *mut c_void) };
        remotes.entry(s.clone()).or_insert_with(|| (0, metadata.to_vec())).0 += 1;
        Ok(Arc::from(s))
    }

    fn disconnect(&self, remote: &RemoteId) {
        let mut remotes = self.remotes.lock();
        let Some(entry) = remotes.get_mut(&**remote) else { return };
        entry.0 -= 1;
        if entry.0 == 0 {
            remotes.remove(&**remote);
            if let Ok(c) = CString::new(&**remote) {
                unsafe { ffi::nixl_capi_invalidate_remote_md(self.agent.0, c.as_ptr()) };
            }
        }
    }

    unsafe fn post(&self, remote: &RemoteId, ops: &[ReadOp]) -> Result<Box<dyn Xfer>> {
        let peer = CString::new(&**remote)?;
        let (mut local, mut far) = match self.dlists.lock().pop() {
            Some(pair) => pair,
            None => (Dlist::new()?, Dlist::new()?),
        };
        let made = local.fill(ops.iter().map(|o| (o.local, o.len))).and_then(|_| far.fill(ops.iter().map(|o| (o.remote, o.len)))).and_then(|_| {
            let mut req = std::ptr::null_mut();
            let st = unsafe { ffi::nixl_capi_create_xfer_req(self.agent.0, ffi::OP_READ, local.0, far.0, peer.as_ptr(), &mut req, std::ptr::null_mut()) };
            check("create transfer", st).map(|_| req)
        });
        // The request holds its own copy of the descriptors.
        self.dlists.lock().push((local, far));
        let req = made?;
        let st = unsafe { ffi::nixl_capi_post_xfer_req(self.agent.0, req, std::ptr::null_mut()) };
        let xfer = NixlXfer { agent: self.agent.clone(), req, completed: st == ffi::SUCCESS };
        if st != ffi::SUCCESS && st != ffi::IN_PROG {
            // UCX posts descriptors individually. On error it can free a
            // pending request without flushing previously posted reads.
            return Err(xfer.retain(format!("post transfer failed with NIXL status {st}")));
        }
        Ok(Box::new(xfer))
    }
}

struct NixlXfer {
    agent: Arc<AgentHandle>,
    req: ffi::xfer_req,
    completed: bool,
}

impl NixlXfer {
    fn retain(self, reason: String) -> anyhow::Error {
        std::mem::forget(self);
        UnprovenDma(reason).into()
    }
}

// SAFETY: see `AgentHandle`; the request is used by one thread at a time.
unsafe impl Send for NixlXfer {}

impl Xfer for NixlXfer {
    fn poll(&mut self) -> Result<bool> {
        if self.completed {
            return Ok(true);
        }
        match unsafe { ffi::nixl_capi_get_xfer_status(self.agent.0, self.req) } {
            ffi::SUCCESS => {
                self.completed = true;
                Ok(true)
            }
            ffi::IN_PROG => Ok(false),
            st => Err(UnprovenDma(format!("transfer failed with NIXL status {st}")).into()),
        }
    }

    fn release(self: Box<Self>) -> Result<()> {
        // Releasing a handle reports cleanup status. Only a successful
        // transfer status proves that UCX completed the endpoint flush.
        let deadline = Instant::now() + Duration::from_secs(1);
        if !self.completed {
            loop {
                match unsafe { ffi::nixl_capi_get_xfer_status(self.agent.0, self.req) } {
                    ffi::SUCCESS => break,
                    ffi::IN_PROG if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(1)),
                    st => return Err((*self).retain(format!("transfer completion unconfirmed with NIXL status {st}"))),
                }
            }
        }
        let st = unsafe { ffi::nixl_capi_release_xfer_req(self.agent.0, self.req) };
        if st != ffi::SUCCESS {
            return Err((*self).retain(format!("release transfer failed with NIXL status {st}")));
        }
        unsafe { ffi::nixl_capi_destroy_xfer_req(self.req) };
        Ok(())
    }
}
