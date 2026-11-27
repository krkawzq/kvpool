//! Minimal safe wrapper over the NIXL C API (`libnixl_capi`, NIXL 1.5) for
//! host-to-host RDMA reads with the UCX backend.
//!
//! The daemon creates one agent per network rail, each with a UCX backend
//! pinned to one NIC (`device_list`), because a single UCX context spreads
//! traffic over only about two rails. Declarations follow
//! `src/bindings/rust/wrapper.h` of NIXL v1.5.0.

use std::ffi::{c_char, c_void, CStr, CString};

use anyhow::{bail, Result};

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
        pub fn nixl_capi_get_local_md(a: agent, data: *mut *mut c_void, len: *mut usize) -> status;
        pub fn nixl_capi_load_remote_md(a: agent, data: *const c_void, len: usize, name: *mut *mut c_char) -> status;
        pub fn nixl_capi_create_xfer_dlist(mem: c_int, out: *mut xfer_dlist) -> status;
        pub fn nixl_capi_xfer_dlist_add_desc(d: xfer_dlist, addr: usize, len: usize, dev: u64) -> status;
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

/// One NIXL agent with a UCX backend on one NIC.
pub struct Agent {
    raw: ffi::agent,
    pub name: String,
    /// Identical metadata may be reused while earlier pulls are still active.
    remote_metadata: parking_lot::Mutex<std::collections::HashMap<Vec<u8>, String>>,
}

// The agent is created with strict thread synchronisation, so NIXL serialises
// calls made from different threads.
unsafe impl Send for Agent {}
unsafe impl Sync for Agent {}

impl Agent {
    /// `device` is an IB device name such as `mlx5_0`; NIXL appends the port.
    pub fn new(name: &str, device: &str) -> Result<Agent> {
        let device = device.split(':').next().unwrap_or(device);
        Self::with_device(name, Some(device))
    }

    #[cfg(test)]
    pub(crate) fn tcp_for_test(name: &str) -> Result<Agent> {
        Self::with_device(name, None)
    }

    fn with_device(name: &str, device: Option<&str>) -> Result<Agent> {
        let cname = CString::new(name)?;
        let plugin = CString::new("UCX")?;
        let cfg = ffi::agent_config {
            enable_prog_thread: true,
            enable_listen_thread: false,
            listen_port: 0,
            thread_sync: ffi::SYNC_STRICT,
            num_workers: 1,
            // NIXL turns this into the progress thread's poll() timeout (rounded
            // up to whole ms). The thread still wakes at once on UCX events;
            // zero would make it spin on poll(timeout=0) and burn a core per rail.
            pthr_delay_us: 1_000,
            lthr_delay_us: 100_000,
            capture_telemetry: false,
        };
        let mut raw = std::ptr::null_mut();
        check("create agent", unsafe { ffi::nixl_capi_create_configured_agent(cname.as_ptr(), &cfg, &mut raw) })?;
        let agent = Agent { raw, name: name.to_string(), remote_metadata: Default::default() };
        let mut params = std::ptr::null_mut();
        check("create params", unsafe { ffi::nixl_capi_create_params(&mut params) })?;
        let added = if let Some(device) = device {
            let (key, value) = (CString::new("device_list")?, CString::new(device)?);
            unsafe { ffi::nixl_capi_params_add(params, key.as_ptr(), value.as_ptr()) }
        } else { ffi::SUCCESS };
        let mut backend = std::ptr::null_mut();
        let created = unsafe { ffi::nixl_capi_create_backend(agent.raw, plugin.as_ptr(), params, &mut backend) };
        unsafe { ffi::nixl_capi_destroy_params(params) };
        if !backend.is_null() {
            // The agent owns the engine; this is just its C API wrapper handle.
            unsafe { ffi::nixl_capi_destroy_backend(backend) };
        }
        check("set device_list", added)?;
        check("create UCX backend", created)?;
        Ok(agent)
    }

    /// Registers a host memory region for RDMA.
    /// # Safety
    /// The region must remain mapped until this agent has been destroyed.
    pub unsafe fn register_dram(&self, addr: *mut u8, len: usize) -> Result<()> {
        let mut d = std::ptr::null_mut();
        check("create reg dlist", unsafe { ffi::nixl_capi_create_reg_dlist(ffi::MEM_DRAM, &mut d) })?;
        let added = unsafe { ffi::nixl_capi_reg_dlist_add_desc(d, addr as usize, len, 0, std::ptr::null(), 0) };
        let reg = if added == ffi::SUCCESS { unsafe { ffi::nixl_capi_register_mem(self.raw, d, std::ptr::null_mut()) } } else { added };
        unsafe { ffi::nixl_capi_destroy_reg_dlist(d) };
        check("register memory", reg)
    }

    pub fn local_metadata(&self) -> Result<Vec<u8>> {
        let mut data: *mut c_void = std::ptr::null_mut();
        let mut len = 0usize;
        check("get local metadata", unsafe { ffi::nixl_capi_get_local_md(self.raw, &mut data, &mut len) })?;
        anyhow::ensure!(!data.is_null() && len <= isize::MAX as usize, "invalid NIXL metadata buffer");
        let out = unsafe { std::slice::from_raw_parts(data as *const u8, len) }.to_vec();
        unsafe { libc::free(data) };
        Ok(out)
    }

    /// Loads a peer's metadata and returns the peer agent's name.
    pub fn load_remote(&self, md: &[u8]) -> Result<String> {
        let mut cached = self.remote_metadata.lock();
        if let Some(name) = cached.get(md) {
            return Ok(name.clone());
        }
        let mut name: *mut c_char = std::ptr::null_mut();
        check("load remote metadata", unsafe { ffi::nixl_capi_load_remote_md(self.raw, md.as_ptr() as *const c_void, md.len(), &mut name) })?;
        anyhow::ensure!(!name.is_null(), "NIXL returned a null remote name");
        let s = unsafe { CStr::from_ptr(name) }.to_string_lossy().into_owned();
        unsafe { libc::free(name as *mut c_void) };
        cached.insert(md.to_vec(), s.clone());
        Ok(s)
    }

    /// Starts an RDMA read of `(remote_addr, local_addr)` pairs of `len` bytes each.
    /// # Safety
    /// Local destinations must be exclusively owned registered memory, and remote
    /// sources must remain pinned and immutable until the returned transfer drops.
    pub unsafe fn read(&self, remote_agent: &str, pairs: &[(usize, usize)], len: usize) -> Result<Xfer<'_>> {
        let local = dlist(pairs.iter().map(|p| p.1), len)?;
        let remote = dlist(pairs.iter().map(|p| p.0), len)?;
        let peer = CString::new(remote_agent)?;
        let mut req = std::ptr::null_mut();
        let st = unsafe { ffi::nixl_capi_create_xfer_req(self.raw, ffi::OP_READ, local.0, remote.0, peer.as_ptr(), &mut req, std::ptr::null_mut()) };
        check("create transfer", st)?;
        let x = Xfer { agent: self, req };
        let st = unsafe { ffi::nixl_capi_post_xfer_req(self.raw, req, std::ptr::null_mut()) };
        if st != ffi::SUCCESS && st != ffi::IN_PROG {
            bail!("post transfer failed with NIXL status {st}");
        }
        Ok(x)
    }
}

impl Drop for Agent {
    fn drop(&mut self) {
        let st = unsafe { ffi::nixl_capi_destroy_agent(self.raw) };
        if st != ffi::SUCCESS {
            eprintln!("fatal NIXL agent teardown failure: {st}");
            std::process::abort();
        }
    }
}

struct Dlist(ffi::xfer_dlist);

impl Drop for Dlist {
    fn drop(&mut self) {
        unsafe { ffi::nixl_capi_destroy_xfer_dlist(self.0) };
    }
}

fn dlist(addrs: impl Iterator<Item = usize>, len: usize) -> Result<Dlist> {
    let mut d = std::ptr::null_mut();
    check("create xfer dlist", unsafe { ffi::nixl_capi_create_xfer_dlist(ffi::MEM_DRAM, &mut d) })?;
    let d = Dlist(d);
    for a in addrs {
        check("add descriptor", unsafe { ffi::nixl_capi_xfer_dlist_add_desc(d.0, a, len, 0) })?;
    }
    Ok(d)
}

/// An in-flight transfer; released when dropped.
pub struct Xfer<'a> {
    agent: &'a Agent,
    req: ffi::xfer_req,
}

impl Xfer<'_> {
    /// `Ok(true)` once complete, `Ok(false)` while in progress.
    pub fn done(&self) -> Result<bool> {
        match unsafe { ffi::nixl_capi_get_xfer_status(self.agent.raw, self.req) } {
            ffi::SUCCESS => Ok(true),
            ffi::IN_PROG => Ok(false),
            st => bail!("transfer failed with NIXL status {st}"),
        }
    }
}

impl Drop for Xfer<'_> {
    fn drop(&mut self) {
        // NIXL release cancels an active request; on failure DMA may still be
        // writing. Returning would release its slots and remote pins too soon.
        let st = unsafe { ffi::nixl_capi_release_xfer_req(self.agent.raw, self.req) };
        if st != ffi::SUCCESS {
            eprintln!("fatal NIXL transfer release failure; DMA quiescence unknown: {st}");
            std::process::abort();
        }
        unsafe { ffi::nixl_capi_destroy_xfer_req(self.req) };
    }
}
