//! The device operations the engine needs, behind a trait so the pipeline
//! can also run against an in-process fake device (tests without a GPU).

use std::sync::Arc;

use crate::numa::HostBuffer;
use crate::sys::{self, Api, CtxGuard, CUcontext, CUdevice, CUfunction, CUmodule};
use crate::CudaError;

pub type Stream = u64;
pub type Event = u64;

/// Device operations. Every method may be called from any thread.
pub trait Gpu: Send + Sync + 'static {
    fn alloc(&self, bytes: u64) -> Result<u64, CudaError>;
    fn free(&self, ptr: u64);
    fn allocate_staging(self: Arc<Self>, bytes: usize, numa: Option<u16>) -> Result<PinnedStaging, CudaError>;
    fn stream(&self, high_priority: bool) -> Result<Stream, CudaError>;
    fn destroy_stream(&self, s: Stream);
    fn event(&self) -> Result<Event, CudaError>;
    fn destroy_event(&self, e: Event);
    fn record(&self, e: Event, s: Stream) -> Result<(), CudaError>;
    /// Makes later work on `s` wait for the latest record of `e`.
    fn wait(&self, s: Stream, e: Event) -> Result<(), CudaError>;
    fn query(&self, e: Event) -> Result<bool, CudaError>;
    fn h2d(&self, dst: u64, src: u64, len: u64, s: Stream) -> Result<(), CudaError>;
    fn d2h(&self, dst: u64, src: u64, len: u64, s: Stream) -> Result<(), CudaError>;
    fn memset(&self, dst: u64, len: u64, s: Stream) -> Result<(), CudaError>;
    /// Runs the descriptor copy kernel: `n` descriptors at device address
    /// `descs`, each `len` bytes from `src_base + src` to `dst_base + dst`.
    fn copy_descs(&self, descs: u64, n: u32, src_base: u64, dst_base: u64, s: Stream) -> Result<(), CudaError>;
    fn synchronize(&self) -> Result<(), CudaError>;
    /// NUMA node of the device, if known.
    fn numa_node(&self) -> Option<u16>;
}

/// Only a newly allocated, private staging buffer can be registered.
pub(super) struct PinnedStaging {
    host: HostBuffer,
    device: u64,
    cuda: Option<Arc<CudaGpu>>,
}

impl PinnedStaging {
    pub(super) fn host_ptr(&self) -> *mut u8 {
        self.host.ptr
    }

    pub(super) fn device_ptr(&self) -> u64 {
        self.device
    }

    pub(super) fn registered_bytes(&self) -> u64 {
        self.host.len as u64
    }
}

impl Drop for PinnedStaging {
    fn drop(&mut self) {
        if let Some(cuda) = &self.cuda {
            cuda.unregister_host(self.host.ptr);
        }
    }
}

fn staging_buffer(bytes: usize, numa: Option<u16>) -> Result<HostBuffer, CudaError> {
    HostBuffer::new(bytes, numa).map_err(|e| CudaError::InvalidArgument(format!("pinned staging: {e}")))
}

fn cuda(e: (i32, String)) -> CudaError {
    CudaError::Cuda { code: e.0, message: e.1 }
}

static FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/kernels.fatbin"));

/// The real device, through the driver API and the device's primary context.
pub struct CudaGpu {
    api: &'static Api,
    dev: CUdevice,
    ctx: CUcontext,
    module: CUmodule,
    copy_fn: CUfunction,
    numa: Option<u16>,
    /// CTAs per copy launch: two per SM. The copy is HBM-bound, so more
    /// CTAs add nothing alone but take SMs from concurrent model kernels.
    max_grid: u32,
}

// SAFETY: the context, module and function handles are process-wide driver
// objects usable from any thread once the context is current.
unsafe impl Send for CudaGpu {}
unsafe impl Sync for CudaGpu {}

impl CudaGpu {
    pub fn new(ordinal: i32) -> Result<CudaGpu, CudaError> {
        if cfg!(kvpool_no_kernels) || FATBIN.is_empty() {
            return Err(CudaError::Unsupported("kvpool-cuda was built without nvcc; no transfer kernels".into()));
        }
        let api = sys::api().map_err(CudaError::Unsupported)?;
        unsafe {
            let mut dev = 0;
            sys::check((api.device_get)(&mut dev, ordinal)).map_err(cuda)?;
            let mut ctx = std::ptr::null_mut();
            sys::check((api.primary_ctx_retain)(&mut ctx, dev)).map_err(cuda)?;
            let made = (|| {
                let _g = CtxGuard::push(api, ctx).map_err(cuda)?;
                let mut module = std::ptr::null_mut();
                sys::check((api.module_load_data)(&mut module, FATBIN.as_ptr() as *const _)).map_err(cuda)?;
                let mut copy_fn = std::ptr::null_mut();
                sys::check((api.module_get_function)(&mut copy_fn, module, c"kvpool_copy".as_ptr())).map_err(cuda)?;
                let mut bus = [0 as std::ffi::c_char; 32];
                let numa = if sys::check((api.device_get_pci_bus_id)(bus.as_mut_ptr(), bus.len() as i32, dev)).is_ok() {
                    crate::numa::pci_numa_node(&std::ffi::CStr::from_ptr(bus.as_ptr()).to_string_lossy())
                } else {
                    None
                };
                let mut sms = 0;
                sys::check((api.device_get_attribute)(&mut sms, sys::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev)).map_err(cuda)?;
                Ok::<_, CudaError>((module, copy_fn, numa, 2 * sms.max(1) as u32))
            })();
            match made {
                Ok((module, copy_fn, numa, max_grid)) => Ok(CudaGpu { api, dev, ctx, module, copy_fn, numa, max_grid }),
                Err(e) => {
                    (api.primary_ctx_release)(dev);
                    Err(e)
                }
            }
        }
    }

    fn guard(&self) -> Result<CtxGuard<'static>, CudaError> {
        CtxGuard::push(self.api, self.ctx).map_err(cuda)
    }

    fn call(&self, f: impl FnOnce(&Api) -> sys::CUresult) -> Result<(), CudaError> {
        let _g = self.guard()?;
        sys::check(f(self.api)).map_err(cuda)
    }

    fn unregister_host(&self, ptr: *mut u8) {
        let _ = self.call(|a| unsafe { (a.mem_host_unregister)(ptr as *mut _) });
    }
}

impl Drop for CudaGpu {
    fn drop(&mut self) {
        unsafe {
            if let Ok(_g) = self.guard() {
                (self.api.module_unload)(self.module);
            }
            (self.api.primary_ctx_release)(self.dev);
        }
    }
}

impl Gpu for CudaGpu {
    fn alloc(&self, bytes: u64) -> Result<u64, CudaError> {
        let mut p = 0;
        self.call(|a| unsafe { (a.mem_alloc)(&mut p, bytes as usize) })?;
        Ok(p)
    }

    fn free(&self, ptr: u64) {
        let _ = self.call(|a| unsafe { (a.mem_free)(ptr) });
    }

    fn allocate_staging(self: Arc<Self>, bytes: usize, numa: Option<u16>) -> Result<PinnedStaging, CudaError> {
        let host = staging_buffer(bytes, numa)?;
        let ptr = host.ptr as *mut _;
        self.call(|a| unsafe { (a.mem_host_register)(ptr, host.len, sys::CU_MEMHOSTREGISTER_PORTABLE | sys::CU_MEMHOSTREGISTER_DEVICEMAP) })?;
        let mut staging = PinnedStaging { host, device: 0, cuda: Some(self.clone()) };
        self.call(|a| unsafe { (a.mem_host_get_device_pointer)(&mut staging.device, ptr, 0) })?;
        Ok(staging)
    }

    fn stream(&self, high_priority: bool) -> Result<Stream, CudaError> {
        let _g = self.guard()?;
        let (mut least, mut greatest) = (0, 0);
        unsafe {
            sys::check((self.api.ctx_stream_priority_range)(&mut least, &mut greatest)).map_err(cuda)?;
            let mut s = std::ptr::null_mut();
            let prio = if high_priority { greatest } else { 0 };
            sys::check((self.api.stream_create_with_priority)(&mut s, sys::CU_STREAM_NON_BLOCKING, prio)).map_err(cuda)?;
            Ok(s as u64)
        }
    }

    fn destroy_stream(&self, s: Stream) {
        let _ = self.call(|a| unsafe { (a.stream_destroy)(s as _) });
    }

    fn event(&self) -> Result<Event, CudaError> {
        let mut e = std::ptr::null_mut();
        self.call(|a| unsafe { (a.event_create)(&mut e, sys::CU_EVENT_DISABLE_TIMING) })?;
        Ok(e as u64)
    }

    fn destroy_event(&self, e: Event) {
        let _ = self.call(|a| unsafe { (a.event_destroy)(e as _) });
    }

    fn record(&self, e: Event, s: Stream) -> Result<(), CudaError> {
        self.call(|a| unsafe { (a.event_record)(e as _, s as _) })
    }

    fn wait(&self, s: Stream, e: Event) -> Result<(), CudaError> {
        self.call(|a| unsafe { (a.stream_wait_event)(s as _, e as _, 0) })
    }

    fn query(&self, e: Event) -> Result<bool, CudaError> {
        let _g = self.guard()?;
        match unsafe { (self.api.event_query)(e as _) } {
            sys::CUDA_SUCCESS => Ok(true),
            sys::CUDA_ERROR_NOT_READY => Ok(false),
            r => Err(cuda((r, sys::describe(r)))),
        }
    }

    fn h2d(&self, dst: u64, src: u64, len: u64, s: Stream) -> Result<(), CudaError> {
        self.call(|a| unsafe { (a.memcpy_htod_async)(dst, src as *const _, len as usize, s as _) })
    }

    fn d2h(&self, dst: u64, src: u64, len: u64, s: Stream) -> Result<(), CudaError> {
        self.call(|a| unsafe { (a.memcpy_dtoh_async)(dst as *mut _, src, len as usize, s as _) })
    }

    fn memset(&self, dst: u64, len: u64, s: Stream) -> Result<(), CudaError> {
        self.call(|a| unsafe { (a.memset_d8_async)(dst, 0, len as usize, s as _) })
    }

    fn copy_descs(&self, descs: u64, n: u32, src_base: u64, dst_base: u64, s: Stream) -> Result<(), CudaError> {
        if n == 0 {
            return Ok(());
        }
        let (mut d, mut n_, mut sb, mut db) = (descs, n, src_base, dst_base);
        let mut params: [*mut std::ffi::c_void; 4] = [&mut d as *mut _ as *mut _, &mut n_ as *mut _ as *mut _, &mut sb as *mut _ as *mut _, &mut db as *mut _ as *mut _];
        let grid = n.min(self.max_grid);
        self.call(|a| unsafe { (a.launch_kernel)(self.copy_fn, grid, 1, 1, 256, 1, 1, 0, s as _, params.as_mut_ptr(), std::ptr::null_mut()) })
    }

    fn synchronize(&self) -> Result<(), CudaError> {
        self.call(|a| unsafe { (a.ctx_synchronize)() })
    }

    fn numa_node(&self) -> Option<u16> {
        self.numa
    }
}

#[cfg(test)]
impl CudaGpu {
    /// Synchronous copies for tests.
    pub fn write_sync(&self, dst: u64, data: &[u8]) {
        self.call(|a| unsafe { (a.memcpy_htod)(dst, data.as_ptr() as *const _, data.len()) }).unwrap();
    }

    pub fn read_sync(&self, src: u64, len: usize) -> Vec<u8> {
        let mut v = vec![0u8; len];
        self.call(|a| unsafe { (a.memcpy_dtoh)(v.as_mut_ptr() as *mut _, src, len) }).unwrap();
        v
    }

    /// Enqueues a compute-bound kernel of about `iters` dependent rounds.
    pub fn spin(&self, s: Stream, iters: u32) {
        let _g = self.guard().unwrap();
        unsafe {
            let mut f = std::ptr::null_mut();
            sys::check((self.api.module_get_function)(&mut f, self.module, c"kvpool_spin".as_ptr())).unwrap();
            let mut out = 0u64;
            let mut it = iters;
            let mut params: [*mut std::ffi::c_void; 2] = [&mut out as *mut _ as *mut _, &mut it as *mut _ as *mut _];
            sys::check((self.api.launch_kernel)(f, 132, 1, 1, 128, 1, 1, 0, s as _, params.as_mut_ptr(), std::ptr::null_mut())).unwrap();
        }
    }
}

/// In-process stand-in for a device: "device memory" is host memory and
/// every stream is a thread that runs its operations in order, optionally
/// with random delays, so the engine's asynchronous paths are exercised.
#[cfg(test)]
pub mod fake {
    use super::*;
    use crate::plan::Desc;
    use std::alloc::Layout;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    type Op = Box<dyn FnOnce() + Send>;

    #[derive(Default)]
    struct FakeEvent {
        recorded: AtomicU64,
        done: AtomicU64,
    }

    pub struct FakeGpu {
        streams: Mutex<HashMap<u64, crossbeam_channel::Sender<Op>>>,
        events: Mutex<HashMap<u64, Arc<FakeEvent>>>,
        allocs: Mutex<HashMap<u64, Layout>>,
        next: AtomicU64,
        /// Upper bound of the random delay before each operation.
        pub max_delay_us: u64,
        pub ops: AtomicU64,
        /// The next this many `record` calls fail.
        pub fail_records: AtomicU64,
    }

    impl FakeGpu {
        /// Stream 0 exists from the start, as the legacy default stream does.
        pub fn new(max_delay_us: u64) -> FakeGpu {
            let g = FakeGpu {
                streams: Mutex::default(),
                events: Mutex::default(),
                allocs: Mutex::default(),
                next: AtomicU64::new(1),
                max_delay_us,
                ops: AtomicU64::new(0),
                fail_records: AtomicU64::new(0),
            };
            g.spawn_stream(0);
            g
        }

        fn spawn_stream(&self, id: u64) {
            let (tx, rx) = crossbeam_channel::unbounded::<Op>();
            std::thread::spawn(move || {
                for op in rx {
                    op();
                }
            });
            self.streams.lock().unwrap().insert(id, tx);
        }

        fn enqueue(&self, s: Stream, op: Op) -> Result<(), CudaError> {
            let delay = self.max_delay_us;
            let seed = self.ops.fetch_add(1, Ordering::Relaxed);
            let tx = self.streams.lock().unwrap().get(&s).cloned().ok_or_else(|| CudaError::Cuda { code: 400, message: format!("bad stream {s}") })?;
            tx.send(Box::new(move || {
                if delay > 0 {
                    let x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40;
                    std::thread::sleep(Duration::from_micros(x % delay));
                }
                op()
            }))
            .map_err(|_| CudaError::Cuda { code: 400, message: "stream gone".into() })
        }

        /// Runs `f` on stream `s` after the work queued there so far.
        pub fn run_on(&self, s: Stream, f: impl FnOnce() + Send + 'static) {
            self.enqueue(s, Box::new(f)).unwrap();
        }

        fn ev(&self, e: Event) -> Result<Arc<FakeEvent>, CudaError> {
            self.events.lock().unwrap().get(&e).cloned().ok_or_else(|| CudaError::Cuda { code: 400, message: format!("bad event {e}") })
        }
    }

    impl Gpu for FakeGpu {
        fn alloc(&self, bytes: u64) -> Result<u64, CudaError> {
            let layout = Layout::from_size_align(bytes.max(1) as usize, 256).unwrap();
            let p = unsafe { std::alloc::alloc_zeroed(layout) } as u64;
            self.allocs.lock().unwrap().insert(p, layout);
            Ok(p)
        }

        fn free(&self, ptr: u64) {
            if let Some(l) = self.allocs.lock().unwrap().remove(&ptr) {
                unsafe { std::alloc::dealloc(ptr as *mut u8, l) };
            }
        }

        fn allocate_staging(self: Arc<Self>, bytes: usize, numa: Option<u16>) -> Result<PinnedStaging, CudaError> {
            let host = staging_buffer(bytes, numa)?;
            let device = host.ptr as u64;
            Ok(PinnedStaging { host, device, cuda: None })
        }

        fn stream(&self, _high: bool) -> Result<Stream, CudaError> {
            let id = self.next.fetch_add(1, Ordering::Relaxed);
            self.spawn_stream(id);
            Ok(id)
        }

        fn destroy_stream(&self, s: Stream) {
            self.streams.lock().unwrap().remove(&s);
        }

        fn event(&self) -> Result<Event, CudaError> {
            let id = self.next.fetch_add(1, Ordering::Relaxed);
            self.events.lock().unwrap().insert(id, Arc::default());
            Ok(id)
        }

        fn destroy_event(&self, e: Event) {
            self.events.lock().unwrap().remove(&e);
        }

        fn record(&self, e: Event, s: Stream) -> Result<(), CudaError> {
            if self.fail_records.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1)).is_ok() {
                return Err(CudaError::Cuda { code: 999, message: "injected record failure".into() });
            }
            let ev = self.ev(e)?;
            let n = ev.recorded.fetch_add(1, Ordering::AcqRel) + 1;
            self.enqueue(s, Box::new(move || {
                ev.done.fetch_max(n, Ordering::AcqRel);
            }))
        }

        fn wait(&self, s: Stream, e: Event) -> Result<(), CudaError> {
            let ev = self.ev(e)?;
            let target = ev.recorded.load(Ordering::Acquire);
            self.enqueue(s, Box::new(move || {
                while ev.done.load(Ordering::Acquire) < target {
                    std::thread::yield_now();
                }
            }))
        }

        fn query(&self, e: Event) -> Result<bool, CudaError> {
            let ev = self.ev(e)?;
            Ok(ev.done.load(Ordering::Acquire) >= ev.recorded.load(Ordering::Acquire))
        }

        fn h2d(&self, dst: u64, src: u64, len: u64, s: Stream) -> Result<(), CudaError> {
            self.enqueue(s, Box::new(move || unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len as usize) }))
        }

        fn d2h(&self, dst: u64, src: u64, len: u64, s: Stream) -> Result<(), CudaError> {
            self.h2d(dst, src, len, s)
        }

        fn memset(&self, dst: u64, len: u64, s: Stream) -> Result<(), CudaError> {
            self.enqueue(s, Box::new(move || unsafe { std::ptr::write_bytes(dst as *mut u8, 0, len as usize) }))
        }

        fn copy_descs(&self, descs: u64, n: u32, src_base: u64, dst_base: u64, s: Stream) -> Result<(), CudaError> {
            self.enqueue(s, Box::new(move || unsafe {
                let d = std::slice::from_raw_parts(descs as *const Desc, n as usize);
                for x in d {
                    std::ptr::copy_nonoverlapping((src_base + x.src) as *const u8, (dst_base + x.dst) as *mut u8, x.len as usize);
                }
            }))
        }

        fn synchronize(&self) -> Result<(), CudaError> {
            let streams: Vec<u64> = self.streams.lock().unwrap().keys().copied().collect();
            for s in streams {
                let (tx, rx) = crossbeam_channel::bounded(1);
                if self.enqueue(s, Box::new(move || {
                    let _ = tx.send(());
                })).is_ok() {
                    let _ = rx.recv();
                }
            }
            Ok(())
        }

        fn numa_node(&self) -> Option<u16> {
            None
        }
    }
}
