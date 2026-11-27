//! Minimal CUDA driver API bindings, resolved at run time with `dlopen`.
//!
//! The driver library (`libcuda.so.1`) is loaded on first use, so building
//! and linking never needs a CUDA installation and a process without a GPU
//! only fails when it actually creates an engine. The driver API shares the
//! device's primary context with the CUDA runtime, so streams, events and
//! device pointers handed over by any runtime-based framework are valid here.
//!
//! This file is self-contained (it depends only on `libc` and `std`) so that
//! the bench binary can include it with `#[path]`.

#![allow(non_camel_case_types, dead_code, clippy::missing_safety_doc)]

use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::sync::OnceLock;

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUdeviceptr = u64;
pub type CUcontext = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;

pub const CUDA_SUCCESS: CUresult = 0;
pub const CUDA_ERROR_NOT_READY: CUresult = 600;
pub const CU_STREAM_NON_BLOCKING: c_uint = 1;
pub const CU_EVENT_DISABLE_TIMING: c_uint = 2;
pub const CU_EVENT_DEFAULT: c_uint = 0;
pub const CU_MEMHOSTREGISTER_PORTABLE: c_uint = 1;
pub const CU_MEMHOSTREGISTER_DEVICEMAP: c_uint = 2;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;

macro_rules! driver_api {
    ($( $field:ident = $sym:literal : fn($($arg:ty),*) ; )*) => {
        /// Resolved driver entry points.
        pub struct Api {
            $( pub $field: unsafe extern "C" fn($($arg),*) -> CUresult, )*
        }

        impl Api {
            unsafe fn resolve(lib: *mut c_void) -> Result<Api, String> {
                Ok(Api {
                    $( $field: {
                        let p = libc::dlsym(lib, concat!($sym, "\0").as_ptr() as *const c_char);
                        if p.is_null() {
                            return Err(format!("libcuda has no symbol {}", $sym));
                        }
                        std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($arg),*) -> CUresult>(p)
                    }, )*
                })
            }
        }
    };
}

driver_api! {
    init = "cuInit": fn(c_uint);
    device_get = "cuDeviceGet": fn(*mut CUdevice, c_int);
    device_get_attribute = "cuDeviceGetAttribute": fn(*mut c_int, c_int, CUdevice);
    device_get_pci_bus_id = "cuDeviceGetPCIBusId": fn(*mut c_char, c_int, CUdevice);
    primary_ctx_retain = "cuDevicePrimaryCtxRetain": fn(*mut CUcontext, CUdevice);
    primary_ctx_release = "cuDevicePrimaryCtxRelease_v2": fn(CUdevice);
    ctx_set_current = "cuCtxSetCurrent": fn(CUcontext);
    ctx_push = "cuCtxPushCurrent_v2": fn(CUcontext);
    ctx_pop = "cuCtxPopCurrent_v2": fn(*mut CUcontext);
    ctx_synchronize = "cuCtxSynchronize": fn();
    ctx_stream_priority_range = "cuCtxGetStreamPriorityRange": fn(*mut c_int, *mut c_int);
    ctx_enable_peer_access = "cuCtxEnablePeerAccess": fn(CUcontext, c_uint);
    stream_create_with_priority = "cuStreamCreateWithPriority": fn(*mut CUstream, c_uint, c_int);
    stream_destroy = "cuStreamDestroy_v2": fn(CUstream);
    stream_synchronize = "cuStreamSynchronize": fn(CUstream);
    stream_wait_event = "cuStreamWaitEvent": fn(CUstream, CUevent, c_uint);
    event_create = "cuEventCreate": fn(*mut CUevent, c_uint);
    event_destroy = "cuEventDestroy_v2": fn(CUevent);
    event_record = "cuEventRecord": fn(CUevent, CUstream);
    event_query = "cuEventQuery": fn(CUevent);
    event_synchronize = "cuEventSynchronize": fn(CUevent);
    event_elapsed = "cuEventElapsedTime": fn(*mut f32, CUevent, CUevent);
    mem_alloc = "cuMemAlloc_v2": fn(*mut CUdeviceptr, usize);
    mem_free = "cuMemFree_v2": fn(CUdeviceptr);
    mem_get_info = "cuMemGetInfo_v2": fn(*mut usize, *mut usize);
    mem_host_register = "cuMemHostRegister_v2": fn(*mut c_void, usize, c_uint);
    mem_host_unregister = "cuMemHostUnregister": fn(*mut c_void);
    mem_host_get_device_pointer = "cuMemHostGetDevicePointer_v2": fn(*mut CUdeviceptr, *mut c_void, c_uint);
    memcpy_htod_async = "cuMemcpyHtoDAsync_v2": fn(CUdeviceptr, *const c_void, usize, CUstream);
    memcpy_dtoh_async = "cuMemcpyDtoHAsync_v2": fn(*mut c_void, CUdeviceptr, usize, CUstream);
    memcpy_dtod_async = "cuMemcpyDtoDAsync_v2": fn(CUdeviceptr, CUdeviceptr, usize, CUstream);
    memcpy_peer_async = "cuMemcpyPeerAsync": fn(CUdeviceptr, CUcontext, CUdeviceptr, CUcontext, usize, CUstream);
    memcpy_htod = "cuMemcpyHtoD_v2": fn(CUdeviceptr, *const c_void, usize);
    memcpy_dtoh = "cuMemcpyDtoH_v2": fn(*mut c_void, CUdeviceptr, usize);
    memset_d8_async = "cuMemsetD8Async": fn(CUdeviceptr, u8, usize, CUstream);
    module_load_data = "cuModuleLoadData": fn(*mut CUmodule, *const c_void);
    module_unload = "cuModuleUnload": fn(CUmodule);
    module_get_function = "cuModuleGetFunction": fn(*mut CUfunction, CUmodule, *const c_char);
    launch_kernel = "cuLaunchKernel": fn(CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CUstream, *mut *mut c_void, *mut *mut c_void);
    get_error_name = "cuGetErrorName": fn(CUresult, *mut *const c_char);
    get_error_string = "cuGetErrorString": fn(CUresult, *mut *const c_char);
}

// SAFETY: the table holds plain function pointers into the driver library,
// which stays loaded for the life of the process.
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

static API: OnceLock<Result<Api, String>> = OnceLock::new();

/// The driver API, loading and initialising it on first use.
pub fn api() -> Result<&'static Api, String> {
    API.get_or_init(|| unsafe {
        let mut lib = std::ptr::null_mut();
        let mut tried = Vec::new();
        let names: Vec<String> = std::env::var("KVPOOL_LIBCUDA").into_iter().chain(["libcuda.so.1".to_string(), "libcuda.so".to_string()]).collect();
        for name in names {
            let c = std::ffi::CString::new(name.clone()).map_err(|e| e.to_string())?;
            lib = libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL);
            if !lib.is_null() {
                break;
            }
            tried.push(name);
        }
        if lib.is_null() {
            return Err(format!("cannot load the CUDA driver (tried {})", tried.join(", ")));
        }
        let api = Api::resolve(lib)?;
        let r = (api.init)(0);
        if r != CUDA_SUCCESS {
            return Err(format!("cuInit failed: {}", describe_with(&api, r)));
        }
        Ok(api)
    })
    .as_ref()
    .map_err(Clone::clone)
}

fn describe_with(api: &Api, code: CUresult) -> String {
    unsafe {
        let mut name: *const c_char = std::ptr::null();
        let mut text: *const c_char = std::ptr::null();
        (api.get_error_name)(code, &mut name);
        (api.get_error_string)(code, &mut text);
        let s = |p: *const c_char| if p.is_null() { "?".to_string() } else { CStr::from_ptr(p).to_string_lossy().into_owned() };
        format!("{} ({})", s(name), s(text))
    }
}

/// Human-readable name and description of a driver result code.
pub fn describe(code: CUresult) -> String {
    match api() {
        Ok(api) => describe_with(api, code),
        Err(_) => format!("CUDA error {code}"),
    }
}

/// `Ok` for `CUDA_SUCCESS`, otherwise the code and its description.
pub fn check(code: CUresult) -> Result<(), (i32, String)> {
    if code == CUDA_SUCCESS {
        Ok(())
    } else {
        Err((code, describe(code)))
    }
}

/// Makes `ctx` current on this thread for the guard's lifetime and restores
/// whatever was current before.
pub struct CtxGuard<'a> {
    api: &'a Api,
}

impl<'a> CtxGuard<'a> {
    pub fn push(api: &'a Api, ctx: CUcontext) -> Result<CtxGuard<'a>, (i32, String)> {
        check(unsafe { (api.ctx_push)(ctx) })?;
        Ok(CtxGuard { api })
    }
}

impl Drop for CtxGuard<'_> {
    fn drop(&mut self) {
        let mut old = std::ptr::null_mut();
        unsafe { (self.api.ctx_pop)(&mut old) };
    }
}
