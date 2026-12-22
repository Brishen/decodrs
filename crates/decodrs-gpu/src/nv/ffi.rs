//! Raw bindings to the NVIDIA *driver* library `libcuda.so.1`.
//!
//! This is the lowest public NVIDIA compute interface: the library ships with
//! the kernel driver (not the CUDA toolkit), there is no libcudart, no cuBLAS,
//! no wrapper crate. Everything is declared by hand and resolved with
//! `dlopen`/`dlsym` at run time so that the crate builds and its CPU backend
//! works on machines without an NVIDIA driver.
//!
//! Symbol versions were checked against driver 615.78 with
//! `nm -D /usr/lib/libcuda.so.1`: the `_v2` entry points are the ones current
//! `cuda.h` maps the unsuffixed names to (64-bit `CUdeviceptr`/`size_t`);
//! `cuCtxCreate_v4` exists too but takes an extra `CUctxCreateParams*`, which
//! we do not need.

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUdeviceptr = u64;
pub type CUgraph = *mut c_void;
pub type CUgraphNode = *mut c_void;
pub type CUgraphExec = *mut c_void;

/// `CUDA_KERNEL_NODE_PARAMS_v2` (cuda.h): `kern` and `ctx` null = `func`
/// in the current context.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct KernelNodeParams {
    pub func: CUfunction,
    pub grid: [c_uint; 3],
    pub block: [c_uint; 3],
    pub shared: c_uint,
    pub params: *mut *mut c_void,
    pub extra: *mut *mut c_void,
    pub kern: *mut c_void,
    pub ctx: CUcontext,
}

pub const CUDA_SUCCESS: CUresult = 0;

// CUdevice_attribute
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: c_int = 8;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: c_int = 97;

// CUfunction_attribute
pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;

// CUctx_flags
pub const CU_CTX_SCHED_AUTO: c_uint = 0;
pub const CU_CTX_SCHED_SPIN: c_uint = 1;
pub const CU_CTX_SCHED_YIELD: c_uint = 2;
pub const CU_CTX_SCHED_BLOCKING_SYNC: c_uint = 4;

// CU_MEMHOSTALLOC_* flags
pub const CU_MEMHOSTALLOC_PORTABLE: c_uint = 1;
pub const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 2;

// CUjit_option (for cuModuleLoadDataEx when JIT-compiling PTX text)
pub const CU_JIT_INFO_LOG_BUFFER: c_int = 3;
pub const CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES: c_int = 4;
pub const CU_JIT_ERROR_LOG_BUFFER: c_int = 5;
pub const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;
pub const CU_JIT_OPTIMIZATION_LEVEL: c_int = 7;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}
const RTLD_NOW: c_int = 2;
const RTLD_GLOBAL: c_int = 0x100;

macro_rules! cuda_api {
    ($( $field:ident = $sym:literal : fn($($arg:ty),*) ;)*) => {
        /// Function table resolved from libcuda.so.1.
        pub struct Cuda {
            _lib: *mut c_void,
            $(pub $field: unsafe extern "C" fn($($arg),*) -> CUresult,)*
        }
        /// Every libcuda symbol this crate uses (for documentation/reporting).
        pub const SYMBOLS: &[&str] = &[$($sym),*];
        impl Cuda {
            /// dlopen the driver library and resolve all symbols.
            pub fn load() -> Result<Cuda, String> {
                let mut lib = std::ptr::null_mut();
                let mut tried = Vec::new();
                let names: Vec<String> = match std::env::var("DECODRS_LIBCUDA") {
                    Ok(p) => vec![p],
                    Err(_) => vec!["libcuda.so.1".into(), "/usr/lib/libcuda.so.1".into(), "/usr/lib/x86_64-linux-gnu/libcuda.so.1".into(), "libcuda.so".into()],
                };
                for n in names {
                    let c = match CString::new(n.as_str()) {
                        Ok(c) => c,
                        Err(_) => {
                            tried.push(n);
                            continue;
                        }
                    };
                    lib = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
                    if !lib.is_null() { break; }
                    tried.push(n);
                }
                if lib.is_null() {
                    let e = unsafe { let p = dlerror(); if p.is_null() { String::new() } else { CStr::from_ptr(p).to_string_lossy().into_owned() } };
                    return Err(format!("libcuda.so.1 not found (tried {:?}): {}", tried, e));
                }
                unsafe {
                    Ok(Cuda {
                        _lib: lib,
                        $($field: {
                            let c = CString::new($sym).unwrap();
                            let p = dlsym(lib, c.as_ptr());
                            if p.is_null() { return Err(format!("libcuda: missing symbol {}", $sym)); }
                            std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($arg),*) -> CUresult>(p)
                        },)*
                    })
                }
            }
        }
    };
}

cuda_api! {
    init = "cuInit": fn(c_uint);
    driver_get_version = "cuDriverGetVersion": fn(*mut c_int);
    device_get_count = "cuDeviceGetCount": fn(*mut c_int);
    device_get = "cuDeviceGet": fn(*mut CUdevice, c_int);
    device_get_name = "cuDeviceGetName": fn(*mut c_char, c_int, CUdevice);
    device_total_mem = "cuDeviceTotalMem_v2": fn(*mut usize, CUdevice);
    device_get_attribute = "cuDeviceGetAttribute": fn(*mut c_int, c_int, CUdevice);
    ctx_create = "cuCtxCreate_v2": fn(*mut CUcontext, c_uint, CUdevice);
    ctx_destroy = "cuCtxDestroy_v2": fn(CUcontext);
    ctx_set_current = "cuCtxSetCurrent": fn(CUcontext);
    ctx_synchronize = "cuCtxSynchronize": fn();
    mem_get_info = "cuMemGetInfo_v2": fn(*mut usize, *mut usize);
    mem_alloc = "cuMemAlloc_v2": fn(*mut CUdeviceptr, usize);
    mem_free = "cuMemFree_v2": fn(CUdeviceptr);
    mem_alloc_host = "cuMemAllocHost_v2": fn(*mut *mut c_void, usize);
    mem_host_alloc = "cuMemHostAlloc": fn(*mut *mut c_void, usize, c_uint);
    mem_host_get_device_pointer = "cuMemHostGetDevicePointer_v2": fn(*mut CUdeviceptr, *mut c_void, c_uint);
    mem_free_host = "cuMemFreeHost": fn(*mut c_void);
    memcpy_htod = "cuMemcpyHtoD_v2": fn(CUdeviceptr, *const c_void, usize);
    memcpy_dtoh = "cuMemcpyDtoH_v2": fn(*mut c_void, CUdeviceptr, usize);
    memcpy_htod_async = "cuMemcpyHtoDAsync_v2": fn(CUdeviceptr, *const c_void, usize, CUstream);
    memcpy_dtoh_async = "cuMemcpyDtoHAsync_v2": fn(*mut c_void, CUdeviceptr, usize, CUstream);
    memcpy_dtod_async = "cuMemcpyDtoDAsync_v2": fn(CUdeviceptr, CUdeviceptr, usize, CUstream);
    memset_d8_async = "cuMemsetD8Async": fn(CUdeviceptr, u8, usize, CUstream);
    memcpy_peer = "cuMemcpyPeer": fn(CUdeviceptr, CUcontext, CUdeviceptr, CUcontext, usize);
    memcpy_peer_async = "cuMemcpyPeerAsync": fn(CUdeviceptr, CUcontext, CUdeviceptr, CUcontext, usize, CUstream);
    ctx_enable_peer_access = "cuCtxEnablePeerAccess": fn(CUcontext, c_uint);
    event_create = "cuEventCreate": fn(*mut CUevent, c_uint);
    event_record = "cuEventRecord": fn(CUevent, CUstream);
    event_destroy = "cuEventDestroy_v2": fn(CUevent);
    stream_wait_event = "cuStreamWaitEvent": fn(CUstream, CUevent, c_uint);
    module_load_data = "cuModuleLoadData": fn(*mut CUmodule, *const c_void);
    module_load_data_ex = "cuModuleLoadDataEx": fn(*mut CUmodule, *const c_void, c_uint, *mut c_int, *mut *mut c_void);
    module_unload = "cuModuleUnload": fn(CUmodule);
    module_get_function = "cuModuleGetFunction": fn(*mut CUfunction, CUmodule, *const c_char);
    func_set_attribute = "cuFuncSetAttribute": fn(CUfunction, c_int, c_int);
    launch_kernel = "cuLaunchKernel": fn(CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CUstream, *mut *mut c_void, *mut *mut c_void);
    stream_create = "cuStreamCreate": fn(*mut CUstream, c_uint);
    stream_destroy = "cuStreamDestroy_v2": fn(CUstream);
    stream_synchronize = "cuStreamSynchronize": fn(CUstream);
    graph_create = "cuGraphCreate": fn(*mut CUgraph, c_uint);
    graph_destroy = "cuGraphDestroy": fn(CUgraph);
    graph_add_kernel_node = "cuGraphAddKernelNode_v2": fn(*mut CUgraphNode, CUgraph, *const CUgraphNode, usize, *const KernelNodeParams);
    graph_instantiate = "cuGraphInstantiateWithFlags": fn(*mut CUgraphExec, CUgraph, u64);
    graph_exec_set_kernel = "cuGraphExecKernelNodeSetParams_v2": fn(CUgraphExec, CUgraphNode, *const KernelNodeParams);
    graph_upload = "cuGraphUpload": fn(CUgraphExec, CUstream);
    graph_launch = "cuGraphLaunch": fn(CUgraphExec, CUstream);
    graph_exec_destroy = "cuGraphExecDestroy": fn(CUgraphExec);
    get_error_name = "cuGetErrorName": fn(CUresult, *mut *const c_char);
    get_error_string = "cuGetErrorString": fn(CUresult, *mut *const c_char);
}

impl Cuda {
    /// Human-readable description of a CUresult.
    pub fn describe(&self, r: CUresult) -> String {
        unsafe {
            let mut n: *const c_char = std::ptr::null();
            let mut s: *const c_char = std::ptr::null();
            (self.get_error_name)(r, &mut n);
            (self.get_error_string)(r, &mut s);
            let n = if n.is_null() { "?".into() } else { CStr::from_ptr(n).to_string_lossy().into_owned() };
            let s = if s.is_null() { "?".into() } else { CStr::from_ptr(s).to_string_lossy().into_owned() };
            format!("{} ({}): {}", n, r, s)
        }
    }
}
