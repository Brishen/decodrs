//! Driver-API CUDA graphs on [`NvBackend`]: measurements of the per-launch
//! floor (`launch_floor_study`) and the pieces a recorded pass is built from
//! (a chain of kernel nodes, instantiated once, replayed, with kernel
//! parameters updated in place between replays).

use super::ffi::{CUgraph, CUgraphExec, CUgraphNode, KernelNodeParams};
use super::{cu, Arg, NvBackend};
use crate::{Error, Result};
use std::ffi::c_void;
use std::time::Instant;

/// One launch of a recorded sequence: the kernel, its shape and argument
/// values (at most 48, as `NvBackend::launch` takes).
#[derive(Clone, Debug, PartialEq)]
pub struct Launch {
    pub name: &'static str,
    pub grid: (u32, u32),
    pub block: u32,
    pub smem: u32,
    pub args: Vec<u64>,
}

impl Launch {
    pub(crate) fn new(name: &'static str, grid: (u32, u32), block: u32, smem: u32, args: &[Arg]) -> Launch {
        let args = args
            .iter()
            .map(|a| match a {
                Arg::Ptr(p) => *p,
                Arg::U32(v) => *v as u64,
                Arg::F32(v) => v.to_bits() as u64,
            })
            .collect();
        Launch { name, grid, block, smem, args }
    }
    /// Same kernel and shape (only argument values may differ).
    pub fn same_shape(&self, o: &Launch) -> bool {
        self.name == o.name && self.grid == o.grid && self.block == o.block && self.smem == o.smem && self.args.len() == o.args.len()
    }
}

/// An instantiated chain of kernel nodes (each depends on the previous:
/// stream order).
pub struct GraphChain {
    graph: CUgraph,
    exec: CUgraphExec,
    nodes: Vec<CUgraphNode>,
    pub launches: Vec<Launch>,
    /// seconds spent adding the nodes / instantiating
    pub build_s: f64,
    pub instantiate_s: f64,
}

impl GraphChain {
    /// Destroy the underlying CUDA graph handles assuming the owning context is current and synchronized.
    pub(crate) unsafe fn destroy_raw(self, cu: &super::ffi::Cuda) {
        if !self.exec.is_null() {
            (cu.graph_exec_destroy)(self.exec);
        }
        if !self.graph.is_null() {
            (cu.graph_destroy)(self.graph);
        }
    }
}

/// Per-launch costs measured by [`NvBackend::launch_floor_study`] (us).
#[derive(Clone, Debug)]
pub struct FloorStudy {
    pub n: usize,
    /// host time to enqueue one `cuLaunchKernel` (no sync)
    pub enqueue_us: f64,
    /// back to back with one sync at the end, per launch
    pub direct_us: f64,
    /// building the graph (adding n nodes), total
    pub build_us: f64,
    /// instantiating it, total
    pub instantiate_us: f64,
    /// one replay (cuGraphLaunch + sync), per node
    pub replay_us: f64,
    /// host time of cuGraphLaunch itself, per replay
    pub replay_host_us: f64,
    /// updating one node's parameters (cuGraphExecKernelNodeSetParams)
    pub set_params_us: f64,
}

/// Argument storage for a node: the driver copies the values at add / set
/// time, so the storage only lives for the call.
fn with_params<T>(l: &Launch, f: impl FnOnce(*mut *mut c_void) -> T) -> T {
    let mut store: Vec<u64> = l.args.clone();
    let mut ptrs: Vec<*mut c_void> = store.iter_mut().map(|v| v as *mut u64 as *mut c_void).collect();
    f(ptrs.as_mut_ptr())
}

impl NvBackend {
    fn node_params(&mut self, l: &Launch, params: *mut *mut c_void) -> Result<KernelNodeParams> {
        Ok(KernelNodeParams {
            func: self.func(l.name)?,
            grid: [l.grid.0, l.grid.1, 1],
            block: [l.block, 1, 1],
            shared: l.smem,
            params,
            extra: std::ptr::null_mut(),
            kern: std::ptr::null_mut(),
            ctx: std::ptr::null_mut(),
        })
    }

    /// Build and instantiate a chain graph of `launches`.
    pub fn graph_chain(&mut self, launches: Vec<Launch>) -> Result<GraphChain> {
        self.enter()?;
        let t0 = Instant::now();
        let mut graph: CUgraph = std::ptr::null_mut();
        cu!(self, (self.cu.graph_create)(&mut graph, 0));
        let mut nodes: Vec<CUgraphNode> = Vec::with_capacity(launches.len());
        for l in &launches {
            let mut node: CUgraphNode = std::ptr::null_mut();
            let deps = nodes.last().copied();
            let res = with_params(l, |p| -> Result<i32> {
                let kp = self.node_params(l, p)?;
                Ok(unsafe { (self.cu.graph_add_kernel_node)(&mut node, graph, deps.as_ref().map_or(std::ptr::null(), |d| d as *const CUgraphNode), deps.is_some() as usize, &kp) })
            });
            match res {
                Ok(0) => nodes.push(node),
                Ok(r) => {
                    unsafe { (self.cu.graph_destroy)(graph); }
                    return Err(Error::Device(format!("cuGraphAddKernelNode: {}", self.cu.describe(r))));
                }
                Err(e) => {
                    unsafe { (self.cu.graph_destroy)(graph); }
                    return Err(e);
                }
            }
        }
        let build_s = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let mut exec: CUgraphExec = std::ptr::null_mut();
        let r = unsafe { (self.cu.graph_instantiate)(&mut exec, graph, 0) };
        if r != 0 {
            unsafe { (self.cu.graph_destroy)(graph); }
            return Err(Error::Device(format!("cuGraphInstantiateWithFlags: {}", self.cu.describe(r))));
        }
        Ok(GraphChain { graph, exec, nodes, launches, build_s, instantiate_s: t1.elapsed().as_secs_f64() })
    }

    /// Replay a chain (asynchronous, stream order with every other op).
    pub fn graph_replay(&mut self, g: &GraphChain) -> Result<()> {
        self.enter()?;
        self.launches += g.nodes.len() as u64;
        cu!(self, (self.cu.graph_launch)(g.exec, std::ptr::null_mut()));
        Ok(())
    }

    /// New argument values for node `i` (same kernel and shape).
    pub fn graph_set_args(&mut self, g: &mut GraphChain, i: usize, l: Launch) -> Result<()> {
        self.enter()?;
        if !g.launches[i].same_shape(&l) {
            return Err(Error::Shape(format!("graph node {i}: {} cannot become {}", g.launches[i].name, l.name)));
        }
        let r = with_params(&l, |p| -> Result<i32> {
            let kp = self.node_params(&l, p)?;
            Ok(unsafe { (self.cu.graph_exec_set_kernel)(g.exec, g.nodes[i], &kp) })
        })?;
        if r != 0 {
            return Err(Error::Device(format!("cuGraphExecKernelNodeSetParams: {}", self.cu.describe(r))));
        }
        g.launches[i] = l;
        Ok(())
    }

    pub fn graph_free(&mut self, g: GraphChain) -> Result<()> {
        self.enter()?;
        cu!(self, (self.cu.ctx_synchronize)());
        cu!(self, (self.cu.graph_exec_destroy)(g.exec));
        cu!(self, (self.cu.graph_destroy)(g.graph));
        Ok(())
    }

    /// The per-launch floor of `n` launches of a trivial kernel
    /// (`silu_mul` of 32 elements, each launch reading the previous one's
    /// output): direct launches against one graph of `n` chained nodes.
    pub fn launch_floor_study(&mut self, n: usize, reps: usize) -> Result<FloorStudy> {
        self.enter()?;
        let b = self.alloc_raw(256, true)?;
        let p = self.ptr(b.into(), 256)?;
        let args = [Arg::Ptr(p), Arg::Ptr(p + 128), Arg::Ptr(p + 128), Arg::U32(32)];
        let one = |nv: &mut NvBackend| nv.launch("silu_mul", (1, 1), 32, 0, &args);
        // warm
        for _ in 0..n {
            one(self)?;
        }
        cu!(self, (self.cu.ctx_synchronize)());
        let (mut enq, mut tot) = (f64::MAX, f64::MAX);
        for _ in 0..reps {
            let t = Instant::now();
            for _ in 0..n {
                one(self)?;
            }
            let e = t.elapsed().as_secs_f64();
            cu!(self, (self.cu.ctx_synchronize)());
            enq = enq.min(e);
            tot = tot.min(t.elapsed().as_secs_f64());
        }
        let launches: Vec<Launch> = (0..n).map(|_| Launch::new("silu_mul", (1, 1), 32, 0, &args)).collect();
        let mut g = self.graph_chain(launches.clone())?;
        let (built, both) = (g.build_s, g.instantiate_s);
        let (mut rep, mut rep_host) = (f64::MAX, f64::MAX);
        self.graph_replay(&g)?;
        cu!(self, (self.cu.ctx_synchronize)());
        for _ in 0..reps {
            let t = Instant::now();
            self.graph_replay(&g)?;
            let h = t.elapsed().as_secs_f64();
            cu!(self, (self.cu.ctx_synchronize)());
            rep = rep.min(t.elapsed().as_secs_f64());
            rep_host = rep_host.min(h);
        }
        let t = Instant::now();
        for (i, l) in launches.into_iter().enumerate() {
            self.graph_set_args(&mut g, i, l)?;
        }
        let set = t.elapsed().as_secs_f64();
        self.graph_free(g)?;
        crate::Backend::free(self, b)?;
        Ok(FloorStudy {
            n,
            enqueue_us: enq * 1e6 / n as f64,
            direct_us: tot * 1e6 / n as f64,
            build_us: built * 1e6,
            instantiate_us: both * 1e6,
            replay_us: rep * 1e6 / n as f64,
            replay_host_us: rep_host * 1e6,
            set_params_us: set * 1e6 / n as f64,
        })
    }
}
