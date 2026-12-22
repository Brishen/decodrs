//! `decodrs-gpu`: the tensor ops qwen35 / PTQ1_0 inference needs, behind a thin
//! backend trait.
//!
//! * [`Backend`] is the only thing model code sees: opaque buffer handles,
//!   alloc / upload / download / copy, and a modest set of (partly fused)
//!   tensor ops. It is object safe (`Box<dyn Backend>`).
//! * [`cpu::CpuBackend`] is a plain scalar Rust implementation. It is the
//!   test oracle for the GPU kernels and proves the trait is not
//!   NVIDIA-shaped.
//! * [`nv::NvBackend`] drives an NVIDIA GPU through the *driver* library
//!   `libcuda.so.1` only (hand-declared FFI, `dlopen`), with kernels
//!   hand-written in PTX (`kernels/*.ptx`) and assembled to SASS at build
//!   time. Tuned for an RTX 3080 (sm_86).
//! * [`nv2::Nv2Backend`] runs two such devices, the model's layers split
//!   between them (tuned on a pair of RTX 3090s).
//!
//! # Conventions shared by every op
//!
//! * Activations are `f32`, little endian, row-major `[n_tok, dim]`
//!   ("token-major"): element `(t, i)` lives at `t*dim + i`. This is the same
//!   memory order as ggml's `[dim, n_tok]` tensors.
//! * A [`View`] is `(buffer, byte offset)`. Offsets of f32 data must be
//!   multiples of 4 (f16 data: 2). Ops never bounds-check on the GPU; the
//!   backends check sizes on the host and return [`Error::Shape`].
//! * Unless an op says "in place OK", inputs and outputs must not overlap.
//! * Only one sequence (ggml `n_seqs == 1`) is supported.
//! * Ops are asynchronous on GPU backends; [`Backend::download`] and
//!   [`Backend::sync`] are the synchronisation points.

pub mod cpu;
pub mod fused;
pub mod host;
pub mod ink;
pub mod nv;
pub mod nv2;
pub mod ptq;
pub mod q3;
pub mod q4;
pub mod q6;
pub mod qmat;
pub mod require;
pub mod resident;
pub mod verify;
pub mod vision;

use std::fmt;

pub use fused::{glu_rows, DenseOut, GdnIn};

/// Error type of every backend call.
#[derive(Debug, Clone)]
pub enum Error {
    /// The backend cannot run on this machine (no device / driver).
    Unavailable(String),
    /// A driver / device call failed.
    Device(String),
    /// Arguments are inconsistent (sizes, alignment, unknown handle).
    Shape(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Unavailable(s) => write!(f, "backend unavailable: {}", s),
            Error::Device(s) => write!(f, "device error: {}", s),
            Error::Shape(s) => write!(f, "bad arguments: {}", s),
        }
    }
}
impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// Opaque handle to a backend-owned buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Buf(pub(crate) u32);

impl Buf {
    /// View starting `off` **bytes** into the buffer.
    pub fn at(self, off: usize) -> View {
        View { buf: self, off }
    }
    /// View starting `n` f32 elements into the buffer.
    pub fn at_f32(self, n: usize) -> View {
        View { buf: self, off: n * 4 }
    }
}

/// A position inside a buffer: `(buffer, byte offset)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct View {
    pub buf: Buf,
    pub off: usize,
}

impl From<Buf> for View {
    fn from(b: Buf) -> View {
        View { buf: b, off: 0 }
    }
}

impl View {
    /// Advance by `n` f32 elements.
    pub fn add_f32(self, n: usize) -> View {
        View { buf: self.buf, off: self.off + 4 * n }
    }
}

/// A PTQ1_0 weight matrix living on the backend, `rows x cols`
/// (`rows` = output features, `cols` = input features, `cols % 128 == 0`).
///
/// The device copy holds the on-disk 28-byte `block_ptq1_0` blocks
/// unmodified and at the same total size; a backend may only choose the
/// *order* of whole blocks (see [`nv::PtqLayout`]).
#[derive(Clone, Copy, Debug)]
pub struct PtqMat {
    pub buf: Buf,
    pub rows: usize,
    pub cols: usize,
}

/// Element type of a dense (non-ternary) weight matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F32,
    /// IEEE binary16.
    F16,
    /// bfloat16 (upper 16 bits of an f32), ggml type 30.
    BF16,
}

impl DType {
    pub fn size(self) -> usize {
        match self {
            DType::F32 => 4,
            _ => 2,
        }
    }
}

/// Which normalisation [`Backend::norm`] applies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NormKind {
    /// `y = x / sqrt(mean(x^2) + eps) * w` (ggml `rms_norm` + `mul`).
    Rms,
    /// `y = x / max(sqrt(sum(x^2)), eps) * w` (ggml `l2_norm`).
    L2,
}

/// Arguments of [`Backend::gdn_delta`] (gated-delta-net recurrence).
#[derive(Clone, Copy, Debug)]
pub struct GdnArgs {
    /// `[n_tok, 2*hk*s + hv*s]` f32: per token `q[hk][s] | k[hk][s] | v[hv][s]`
    /// (the SiLU'd conv output, *before* the q/k L2 norm).
    pub qkv: View,
    /// `[n_tok, hv]` f32 raw (pre-softplus) decay logits.
    pub alpha: View,
    /// `[n_tok, hv]` f32 raw (pre-sigmoid) write gates.
    pub beta: View,
    /// `[hv]` f32 `ssm_dt.bias`.
    pub dt_bias: View,
    /// `[hv]` f32 `ssm_a`.
    pub a: View,
    /// `[hv, s, s]` f32 recurrent state, updated in place. Element
    /// `(h, j, i)` at `(h*s + j)*s + i` is ggml's `s_out[j*S + i]`
    /// (i.e. `S[i][j]`, row `j` contiguous).
    pub state: View,
    /// `[n_tok, hv, s]` f32 output.
    pub out: View,
    pub n_tok: usize,
    /// number of q/k heads (16); v head `h` uses q/k head `h % hk`.
    pub hk: usize,
    /// number of v heads (48).
    pub hv: usize,
    /// head dim (128).
    pub s: usize,
    /// eps of the q/k L2 norm (`f_norm_rms_eps`).
    pub eps: f32,
}

/// Arguments of [`Backend::attention`].
#[derive(Clone, Copy, Debug)]
pub struct AttnArgs {
    /// `[n_tok, n_head, hd]` f32 queries (normed + RoPE'd).
    pub q: View,
    /// key cache, f16 `[n_kv.., n_head_kv, hd]`; row `p` = absolute position `p`.
    pub k_cache: View,
    /// value cache, same layout as `k_cache`.
    pub v_cache: View,
    /// `[n_tok, n_head, hd]` f32 output.
    pub out: View,
    /// number of query tokens; they are the *last* `n_tok` cache rows.
    pub n_tok: usize,
    /// total number of valid cache rows (past + the `n_tok` new ones).
    pub n_kv: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub hd: usize,
    /// score scale, `1/sqrt(hd)` for qwen35.
    pub scale: f32,
}

/// Arguments of [`Backend::attn_prep`]: what lies between an attention
/// layer's q+k+v product and its attention kernel, for `n_tok` tokens.
#[derive(Clone, Copy, Debug)]
pub struct AttnPrep {
    /// `[n_tok][n_head][2 * hd]`: per head the raw query, then its gate
    pub qf: View,
    /// `[n_tok][n_head_kv][hd]` raw keys and values
    pub k: View,
    pub v: View,
    /// out: `[n_tok][n_head][hd]` queries, normed and rotated
    pub qn: View,
    /// scratch `[n_tok][n_head_kv][hd]`; contents unspecified afterwards
    pub kn: View,
    /// out: the tokens' rows of the K and V caches, f16
    pub k_row: View,
    pub v_row: View,
    /// `[hd]` RMS norm weights of the query and key heads
    pub q_norm: View,
    pub k_norm: View,
    /// RoPE table rows of the tokens' positions
    pub cs: View,
    pub n_tok: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub hd: usize,
    pub n_rot: usize,
    pub eps: f32,
}

/// A key/value cache held in pages and read through a page table
/// (multi-sequence serving: sequences share the pages of a common prefix).
///
/// Position `p` of the sequence lives in page `p / page_rows` at row
/// `p % page_rows`. `table` holds one little-endian `u64` per page: the
/// page's byte offset from `pool`. Inside a page a layer's key block starts
/// at `k_off` and its value block at `v_off`, each `[page_rows][n_head_kv][hd]` f16.
#[derive(Clone, Copy, Debug)]
pub struct PagedKv {
    pub table: View,
    pub pool: View,
    pub k_off: usize,
    pub v_off: usize,
    /// a power of two, at least 16
    pub page_rows: usize,
}

/// Keys per chunk of [`Backend::attention_shared`]: four pages of 256.
pub const ATTN_CHUNK_KEYS: usize = 1024;

/// One sequence of [`Backend::attention_shared`]: its page table and length.
#[derive(Clone, Copy, Debug)]
pub struct SeqKv {
    pub table: View,
    /// valid cache rows, the row of the query included
    pub n_kv: usize,
}

/// [`Backend::attention_paged`] without a kernel of its own: copies the
/// sequence's pages into a contiguous scratch cache and runs the ordinary
/// kernels on it (correct on any backend, slow at depth).
pub fn attention_paged_gather<B: Backend + ?Sized>(be: &mut B, a: &AttnArgs, pg: &PagedKv, decode: bool) -> Result<()> {
    let row = a.n_head_kv * a.hd * 2;
    let n_pages = a.n_kv.div_ceil(pg.page_rows);
    let mut raw = vec![0u8; n_pages * 8];
    be.download(pg.table, &mut raw)?;
    let k = be.alloc((a.n_kv * row).max(16))?;
    let v = be.alloc((a.n_kv * row).max(16))?;
    for (i, e) in raw.chunks_exact(8).enumerate() {
        let page = pg.pool.off + u64::from_le_bytes(e.try_into().unwrap()) as usize;
        let rows = (a.n_kv - i * pg.page_rows).min(pg.page_rows);
        be.copy(View { buf: pg.pool.buf, off: page + pg.k_off }, k.at(i * pg.page_rows * row), rows * row)?;
        be.copy(View { buf: pg.pool.buf, off: page + pg.v_off }, v.at(i * pg.page_rows * row), rows * row)?;
    }
    let flat = AttnArgs { k_cache: k.into(), v_cache: v.into(), ..*a };
    let r = if decode { be.attention_pair(&flat) } else { be.attention(&flat) };
    let r = r.and_then(|_| be.sync());
    be.free(k)?;
    be.free(v)?;
    r
}

/// [`Backend::attn_prep`] as the six ops it stands for.
pub fn attn_prep_unfused<B: Backend + ?Sized>(be: &mut B, a: &AttnPrep) -> Result<()> {
    let (n, hd, kv_w) = (a.n_tok, a.hd, a.n_head_kv * a.hd);
    be.norm(NormKind::Rms, a.qf, 2 * hd, a.qn, n * a.n_head, hd, Some(a.q_norm), a.eps)?;
    be.norm(NormKind::Rms, a.k, hd, a.kn, n * a.n_head_kv, hd, Some(a.k_norm), a.eps)?;
    be.rope(a.qn, a.cs, n, a.n_head, hd, a.n_rot)?;
    be.rope(a.kn, a.cs, n, a.n_head_kv, hd, a.n_rot)?;
    be.store_f16(a.kn, a.k_row, n * kv_w)?;
    be.store_f16(a.v, a.v_row, n * kv_w)
}

/// Arguments of [`Backend::gdn_delta_spec`].
#[derive(Clone, Copy, Debug)]
pub struct GdnSpecArgs {
    /// As for [`Backend::gdn_delta`], except that `n_tok` counts the
    /// pre-roll token (if any) and `alpha` / `beta` hold only the gates of
    /// the tokens *after* it, row `i` starting `i * gate_stride` floats in.
    /// `qkv` and `out` have `n_tok` rows (the pre-roll token's first).
    pub gdn: GdnArgs,
    /// Distance in f32 between consecutive tokens' gate rows (`>= hv`).
    pub gate_stride: usize,
    /// `(alpha, beta)`, `[hv]` each: the gates of a pre-roll token 0.
    pub pre: Option<(View, View)>,
    /// The last token is speculative: it produces its output but the state
    /// is left as it was before it.
    pub spec: bool,
}

/// A dense 6-bit matrix (GGUF `Q6_K` weights, exactly) on the backend,
/// `rows x cols`, `cols % 256 == 0`. The backend chooses the layout.
#[derive(Clone, Copy, Debug)]
pub struct Q6Mat {
    pub buf: Buf,
    pub rows: usize,
    pub cols: usize,
}

/// A quantized weight matrix (any [`qmat::QFmt`]), or a stack of `n_mat` of
/// them (the experts of a MoE layer), on the backend: `rows x cols` each,
/// `cols` a multiple of [`qmat::QFmt::col_multiple`] (128; 256 for the K
/// and IQ grid formats). The backend chooses the layout ([`qmat`]).
#[derive(Clone, Copy, Debug)]
pub struct QMat {
    pub fmt: qmat::QFmt,
    pub buf: Buf,
    pub rows: usize,
    pub cols: usize,
    pub n_mat: usize,
    /// `[n_mat]` f32: matrix `m`'s products are multiplied by `scale[m]`
    /// (the GGUF's per-expert `.scale` tensor); `None` = 1.
    pub scale: Option<Buf>,
}

/// One product of [`Backend::linear_q_many`]: `y = W x` for a single
/// matrix (`n_mat == 1`).
#[derive(Clone, Copy, Debug)]
pub struct QLinear {
    pub w: QMat,
    pub x: View,
    pub y: View,
}

/// A MoE layer's expert products ([`Backend::linear_q_moe`]): the routed
/// experts' gate/up GLU (`glu`, a `load_qmat_glu` stack) and down product,
/// and the shared expert (`sh_gate`, `sh_up`, `sh_down`, single matrices).
#[derive(Clone, Copy, Debug)]
pub struct QMoe {
    pub glu: QMat,
    pub down: QMat,
    pub sh_gate: QMat,
    pub sh_up: QMat,
    pub sh_down: QMat,
    /// `[n_rows][cols]`
    pub x: View,
    /// device `u32 [n_rows][k]`
    pub ids: View,
    pub k: usize,
    /// routed GLU `[n_rows][k][nff]`, routed down `[n_rows][k][down.rows]`
    pub act: View,
    pub y: View,
    /// shared expert scratch `[2 n_rows][nsh]` (contents unspecified
    /// afterwards), output `[n_rows][sh_down.rows]`
    pub sh_gu: View,
    pub sh_y: View,
    pub n_rows: usize,
}

/// [`Backend::linear_q_moe`]'s definition: the three calls.
pub fn linear_q_moe_unfused<B: Backend + ?Sized>(be: &mut B, m: &QMoe) -> Result<()> {
    be.linear_q_experts_glu(&m.glu, m.x, m.ids, m.k, m.act, m.n_rows)?;
    be.linear_q_experts(&m.down, m.act, true, m.ids, m.k, m.y, m.n_rows)?;
    be.linear_q_glu_down(&m.sh_gate, &m.sh_up, &m.sh_down, m.x, m.sh_gu, m.sh_y, m.n_rows)
}

/// The op-level GPU adapter. A different vendor implements this trait with
/// its own kernels; model code is written against it only.
pub trait Backend {
    /// Short backend name (`"cpu"`, `"nv"`).
    fn name(&self) -> &'static str;

    // ------------------------------------------------------------ memory

    /// Allocate `bytes` bytes, zero-initialised.
    fn alloc(&mut self, bytes: usize) -> Result<Buf>;
    /// Release a buffer (also for [`PtqMat::buf`]).
    fn free(&mut self, buf: Buf) -> Result<()>;
    /// Size in bytes of a buffer.
    fn size_of(&self, buf: Buf) -> Result<usize>;
    /// Copy host bytes into a buffer.
    fn upload(&mut self, dst: View, data: &[u8]) -> Result<()>;
    /// Copy buffer bytes to the host. Waits for all pending ops.
    fn download(&mut self, src: View, out: &mut [u8]) -> Result<()>;
    /// Device-to-device copy (state snapshot / restore, KV shifts).
    /// Regions must not overlap.
    fn copy(&mut self, src: View, dst: View, bytes: usize) -> Result<()>;
    /// Set `bytes` bytes at `dst` to zero (resetting recurrent state).
    fn zero(&mut self, dst: View, bytes: usize) -> Result<()> {
        let chunk = vec![0u8; bytes.min(1 << 20)];
        let mut done = 0;
        while done < bytes {
            let n = chunk.len().min(bytes - done);
            self.upload(View { buf: dst.buf, off: dst.off + done }, &chunk[..n])?;
            done += n;
        }
        Ok(())
    }
    /// Wait until every queued op has finished.
    fn sync(&mut self) -> Result<()>;
    /// `(free, total)` device memory in bytes (host RAM figures are not
    /// reported by the CPU backend: it returns `(usize::MAX, usize::MAX)`).
    fn mem_info(&self) -> Result<(usize, usize)>;

    // ----------------------------------------------------------- weights

    /// Hint that about `bytes` bytes of PTQ1_0 matrices are about to be
    /// loaded with [`Backend::load_ptq1_0`]. A backend whose allocator rounds
    /// every allocation up (a GPU driver: 2 MiB pages) can then carve them
    /// from one allocation; freeing the matrices releases it. Optional.
    fn reserve_weights(&mut self, bytes: usize) -> Result<()> {
        let _ = bytes;
        Ok(())
    }

    /// Hint that the weights loaded from now on belong to part `part` of
    /// `parts` consecutive parts of the model (a layer, then the head). A
    /// backend spanning several devices places whole parts on one device;
    /// everyone else ignores it. Optional.
    fn place_hint(&mut self, part: usize, parts: usize) -> Result<()> {
        let _ = (part, parts);
        Ok(())
    }

    /// How many devices the backend spans ([`Backend::place_hint`] puts
    /// weights on one of them). 1 for a single-device backend.
    fn devices(&self) -> usize {
        1
    }

    /// Load the weights from now on onto the next device after the one the
    /// last [`Backend::place_hint`] chose (until the next hint): for a
    /// matrix split across devices. A no-op for single-device backends.
    fn place_other(&mut self) -> Result<()> {
        Ok(())
    }

    /// Place subsequently loaded weights on a specific device `d` (`< devices()`).
    /// A no-op for single-device backends.
    fn place_device(&mut self, d: usize) -> Result<()> {
        let _ = d;
        Ok(())
    }

    /// How many devices hold a full copy of the PTQ1_0 weights, so that ops
    /// can be steered to any of them with [`Backend::on_replica`]. 1 unless
    /// the backend spans devices and was asked to replicate.
    fn replicas(&self) -> usize {
        1
    }

    /// Run the ops issued from now on on replica `r` (`< replicas()`), or
    /// wherever the backend sees fit with `None`. Results do not depend on
    /// it. A no-op for single-device backends.
    fn on_replica(&mut self, r: Option<usize>) -> Result<()> {
        let _ = r;
        Ok(())
    }

    /// Steer device-agnostic ops (norms, RoPE, attention, recurrence, etc.)
    /// to device `d` (`< devices()`), or let the backend choose with `None`.
    /// Unlike [`Backend::on_replica`], this works even when weights are
    /// sharded rather than replicated (symmetric tensor parallelism).
    /// A no-op for single-device backends.
    fn on_device(&mut self, d: Option<usize>) -> Result<()> {
        let _ = d;
        Ok(())
    }

    /// Ensure `bytes` at `v` are current on every device of a multi-device
    /// backend (e.g. mirroring the initial residual stream before a
    /// tensor-parallel forward pass). A no-op for single-device backends.
    fn mirror(&mut self, v: View, bytes: usize) -> Result<()> {
        let _ = (v, bytes);
        Ok(())
    }

    /// Tensor-parallel all-reduce + residual add: `x[i] = (t0[i] + t1[i]) + x[i]`
    /// for `n` f32 elements, where `t0` holds device 0's partial sum and `t1`
    /// holds device 1's partial sum, leaving `x` identical and current on
    /// every device.
    fn all_reduce_add(&mut self, t0: View, t1: View, x: View, n: usize) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        self.add(t0, t1, t0, n)?;
        self.add(t0, x, x, n)
    }

    /// Bring `bytes` at `v` to the replica set with
    /// [`on_replica`](Backend::on_replica) ahead of the op that will read
    /// them there. Only a matter of when a cross-device copy is queued:
    /// issued before the other replica is given more work, it does not wait
    /// for that work. A no-op for single-device backends.
    fn fetch(&mut self, v: View, bytes: usize) -> Result<()> {
        let _ = (v, bytes);
        Ok(())
    }

    /// Take a PTQ1_0 matrix exactly as stored in the GGUF: `rows` rows of
    /// `cols/128` 28-byte blocks (`data.len() == rows*cols/128*28`).
    fn load_ptq1_0(&mut self, data: &[u8], rows: usize, cols: usize) -> Result<PtqMat>;

    // ------------------------------------------------------------ linear

    /// `y[t, r] = sum_c W[r, c] * x[t, c]`, `x: [n_tok, cols]`,
    /// `y: [n_tok, rows]`. No bias. This is >90 % of the run time.
    ///
    /// Accuracy contract: for `n_tok` below the backend's batch threshold the
    /// result is the exact f32 dot product up to summation order; above it
    /// the NVIDIA backend rounds activations to 16-bit fixed point per
    /// 128-column block first (see `nv`).
    fn linear_ptq1_0(&mut self, w: &PtqMat, x: View, y: View, n_tok: usize) -> Result<()>;

    /// [`Backend::linear_ptq1_0`] for a *stacked* matrix: several projections
    /// of the same input whose on-disk bytes were concatenated row-wise and
    /// loaded as one matrix (e.g. `ffn_up ++ ffn_gate`, `attn_qkv ++
    /// attn_gate`, `attn_q ++ attn_k ++ attn_v`). `outs` lists 1..=3
    /// `(rows_i, y_i)` segments in row order, `sum rows_i == w.rows`; segment
    /// `i` is written as its own `[n_tok, rows_i]` array at `y_i`.
    ///
    /// One call replaces up to three and shares the per-input work between
    /// them; prefer it wherever projections share an input.
    fn linear_ptq1_0_split(&mut self, w: &PtqMat, x: View, outs: &[(usize, View)], n_tok: usize) -> Result<()>;

    /// Dense `y[t, r] = sum_c W[r, c] * x[t, c]` for small F32/F16/BF16
    /// matrices stored row-major `[rows, cols]` at `w` (e.g. `ssm_alpha`,
    /// `ssm_beta`: 48 x 5120 BF16).
    fn linear_dense(&mut self, w: View, dtype: DType, rows: usize, cols: usize, x: View, y: View, n_tok: usize) -> Result<()>;

    /// Token-embedding gather: `y[t, :] = dequant(table[ids[t], :])`.
    /// `table` is an on-disk-order (row-major) PTQ1_0 matrix uploaded with
    /// [`Backend::upload`] (`cols/128*28` bytes per row); `y: [ids.len(), cols]`.
    fn embed_ptq1_0(&mut self, table: View, cols: usize, ids: &[u32], y: View) -> Result<()>;

    // ------------------------------------------------------------- glue

    /// Blockwise normalised Walsh-Hadamard transform (Sylvester order) of
    /// every `block`-wide slice of every token row:
    /// `y = H (s ∘ x) / sqrt(block)` when `sign_after == false`, or
    /// `y = s ∘ (H x) / sqrt(block)` when `sign_after == true`
    /// (`signs: [width]` f32 of ±1, `None` = all ones).
    /// `width % block == 0`, `block` a power of two ≤ 1024. In place OK.
    #[allow(clippy::too_many_arguments)]
    fn hadamard(&mut self, x: View, y: View, n_tok: usize, width: usize, block: usize, signs: Option<View>, sign_after: bool) -> Result<()>;

    /// Group normalisation over `n_groups` groups of `dim` elements:
    /// group `g` reads `x[g*x_stride .. g*x_stride + dim]` (strides in f32
    /// elements) and writes `y[g*dim .. (g+1)*dim]`.
    /// `weight: [dim]` is applied elementwise (broadcast over groups),
    /// `None` = ones. In place OK when `x_stride == dim`.
    ///
    /// Used for layer norms (`n_groups = n_tok, dim = 5120`), per-head Q/K
    /// norms (`dim = 256`, Q read with `x_stride = 512` out of the joint
    /// Q|gate projection), the GDN output norm (`dim = 128`).
    #[allow(clippy::too_many_arguments)]
    fn norm(&mut self, kind: NormKind, x: View, x_stride: usize, y: View, n_groups: usize, dim: usize, weight: Option<View>, eps: f32) -> Result<()>;

    /// `y[i] = a[i] + b[i]`, `n` elements. In place OK (y may be a or b).
    fn add(&mut self, a: View, b: View, y: View, n: usize) -> Result<()>;

    /// `y[i] = silu(gate[i]) * x[i]`, `silu(g) = g / (1 + exp(-g))`.
    /// (SwiGLU FFN, GDN gated norm.) In place OK.
    fn silu_mul(&mut self, gate: View, x: View, y: View, n: usize) -> Result<()>;

    /// LayerNorm of `rows` rows of `dim` (`x, y: [rows][dim]`, in place OK):
    /// `y = (x - mean) / sqrt(var + eps) * w + b` (ggml `norm`, `mul`, `add`;
    /// the vision encoder). Defined by [`vision::layer_norm_rows`].
    #[allow(clippy::too_many_arguments)]
    fn layer_norm(&mut self, x: View, y: View, rows: usize, dim: usize, w: View, b: View, eps: f32) -> Result<()> {
        vision::layer_norm_host(self, x, y, rows, dim, w, b, eps)
    }

    /// `y[r][c] = x[r][c] + b[c]` (`x, y: [rows][width]`, in place OK).
    fn add_bias(&mut self, x: View, b: View, y: View, rows: usize, width: usize) -> Result<()> {
        vision::add_bias_host(self, x, b, y, rows, width)
    }

    /// `y[i] = gelu(x[i])`, ggml's tanh form ([`vision::gelu`]). In place OK.
    fn gelu(&mut self, x: View, y: View, n: usize) -> Result<()> {
        vision::gelu_host(self, x, y, n)
    }

    /// Non-causal attention: every one of the `n` queries sees all `n` keys.
    /// `q, k, v, out: [n][n_head][hd]`; scores times `scale`. Defined by
    /// [`vision::attention_full_rows`].
    #[allow(clippy::too_many_arguments)]
    fn attention_full(&mut self, q: View, k: View, v: View, out: View, n: usize, n_head: usize, hd: usize, scale: f32) -> Result<()> {
        vision::attention_full_host(self, q, k, v, out, n, n_head, hd, scale)
    }

    /// `y[g*dim + i] = x[g*dim + i] * sigmoid(gate[g*gate_stride + i])`
    /// for `g < n_groups, i < dim` (attention output gate; the gate lives
    /// interleaved in the joint Q|gate projection). In place OK for x/y.
    #[allow(clippy::too_many_arguments)]
    fn sigmoid_mul(&mut self, gate: View, gate_stride: usize, x: View, y: View, n_groups: usize, dim: usize) -> Result<()>;

    /// Rotary embedding, in place, NEOX pairing as used by ggml's MROPE:
    /// for each token `t`, head `h`, `i < n_rot/2`:
    /// `(x0, x1) = (x[i], x[i + n_rot/2])` ->
    /// `(x0*cos - x1*sin, x0*sin + x1*cos)` with
    /// `(cos, sin) = cs[t, i, 0..2]`. Elements `>= n_rot` are untouched.
    /// `x: [n_tok, n_head, hd]`, `cs: [n_tok, n_rot/2, 2]` f32
    /// (see [`host::mrope_table`]).
    fn rope(&mut self, x: View, cs: View, n_tok: usize, n_head: usize, hd: usize, n_rot: usize) -> Result<()>;

    /// Convert `n` f32 at `x` to IEEE f16 (round to nearest even) at `dst`.
    /// This is how K/V rows are appended to a KV cache.
    fn store_f16(&mut self, x: View, dst: View, n: usize) -> Result<()>;

    /// Tiled -> grouped head order (the `gdn_v_grouped` Hadamard fold):
    /// `y[t, k*rep + r, :] = x[t, r*nk + k, :]` for `k < nk, r < rep`,
    /// heads `hd` wide; `x, y: [n_tok, nk*rep, hd]`.
    fn regroup_heads(&mut self, x: View, y: View, n_tok: usize, hd: usize, nk: usize, rep: usize) -> Result<()>;

    // -------------------------------------------------------- attention

    /// Causal scaled-dot-product attention of `n_tok` new queries over a
    /// KV cache. Query `t` sits at absolute position `p = n_kv - n_tok + t`
    /// and attends cache rows `0..=p`. Head `h` uses KV head
    /// `h / (n_head / n_head_kv)`.
    ///
    /// `out[t, h, :] = sum_j softmax_j(scale * <q[t,h], K[j,kvh]>) * V[j,kvh]`
    fn attention(&mut self, a: &AttnArgs) -> Result<()>;

    // ---------------------------------------------------- gated delta net

    /// Causal depthwise conv1d with carried state, then SiLU.
    ///
    /// `x: [n_tok, ch]`, `state: [ch, ks-1]` (per channel the previous
    /// `ks-1` inputs, oldest first), `kernel: [ch, ks]`.
    /// With `in_c = state[c] ++ x[:, c]`:
    /// `y[t, c] = silu(sum_{i<ks} in_c[t + i] * kernel[c, i])`,
    /// then `state[c] = last ks-1 entries of in_c`. `y: [n_tok, ch]`.
    #[allow(clippy::too_many_arguments)]
    fn conv_silu(&mut self, x: View, state: View, kernel: View, y: View, n_tok: usize, ch: usize, ks: usize) -> Result<()>;

    /// The gated-delta-rule recurrence (ggml `gated_delta_net` with raw
    /// gates), sequential over tokens, independent per v-head. Per token `t`
    /// and v-head `h` (q/k head `hq = h % hk`), with
    /// `q̂ = l2norm(q[t,hq])`, `k̂ = l2norm(k[t,hq])` (`x / max(|x|, eps)`),
    /// `β = sigmoid(beta[t,h])`,
    /// `g = a[h] * softplus(alpha[t,h] + dt_bias[h])` (softplus(x) = x for x > 20):
    ///
    /// ```text
    /// M        *= exp(g)                      (M = state[h], [s, s])
    /// d[j]      = (v[t,h,j] - <M[j,:], k̂>) * β
    /// M[j,:]   += d[j] * k̂
    /// out[t,h,j] = <M[j,:], q̂> / sqrt(s)
    /// ```
    fn gdn_delta(&mut self, a: &GdnArgs) -> Result<()>;

    // ------------------------------------------------------ fused ops
    //
    // Each of these is *defined* as the sequence of primitive ops in its
    // default body (which is what the CPU backend runs); a backend
    // overrides one only to do the same thing in fewer launches. A decode
    // step is ~1500 kernel launches with the primitives alone, and a tiny
    // kernel costs 2-5 us whatever it computes.

    /// [`Backend::linear_ptq1_0`] plus the residual update:
    /// `y[t, r] = res[t, r] + sum_c W[r, c] * x[t, c]`. `y` may be `res`.
    fn linear_ptq1_0_add(&mut self, w: &PtqMat, x: View, res: View, y: View, n_tok: usize) -> Result<()> {
        let tmp = self.alloc((n_tok * w.rows * 4).max(4))?;
        let r = self.linear_ptq1_0(w, x, tmp.into(), n_tok).and_then(|_| self.add(res, tmp.into(), y, n_tok * w.rows));
        self.free(tmp)?;
        r
    }

    /// RMS layer norm of every `[width]` row followed by the Hadamard fold
    /// of the result:
    /// `h = x / sqrt(mean(x^2) + eps) * weight`, `y = H (signs ∘ h) / sqrt(block)`.
    /// `h` itself is also written to `y_norm` when given (a consumer that is
    /// not folded). `x` must not overlap `y` or `y_norm`.
    #[allow(clippy::too_many_arguments)]
    fn norm_hadamard(&mut self, x: View, y_norm: Option<View>, y: View, n_tok: usize, width: usize, weight: Option<View>, eps: f32, block: usize, signs: Option<View>) -> Result<()> {
        let h = y_norm.unwrap_or(y);
        self.norm(NormKind::Rms, x, width, h, n_tok, width, weight, eps)?;
        self.hadamard(h, y, n_tok, width, block, signs, false)
    }

    /// What sits between a product and the folded linear that consumes it:
    /// optional per-head RMS norm (`head_norm = (weight [hd], hd, eps)`),
    /// optional SiLU gate, optional tiled -> grouped head regroup
    /// (`regroup = (hd, nk, rep)`, see [`Backend::regroup_heads`]), then the
    /// Hadamard fold:
    ///
    /// ```text
    /// v = x                                   [n_tok, width]
    /// v = rms_norm_hd(v; weight)              if head_norm
    /// v = silu(gate) * v                      if gate
    /// v = regroup_heads(v)                    if regroup
    /// y = H (signs ∘ v) / sqrt(block)
    /// ```
    ///
    /// `x` is scratch: its contents are unspecified afterwards. `y` may be
    /// `x` when `regroup` is `None`.
    #[allow(clippy::too_many_arguments)]
    fn gated_fold(
        &mut self,
        x: View,
        gate: Option<View>,
        y: View,
        n_tok: usize,
        width: usize,
        block: usize,
        signs: Option<View>,
        head_norm: Option<(View, usize, f32)>,
        regroup: Option<(usize, usize, usize)>,
    ) -> Result<()> {
        if let Some((weight, hd, eps)) = head_norm {
            if hd == 0 || width % hd != 0 {
                return Err(Error::Shape("gated_fold: head dim must divide the width".into()));
            }
            self.norm(NormKind::Rms, x, hd, x, n_tok * (width / hd), hd, Some(weight), eps)?;
        }
        if let Some(g) = gate {
            self.silu_mul(g, x, x, n_tok * width)?;
        }
        let src = match regroup {
            Some((hd, nk, rep)) => {
                if hd * nk * rep != width {
                    return Err(Error::Shape("gated_fold: regroup geometry does not match the width".into()));
                }
                self.regroup_heads(x, y, n_tok, hd, nk, rep)?;
                y
            }
            None => x,
        };
        self.hadamard(src, y, n_tok, width, block, signs, false)
    }

    // -------------------------------------------------- provided helpers

    /// Upload f32 values.
    fn upload_f32(&mut self, dst: View, data: &[f32]) -> Result<()> {
        self.upload(dst, host::f32_bytes(data))
    }
    /// Download `n` f32 values.
    fn download_f32(&mut self, src: View, n: usize) -> Result<Vec<f32>> {
        let mut v = vec![0f32; n];
        self.download(src, host::f32_bytes_mut(&mut v))?;
        Ok(v)
    }
    /// Allocate a buffer holding `data`.
    fn alloc_f32(&mut self, data: &[f32]) -> Result<Buf> {
        let b = self.alloc(data.len().max(1) * 4)?;
        self.upload_f32(b.into(), data)?;
        Ok(b)
    }

    // ------------------------------------- draft-and-verify decode, MTP head
    //
    // Speculative decoding evaluates [token, drafted token] in one pass and
    // may throw the draft away. The recurrent ops below leave the carried
    // state *before* the speculative token; a later pass folds an accepted
    // draft in by replaying it as a pre-roll token (same arithmetic as if it
    // had been evaluated normally, so the state is bit-identical).

    /// [`Backend::conv_silu`] over the rows `[pre] ++ x[0..n_tok]`
    /// (`pre: [ch]`, optional), writing one output row per input row to `y`,
    /// and carrying the window as it is after the first `n_keep` of those
    /// rows (`n_keep <= rows`; `n_keep == rows` without `pre` is exactly
    /// `conv_silu`).
    #[allow(clippy::too_many_arguments)]
    fn conv_silu_spec(&mut self, pre: Option<View>, x: View, state: View, kernel: View, y: View, n_tok: usize, ch: usize, ks: usize, n_keep: usize) -> Result<()> {
        let npre = pre.is_some() as usize;
        let rows = npre + n_tok;
        if n_keep > rows || ks < 2 {
            return Err(Error::Shape("conv_silu_spec: n_keep exceeds the number of rows".into()));
        }
        if rows == 0 {
            return Ok(());
        }
        let xs = self.alloc(rows * ch * 4)?;
        let st = self.alloc((ch * (ks - 1) * 4).max(4))?;
        let r = (|| {
            if let Some(p) = pre {
                self.copy(p, xs.into(), ch * 4)?;
            }
            if n_tok > 0 {
                self.copy(x, xs.at_f32(npre * ch), n_tok * ch * 4)?;
            }
            if n_keep > 0 {
                self.conv_silu(xs.into(), state, kernel, y, n_keep, ch, ks)?;
            }
            if n_keep < rows {
                self.copy(state, st.into(), ch * (ks - 1) * 4)?;
                self.conv_silu(xs.at_f32(n_keep * ch), st.into(), kernel, y.add_f32(n_keep * ch), rows - n_keep, ch, ks)?;
            }
            Ok(())
        })();
        self.free(xs)?;
        self.free(st)?;
        r
    }

    /// [`Backend::gdn_delta`] with an optional pre-roll token and an
    /// optional speculative last token, see [`GdnSpecArgs`].
    fn gdn_delta_spec(&mut self, a: &GdnSpecArgs) -> Result<()> {
        let g = a.gdn;
        let (l, hv, s) = (g.n_tok, g.hv, g.s);
        let npre = a.pre.is_some() as usize;
        if l < npre + a.spec as usize || a.gate_stride < hv {
            return Err(Error::Shape("gdn_delta_spec: n_tok must cover the pre-roll and speculative tokens".into()));
        }
        if l == 0 {
            return Ok(());
        }
        let al = self.alloc(l * hv * 4)?;
        let be = self.alloc(l * hv * 4)?;
        let st = self.alloc((hv * s * s * 4).max(4))?;
        let r = (|| {
            if let Some((pa, pb)) = a.pre {
                self.copy(pa, al.into(), hv * 4)?;
                self.copy(pb, be.into(), hv * 4)?;
            }
            for t in npre..l {
                self.copy(g.alpha.add_f32((t - npre) * a.gate_stride), al.at_f32(t * hv), hv * 4)?;
                self.copy(g.beta.add_f32((t - npre) * a.gate_stride), be.at_f32(t * hv), hv * 4)?;
            }
            let n_upd = l - a.spec as usize;
            if n_upd > 0 {
                self.gdn_delta(&GdnArgs { alpha: al.into(), beta: be.into(), n_tok: n_upd, ..g })?;
            }
            if a.spec {
                let w = 2 * g.hk * s + hv * s;
                self.copy(g.state, st.into(), hv * s * s * 4)?;
                self.gdn_delta(&GdnArgs {
                    qkv: g.qkv.add_f32(n_upd * w),
                    alpha: al.at_f32(n_upd * hv),
                    beta: be.at_f32(n_upd * hv),
                    state: st.into(),
                    out: g.out.add_f32(n_upd * hv * s),
                    n_tok: 1,
                    ..g
                })?;
            }
            Ok(())
        })();
        self.free(al)?;
        self.free(be)?;
        self.free(st)?;
        r
    }

    /// [`Backend::gdn_delta`] over `a.n_tok` rows, keeping only the state after
    /// the first `n_keep` tokens (`n_keep <= a.n_tok`); the trailing
    /// `a.n_tok - n_keep` tokens are speculative and produce their outputs
    /// without persisting their state updates.
    fn gdn_delta_keep(&mut self, a: &GdnArgs, n_keep: usize) -> Result<()> {
        if n_keep > a.n_tok {
            return Err(Error::Shape("gdn_delta_keep: n_keep exceeds n_tok".into()));
        }
        if a.n_tok == 0 {
            return Ok(());
        }
        if n_keep == a.n_tok {
            return self.gdn_delta(a);
        }
        let (hv, s) = (a.hv, a.s);
        let spec = a.n_tok - n_keep;
        let w = 2 * a.hk * s + hv * s;
        if n_keep > 0 {
            self.gdn_delta(&GdnArgs { n_tok: n_keep, ..*a })?;
        }
        let st = self.alloc((hv * s * s * 4).max(4))?;
        let r = (|| {
            self.copy(a.state, st.into(), hv * s * s * 4)?;
            self.gdn_delta(&GdnArgs {
                qkv: a.qkv.add_f32(n_keep * w),
                alpha: a.alpha.add_f32(n_keep * hv),
                beta: a.beta.add_f32(n_keep * hv),
                state: st.into(),
                out: a.out.add_f32(n_keep * hv * s),
                n_tok: spec,
                ..*a
            })
        })();
        self.free(st)?;
        r
    }

    /// Pause (`true`) or resume (`false`) recorded-pass CUDA graph replay for
    /// large compute-bound passes (e.g. prefill chunks) where graphs add
    /// instantiation overhead without helping. No-op on backends without replay.
    fn set_pass_replay_paused(&mut self, _paused: bool) -> Result<()> {
        Ok(())
    }

    /// Take a `Q6_K` matrix exactly as stored in the GGUF: `rows` rows of
    /// `cols/256` 210-byte blocks (see [`q6`]).
    fn load_q6k(&mut self, data: &[u8], rows: usize, cols: usize) -> Result<Q6Mat> {
        let _ = (data, rows, cols);
        Err(Error::Unavailable(format!("{}: Q6_K matrices are not implemented", self.name())))
    }

    /// `y[t, r] = [add[t, r] +] sum_c W[r, c] * x[t, c]` for a [`Q6Mat`],
    /// exact f32 up to summation order. `outs` splits the rows like
    /// [`Backend::linear_ptq1_0_split`] (1..=3 segments); `add` needs a
    /// single segment and may be the output itself.
    fn linear_q6k(&mut self, w: &Q6Mat, x: View, outs: &[(usize, View)], n_tok: usize, add: Option<View>) -> Result<()> {
        let _ = (w, x, outs, n_tok, add);
        Err(Error::Unavailable(format!("{}: Q6_K matrices are not implemented", self.name())))
    }

    /// Verify weight uploads from now on ([`verify`]): `load_qmat` reads
    /// its device image back and repairs it, and [`Backend::upload_verified`]
    /// is what the loaders call. Off by default; a backend without device
    /// memory may ignore it.
    fn set_verify_uploads(&mut self, on: bool) {
        let _ = on;
    }

    /// Name of the weight the next uploads belong to (for the mismatch log).
    fn set_upload_label(&mut self, label: &str) {
        let _ = label;
    }

    /// `upload`, then read back, compare, re-upload what differs (up to
    /// [`verify::RETRIES`] times) and fail if it still differs.
    fn upload_verified(&mut self, dst: View, data: &[u8], what: &str) -> Result<()> {
        verify::upload_verified(self, dst, data, what)
    }

    /// A verified upload finished: remember `data`'s block sums for
    /// [`Backend::verify_resident`] (device backends, when [`resident::enabled`]).
    fn note_resident(&mut self, dst: View, data: &[u8], what: &str) {
        let _ = (dst, data, what);
    }

    /// Download every weight noted at upload and compare it with its sums
    /// ([`resident`]): `(bytes read, one line per block that changed)`.
    /// Nothing to read unless `DECODRS_VERIFY_RESIDENT=1` was set at load.
    fn verify_resident(&mut self) -> Result<(usize, Vec<String>)> {
        Ok((0, Vec::new()))
    }

    /// Take a quantized matrix (any [`qmat::QFmt`]: `QFmt::from_ggml` of
    /// the tensor's type), or a stack of `n_mat` (experts), exactly as
    /// stored in the GGUF (`cols` = ne0, `rows` = ne1, `n_mat` = ne2), with
    /// its optional per-matrix scale. Free with [`QMat::buf`] and
    /// [`QMat::scale`].
    fn load_qmat(&mut self, fmt: qmat::QFmt, data: &[u8], rows: usize, cols: usize, n_mat: usize, scale: Option<&[f32]>) -> Result<QMat> {
        let _ = (fmt, data, rows, cols, n_mat, scale);
        Err(Error::Unavailable(format!("{}: Q8_0 / NVFP4 matrices are not implemented", self.name())))
    }

    /// `y[t, r] = scale * sum_c W[r, c] * x[t, c]` for a single matrix
    /// (`n_mat == 1`), `x: [n_rows, cols]`, `y: [n_rows, rows]`. GPU
    /// backends round `x` as [`qmat::arith`] defines; row `t` of the
    /// result never depends on `n_rows` or the other rows.
    fn linear_q(&mut self, w: &QMat, x: View, y: View, n_rows: usize) -> Result<()> {
        let _ = (w, x, y, n_rows);
        Err(Error::Unavailable(format!("{}: Q8_0 / NVFP4 matrices are not implemented", self.name())))
    }

    /// Several single-matrix products of `n_rows` rows each (the
    /// projections of an attention layer; inputs may be shared or not):
    /// every result is exactly what [`Backend::linear_q`] gives for it. A
    /// GPU backend may run them in one launch.
    fn linear_q_many(&mut self, ops: &[QLinear], n_rows: usize) -> Result<()> {
        for o in ops {
            self.linear_q(&o.w, o.x, o.y, n_rows)?;
        }
        Ok(())
    }

    /// The expert products of a MoE layer: for each row `t < n_rows` and
    /// slot `j < k`, with `e = ids[t, j]` (device `u32 [n_rows, k]`, never
    /// read back), `y[t, j] = scale[e] * W[e] x[t]` (`x_per_slot == false`,
    /// `x: [n_rows, cols]`, the gate+up product) or `W[e] x[t, j]`
    /// (`x_per_slot`, `x: [n_rows, k, cols]`, the down product);
    /// `y: [n_rows, k, rows]`. Ids must be `< n_mat`. Same arithmetic and
    /// row independence as [`Backend::linear_q`]: a (row, slot) result
    /// does not depend on the other rows, slots or experts of the call.
    #[allow(clippy::too_many_arguments)]
    fn linear_q_experts(&mut self, w: &QMat, x: View, x_per_slot: bool, ids: View, k: usize, y: View, n_rows: usize) -> Result<()> {
        let _ = (w, x, x_per_slot, ids, k, y, n_rows);
        Err(Error::Unavailable(format!("{}: Q8_0 / NVFP4 matrices are not implemented", self.name())))
    }

    /// Rows `ids` of a `Q8_0` table (`n_mat == 1`, row = token), each
    /// dequantised exactly (times the scale, if any): `y: [ids.len(), cols]`.
    fn embed_q(&mut self, w: &QMat, ids: &[u32], y: View) -> Result<()> {
        let _ = (w, ids, y);
        Err(Error::Unavailable(format!("{}: Q8_0 / NVFP4 matrices are not implemented", self.name())))
    }

    /// [`Backend::load_qmat`] of a gate and an up stack of the same format
    /// (`n_mat` matrices of `nff x cols` each, as on disk) as one stack of
    /// `[gate_e ; up_e]` matrices (`rows = 2 nff`), for
    /// [`Backend::linear_q_experts_glu`] and [`Backend::linear_q_glu`].
    fn load_qmat_glu(&mut self, fmt: qmat::QFmt, gate: &[u8], up: &[u8], nff: usize, cols: usize, n_mat: usize) -> Result<QMat> {
        self.load_qmat_glu_scaled(fmt, gate, up, nff, cols, n_mat, None)
    }

    /// Convert one matrix (`n_mat = 1`) from raw ggml row bytes into this backend's
    /// device-packed byte layout (identity on CPU; `qmat::to_device` on NVIDIA).
    fn pack_qmat_mat(&self, _fmt: qmat::QFmt, raw: &[u8], _rows: usize, _cols: usize) -> Vec<u8> {
        raw.to_vec()
    }

    /// Overwrite matrix `slot` (`0..dst.n_mat`) inside a resident [`QMat`] with
    /// pre-packed bytes from [`Self::pack_qmat_mat`] and optional per-matrix `scale`.
    fn upload_qmat_slot(&mut self, dst: &QMat, slot: usize, packed: &[u8], scale: Option<f32>) -> Result<()> {
        if slot >= dst.n_mat {
            return Err(Error::Shape(format!("upload_qmat_slot: slot {slot} >= n_mat {}", dst.n_mat)));
        }
        self.upload(View { buf: dst.buf, off: slot * packed.len() }, packed)?;
        if let (Some(sb), Some(sc)) = (dst.scale, scale) {
            self.upload(View { buf: sb, off: slot * 4 }, &sc.to_le_bytes())?;
        }
        Ok(())
    }

    /// Like [`Backend::load_qmat_glu`], with an optional per-expert output scale
    /// (shared by `gate_e` and `up_e`, e.g. NVFP4 `weight_scale_2`).
    #[allow(clippy::too_many_arguments)]
    fn load_qmat_glu_scaled(&mut self, fmt: qmat::QFmt, gate: &[u8], up: &[u8], nff: usize, cols: usize, n_mat: usize, scale: Option<&[f32]>) -> Result<QMat> {
        let mb = fmt.mat_bytes(nff, cols, 1);
        if gate.len() != n_mat * mb || up.len() != n_mat * mb {
            return Err(Error::Shape(format!("load_qmat_glu: {:?} {} x {} x {}: {} + {} bytes", fmt, nff, cols, n_mat, gate.len(), up.len())));
        }
        let mut st = Vec::with_capacity(2 * n_mat * mb);
        for e in 0..n_mat {
            st.extend_from_slice(&gate[e * mb..(e + 1) * mb]);
            st.extend_from_slice(&up[e * mb..(e + 1) * mb]);
        }
        self.load_qmat(fmt, &st, 2 * nff, cols, n_mat, scale)
    }

    /// The expert gate+up product with ggml's SiLU GLU (`LLM_FFN_SILU`):
    /// with `gu = linear_q_experts(w, x, false, ids, k)` (`[n_rows][k][2
    /// nff]`, `w` from [`Backend::load_qmat_glu`], `nff = w.rows / 2`),
    /// `act[t][j][i] = silu_mul(gu[t][j][i], gu[t][j][nff + i])`, `act:
    /// [n_rows][k][nff]`. Bit-identical to those calls (the default body);
    /// a backend may skip `gu`.
    #[allow(clippy::too_many_arguments)]
    fn linear_q_experts_glu(&mut self, w: &QMat, x: View, ids: View, k: usize, act: View, n_rows: usize) -> Result<()> {
        let n = n_rows * k;
        if n == 0 {
            return Ok(());
        }
        let gu = self.alloc(n * w.rows * 4)?;
        let r = self.linear_q_experts(w, x, false, ids, k, gu.into(), n_rows).and_then(|_| glu_rows(self, gu.into(), act, n, w.rows / 2));
        self.free(gu)?;
        r
    }

    /// A block's shared expert: `y = down · silu_mul(gate x, up x)`, `x:
    /// [n_rows][cols]`, `y: [n_rows][down.rows]`, `gate` / `up` single
    /// matrices of `nff` rows in any formats (`down.cols == nff`), `gu`
    /// scratch of `2 n_rows nff` f32 (contents unspecified afterwards).
    /// Bit-identical to `linear_q_many([gate -> gu, up -> gu + n_rows nff])`,
    /// `silu_mul(gu, gu + n_rows nff -> gu)`, `linear_q(down, gu, y)` (the
    /// default body); a backend may apply the GLU while it reads `gu`.
    #[allow(clippy::too_many_arguments)]
    fn linear_q_glu_down(&mut self, gate: &QMat, up: &QMat, down: &QMat, x: View, gu: View, y: View, n_rows: usize) -> Result<()> {
        let nff = gate.rows;
        if n_rows == 0 {
            return Ok(());
        }
        let u = gu.add_f32(n_rows * nff);
        self.linear_q_many(&[QLinear { w: *gate, x, y: gu }, QLinear { w: *up, x, y: u }], n_rows)?;
        self.silu_mul(gu, u, gu, n_rows * nff)?;
        self.linear_q(down, gu, y, n_rows)
    }

    /// A MoE layer's routed and shared expert products: bit-identical to
    /// [`linear_q_moe_unfused`] (`linear_q_experts_glu`, `linear_q_experts`
    /// of the down stack on `act`, `linear_q_glu_down`), possibly with the
    /// shared expert's products in the routed calls' launches.
    fn linear_q_moe(&mut self, m: &QMoe) -> Result<()> {
        linear_q_moe_unfused(self, m)
    }

    /// [`Backend::linear_q_experts_glu`] for a single stacked `[gate ; up]`
    /// matrix (`n_mat == 1`, a shared expert): `act: [n_rows][nff]`,
    /// bit-identical to `linear_q` then the same `silu_mul` per row.
    fn linear_q_glu(&mut self, w: &QMat, x: View, act: View, n_rows: usize) -> Result<()> {
        if n_rows == 0 {
            return Ok(());
        }
        let gu = self.alloc(n_rows * w.rows * 4)?;
        let r = self.linear_q(w, x, gu.into(), n_rows).and_then(|_| glu_rows(self, gu.into(), act, n_rows, w.rows / 2));
        self.free(gu)?;
        r
    }

    /// Head norms of the queries and keys, RoPE of both, and the append of
    /// the keys and values to their caches: bit-identical to those six ops
    /// ([`attn_prep_unfused`]), possibly in fewer launches.
    fn attn_prep(&mut self, a: &AttnPrep) -> Result<()> {
        attn_prep_unfused(self, a)
    }

    /// [`Backend::sigmoid_mul`] over `n_tok * n_head` groups of `hd`, then
    /// the fold `hadamard(y, y, .., signs first)` of each token's row:
    /// bit-identical to those two ops, possibly in one launch. `y` may be `x`.
    #[allow(clippy::too_many_arguments)]
    fn sigmoid_fold(&mut self, gate: View, gate_stride: usize, x: View, y: View, n_tok: usize, n_head: usize, hd: usize, block: usize, signs: Option<View>) -> Result<()> {
        fused::sigmoid_fold_unfused(self, gate, gate_stride, x, y, n_tok, n_head, hd, block, signs)
    }

    /// A stacked `[gate ; up]` product (`w.rows = 2 * width`) and
    /// `gated_fold(up, gate) -> y` without head norm or regroup:
    /// bit-identical to [`Backend::linear_ptq1_0_split`] into `gate` and
    /// `up` followed by [`Backend::gated_fold`]. `gate` and `up` are
    /// scratch (`[n_tok][width]`, contents unspecified afterwards); `y` may
    /// be `up`.
    #[allow(clippy::too_many_arguments)]
    fn linear_gated_fold(&mut self, w: &PtqMat, x: View, gate: View, up: View, y: View, n_tok: usize, block: usize, signs: Option<View>) -> Result<()> {
        fused::linear_gated_fold_unfused(self, w, x, gate, up, y, n_tok, block, signs)
    }

    /// The stacked `[q k v ; gate]` product of a recurrent layer, its dense
    /// gate projections and the convolution of the new `q k v` rows:
    /// bit-identical to [`Backend::linear_ptq1_0_split`], one
    /// [`Backend::linear_dense`] per entry of `a.dense` and
    /// [`Backend::conv_silu_spec`], possibly in fewer launches.
    fn gdn_in(&mut self, a: &GdnIn) -> Result<()> {
        fused::gdn_in_unfused(self, a)
    }

    /// [`Backend::attention`] for the one or two new queries of a decode
    /// pass (`a.n_tok <= 2`), with the guarantee that each query's output
    /// is **bit-identical** to a one-query `attention` call at its position
    /// (`n_tok = 1`, `n_kv` = its position + 1), so that a draft-and-verify
    /// pass equals two one-token passes.
    fn attention_pair(&mut self, a: &AttnArgs) -> Result<()> {
        if !(1..=2).contains(&a.n_tok) || a.n_kv < a.n_tok {
            return Err(Error::Shape("attention_pair: one or two query tokens".into()));
        }
        let w = a.n_head * a.hd;
        for t in 0..a.n_tok {
            self.attention(&AttnArgs { q: a.q.add_f32(t * w), out: a.out.add_f32(t * w), n_tok: 1, n_kv: a.n_kv + 1 - a.n_tok + t, ..*a })?;
        }
        Ok(())
    }

    /// [`Backend::attention`] over a cache read through a page table
    /// (`a.k_cache` / `a.v_cache` are ignored). `decode`: the queries are
    /// the one or two rows of a decode entry and take the arithmetic of
    /// [`Backend::attention_pair`]; otherwise they are prompt rows and take
    /// the prefill arithmetic at every row count, so that a row's result
    /// does not depend on how the scheduler cut the prompt into passes.
    /// Bit-identical to the same kernels over a contiguous cache.
    fn attention_paged(&mut self, a: &AttnArgs, pg: &PagedKv, decode: bool) -> Result<()> {
        attention_paged_gather(self, a, pg, decode)
    }

    /// Attention for one decode row of each of `seqs.len()` sequences whose
    /// caches share their first `shared_keys` positions (the same pages in
    /// every table): row `i` of `a.q` / `a.out` belongs to `seqs[i]`
    /// (`a.n_tok`, `a.n_kv` and `pg.table` are ignored). The shared keys
    /// and values are read once for all rows.
    ///
    /// The arithmetic is the backend's own, fixed per backend: on the
    /// NVIDIA backend a sequence of at most [`ATTN_CHUNK_KEYS`] keys takes
    /// the decode kernel; a longer one has its key range cut into chunks of
    /// [`ATTN_CHUNK_KEYS`], each chunk's partial softmax computed on the
    /// tensor cores and the chunks merged in order. **Row `i` depends
    /// on `seqs[i]` only**: the same call with that sequence alone and
    /// `shared_keys = 0` gives the same bits. `shared_keys` is a multiple
    /// of [`ATTN_CHUNK_KEYS`] and below every sequence's `n_kv`.
    fn attention_shared(&mut self, a: &AttnArgs, pg: &PagedKv, seqs: &[SeqKv], shared_keys: usize) -> Result<()> {
        let _ = shared_keys;
        let w = a.n_head * a.hd;
        for (i, s) in seqs.iter().enumerate() {
            let one = AttnArgs { q: a.q.add_f32(i * w), out: a.out.add_f32(i * w), n_tok: 1, n_kv: s.n_kv, ..*a };
            self.attention_paged(&one, &PagedKv { table: s.table, ..*pg }, false)?;
        }
        Ok(())
    }

    /// A superset of the `k` best of the `n` f32 at `x`, as unordered
    /// `(index, value)` pairs, where "better" means a larger value and, on
    /// equal values, the lower index (NaN counts as -inf). Everything a
    /// top-k sampler needs of a row of logits without reading the whole row
    /// back. A synchronisation point.
    fn top_candidates(&mut self, x: View, n: usize, k: usize) -> Result<Vec<(u32, f32)>> {
        host::top_candidates(&self.download_f32(x, n)?, k)
    }

    /// Index of the largest of `n` f32 at `x` (the lowest index on ties).
    /// A synchronisation point.
    fn argmax(&mut self, x: View, n: usize) -> Result<u32> {
        let v = self.download_f32(x, n)?;
        let mut best = 0usize;
        for (i, f) in v.iter().enumerate() {
            if *f > v[best] {
                best = i;
            }
        }
        Ok(best as u32)
    }

    // ------------------------------------------------ multi-sequence serving
    //
    // A batched decode pass holds one row per sequence (plus draft rows). A
    // sequence's output must not depend on what else is in the pass, so the
    // ops below are defined row by row: row `t` of the result is exactly what
    // a call with that row alone produces.

    /// `y[t, r] = [add[t, r] +] sum_c W[r, c] * x[t, c]` for `n_rows`
    /// unrelated rows, **always in the exact regime**: row `t` is
    /// bit-identical to a one-row [`Backend::linear_ptq1_0_split`] (or
    /// [`Backend::linear_ptq1_0_add`] when `add` is given, which needs a
    /// single segment and may be the output), whatever `n_rows` is. `outs`
    /// splits the matrix rows as in `linear_ptq1_0_split`.
    fn linear_ptq1_0_rows(&mut self, w: &PtqMat, x: View, outs: &[(usize, View)], n_rows: usize, add: Option<View>) -> Result<()> {
        if add.is_some() && outs.len() != 1 {
            return Err(Error::Shape("linear_ptq1_0_rows: a residual addend needs a single output segment".into()));
        }
        for t in 0..n_rows {
            let xt = x.add_f32(t * w.cols);
            match add {
                Some(a) => self.linear_ptq1_0_add(w, xt, a.add_f32(t * w.rows), outs[0].1.add_f32(t * w.rows), 1)?,
                None => {
                    let o: Vec<(usize, View)> = outs.iter().map(|(r, v)| (*r, v.add_f32(t * r))).collect();
                    self.linear_ptq1_0_split(w, xt, &o, 1)?
                }
            }
        }
        Ok(())
    }

    /// Switch the backend's **row regime**. While on, every op that takes
    /// `n_tok` rows evaluates each row with exactly the arithmetic of a
    /// one-row call, whatever `n_tok` is: the ternary linears stay exact
    /// (as [`Backend::linear_ptq1_0_rows`]), and the dense linear and the
    /// folds do not switch to their batch (prefill) kernels. This is how a
    /// batched decode pass keeps "a sequence's output does not depend on
    /// what else is in the pass". A backend whose ops never depend on the
    /// row count (the CPU backend) ignores it. The recurrent ops and
    /// attention are per sequence and not affected.
    fn set_rows_exact(&mut self, on: bool) {
        let _ = on;
    }

    /// Switch the backend's **fixed-point regime** (multi-sequence serving
    /// experiment). While on, the ternary linears (`linear_ptq1_0`,
    /// `_split`, `_add`) use the batch (prefill) arithmetic at every row
    /// count, one row included: input activations rounded to 16-bit fixed
    /// point per row and 128-column block. Row `t` of a call is then
    /// bit-identical to a one-row call in this regime, whatever `n_tok` is,
    /// so the regime may serve decode rows of many sequences in one pass.
    /// It is a property of the server, never switched by load.
    /// [`Backend::linear_ptq1_0_rows`] stays exact. A backend with a single
    /// arithmetic (the CPU backend) ignores it.
    fn set_fixed_point(&mut self, on: bool) {
        let _ = on;
    }

    /// [`Backend::store_f16`] of `dsts.len()` rows of `n` f32 at `x`
    /// (`[rows, n]`), row `r` to `dsts[r]`: the key/value append of a
    /// batched pass, every row to its own sequence's cache.
    fn store_f16_rows(&mut self, x: View, dsts: &[View], n: usize) -> Result<()> {
        for (r, d) in dsts.iter().enumerate() {
            self.store_f16(x.add_f32(r * n), *d, n)?;
        }
        Ok(())
    }

    /// [`Backend::conv_silu`] for one token of each of `states.len()`
    /// unrelated rows: row `r` reads `x[r]` (`x, y: [rows, ch]`) and reads
    /// and updates `states[r]` (`[ch, ks-1]`). Row `r` is bit-identical to
    /// a one-token `conv_silu` on that row and state.
    fn conv_silu_rows(&mut self, x: View, states: &[View], kernel: View, y: View, ch: usize, ks: usize) -> Result<()> {
        for (r, st) in states.iter().enumerate() {
            self.conv_silu(x.add_f32(r * ch), *st, kernel, y.add_f32(r * ch), 1, ch, ks)?;
        }
        Ok(())
    }

    /// [`Backend::gdn_delta`] for one token of each of `states.len()`
    /// unrelated rows. `a.qkv` and `a.out` are `[rows, ..]`; row `r`'s gates
    /// are the `hv` values at `a.alpha + r * gate_stride` and
    /// `a.beta + r * gate_stride` (f32 units; a pass stores a row's alpha
    /// and beta side by side); `states[r]` is row `r`'s `[hv, s, s]` state,
    /// updated in place. `a.state` and `a.n_tok` are ignored. Row `r` is
    /// bit-identical to a one-token `gdn_delta` on that row and state.
    fn gdn_delta_rows(&mut self, a: &GdnArgs, gate_stride: usize, states: &[View]) -> Result<()> {
        let w = 2 * a.hk * a.s + a.hv * a.s;
        for (r, st) in states.iter().enumerate() {
            let one = GdnArgs { qkv: a.qkv.add_f32(r * w), alpha: a.alpha.add_f32(r * gate_stride), beta: a.beta.add_f32(r * gate_stride), state: *st, out: a.out.add_f32(r * a.hv * a.s), n_tok: 1, ..*a };
            self.gdn_delta(&one)?;
        }
        Ok(())
    }

    /// [`Backend::rope`] with a position per row: row `t` (`x: [pos.len(),
    /// n_head, hd]`) is rotated with the table row of position `pos[t]`,
    /// `table: [n_pos, n_rot/2, 2]` f32 as [`host::mrope_table`] lays it out
    /// (`n_pos > max(pos)`). Row `t` is bit-identical to a one-row `rope`
    /// with `cs = table[pos[t]]`.
    fn rope_rows(&mut self, x: View, table: View, pos: &[u32], n_head: usize, hd: usize, n_rot: usize) -> Result<()> {
        for (t, p) in pos.iter().enumerate() {
            self.rope(x.add_f32(t * n_head * hd), table.add_f32(*p as usize * n_rot), 1, n_head, hd, n_rot)?;
        }
        Ok(())
    }

    /// [`Backend::argmax`] of each of `n_rows` rows of `n` f32 at `x`
    /// (`[n_rows, n]`): the index within its row of every row's largest
    /// value. One synchronisation point for all rows.
    fn argmax_rows(&mut self, x: View, n: usize, n_rows: usize) -> Result<Vec<u32>> {
        (0..n_rows).map(|r| self.argmax(x.add_f32(r * n), n)).collect()
    }

    /// [`Backend::top_candidates`] of each of `n_rows` rows of `n` f32 at
    /// `x`: per row a superset of its `k` best as unordered `(index in the
    /// row, value)` pairs.
    fn top_candidates_rows(&mut self, x: View, n: usize, k: usize, n_rows: usize) -> Result<Vec<Vec<(u32, f32)>>> {
        (0..n_rows).map(|r| self.top_candidates(x.add_f32(r * n), n, k)).collect()
    }
}
