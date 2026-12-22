//! Benchmark of the NVIDIA backend on the model's real shapes.
//!
//! ```text
//! cargo run --release -p decodrs-gpu --example bench                      # full report
//! cargo run --release -p decodrs-gpu --example bench -- --json out.json   # + machine-readable timings
//! cargo run --release -p decodrs-gpu --example bench -- --baseline base.json [--tolerance 0.25]
//!                                   # exit status 2 if any kernel is slower than baseline*(1+tol) + 1 us
//! cargo run --release -p decodrs-gpu --example bench -- sweep [row]       # mat-vec geometry sweep
//! cargo run --release -p decodrs-gpu --example bench -- sweep2 [full]     # two-column mat-vec vs one column
//! cargo run --release -p decodrs-gpu --example bench -- ceiling           # raw DRAM read ceiling
//! cargo run --release -p decodrs-gpu --example bench -- fixed             # where a decode mat-vec's time goes
//! cargo run --release -p decodrs-gpu --example bench -- attn              # attention kernels vs cache depth
//! cargo run --release -p decodrs-gpu --example bench -- q [--only S] [--rs 1,16] [--plain]  # Q8_0 / NVFP4 (Inkling)
//! cargo run --release -p decodrs-gpu --example bench -- q4g [--only S] [--rs 1,8,256]       # Qwen3.8 glue ops
//! cargo run --release -p decodrs-gpu --example bench -- q4hc [--only S] [--rs 1,8,256]      # Qwen4-35B quantized mixer
//! ```
//!
//! The report has three parts: every PTQ1_0 matrix shape in both regimes
//! (µs per mat-vec at n_tok = 1, ms per 256-token batch), every other kernel
//! at its real sizes, and one full gated-delta-net layer and one full
//! attention layer run as the op sequence of `decodrs_model::GpuModel`
//! (fused ops; random weights, real shapes), from which a 64-layer token is
//! extrapolated.

use std::time::Instant;

use decodrs_gpu::host::{self, Rng};
use decodrs_gpu::nv::linear::MatvecTune;
use decodrs_gpu::nv::{NvBackend, NvOptions, PtqLayout};
use decodrs_gpu::{ptq, AttnArgs, Backend, Buf, DType, GdnArgs, NormKind, PtqMat};

// multi-sequence serving: pass time against rows per pass (`bench -- rows`)
#[path = "serving/rows.rs"]
mod serving_rows;
// multi-sequence serving: the fixed-point linear at small row counts (`bench -- fxprof`, `bench -- fx`)
#[path = "serving/fx.rs"]
mod serving_fx;
// Inkling-2-Mini's Q8_0 / NVFP4 products (`bench -- q`)
#[path = "serving/qmat.rs"]
mod serving_qmat;
// Qwen3-0.6B's 16-bit linears (`bench -- q3`)
#[path = "serving/q3.rs"]
mod serving_q3;
// Qwen3.8-Flash-Next's weight products (`bench -- qw`)
#[path = "serving/qwen.rs"]
mod serving_qwen;
// Inkling-2-Mini's glue ops (`bench -- ink`)
#[path = "serving/ink_glue.rs"]
mod serving_ink;
// Qwen3.8-Flash-Next's glue ops (`bench -- q4g`)
#[path = "serving/q4_glue.rs"]
mod serving_q4g;
// Qwen4-35B-A3B's quantized mixer (`bench -- q4hc`)
#[path = "serving/q4_hc.rs"]
mod serving_q4hc;
// qwen4exp's gated delta net (`bench -- q4gdn`)
#[path = "serving/q4_gdn.rs"]
mod serving_q4_gdn;
// Inkling-2-Mini's attention ops (`bench -- ink-attn`)
#[path = "serving/ink_attn.rs"]
mod serving_ink_attn;
// Qwen3.8-Flash-Next's attention ops (`bench -- q4-attn`)
#[path = "serving/q4_attn.rs"]
mod serving_q4_attn;

const N_EMBD: usize = 5120;
const N_FF: usize = 17408;
const N_GDN: usize = 48;
const N_ATTN: usize = 16;
const NB: usize = 256;

/// (name, rows, cols)
const SHAPES: &[(&str, usize, usize)] = &[
    ("ffn_up+gate 5120->34816", 2 * N_FF, N_EMBD),
    ("ffn_down 17408->5120", N_EMBD, N_FF),
    ("gdn qkv+gate 5120->16384", 16384, N_EMBD),
    ("ssm_out/attn_out 6144->5120", N_EMBD, 6144),
    ("attn q+k+v 5120->14336", 14336, N_EMBD),
    ("ffn_up 5120->17408", N_FF, N_EMBD),
    ("attn_k 5120->1024", 1024, N_EMBD),
    ("lm_head 5120->248320", 248320, N_EMBD),
];

struct Rec {
    name: String,
    n_tok: usize,
    us: f64,
}

struct Report {
    recs: Vec<Rec>,
    quick: bool,
}

impl Report {
    /// Time `f` (which queues ops, no sync): warm the card up, then best of 5
    /// batches of `reps` back-to-back calls with one sync each. Seconds/call.
    fn time(&self, nv: &mut NvBackend, reps: usize, mut f: impl FnMut(&mut NvBackend)) -> f64 {
        let reps = if self.quick { reps.div_ceil(4) } else { reps };
        let warm = Instant::now();
        while warm.elapsed().as_secs_f64() < if self.quick { 0.05 } else { 0.2 } {
            for _ in 0..4 {
                f(nv);
            }
            nv.sync().unwrap();
        }
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t = Instant::now();
            for _ in 0..reps {
                f(nv);
            }
            nv.sync().unwrap();
            best = best.min(t.elapsed().as_secs_f64() / reps as f64);
        }
        best
    }
    fn add(&mut self, name: &str, n_tok: usize, secs: f64) -> f64 {
        self.recs.push(Rec { name: name.to_string(), n_tok, us: secs * 1e6 });
        secs
    }
}

fn rand_mat(nv: &mut NvBackend, rows: usize, cols: usize) -> (PtqMat, usize) {
    let mut rng = Rng(rows as u64 * 31 + cols as u64);
    let data = ptq::random_matrix_fast(&mut rng, rows, cols);
    (nv.load_ptq1_0(&data, rows, cols).unwrap(), data.len())
}

fn rand_buf(nv: &mut NvBackend, rng: &mut Rng, n: usize, scale: f32) -> Buf {
    let v = rng.normals(n, scale);
    nv.alloc_f32(&v).unwrap()
}

fn signs(nv: &mut NvBackend, rng: &mut Rng, n: usize) -> Buf {
    let v: Vec<f32> = (0..n).map(|_| if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 }).collect();
    nv.alloc_f32(&v).unwrap()
}

// ------------------------------------------------------------ linears

fn bench_linears(nv: &mut NvBackend, rep: &mut Report) {
    println!("{:<30} {:>8} {:>10} {:>7} {:>11} {:>10} {:>8}", "PTQ1_0 matrix", "MB", "us/matvec", "GB/s", "plan TxJxK", "ms/256tok", "TMAC/s");
    for &(name, rows, cols) in SHAPES {
        let head = rows > 100000;
        let nb = if head { 1 } else { NB };
        let (w, bytes) = rand_mat(nv, rows, cols);
        let mut rng = Rng(5);
        let x = rand_buf(nv, &mut rng, nb * cols, 1.0);
        let y = nv.alloc(nb * rows * 4).unwrap();
        let s = rep.time(nv, if head { 20 } else { 200 }, |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), 1).unwrap());
        rep.add(&format!("ptq_matvec/{}", name), 1, s);
        let plan = nv.plan_matvec(rows, cols / 128);
        let (bs, tmac) = if nb > 1 {
            let bs = rep.time(nv, 3, |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), nb).unwrap());
            rep.add(&format!("ptq_mma/{}", name), nb, bs);
            (format!("{:.2}", bs * 1e3), format!("{:.1}", (rows * cols * nb) as f64 / bs / 1e12))
        } else {
            ("-".into(), "-".into())
        };
        println!(
            "{:<30} {:>8.1} {:>10.1} {:>7.0} {:>11} {:>10} {:>8}",
            name,
            bytes as f64 / 1e6,
            s * 1e6,
            bytes as f64 / s / 1e9,
            format!("{}x{}x{}", plan.threads, plan.nj, plan.kc),
            bs,
            tmac
        );
        for b in [w.buf, x, y] {
            nv.free(b).unwrap();
        }
    }
}

// --------------------------------------------------------- one layer

/// Buffers and weights of one synthetic layer of each kind (random data,
/// real shapes), plus the op sequences of the qwen35 forward.
struct Layer {
    n_tok: usize,
    n_past: usize,
    // weights
    w_qkvz: PtqMat,
    w_ssm_out: PtqMat,
    w_upgate: PtqMat,
    w_down: PtqMat,
    w_attn_qkv: PtqMat,
    w_attn_out: PtqMat,
    w_head: Option<PtqMat>,
    alpha: Buf,
    beta: Buf,
    norm_w: Buf,
    hnorm_w: Buf,
    snorm_w: Buf,
    s5: Buf,
    s6: Buf,
    s17: Buf,
    conv_k: Buf,
    conv_state: Buf,
    dt: Buf,
    a: Buf,
    state: Buf,
    cs: Buf,
    kc: Buf,
    vc: Buf,
    // activations
    h: Buf,
    t1: Buf,
    xh: Buf,
    qkv: Buf,
    z: Buf,
    al: Buf,
    be: Buf,
    cv: Buf,
    go: Buf,
    rg: Buf,
    up: Buf,
    gate: Buf,
    qf: Buf,
    k: Buf,
    v: Buf,
    qn: Buf,
    kn: Buf,
    ao: Buf,
    logits: Buf,
}

impl Layer {
    fn new(nv: &mut NvBackend, n_tok: usize, n_past: usize, with_head: bool) -> Layer {
        let mut rng = Rng(99);
        let n_kv = n_past + n_tok;
        let dense: Vec<u8> = (0..48 * N_EMBD).flat_map(|_| host::f32_to_bf16(rng.normal() * 0.02).to_le_bytes()).collect();
        // alpha rows directly followed by beta rows (as the model loads them)
        let alpha = nv.alloc(2 * dense.len()).unwrap();
        nv.upload(alpha.into(), &dense).unwrap();
        nv.upload(alpha.at(dense.len()), &dense).unwrap();
        let beta = nv.alloc(dense.len()).unwrap();
        nv.upload(beta.into(), &dense).unwrap();
        let pos = host::text_positions(n_past as i32, n_tok);
        let cs_v = host::mrope_table(&pos, n_tok, [11, 11, 10, 0], 64, 1.0e7);
        let a_v: Vec<f32> = (0..48).map(|_| -0.1 - 0.2 * rng.uniform()).collect();
        let l = Layer {
            n_tok,
            n_past,
            w_qkvz: rand_mat(nv, 16384, N_EMBD).0,
            w_ssm_out: rand_mat(nv, N_EMBD, 6144).0,
            w_upgate: rand_mat(nv, 2 * N_FF, N_EMBD).0,
            w_down: rand_mat(nv, N_EMBD, N_FF).0,
            w_attn_qkv: rand_mat(nv, 14336, N_EMBD).0,
            w_attn_out: rand_mat(nv, N_EMBD, 6144).0,
            w_head: if with_head { Some(rand_mat(nv, 248320, N_EMBD).0) } else { None },
            alpha,
            beta,
            norm_w: rand_buf(nv, &mut rng, N_EMBD, 1.0),
            hnorm_w: rand_buf(nv, &mut rng, 256, 1.0),
            snorm_w: rand_buf(nv, &mut rng, 128, 1.0),
            s5: signs(nv, &mut rng, N_EMBD),
            s6: signs(nv, &mut rng, 6144),
            s17: signs(nv, &mut rng, N_FF),
            conv_k: rand_buf(nv, &mut rng, 10240 * 4, 0.5),
            conv_state: rand_buf(nv, &mut rng, 10240 * 3, 1.0),
            dt: rand_buf(nv, &mut rng, 48, 1.0),
            a: nv.alloc_f32(&a_v).unwrap(),
            state: rand_buf(nv, &mut rng, 48 * 128 * 128, 0.1),
            cs: nv.alloc_f32(&cs_v).unwrap(),
            kc: nv.alloc(n_kv * 1024 * 2).unwrap(),
            vc: nv.alloc(n_kv * 1024 * 2).unwrap(),
            h: rand_buf(nv, &mut rng, n_tok * N_EMBD, 1.0),
            t1: nv.alloc(n_tok * N_EMBD * 4).unwrap(),
            xh: nv.alloc(n_tok * N_EMBD * 4).unwrap(),
            qkv: nv.alloc(n_tok * 10240 * 4).unwrap(),
            z: nv.alloc(n_tok * 6144 * 4).unwrap(),
            al: nv.alloc(n_tok * 96 * 4).unwrap(),
            be: nv.alloc(n_tok * 48 * 4).unwrap(),
            cv: nv.alloc(n_tok * 10240 * 4).unwrap(),
            go: nv.alloc(n_tok * 6144 * 4).unwrap(),
            rg: nv.alloc(n_tok * 6144 * 4).unwrap(),
            up: nv.alloc(n_tok * N_FF * 4).unwrap(),
            gate: nv.alloc(n_tok * N_FF * 4).unwrap(),
            qf: nv.alloc(n_tok * 12288 * 4).unwrap(),
            k: nv.alloc(n_tok * 1024 * 4).unwrap(),
            v: nv.alloc(n_tok * 1024 * 4).unwrap(),
            qn: nv.alloc(n_tok * 6144 * 4).unwrap(),
            kn: nv.alloc(n_tok * 1024 * 4).unwrap(),
            ao: nv.alloc(n_tok * 6144 * 4).unwrap(),
            logits: nv.alloc(if with_head { 248320 * 4 } else { 4 }).unwrap(),
        };
        // a plausible past in the KV cache
        if n_past > 0 {
            let kv = rand_buf(nv, &mut rng, n_past * 1024, 1.0);
            nv.store_f16(kv.into(), l.kc.into(), n_past * 1024).unwrap();
            nv.store_f16(kv.into(), l.vc.into(), n_past * 1024).unwrap();
            nv.free(kv).unwrap();
        }
        l
    }

    fn free(self, nv: &mut NvBackend) {
        for b in [
            self.w_qkvz.buf, self.w_ssm_out.buf, self.w_upgate.buf, self.w_down.buf, self.w_attn_qkv.buf, self.w_attn_out.buf, self.alpha, self.beta,
            self.norm_w, self.hnorm_w, self.snorm_w, self.s5, self.s6, self.s17, self.conv_k, self.conv_state, self.dt, self.a, self.state, self.cs,
            self.kc, self.vc, self.h, self.t1, self.xh, self.qkv, self.z, self.al, self.be, self.cv, self.go, self.rg, self.up, self.gate, self.qf,
            self.k, self.v, self.qn, self.kn, self.ao, self.logits,
        ] {
            nv.free(b).unwrap();
        }
        if let Some(w) = self.w_head {
            nv.free(w.buf).unwrap();
        }
    }

    /// norm + Hadamard fold of the residual stream into `xh` (fused); the
    /// plain normed activation also goes to `t1` when a consumer needs it
    fn pre(&self, nv: &mut NvBackend, need_normed: bool) {
        let n = self.n_tok;
        nv.norm_hadamard(self.h.into(), need_normed.then_some(self.t1.into()), self.xh.into(), n, N_EMBD, Some(self.norm_w.into()), 1e-6, 1024, Some(self.s5.into())).unwrap();
    }

    /// post-attention norm + SwiGLU FFN + residual
    fn ffn(&self, nv: &mut NvBackend) {
        let n = self.n_tok;
        self.pre(nv, false);
        nv.linear_ptq1_0_split(&self.w_upgate, self.xh.into(), &[(N_FF, self.up.into()), (N_FF, self.gate.into())], n).unwrap();
        nv.gated_fold(self.up.into(), Some(self.gate.into()), self.up.into(), n, N_FF, 1024, Some(self.s17.into()), None, None).unwrap();
        nv.linear_ptq1_0_add(&self.w_down, self.up.into(), self.h.into(), self.h.into(), n).unwrap();
    }

    /// One gated-delta-net layer (mixer + FFN).
    fn gdn_layer(&self, nv: &mut NvBackend) {
        let n = self.n_tok;
        self.pre(nv, true);
        nv.linear_ptq1_0_split(&self.w_qkvz, self.xh.into(), &[(10240, self.qkv.into()), (6144, self.z.into())], n).unwrap();
        // decode: alpha and beta rows are adjacent, one launch computes both
        let be = if n == 1 {
            nv.linear_dense(self.alpha.into(), DType::BF16, 96, N_EMBD, self.t1.into(), self.al.into(), 1).unwrap();
            self.al.at_f32(48)
        } else {
            nv.linear_dense(self.alpha.into(), DType::BF16, 48, N_EMBD, self.t1.into(), self.al.into(), n).unwrap();
            nv.linear_dense(self.beta.into(), DType::BF16, 48, N_EMBD, self.t1.into(), self.be.into(), n).unwrap();
            self.be.into()
        };
        nv.conv_silu(self.qkv.into(), self.conv_state.into(), self.conv_k.into(), self.cv.into(), n, 10240, 4).unwrap();
        nv.gdn_delta(&GdnArgs {
            qkv: self.cv.into(),
            alpha: self.al.into(),
            beta: be,
            dt_bias: self.dt.into(),
            a: self.a.into(),
            state: self.state.into(),
            out: self.go.into(),
            n_tok: n,
            hk: 16,
            hv: 48,
            s: 128,
            eps: 1e-6,
        })
        .unwrap();
        // gated head norm, regroup and fold in one launch
        nv.gated_fold(self.go.into(), Some(self.z.into()), self.rg.into(), n, 6144, 1024, Some(self.s6.into()), Some((self.snorm_w.into(), 128, 1e-6)), Some((128, 16, 3))).unwrap();
        nv.linear_ptq1_0_add(&self.w_ssm_out, self.rg.into(), self.h.into(), self.h.into(), n).unwrap();
        self.ffn(nv);
    }

    /// One full-attention layer (mixer + FFN) appending at `n_past`.
    fn attn_layer(&self, nv: &mut NvBackend) {
        let n = self.n_tok;
        self.pre(nv, false);
        nv.linear_ptq1_0_split(&self.w_attn_qkv, self.xh.into(), &[(12288, self.qf.into()), (1024, self.k.into()), (1024, self.v.into())], n).unwrap();
        nv.norm(NormKind::Rms, self.qf.into(), 512, self.qn.into(), n * 24, 256, Some(self.hnorm_w.into()), 1e-6).unwrap();
        nv.norm(NormKind::Rms, self.k.into(), 256, self.kn.into(), n * 4, 256, Some(self.hnorm_w.into()), 1e-6).unwrap();
        nv.rope(self.qn.into(), self.cs.into(), n, 24, 256, 64).unwrap();
        nv.rope(self.kn.into(), self.cs.into(), n, 4, 256, 64).unwrap();
        nv.store_f16(self.kn.into(), self.kc.at(self.n_past * 2048), n * 1024).unwrap();
        nv.store_f16(self.v.into(), self.vc.at(self.n_past * 2048), n * 1024).unwrap();
        nv.attention(&AttnArgs {
            q: self.qn.into(),
            k_cache: self.kc.into(),
            v_cache: self.vc.into(),
            out: self.ao.into(),
            n_tok: n,
            n_kv: self.n_past + n,
            n_head: 24,
            n_head_kv: 4,
            hd: 256,
            scale: 1.0 / 16.0,
        })
        .unwrap();
        nv.sigmoid_mul(self.qf.at_f32(256), 512, self.ao.into(), self.ao.into(), n * 24, 256).unwrap();
        nv.hadamard(self.ao.into(), self.ao.into(), n, 6144, 1024, Some(self.s6.into()), false).unwrap();
        nv.linear_ptq1_0_add(&self.w_attn_out, self.ao.into(), self.h.into(), self.h.into(), n).unwrap();
        self.ffn(nv);
    }

    /// Final norm + fold + LM head on the last token.
    fn head(&self, nv: &mut NvBackend) {
        let last = self.h.at_f32((self.n_tok - 1) * N_EMBD);
        nv.norm_hadamard(last, None, self.xh.into(), 1, N_EMBD, Some(self.norm_w.into()), 1e-6, 1024, Some(self.s5.into())).unwrap();
        nv.linear_ptq1_0(self.w_head.as_ref().unwrap(), self.xh.into(), self.logits.into(), 1).unwrap();
    }

    /// The individual non-linear kernels at this layer's sizes.
    fn kernels(&self, nv: &mut NvBackend, rep: &mut Report) {
        let n = self.n_tok;
        let t = |rep: &mut Report, nv: &mut NvBackend, name: &str, reps: usize, f: &mut dyn FnMut(&mut NvBackend)| {
            let s = rep.time(nv, reps, |nv| f(nv));
            rep.add(name, n, s);
            println!("  {:<44} {:>10.1} us", name, s * 1e6);
        };
        let r = if n == 1 { 300 } else { 10 };
        t(rep, nv, "group_norm/5120", r, &mut |nv| nv.norm(NormKind::Rms, self.h.into(), N_EMBD, self.t1.into(), n, N_EMBD, Some(self.norm_w.into()), 1e-6).unwrap());
        t(rep, nv, "group_norm/q heads 24x256", r, &mut |nv| nv.norm(NormKind::Rms, self.qf.into(), 512, self.qn.into(), n * 24, 256, Some(self.hnorm_w.into()), 1e-6).unwrap());
        t(rep, nv, "group_norm/gdn heads 48x128", r, &mut |nv| nv.norm(NormKind::Rms, self.go.into(), 128, self.rg.into(), n * 48, 128, Some(self.snorm_w.into()), 1e-6).unwrap());
        t(rep, nv, "hadamard/5120", r, &mut |nv| nv.hadamard(self.t1.into(), self.xh.into(), n, N_EMBD, 1024, Some(self.s5.into()), false).unwrap());
        t(rep, nv, "hadamard/17408", r, &mut |nv| nv.hadamard(self.up.into(), self.gate.into(), n, N_FF, 1024, Some(self.s17.into()), false).unwrap());
        t(rep, nv, "norm_hadamard/5120", r, &mut |nv| nv.norm_hadamard(self.h.into(), Some(self.t1.into()), self.xh.into(), n, N_EMBD, Some(self.norm_w.into()), 1e-6, 1024, Some(self.s5.into())).unwrap());
        t(rep, nv, "gated_fold/ffn 17408", r, &mut |nv| nv.gated_fold(self.gate.into(), Some(self.gate.into()), self.up.into(), n, N_FF, 1024, Some(self.s17.into()), None, None).unwrap());
        t(rep, nv, "gated_fold/gdn 6144 norm+regroup", r, &mut |nv| {
            nv.gated_fold(self.go.into(), Some(self.z.into()), self.rg.into(), n, 6144, 1024, Some(self.s6.into()), Some((self.snorm_w.into(), 128, 1e-6)), Some((128, 16, 3))).unwrap()
        });
        t(rep, nv, "silu_mul/17408", r, &mut |nv| nv.silu_mul(self.gate.into(), self.up.into(), self.up.into(), n * N_FF).unwrap());
        t(rep, nv, "sigmoid_mul/6144", r, &mut |nv| nv.sigmoid_mul(self.qf.at_f32(256), 512, self.ao.into(), self.ao.into(), n * 24, 256).unwrap());
        t(rep, nv, "add_f32/5120", r, &mut |nv| nv.add(self.h.into(), self.t1.into(), self.xh.into(), n * N_EMBD).unwrap());
        t(rep, nv, "rope/24 heads", r, &mut |nv| nv.rope(self.qn.into(), self.cs.into(), n, 24, 256, 64).unwrap());
        t(rep, nv, "store_f16/k+v rows", r, &mut |nv| nv.store_f16(self.kn.into(), self.kc.at(self.n_past * 2048), n * 1024).unwrap());
        t(rep, nv, "regroup_heads/6144", r, &mut |nv| nv.regroup_heads(self.go.into(), self.rg.into(), n, 128, 16, 3).unwrap());
        t(rep, nv, "linear_dense/bf16 48x5120", r, &mut |nv| nv.linear_dense(self.alpha.into(), DType::BF16, 48, N_EMBD, self.t1.into(), self.al.into(), n).unwrap());
        t(rep, nv, "conv_silu/10240x4", r, &mut |nv| nv.conv_silu(self.qkv.into(), self.conv_state.into(), self.conv_k.into(), self.cv.into(), n, 10240, 4).unwrap());
        t(rep, nv, "gdn_delta/48 heads", r, &mut |nv| {
            nv.gdn_delta(&GdnArgs { qkv: self.cv.into(), alpha: self.al.into(), beta: self.be.into(), dt_bias: self.dt.into(), a: self.a.into(), state: self.state.into(), out: self.go.into(), n_tok: n, hk: 16, hv: 48, s: 128, eps: 1e-6 })
                .unwrap()
        });
        let name = format!("attention/n_kv={}", self.n_past + n);
        t(rep, nv, &name, r, &mut |nv| {
            nv.attention(&AttnArgs { q: self.qn.into(), k_cache: self.kc.into(), v_cache: self.vc.into(), out: self.ao.into(), n_tok: n, n_kv: self.n_past + n, n_head: 24, n_head_kv: 4, hd: 256, scale: 1.0 / 16.0 })
                .unwrap()
        });
        let ids: Vec<u32> = (0..n as u32).collect();
        // the embedding table is row-major PTQ1_0; reuse the first rows of a matrix-sized buffer
        let table = nv.alloc(n.max(64) * 1120).unwrap();
        t(rep, nv, "embed_ptq1_0/5120", r.min(50), &mut |nv| nv.embed_ptq1_0(table.into(), N_EMBD, &ids, self.t1.into()).unwrap());
        nv.free(table).unwrap();
    }
}

fn bench_layers(nv: &mut NvBackend, rep: &mut Report) -> (f64, f64) {
    // ---- decode: one token, 1024 tokens of past in the KV cache
    println!("\nother kernels, decode (n_tok = 1, n_past = 1023):");
    let l = Layer::new(nv, 1, 1023, true);
    l.kernels(nv, rep);
    let launches0 = nv.launch_count();
    l.gdn_layer(nv);
    let gdn_launches = nv.launch_count() - launches0;
    let g = rep.time(nv, 100, |nv| l.gdn_layer(nv));
    rep.add("layer/gdn", 1, g);
    let a = rep.time(nv, 100, |nv| l.attn_layer(nv));
    rep.add("layer/attention n_kv=1024", 1, a);
    let h = rep.time(nv, 20, |nv| l.head(nv));
    rep.add("layer/final norm + lm_head", 1, h);
    l.free(nv);
    let tok = N_GDN as f64 * g + N_ATTN as f64 * a + h;
    println!("\nfull op sequences, decode (n_tok = 1):");
    println!("  gated-delta-net layer   {:>8.1} us  ({} kernel launches)", g * 1e6, gdn_launches);
    println!("  attention layer         {:>8.1} us  (KV cache holds 1024 positions)", a * 1e6);
    println!("  final norm + LM head    {:>8.1} us", h * 1e6);
    println!("  => 48 GDN + 16 attention layers + head = {:.2} ms/token = {:.1} tok/s", tok * 1e3, 1.0 / tok);

    // ---- prefill: 256 tokens from an empty cache
    println!("\nother kernels, prefill (n_tok = {}):", NB);
    let l = Layer::new(nv, NB, 0, false);
    l.kernels(nv, rep);
    let g = rep.time(nv, 3, |nv| l.gdn_layer(nv));
    rep.add("layer/gdn", NB, g);
    let a = rep.time(nv, 3, |nv| l.attn_layer(nv));
    rep.add("layer/attention n_kv=256", NB, a);
    l.free(nv);
    let batch = N_GDN as f64 * g + N_ATTN as f64 * a;
    println!("\nfull op sequences, prefill (n_tok = {}):", NB);
    println!("  gated-delta-net layer   {:>8.2} ms", g * 1e3);
    println!("  attention layer         {:>8.2} ms", a * 1e3);
    println!("  => 64 layers = {:.1} ms per {}-token batch = {:.0} tok/s", batch * 1e3, NB, NB as f64 / batch);
    (tok, NB as f64 / batch)
}

// ------------------------------------------- draft-and-verify decode

/// The kernels of the draft-and-verify decode pass and of the MTP draft
/// head, at the model's shapes.
fn bench_draft(nv: &mut NvBackend, rep: &mut Report) {
    use decodrs_gpu::{q6, GdnSpecArgs};
    println!("\ndraft-and-verify decode kernels:");
    let mut rng = Rng(91);
    let t = |rep: &mut Report, nv: &mut NvBackend, name: &str, n: usize, reps: usize, f: &mut dyn FnMut(&mut NvBackend)| {
        let s = rep.time(nv, reps, |nv| f(nv));
        rep.add(name, n, s);
        println!("  {:<48} n_tok={:<4} {:>10.1} us", name, n, s * 1e6);
    };
    // two activation columns per pass over the ternary weights
    for &(name, rows, cols) in &[
        ("ffn_up+gate 5120->34816", 34816usize, 5120usize),
        ("ffn_down 17408->5120", 5120, 17408),
        ("gdn qkv+gate 5120->16384", 16384, 5120),
        ("ssm_out/attn_out 6144->5120", 5120, 6144),
        ("attn q+k+v 5120->14336", 14336, 5120),
        ("lm_head 5120->248320", 248320, 5120),
    ] {
        let (w, _) = rand_mat(nv, rows, cols);
        let x = rand_buf(nv, &mut rng, 2 * cols, 1.0);
        let y = nv.alloc(2 * rows * 4).unwrap();
        t(rep, nv, &format!("ptq_matvec2/{}", name), 2, if rows > 100000 { 20 } else { 200 }, &mut |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), 2).unwrap());
        for b in [w.buf, x, y] {
            nv.free(b).unwrap();
        }
    }
    // the draft head's 6-bit matrices
    for &(name, rows, cols, n_tok, reps) in &[
        ("q6_matvec/ffn gate+up 5120->34816", 34816usize, 5120usize, 1usize, 100usize),
        ("q6_matvec/ffn_down 17408->5120", 5120, 17408, 1, 100),
        ("q6_matvec/eh_proj half 5120->5120", 5120, 5120, 2, 100),
        ("q6_matvec/eh_proj half 5120->5120", 5120, 5120, NB, 3),
    ] {
        let data = q6::random_matrix(&mut rng, rows, cols);
        let w = nv.load_q6k(&data, rows, cols).unwrap();
        let x = rand_buf(nv, &mut rng, n_tok * cols, 1.0);
        let y = nv.alloc(n_tok * rows * 4).unwrap();
        t(rep, nv, name, n_tok, reps, &mut |nv| nv.linear_q6k(&w, x.into(), &[(rows, y.into())], n_tok, None).unwrap());
        for b in [w.buf, x, y] {
            nv.free(b).unwrap();
        }
    }
    // attention of the decode pass over a deep cache
    let max_kv = 8192usize;
    let kv = rand_buf(nv, &mut rng, max_kv * 1024, 1.0);
    let kc = nv.alloc(max_kv * 2048).unwrap();
    let vc = nv.alloc(max_kv * 2048).unwrap();
    nv.store_f16(kv.into(), kc.into(), max_kv * 1024).unwrap();
    nv.store_f16(kv.into(), vc.into(), max_kv * 1024).unwrap();
    let q = rand_buf(nv, &mut rng, 2 * 6144, 1.0);
    let out = nv.alloc(2 * 6144 * 4).unwrap();
    for (n_tok, n_kv) in [(2usize, 1024usize), (2, 8192), (1, 8192)] {
        let a = AttnArgs { q: q.into(), k_cache: kc.into(), v_cache: vc.into(), out: out.into(), n_tok, n_kv, n_head: 24, n_head_kv: 4, hd: 256, scale: 1.0 / 16.0 };
        t(rep, nv, &format!("attention_pair/n_kv={}", n_kv), n_tok, 100, &mut |nv| nv.attention_pair(&a).unwrap());
    }
    for b in [kv, kc, vc, q, out] {
        nv.free(b).unwrap();
    }
    // recurrent ops: replayed draft + token + speculative token
    let (hk, hv, sd, conv) = (16usize, 48usize, 128usize, 10240usize);
    let qkv = rand_buf(nv, &mut rng, 3 * conv, 1.0);
    let gates = rand_buf(nv, &mut rng, 3 * 2 * hv, 1.0);
    let dt = rand_buf(nv, &mut rng, hv, 0.5);
    let a_neg: Vec<f32> = rng.normals(hv, 0.3).iter().map(|v| -v.abs() - 0.05).collect();
    let a = nv.alloc_f32(&a_neg).unwrap();
    let state = rand_buf(nv, &mut rng, hv * sd * sd, 0.01);
    let go = nv.alloc(3 * hv * sd * 4).unwrap();
    let cstate = rand_buf(nv, &mut rng, conv * 3, 1.0);
    let ck = rand_buf(nv, &mut rng, conv * 4, 0.5);
    let cv = nv.alloc(3 * conv * 4).unwrap();
    t(rep, nv, "conv_silu_spec/10240x4 pre+2", 3, 300, &mut |nv| nv.conv_silu_spec(Some(qkv.into()), qkv.at_f32(conv), cstate.into(), ck.into(), cv.into(), 2, conv, 4, 2).unwrap());
    t(rep, nv, "gdn_delta_spec/48 heads pre+2", 3, 300, &mut |nv| {
        nv.gdn_delta_spec(&GdnSpecArgs {
            gdn: GdnArgs { qkv: qkv.into(), alpha: gates.at_f32(2 * hv), beta: gates.at_f32(3 * hv), dt_bias: dt.into(), a: a.into(), state: state.into(), out: go.into(), n_tok: 3, hk, hv, s: sd, eps: 1e-6 },
            gate_stride: 2 * hv,
            pre: Some((gates.into(), gates.at_f32(hv))),
            spec: 1,
        })
        .unwrap()
    });
    for b in [qkv, gates, dt, a, state, go, cstate, ck, cv] {
        nv.free(b).unwrap();
    }
    // logits: the k best instead of the whole row
    let logits: Vec<f32> = rng.normals(248320, 2.5);
    let lb = nv.alloc_f32(&logits).unwrap();
    t(rep, nv, "top_candidates/248320 k=20", 1, 100, &mut |nv| {
        nv.top_candidates(lb.into(), 248320, 20).unwrap();
    });
    t(rep, nv, "argmax/248320", 1, 100, &mut |nv| {
        nv.argmax(lb.into(), 248320).unwrap();
    });
    nv.free(lb).unwrap();
}

// ------------------------------------------------------------- JSON

fn write_json(path: &str, nv: &NvBackend, rep: &Report, decode_s: f64, prefill_tps: f64) {
    let i = nv.info();
    let mut s = String::from("{\n");
    s += "  \"schema\": 1,\n";
    s += &format!("  \"device\": \"{}\",\n  \"sm\": \"sm_{}{}\",\n  \"driver_api\": {},\n", i.name, i.cc_major, i.cc_minor, i.driver_version);
    s += &format!("  \"precompiled_sass\": {},\n  \"ptq_layout\": \"{:?}\",\n", i.precompiled, nv.options().ptq_layout);
    s += "  \"kernels\": [\n";
    for (k, r) in rep.recs.iter().enumerate() {
        s += &format!("    {{\"name\": \"{}\", \"n_tok\": {}, \"us\": {:.3}}}{}\n", r.name, r.n_tok, r.us, if k + 1 < rep.recs.len() { "," } else { "" });
    }
    s += "  ],\n";
    s += &format!("  \"derived\": {{\"decode_ms_per_token\": {:.4}, \"decode_tok_per_s\": {:.2}, \"prefill_tok_per_s\": {:.1}}}\n}}\n", decode_s * 1e3, 1.0 / decode_s, prefill_tps);
    std::fs::write(path, s).unwrap_or_else(|e| panic!("write {}: {}", path, e));
    println!("\nwrote {}", path);
}

/// Parse the `kernels` records of a file written by `write_json`.
fn read_json(path: &str) -> Vec<Rec> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {}", path, e));
    let mut out = Vec::new();
    for line in text.lines() {
        let field = |key: &str| -> Option<&str> {
            let at = line.find(key)? + key.len();
            let rest = line[at..].trim_start_matches([':', ' ']);
            Some(rest)
        };
        let (Some(n), Some(t), Some(u)) = (field("\"name\""), field("\"n_tok\""), field("\"us\"")) else { continue };
        let name = n.trim_start_matches('"').split('"').next().unwrap().to_string();
        let num = |s: &str| s.split(|c: char| c == ',' || c == '}').next().unwrap().trim().parse::<f64>().unwrap();
        out.push(Rec { name, n_tok: num(t) as usize, us: num(u) });
    }
    out
}

/// Returns the number of regressions beyond `tol` (fractional slowdown).
fn compare(base: &[Rec], now: &[Rec], tol: f64) -> usize {
    println!("\nperf gate vs baseline (tolerance +{:.0} %):", tol * 100.0);
    let mut bad = 0;
    for b in base {
        match now.iter().find(|r| r.name == b.name && r.n_tok == b.n_tok) {
            Some(r) => {
                let ratio = r.us / b.us;
                // 1 us of absolute slack: the smallest kernels sit at the
                // ~2 us launch floor where scheduling noise is +-30 %
                let flag = if r.us > b.us * (1.0 + tol) + 1.0 {
                    bad += 1;
                    "REGRESSION"
                } else if ratio < 1.0 - tol {
                    "faster"
                } else {
                    ""
                };
                if !flag.is_empty() {
                    println!("  {:<46} n_tok={:<4} {:>10.1} -> {:>10.1} us  x{:.2}  {}", b.name, b.n_tok, b.us, r.us, ratio, flag);
                }
            }
            None => {
                bad += 1;
                println!("  {:<46} n_tok={:<4} missing from this run", b.name, b.n_tok);
            }
        }
    }
    println!("  {} of {} baseline kernels regressed", bad, base.len());
    bad
}

// ------------------------------------------------------ tuning modes

fn sweep(layout: PtqLayout) {
    let mut o = NvOptions::default();
    o.ptq_layout = layout;
    let mut nv = NvBackend::with_options(o).expect("NVIDIA backend");
    let rep = Report { recs: Vec::new(), quick: false };
    println!("== mat-vec geometry sweep, layout {:?} ==", layout);
    for &(name, rows, cols) in &SHAPES[..5] {
        let (w, bytes) = rand_mat(&mut nv, rows, cols);
        let mut rng = Rng(5);
        let x = rand_buf(&mut nv, &mut rng, cols, 1.0);
        let y = nv.alloc(rows * 4).unwrap();
        println!("{} ({:.1} MB)", name, bytes as f64 / 1e6);
        let mut best = (f64::MAX, MatvecTune::default());
        for threads in [256u32, 512, 768] {
            for nj in [2u32, 4, 6, 8] {
                let mut line = format!("  T={:4} nj={}:", threads, nj);
                for kc in [1u32, 2, 3, 4, 6, 8] {
                    let tune = MatvecTune { threads, nj, kc, skip: 0 };
                    nv.set_matvec_tune(tune);
                    let s = rep.time(&mut nv, 50, |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), 1).unwrap());
                    line += &format!(" kc{}={:.0}", kc, s * 1e6);
                    if s < best.0 {
                        best = (s, tune);
                    }
                }
                println!("{}", line);
            }
        }
        println!("  best {:.1} us = {:.0} GB/s with {:?}", best.0 * 1e6, bytes as f64 / best.0 / 1e9, best.1);
        nv.set_matvec_tune(MatvecTune::default());
        for b in [w.buf, x, y] {
            nv.free(b).unwrap();
        }
    }
}

/// The model's stacked decode shapes: one column vs two columns in one pass
/// (`ptq_matvec2`), over the two-column kernel's threads x rows-per-thread.
fn sweep2() {
    let mut nv = NvBackend::new().expect("NVIDIA backend");
    let rep = Report { recs: Vec::new(), quick: false };
    const STACKS: &[(&str, usize, usize)] = &[
        ("ffn gate+up 5120->34816", 34816, 5120),
        ("ffn_down 17408->5120", 5120, 17408),
        ("gdn qkv+gate 5120->16384", 16384, 5120),
        ("ssm_out/attn_out 6144->5120", 5120, 6144),
        ("attn q+k+v 5120->14336", 14336, 5120),
        ("lm_head 5120->248320", 248320, 5120),
    ];
    println!("== two-column mat-vec sweep (us per launch pair; x = ratio to ONE one-column mat-vec) ==");
    let full = std::env::args().any(|a| a == "full");
    for &(name, rows, cols) in STACKS {
        let (w, bytes) = rand_mat(&mut nv, rows, cols);
        let mut rng = Rng(5);
        let x = rand_buf(&mut nv, &mut rng, 2 * cols, 1.0);
        let y = nv.alloc(2 * rows * 4).unwrap();
        let reps = if rows > 100000 { 20 } else { 100 };
        let one = rep.time(&mut nv, reps, |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), 1).unwrap());
        let plan = nv.plan_matvec2(rows, cols / 128);
        let two = rep.time(&mut nv, reps, |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), 2).unwrap());
        // compute only: zero strides, every row reads one cached block
        let p1 = nv.plan_matvec(rows, cols / 128);
        nv.set_matvec_tune(MatvecTune { threads: p1.threads, nj: p1.nj, kc: p1.kc, skip: 3 });
        let one_c = rep.time(&mut nv, reps, |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), 1).unwrap());
        let two_c = rep.time(&mut nv, reps, |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), 2).unwrap());
        nv.set_matvec_tune(MatvecTune { threads: p1.threads, nj: p1.nj, kc: p1.kc, skip: 4 });
        let one_l = rep.time(&mut nv, reps, |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), 1).unwrap());
        let two_l = rep.time(&mut nv, reps, |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), 2).unwrap());
        nv.set_matvec_tune(MatvecTune::default());
        println!("{:<30} no DRAM, no conflicts: 1 col {:>7.1} us, 2 col {:>7.1} us; weights from L2: 1 col {:>7.1} us, 2 col {:>7.1} us", "", one_c * 1e6, two_c * 1e6, one_l * 1e6, two_l * 1e6);
        println!(
            "{:<30} {:>6.1} MB  1 col {:>7.1} us ({:.0} GB/s)   2 col {:>7.1} us = x{:.2}  (plan {}x{}x{})",
            name,
            bytes as f64 / 1e6,
            one * 1e6,
            bytes as f64 / one / 1e9,
            two * 1e6,
            two / one,
            plan.threads,
            plan.nj,
            plan.kc
        );
        if full {
            let mut best = (f64::MAX, MatvecTune::default());
            for threads in [256u32, 512, 768, 1024] {
                let mut line = format!("  T={:4}:", threads);
                for nj in [4u32, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16] {
                    let tune = MatvecTune { threads, nj, kc: 0, skip: 0 };
                    nv.set_matvec2_tune(tune);
                    let s = rep.time(&mut nv, reps / 2, |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), 2).unwrap());
                    line += &format!(" nj{}={:.1}", nj, s * 1e6);
                    if s < best.0 {
                        best = (s, tune);
                    }
                }
                println!("{}", line);
            }
            println!("  best {:.1} us = x{:.2} with T={} nj={}", best.0 * 1e6, best.0 / one, best.1.threads, best.1.nj);
            nv.set_matvec2_tune(MatvecTune::default());
        }
        for b in [w.buf, x, y] {
            nv.free(b).unwrap();
        }
    }
}

/// Raw read ceiling: threads stream 28-byte records with 7 u32 loads each.
fn ceiling() {
    let mut nv = NvBackend::new().expect("NVIDIA backend");
    let bytes = 512usize << 20;
    let buf = nv.alloc(bytes).unwrap();
    let n_rec = bytes / 28;
    for (threads, rpt) in [(256u32, 1u32), (256, 4), (512, 4), (512, 16), (1024, 16), (512, 64)] {
        let n_thr = n_rec / rpt as usize;
        let out = nv.alloc(n_thr * 4 + 4096).unwrap();
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t = Instant::now();
            nv.bench_read(buf, n_rec, out, threads, rpt).unwrap();
            nv.sync().unwrap();
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!("read ceiling: {} threads/CTA, {} records/thread: {:.0} GB/s", threads, rpt, bytes as f64 / best / 1e9);
        nv.free(out).unwrap();
    }
}

/// Attention at several cache depths, decode and prefill, with the
/// K/V-sharing kernel (`attention_g`) and the one-CTA-per-head kernel.
fn attn_depths() {
    let mut nv = NvBackend::new().expect("NVIDIA backend");
    let rep = Report { recs: Vec::new(), quick: false };
    let mut rng = Rng(77);
    let max_kv = 16384usize;
    let kv = rand_buf(&mut nv, &mut rng, max_kv * 1024, 1.0);
    let kc = nv.alloc(max_kv * 2048).unwrap();
    let vc = nv.alloc(max_kv * 2048).unwrap();
    nv.store_f16(kv.into(), kc.into(), max_kv * 1024).unwrap();
    nv.store_f16(kv.into(), vc.into(), max_kv * 1024).unwrap();
    let q = rand_buf(&mut nv, &mut rng, 256 * 6144, 1.0);
    let out = nv.alloc(256 * 6144 * 4).unwrap();
    println!("{:>6} {:>7} {:>14} {:>14} {:>7}   (24 heads, 4 KV heads, head dim 256; us per call)", "n_tok", "n_kv", "attention_g", "attention", "ratio");
    for (n_tok, n_kv) in [(1usize, 128usize), (1, 1024), (1, 2048), (1, 4096), (1, 8192), (1, 16384), (256, 256), (256, 1024), (256, 2048), (256, 4096), (256, 8192)] {
        let args = AttnArgs { q: q.into(), k_cache: kc.into(), v_cache: vc.into(), out: out.into(), n_tok, n_kv, n_head: 24, n_head_kv: 4, hd: 256, scale: 1.0 / 16.0 };
        let reps = if n_tok == 1 { 100 } else { 2 };
        let mut t = [0f64; 2];
        for (i, ungrouped) in [false, true].into_iter().enumerate() {
            nv.set_attention_ungrouped(ungrouped);
            t[i] = rep.time(&mut nv, reps, |nv| nv.attention(&args).unwrap());
        }
        nv.set_attention_ungrouped(false);
        println!("{:>6} {:>7} {:>14.1} {:>14.1} {:>7.2}", n_tok, n_kv, t[0] * 1e6, t[1] * 1e6, t[1] / t[0]);
    }
}

/// The two queries of a draft pass: one launch of the pair kernel vs two
/// one-query launches, by cache depth.
fn attn_pair() {
    let mut nv = NvBackend::new().expect("NVIDIA backend");
    let rep = Report { recs: Vec::new(), quick: false };
    let mut rng = Rng(77);
    let max_kv = 32768usize;
    let kv = rand_buf(&mut nv, &mut rng, max_kv * 1024, 1.0);
    let kc = nv.alloc(max_kv * 2048).unwrap();
    let vc = nv.alloc(max_kv * 2048).unwrap();
    nv.store_f16(kv.into(), kc.into(), max_kv * 1024).unwrap();
    nv.store_f16(kv.into(), vc.into(), max_kv * 1024).unwrap();
    let q = rand_buf(&mut nv, &mut rng, 2 * 6144, 1.0);
    let out = nv.alloc(2 * 6144 * 4).unwrap();
    println!("{:>7} {:>12} {:>12} {:>12} {:>7}   (us; 24 heads, 4 KV heads, head dim 256)", "n_kv", "one query", "two launches", "pair kernel", "ratio");
    for n_kv in [100usize, 500, 1000, 1500, 2000, 2500, 3000, 4000, 6000, 8200, 12000, 16000, 24000, 32000] {
        let args = AttnArgs { q: q.into(), k_cache: kc.into(), v_cache: vc.into(), out: out.into(), n_tok: 2, n_kv, n_head: 24, n_head_kv: 4, hd: 256, scale: 1.0 / 16.0 };
        let one = rep.time(&mut nv, 100, |nv| nv.attention(&AttnArgs { n_tok: 1, ..args }).unwrap());
        nv.set_attention_pair_off(true);
        let two = rep.time(&mut nv, 100, |nv| nv.attention_pair(&args).unwrap());
        nv.set_attention_pair_off(false);
        let pair = rep.time(&mut nv, 100, |nv| nv.attention_pair(&args).unwrap());
        let one2 = rep.time(&mut nv, 100, |nv| nv.attention_pair(&AttnArgs { n_tok: 1, ..args }).unwrap());
        println!("{:>7} {:>12.1} {:>12.1} {:>12.1} {:>7.2}   decode kernel, one query: {:>7.1}", n_kv, one * 1e6, two * 1e6, pair * 1e6, pair / two, one2 * 1e6);
    }
}

/// Joint geometry sweep for retuning on a new card: for each model shape the
/// k-chunking (shared by both mat-vec kernels, it fixes the summation order)
/// with the best two-column time, then the best one-column threads / rows
/// per thread at that k-chunking. Prints table rows for `nv/tuned.rs`.
fn sweep3() {
    let mut nv = NvBackend::new().expect("NVIDIA backend");
    let rep = Report { recs: Vec::new(), quick: true };
    const STACKS: &[(&str, usize, usize)] = &[
        ("ffn gate+up", 34816, 5120),
        ("ffn_down", 5120, 17408),
        ("gdn qkv+gate", 16384, 5120),
        ("ssm_out/attn_out", 5120, 6144),
        ("attn q+k+v", 14336, 5120),
        ("ffn_up alone", 17408, 5120),
        ("lm_head", 248320, 5120),
    ];
    println!("== joint mat-vec sweep on {} ({} SMs) ==", nv.info().name, nv.info().sm_count);
    for &(name, rows, cols) in STACKS {
        let (w, _) = rand_mat(&mut nv, rows, cols);
        let mut rng = Rng(5);
        let x = rand_buf(&mut nv, &mut rng, 2 * cols, 1.0);
        let y = nv.alloc(2 * rows * 4).unwrap();
        let big = rows > 100000;
        let reps = if big { 20 } else { 100 };
        let kcs: &[u32] = if big { &[10, 15, 20, 30, 40] } else { &[1, 2, 3, 4, 6, 8] };
        let mut all = Vec::new();
        for &kc in kcs {
            nv.set_matvec_tune(MatvecTune { threads: 256, nj: 8, kc, skip: 0 });
            for threads in [256u32, 512] {
                for nj in 5u32..=16 {
                    nv.set_matvec2_tune(MatvecTune { threads, nj, kc: 0, skip: 0 });
                    let s = rep.time(&mut nv, reps, |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), 2).unwrap());
                    all.push((s, kc, threads, nj));
                }
            }
        }
        all.sort_by(|a, b| a.0.total_cmp(&b.0));
        // confirm the five best with full-length timing
        let full = Report { recs: Vec::new(), quick: false };
        let mut top: Vec<_> = all[..5]
            .iter()
            .map(|&(_, kc, threads, nj)| {
                nv.set_matvec_tune(MatvecTune { threads: 256, nj: 8, kc, skip: 0 });
                nv.set_matvec2_tune(MatvecTune { threads, nj, kc: 0, skip: 0 });
                (full.time(&mut nv, reps, |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), 2).unwrap()), kc, threads, nj)
            })
            .collect();
        top.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (s2, kc, t2, nj2) = top[0];
        let mut one = Vec::new();
        for threads in [256u32, 512, 768] {
            for nj in 2u32..=8 {
                nv.set_matvec_tune(MatvecTune { threads, nj, kc, skip: 0 });
                one.push((full.time(&mut nv, reps / 2, |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), 1).unwrap()), threads, nj));
            }
        }
        one.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (s1, t1, nj1) = one[0];
        println!(
            "{:<18} (({}, {})): kc {}  two-col {}x{} {:.1} us  one-col {}x{} {:.1} us   runners-up 2col: {:?}",
            name, rows, cols / 128, kc, t2, nj2, s2 * 1e6, t1, nj1, s1 * 1e6,
            top[1..].iter().map(|t| format!("kc{} {}x{} {:.1}", t.1, t.2, t.3, t.0 * 1e6)).collect::<Vec<_>>()
        );
        nv.set_matvec_tune(MatvecTune::default());
        nv.set_matvec2_tune(MatvecTune::default());
        for b in [w.buf, x, y] {
            nv.free(b).unwrap();
        }
    }
}

/// Where a decode mat-vec's time goes, per real shape and for one and two
/// columns: the whole op, the mat-vec launch alone, the reduce launch alone,
/// the mat-vec with no DRAM traffic (its instruction cost), with the weights
/// served from cache (plus shared-memory bank conflicts), and a plain read
/// of the same bytes (the ceiling at this size, best of several geometries).
fn fixed() {
    let mut nv = NvBackend::new().expect("NVIDIA backend");
    let rep = Report { recs: Vec::new(), quick: false };
    const STACKS: &[(&str, usize, usize)] = &[
        ("ffn gate+up", 34816, 5120),
        ("ffn_down", 5120, 17408),
        ("gdn qkv+gate", 16384, 5120),
        ("ssm_out/attn_out", 5120, 6144),
        ("attn q+k+v", 14336, 5120),
        ("lm_head", 248320, 5120),
    ];
    let tiny = nv.alloc(64 * 4).unwrap();
    let floor = rep.time(&mut nv, 200, |nv| nv.add(tiny.into(), tiny.into(), tiny.into(), 16).unwrap());
    println!("== mat-vec time split on {} ({} SMs); one trivial launch {:.2} us ==", nv.info().name, nv.info().sm_count, floor * 1e6);
    println!("{:<18} {:>7} {:>4} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>7}", "shape", "MB", "cols", "full", "matvec", "reduce", "no-DRAM", "cached", "read", "GB/s");
    for &(name, rows, cols) in STACKS {
        let (w, bytes) = rand_mat(&mut nv, rows, cols);
        let mut rng = Rng(5);
        let x = rand_buf(&mut nv, &mut rng, 2 * cols, 1.0);
        let y = nv.alloc(2 * rows * 4).unwrap();
        let reps = if rows > 100000 { 20 } else { 100 };
        let n_rec = bytes / 28;
        let mut read = f64::MAX;
        for (threads, rpt) in [(256u32, 4u32), (512, 4), (512, 16), (1024, 16), (512, 64), (256, 64)] {
            let out = nv.alloc(n_rec / rpt as usize * 4 + 4096).unwrap();
            read = read.min(rep.time(&mut nv, reps, |nv| nv.bench_read(w.buf, n_rec, out, threads, rpt).unwrap()));
            nv.free(out).unwrap();
        }
        for n in [1usize, 2] {
            let mut t = [0.0f64; 5];
            for (i, skip) in [0u32, 2, 1, 3, 4].into_iter().enumerate() {
                nv.set_matvec_tune(MatvecTune { threads: 0, nj: 0, kc: 0, skip });
                t[i] = rep.time(&mut nv, reps, |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), n).unwrap()) * 1e6;
            }
            // skips 3 and 4 still launch the reduce
            println!(
                "{:<18} {:>7.1} {:>4} {:>8.1} {:>8.1} {:>8.1} {:>8.1} {:>8.1} {:>8.1} {:>7.0}",
                name, bytes as f64 / 1e6, n, t[0], t[1], t[2], t[3] - t[2], t[4] - t[2], read * 1e6, bytes as f64 / (t[0] * 1e-6) / 1e9
            );
        }
        nv.set_matvec_tune(MatvecTune::default());
        for b in [w.buf, x, y] {
            nv.free(b).unwrap();
        }
    }
}

/// What a cross-device hand-off costs: a chain `y = A x; x = B y` with A
/// and B on the same card and on different cards (two hand-offs per
/// iteration: `rows` f32 one way, `cols` f32 back).
fn peer() {
    use decodrs_gpu::nv2::{Nv2Backend, Nv2Options};
    println!("== cross-device hand-off (us per iteration of y = A x; x = B y, one column) ==");
    for &(rows, cols) in &[(5120usize, 5120usize), (34816, 5120)] {
        let mut us = [0f64; 2];
        for (i, split) in [1.0f32, 0.5].into_iter().enumerate() {
            let mut nv = Nv2Backend::with_options(Nv2Options { split, ..Default::default() }).expect("two NVIDIA devices");
            let mat = |nv: &mut Nv2Backend, part: usize, r: usize, c: usize| {
                let mut rng = Rng(11 + part as u64);
                let data: Vec<u8> = (0..decodrs_gpu::ptq::mat_bytes(r, c)).map(|k| if k % 28 < 26 { (rng.next_u64() % 243) as u8 } else { [0u8, 0x20][k % 28 - 26] }).collect();
                nv.place_hint(part, 2).unwrap();
                nv.load_ptq1_0(&data, r, c).unwrap()
            };
            let a = mat(&mut nv, 0, rows, cols);
            let b = mat(&mut nv, 1, cols, rows);
            let x = nv.alloc_f32(&vec![0.001f32; cols]).unwrap();
            let y = nv.alloc(rows * 4).unwrap();
            let mut best = f64::MAX;
            for _ in 0..7 {
                let t = Instant::now();
                for _ in 0..200 {
                    nv.linear_ptq1_0(&a, x.into(), y.into(), 1).unwrap();
                    nv.linear_ptq1_0(&b, y.into(), x.into(), 1).unwrap();
                }
                nv.sync().unwrap();
                best = best.min(t.elapsed().as_secs_f64() / 200.0);
            }
            us[i] = best * 1e6;
        }
        println!(
            "{rows} x {cols}: one card {:.1} us, two cards {:.1} us -> {:.1} us per hand-off ({} and {} KiB)",
            us[0], us[1], (us[1] - us[0]) / 2.0, rows * 4 / 1024, cols * 4 / 1024
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let has = |f: &str| args.iter().any(|a| a == f);
    let val = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).cloned();
    if has("sweep") {
        sweep(if has("row") { PtqLayout::RowMajor } else { PtqLayout::BlockMajor });
        return;
    }
    if has("fixed") {
        fixed();
        return;
    }
    if has("peer") {
        peer();
        return;
    }
    if has("sweep3") {
        sweep3();
        return;
    }
    if has("sweep2") {
        sweep2();
        return;
    }
    if has("ceiling") {
        ceiling();
        return;
    }
    if has("attnpair") {
        attn_pair();
        return;
    }
    if has("attn") {
        attn_depths();
        return;
    }
    let mut nv = match NvBackend::new() {
        Ok(nv) => nv,
        Err(e) => {
            eprintln!("no NVIDIA backend: {}", e);
            return;
        }
    };
    let info = nv.info().clone();
    println!(
        "device: {} (sm_{}{}, {} SMs, {:.1} GiB), driver API {}, kernels: {}",
        info.name,
        info.cc_major,
        info.cc_minor,
        info.sm_count,
        info.total_mem as f64 / (1u64 << 30) as f64,
        info.driver_version,
        if info.precompiled { "ptxas SASS" } else { "driver-JIT PTX" }
    );
    println!("ptq layout: {:?}, tensor-core path from n_tok >= {}\n", nv.options().ptq_layout, nv.options().mma_min_tokens);
    let mut rep = Report { recs: Vec::new(), quick: has("--quick") };
    // ---- multi-sequence serving: `bench -- rows [--only SUBSTR] [--json F]`
    // times only the rows-per-pass entries whose name contains SUBSTR
    if has("fxprof") {
        serving_fx::profile(&mut nv, &rep, val("--only").as_deref());
        return;
    }
    if has("q4-attn") {
        // bench -- q4-attn [--only SUBSTR] [--json F]
        serving_q4_attn::bench(&mut nv, &mut rep, val("--only").as_deref());
        if let Some(path) = val("--json") {
            serving_rows::write_json(&path, &rep.recs);
        }
        return;
    }
    if has("ink-attn") {
        // bench -- ink-attn [--only SUBSTR] [--json F]
        serving_ink_attn::bench(&mut nv, &mut rep, val("--only").as_deref());
        if let Some(path) = val("--json") {
            serving_rows::write_json(&path, &rep.recs);
        }
        return;
    }
    if has("fx") {
        // bench -- fx [--only SUBSTR] [--rs 1,2,4,8,16] [--modes exact,old,new] [--warps W] [--json F]
        let rs: Vec<usize> = val("--rs").unwrap_or_else(|| "1,2,4,8,16".into()).split(',').map(|s| s.parse().expect("row count")).collect();
        let warps = val("--warps").and_then(|s| s.parse().ok()).unwrap_or(0);
        let probe = val("--probe").and_then(|s| s.parse().ok()).unwrap_or(0);
        let ksplit = val("--ks").and_then(|s| s.parse().ok()).unwrap_or(0);
        let chunk = val("--chunk").and_then(|s| s.parse().ok()).unwrap_or(0);
        nv.set_fx_tune(decodrs_gpu::nv::batch::FxTune { warps, probe, ksplit, chunk, ..Default::default() });
        serving_fx::bench(&mut nv, &mut rep, val("--only").as_deref(), &rs, &val("--modes").unwrap_or_else(|| "exact,old,new".into()));
        if let Some(path) = val("--json") {
            serving_rows::write_json(&path, &rep.recs);
        }
        return;
    }
    if has("q3") {
        // bench -- q3 [--only SUBSTR] [--rs 1,8,32,64,128,256] [--peak TFLOPS] [--json F]
        let rs: Vec<usize> = val("--rs").unwrap_or_else(|| "1,8,32,64,128,256".into()).split(',').map(|s| s.parse().expect("row count")).collect();
        let peak = val("--peak").and_then(|s| s.parse().ok()).unwrap_or(71.0);
        serving_q3::bench(&mut nv, &mut rep, val("--only").as_deref(), &rs, peak);
        if let Some(path) = val("--json") {
            serving_rows::write_json(&path, &rep.recs);
        }
        return;
    }
    if has("q") {
        // bench -- q [--only SUBSTR] [--rs 1,4,16,256] [--plain | --mv | --mma] [--json F]
        let rs: Vec<usize> = val("--rs").unwrap_or_else(|| "1,2,4,8,16,64,256".into()).split(',').map(|s| s.parse().expect("row count")).collect();
        use decodrs_gpu::nv::qmat::QKernels;
        let k = if has("--plain") { QKernels::Plain } else if has("--mv") { QKernels::Mv } else if has("--mma") { QKernels::Mma } else { QKernels::Auto };
        serving_qmat::bench(&mut nv, &mut rep, val("--only").as_deref(), &rs, k);
        if let Some(path) = val("--json") {
            serving_rows::write_json(&path, &rep.recs);
        }
        return;
    }
    if has("qw") {
        // bench -- qw [--only SUBSTR] [--rs 1,4,16,256] [--mv | --mma] [--json F]
        let rs: Vec<usize> = val("--rs").unwrap_or_else(|| "1,2,4,8,16,64,256".into()).split(',').map(|s| s.parse().expect("row count")).collect();
        use decodrs_gpu::nv::qmat::QKernels;
        let k = if has("--mv") { QKernels::Mv } else if has("--mma") { QKernels::Mma } else { QKernels::Auto };
        serving_qwen::bench(&mut nv, &mut rep, val("--only").as_deref(), &rs, k);
        if let Some(path) = val("--json") {
            serving_rows::write_json(&path, &rep.recs);
        }
        return;
    }
    if has("q4g") {
        // bench -- q4g [--only SUBSTR] [--rs 1,8,256] [--json F]
        let rs: Vec<usize> = val("--rs").unwrap_or_else(|| "1,8,256".into()).split(',').map(|s| s.parse().expect("row count")).collect();
        serving_q4g::bench(&mut nv, &mut rep, val("--only").as_deref(), &rs);
        if let Some(path) = val("--json") {
            serving_rows::write_json(&path, &rep.recs);
        }
        return;
    }
    if has("q4hc") {
        // bench -- q4hc [--only SUBSTR] [--rs 1,8,256] [--json F]
        let rs: Vec<usize> = val("--rs").unwrap_or_else(|| "1,8,256".into()).split(',').map(|s| s.parse().expect("row count")).collect();
        serving_q4hc::bench(&mut nv, &mut rep, val("--only").as_deref(), &rs);
        if let Some(path) = val("--json") {
            serving_rows::write_json(&path, &rep.recs);
        }
        return;
    }
    if has("q4gdn") {
        // bench -- q4gdn [--only SUBSTR] [--rs 1,8,256] [--json F]
        let rs: Vec<usize> = val("--rs").unwrap_or_else(|| "1,8,16,64,256".into()).split(',').map(|s| s.parse().expect("row count")).collect();
        serving_q4_gdn::bench(&mut nv, &mut rep, val("--only").as_deref(), &rs);
        if let Some(path) = val("--json") {
            serving_rows::write_json(&path, &rep.recs);
        }
        return;
    }
    if has("ink") {
        // bench -- ink [--only SUBSTR] [--rs 1,8,256] [--json F]
        let rs: Vec<usize> = val("--rs").unwrap_or_else(|| "1,8,256".into()).split(',').map(|s| s.parse().expect("row count")).collect();
        serving_ink::bench(&mut nv, &mut rep, val("--only").as_deref(), &rs);
        if let Some(path) = val("--json") {
            serving_rows::write_json(&path, &rep.recs);
        }
        return;
    }
    if has("rowsweep") {
        serving_rows::sweep_rows(&mut nv, &rep, val("--only").as_deref());
        return;
    }
    if has("rows") {
        serving_rows::bench_rows(&mut nv, &mut rep, val("--only").as_deref());
        if let Some(path) = val("--json") {
            serving_rows::write_json(&path, &rep.recs);
        }
        return;
    }
    bench_linears(&mut nv, &mut rep);
    let (decode_s, prefill_tps) = bench_layers(&mut nv, &mut rep);
    bench_draft(&mut nv, &mut rep);
    let (free, total) = nv.mem_info().unwrap();
    println!("\ndevice memory now: {:.0} MiB free of {:.0} MiB", free as f64 / 1048576.0, total as f64 / 1048576.0);
    if let Some(path) = val("--json") {
        write_json(&path, &nv, &rep, decode_s, prefill_tps);
    }
    if let Some(path) = val("--baseline") {
        let tol = val("--tolerance").and_then(|s| s.parse().ok()).unwrap_or(0.25);
        if compare(&read_json(&path), &rep.recs, tol) > 0 {
            std::process::exit(2);
        }
    }
}
