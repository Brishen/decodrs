//! `bench -- qw [--only SUBSTR] [--rs 1,4,16,256] [--mv | --mma] [--json F]`:
//! the weight products of Qwen3.8-Flash-Next (qwen4exp) on its real shapes,
//! random weights in the real formats, per row count. Expert products route
//! each row to 10 random distinct experts of 512; their bytes are the
//! device bytes of the distinct experts the call reads, which is what a
//! kernel has to stream; "% ceil" is against 828 GB/s.
use super::{Rec, Report};
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::qmat::QKernels;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::qmat::{random_matrix, QFmt};
use decodrs_gpu::{Backend, QMat};

#[path = "qwen_moe.rs"]
mod moe;

/// What a shape runs.
#[derive(Clone, Copy, PartialEq)]
enum Op {
    /// `linear_q`
    Dense,
    /// `linear_q_experts_glu` of a stacked gate/up stack (`rows` = 2 nff)
    ExpGlu,
    /// `linear_q_experts`, x per slot (the down product)
    ExpDown,
    /// `linear_q_glu` of one stacked gate/up matrix (a shared expert)
    DenseGlu,
}

/// (name, format, rows, cols, experts, op)
const SHAPES: &[(&str, QFmt, usize, usize, usize, Op)] = &[
    ("q2/exp_gate_up+glu 2560->2x640", QFmt::Q2_0, 1280, 2560, 512, Op::ExpGlu),
    ("q2/exp_down 640->2560", QFmt::Q2_0, 2560, 640, 512, Op::ExpDown),
    ("q2/shexp_gate_up+glu 2560->2x640", QFmt::Q2_0, 1280, 2560, 1, Op::DenseGlu),
    ("q2/shexp_down 640->2560", QFmt::Q2_0, 2560, 640, 1, Op::Dense),
    ("q2/ple_key 2560->10240", QFmt::Q2_0, 10240, 2560, 1, Op::Dense),
    ("q2/attn_q 2560->12288", QFmt::Q2_0, 12288, 2560, 1, Op::Dense),
    ("q3k/attn_qkv 2560->10240", QFmt::Q3K, 10240, 2560, 1, Op::Dense),
    ("iq4xs/attn_qkv 2560->10240", QFmt::Iq4Xs, 10240, 2560, 1, Op::Dense),
    ("q4k/attn_qkv 2560->10240", QFmt::Q4K, 10240, 2560, 1, Op::Dense),
    ("q3k/attn_gate 2560->6144", QFmt::Q3K, 6144, 2560, 1, Op::Dense),
    ("iq4xs/ssm_out 6144->2560", QFmt::Iq4Xs, 2560, 6144, 1, Op::Dense),
    ("q4k/ssm_out 6144->2560", QFmt::Q4K, 2560, 6144, 1, Op::Dense),
    ("q5k/attn_output 6144->2560", QFmt::Q5K, 2560, 6144, 1, Op::Dense),
    ("q6k/attn_output 6144->2560", QFmt::Q6K, 2560, 6144, 1, Op::Dense),
    ("q3k/shexp_gate_up+glu 2560->2x640", QFmt::Q3K, 1280, 2560, 1, Op::DenseGlu),
    ("q4k/attn_k 2560->512", QFmt::Q4K, 512, 2560, 1, Op::Dense),
    ("q4_0/shexp_down 640->2560", QFmt::Q4_0, 2560, 640, 1, Op::Dense),
    ("q5k/head 2560->248320", QFmt::Q5K, 248320, 2560, 1, Op::Dense),
    // Qwen4-35B-A3B's experts (256, 8 per row; names "35b/": k = 8)
    ("35b/iq4xs/exp_gate_up+glu 2048->2x512", QFmt::Iq4Xs, 1024, 2048, 256, Op::ExpGlu),
    ("35b/q4k/exp_down 512->2048", QFmt::Q4K, 2048, 512, 256, Op::ExpDown),
    ("35b/q8/shexp_gate_up+glu 2048->2x512", QFmt::Q8_0, 1024, 2048, 1, Op::DenseGlu),
    // the coder build's experts (256 per layer)
    ("iq3xxs/exp_gate_up+glu 2560->2x640", QFmt::Iq3Xxs, 1280, 2560, 256, Op::ExpGlu),
    ("iq2s/exp_gate_up+glu 2560->2x640", QFmt::Iq2S, 1280, 2560, 256, Op::ExpGlu),
    ("iq3s/exp_gate_up+glu 2560->2x640", QFmt::Iq3S, 1280, 2560, 256, Op::ExpGlu),
    ("iq4nl/exp_down 640->2560", QFmt::Iq4Nl, 2560, 640, 256, Op::ExpDown),
    // Qwen3.5-27B dense K-quants (Gliese Q5_K_M; names "27b/")
    ("27b/q5k/ffn_gate_up+glu 5120->2x17408", QFmt::Q5K, 34816, 5120, 1, Op::DenseGlu),
    ("27b/q5k/ffn_down 17408->5120", QFmt::Q5K, 5120, 17408, 1, Op::Dense),
    ("27b/q6k/ffn_down 17408->5120", QFmt::Q6K, 5120, 17408, 1, Op::Dense),
    ("27b/q5k/ffn_down_part 9728->5120", QFmt::Q5K, 5120, 9728, 1, Op::Dense),
    ("27b/q5k/attn_qkv 5120->10240", QFmt::Q5K, 10240, 5120, 1, Op::Dense),
    ("27b/q5k/attn_gate 5120->6144", QFmt::Q5K, 6144, 5120, 1, Op::Dense),
    ("27b/q5k/ssm_out 6144->5120", QFmt::Q5K, 5120, 6144, 1, Op::Dense),
    ("27b/q5k/attn_q 5120->12288", QFmt::Q5K, 12288, 5120, 1, Op::Dense),
    ("27b/q5k/attn_k 5120->1024", QFmt::Q5K, 1024, 5120, 1, Op::Dense),
    ("27b/q5k/ssm_alpha 5120->48", QFmt::Q5K, 48, 5120, 1, Op::Dense),
    ("27b/q6k/head 5120->248320", QFmt::Q6K, 248320, 5120, 1, Op::Dense),
];

const K: usize = 10;
const CEILING: f64 = 828.0;

/// Experts per row of a shape (Qwen4-35B-A3B's: 8).
fn k_of(name: &str) -> usize {
    if name.starts_with("35b/") {
        8
    } else {
        K
    }
}

fn route(rng: &mut Rng, n: usize, n_mat: usize, k: usize) -> Vec<u32> {
    let mut ids = Vec::new();
    for _ in 0..n {
        let mut row: Vec<u32> = Vec::new();
        while row.len() < k {
            let e = (rng.next_u64() % n_mat as u64) as u32;
            if !row.contains(&e) {
                row.push(e);
            }
        }
        ids.extend(row);
    }
    ids
}

fn load(nv: &mut NvBackend, rng: &mut Rng, fmt: QFmt, rows: usize, cols: usize, n_mat: usize, op: Op) -> QMat {
    if matches!(op, Op::ExpGlu | Op::DenseGlu) {
        let (g, u) = (random_matrix(fmt, rng, rows / 2, cols, n_mat), random_matrix(fmt, rng, rows / 2, cols, n_mat));
        return nv.load_qmat_glu(fmt, &g, &u, rows / 2, cols, n_mat).unwrap();
    }
    nv.load_qmat(fmt, &random_matrix(fmt, rng, rows, cols, n_mat), rows, cols, n_mat, None).unwrap()
}

pub fn bench(nv: &mut NvBackend, rep: &mut Report, only: Option<&str>, rs: &[usize], kernels: QKernels) {
    nv.set_q_kernels(kernels);
    println!("== qwen4exp weight products ({kernels:?} kernels), ceiling {CEILING} GB/s ==");
    println!("{:<36} {:>5} {:>10} {:>9} {:>7} {:>6}", "product", "rows", "us/call", "MB read", "GB/s", "% ceil");
    for &(name, fmt, rows, cols, n_mat, op) in SHAPES {
        if only.is_some_and(|o| !name.contains(o)) {
            continue;
        }
        let mut rng = Rng(rows as u64 * 7 + cols as u64 + n_mat as u64);
        let w = load(nv, &mut rng, fmt, rows, cols, n_mat, op);
        let mat_bytes = fmt.device_mat_bytes(rows, cols) as f64;
        for &r in rs {
            // inputs and routes depend on the shape and row count only
            let mut rng = Rng(rows as u64 * 7 + cols as u64 + n_mat as u64 + 1000 * r as u64);
            let experts = matches!(op, Op::ExpGlu | Op::ExpDown);
            let k = k_of(name);
            let pairs = if experts { r * k } else { r };
            let nx = if op == Op::ExpDown { pairs } else { r };
            let x = nv.alloc_f32(&rng.normals(nx * cols, 1.0)).unwrap();
            let y = nv.alloc(pairs * rows * 4).unwrap();
            // QW_IDS=file: the (row, slot) ids of a real block (q4_bench's
            // routing dump) for the row count it has
            let ids = match real_ids(r) {
                Some(ids) if experts && n_mat >= 512 && k == K => ids,
                _ => route(&mut rng, r, n_mat.max(k), k),
            };
            let mut d = ids.clone();
            d.sort();
            d.dedup();
            let bi = nv.alloc(ids.len() * 4).unwrap();
            nv.upload(bi.into(), &ids.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            let reps = if rows * cols > 100_000_000 { 20 } else { 100 };
            let secs = rep.time(nv, reps, |nv| match op {
                Op::Dense => nv.linear_q(&w, x.into(), y.into(), r).unwrap(),
                Op::DenseGlu => nv.linear_q_glu(&w, x.into(), y.into(), r).unwrap(),
                Op::ExpGlu => nv.linear_q_experts_glu(&w, x.into(), bi.into(), k, y.into(), r).unwrap(),
                Op::ExpDown => nv.linear_q_experts(&w, x.into(), true, bi.into(), k, y.into(), r).unwrap(),
            });
            let mb = mat_bytes * if experts { d.len() as f64 } else { 1.0 } / 1e6;
            let gbs = mb * 1e6 / secs / 1e9;
            println!("{:<36} {:>5} {:>10.1} {:>9.2} {:>7.0} {:>5.0}%", name, r, secs * 1e6, mb, gbs, gbs / CEILING * 100.0);
            rep.recs.push(Rec { name: format!("{name}/r{r}"), n_tok: r, us: secs * 1e6 });
            for b in [x, y, bi] {
                nv.free(b).unwrap();
            }
        }
        nv.free(w.buf).unwrap();
    }
    if only.is_none_or(|o| "proj/gdn".contains(o) || o == "proj") {
        bench_gdn_proj(nv, rep, rs);
    }
    if only.is_none_or(|o| "shexp/split".contains(o) || o == "shexp") {
        bench_shared(nv, rep, rs);
    }
    if only.is_none_or(|o| o.starts_with("moe")) {
        moe::bench(nv, rep, rs);
    }
    if only.is_none_or(|o| "floor".contains(o)) {
        // the launch floor: a 32-element elementwise kernel back to back
        let (g, y) = (nv.alloc_f32(&[0.5; 64]).unwrap(), nv.alloc(32 * 4).unwrap());
        let secs = rep.time(nv, 200, |nv| nv.silu_mul(g.into(), g.into(), y.into(), 32).unwrap());
        println!("{:<36} {:>5} {:>10.1}", "floor/silu_mul 32", 1, secs * 1e6);
        rep.recs.push(Rec { name: "floor/silu_mul 32".into(), n_tok: 1, us: secs * 1e6 });
    }
    nv.set_q_kernels(QKernels::Auto);
}

/// A GDN block's projections: attn_qkv (2560 -> 10240) and attn_gate
/// (-> 6144) in their file formats plus alpha and beta (BF16, 48 rows
/// each), as the model calls them (`q4_linear_q_many_small`), against the
/// separate calls.
fn bench_gdn_proj(nv: &mut NvBackend, rep: &mut Report, rs: &[usize]) {
    use decodrs_gpu::ink::InkDense;
    use decodrs_gpu::q4::Qwen4Ops;
    let cols = 2560;
    let mut rng = Rng(93);
    for (fq, fg) in [(QFmt::Q3K, QFmt::Q3K), (QFmt::Iq4Xs, QFmt::Q3K), (QFmt::Q4K, QFmt::Iq4Xs)] {
        let mq = nv.load_qmat(fq, &random_matrix(fq, &mut rng, 10240, cols, 1), 10240, cols, 1, None).unwrap();
        let mg = nv.load_qmat(fg, &random_matrix(fg, &mut rng, 6144, cols, 1), 6144, cols, 1, None).unwrap();
        let dw: Vec<_> = (0..2)
            .map(|_| {
                let b: Vec<u8> = rng.normals(48 * cols, 0.05).iter().flat_map(|f| decodrs_gpu::host::f32_to_bf16(*f).to_le_bytes()).collect();
                let buf = nv.alloc(b.len()).unwrap();
                nv.upload(buf.into(), &b).unwrap();
                buf
            })
            .collect();
        let mb = (fq.device_mat_bytes(10240, cols) + fg.device_mat_bytes(6144, cols) + 2 * 48 * cols * 2) as f64 / 1e6;
        for &r in rs {
            let x = nv.alloc_f32(&rng.normals(r * cols, 1.0)).unwrap();
            let ys: Vec<_> = [10240usize, 6144, 48, 48].iter().map(|&m| nv.alloc(r * m * 4).unwrap()).collect();
            let ops = [decodrs_gpu::QLinear { w: mq, x: x.into(), y: ys[0].into() }, decodrs_gpu::QLinear { w: mg, x: x.into(), y: ys[1].into() }];
            let small: Vec<InkDense> = (0..2).map(|j| InkDense { w: dw[j].into(), dtype: decodrs_gpu::DType::BF16, rows: 48, cols, x: x.into(), y: ys[2 + j].into() }).collect();
            for (kind, one, synced) in [("separate", false, false), ("one call", true, false), ("one call, synced", true, true)] {
                let name = format!("proj/gdn {fq:?}+{fg:?}+2bf16 {kind}");
                // synced: a sync after every call, as the model's per-op
                // profile does (launch latency no longer hidden)
                let secs = rep.time(nv, 100, |nv| {
                    if one {
                        nv.q4_linear_q_many_small(&ops, &small, r).unwrap();
                        if synced {
                            nv.sync().unwrap();
                        }
                    } else {
                        nv.linear_q(&mq, x.into(), ys[0].into(), r).unwrap();
                        nv.linear_q(&mg, x.into(), ys[1].into(), r).unwrap();
                        nv.q4_linear_small(&small, r).unwrap();
                    }
                });
                let gbs = mb / secs / 1e3;
                println!("{:<36} {:>5} {:>10.1} {:>9.2} {:>7.0} {:>5.0}%", name, r, secs * 1e6, mb, gbs, gbs / CEILING * 100.0);
                rep.recs.push(Rec { name: format!("{name}/r{r}"), n_tok: r, us: secs * 1e6 });
            }
            for b in ys.into_iter().chain([x]) {
                nv.free(b).unwrap();
            }
        }
        for b in [mq.buf, mg.buf].into_iter().chain(dw) {
            nv.free(b).unwrap();
        }
    }
}

/// The shared expert of a block whose gate and up differ in format: the
/// four calls the model makes today against `linear_q_glu_down`.
fn bench_shared(nv: &mut NvBackend, rep: &mut Report, rs: &[usize]) {
    let (cols, nff) = (2560usize, 640usize);
    let mut rng = Rng(94);
    for (fg, fu, fd) in [(QFmt::Q3K, QFmt::Q2_0, QFmt::Q4_0), (QFmt::Iq4Xs, QFmt::Q4K, QFmt::Q2_0)] {
        let mg = nv.load_qmat(fg, &random_matrix(fg, &mut rng, nff, cols, 1), nff, cols, 1, None).unwrap();
        let mu = nv.load_qmat(fu, &random_matrix(fu, &mut rng, nff, cols, 1), nff, cols, 1, None).unwrap();
        let md = nv.load_qmat(fd, &random_matrix(fd, &mut rng, cols, nff, 1), cols, nff, 1, None).unwrap();
        let mb = (fg.device_mat_bytes(nff, cols) + fu.device_mat_bytes(nff, cols) + fd.device_mat_bytes(cols, nff)) as f64 / 1e6;
        for &r in rs {
            let x = nv.alloc_f32(&rng.normals(r * cols, 1.0)).unwrap();
            let (gu, y) = (nv.alloc(2 * r * nff * 4).unwrap(), nv.alloc(r * cols * 4).unwrap());
            let u = decodrs_gpu::View::from(gu).add_f32(r * nff);
            for (kind, one) in [("4 calls", false), ("glu_down", true)] {
                let name = format!("shexp/split {fg:?}+{fu:?}->{fd:?} {kind}");
                let secs = rep.time(nv, 200, |nv| {
                    if one {
                        nv.linear_q_glu_down(&mg, &mu, &md, x.into(), gu.into(), y.into(), r).unwrap();
                    } else {
                        nv.linear_q(&mg, x.into(), gu.into(), r).unwrap();
                        nv.linear_q(&mu, x.into(), u, r).unwrap();
                        nv.silu_mul(gu.into(), u, gu.into(), r * nff).unwrap();
                        nv.linear_q(&md, gu.into(), y.into(), r).unwrap();
                    }
                });
                println!("{:<44} {:>5} {:>10.1} {:>9.2}", name, r, secs * 1e6, mb);
                rep.recs.push(Rec { name: format!("{name}/r{r}"), n_tok: r, us: secs * 1e6 });
            }
            for b in [x, gu, y] {
                nv.free(b).unwrap();
            }
        }
        for b in [mg.buf, mu.buf, md.buf] {
            nv.free(b).unwrap();
        }
    }
}

/// The ids of `QW_IDS` (lines "row id id ..."; '#' comments) when the file
/// has exactly `rows` rows of `K` ids.
fn real_ids(rows: usize) -> Option<Vec<u32>> {
    let path = std::env::var("QW_IDS").ok()?;
    let text = std::fs::read_to_string(path).ok()?;
    let lines: Vec<Vec<u32>> = text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()).map(|l| l.split_whitespace().skip(1).map(|v| v.parse().unwrap()).collect()).collect();
    (lines.len() == rows && lines.iter().all(|l| l.len() == K)).then(|| lines.concat())
}
