//! Micro-benchmark of Gemma 4 26B A4B QAT custom native-32x64 Q4_0 kernels
//! (`q40_gemma.ptx`) vs decodrs's existing generic `q4_0_mv` (`kq_mv.ptx`) on
//! real model shapes (RTX 3080 ceiling = 675 GB/s).
//!
//! Supports `--json <PATH>` for `.claude/skills/gguf-port/scripts/kloop.py`.

use std::time::Instant;

use decodrs_gpu::gemma4::{pack_q40_32x64, Gemma4Ops, Q40Mat};
use decodrs_gpu::host::{f32_bytes, f32_to_f16, u32_bytes};
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::qmat::QFmt;
use decodrs_gpu::Backend;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn f32(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
    fn q40(&mut self, rows: usize, cols: usize, n_mat: usize) -> Vec<u8> {
        let mut out = vec![0u8; Q40Mat::raw_mat_bytes(rows, cols) * n_mat];
        for blk in out.chunks_exact_mut(18) {
            let d = f32_to_f16(self.f32() * 0.05);
            blk[0..2].copy_from_slice(&d.to_le_bytes());
            for b in &mut blk[2..18] {
                *b = (self.next() >> 56) as u8;
            }
        }
        out
    }
}

fn time_us<F: FnMut(&mut NvBackend)>(be: &mut NvBackend, warmup: usize, iters: usize, mut f: F) -> f64 {
    for _ in 0..warmup {
        f(be);
    }
    be.sync().unwrap();
    let t0 = Instant::now();
    for _ in 0..iters {
        f(be);
    }
    be.sync().unwrap();
    t0.elapsed().as_secs_f64() * 1e6 / iters as f64
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let json_path = args.windows(2).find(|w| w[0] == "--json").map(|w| w[1].clone());
    let quiet = json_path.is_some();

    let mut gpu = NvBackend::try_new().expect("CUDA GPU required");
    let mut rng = Rng(0x26B_A4B);
    let mut records: Vec<(String, usize, f64)> = Vec::new();

    if !quiet {
        println!("=== Gemma 4 26B A4B QAT Q4_0 Kernel Benchmark (RTX 3080 ceiling = 675 GB/s) ===");
        println!("{:<36} {:>8} {:>9} {:>9} {:>9}", "kernel / shape", "MB", "time(us)", "GB/s", "%ceil");
    }

    // 1. Single-token decode dense shapes (including fused QKV!)
    for &(name, rows, cols) in &[
        ("q40_decode_qkv_swa_8192x2816", 8192usize, 2816usize),
        ("q40_decode_attn_o_swa_2816x4096", 2816, 4096),
        ("q40_decode_attn_o_full_2816x8192", 2816, 8192),
        ("q40_decode_ffn_down_sh_2816x2112", 2816, 2112),
        ("q40_decode_lm_head_262144x2816", 262144, 2816),
    ] {
        let raw = rng.q40(rows, cols, 1);
        let bytes = raw.len() as f64;
        let x: Vec<f32> = (0..cols).map(|_| rng.f32()).collect();
        let gx = gpu.alloc(cols * 4).unwrap();
        let gy = gpu.alloc(rows * 4).unwrap();
        gpu.upload(gx.into(), f32_bytes(&x)).unwrap();

        let gw = gpu.load_q40(&raw, rows, cols, 1, None).unwrap();
        let us = time_us(&mut gpu, 10, 50, |b| {
            b.linear_q40(&gw, gx.into(), None, gy.into(), 1, 1, 1).unwrap();
        });
        records.push((name.to_string(), 1, us));
        if !quiet {
            let gbs = bytes / (us * 1e3);
            println!("{:<36} {:>8.2} {:>9.1} {:>9.1} {:>8.1}%", name, bytes / 1e6, us, gbs, gbs / 675.0 * 100.0);
            if cols % 128 == 0 && rows <= 8192 {
                let qm = gpu.load_qmat(QFmt::Q4_0, &raw, rows, cols, 1, None).unwrap();
                let us_old = time_us(&mut gpu, 10, 50, |b| {
                    b.linear_q(&qm, gx.into(), gy.into(), 1).unwrap();
                });
                let gbs_old = bytes / (us_old * 1e3);
                println!(
                    "  vs generic q4_0_mv                 {:>8.2} {:>9.1} {:>9.1} {:>8.1}%  (speedup: {:.2}x)",
                    bytes / 1e6, us_old, gbs_old, gbs_old / 675.0 * 100.0, us_old / us
                );
                gpu.free(qm.buf).unwrap();
            }
        }
        gpu.free(gw.buf).unwrap();
        gpu.free(gx).unwrap();
        gpu.free(gy).unwrap();
    }

    // 2. Shared MLP fused GeGLU + Routed 8 experts (gate_up GeGLU + down)
    {
        let raw_sh = rng.q40(4224, 2816, 1);
        let bytes = raw_sh.len() as f64;
        let x: Vec<f32> = (0..2816).map(|_| rng.f32()).collect();
        let gx = gpu.alloc(2816 * 4).unwrap();
        let gy = gpu.alloc(2112 * 4).unwrap();
        gpu.upload(gx.into(), f32_bytes(&x)).unwrap();
        let gw = gpu.load_q40(&raw_sh, 4224, 2816, 1, None).unwrap();
        let us = time_us(&mut gpu, 10, 50, |b| {
            b.linear_q40_geglu(&gw, gx.into(), None, gy.into(), 1, 1, 1).unwrap();
        });
        records.push(("q40_decode_ffn_sh_geglu_4224x2816".to_string(), 1, us));
        if !quiet {
            let gbs = bytes / (us * 1e3);
            println!("{:<36} {:>8.2} {:>9.1} {:>9.1} {:>8.1}%", "q40_decode_ffn_sh_geglu_4224x2816", bytes / 1e6, us, gbs, gbs / 675.0 * 100.0);
        }
        gpu.free(gw.buf).unwrap();
        gpu.free(gx).unwrap();
        gpu.free(gy).unwrap();
    }
    {
        let n_mat = 32usize;
        let raw_gu = rng.q40(1408, 2816, n_mat);
        let raw_dn = rng.q40(2816, 704, n_mat);
        let scales = vec![1.0f32; n_mat];
        let ids: Vec<u32> = vec![0, 3, 7, 11, 14, 19, 24, 30];
        let x: Vec<f32> = (0..2816).map(|_| rng.f32()).collect();
        let gx = gpu.alloc(2816 * 4).unwrap();
        let gids = gpu.alloc(8 * 4).unwrap();
        let gact = gpu.alloc(8 * 704 * 4).unwrap();
        let gy = gpu.alloc(8 * 2816 * 4).unwrap();
        gpu.upload(gx.into(), f32_bytes(&x)).unwrap();
        gpu.upload(gids.into(), u32_bytes(&ids)).unwrap();
        let gw_gu = gpu.load_q40(&raw_gu, 1408, 2816, n_mat, None).unwrap();
        let gw_dn = gpu.load_q40(&raw_dn, 2816, 704, n_mat, Some(&scales)).unwrap();

        let bytes_gu = 8.0 * Q40Mat::raw_mat_bytes(1408, 2816) as f64;
        let us_gu = time_us(&mut gpu, 10, 50, |b| {
            b.linear_q40_geglu(&gw_gu, gx.into(), Some(gids.into()), gact.into(), 1, 8, 8).unwrap();
        });
        records.push(("q40_decode_moe8_geglu_1408x2816".to_string(), 1, us_gu));
        if !quiet {
            let gbs = bytes_gu / (us_gu * 1e3);
            println!("{:<36} {:>8.2} {:>9.1} {:>9.1} {:>8.1}%", "q40_decode_moe8_geglu_1408x2816", bytes_gu / 1e6, us_gu, gbs, gbs / 675.0 * 100.0);
        }

        let bytes_dn = 8.0 * Q40Mat::raw_mat_bytes(2816, 704) as f64;
        let us_dn = time_us(&mut gpu, 10, 50, |b| {
            b.linear_q40(&gw_dn, gact.into(), Some(gids.into()), gy.into(), 8, 8, 1).unwrap();
        });
        records.push(("q40_decode_moe8_down_2816x704".to_string(), 1, us_dn));
        if !quiet {
            let gbs = bytes_dn / (us_dn * 1e3);
            println!("{:<36} {:>8.2} {:>9.1} {:>9.1} {:>8.1}%", "q40_decode_moe8_down_2816x704", bytes_dn / 1e6, us_dn, gbs, gbs / 675.0 * 100.0);
        }

        // Also benchmark pinned PCIe H2D upload of 1 expert (3.35 MB)
        if !quiet {
            let mut packed_gu = pack_q40_32x64(&raw_gu[..Q40Mat::raw_mat_bytes(1408, 2816)], 1408, 2816, 1);
            let mut packed_dn = pack_q40_32x64(&raw_dn[..Q40Mat::raw_mat_bytes(2816, 704)], 2816, 704, 1);
            let p1 = gpu.pin_host_buf(packed_gu.as_mut_ptr(), packed_gu.len());
            let p2 = gpu.pin_host_buf(packed_dn.as_mut_ptr(), packed_dn.len());
            let exp_bytes = (packed_gu.len() + packed_dn.len()) as f64;
            let us_dma = time_us(&mut gpu, 5, 30, |b| {
                b.upload_q40_slot_pinned(&gw_gu, 0, &packed_gu, None, p1).unwrap();
                b.upload_q40_slot_pinned(&gw_dn, 0, &packed_dn, Some(1.0), p2).unwrap();
            });
            let pcie_gbs = exp_bytes / (us_dma * 1e3);
            println!("{:<36} {:>8.2} {:>9.1} {:>9.1}  (pinned={}/{})", "pcie_h2d_1expert_dma", exp_bytes / 1e6, us_dma, pcie_gbs, p1, p2);
            if p1 { gpu.unpin_host_buf(packed_gu.as_mut_ptr()); }
            if p2 { gpu.unpin_host_buf(packed_dn.as_mut_ptr()); }
        }

        gpu.free(gw_gu.buf).unwrap();
        gpu.free(gw_dn.buf).unwrap();
        gpu.free(gx).unwrap();
        gpu.free(gids).unwrap();
        gpu.free(gact).unwrap();
        gpu.free(gy).unwrap();
    }

    // 3. Multi-token batch (n_tok = 9 matching Reddit OP's --parallel 9, and n_tok = 64 prefill)
    for &(name, rows, cols, n_tok) in &[
        ("q40_batch_attn_q_4096x2816", 4096usize, 2816usize, 9usize),
        ("q40_batch_ffn_sh_4224x2816", 4224, 2816, 9),
        ("q40_batch_attn_q_4096x2816", 4096, 2816, 64),
    ] {
        let raw = rng.q40(rows, cols, 1);
        let bytes = raw.len() as f64;
        let x: Vec<f32> = (0..n_tok * cols).map(|_| rng.f32()).collect();
        let gx = gpu.alloc(n_tok * cols * 4).unwrap();
        let gy = gpu.alloc(n_tok * rows * 4).unwrap();
        gpu.upload(gx.into(), f32_bytes(&x)).unwrap();
        let gw = gpu.load_q40(&raw, rows, cols, 1, None).unwrap();
        let us = time_us(&mut gpu, 10, 50, |b| {
            b.linear_q40(&gw, gx.into(), None, gy.into(), n_tok, n_tok, 1).unwrap();
        });
        records.push((name.to_string(), n_tok, us));
        if !quiet {
            let gbs = bytes / (us * 1e3);
            println!("{:<36} {:>8.2} {:>9.1} {:>9.1} {:>8.1}%  (n_tok={})", name, bytes / 1e6, us, gbs, gbs / 675.0 * 100.0, n_tok);
        }
        gpu.free(gw.buf).unwrap();
        gpu.free(gx).unwrap();
        gpu.free(gy).unwrap();
    }

    // 4. Grouped multi-token MoE prefill (n_tok = 64, 512 pairs across 64 experts = 8 pairs/expert)
    {
        let (n_mat, n_tok, k, n_embd, nff) = (64usize, 64usize, 8usize, 2816usize, 704usize);
        let np = n_tok * k;
        let raw_gu = rng.q40(2 * nff, n_embd, n_mat);
        let raw_dn = rng.q40(n_embd, nff, n_mat);
        let scales = vec![1.0f32; n_mat];
        let x: Vec<f32> = (0..n_tok * n_embd).map(|_| rng.f32()).collect();
        let mut groups = Vec::new();
        let mut gu_xr = Vec::with_capacity(np);
        let mut gu_yr = Vec::with_capacity(np);
        let mut dn_xr = Vec::with_capacity(np);
        for e in 0..n_mat {
            let st = gu_xr.len() as u32;
            groups.extend_from_slice(&[e as u32, st, 8u32]);
            for j in 0..8 {
                let t = ((e + j * 7) % n_tok) as u32;
                let p = (e * 8 + j) as u32;
                gu_xr.push(t);
                gu_yr.push(p);
                dn_xr.push(p);
            }
        }
        let gx = gpu.alloc(x.len() * 4).unwrap();
        let gact = gpu.alloc(np * nff * 4).unwrap();
        let gy = gpu.alloc(np * n_embd * 4).unwrap();
        gpu.upload(gx.into(), f32_bytes(&x)).unwrap();
        let gw_gu = gpu.load_q40(&raw_gu, 2 * nff, n_embd, n_mat, None).unwrap();
        let gw_dn = gpu.load_q40(&raw_dn, n_embd, nff, n_mat, Some(&scales)).unwrap();

        let us_gu = time_us(&mut gpu, 5, 25, |b| {
            b.linear_q40_geglu_grouped(&gw_gu, gx.into(), n_tok, &groups, &gu_xr, &gu_yr, gact.into(), np).unwrap();
        });
        let us_dn = time_us(&mut gpu, 5, 25, |b| {
            b.linear_q40_grouped(&gw_dn, gact.into(), np, &groups, &dn_xr, &gu_yr, gy.into(), np).unwrap();
        });
        records.push(("q40_exp_batch_geglu_64x8".to_string(), n_tok, us_gu));
        records.push(("q40_exp_batch_down_64x8".to_string(), n_tok, us_dn));
        if !quiet {
            let b_gu = (n_mat * Q40Mat::raw_mat_bytes(2 * nff, n_embd)) as f64;
            let b_dn = (n_mat * Q40Mat::raw_mat_bytes(n_embd, nff)) as f64;
            println!("{:<36} {:>8.2} {:>9.1} {:>9.1} {:>8.1}%", "q40_exp_batch_geglu_64x8", b_gu / 1e6, us_gu, b_gu / (us_gu * 1e3), b_gu / (us_gu * 1e3) / 675.0 * 100.0);
            println!("{:<36} {:>8.2} {:>9.1} {:>9.1} {:>8.1}%", "q40_exp_batch_down_64x8", b_dn / 1e6, us_dn, b_dn / (us_dn * 1e3), b_dn / (us_dn * 1e3) / 675.0 * 100.0);
        }
        gpu.free(gw_gu.buf).unwrap();
        gpu.free(gw_dn.buf).unwrap();
        gpu.free(gx).unwrap();
        gpu.free(gact).unwrap();
        gpu.free(gy).unwrap();
    }

    if let Some(path) = json_path {
        let mut s = String::from("{\"kernels\": [\n");
        for (i, (name, nt, us)) in records.iter().enumerate() {
            let comma = if i + 1 < records.len() { "," } else { "" };
            s.push_str(&format!("  {{\"name\": \"{name}\", \"n_tok\": {nt}, \"us\": {us:.3}}}{comma}\n"));
        }
        s.push_str("]}\n");
        std::fs::write(&path, s).expect("write json");
    }
}
