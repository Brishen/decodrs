//! Correctness gate: every Gemma 4 26B A4B QAT custom PTX kernel (`q40_gemma.ptx`,
//! `gemma4_moe.ptx`, `gemma_fused.ptx`, `attn_g512.ptx`, `attn_mma512.ptx`)
//! matches `CpuBackend` on exact model shapes and awkward edge cases.

use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::gemma4::{Gemma4AttnPrep, Gemma4Combine, Gemma4Ops, Q40Mat};
use decodrs_gpu::host::{f32_bytes, f32_to_f16, u32_bytes};
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::{AttnArgs, Backend};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn f32(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
    fn q40_raw(&mut self, rows: usize, cols: usize, n_mat: usize) -> Vec<u8> {
        let n = Q40Mat::raw_mat_bytes(rows, cols) * n_mat;
        let mut out = vec![0u8; n];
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

fn rd_f32<B: Backend>(be: &mut B, buf: decodrs_gpu::Buf, n: usize) -> Vec<f32> {
    let mut b = vec![0u8; n * 4];
    be.download(buf.into(), &mut b).unwrap();
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
fn q40_dense_and_sk_and_batch_match_cpu() {
    let Some(mut gpu) = NvBackend::try_new() else { return };
    let mut cpu = CpuBackend::new();
    let mut rng = Rng(0x426B_A4B0);

    // Real Gemma 4 26B A4B shapes: skinny Split-K (1024x2816), wide (4096x2816),
    // non-128-multiple K (2816x704, 2816x2112), and batch n_tok=9 (--parallel 9!)
    for &(rows, cols, n_tok) in &[
        (1024, 2816, 1),  // attn_k full (32 tiles -> Split-K!)
        (2048, 2816, 1),  // attn_k/v SWA (64 tiles -> Split-K!)
        (2816, 704, 1),   // ffn_down_exps single (cols=704 = 11*64!)
        (2816, 2112, 1),  // ffn_down shared (cols=2112 = 33*64!)
        (4096, 2816, 1),  // attn_q SWA
        (8192, 2816, 1),  // attn_q full
        (2816, 2112, 9),  // --parallel 9 batch!
        (1408, 2816, 17), // awkward batch (2 full 8-tok tiles + 1)
    ] {
        let raw = rng.q40_raw(rows, cols, 1);
        let x: Vec<f32> = (0..n_tok * cols).map(|_| rng.f32()).collect();

        let cw = cpu.load_q40(&raw, rows, cols, 1, None).unwrap();
        let cx = cpu.alloc(x.len() * 4).unwrap();
        let cy = cpu.alloc(n_tok * rows * 4).unwrap();
        cpu.upload(cx.into(), f32_bytes(&x)).unwrap();
        cpu.linear_q40(&cw, cx.into(), None, cy.into(), n_tok, n_tok, 1).unwrap();
        let cref = rd_f32(&mut cpu, cy, n_tok * rows);

        let gw = gpu.load_q40(&raw, rows, cols, 1, None).unwrap();
        let gx = gpu.alloc(x.len() * 4).unwrap();
        let gy = gpu.alloc(n_tok * rows * 4).unwrap();
        gpu.upload(gx.into(), f32_bytes(&x)).unwrap();
        gpu.linear_q40(&gw, gx.into(), None, gy.into(), n_tok, n_tok, 1).unwrap();
        let gout = rd_f32(&mut gpu, gy, n_tok * rows);

        let d = max_diff(&cref, &gout);
        assert!(d < 1e-4, "shape ({rows}x{cols}, n_tok={n_tok}) max_diff={d}");
    }
}

#[test]
fn q40_geglu_and_experts_and_embed_match_cpu() {
    let Some(mut gpu) = NvBackend::try_new() else { return };
    let mut cpu = CpuBackend::new();
    let mut rng = Rng(0x6E61_0401);

    // Expert gate_up (nff=704, rows=1408, cols=2816, 16 experts, k=8) + down (2816x704 with scales)
    let (n_mat, k, n_tok) = (16usize, 8usize, 2usize);
    let np = n_tok * k;
    let raw_gu = rng.q40_raw(1408, 2816, n_mat);
    let raw_dn = rng.q40_raw(2816, 704, n_mat);
    let scales: Vec<f32> = (0..n_mat).map(|i| 0.5 + 0.1 * i as f32).collect();
    let x: Vec<f32> = (0..n_tok * 2816).map(|_| rng.f32()).collect();
    let ids: Vec<u32> = (0..np).map(|i| ((i * 5 + 3) % n_mat) as u32).collect();

    // CPU
    let cw_gu = cpu.load_q40(&raw_gu, 1408, 2816, n_mat, None).unwrap();
    let cw_dn = cpu.load_q40(&raw_dn, 2816, 704, n_mat, Some(&scales)).unwrap();
    let cx = cpu.alloc(x.len() * 4).unwrap();
    let cids = cpu.alloc(ids.len() * 4).unwrap();
    let cact = cpu.alloc(np * 704 * 4).unwrap();
    let cy = cpu.alloc(np * 2816 * 4).unwrap();
    cpu.upload(cx.into(), f32_bytes(&x)).unwrap();
    cpu.upload(cids.into(), u32_bytes(&ids)).unwrap();
    cpu.linear_q40_geglu(&cw_gu, cx.into(), Some(cids.into()), cact.into(), n_tok, np, k).unwrap();
    cpu.linear_q40(&cw_dn, cact.into(), Some(cids.into()), cy.into(), np, np, 1).unwrap();
    let cref_act = rd_f32(&mut cpu, cact, np * 704);
    let cref_y = rd_f32(&mut cpu, cy, np * 2816);

    // GPU
    let gw_gu = gpu.load_q40(&raw_gu, 1408, 2816, n_mat, None).unwrap();
    let gw_dn = gpu.load_q40(&raw_dn, 2816, 704, n_mat, Some(&scales)).unwrap();
    let gx = gpu.alloc(x.len() * 4).unwrap();
    let gids = gpu.alloc(ids.len() * 4).unwrap();
    let gact = gpu.alloc(np * 704 * 4).unwrap();
    let gy = gpu.alloc(np * 2816 * 4).unwrap();
    gpu.upload(gx.into(), f32_bytes(&x)).unwrap();
    gpu.upload(gids.into(), u32_bytes(&ids)).unwrap();
    gpu.linear_q40_geglu(&gw_gu, gx.into(), Some(gids.into()), gact.into(), n_tok, np, k).unwrap();
    gpu.linear_q40(&gw_dn, gact.into(), Some(gids.into()), gy.into(), np, np, 1).unwrap();
    let gout_act = rd_f32(&mut gpu, gact, np * 704);
    let gout_y = rd_f32(&mut gpu, gy, np * 2816);

    assert!(max_diff(&cref_act, &gout_act) < 1e-4, "geglu diff={}", max_diff(&cref_act, &gout_act));
    assert!(max_diff(&cref_y, &gout_y) < 3e-4, "down_exps diff={}", max_diff(&cref_y, &gout_y));

    // Embedding lookup from Q40Mat
    let tok_ids = [0u32, 31, 32, 127, 255];
    let raw_emb = rng.q40_raw(256, 2816, 1);
    let scale = (2816.0f32).sqrt();
    let ce = cpu.load_q40(&raw_emb, 256, 2816, 1, None).unwrap();
    let ct = cpu.alloc(tok_ids.len() * 4).unwrap();
    let ceo = cpu.alloc(tok_ids.len() * 2816 * 4).unwrap();
    cpu.upload(ct.into(), u32_bytes(&tok_ids)).unwrap();
    cpu.embed_q40(&ce, ct.into(), ceo.into(), tok_ids.len(), scale).unwrap();
    let ge = gpu.load_q40(&raw_emb, 256, 2816, 1, None).unwrap();
    let gt = gpu.alloc(tok_ids.len() * 4).unwrap();
    let geo = gpu.alloc(tok_ids.len() * 2816 * 4).unwrap();
    gpu.upload(gt.into(), u32_bytes(&tok_ids)).unwrap();
    gpu.embed_q40(&ge, gt.into(), geo.into(), tok_ids.len(), scale).unwrap();
    let de = max_diff(&rd_f32(&mut cpu, ceo, tok_ids.len() * 2816), &rd_f32(&mut gpu, geo, tok_ids.len() * 2816));
    assert!(de < 1e-6, "embed_q40 diff={de}");
}

#[test]
fn gemma4_moe_glue_and_attention_match_cpu() {
    let Some(mut gpu) = NvBackend::try_new() else { return };
    let mut cpu = CpuBackend::new();
    let mut rng = Rng(0xA4B0_BEEF);
    let (n_tok, dim, n_exp, k, eps) = (3usize, 2816usize, 128usize, 8usize, 1e-6f32);

    // 1. Router
    let x: Vec<f32> = (0..n_tok * dim).map(|_| rng.f32()).collect();
    let gs: Vec<f32> = (0..dim).map(|_| rng.f32()).collect();
    let gw: Vec<f32> = (0..n_exp * dim).map(|_| rng.f32() * 0.1).collect();
    let cx = cpu.alloc(x.len() * 4).unwrap();
    let cgs = cpu.alloc(gs.len() * 4).unwrap();
    let cgw = cpu.alloc(gw.len() * 4).unwrap();
    let cids = cpu.alloc(n_tok * k * 4).unwrap();
    let cwts = cpu.alloc(n_tok * k * 4).unwrap();
    cpu.upload(cx.into(), f32_bytes(&x)).unwrap();
    cpu.upload(cgs.into(), f32_bytes(&gs)).unwrap();
    cpu.upload(cgw.into(), f32_bytes(&gw)).unwrap();
    cpu.g4_router(cx.into(), cgs.into(), cgw.into(), cids.into(), cwts.into(), n_tok, dim, n_exp, k, eps).unwrap();

    let gx = gpu.alloc(x.len() * 4).unwrap();
    let ggs = gpu.alloc(gs.len() * 4).unwrap();
    let ggw = gpu.alloc(gw.len() * 4).unwrap();
    let gids = gpu.alloc(n_tok * k * 4).unwrap();
    let gwts = gpu.alloc(n_tok * k * 4).unwrap();
    gpu.upload(gx.into(), f32_bytes(&x)).unwrap();
    gpu.upload(ggs.into(), f32_bytes(&gs)).unwrap();
    gpu.upload(ggw.into(), f32_bytes(&gw)).unwrap();
    gpu.g4_router(gx.into(), ggs.into(), ggw.into(), gids.into(), gwts.into(), n_tok, dim, n_exp, k, eps).unwrap();

    let mut cid_b = vec![0u8; n_tok * k * 4];
    let mut gid_b = vec![0u8; n_tok * k * 4];
    cpu.download(cids.into(), &mut cid_b).unwrap();
    gpu.download(gids.into(), &mut gid_b).unwrap();
    assert_eq!(cid_b, gid_b, "router top-8 ids mismatch");
    let dw = max_diff(&rd_f32(&mut cpu, cwts, n_tok * k), &rd_f32(&mut gpu, gwts, n_tok * k));
    assert!(dw < 1e-5, "router weights diff={dw}");

    // 2. Post-attn dual norm + MoE combine (with k_gpu=5 + y_cpu hybrid partial!)
    let o: Vec<f32> = (0..n_tok * dim).map(|_| rng.f32()).collect();
    let pw: Vec<f32> = (0..dim).map(|_| 1.0 + 0.1 * rng.f32()).collect();
    let w1: Vec<f32> = (0..dim).map(|_| 1.0 + 0.1 * rng.f32()).collect();
    let w2: Vec<f32> = (0..dim).map(|_| 1.0 + 0.1 * rng.f32()).collect();
    let co = cpu.alloc(o.len() * 4).unwrap();
    let cpw = cpu.alloc(dim * 4).unwrap();
    let cw1 = cpu.alloc(dim * 4).unwrap();
    let cw2 = cpu.alloc(dim * 4).unwrap();
    let csh = cpu.alloc(n_tok * dim * 4).unwrap();
    let cmoe = cpu.alloc(n_tok * dim * 4).unwrap();
    cpu.upload(co.into(), f32_bytes(&o)).unwrap();
    cpu.upload(cpw.into(), f32_bytes(&pw)).unwrap();
    cpu.upload(cw1.into(), f32_bytes(&w1)).unwrap();
    cpu.upload(cw2.into(), f32_bytes(&w2)).unwrap();
    cpu.g4_post_attn_dual_norm(co.into(), cx.into(), cpw.into(), cw1.into(), cw2.into(), csh.into(), cmoe.into(), n_tok, dim, eps).unwrap();

    let go = gpu.alloc(o.len() * 4).unwrap();
    let gpw = gpu.alloc(dim * 4).unwrap();
    let gw1 = gpu.alloc(dim * 4).unwrap();
    let gw2 = gpu.alloc(dim * 4).unwrap();
    let gsh = gpu.alloc(n_tok * dim * 4).unwrap();
    let gmoe = gpu.alloc(n_tok * dim * 4).unwrap();
    gpu.upload(go.into(), f32_bytes(&o)).unwrap();
    gpu.upload(gpw.into(), f32_bytes(&pw)).unwrap();
    gpu.upload(gw1.into(), f32_bytes(&w1)).unwrap();
    gpu.upload(gw2.into(), f32_bytes(&w2)).unwrap();
    gpu.g4_post_attn_dual_norm(go.into(), gx.into(), gpw.into(), gw1.into(), gw2.into(), gsh.into(), gmoe.into(), n_tok, dim, eps).unwrap();

    assert!(max_diff(&rd_f32(&mut cpu, cx, n_tok * dim), &rd_f32(&mut gpu, gx, n_tok * dim)) < 1e-5);
    assert!(max_diff(&rd_f32(&mut cpu, csh, n_tok * dim), &rd_f32(&mut gpu, gsh, n_tok * dim)) < 1e-5);
    assert!(max_diff(&rd_f32(&mut cpu, cmoe, n_tok * dim), &rd_f32(&mut gpu, gmoe, n_tok * dim)) < 1e-5);

    // Combine with k_gpu = 5 + y_cpu
    let k_gpu = 5usize;
    let ymoe_v: Vec<f32> = (0..n_tok * k_gpu * dim).map(|_| rng.f32()).collect();
    let ycpu_v: Vec<f32> = (0..n_tok * dim).map(|_| rng.f32()).collect();
    let w_sub: Vec<f32> = (0..n_tok * k_gpu).map(|_| rng.f32().abs()).collect();
    let cym = cpu.alloc(ymoe_v.len() * 4).unwrap();
    let cyc = cpu.alloc(ycpu_v.len() * 4).unwrap();
    let cws = cpu.alloc(w_sub.len() * 4).unwrap();
    let chn = cpu.alloc(n_tok * dim * 4).unwrap();
    cpu.upload(cym.into(), f32_bytes(&ymoe_v)).unwrap();
    cpu.upload(cyc.into(), f32_bytes(&ycpu_v)).unwrap();
    cpu.upload(cws.into(), f32_bytes(&w_sub)).unwrap();
    cpu.g4_moe_combine(&Gemma4Combine {
        x: cx.into(), y_sh: csh.into(), y_moe: cym.into(), y_cpu: Some(cyc.into()),
        weights: cws.into(), post_ffw_norm_1: cpw.into(), post_ffw_norm_2: cw1.into(),
        post_ffw_norm: cw2.into(), next_norm: Some((cpw.into(), chn.into())),
        n_tok, dim, k_gpu, layer_scale: 0.75, eps,
    }).unwrap();

    let gym = gpu.alloc(ymoe_v.len() * 4).unwrap();
    let gyc = gpu.alloc(ycpu_v.len() * 4).unwrap();
    let gws = gpu.alloc(w_sub.len() * 4).unwrap();
    let ghn = gpu.alloc(n_tok * dim * 4).unwrap();
    gpu.upload(gym.into(), f32_bytes(&ymoe_v)).unwrap();
    gpu.upload(gyc.into(), f32_bytes(&ycpu_v)).unwrap();
    gpu.upload(gws.into(), f32_bytes(&w_sub)).unwrap();
    gpu.g4_moe_combine(&Gemma4Combine {
        x: gx.into(), y_sh: gsh.into(), y_moe: gym.into(), y_cpu: Some(gyc.into()),
        weights: gws.into(), post_ffw_norm_1: gpw.into(), post_ffw_norm_2: gw1.into(),
        post_ffw_norm: gw2.into(), next_norm: Some((gpw.into(), ghn.into())),
        n_tok, dim, k_gpu, layer_scale: 0.75, eps,
    }).unwrap();

    assert!(max_diff(&rd_f32(&mut cpu, cx, n_tok * dim), &rd_f32(&mut gpu, gx, n_tok * dim)) < 1e-5);
    assert!(max_diff(&rd_f32(&mut cpu, chn, n_tok * dim), &rd_f32(&mut gpu, ghn, n_tok * dim)) < 1e-5);

    // 3. Softcap
    cpu.g4_softcap(cx.into(), n_tok * dim, 30.0).unwrap();
    gpu.g4_softcap(gx.into(), n_tok * dim, 30.0).unwrap();
    assert!(max_diff(&rd_f32(&mut cpu, cx, n_tok * dim), &rd_f32(&mut gpu, gx, n_tok * dim)) < 1e-4);

    // 4. Full-layer 512-dim attention (16 query heads, 2 KV heads, v_from_k=true)
    let (nh, nkv, hd, n_kv) = (16usize, 2usize, 512usize, 32usize);
    let qv: Vec<f32> = (0..n_kv * nh * hd).map(|_| rng.f32() * 0.2).collect();
    let kv: Vec<f32> = (0..n_kv * nkv * hd).map(|_| rng.f32() * 0.2).collect();
    let qnw: Vec<f32> = (0..hd).map(|_| 1.0 + 0.1 * rng.f32()).collect();
    let knw: Vec<f32> = (0..hd).map(|_| 1.0 + 0.1 * rng.f32()).collect();
    let cs: Vec<f32> = (0..n_kv * hd).map(|i| if i % 2 == 0 { 0.8 } else { 0.6 }).collect();

    let cq = cpu.alloc(qv.len() * 4).unwrap();
    let ck = cpu.alloc(kv.len() * 4).unwrap();
    let cqn = cpu.alloc(hd * 4).unwrap();
    let ckn = cpu.alloc(hd * 4).unwrap();
    let ccs = cpu.alloc(cs.len() * 4).unwrap();
    let ckc = cpu.alloc(n_kv * nkv * hd * 2).unwrap();
    let cvc = cpu.alloc(n_kv * nkv * hd * 2).unwrap();
    let cao = cpu.alloc(qv.len() * 4).unwrap();
    cpu.upload(cq.into(), f32_bytes(&qv)).unwrap();
    cpu.upload(ck.into(), f32_bytes(&kv)).unwrap();
    cpu.upload(cqn.into(), f32_bytes(&qnw)).unwrap();
    cpu.upload(ckn.into(), f32_bytes(&knw)).unwrap();
    cpu.upload(ccs.into(), f32_bytes(&cs)).unwrap();
    cpu.g4_attn_prep(&Gemma4AttnPrep {
        q: cq.into(), k: ck.into(), v: ck.into(), v_from_k: true,
        q_norm: cqn.into(), k_norm: ckn.into(), cs: ccs.into(),
        k_dst: ckc.into(), v_dst: cvc.into(),
        n_tok: n_kv, n_head: nh, n_head_kv: nkv, hd, n_rot: hd, eps,
    }).unwrap();
    cpu.g4_attention(&AttnArgs { q: cq.into(), k_cache: ckc.into(), v_cache: cvc.into(), out: cao.into(), n_tok: n_kv, n_kv, n_head: nh, n_head_kv: nkv, hd, scale: 1.0 }, 0).unwrap();

    let gq = gpu.alloc(qv.len() * 4).unwrap();
    let gk = gpu.alloc(kv.len() * 4).unwrap();
    let gqn = gpu.alloc(hd * 4).unwrap();
    let gkn = gpu.alloc(hd * 4).unwrap();
    let gcs = gpu.alloc(cs.len() * 4).unwrap();
    let gkc = gpu.alloc(n_kv * nkv * hd * 2).unwrap();
    let gvc = gpu.alloc(n_kv * nkv * hd * 2).unwrap();
    let gao = gpu.alloc(qv.len() * 4).unwrap();
    gpu.upload(gq.into(), f32_bytes(&qv)).unwrap();
    gpu.upload(gk.into(), f32_bytes(&kv)).unwrap();
    gpu.upload(gqn.into(), f32_bytes(&qnw)).unwrap();
    gpu.upload(gkn.into(), f32_bytes(&knw)).unwrap();
    gpu.upload(gcs.into(), f32_bytes(&cs)).unwrap();
    gpu.g4_attn_prep(&Gemma4AttnPrep {
        q: gq.into(), k: gk.into(), v: gk.into(), v_from_k: true,
        q_norm: gqn.into(), k_norm: gkn.into(), cs: gcs.into(),
        k_dst: gkc.into(), v_dst: gvc.into(),
        n_tok: n_kv, n_head: nh, n_head_kv: nkv, hd, n_rot: hd, eps,
    }).unwrap();
    gpu.g4_attention(&AttnArgs { q: gq.into(), k_cache: gkc.into(), v_cache: gvc.into(), out: gao.into(), n_tok: n_kv, n_kv, n_head: nh, n_head_kv: nkv, hd, scale: 1.0 }, 0).unwrap();

    let da = max_diff(&rd_f32(&mut cpu, cao, qv.len()), &rd_f32(&mut gpu, gao, qv.len()));
    assert!(da < 2e-2, "512-dim mma attention diff={da}");

    let cao1 = cpu.alloc(nh * hd * 4).unwrap();
    let gao1 = gpu.alloc(nh * hd * 4).unwrap();
    cpu.g4_attention(&AttnArgs { q: cq.at_f32((n_kv - 1) * nh * hd), k_cache: ckc.into(), v_cache: cvc.into(), out: cao1.into(), n_tok: 1, n_kv, n_head: nh, n_head_kv: nkv, hd, scale: 1.0 }, 0).unwrap();
    gpu.g4_attention(&AttnArgs { q: gq.at_f32((n_kv - 1) * nh * hd), k_cache: gkc.into(), v_cache: gvc.into(), out: gao1.into(), n_tok: 1, n_kv, n_head: nh, n_head_kv: nkv, hd, scale: 1.0 }, 0).unwrap();
    let da1 = max_diff(&rd_f32(&mut cpu, cao1, nh * hd), &rd_f32(&mut gpu, gao1, nh * hd));
    assert!(da1 < 1e-3, "512-dim decode attention_g512 diff={da1}");
}

#[test]
fn q40_grouped_experts_match_cpu() {
    let Some(mut gpu) = NvBackend::try_new() else { return };
    let mut cpu = CpuBackend::new();
    let mut rng = Rng(0x55AA_1234);

    let (n_mat, n_tok, k, n_embd, nff) = (16usize, 13usize, 4usize, 256usize, 128usize);
    let np = n_tok * k;
    let raw_gu = rng.q40_raw(2 * nff, n_embd, n_mat);
    let raw_dn = rng.q40_raw(n_embd, nff, n_mat);
    let scales: Vec<f32> = (0..n_mat).map(|i| 0.5 + 0.05 * i as f32).collect();
    let x: Vec<f32> = (0..n_tok * n_embd).map(|_| rng.f32()).collect();
    let ids: Vec<u32> = (0..np).map(|i| ((i * 7 + 3) % n_mat) as u32).collect();

    let mut by_exp: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_mat];
    for t in 0..n_tok {
        for j in 0..k {
            let p = t * k + j;
            let e = ids[p] as usize;
            by_exp[e].push((t as u32, p as u32));
        }
    }
    let mut groups = Vec::new();
    let mut gu_xr = Vec::with_capacity(np);
    let mut gu_yr = Vec::with_capacity(np);
    let mut dn_xr = Vec::with_capacity(np);
    for (e, pairs) in by_exp.iter().enumerate() {
        for chunk in pairs.chunks(8) {
            let st = gu_xr.len() as u32;
            groups.extend_from_slice(&[e as u32, st, chunk.len() as u32]);
            for &(t, p) in chunk {
                gu_xr.push(t);
                gu_yr.push(p);
                dn_xr.push(p);
            }
        }
    }

    let cx = cpu.alloc(x.len() * 4).unwrap();
    let cact = cpu.alloc(np * nff * 4).unwrap();
    let cy = cpu.alloc(np * n_embd * 4).unwrap();
    cpu.upload(cx.into(), f32_bytes(&x)).unwrap();
    let cw_gu = cpu.load_q40(&raw_gu, 2 * nff, n_embd, n_mat, None).unwrap();
    let cw_dn = cpu.load_q40(&raw_dn, n_embd, nff, n_mat, Some(&scales)).unwrap();
    cpu.linear_q40_geglu_grouped(&cw_gu, cx.into(), n_tok, &groups, &gu_xr, &gu_yr, cact.into(), np).unwrap();
    cpu.linear_q40_grouped(&cw_dn, cact.into(), np, &groups, &dn_xr, &gu_yr, cy.into(), np).unwrap();

    let gx = gpu.alloc(x.len() * 4).unwrap();
    let gact = gpu.alloc(np * nff * 4).unwrap();
    let gy = gpu.alloc(np * n_embd * 4).unwrap();
    gpu.upload(gx.into(), f32_bytes(&x)).unwrap();
    let gw_gu = gpu.load_q40(&raw_gu, 2 * nff, n_embd, n_mat, None).unwrap();
    let gw_dn = gpu.load_q40(&raw_dn, n_embd, nff, n_mat, Some(&scales)).unwrap();
    gpu.linear_q40_geglu_grouped(&gw_gu, gx.into(), n_tok, &groups, &gu_xr, &gu_yr, gact.into(), np).unwrap();
    gpu.linear_q40_grouped(&gw_dn, gact.into(), np, &groups, &dn_xr, &gu_yr, gy.into(), np).unwrap();

    let d_act = max_diff(&rd_f32(&mut cpu, cact, np * nff), &rd_f32(&mut gpu, gact, np * nff));
    let d_y = max_diff(&rd_f32(&mut cpu, cy, np * n_embd), &rd_f32(&mut gpu, gy, np * n_embd));
    assert!(d_act < 1e-4, "grouped geglu mismatch {d_act}");
    assert!(d_y < 3e-4, "grouped down mismatch {d_y}");
}
