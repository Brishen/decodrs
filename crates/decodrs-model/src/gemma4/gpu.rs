//! GPU + Hybrid CPU/GPU + Paged-Experts forward pass for Gemma 4 26B A4B QAT.
//!
//! Supports four memory-placement strategies selectable via [`Gemma4Placement`]
//! or `DECODRS_GEMMA4_MODE`:
//! - `resident`: all 30 MoE layers on GPU (16 GB+ cards, e.g. RTX 5060 Ti 16 GB)
//! - `ncmoe=N[:early|:late|:interleaved]`: layer-wise MoE offload to AVX2+FMA
//!   CPU (overlapped in parallel with GPU shared MLP)
//! - `paged=S`: host-backed LRU paged experts (`S` GPU slots/layer over PCIe DMA)
//! - `hybrid=S`: per-layer hot-expert GPU cache (`S` slots/layer, or per-layer
//!   globally-optimal slot counts from `DECODRS_GEMMA4_HOT_PROFILE`) with
//!   VRAM-miss experts executed directly on AVX2+FMA CPU **in parallel** with
//!   GPU shared MLP + GPU hit experts (zero PCIe weight transfer!).

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use decodrs_api::{Forward, Logits, SnapshotId};
use decodrs_gguf::{ggml_type, quant, GgufFile};
use decodrs_gpu::gemma4::{pack_q40_32x64, pack_q40_32x64_one, Gemma4AttnPrep, Gemma4Combine, Gemma4Ops, Q40Mat};
use decodrs_gpu::host::{f32_bytes, u32_bytes};
use decodrs_gpu::{AttnArgs, Buf, NormKind};

use super::cpu::rope_cs;
use super::cpu_moe::CpuMoeLayer;
use super::hparams::Gemma4Hparams;
use crate::hparams::ModelError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NcMoePolicy {
    Early,
    Late,
    Interleaved,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Gemma4Placement {
    /// All 30 layers' MoE experts resident in VRAM (needs ~15.5 GB VRAM).
    Resident,
    /// Layer-wise MoE offload: `n_cpu_layers` layers run MoE on AVX2+FMA CPU.
    NcMoe { n_cpu_layers: usize, policy: NcMoePolicy },
    /// Host-backed LRU paged experts over PCIe DMA: `slots` GPU slots/layer.
    Paged { slots: usize },
    /// Entropy-weighted per-layer LRU paged experts over PCIe DMA.
    PagedOpt { per_layer_slots: Vec<usize> },
    /// Hot-expert GPU cache + parallel AVX2+FMA CPU miss execution (zero PCIe
    /// weight transfers). `per_layer_experts[il]` lists the exact expert IDs
    /// pinned in GPU VRAM for layer `il` (0..=128).
    Hybrid { per_layer_experts: Vec<Vec<usize>> },
    /// Dynamic 2-hit LRU GPU cache + parallel AVX2+F16C CPU miss execution:
    /// hits run on GPU, 1st-seen misses run on CPU in parallel (0 PCIe weight
    /// traffic), 2nd-seen hot misses promote into VRAM via zero-copy pinned DMA!
    DynHybrid { slots: usize },
}

impl Gemma4Placement {
    /// Parse `DECODRS_GEMMA4_MODE` (or pick a sensible default for free VRAM).
    /// Formats:
    /// - `resident`
    /// - `ncmoe=15` / `ncmoe=15:late` / `ncmoe=15:early` / `ncmoe=15:interleaved`
    /// - `paged=60`
    /// - `hybrid=60` (uniform first-S or hot-profiled S experts/layer)
    /// - `hybrid_budget=1800` (globally optimal top-1800 experts from `DECODRS_GEMMA4_HOT_PROFILE`)
    pub fn from_env(hp: &Gemma4Hparams, free_vram_mb: usize) -> Self {
        let profile = load_hot_profile(hp);
        if let Ok(mode) = std::env::var("DECODRS_GEMMA4_MODE") {
            let m = mode.trim();
            if m == "resident" {
                return Self::Resident;
            }
            if let Some(rest) = m.strip_prefix("ncmoe=") {
                let mut parts = rest.split(':');
                let n = parts.next().and_then(|s| s.parse::<usize>().ok()).unwrap_or(15).min(hp.n_layer);
                let policy = match parts.next() {
                    Some("late") => NcMoePolicy::Late,
                    Some("interleaved") => NcMoePolicy::Interleaved,
                    _ => NcMoePolicy::Early,
                };
                return Self::NcMoe { n_cpu_layers: n, policy };
            }
            if let Some(rest) = m.strip_prefix("paged=") {
                let s = rest.parse::<usize>().unwrap_or(56).clamp(hp.n_expert_used, hp.n_expert);
                return Self::Paged { slots: s };
            }
            if let Some(rest) = m.strip_prefix("paged_opt=") {
                let avg = rest.parse::<usize>().unwrap_or(74).clamp(hp.n_expert_used, hp.n_expert);
                let per_layer_slots = build_entropy_paged_slots(hp, avg * hp.n_layer, profile.as_deref());
                return Self::PagedOpt { per_layer_slots };
            }
            if let Some(rest) = m.strip_prefix("paged_opt_total=") {
                let total = rest.parse::<usize>().unwrap_or(2220).clamp(hp.n_layer * hp.n_expert_used, hp.n_layer * hp.n_expert);
                let per_layer_slots = build_entropy_paged_slots(hp, total, profile.as_deref());
                return Self::PagedOpt { per_layer_slots };
            }
            if let Some(rest) = m.strip_prefix("hybrid=") {
                let s = rest.parse::<usize>().unwrap_or(56).min(hp.n_expert);
                let per_layer_experts = build_uniform_hot(hp, s, profile.as_deref());
                return Self::Hybrid { per_layer_experts };
            }
            if let Some(rest) = m.strip_prefix("hybrid_budget=") {
                let budget = rest.parse::<usize>().unwrap_or(1800).min(hp.n_layer * hp.n_expert);
                let per_layer_experts = build_global_knapsack(hp, budget, profile.as_deref());
                return Self::Hybrid { per_layer_experts };
            }
            if let Some(rest) = m.strip_prefix("dyn_hybrid=") {
                let s = rest.parse::<usize>().unwrap_or(72).clamp(hp.n_expert_used, hp.n_expert);
                return Self::DynHybrid { slots: s };
            }
        }
        // Auto-select based on free VRAM (MB)
        if free_vram_mb >= 15_500 {
            Self::Resident
        } else {
            // Reserve ~2.1 GiB for dense weights (1.39 GiB) + compacted SWA KV + scratch + headroom
            let exp_mb_avail = free_vram_mb.saturating_sub(2100);
            let slots_total = (((exp_mb_avail as f64) / 3.35) as usize)
                .clamp(hp.n_layer * hp.n_expert_used, hp.n_layer * hp.n_expert);
            let per_layer_slots = build_entropy_paged_slots(hp, slots_total, profile.as_deref());
            Self::PagedOpt { per_layer_slots }
        }
    }
}

/// Calibrated Gemma 4 26B A4B per-layer slot weights (derived from 276K routing
/// events across reasoning, code, prose, and technical prompts).
const GEMMA4_26B_ENTROPY_SLOTS_2220: [usize; 30] = [
    82, 103, 78, 72, 60, 73, 65, 83, 79, 80,
    64, 69, 73, 74, 72, 83, 67, 71, 68, 72,
    76, 65, 73, 71, 78, 69, 71, 74, 74, 81,
];

fn build_entropy_paged_slots(hp: &Gemma4Hparams, total_slots: usize, profile: Option<&[Vec<u64>]>) -> Vec<usize> {
    let total = total_slots.clamp(hp.n_layer * hp.n_expert_used, hp.n_layer * hp.n_expert);
    if let Some(prof) = profile {
        let mut items: Vec<(f64, usize)> = Vec::with_capacity(hp.n_layer * hp.n_expert);
        for (il, counts) in prof.iter().enumerate() {
            let sum: u64 = counts.iter().sum::<u64>().max(1);
            let mut sorted = counts.clone();
            sorted.sort_unstable_by(|a, b| b.cmp(a));
            for &c in sorted.iter().skip(hp.n_expert_used) {
                items.push((c as f64 / sum as f64, il));
            }
        }
        items.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut slots = vec![hp.n_expert_used; hp.n_layer];
        for &(_, il) in items.iter().take(total - hp.n_layer * hp.n_expert_used) {
            slots[il] += 1;
        }
        return slots;
    }
    if hp.n_layer == 30 {
        let base_sum: usize = GEMMA4_26B_ENTROPY_SLOTS_2220.iter().sum();
        let mut slots: Vec<usize> = GEMMA4_26B_ENTROPY_SLOTS_2220
            .iter()
            .map(|&w| ((w * total + base_sum / 2) / base_sum).clamp(hp.n_expert_used, hp.n_expert))
            .collect();
        let mut cur: usize = slots.iter().sum();
        while cur > total {
            if let Some((i, _)) = slots.iter().enumerate().filter(|&(_, &v)| v > hp.n_expert_used).max_by_key(|&(_, &v)| v) {
                slots[i] -= 1;
                cur -= 1;
            } else {
                break;
            }
        }
        while cur < total {
            if let Some((i, _)) = slots.iter().enumerate().filter(|&(_, &v)| v < hp.n_expert).min_by_key(|&(_, &v)| v) {
                slots[i] += 1;
                cur += 1;
            } else {
                break;
            }
        }
        return slots;
    }
    vec![(total / hp.n_layer).clamp(hp.n_expert_used, hp.n_expert); hp.n_layer]
}

/// Load optional routing frequency matrix `[n_layer][n_expert]` from JSON (`DECODRS_GEMMA4_HOT_PROFILE`).
fn load_hot_profile(hp: &Gemma4Hparams) -> Option<Vec<Vec<u64>>> {
    let path = std::env::var("DECODRS_GEMMA4_HOT_PROFILE").ok()?;
    let txt = std::fs::read_to_string(&path).ok()?;
    // Simple parser for JSON array of arrays of integers `[[c0, c1, ...], ...]`
    let mut rows: Vec<Vec<u64>> = Vec::new();
    let mut cur: Vec<u64> = Vec::new();
    let mut in_row = false;
    let mut num = String::new();
    for ch in txt.chars() {
        if ch.is_ascii_digit() {
            num.push(ch);
        } else {
            if !num.is_empty() {
                if let Ok(v) = num.parse::<u64>() {
                    cur.push(v);
                }
                num.clear();
            }
            if ch == '[' {
                if in_row {
                    cur.clear();
                } else {
                    in_row = true;
                }
            } else if ch == ']' {
                if !cur.is_empty() {
                    rows.push(std::mem::take(&mut cur));
                }
            }
        }
    }
    if rows.len() == hp.n_layer && rows.iter().all(|r| r.len() == hp.n_expert) {
        Some(rows)
    } else {
        eprintln!("gemma4: ignoring hot profile {path} (shape mismatch)");
        None
    }
}

fn build_uniform_hot(hp: &Gemma4Hparams, slots: usize, profile: Option<&[Vec<u64>]>) -> Vec<Vec<usize>> {
    (0..hp.n_layer)
        .map(|il| {
            let mut ids: Vec<usize> = (0..hp.n_expert).collect();
            if let Some(prof) = profile {
                ids.sort_by(|&a, &b| prof[il][b].cmp(&prof[il][a]).then(a.cmp(&b)));
            }
            ids.truncate(slots);
            ids
        })
        .collect()
}

/// Globally optimal knapsack allocation of `total_slots` expert slots across all
/// `n_layer * n_expert` equal-size experts (since every expert is 3.345 MB, taking
/// the globally highest-frequency `(layer, expert)` pairs provably maximizes total
/// GPU hit rate across all 30 layers!).
fn build_global_knapsack(hp: &Gemma4Hparams, total_slots: usize, profile: Option<&[Vec<u64>]>) -> Vec<Vec<usize>> {
    let Some(prof) = profile else {
        return build_uniform_hot(hp, total_slots / hp.n_layer, None);
    };
    let mut all: Vec<(u64, usize, usize)> = Vec::with_capacity(hp.n_layer * hp.n_expert);
    for (il, counts) in prof.iter().enumerate() {
        for (e, &c) in counts.iter().enumerate() {
            all.push((c, il, e));
        }
    }
    all.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let mut per_layer = vec![Vec::new(); hp.n_layer];
    for &(_, il, e) in all.iter().take(total_slots) {
        per_layer[il].push(e);
    }
    per_layer
}

fn dev_err(e: decodrs_gpu::Error) -> String {
    format!("gpu error: {e}")
}

fn load_f32_vec(g: &GgufFile, name: &str, len: usize) -> Result<Vec<f32>, ModelError> {
    let t = g.tensor(name).ok_or_else(|| ModelError::MissingTensor(name.into()))?;
    let bytes = g.tensor_bytes(t);
    let out: Vec<f32> = match t.ggml_type {
        ggml_type::F32 => bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
        ggml_type::F16 => bytes.chunks_exact(2).map(|c| quant::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        ggml_type::BF16 => bytes.chunks_exact(2).map(|c| quant::bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        other => return Err(ModelError::Unsupported(format!("{name}: unsupported vec type {other}"))),
    };
    if out.len() != len {
        return Err(ModelError::Unsupported(format!("{name}: len {} != {len}", out.len())));
    }
    Ok(out)
}

fn upload_f32<B: Gemma4Ops>(be: &mut B, data: &[f32]) -> Result<Buf, String> {
    let b = be.alloc(data.len() * 4).map_err(dev_err)?;
    be.upload(b.into(), f32_bytes(data)).map_err(dev_err)?;
    Ok(b)
}

/// Host-backed LRU Paged Experts for one Gemma 4 MoE layer (streaming pre-packed 32x64 Q4_0).
struct PagedMoeLayer {
    slots: usize,
    gpu_gu: Q40Mat,
    gpu_dn: Q40Mat,
    host_gu: Vec<u8>,
    host_dn: Vec<u8>,
    pinned_gu: bool,
    pinned_dn: bool,
    gu_bytes: usize,
    dn_bytes: usize,
    down_scale: Vec<f32>,
    exp_to_slot: Vec<Option<u32>>,
    slot_to_exp: Vec<u32>,
    last_used: Vec<u64>,
    tick: u64,
    hits: u64,
    misses: u64,
}

impl PagedMoeLayer {
    fn build<B: Gemma4Ops>(
        be: &mut B,
        raw_gu: &[u8],
        raw_dn: &[u8],
        down_scale: Vec<f32>,
        n_embd: usize,
        nff_exp: usize,
        n_expert: usize,
        slots: usize,
    ) -> Result<(Self, usize), String> {
        let slots = slots.min(n_expert);
        let gu_bytes = Q40Mat::mat_bytes(2 * nff_exp, n_embd);
        let dn_bytes = Q40Mat::mat_bytes(n_embd, nff_exp);
        let mut host_gu = pack_q40_32x64(raw_gu, 2 * nff_exp, n_embd, n_expert);
        let mut host_dn = pack_q40_32x64(raw_dn, n_embd, nff_exp, n_expert);
        let pinned_gu = be.pin_host_buf(host_gu.as_mut_ptr(), host_gu.len());
        let pinned_dn = be.pin_host_buf(host_dn.as_mut_ptr(), host_dn.len());

        let gpu_gu = be.load_q40_packed(&host_gu[..slots * gu_bytes], 2 * nff_exp, n_embd, slots, None).map_err(dev_err)?;
        let gpu_dn = be.load_q40_packed(&host_dn[..slots * dn_bytes], n_embd, nff_exp, slots, Some(&down_scale[..slots])).map_err(dev_err)?;

        let mut exp_to_slot = vec![None; n_expert];
        let mut slot_to_exp = Vec::with_capacity(slots);
        for s in 0..slots {
            exp_to_slot[s] = Some(s as u32);
            slot_to_exp.push(s as u32);
        }
        let dev_bytes = slots * (gu_bytes + dn_bytes + 4);
        Ok((
            Self {
                slots,
                gpu_gu,
                gpu_dn,
                host_gu,
                host_dn,
                pinned_gu,
                pinned_dn,
                gu_bytes,
                dn_bytes,
                down_scale,
                exp_to_slot,
                slot_to_exp,
                last_used: vec![0; slots],
                tick: 0,
                hits: 0,
                misses: 0,
            },
            dev_bytes,
        ))
    }

    fn resolve_and_upload_side<B: Gemma4Ops>(&mut self, be: &mut B, ids: &[u32]) -> Result<(Vec<u32>, bool), String> {
        self.tick += 1;
        let now = self.tick;
        let mut uniq = [usize::MAX; 16];
        let mut n_uniq = 0usize;
        for &id in ids {
            let e = id as usize;
            if !uniq[..n_uniq].contains(&e) && n_uniq < uniq.len() {
                uniq[n_uniq] = e;
                n_uniq += 1;
            }
        }
        let mut misses = [0usize; 16];
        let mut n_miss = 0usize;
        for &e in &uniq[..n_uniq] {
            if let Some(s) = self.exp_to_slot[e] {
                self.last_used[s as usize] = now;
                self.hits += 1;
            } else {
                misses[n_miss] = e;
                n_miss += 1;
                self.misses += 1;
            }
        }
        for &e in &misses[..n_miss] {
            let mut best_slot = 0usize;
            let mut best_tick = u64::MAX;
            for (s, &t) in self.last_used.iter().enumerate() {
                if t < best_tick {
                    best_tick = t;
                    best_slot = s;
                }
            }
            let old_e = self.slot_to_exp[best_slot] as usize;
            self.exp_to_slot[old_e] = None;
            self.slot_to_exp[best_slot] = e as u32;
            self.exp_to_slot[e] = Some(best_slot as u32);
            self.last_used[best_slot] = now;

            let g_sl = &self.host_gu[e * self.gu_bytes..(e + 1) * self.gu_bytes];
            let d_sl = &self.host_dn[e * self.dn_bytes..(e + 1) * self.dn_bytes];
            be.upload_q40_slot_side(&self.gpu_gu, best_slot, g_sl, None, self.pinned_gu).map_err(dev_err)?;
            be.upload_q40_slot_side(&self.gpu_dn, best_slot, d_sl, Some(self.down_scale[e]), self.pinned_dn).map_err(dev_err)?;
        }
        Ok((ids.iter().map(|&id| self.exp_to_slot[id as usize].unwrap()).collect(), n_miss > 0))
    }
}

/// Dynamic 2-hit LRU GPU cache + parallel AVX2+F16C CPU miss executor!
struct DynHybridMoeLayer {
    paged: PagedMoeLayer,
    cpu: CpuMoeLayer,
    /// Number of misses per expert since last eviction; promotes on 2nd miss!
    miss_count: Vec<u16>,
    cpu_misses: u64,
    promoted: u64,
}

impl DynHybridMoeLayer {
    fn build<B: Gemma4Ops>(
        be: &mut B,
        raw_gu: &[u8],
        raw_dn: &[u8],
        down_scale: Vec<f32>,
        n_embd: usize,
        nff_exp: usize,
        n_expert: usize,
        slots: usize,
    ) -> Result<(Self, usize), String> {
        let cpu = CpuMoeLayer::new(raw_gu.to_vec(), raw_dn.to_vec(), down_scale.clone(), n_embd, nff_exp);
        let (paged, db) = PagedMoeLayer::build(be, raw_gu, raw_dn, down_scale, n_embd, nff_exp, n_expert, slots)?;
        Ok((Self { paged, cpu, miss_count: vec![0; n_expert], cpu_misses: 0, promoted: 0 }, db))
    }
}

/// Hybrid Hot-Cache GPU + Parallel AVX2+FMA CPU Miss Executor for one layer.
struct HybridMoeLayer {
    /// Global expert id -> GPU slot id (`Some(slot)` if resident on GPU, `None` -> execute on CPU!).
    exp_to_slot: Vec<Option<u32>>,
    gpu_gu: Option<Q40Mat>,
    gpu_dn: Option<Q40Mat>,
    cpu: CpuMoeLayer,
    hits: u64,
    misses: u64,
}

impl HybridMoeLayer {
    fn build<B: Gemma4Ops>(
        be: &mut B,
        raw_gu: &[u8],
        raw_dn: &[u8],
        down_scale: Vec<f32>,
        n_embd: usize,
        nff_exp: usize,
        n_expert: usize,
        gpu_experts: &[usize],
    ) -> Result<(Self, usize), String> {
        let mut exp_to_slot = vec![None; n_expert];
        let slots = gpu_experts.len();
        let (gpu_gu, gpu_dn, dev_bytes) = if slots > 0 {
            let gu_raw_mb = Q40Mat::raw_mat_bytes(2 * nff_exp, n_embd);
            let dn_raw_mb = Q40Mat::raw_mat_bytes(n_embd, nff_exp);
            let gu_dev_mb = Q40Mat::mat_bytes(2 * nff_exp, n_embd);
            let dn_dev_mb = Q40Mat::mat_bytes(n_embd, nff_exp);
            let mut packed_gu = vec![0u8; slots * gu_dev_mb];
            let mut packed_dn = vec![0u8; slots * dn_dev_mb];
            let mut sub_scales = Vec::with_capacity(slots);
            for (slot, &e) in gpu_experts.iter().enumerate() {
                exp_to_slot[e] = Some(slot as u32);
                pack_q40_32x64_one(&raw_gu[e * gu_raw_mb..(e + 1) * gu_raw_mb], 2 * nff_exp, n_embd, &mut packed_gu[slot * gu_dev_mb..(slot + 1) * gu_dev_mb]);
                pack_q40_32x64_one(&raw_dn[e * dn_raw_mb..(e + 1) * dn_raw_mb], n_embd, nff_exp, &mut packed_dn[slot * dn_dev_mb..(slot + 1) * dn_dev_mb]);
                sub_scales.push(down_scale[e]);
            }
            let g_gu = be.load_q40_packed(&packed_gu, 2 * nff_exp, n_embd, slots, None).map_err(dev_err)?;
            let g_dn = be.load_q40_packed(&packed_dn, n_embd, nff_exp, slots, Some(&sub_scales)).map_err(dev_err)?;
            (Some(g_gu), Some(g_dn), slots * (gu_dev_mb + dn_dev_mb + 4))
        } else {
            (None, None, 0)
        };
        let cpu = CpuMoeLayer::new(raw_gu.to_vec(), raw_dn.to_vec(), down_scale, n_embd, nff_exp);
        Ok((Self { exp_to_slot, gpu_gu, gpu_dn, cpu, hits: 0, misses: 0 }, dev_bytes))
    }
}

enum MoeStorage {
    Resident { gu: Q40Mat, dn: Q40Mat },
    CpuOnly(CpuMoeLayer),
    Paged(PagedMoeLayer),
    Hybrid(HybridMoeLayer),
    DynHybrid(DynHybridMoeLayer),
}

struct DevLayer {
    attn_norm: Buf,
    /// Stacked `[wq; wk; wv]` (or `[wq; wk]` on full layers) for 1-launch decode QKV!
    wqkv: Q40Mat,
    wq: Q40Mat,
    wk: Q40Mat,
    wv: Option<Q40Mat>,
    wo: Q40Mat,
    q_norm: Buf,
    k_norm: Buf,
    post_attn_norm: Buf,
    ffn_norm: Buf,
    /// Stacked `[ffn_gate; ffn_up]` (`2 * n_ff x n_embd`) for fused GeGLU!
    ffn_gu: Q40Mat,
    ffn_down: Q40Mat,
    post_ffw_norm: Buf,
    // MoE weights
    gate_inp_w: Buf, // F32 [n_expert, n_embd]
    gate_inp_s: Buf, // F32 [n_embd]
    pre_ffw_norm_2: Buf,
    post_ffw_norm_1: Buf,
    post_ffw_norm_2: Buf,
    moe: MoeStorage,
    layer_output_scale: f32,
    // KV cache (f16)
    k_cache: Buf,
    v_cache: Buf,
}

struct Snapshot {
    n_past: usize,
    swa_len: usize,
    k_saved: Vec<Vec<u8>>,
    v_saved: Vec<Vec<u8>>,
}

/// GPU / Hybrid forward pass for Gemma 4 26B A4B QAT implementing [`Forward`].
pub struct Gemma4Gpu<B: Gemma4Ops> {
    be: B,
    pub hp: Gemma4Hparams,
    n_ctx: usize,
    swa_cap: usize,
    n_past: usize,
    swa_len: usize,
    max_batch: usize,
    token_embd: Q40Mat,
    output_norm: Buf,
    rope_freqs: Option<Vec<f32>>,
    layers: Vec<DevLayer>,
    // Scratch buffers
    b_tok: Buf,
    b_x: Buf,
    b_h: Buf,
    b_qkv: Buf,
    b_q: Buf,
    b_k: Buf,
    b_v: Buf,
    b_ao: Buf,
    b_o: Buf,
    b_cs_swa: Buf,
    b_cs_full: Buf,
    b_xsh: Buf,
    b_xmoe: Buf,
    b_act_sh: Buf,
    b_ysh: Buf,
    b_ids: Buf,
    b_wts: Buf,
    b_ids_gpu: Buf,
    b_wts_gpu: Buf,
    b_act_moe: Buf,
    b_ymoe: Buf,
    b_ycpu: Buf,
    b_logits: Buf,
    // Snapshots & profiling
    next_snap: AtomicU64,
    snaps: HashMap<SnapshotId, Snapshot>,
    pub vram_weight_bytes: usize,
    pub vram_kv_bytes: usize,
    pub placement: Gemma4Placement,
    /// Per-layer routing frequency histogram `[n_layer][n_expert]`.
    pub routing_counts: Vec<Vec<u64>>,
    dump_routing_path: Option<String>,
}

impl<B: Gemma4Ops> Gemma4Gpu<B> {
    pub fn load(mut be: B, path: impl AsRef<Path>, n_ctx: usize, placement: Gemma4Placement) -> Result<Self, String> {
        let g = GgufFile::open(path.as_ref()).map_err(|e| format!("open gguf: {e}"))?;
        let hp = Gemma4Hparams::from_gguf(&g).map_err(|e| format!("hparams: {e}"))?;
        if !hp.is_moe() {
            return Err("Gemma4Gpu currently targets Gemma 4 MoE (26B-A4B)".into());
        }

        let ne = hp.n_embd;
        let max_batch = 256usize;
        let swa_cap = n_ctx.min(hp.n_swa + 256);
        let mut vram_weight_bytes = 0usize;
        let mut vram_kv_bytes = 0usize;

        // Tied token_embd / lm_head
        let emb_t = g.tensor("token_embd.weight").ok_or("missing token_embd.weight")?;
        let token_embd = be.load_q40(g.tensor_bytes(emb_t), hp.n_vocab, ne, 1, None).map_err(dev_err)?;
        vram_weight_bytes += Q40Mat::mat_bytes(hp.n_vocab, ne);

        let output_norm_v = load_f32_vec(&g, "output_norm.weight", ne).map_err(|e| e.to_string())?;
        let output_norm = upload_f32(&mut be, &output_norm_v)?;
        vram_weight_bytes += ne * 4;

        let rope_freqs = if g.tensor("rope_freqs.weight").is_some() {
            Some(load_f32_vec(&g, "rope_freqs.weight", hp.head_dim_full / 2).map_err(|e| e.to_string())?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let b = |s: &str| format!("blk.{il}.{s}");
            let nh = hp.n_head[il];
            let nkv = hp.n_head_kv[il];
            let hd = hp.head_dim(il);
            let nff = hp.n_ff[il];

            let load_mat = |be: &mut B, name: &str, rows: usize, cols: usize, vb: &mut usize| -> Result<Q40Mat, String> {
                let t = g.tensor(name).ok_or_else(|| format!("missing {name}"))?;
                let m = be.load_q40(g.tensor_bytes(t), rows, cols, 1, None).map_err(dev_err)?;
                *vb += Q40Mat::mat_bytes(rows, cols);
                Ok(m)
            };

            let attn_norm = upload_f32(&mut be, &load_f32_vec(&g, &b("attn_norm.weight"), ne).map_err(|e| e.to_string())?)?;
            // Stack [wq; wk; wv] (or [wq; wk] on full layers) into one contiguous Q40Mat:
            // decode (nt == 1) runs 1 fused QKV launch; prefill uses zero-copy row slices!
            let tq = g.tensor(&b("attn_q.weight")).ok_or_else(|| format!("missing {}", b("attn_q.weight")))?;
            let tk = g.tensor(&b("attn_k.weight")).ok_or_else(|| format!("missing {}", b("attn_k.weight")))?;
            let tv = g.tensor(&b("attn_v.weight"));
            let q_rows = nh * hd;
            let k_rows = nkv * hd;
            let qkv_rows = q_rows + k_rows + if tv.is_some() { k_rows } else { 0 };
            let mut qkv_raw = Vec::with_capacity(
                g.tensor_bytes(tq).len() + g.tensor_bytes(tk).len() + tv.map_or(0, |t| g.tensor_bytes(t).len()),
            );
            qkv_raw.extend_from_slice(g.tensor_bytes(tq));
            qkv_raw.extend_from_slice(g.tensor_bytes(tk));
            if let Some(tv_t) = tv {
                qkv_raw.extend_from_slice(g.tensor_bytes(tv_t));
            }
            let wqkv = be.load_q40(&qkv_raw, qkv_rows, ne, 1, None).map_err(dev_err)?;
            vram_weight_bytes += Q40Mat::mat_bytes(qkv_rows, ne);
            let wq = wqkv.slice_rows(0, q_rows);
            let wk = wqkv.slice_rows(q_rows, k_rows);
            let wv = if tv.is_some() {
                Some(wqkv.slice_rows(q_rows + k_rows, k_rows))
            } else {
                None
            };
            let wo = load_mat(&mut be, &b("attn_output.weight"), ne, nh * hd, &mut vram_weight_bytes)?;
            let q_norm = upload_f32(&mut be, &load_f32_vec(&g, &b("attn_q_norm.weight"), hd).map_err(|e| e.to_string())?)?;
            let k_norm = upload_f32(&mut be, &load_f32_vec(&g, &b("attn_k_norm.weight"), hd).map_err(|e| e.to_string())?)?;
            let post_attn_norm = upload_f32(&mut be, &load_f32_vec(&g, &b("post_attention_norm.weight"), ne).map_err(|e| e.to_string())?)?;

            // Stack [ffn_gate; ffn_up] for fused GeGLU!
            let ffn_norm = upload_f32(&mut be, &load_f32_vec(&g, &b("ffn_norm.weight"), ne).map_err(|e| e.to_string())?)?;
            let tg = g.tensor(&b("ffn_gate.weight")).ok_or_else(|| format!("missing {}", b("ffn_gate.weight")))?;
            let tu = g.tensor(&b("ffn_up.weight")).ok_or_else(|| format!("missing {}", b("ffn_up.weight")))?;
            let mut gu_raw = Vec::with_capacity(g.tensor_bytes(tg).len() + g.tensor_bytes(tu).len());
            gu_raw.extend_from_slice(g.tensor_bytes(tg));
            gu_raw.extend_from_slice(g.tensor_bytes(tu));
            let ffn_gu = be.load_q40(&gu_raw, 2 * nff, ne, 1, None).map_err(dev_err)?;
            vram_weight_bytes += Q40Mat::mat_bytes(2 * nff, ne);
            let ffn_down = load_mat(&mut be, &b("ffn_down.weight"), ne, nff, &mut vram_weight_bytes)?;
            let post_ffw_norm = upload_f32(&mut be, &load_f32_vec(&g, &b("post_ffw_norm.weight"), ne).map_err(|e| e.to_string())?)?;

            // MoE router & norms
            let gate_inp_v = load_f32_vec(&g, &b("ffn_gate_inp.weight"), hp.n_expert * ne).map_err(|e| e.to_string())?;
            let gate_inp_w = upload_f32(&mut be, &gate_inp_v)?;
            vram_weight_bytes += hp.n_expert * ne * 4;
            let gate_inp_s = upload_f32(&mut be, &load_f32_vec(&g, &b("ffn_gate_inp.scale"), ne).map_err(|e| e.to_string())?)?;
            let pre_ffw_norm_2 = upload_f32(&mut be, &load_f32_vec(&g, &b("pre_ffw_norm_2.weight"), ne).map_err(|e| e.to_string())?)?;
            let post_ffw_norm_1 = upload_f32(&mut be, &load_f32_vec(&g, &b("post_ffw_norm_1.weight"), ne).map_err(|e| e.to_string())?)?;
            let post_ffw_norm_2 = upload_f32(&mut be, &load_f32_vec(&g, &b("post_ffw_norm_2.weight"), ne).map_err(|e| e.to_string())?)?;

            // MoE expert storage according to placement policy
            let raw_gu = g.tensor_bytes(g.tensor(&b("ffn_gate_up_exps.weight")).ok_or_else(|| format!("missing {}", b("ffn_gate_up_exps.weight")))?);
            let raw_dn = g.tensor_bytes(g.tensor(&b("ffn_down_exps.weight")).ok_or_else(|| format!("missing {}", b("ffn_down_exps.weight")))?);
            let down_scale = load_f32_vec(&g, &b("ffn_down_exps.scale"), hp.n_expert).map_err(|e| e.to_string())?;

            let moe = match &placement {
                Gemma4Placement::Resident => {
                    let gu = be.load_q40(raw_gu, 2 * hp.n_ff_exp, ne, hp.n_expert, None).map_err(dev_err)?;
                    let dn = be.load_q40(raw_dn, ne, hp.n_ff_exp, hp.n_expert, Some(&down_scale)).map_err(dev_err)?;
                    vram_weight_bytes += hp.n_expert * (Q40Mat::mat_bytes(2 * hp.n_ff_exp, ne) + Q40Mat::mat_bytes(ne, hp.n_ff_exp) + 4);
                    MoeStorage::Resident { gu, dn }
                }
                Gemma4Placement::NcMoe { n_cpu_layers, policy } => {
                    let on_cpu = match policy {
                        NcMoePolicy::Early => il < *n_cpu_layers,
                        NcMoePolicy::Late => il >= hp.n_layer - *n_cpu_layers,
                        NcMoePolicy::Interleaved => {
                            if *n_cpu_layers == 0 {
                                false
                            } else {
                                (il * *n_cpu_layers) / hp.n_layer < ((il + 1) * *n_cpu_layers) / hp.n_layer
                            }
                        }
                    };
                    if on_cpu {
                        MoeStorage::CpuOnly(CpuMoeLayer::new(raw_gu.to_vec(), raw_dn.to_vec(), down_scale, ne, hp.n_ff_exp))
                    } else {
                        let gu = be.load_q40(raw_gu, 2 * hp.n_ff_exp, ne, hp.n_expert, None).map_err(dev_err)?;
                        let dn = be.load_q40(raw_dn, ne, hp.n_ff_exp, hp.n_expert, Some(&down_scale)).map_err(dev_err)?;
                        vram_weight_bytes += hp.n_expert * (Q40Mat::mat_bytes(2 * hp.n_ff_exp, ne) + Q40Mat::mat_bytes(ne, hp.n_ff_exp) + 4);
                        MoeStorage::Resident { gu, dn }
                    }
                }
                Gemma4Placement::Paged { slots } => {
                    let (pm, db) = PagedMoeLayer::build(&mut be, raw_gu, raw_dn, down_scale, ne, hp.n_ff_exp, hp.n_expert, *slots)?;
                    vram_weight_bytes += db;
                    MoeStorage::Paged(pm)
                }
                Gemma4Placement::PagedOpt { per_layer_slots } => {
                    let s = per_layer_slots[il];
                    if s >= hp.n_expert {
                        let gu = be.load_q40(raw_gu, 2 * hp.n_ff_exp, ne, hp.n_expert, None).map_err(dev_err)?;
                        let dn = be.load_q40(raw_dn, ne, hp.n_ff_exp, hp.n_expert, Some(&down_scale)).map_err(dev_err)?;
                        vram_weight_bytes += hp.n_expert * (Q40Mat::mat_bytes(2 * hp.n_ff_exp, ne) + Q40Mat::mat_bytes(ne, hp.n_ff_exp) + 4);
                        MoeStorage::Resident { gu, dn }
                    } else {
                        let (pm, db) = PagedMoeLayer::build(&mut be, raw_gu, raw_dn, down_scale, ne, hp.n_ff_exp, hp.n_expert, s)?;
                        vram_weight_bytes += db;
                        MoeStorage::Paged(pm)
                    }
                }
                Gemma4Placement::Hybrid { per_layer_experts } => {
                    let gpu_list = &per_layer_experts[il];
                    if gpu_list.len() == hp.n_expert {
                        let gu = be.load_q40(raw_gu, 2 * hp.n_ff_exp, ne, hp.n_expert, None).map_err(dev_err)?;
                        let dn = be.load_q40(raw_dn, ne, hp.n_ff_exp, hp.n_expert, Some(&down_scale)).map_err(dev_err)?;
                        vram_weight_bytes += hp.n_expert * (Q40Mat::mat_bytes(2 * hp.n_ff_exp, ne) + Q40Mat::mat_bytes(ne, hp.n_ff_exp) + 4);
                        MoeStorage::Resident { gu, dn }
                    } else if gpu_list.is_empty() {
                        MoeStorage::CpuOnly(CpuMoeLayer::new(raw_gu.to_vec(), raw_dn.to_vec(), down_scale, ne, hp.n_ff_exp))
                    } else {
                        let (hm, db) = HybridMoeLayer::build(&mut be, raw_gu, raw_dn, down_scale, ne, hp.n_ff_exp, hp.n_expert, gpu_list)?;
                        vram_weight_bytes += db;
                        MoeStorage::Hybrid(hm)
                    }
                }
                Gemma4Placement::DynHybrid { slots } => {
                    let (dh, db) = DynHybridMoeLayer::build(&mut be, raw_gu, raw_dn, down_scale, ne, hp.n_ff_exp, hp.n_expert, *slots)?;
                    vram_weight_bytes += db;
                    MoeStorage::DynHybrid(dh)
                }
            };

            let layer_output_scale = if g.tensor(&b("layer_output_scale.weight")).is_some() {
                load_f32_vec(&g, &b("layer_output_scale.weight"), 1).map_err(|e| e.to_string())?[0]
            } else {
                1.0
            };

            // KV cache (f16): SWA layers only keep `swa_cap = min(n_ctx, n_swa + 256)` rows!
            let cap_rows = if hp.is_swa[il] { swa_cap } else { n_ctx };
            let kv_bytes = cap_rows * nkv * hd * 2;
            let k_cache = be.alloc(kv_bytes).map_err(dev_err)?;
            let v_cache = be.alloc(kv_bytes).map_err(dev_err)?;
            vram_kv_bytes += 2 * kv_bytes;

            layers.push(DevLayer {
                attn_norm,
                wqkv,
                wq,
                wk,
                wv,
                wo,
                q_norm,
                k_norm,
                post_attn_norm,
                ffn_norm,
                ffn_gu,
                ffn_down,
                post_ffw_norm,
                gate_inp_w,
                gate_inp_s,
                pre_ffw_norm_2,
                post_ffw_norm_1,
                post_ffw_norm_2,
                moe,
                layer_output_scale,
                k_cache,
                v_cache,
            });
        }

        // Allocate reusable activation scratch buffers (sized for max_batch)
        let max_q = hp.n_head.iter().zip(0..hp.n_layer).map(|(&nh, il)| nh * hp.head_dim(il)).max().unwrap();
        let max_kv = hp.n_head_kv.iter().zip(0..hp.n_layer).map(|(&nkv, il)| nkv * hp.head_dim(il)).max().unwrap();
        let max_ff = *hp.n_ff.iter().max().unwrap();
        let max_rot = hp.n_rot_full.max(hp.n_rot_swa);
        let k = hp.n_expert_used;

        let b_tok = be.alloc(max_batch * 4).map_err(dev_err)?;
        let b_x = be.alloc(max_batch * ne * 4).map_err(dev_err)?;
        let b_h = be.alloc(max_batch * ne * 4).map_err(dev_err)?;
        let max_qkv = layers.iter().map(|l| l.wqkv.rows).max().unwrap_or(max_q + 2 * max_kv);
        let b_qkv = be.alloc(max_qkv * 4).map_err(dev_err)?;
        let b_q = be.alloc(max_batch * max_q * 4).map_err(dev_err)?;
        let b_k = be.alloc(max_batch * max_kv * 4).map_err(dev_err)?;
        let b_v = be.alloc(max_batch * max_kv * 4).map_err(dev_err)?;
        let b_ao = be.alloc(max_batch * max_q * 4).map_err(dev_err)?;
        let b_o = be.alloc(max_batch * ne * 4).map_err(dev_err)?;
        let b_cs_swa = be.alloc(max_batch * hp.n_rot_swa * 4).map_err(dev_err)?;
        let b_cs_full = be.alloc(max_batch * hp.n_rot_full * 4).map_err(dev_err)?;
        let _ = max_rot;
        let b_xsh = be.alloc(max_batch * ne * 4).map_err(dev_err)?;
        let b_xmoe = be.alloc(max_batch * ne * 4).map_err(dev_err)?;
        let b_act_sh = be.alloc(max_batch * max_ff * 4).map_err(dev_err)?;
        let b_ysh = be.alloc(max_batch * ne * 4).map_err(dev_err)?;
        let b_ids = be.alloc(max_batch * k * 4).map_err(dev_err)?;
        let b_wts = be.alloc(max_batch * k * 4).map_err(dev_err)?;
        let b_ids_gpu = be.alloc(max_batch * k * 4).map_err(dev_err)?;
        let b_wts_gpu = be.alloc(max_batch * k * 4).map_err(dev_err)?;
        let b_act_moe = be.alloc(max_batch * k * hp.n_ff_exp * 4).map_err(dev_err)?;
        let b_ymoe = be.alloc(max_batch * k * ne * 4).map_err(dev_err)?;
        let b_ycpu = be.alloc(max_batch * ne * 4).map_err(dev_err)?;
        let b_logits = be.alloc(hp.n_vocab * 4).map_err(dev_err)?;

        let dump_routing_path = std::env::var("DECODRS_GEMMA4_DUMP_ROUTING").ok();
        let routing_counts = vec![vec![0u64; hp.n_expert]; hp.n_layer];

        eprintln!(
            "gemma4: loaded 26B-A4B ({:?}), weights={:.2} GiB VRAM, kv={:.2} GiB VRAM (ctx={})",
            match &placement {
                Gemma4Placement::Resident => "resident".to_string(),
                Gemma4Placement::NcMoe { n_cpu_layers, policy } => format!("ncmoe={n_cpu_layers}:{policy:?}"),
                Gemma4Placement::Paged { slots } => format!("paged={slots}/128"),
                Gemma4Placement::PagedOpt { per_layer_slots } => {
                    let tot: usize = per_layer_slots.iter().sum();
                    format!("paged_opt={tot}/{} (avg {:.1}/128)", hp.n_layer * hp.n_expert, tot as f64 / hp.n_layer as f64)
                }
                Gemma4Placement::Hybrid { per_layer_experts } => {
                    let tot: usize = per_layer_experts.iter().map(|v| v.len()).sum();
                    format!("hybrid={tot}/{} slots", hp.n_layer * hp.n_expert)
                }
                Gemma4Placement::DynHybrid { slots } => format!("dyn_hybrid={slots}/128"),
            },
            vram_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            vram_kv_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            n_ctx
        );

        Ok(Self {
            be,
            hp,
            n_ctx,
            swa_cap,
            n_past: 0,
            swa_len: 0,
            max_batch,
            token_embd,
            output_norm,
            rope_freqs,
            layers,
            b_tok,
            b_x,
            b_h,
            b_qkv,
            b_q,
            b_k,
            b_v,
            b_ao,
            b_o,
            b_cs_swa,
            b_cs_full,
            b_xsh,
            b_xmoe,
            b_act_sh,
            b_ysh,
            b_ids,
            b_wts,
            b_ids_gpu,
            b_wts_gpu,
            b_act_moe,
            b_ymoe,
            b_ycpu,
            b_logits,
            next_snap: AtomicU64::new(1),
            snaps: HashMap::new(),
            vram_weight_bytes,
            vram_kv_bytes,
            placement,
            routing_counts,
            dump_routing_path,
        })
    }

    /// Return aggregate `(gpu_hits, cpu_or_pcie_misses)` across all MoE layers.
    pub fn expert_cache_stats(&self) -> (u64, u64) {
        let mut hits = 0u64;
        let mut misses = 0u64;
        for l in &self.layers {
            match &l.moe {
                MoeStorage::Resident { .. } => {}
                MoeStorage::CpuOnly(_) => {}
                MoeStorage::Paged(p) => {
                    hits += p.hits;
                    misses += p.misses;
                }
                MoeStorage::Hybrid(h) => {
                    hits += h.hits;
                    misses += h.misses;
                }
                MoeStorage::DynHybrid(d) => {
                    hits += d.paged.hits;
                    misses += d.cpu_misses + d.promoted;
                }
            }
        }
        (hits, misses)
    }

    pub fn reset_cache_stats(&mut self) {
        for l in &mut self.layers {
            match &mut l.moe {
                MoeStorage::Paged(p) => {
                    p.hits = 0;
                    p.misses = 0;
                }
                MoeStorage::Hybrid(h) => {
                    h.hits = 0;
                    h.misses = 0;
                }
                MoeStorage::DynHybrid(d) => {
                    d.paged.hits = 0;
                    d.paged.misses = 0;
                    d.cpu_misses = 0;
                    d.promoted = 0;
                }
                _ => {}
            }
        }
    }

    pub fn dump_routing_profile(&self, path: &str) -> Result<(), String> {
        let mut s = String::from("[\n");
        for (il, row) in self.routing_counts.iter().enumerate() {
            s.push_str("  [");
            for (e, &c) in row.iter().enumerate() {
                if e > 0 {
                    s.push(',');
                }
                s.push_str(&c.to_string());
            }
            s.push(']');
            if il + 1 < self.routing_counts.len() {
                s.push(',');
            }
            s.push('\n');
        }
        s.push_str("]\n");
        std::fs::write(path, s).map_err(|e| format!("write routing profile {path}: {e}"))
    }

    fn eval_chunk(&mut self, tokens: &[u32], need_logits: bool) -> Result<(), String> {
        let nt = tokens.len();
        let ne = self.hp.n_embd;
        let eps = self.hp.f_norm_rms_eps;
        let k = self.hp.n_expert_used;
        let record_routing = self.dump_routing_path.is_some();

        // Compact SWA KV cache if appending `nt` tokens would exceed `swa_cap`!
        if self.swa_len + nt > self.swa_cap {
            let keep = self.hp.n_swa.min(self.swa_len);
            let drop_rows = self.swa_len - keep;
            for il in 0..self.hp.n_layer {
                if self.hp.is_swa[il] && keep > 0 && drop_rows > 0 {
                    let stride = self.hp.n_head_kv[il] * self.hp.head_dim(il) * 2;
                    let bytes = keep * stride;
                    // Non-overlapping copy via temporary host/device bounce only if overlapping
                    if drop_rows >= keep {
                        self.be.copy(self.layers[il].k_cache.at(drop_rows * stride), self.layers[il].k_cache.into(), bytes).map_err(dev_err)?;
                        self.be.copy(self.layers[il].v_cache.at(drop_rows * stride), self.layers[il].v_cache.into(), bytes).map_err(dev_err)?;
                    } else {
                        let tmp = self.be.alloc(bytes).map_err(dev_err)?;
                        self.be.copy(self.layers[il].k_cache.at(drop_rows * stride), tmp.into(), bytes).map_err(dev_err)?;
                        self.be.copy(tmp.into(), self.layers[il].k_cache.into(), bytes).map_err(dev_err)?;
                        self.be.copy(self.layers[il].v_cache.at(drop_rows * stride), tmp.into(), bytes).map_err(dev_err)?;
                        self.be.copy(tmp.into(), self.layers[il].v_cache.into(), bytes).map_err(dev_err)?;
                        self.be.free(tmp).map_err(dev_err)?;
                    }
                }
            }
            self.swa_len = keep;
        }

        // 1. Token embeddings + precompute SWA & Full RoPE cos/sin ONCE per chunk (2 async uploads instead of 30 sync stalls!)
        self.be.upload_async(self.b_tok.into(), u32_bytes(tokens)).map_err(dev_err)?;
        let mut cs_swa = Vec::with_capacity(nt * self.hp.n_rot_swa);
        let mut cs_full = Vec::with_capacity(nt * self.hp.n_rot_full);
        for t in 0..nt {
            cs_swa.extend_from_slice(&rope_cs(self.n_past + t, self.hp.n_rot_swa, self.hp.rope_freq_base_swa, None));
            cs_full.extend_from_slice(&rope_cs(self.n_past + t, self.hp.n_rot_full, self.hp.rope_freq_base, self.rope_freqs.as_deref()));
        }
        self.be.upload_async(self.b_cs_swa.into(), f32_bytes(&cs_swa)).map_err(dev_err)?;
        self.be.upload_async(self.b_cs_full.into(), f32_bytes(&cs_full)).map_err(dev_err)?;
        self.be.embed_q40(&self.token_embd, self.b_tok.into(), self.b_x.into(), nt, (ne as f32).sqrt()).map_err(dev_err)?;
        self.be.norm(NormKind::Rms, self.b_x.into(), ne, self.b_h.into(), nt, ne, Some(self.layers[0].attn_norm.into()), eps).map_err(dev_err)?;

        for il in 0..self.hp.n_layer {
            let nh = self.hp.n_head[il];
            let nkv = self.hp.n_head_kv[il];
            let hd = self.hp.head_dim(il);
            let nrot = self.hp.n_rot(il);
            let win = if self.hp.is_swa[il] { self.hp.n_swa } else { 0 };
            let b_cs = if self.hp.is_swa[il] { self.b_cs_swa } else { self.b_cs_full };
            let kv_pos = if self.hp.is_swa[il] { self.swa_len } else { self.n_past };
            let kv_stride = nkv * hd * 2;
            let k_dst = self.layers[il].k_cache.at(kv_pos * kv_stride);
            let v_dst = self.layers[il].v_cache.at(kv_pos * kv_stride);

            // Q, K, (V) projections: 1 fused launch during decode (nt == 1), zero-copy slices during prefill!
            let (q_view, k_view, v_view, v_from_k) = if nt == 1 {
                self.be.linear_q40(&self.layers[il].wqkv, self.b_h.into(), None, self.b_qkv.into(), 1, 1, 1).map_err(dev_err)?;
                let q_dim = nh * hd;
                let k_dim = nkv * hd;
                let has_v = self.layers[il].wv.is_some();
                (
                    self.b_qkv.at_f32(0),
                    self.b_qkv.at_f32(q_dim),
                    self.b_qkv.at_f32(q_dim + k_dim),
                    !has_v,
                )
            } else {
                self.be.linear_q40(&self.layers[il].wq, self.b_h.into(), None, self.b_q.into(), nt, nt, 1).map_err(dev_err)?;
                self.be.linear_q40(&self.layers[il].wk, self.b_h.into(), None, self.b_k.into(), nt, nt, 1).map_err(dev_err)?;
                let v_from_k = match &self.layers[il].wv {
                    Some(wv) => {
                        self.be.linear_q40(wv, self.b_h.into(), None, self.b_v.into(), nt, nt, 1).map_err(dev_err)?;
                        false
                    }
                    None => true,
                };
                (self.b_q.into(), self.b_k.into(), self.b_v.into(), v_from_k)
            };

            // Fused Q/K/V norms + RoPE + KV append
            self.be
                .g4_attn_prep(&Gemma4AttnPrep {
                    q: q_view,
                    k: k_view,
                    v: v_view,
                    v_from_k,
                    q_norm: self.layers[il].q_norm.into(),
                    k_norm: self.layers[il].k_norm.into(),
                    cs: b_cs.into(),
                    k_dst,
                    v_dst,
                    n_tok: nt,
                    n_head: nh,
                    n_head_kv: nkv,
                    hd,
                    n_rot: nrot,
                    eps,
                })
                .map_err(dev_err)?;

            // Attention
            self.be
                .g4_attention(
                    &AttnArgs {
                        q: q_view,
                        k_cache: self.layers[il].k_cache.into(),
                        v_cache: self.layers[il].v_cache.into(),
                        out: self.b_ao.into(),
                        n_tok: nt,
                        n_kv: kv_pos + nt,
                        n_head: nh,
                        n_head_kv: nkv,
                        hd,
                        scale: 1.0,
                    },
                    win,
                )
                .map_err(dev_err)?;

            // Output projection + fused post_attn_norm + residual + dual FFN norms
            self.be.linear_q40(&self.layers[il].wo, self.b_ao.into(), None, self.b_o.into(), nt, nt, 1).map_err(dev_err)?;
            self.be
                .g4_post_attn_dual_norm(
                    self.b_o.into(),
                    self.b_x.into(),
                    self.layers[il].post_attn_norm.into(),
                    self.layers[il].ffn_norm.into(),
                    self.layers[il].pre_ffw_norm_2.into(),
                    self.b_xsh.into(),
                    self.b_xmoe.into(),
                    nt,
                    ne,
                    eps,
                )
                .map_err(dev_err)?;

            // Router (operates on attn_out `b_x`)
            self.be
                .g4_router(
                    self.b_x.into(),
                    self.layers[il].gate_inp_s.into(),
                    self.layers[il].gate_inp_w.into(),
                    self.b_ids.into(),
                    self.b_wts.into(),
                    nt,
                    ne,
                    self.hp.n_expert,
                    k,
                    eps,
                )
                .map_err(dev_err)?;

            let next_norm = if il + 1 < self.hp.n_layer {
                Some((self.layers[il + 1].attn_norm.into(), self.b_h.into()))
            } else {
                None
            };

            // Execute MoE + Shared Dense MLP with true GPU/CPU overlap:
            // For CpuOnly and Hybrid, download tiny router ids/x_moe BEFORE queuing
            // GPU shared MLP + GPU hit experts so CPU and GPU run simultaneously!
            let (ffn_gu, ffn_down) = (self.layers[il].ffn_gu, self.layers[il].ffn_down);
            match &mut self.layers[il].moe {
                MoeStorage::Resident { gu, dn } => {
                    self.be.linear_q40_geglu(&ffn_gu, self.b_xsh.into(), None, self.b_act_sh.into(), nt, nt, 1).map_err(dev_err)?;
                    self.be.linear_q40(&ffn_down, self.b_act_sh.into(), None, self.b_ysh.into(), nt, nt, 1).map_err(dev_err)?;
                    let np = nt * k;
                    if nt == 1 {
                        if record_routing {
                            let mut ib = [0u8; 64];
                            self.be.download(self.b_ids.into(), &mut ib[..k * 4]).map_err(dev_err)?;
                            for c in ib[..k * 4].chunks_exact(4) {
                                let e = u32::from_le_bytes(c.try_into().unwrap()) as usize;
                                self.routing_counts[il][e] += 1;
                            }
                        }
                        self.be.linear_q40_geglu(gu, self.b_xmoe.into(), Some(self.b_ids.into()), self.b_act_moe.into(), 1, np, k).map_err(dev_err)?;
                        self.be.linear_q40(dn, self.b_act_moe.into(), Some(self.b_ids.into()), self.b_ymoe.into(), np, np, 1).map_err(dev_err)?;
                    } else {
                        // Prefill: group all nt*k pairs by expert ID so each expert's weights are read ONCE per 8 tokens!
                        let mut ib = vec![0u8; np * 4];
                        self.be.download(self.b_ids.into(), &mut ib).map_err(dev_err)?;
                        let mut by_exp: Vec<Vec<(u32, u32)>> = vec![Vec::new(); self.hp.n_expert];
                        for t in 0..nt {
                            for j in 0..k {
                                let p = t * k + j;
                                let e = u32::from_le_bytes(ib[p * 4..(p + 1) * 4].try_into().unwrap()) as usize;
                                if record_routing {
                                    self.routing_counts[il][e] += 1;
                                }
                                by_exp[e].push((t as u32, p as u32));
                            }
                        }
                        let mut groups = Vec::with_capacity(self.hp.n_expert * 6);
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
                        self.be.linear_q40_geglu_grouped(gu, self.b_xmoe.into(), nt, &groups, &gu_xr, &gu_yr, self.b_act_moe.into(), np).map_err(dev_err)?;
                        self.be.linear_q40_grouped(dn, self.b_act_moe.into(), np, &groups, &dn_xr, &gu_yr, self.b_ymoe.into(), np).map_err(dev_err)?;
                    }
                    self.be
                        .g4_moe_combine(&Gemma4Combine {
                            x: self.b_x.into(),
                            y_sh: self.b_ysh.into(),
                            y_moe: self.b_ymoe.into(),
                            y_cpu: None,
                            weights: self.b_wts.into(),
                            post_ffw_norm_1: self.layers[il].post_ffw_norm_1.into(),
                            post_ffw_norm_2: self.layers[il].post_ffw_norm_2.into(),
                            post_ffw_norm: self.layers[il].post_ffw_norm.into(),
                            next_norm,
                            n_tok: nt,
                            dim: ne,
                            k_gpu: k,
                            layer_scale: self.layers[il].layer_output_scale,
                            eps,
                        })
                        .map_err(dev_err)?;
                }
                MoeStorage::CpuOnly(cpu_moe) => {
                    // Download routing ids/weights + x_moe FIRST, then queue GPU shared MLP so GPU runs IN PARALLEL with CPU MoE!
                    let mut ib = vec![0u8; nt * k * 4];
                    let mut wb = vec![0u8; nt * k * 4];
                    let mut xb = vec![0u8; nt * ne * 4];
                    self.be.download(self.b_ids.into(), &mut ib).map_err(dev_err)?;
                    self.be.download(self.b_wts.into(), &mut wb).map_err(dev_err)?;
                    self.be.download(self.b_xmoe.into(), &mut xb).map_err(dev_err)?;
                    // Now asynchronously queue GPU shared dense MLP!
                    self.be.linear_q40_geglu(&ffn_gu, self.b_xsh.into(), None, self.b_act_sh.into(), nt, nt, 1).map_err(dev_err)?;
                    self.be.linear_q40(&ffn_down, self.b_act_sh.into(), None, self.b_ysh.into(), nt, nt, 1).map_err(dev_err)?;

                    let ids: Vec<u32> = ib.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                    let wts: Vec<f32> = wb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                    let x_moe: Vec<f32> = xb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                    if record_routing {
                        for &e in &ids {
                            self.routing_counts[il][e as usize] += 1;
                        }
                    }

                    let per_tok: Vec<Vec<(usize, f32)>> = (0..nt)
                        .map(|t| (0..k).map(|j| (ids[t * k + j] as usize, wts[t * k + j])).collect())
                        .collect();
                    let mut cpu_out = vec![0.0f32; nt * ne];
                    cpu_moe.eval_batch_subsets(&x_moe, &per_tok, &mut cpu_out);

                    self.be.upload_async(self.b_ycpu.into(), f32_bytes(&cpu_out)).map_err(dev_err)?;
                    self.be
                        .g4_moe_combine(&Gemma4Combine {
                            x: self.b_x.into(),
                            y_sh: self.b_ysh.into(),
                            y_moe: self.b_ymoe.into(),
                            y_cpu: Some(self.b_ycpu.into()),
                            weights: self.b_wts.into(),
                            post_ffw_norm_1: self.layers[il].post_ffw_norm_1.into(),
                            post_ffw_norm_2: self.layers[il].post_ffw_norm_2.into(),
                            post_ffw_norm: self.layers[il].post_ffw_norm.into(),
                            next_norm,
                            n_tok: nt,
                            dim: ne,
                            k_gpu: 0,
                            layer_scale: self.layers[il].layer_output_scale,
                            eps,
                        })
                        .map_err(dev_err)?;
                }
                MoeStorage::Paged(paged) => {
                    if nt == 1 {
                        // Decode: download 32-byte router ids IMMEDIATELY after g4_router (before shared MLP),
                        // kick off any missed-expert pinned DMA on the non-blocking side stream FIRST, then
                        // queue shared dense MLP on the default compute stream so DMA overlaps with GPU compute!
                        let mut ib = [0u8; 64];
                        self.be.download(self.b_ids.into(), &mut ib[..k * 4]).map_err(dev_err)?;
                        let mut global_ids = [0u32; 16];
                        for j in 0..k {
                            let e = u32::from_le_bytes(ib[j * 4..(j + 1) * 4].try_into().unwrap());
                            global_ids[j] = e;
                            if record_routing {
                                self.routing_counts[il][e as usize] += 1;
                            }
                        }
                        let (remapped, had_misses) = paged.resolve_and_upload_side(&mut self.be, &global_ids[..k])?;
                        self.be.linear_q40_geglu(&ffn_gu, self.b_xsh.into(), None, self.b_act_sh.into(), 1, 1, 1).map_err(dev_err)?;
                        self.be.linear_q40(&ffn_down, self.b_act_sh.into(), None, self.b_ysh.into(), 1, 1, 1).map_err(dev_err)?;
                        if had_misses {
                            self.be.wait_side_uploads().map_err(dev_err)?;
                        }
                        self.be.upload_async(self.b_ids_gpu.into(), u32_bytes(&remapped)).map_err(dev_err)?;
                        self.be
                            .linear_q40_geglu(&paged.gpu_gu, self.b_xmoe.into(), Some(self.b_ids_gpu.into()), self.b_act_moe.into(), 1, k, k)
                            .map_err(dev_err)?;
                        self.be
                            .linear_q40(&paged.gpu_dn, self.b_act_moe.into(), Some(self.b_ids_gpu.into()), self.b_ymoe.into(), k, k, 1)
                            .map_err(dev_err)?;
                    } else {
                        // Prefill: download routing ids, queue shared MLP, then run expert-grouped waves:
                        // Phase 1 executes ALL already-resident experts (0 PCIe, <= 8 toks/group!),
                        // Phase 2+ uploads uncached experts ONCE per wave (<= slots) with zero re-eviction!
                        let np = nt * k;
                        let mut ib = vec![0u8; np * 4];
                        self.be.download(self.b_ids.into(), &mut ib).map_err(dev_err)?;
                        self.be.linear_q40_geglu(&ffn_gu, self.b_xsh.into(), None, self.b_act_sh.into(), nt, nt, 1).map_err(dev_err)?;
                        self.be.linear_q40(&ffn_down, self.b_act_sh.into(), None, self.b_ysh.into(), nt, nt, 1).map_err(dev_err)?;

                        let mut by_exp: Vec<Vec<(u32, u32)>> = vec![Vec::new(); self.hp.n_expert];
                        for t in 0..nt {
                            for j in 0..k {
                                let p = t * k + j;
                                let e = u32::from_le_bytes(ib[p * 4..(p + 1) * 4].try_into().unwrap()) as usize;
                                if record_routing {
                                    self.routing_counts[il][e] += 1;
                                }
                                by_exp[e].push((t as u32, p as u32));
                            }
                        }

                        // Phase 1: all resident experts
                        paged.tick += 1;
                        let now = paged.tick;
                        let mut groups = Vec::with_capacity(self.hp.n_expert * 6);
                        let mut gu_xr = Vec::with_capacity(np);
                        let mut gu_yr = Vec::with_capacity(np);
                        let mut dn_xr = Vec::with_capacity(np);
                        let mut uncached: Vec<usize> = Vec::new();
                        for (e, pairs) in by_exp.iter().enumerate() {
                            if pairs.is_empty() {
                                continue;
                            }
                            if let Some(slot) = paged.exp_to_slot[e] {
                                paged.last_used[slot as usize] = now;
                                paged.hits += pairs.len() as u64;
                                for chunk in pairs.chunks(8) {
                                    let st = gu_xr.len() as u32;
                                    groups.extend_from_slice(&[slot, st, chunk.len() as u32]);
                                    for &(t, p) in chunk {
                                        gu_xr.push(t);
                                        gu_yr.push(p);
                                        dn_xr.push(p);
                                    }
                                }
                            } else {
                                uncached.push(e);
                            }
                        }
                        if !groups.is_empty() {
                            self.be.linear_q40_geglu_grouped(&paged.gpu_gu, self.b_xmoe.into(), nt, &groups, &gu_xr, &gu_yr, self.b_act_moe.into(), np).map_err(dev_err)?;
                            self.be.linear_q40_grouped(&paged.gpu_dn, self.b_act_moe.into(), np, &groups, &dn_xr, &gu_yr, self.b_ymoe.into(), np).map_err(dev_err)?;
                        }

                        // Phase 2+: stream uncached experts in waves of at most `paged.slots` (always 1 wave when slots >= 64!)
                        for wave in uncached.chunks(paged.slots) {
                            paged.tick += 1;
                            let wnow = paged.tick;
                            groups.clear();
                            gu_xr.clear();
                            gu_yr.clear();
                            dn_xr.clear();
                            for &e in wave {
                                // Evict LRU slot not used in this wave (default stream orders DMA after Phase 1!)
                                let mut best_slot = 0usize;
                                let mut best_tick = u64::MAX;
                                for (s, &t) in paged.last_used.iter().enumerate() {
                                    if t < best_tick {
                                        best_tick = t;
                                        best_slot = s;
                                    }
                                }
                                let old_e = paged.slot_to_exp[best_slot] as usize;
                                paged.exp_to_slot[old_e] = None;
                                paged.slot_to_exp[best_slot] = e as u32;
                                paged.exp_to_slot[e] = Some(best_slot as u32);
                                paged.last_used[best_slot] = wnow;
                                paged.misses += by_exp[e].len() as u64;

                                let g_sl = &paged.host_gu[e * paged.gu_bytes..(e + 1) * paged.gu_bytes];
                                let d_sl = &paged.host_dn[e * paged.dn_bytes..(e + 1) * paged.dn_bytes];
                                self.be.upload_q40_slot_pinned(&paged.gpu_gu, best_slot, g_sl, None, paged.pinned_gu).map_err(dev_err)?;
                                self.be.upload_q40_slot_pinned(&paged.gpu_dn, best_slot, d_sl, Some(paged.down_scale[e]), paged.pinned_dn).map_err(dev_err)?;

                                for chunk in by_exp[e].chunks(8) {
                                    let st = gu_xr.len() as u32;
                                    groups.extend_from_slice(&[best_slot as u32, st, chunk.len() as u32]);
                                    for &(t, p) in chunk {
                                        gu_xr.push(t);
                                        gu_yr.push(p);
                                        dn_xr.push(p);
                                    }
                                }
                            }
                            if !groups.is_empty() {
                                self.be.linear_q40_geglu_grouped(&paged.gpu_gu, self.b_xmoe.into(), nt, &groups, &gu_xr, &gu_yr, self.b_act_moe.into(), np).map_err(dev_err)?;
                                self.be.linear_q40_grouped(&paged.gpu_dn, self.b_act_moe.into(), np, &groups, &dn_xr, &gu_yr, self.b_ymoe.into(), np).map_err(dev_err)?;
                            }
                        }
                    }
                    self.be
                        .g4_moe_combine(&Gemma4Combine {
                            x: self.b_x.into(),
                            y_sh: self.b_ysh.into(),
                            y_moe: self.b_ymoe.into(),
                            y_cpu: None,
                            weights: self.b_wts.into(),
                            post_ffw_norm_1: self.layers[il].post_ffw_norm_1.into(),
                            post_ffw_norm_2: self.layers[il].post_ffw_norm_2.into(),
                            post_ffw_norm: self.layers[il].post_ffw_norm.into(),
                            next_norm,
                            n_tok: nt,
                            dim: ne,
                            k_gpu: k,
                            layer_scale: self.layers[il].layer_output_scale,
                            eps,
                        })
                        .map_err(dev_err)?;
                }
                MoeStorage::Hybrid(hyb) => {
                    // Download routing ids/weights FIRST (before queuing shared MLP so GPU & CPU overlap!)
                    let mut ib = vec![0u8; nt * k * 4];
                    let mut wb = vec![0u8; nt * k * 4];
                    self.be.download(self.b_ids.into(), &mut ib).map_err(dev_err)?;
                    self.be.download(self.b_wts.into(), &mut wb).map_err(dev_err)?;
                    let ids: Vec<u32> = ib.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                    let wts: Vec<f32> = wb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                    if record_routing {
                        for &e in &ids {
                            self.routing_counts[il][e as usize] += 1;
                        }
                    }

                    let mut any_miss = false;
                    let mut max_hits = 0usize;
                    let mut per_tok_hits: Vec<Vec<(u32, f32)>> = Vec::with_capacity(nt);
                    let mut per_tok_misses: Vec<Vec<(usize, f32)>> = Vec::with_capacity(nt);
                    for t in 0..nt {
                        let mut th = Vec::with_capacity(k);
                        let mut tm = Vec::with_capacity(k);
                        for j in 0..k {
                            let e = ids[t * k + j] as usize;
                            let wt = wts[t * k + j];
                            if let Some(slot) = hyb.exp_to_slot[e] {
                                hyb.hits += 1;
                                th.push((slot, wt));
                            } else {
                                hyb.misses += 1;
                                any_miss = true;
                                tm.push((e, wt));
                            }
                        }
                        max_hits = max_hits.max(th.len());
                        per_tok_hits.push(th);
                        per_tok_misses.push(tm);
                    }

                    // Download x_moe ONLY if there is at least one CPU miss (still BEFORE queuing GPU FFN!)
                    let x_moe = if any_miss {
                        let mut xb = vec![0u8; nt * ne * 4];
                        self.be.download(self.b_xmoe.into(), &mut xb).map_err(dev_err)?;
                        xb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<f32>>()
                    } else {
                        Vec::new()
                    };

                    // Queue GPU shared MLP + GPU hit experts asynchronously right now!
                    self.be.linear_q40_geglu(&ffn_gu, self.b_xsh.into(), None, self.b_act_sh.into(), nt, nt, 1).map_err(dev_err)?;
                    self.be.linear_q40(&ffn_down, self.b_act_sh.into(), None, self.b_ysh.into(), nt, nt, 1).map_err(dev_err)?;
                    if max_hits > 0 {
                        let mut gpu_ids = vec![0u32; nt * max_hits];
                        let mut gpu_wts = vec![0.0f32; nt * max_hits];
                        for t in 0..nt {
                            for (j, &(slot, wt)) in per_tok_hits[t].iter().enumerate() {
                                gpu_ids[t * max_hits + j] = slot;
                                gpu_wts[t * max_hits + j] = wt;
                            }
                        }
                        self.be.upload_async(self.b_ids_gpu.into(), u32_bytes(&gpu_ids)).map_err(dev_err)?;
                        self.be.upload_async(self.b_wts_gpu.into(), f32_bytes(&gpu_wts)).map_err(dev_err)?;
                        let np_gpu = nt * max_hits;
                        let g_gu = hyb.gpu_gu.as_ref().unwrap();
                        let g_dn = hyb.gpu_dn.as_ref().unwrap();
                        self.be.linear_q40_geglu(g_gu, self.b_xmoe.into(), Some(self.b_ids_gpu.into()), self.b_act_moe.into(), nt, np_gpu, max_hits).map_err(dev_err)?;
                        self.be.linear_q40(g_dn, self.b_act_moe.into(), Some(self.b_ids_gpu.into()), self.b_ymoe.into(), np_gpu, np_gpu, 1).map_err(dev_err)?;
                    }

                    // SIMULTANEOUSLY while GPU runs shared MLP + hit experts, CPU computes miss experts!
                    let y_cpu = if any_miss {
                        let mut cpu_out = vec![0.0f32; nt * ne];
                        hyb.cpu.eval_batch_subsets(&x_moe, &per_tok_misses, &mut cpu_out);
                        self.be.upload_async(self.b_ycpu.into(), f32_bytes(&cpu_out)).map_err(dev_err)?;
                        Some(self.b_ycpu.into())
                    } else {
                        None
                    };

                    self.be
                        .g4_moe_combine(&Gemma4Combine {
                            x: self.b_x.into(),
                            y_sh: self.b_ysh.into(),
                            y_moe: self.b_ymoe.into(),
                            y_cpu,
                            weights: self.b_wts_gpu.into(),
                            post_ffw_norm_1: self.layers[il].post_ffw_norm_1.into(),
                            post_ffw_norm_2: self.layers[il].post_ffw_norm_2.into(),
                            post_ffw_norm: self.layers[il].post_ffw_norm.into(),
                            next_norm,
                            n_tok: nt,
                            dim: ne,
                            k_gpu: max_hits,
                            layer_scale: self.layers[il].layer_output_scale,
                            eps,
                        })
                        .map_err(dev_err)?;
                }
                MoeStorage::DynHybrid(dh) => {
                    let mut ib = vec![0u8; nt * k * 4];
                    let mut wb = vec![0u8; nt * k * 4];
                    self.be.download(self.b_ids.into(), &mut ib).map_err(dev_err)?;
                    self.be.download(self.b_wts.into(), &mut wb).map_err(dev_err)?;
                    let ids: Vec<u32> = ib.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                    let wts: Vec<f32> = wb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                    if record_routing {
                        for &e in &ids {
                            self.routing_counts[il][e as usize] += 1;
                        }
                    }

                    dh.paged.tick += 1;
                    let now = dh.paged.tick;
                    for &id in &ids {
                        let e = id as usize;
                        if let Some(slot) = dh.paged.exp_to_slot[e] {
                            dh.paged.last_used[slot as usize] = now;
                        }
                    }
                    let mut to_promote: Vec<usize> = Vec::new();
                    for &id in &ids {
                        let e = id as usize;
                        if dh.paged.exp_to_slot[e].is_none() {
                            dh.miss_count[e] = dh.miss_count[e].saturating_add(1);
                            if dh.miss_count[e] >= 2 && !to_promote.contains(&e) {
                                to_promote.push(e);
                            }
                        }
                    }
                    for e in to_promote {
                        let mut best_slot = None;
                        let mut best_tick = now;
                        for (s, &t) in dh.paged.last_used.iter().enumerate() {
                            if t < best_tick {
                                best_tick = t;
                                best_slot = Some(s);
                            }
                        }
                        if let Some(best_slot) = best_slot {
                            let old_e = dh.paged.slot_to_exp[best_slot] as usize;
                            dh.paged.exp_to_slot[old_e] = None;
                            dh.miss_count[old_e] = 0;
                            dh.paged.slot_to_exp[best_slot] = e as u32;
                            dh.paged.exp_to_slot[e] = Some(best_slot as u32);
                            dh.paged.last_used[best_slot] = now;
                            dh.miss_count[e] = 0;
                            dh.promoted += 1;

                            let g_sl = &dh.paged.host_gu[e * dh.paged.gu_bytes..(e + 1) * dh.paged.gu_bytes];
                            let d_sl = &dh.paged.host_dn[e * dh.paged.dn_bytes..(e + 1) * dh.paged.dn_bytes];
                            self.be.upload_q40_slot_pinned(&dh.paged.gpu_gu, best_slot, g_sl, None, dh.paged.pinned_gu).map_err(dev_err)?;
                            self.be.upload_q40_slot_pinned(&dh.paged.gpu_dn, best_slot, d_sl, Some(dh.paged.down_scale[e]), dh.paged.pinned_dn).map_err(dev_err)?;
                        }
                    }

                    let mut any_miss = false;
                    let mut max_hits = 0usize;
                    let mut per_tok_hits: Vec<Vec<(u32, f32)>> = Vec::with_capacity(nt);
                    let mut per_tok_misses: Vec<Vec<(usize, f32)>> = Vec::with_capacity(nt);
                    for t in 0..nt {
                        let mut th = Vec::with_capacity(k);
                        let mut tm = Vec::with_capacity(k);
                        for j in 0..k {
                            let e = ids[t * k + j] as usize;
                            let wt = wts[t * k + j];
                            if let Some(slot) = dh.paged.exp_to_slot[e] {
                                dh.paged.hits += 1;
                                th.push((slot, wt));
                            } else {
                                dh.cpu_misses += 1;
                                any_miss = true;
                                tm.push((e, wt));
                            }
                        }
                        max_hits = max_hits.max(th.len());
                        per_tok_hits.push(th);
                        per_tok_misses.push(tm);
                    }

                    let x_moe = if any_miss {
                        let mut xb = vec![0u8; nt * ne * 4];
                        self.be.download(self.b_xmoe.into(), &mut xb).map_err(dev_err)?;
                        xb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<f32>>()
                    } else {
                        Vec::new()
                    };

                    self.be.linear_q40_geglu(&ffn_gu, self.b_xsh.into(), None, self.b_act_sh.into(), nt, nt, 1).map_err(dev_err)?;
                    self.be.linear_q40(&ffn_down, self.b_act_sh.into(), None, self.b_ysh.into(), nt, nt, 1).map_err(dev_err)?;
                    if max_hits > 0 {
                        let mut gpu_ids = vec![0u32; nt * max_hits];
                        let mut gpu_wts = vec![0.0f32; nt * max_hits];
                        for t in 0..nt {
                            for (j, &(slot, wt)) in per_tok_hits[t].iter().enumerate() {
                                gpu_ids[t * max_hits + j] = slot;
                                gpu_wts[t * max_hits + j] = wt;
                            }
                        }
                        self.be.upload_async(self.b_ids_gpu.into(), u32_bytes(&gpu_ids)).map_err(dev_err)?;
                        self.be.upload_async(self.b_wts_gpu.into(), f32_bytes(&gpu_wts)).map_err(dev_err)?;
                        let np_gpu = nt * max_hits;
                        self.be.linear_q40_geglu(&dh.paged.gpu_gu, self.b_xmoe.into(), Some(self.b_ids_gpu.into()), self.b_act_moe.into(), nt, np_gpu, max_hits).map_err(dev_err)?;
                        self.be.linear_q40(&dh.paged.gpu_dn, self.b_act_moe.into(), Some(self.b_ids_gpu.into()), self.b_ymoe.into(), np_gpu, np_gpu, 1).map_err(dev_err)?;
                    }

                    let y_cpu = if any_miss {
                        let mut cpu_out = vec![0.0f32; nt * ne];
                        dh.cpu.eval_batch_subsets(&x_moe, &per_tok_misses, &mut cpu_out);
                        self.be.upload_async(self.b_ycpu.into(), f32_bytes(&cpu_out)).map_err(dev_err)?;
                        Some(self.b_ycpu.into())
                    } else {
                        None
                    };

                    self.be
                        .g4_moe_combine(&Gemma4Combine {
                            x: self.b_x.into(),
                            y_sh: self.b_ysh.into(),
                            y_moe: self.b_ymoe.into(),
                            y_cpu,
                            weights: self.b_wts_gpu.into(),
                            post_ffw_norm_1: self.layers[il].post_ffw_norm_1.into(),
                            post_ffw_norm_2: self.layers[il].post_ffw_norm_2.into(),
                            post_ffw_norm: self.layers[il].post_ffw_norm.into(),
                            next_norm,
                            n_tok: nt,
                            dim: ne,
                            k_gpu: max_hits,
                            layer_scale: self.layers[il].layer_output_scale,
                            eps,
                        })
                        .map_err(dev_err)?;
                }
            }
        }

        self.n_past += nt;
        self.swa_len += nt;

        if need_logits {
            self.be.norm(NormKind::Rms, self.b_x.at_f32((nt - 1) * ne), ne, self.b_h.into(), 1, ne, Some(self.output_norm.into()), eps).map_err(dev_err)?;
            self.be.linear_q40(&self.token_embd, self.b_h.into(), None, self.b_logits.into(), 1, 1, 1).map_err(dev_err)?;
            if let Some(cap) = self.hp.final_logit_softcapping {
                self.be.g4_softcap(self.b_logits.into(), self.hp.n_vocab, cap).map_err(dev_err)?;
            }
        }
        Ok(())
    }
}

impl<B: Gemma4Ops> Drop for Gemma4Gpu<B> {
    fn drop(&mut self) {
        let _ = self.be.sync();
        for l in &mut self.layers {
            match &mut l.moe {
                MoeStorage::Paged(p) => {
                    if p.pinned_gu {
                        self.be.unpin_host_buf(p.host_gu.as_mut_ptr());
                    }
                    if p.pinned_dn {
                        self.be.unpin_host_buf(p.host_dn.as_mut_ptr());
                    }
                }
                MoeStorage::DynHybrid(dh) => {
                    if dh.paged.pinned_gu {
                        self.be.unpin_host_buf(dh.paged.host_gu.as_mut_ptr());
                    }
                    if dh.paged.pinned_dn {
                        self.be.unpin_host_buf(dh.paged.host_dn.as_mut_ptr());
                    }
                }
                _ => {}
            }
        }
    }
}

impl<B: Gemma4Ops + Send> Forward for Gemma4Gpu<B> {
    fn n_ctx(&self) -> usize {
        self.n_ctx
    }
    fn n_vocab(&self) -> usize {
        self.hp.n_vocab
    }
    fn n_past(&self) -> usize {
        self.n_past
    }

    fn eval(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Err("eval: empty tokens".into());
        }
        if self.n_past + tokens.len() > self.n_ctx {
            return Err(format!("eval: {} + {} exceeds n_ctx {}", self.n_past, tokens.len(), self.n_ctx));
        }
        let mut off = 0usize;
        while off < tokens.len() {
            let end = (off + self.max_batch).min(tokens.len());
            let last = end == tokens.len();
            self.eval_chunk(&tokens[off..end], last)?;
            off = end;
        }
        if let Some(ref p) = self.dump_routing_path {
            let _ = self.dump_routing_profile(p);
        }
        let mut raw = vec![0u8; self.hp.n_vocab * 4];
        self.be.download(self.b_logits.into(), &mut raw).map_err(dev_err)?;
        Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    fn eval_k(&mut self, tokens: &[u32], k: usize) -> Result<Logits, String> {
        if k == 0 || k > 256 {
            return self.eval(tokens).map(Logits::Dense);
        }
        if tokens.is_empty() {
            return Err("eval_k: empty tokens".into());
        }
        if self.n_past + tokens.len() > self.n_ctx {
            return Err(format!("eval_k: {} + {} exceeds n_ctx {}", self.n_past, tokens.len(), self.n_ctx));
        }
        let mut off = 0usize;
        while off < tokens.len() {
            let end = (off + self.max_batch).min(tokens.len());
            let last = end == tokens.len();
            self.eval_chunk(&tokens[off..end], last)?;
            off = end;
        }
        if let Some(ref p) = self.dump_routing_path {
            let _ = self.dump_routing_profile(p);
        }
        let top = self.be.top_candidates(self.b_logits.into(), self.hp.n_vocab, k).map_err(dev_err)?;
        Ok(Logits::Sparse(top))
    }

    fn reset(&mut self) {
        self.n_past = 0;
        self.swa_len = 0;
    }

    fn snapshot(&mut self) -> Result<SnapshotId, String> {
        let mut k_saved = Vec::with_capacity(self.hp.n_layer);
        let mut v_saved = Vec::with_capacity(self.hp.n_layer);
        for il in 0..self.hp.n_layer {
            let rows = if self.hp.is_swa[il] { self.swa_len } else { self.n_past };
            let bytes = rows * self.hp.n_head_kv[il] * self.hp.head_dim(il) * 2;
            let mut kb = vec![0u8; bytes];
            let mut vb = vec![0u8; bytes];
            if bytes > 0 {
                self.be.download(self.layers[il].k_cache.into(), &mut kb).map_err(dev_err)?;
                self.be.download(self.layers[il].v_cache.into(), &mut vb).map_err(dev_err)?;
            }
            k_saved.push(kb);
            v_saved.push(vb);
        }
        let id = self.next_snap.fetch_add(1, Ordering::Relaxed);
        self.snaps.insert(id, Snapshot { n_past: self.n_past, swa_len: self.swa_len, k_saved, v_saved });
        Ok(id)
    }

    fn restore(&mut self, id: SnapshotId) -> Result<(), String> {
        let Some(s) = self.snaps.get(&id) else {
            return Err(format!("unknown snapshot {id}"));
        };
        for il in 0..self.hp.n_layer {
            if !s.k_saved[il].is_empty() {
                self.be.upload(self.layers[il].k_cache.into(), &s.k_saved[il]).map_err(dev_err)?;
                self.be.upload(self.layers[il].v_cache.into(), &s.v_saved[il]).map_err(dev_err)?;
            }
        }
        self.n_past = s.n_past;
        self.swa_len = s.swa_len;
        Ok(())
    }

    fn drop_snapshot(&mut self, id: SnapshotId) {
        self.snaps.remove(&id);
    }
}
