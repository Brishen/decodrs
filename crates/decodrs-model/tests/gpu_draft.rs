//! Draft-and-verify decoding and the MTP draft head of `GpuModel`, on a tiny
//! random model with a draft block (Q6_K / Q8_0 / Q4_K tensors like the real
//! one). Runs in plain `cargo test` on the scalar CPU backend, and on the
//! NVIDIA backend when a device is present.
//!
//! What is pinned down here:
//! * a draft pass followed by accept or reject is **bit-identical** to
//!   one-token passes: same logits at every position, same state afterwards
//!   (also across snapshot / restore / reset / a prefill pass in between);
//! * the decode pass equals the general pass for single tokens, bit for bit;
//! * the device draft head equals the CPU reference (`CpuMtp`);
//! * the head's KV cache holds the same rows whichever way the tokens came
//!   (prefill, one-token passes, draft passes).

mod common;

use decodrs_api::Logits;
use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::nv2::{Nv2Backend, Nv2Options};
use decodrs_gpu::Backend;
use decodrs_model::{mtp::argmax, CpuModel, CpuMtp, GpuModel, GpuOptions, MtpState};
use common::{Builder, Kv, Rng, TempModel, Tensor};

// ---- geometry: Q6_K needs input widths that are multiples of 256 -----------
const VOCAB: usize = 96;
const E: usize = 256;
const FF: usize = 512;
const NH: usize = 4;
const NKV: usize = 2;
const HD: usize = 64;
const ATTN_W: usize = NH * HD; // 256
const KV_W: usize = NKV * HD; // 128
const GD: usize = 64;
const GNK: usize = 2;
const GNV: usize = 4;
const KEY: usize = GNK * GD; // 128
const VALUE: usize = GNV * GD; // 256
const CONV: usize = 2 * KEY + VALUE; // 512
const N_LAYER: usize = 4; // 0..2 gated delta net, 3 attention; block 4 is the draft head
const HAD: usize = 64;

fn raw(b: &mut Builder, name: &str, n_in: usize, n_out: usize, ggml_type: u32, data: Vec<u8>) {
    b.tensors.insert(name.to_string(), Tensor { dims: vec![n_in as u64, n_out as u64], ggml_type, data });
}

fn f16(v: f32) -> [u8; 2] {
    decodrs_gguf::quant::f32_to_f16(v).to_le_bytes()
}

/// Random Q6_K `[n_in, n_out]`: weights of rms ~ 1/sqrt(n_in).
fn q6k(b: &mut Builder, name: &str, n_in: usize, n_out: usize, rng: &mut Rng) {
    assert_eq!(n_in % 256, 0);
    let mut data = Vec::new();
    for _ in 0..n_in / 256 * n_out {
        let mut blk = [0u8; 210];
        for x in blk[..192].iter_mut() {
            *x = rng.next() as u8;
        }
        for x in blk[192..208].iter_mut() {
            *x = (rng.next() % 61) as i8 as u8 ^ if rng.next() % 2 == 0 { 0 } else { 0x80 };
            *x = ((*x as i8).clamp(-60, 60)) as u8;
        }
        // |code| ~ 18 rms, |scale| ~ 35 rms
        let d = (0.6 + 0.4 * rng.uniform().abs()) / ((n_in as f32).sqrt() * 18.0 * 35.0);
        blk[208..].copy_from_slice(&f16(d));
        data.extend_from_slice(&blk);
    }
    raw(b, name, n_in, n_out, 14, data);
}

fn q8_0(b: &mut Builder, name: &str, n_in: usize, n_out: usize, rng: &mut Rng) {
    assert_eq!(n_in % 32, 0);
    let mut data = Vec::new();
    for _ in 0..n_in / 32 * n_out {
        data.extend_from_slice(&f16((0.6 + 0.4 * rng.uniform().abs()) / ((n_in as f32).sqrt() * 73.0)));
        for _ in 0..32 {
            data.push(rng.next() as u8);
        }
    }
    raw(b, name, n_in, n_out, 8, data);
}

fn q4_k(b: &mut Builder, name: &str, n_in: usize, n_out: usize, rng: &mut Rng) {
    assert_eq!(n_in % 256, 0);
    let mut data = Vec::new();
    for _ in 0..n_in / 256 * n_out {
        data.extend_from_slice(&f16(0.004 * (0.5 + rng.uniform().abs())));
        data.extend_from_slice(&f16(0.002 * (0.5 + rng.uniform().abs())));
        for _ in 0..140 {
            data.push(rng.next() as u8);
        }
    }
    raw(b, name, n_in, n_out, 12, data);
}

fn q5_k(b: &mut Builder, name: &str, n_in: usize, n_out: usize, rng: &mut Rng) {
    assert_eq!(n_in % 256, 0);
    let mut data = Vec::new();
    for _ in 0..n_in / 256 * n_out {
        // d (f16), dmin (f16), scales (12 B), qh (32 B), qs (128 B) = 176 B
        data.extend_from_slice(&f16(0.002 * (0.5 + rng.uniform().abs())));
        data.extend_from_slice(&f16(0.001 * (0.5 + rng.uniform().abs())));
        for _ in 0..172 {
            data.push(rng.next() as u8);
        }
    }
    raw(b, name, n_in, n_out, 13, data);
}

/// A folded ternary trunk (latent embedding, grouped ssm_out, stacked BF16-like
/// alpha/beta as F32) plus a draft block.
fn model(seed: u64) -> TempModel {
    let mut rng = Rng(seed);
    let mut b = Builder::default();
    let u = |b: &mut Builder, k: &str, v: usize| b.kv(&format!("qwen35.{k}"), Kv::U32(v as u32));
    b.kv("general.architecture", Kv::Str("qwen35".into()));
    u(&mut b, "block_count", N_LAYER + 1);
    u(&mut b, "nextn_predict_layers", 1);
    u(&mut b, "context_length", 4096);
    u(&mut b, "embedding_length", E);
    u(&mut b, "feed_forward_length", FF);
    u(&mut b, "attention.head_count", NH);
    u(&mut b, "attention.head_count_kv", NKV);
    u(&mut b, "attention.key_length", HD);
    u(&mut b, "attention.value_length", HD);
    u(&mut b, "rope.dimension_count", 16);
    u(&mut b, "ssm.conv_kernel", 4);
    u(&mut b, "ssm.state_size", GD);
    u(&mut b, "ssm.group_count", GNK);
    u(&mut b, "ssm.time_step_rank", GNV);
    u(&mut b, "ssm.inner_size", VALUE);
    u(&mut b, "full_attention_interval", 4);
    b.kv("qwen35.rope.dimension_sections", Kv::I32Arr(vec![3, 3, 2, 0]));
    b.kv("qwen35.rope.freq_base", Kv::F32(10000.0));
    b.kv("qwen35.attention.layer_norm_rms_epsilon", Kv::F32(1e-6));
    b.kv("tokenizer.ggml.add_bos_token", Kv::Bool(false));

    let gain = |rng: &mut Rng, n: usize| -> Vec<f32> { (0..n).map(|_| 1.0 + 0.3 * rng.uniform()).collect() };
    let mut folded = vec!["output.weight".to_string()];
    b.ternary_tensor("token_embd.weight", E, VOCAB, &mut rng);
    b.ternary_tensor("output.weight", E, VOCAB, &mut rng);
    b.f32_tensor("output_norm.weight", &[E], &gain(&mut rng, E));
    for il in 0..N_LAYER {
        let n = |s: &str| format!("blk.{il}.{s}");
        let mut tern = |b: &mut Builder, rng: &mut Rng, s: &str, n_in: usize, n_out: usize| {
            b.ternary_tensor(&n(s), n_in, n_out, rng);
            folded.push(n(s));
        };
        if (il + 1) % 4 == 0 {
            tern(&mut b, &mut rng, "attn_q.weight", E, 2 * ATTN_W);
            tern(&mut b, &mut rng, "attn_k.weight", E, KV_W);
            tern(&mut b, &mut rng, "attn_v.weight", E, KV_W);
            tern(&mut b, &mut rng, "attn_output.weight", ATTN_W, E);
            b.f32_tensor(&n("attn_q_norm.weight"), &[HD], &gain(&mut rng, HD));
            b.f32_tensor(&n("attn_k_norm.weight"), &[HD], &gain(&mut rng, HD));
        } else {
            tern(&mut b, &mut rng, "attn_qkv.weight", E, CONV);
            tern(&mut b, &mut rng, "attn_gate.weight", E, VALUE);
            tern(&mut b, &mut rng, "ssm_out.weight", VALUE, E);
            for s in ["ssm_alpha.weight", "ssm_beta.weight"] {
                b.f32_tensor(&n(s), &[E, GNV], &rng.vec(E * GNV, 1.5 / (E as f32).sqrt()));
            }
            b.f32_tensor(&n("ssm_conv1d.weight"), &[4, CONV], &rng.vec(4 * CONV, 0.7));
            b.f32_tensor(&n("ssm_dt.bias"), &[GNV], &rng.vec(GNV, 1.0));
            let a: Vec<f32> = (0..GNV).map(|_| -(0.2 + rng.uniform().abs())).collect();
            b.f32_tensor(&n("ssm_a"), &[GNV], &a);
            b.f32_tensor(&n("ssm_norm.weight"), &[GD], &gain(&mut rng, GD));
        }
        tern(&mut b, &mut rng, "ffn_gate.weight", E, FF);
        tern(&mut b, &mut rng, "ffn_up.weight", E, FF);
        tern(&mut b, &mut rng, "ffn_down.weight", FF, E);
        b.f32_tensor(&n("attn_norm.weight"), &[E], &gain(&mut rng, E));
        b.f32_tensor(&n("post_attention_norm.weight"), &[E], &gain(&mut rng, E));
    }
    // ---- the draft block
    let n = |s: &str| format!("blk.{N_LAYER}.{s}");
    q6k(&mut b, &n("nextn.eh_proj.weight"), 2 * E, E, &mut rng);
    q6k(&mut b, &n("attn_q.weight"), E, 2 * ATTN_W, &mut rng);
    q6k(&mut b, &n("attn_output.weight"), ATTN_W, E, &mut rng);
    q6k(&mut b, &n("ffn_gate.weight"), E, FF, &mut rng);
    q6k(&mut b, &n("ffn_up.weight"), E, FF, &mut rng);
    q6k(&mut b, &n("ffn_down.weight"), FF, E, &mut rng);
    q8_0(&mut b, &n("attn_k.weight"), E, KV_W, &mut rng);
    q8_0(&mut b, &n("attn_v.weight"), E, KV_W, &mut rng);
    q4_k(&mut b, &n("nextn.embed_tokens.weight"), E, VOCAB, &mut rng);
    for s in ["attn_norm.weight", "post_attention_norm.weight", "nextn.enorm.weight", "nextn.hnorm.weight", "nextn.shared_head_norm.weight"] {
        b.f32_tensor(&n(s), &[E], &gain(&mut rng, E));
    }
    b.f32_tensor(&n("attn_q_norm.weight"), &[HD], &gain(&mut rng, HD));
    b.f32_tensor(&n("attn_k_norm.weight"), &[HD], &gain(&mut rng, HD));

    let widths = [E, FF];
    let signs: Vec<Vec<f32>> = widths.iter().map(|&w| rng.signs(w)).collect();
    b.kv("prism.hadamard.version", Kv::U32(1));
    b.kv("prism.hadamard.block_size", Kv::U32(HAD as u32));
    b.kv("prism.hadamard.transform", Kv::Str("normalized-sylvester-walsh-hadamard".into()));
    b.kv("prism.hadamard.axis", Kv::Str("input-last-dimension".into()));
    b.kv("prism.hadamard.sign_mode", Kv::Str("explicit".into()));
    b.kv("prism.hadamard.weight_names", Kv::StrArr(folded));
    b.kv("prism.hadamard.inverse_weight_names", Kv::StrArr(vec!["token_embd.weight".into()]));
    b.kv("prism.hadamard.sign_widths", Kv::I32Arr(widths.iter().map(|&w| w as i32).collect()));
    b.kv("prism.hadamard.sign_values", Kv::I32Arr(signs.iter().flatten().map(|&s| s as i32).collect()));
    b.kv("prism.hadamard.gdn_v_grouped", Kv::Bool(true));
    TempModel(b.write(&format!("draft-{seed}")))
}

fn toks(n: usize, seed: u64) -> Vec<u32> {
    let mut rng = Rng(seed);
    (0..n).map(|_| rng.next() % VOCAB as u32).collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn load<B: Backend + Send>(file: &TempModel, be: B, n_ctx: usize) -> GpuModel<B> {
    GpuModel::load_with(&file.0, be, GpuOptions { chunk: 8, ..GpuOptions::new(n_ctx) }).unwrap()
}

/// The operations the tests need of a loaded model, backend erased.
trait Go {
    fn eval(&mut self, t: &[u32]) -> Vec<f32>;
    fn eval_k(&mut self, t: &[u32], k: usize) -> Logits;
    fn draft(&mut self, t: u32) -> Option<u32>;
    fn draft_logits(&mut self, t: u32) -> Option<(u32, Vec<f32>)>;
    fn eval_draft(&mut self, t: u32, d: u32) -> Vec<f32>;
    fn accept(&mut self) -> Vec<f32>;
    fn try_accept(&mut self) -> Result<Vec<f32>, String>;
    fn reject(&mut self);
    fn snapshot(&mut self) -> u64;
    fn restore(&mut self, id: u64) -> Result<(), String>;
    fn reset(&mut self);
    fn n_past(&self) -> usize;
    fn decode_pass(&mut self, on: bool);
    fn has_head(&self) -> bool;
}
impl<B: Backend + Send> Go for GpuModel<B> {
    fn eval(&mut self, t: &[u32]) -> Vec<f32> {
        decodrs_api::Forward::eval(self, t).unwrap()
    }
    fn eval_k(&mut self, t: &[u32], k: usize) -> Logits {
        decodrs_api::Forward::eval_k(self, t, k).unwrap()
    }
    fn draft(&mut self, t: u32) -> Option<u32> {
        decodrs_api::Forward::draft(self, t).unwrap()
    }
    fn draft_logits(&mut self, t: u32) -> Option<(u32, Vec<f32>)> {
        self.draft_with_logits(t).unwrap()
    }
    fn eval_draft(&mut self, t: u32, d: u32) -> Vec<f32> {
        decodrs_api::Forward::eval_draft(self, t, d).unwrap()
    }
    fn accept(&mut self) -> Vec<f32> {
        decodrs_api::Forward::accept_draft(self).unwrap()
    }
    fn try_accept(&mut self) -> Result<Vec<f32>, String> {
        decodrs_api::Forward::accept_draft(self)
    }
    fn reject(&mut self) {
        decodrs_api::Forward::reject_draft(self)
    }
    fn snapshot(&mut self) -> u64 {
        decodrs_api::Forward::snapshot(self).unwrap()
    }
    fn restore(&mut self, id: u64) -> Result<(), String> {
        decodrs_api::Forward::restore(self, id)
    }
    fn reset(&mut self) {
        decodrs_api::Forward::reset(self)
    }
    fn n_past(&self) -> usize {
        decodrs_api::Forward::n_past(self)
    }
    fn decode_pass(&mut self, on: bool) {
        self.set_decode_pass(on).unwrap()
    }
    fn has_head(&self) -> bool {
        self.has_draft_head()
    }
}

/// Two models of the same file on backend `mk`.
fn pair<B: Backend + Send>(file: &TempModel, mk: &dyn Fn() -> B, n_ctx: usize) -> (GpuModel<B>, GpuModel<B>) {
    (load(file, mk(), n_ctx), load(file, mk(), n_ctx))
}

/// The logits of plain one-token passes over `seq` (after `prefix` in one call).
fn plain_logits(m: &mut dyn Go, prefix: &[u32], seq: &[u32]) -> Vec<Vec<f32>> {
    m.reset();
    if !prefix.is_empty() {
        m.eval(prefix);
    }
    seq.iter().map(|t| m.eval(&[*t])).collect()
}

fn drafted_equals_plain<B: Backend + Send>(mk: &dyn Fn() -> B, what: &str) {
    let file = model(31);
    let (mut a, mut b) = pair(&file, mk, 64);
    assert!(a.has_head());
    for (case, n_prefix) in [(0u64, 0usize), (1, 1), (2, 5), (3, 11)] {
        let prefix = toks(n_prefix, 40 + case);
        let seq = toks(26, 50 + case);
        let want = plain_logits(&mut b, &prefix, &seq);
        a.reset();
        if !prefix.is_empty() {
            a.eval(&prefix);
        }
        // a pattern of accepted (right guess), rejected (wrong guess) and
        // plain steps, with the head asked for its guess on some of them
        let mut rng = Rng(60 + case);
        let mut i = 0;
        let (mut accepted, mut rejected) = (0, 0);
        while i < seq.len() {
            let roll = rng.next() % 10;
            if roll % 3 == 0 {
                let _ = a.draft(seq[i]);
            }
            if roll < 2 || i + 1 == seq.len() {
                let l = a.eval(&[seq[i]]);
                assert_eq!(bits(&l), bits(&want[i]), "{what} case {case}: plain step at {i}");
                i += 1;
            } else if roll < 6 {
                let l = a.eval_draft(seq[i], seq[i + 1]);
                assert_eq!(bits(&l), bits(&want[i]), "{what} case {case}: first token of an accepted draft pass at {i}");
                let l = a.accept();
                assert_eq!(bits(&l), bits(&want[i + 1]), "{what} case {case}: accepted draft at {}", i + 1);
                accepted += 1;
                i += 2;
            } else {
                let wrong = (seq[i + 1] + 1 + rng.next() % 5) % VOCAB as u32;
                let l = a.eval_draft(seq[i], wrong);
                assert_eq!(bits(&l), bits(&want[i]), "{what} case {case}: first token of a rejected draft pass at {i}");
                if roll == 9 {
                    // left unresolved: the next call rejects it
                } else {
                    a.reject();
                }
                rejected += 1;
                i += 1;
            }
            assert_eq!(a.n_past(), n_prefix + i);
        }
        assert!(accepted >= 3 && rejected >= 3, "{what} case {case}: {accepted} accepted, {rejected} rejected");
        assert!(a.try_accept().is_err(), "nothing is pending");
    }
}

#[test]
fn drafted_passes_equal_one_token_passes_bitwise() {
    each_backend_typed(&mut |what, be| match be {
        Be::Cpu => drafted_equals_plain(&CpuBackend::new, what),
        Be::Nv => drafted_equals_plain(&|| NvBackend::new().unwrap(), what),
        Be::Nv2 => drafted_equals_plain(&|| Nv2Backend::new().unwrap(), what),
    });
}

enum Be {
    Cpu,
    Nv,
    /// two NVIDIA devices, the layers split between them
    Nv2,
}
fn each_backend_typed(f: &mut dyn FnMut(&str, Be)) {
    f("cpu backend", Be::Cpu);
    if NvBackend::try_new().is_some() {
        f("nv backend", Be::Nv);
    }
    if Nv2Backend::try_new().is_some() {
        f("nv2 backend", Be::Nv2);
    }
}

/// The two-device backend runs the single-device kernels, so wherever the
/// layers are split it must give the single-device logits and drafts bit for
/// bit: prefill over several chunks, draft passes accepted and rejected.
#[test]
fn two_device_backend_equals_one_device_bitwise() {
    if Nv2Backend::try_new().is_none() {
        return;
    }
    let file = model(33);
    let mut one = load(&file, NvBackend::new().unwrap(), 64);
    for split in [0.0f32, 0.3, 0.5, 0.7, 1.0] {
        let what = format!("nv2 split {split}");
        let mut two = load(&file, Nv2Backend::with_options(Nv2Options { split, ..Default::default() }).unwrap(), 64);
        let prefix = toks(19, 70); // three chunks of 8
        let seq = toks(24, 71);
        let want = plain_logits(&mut one, &prefix, &seq);
        two.reset();
        assert_eq!(bits(&Go::eval(&mut two, &prefix)), bits(&{
            Go::reset(&mut one);
            Go::eval(&mut one, &prefix)
        }), "{what}: prefill");
        let mut i = 0;
        while i + 1 < seq.len() {
            // the head's own guess after the same history
            if i % 5 == 0 {
                assert_eq!(Go::draft_logits(&mut two, seq[i]).map(|d| (d.0, bits(&d.1))), Go::draft_logits(&mut one, seq[i]).map(|d| (d.0, bits(&d.1))), "{what}: draft at {i}");
            }
            let l = Go::eval(&mut one, &[seq[i]]);
            assert_eq!(bits(&l), bits(&want[i]));
            if i % 3 == 2 {
                let l = Go::eval_draft(&mut two, seq[i], (seq[i + 1] + 1) % VOCAB as u32);
                assert_eq!(bits(&l), bits(&want[i]), "{what}: rejected draft pass at {i}");
                Go::reject(&mut two);
                i += 1;
            } else {
                let l = Go::eval_draft(&mut two, seq[i], seq[i + 1]);
                assert_eq!(bits(&l), bits(&want[i]), "{what}: accepted draft pass at {i}");
                assert_eq!(bits(&Go::accept(&mut two)), bits(&want[i + 1]), "{what}: accepted draft at {}", i + 1);
                let l = Go::eval(&mut one, &[seq[i + 1]]);
                assert_eq!(bits(&l), bits(&want[i + 1]));
                i += 2;
            }
        }
        if split > 0.0 && split < 1.0 {
            let st = two.backend_mut().take_stats();
            assert!(st.peer_copies > 0, "{what}: the pass must cross devices");
        }
    }
}

fn state_at_rest<B: Backend + Send>(mk: &dyn Fn() -> B, what: &str) {
    let file = model(32);
    let (mut a, mut b) = pair(&file, mk, 64);
    let seq = toks(30, 70);
    let want = plain_logits(&mut b, &[], &seq);
    // token i evaluated by a draft pass whose guess is accepted, then ...
    a.reset();
    a.eval(&seq[..3]);
    assert_eq!(bits(&a.eval_draft(seq[3], seq[4])), bits(&want[3]));
    assert_eq!(bits(&a.accept()), bits(&want[4]));
    // ... a snapshot (the accepted draft is folded in first) ...
    let snap5 = a.snapshot();
    // ... a general pass of 6 tokens (a prefill chunk) ...
    let l = a.eval(&seq[5..11]);
    assert_eq!(a.n_past(), 11);
    // the general pass runs the batch kernels (f16 activations on the NVIDIA
    // backend at >= 4 tokens), so compare it with the same pass on a model
    // that reached position 5 by one-token passes
    b.reset();
    b.eval(&seq[..3]);
    b.eval(&[seq[3]]);
    b.eval(&[seq[4]]);
    let lb = b.eval(&seq[5..11]);
    assert_eq!(bits(&l), bits(&lb), "{what}: a general pass after an accepted draft");
    // ... decode on, with drafts
    assert_eq!(bits(&a.eval_draft(seq[11], seq[12])), bits(&b.eval(&[seq[11]])));
    assert_eq!(bits(&a.accept()), bits(&b.eval(&[seq[12]])));
    a.eval_draft(seq[13], 0);
    // restore drops the pending draft and the unfolded one alike
    a.restore(snap5).unwrap();
    assert_eq!(a.n_past(), 5);
    for i in 5..12 {
        assert_eq!(bits(&a.eval(&[seq[i]])), bits(&want[i]), "{what}: step {i} after restoring a snapshot taken behind an accepted draft");
    }
    // reset with an accepted draft outstanding
    a.eval_draft(seq[12], seq[13]);
    a.accept();
    a.reset();
    assert_eq!(a.n_past(), 0);
    for i in 0..6 {
        assert_eq!(bits(&a.eval(&[seq[i]])), bits(&want[i]), "{what}: step {i} after reset");
    }
    // sparse logits are the dense ones
    a.reset();
    a.eval(&seq[..2]);
    let dense = want[2].clone();
    match a.eval_k(&[seq[2]], 5) {
        Logits::Sparse(c) => {
            assert!(c.len() >= 5);
            let mut order: Vec<usize> = (0..VOCAB).collect();
            order.sort_by(|x, y| dense[*y].total_cmp(&dense[*x]).then(x.cmp(y)));
            for id in &order[..5] {
                assert!(c.iter().any(|(i, v)| *i as usize == *id && v.to_bits() == dense[*id].to_bits()), "{what}: best-5 member {id} missing or changed");
            }
        }
        Logits::Dense(l) => assert_eq!(bits(&l), bits(&dense)),
    }
}

#[test]
fn snapshot_restore_reset_and_prefill_around_drafts() {
    each_backend_typed(&mut |what, be| match be {
        Be::Cpu => state_at_rest(&CpuBackend::new, what),
        Be::Nv => state_at_rest(&|| NvBackend::new().unwrap(), what),
        Be::Nv2 => state_at_rest(&|| Nv2Backend::new().unwrap(), what),
    });
}

fn decode_vs_general<B: Backend + Send>(mk: &dyn Fn() -> B, what: &str) {
    let file = model(33);
    let (mut a, mut b) = pair(&file, mk, 48);
    b.decode_pass(false);
    let seq = toks(20, 80);
    for (i, t) in seq.iter().enumerate() {
        let (la, lb) = (a.eval(&[*t]), b.eval(&[*t]));
        assert_eq!(bits(&la), bits(&lb), "{what}: decode pass vs general pass, token {i}");
    }
    // with the decode pass off there is no drafting, and eval_draft is a plain eval
    assert_eq!(b.draft(seq[0]), None);
    let la = a.eval(&[5]);
    let lb = b.eval_draft(5, 7);
    assert_eq!(bits(&la), bits(&lb));
    assert!(b.try_accept().is_err());
}

#[test]
fn decode_pass_equals_general_pass_bitwise() {
    each_backend_typed(&mut |what, be| match be {
        Be::Cpu => decode_vs_general(&CpuBackend::new, what),
        Be::Nv => decode_vs_general(&|| NvBackend::new().unwrap(), what),
        Be::Nv2 => decode_vs_general(&|| Nv2Backend::new().unwrap(), what),
    });
}

/// Largest |a - b| relative to the spread of b.
fn rel_diff(a: &[f32], b: &[f32]) -> f32 {
    let spread = b.iter().cloned().fold(f32::MIN, f32::max) - b.iter().cloned().fold(f32::MAX, f32::min);
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max) / spread.max(1e-9)
}

fn head_vs_reference<B: Backend + Send>(mk: &dyn Fn() -> B, what: &str, tol: f32) {
    let file = model(34);
    let cpu = CpuModel::load(&file.0).unwrap();
    let head = CpuMtp::load(&cpu).unwrap().expect("the test model has a draft block");
    let e = cpu.hparams().n_embd;
    let seq = toks(24, 90);
    // reference: trunk hidden states of every position, the head's rows and logits
    let h = cpu.eval_hidden(&mut cpu.new_state(), &seq);
    let h_prev = |p: usize| if p == 0 { vec![0.0; e] } else { h[(p - 1) * e..p * e].to_vec() };
    let mut st = MtpState::default();
    let want: Vec<Vec<f32>> = (0..seq.len()).map(|p| head.eval(&cpu, &mut st, &[seq[p]], &h_prev(p), true).unwrap()).collect();

    // the three ways tokens reach the model; position 8 on is drafted from
    for (path, n_prefill) in [("prefill of 8", 8usize), ("prefill of 3, then one-token passes", 3), ("one-token passes", 0)] {
        let mut m = load(&file, mk(), 40);
        if n_prefill > 0 {
            m.eval(&seq[..n_prefill]);
        }
        for t in &seq[n_prefill..8] {
            m.eval(&[*t]);
        }
        let mut worst = 0f32;
        let mut p = 8;
        let mut step = 0;
        while p + 1 < seq.len() {
            let (d, l) = m.draft_logits(seq[p]).expect("draft");
            let r = rel_diff(&l, &want[p]);
            worst = worst.max(r);
            assert!(r < tol, "{what}, {path}: draft logits at position {p} differ by {r:.3e} x spread");
            assert_eq!(d, argmax(&l), "{what}: the draft is the arg-max of the head's logits");
            // teacher forced: accept (as if the guess were right), reject, or a plain pass
            match step % 3 {
                0 => {
                    m.eval_draft(seq[p], seq[p + 1]);
                    m.accept();
                    p += 2;
                }
                1 => {
                    m.eval_draft(seq[p], (seq[p + 1] + 1) % VOCAB as u32);
                    m.reject();
                    p += 1;
                }
                _ => {
                    m.eval(&[seq[p]]);
                    p += 1;
                }
            }
            step += 1;
        }
        eprintln!("{what}, {path}: worst draft-logit difference {worst:.2e} x spread");
    }
}

/// The device head against `CpuMtp`. The oracle backend differs from the
/// reference only by f32 summation order and the f16 KV cache (the trunk's
/// and the head's): 2e-2 of the logit spread, as for the trunk in
/// `gpu_synthetic.rs`. The NVIDIA backend adds the f16 activations of the
/// 8-token prefill pass.
#[test]
fn draft_head_matches_cpu_reference() {
    each_backend_typed(&mut |what, be| match be {
        Be::Cpu => head_vs_reference(&CpuBackend::new, what, 2e-2),
        Be::Nv => head_vs_reference(&|| NvBackend::new().unwrap(), what, 3e-2),
        Be::Nv2 => head_vs_reference(&|| Nv2Backend::new().unwrap(), what, 3e-2),
    });
}

fn limits_and_snapshots<B: Backend + Send>(mk: &dyn Fn() -> B, what: &str) {
    let file = model(35);
    let mut m = load(&file, mk(), 12);
    let seq = toks(12, 100);
    m.eval(&seq[..6]);
    let deep = m.snapshot(); // position 6
    m.reset();
    m.eval(&seq[..4]);
    // a rejected draft leaves its KV rows at position 5: the deeper snapshot
    // cannot be restored until that position is evaluated again
    m.eval_draft(seq[4], (seq[5] + 1) % VOCAB as u32);
    m.reject();
    assert!(m.restore(deep).is_err(), "{what}: a snapshot beyond a rejected draft's rows must not restore");
    // ... and a second rejected draft further down does not make the model
    // forget the first one's rows
    let shallow = m.snapshot(); // position 5, taken before the rows at 5 are fixed
    m.restore(shallow).unwrap();
    m.reset();
    m.eval(&seq[..2]);
    m.eval_draft(seq[2], (seq[3] + 1) % VOCAB as u32);
    m.reject();
    m.eval(&seq[3..5]);
    assert!(m.restore(deep).is_err(), "{what}: position 5 still holds the first rejected draft");
    m.eval(&[seq[5]]);
    m.restore(deep).unwrap();
    assert_eq!(m.n_past(), 6);
    // no room for two more tokens: no draft, and eval_draft refuses
    m.eval(&seq[6..10]);
    assert!(m.draft(seq[10]).is_some(), "{what}: positions 10 and 11 fit");
    m.eval(&[seq[10]]);
    assert_eq!(m.draft(seq[11]), None, "{what}: only one position left");
    assert!(decodrs_api::Forward::eval_draft(&mut m, seq[11], 0).is_err());
    m.eval(&[seq[11]]);
    assert_eq!(m.n_past(), 12);

    // a model loaded without the head: no drafts, same logits
    let mut plain = GpuModel::load_with(&file.0, mk(), GpuOptions { chunk: 8, mtp: false, ..GpuOptions::new(12) }).unwrap();
    assert!(!plain.has_head());
    assert_eq!(plain.draft(3), None);
    m.reset();
    for t in &seq[..5] {
        assert_eq!(bits(&m.eval(&[*t])), bits(&plain.eval(&[*t])), "{what}: with and without the draft head");
    }
    // ... and it can still run draft passes on guesses from elsewhere
    assert_eq!(bits(&plain.eval_draft(seq[5], seq[6])), bits(&m.eval(&[seq[5]])));
    assert_eq!(bits(&plain.accept()), bits(&m.eval(&[seq[6]])));
}

#[test]
fn context_limit_snapshots_and_headless_model() {
    each_backend_typed(&mut |what, be| match be {
        Be::Cpu => limits_and_snapshots(&CpuBackend::new, what),
        Be::Nv => limits_and_snapshots(&|| NvBackend::new().unwrap(), what),
        Be::Nv2 => limits_and_snapshots(&|| Nv2Backend::new().unwrap(), what),
    });
}

/// The plan accounts for the head: the table that moved to the host, the
/// head's matrices, its KV rows and the hidden state in every snapshot.
#[test]
fn memory_plan_with_draft_head() {
    let file = model(36);
    let g = decodrs_gguf::GgufFile::open(&file.0).unwrap();
    let hp = decodrs_model::Hparams::from_gguf(&g).unwrap();
    let with = decodrs_model::mem_plan_with(&g, &hp, 8, true);
    let without = decodrs_model::mem_plan_with(&g, &hp, 8, false);
    assert_eq!(without.mtp, 0);
    assert!(with.mtp > 0);
    assert_eq!(with.per_ctx_token, without.per_ctx_token + 2 * KV_W * 2);
    assert_eq!(with.state, without.state + E * 4);
    let embd = g.tensor("token_embd.weight").unwrap().nbytes as usize;
    assert_eq!(with.weights, without.weights - embd);
    let m = load(&file, CpuBackend::new(), 20);
    assert_eq!(m.mem_plan(), &with);
    // (the report also counts the Hadamard sign vectors, which are metadata)
    assert_eq!(m.load_report().weights, with.weights + with.mtp + (E + FF) * 4, "every planned byte of weights is uploaded");
    assert_eq!(m.bytes_per_snapshot(), with.state);
}


/// The wide pass (up to three chained drafts per pass, `gpu/wide.rs`) gives
/// the logits of plain one-token passes bit for bit, whatever is accepted,
/// and leaves the state at rest of plain decoding when something else
/// (a plain step, a two-token draft pass, a snapshot) comes in between.
fn wide_equals_plain<B: Backend + Send>(mk: &dyn Fn() -> B, what: &str) {
    use decodrs_api::Forward;
    let file = model(34);
    let mut a = GpuModel::load_with(&file.0, mk(), GpuOptions { chunk: 8, wide: true, ..GpuOptions::new(96) }).unwrap();
    let mut b = load(&file, mk(), 96);
    assert_eq!(Forward::max_drafts(&a), 3, "{what}");
    assert_eq!(Forward::max_drafts(&b), 1, "{what}");
    let dense = |l: Logits| match l {
        Logits::Dense(v) => v,
        Logits::Sparse(_) => panic!("asked for every logit"),
    };
    let mut hist = [0usize; 4];
    for (case, n_prefix) in [(0u64, 0usize), (1, 3), (2, 13)] {
        let prefix = toks(n_prefix, 140 + case);
        let seq = toks(70, 150 + case);
        let want = plain_logits(&mut b, &prefix, &seq);
        Go::reset(&mut a);
        if !prefix.is_empty() {
            Go::eval(&mut a, &prefix);
        }
        let mut rng = Rng(160 + case);
        let mut i = 0;
        let mut snap = None;
        while i + 4 < seq.len() {
            let roll = rng.next() % 12;
            if roll == 0 {
                let l = Go::eval(&mut a, &[seq[i]]);
                assert_eq!(bits(&l), bits(&want[i]), "{what} case {case}: plain step at {i}");
                i += 1;
                continue;
            }
            if roll == 1 {
                let l = Go::eval_draft(&mut a, seq[i], seq[i + 1]);
                assert_eq!(bits(&l), bits(&want[i]), "{what} case {case}: two-token pass at {i}");
                assert_eq!(bits(&Go::accept(&mut a)), bits(&want[i + 1]), "{what} case {case}: two-token pass at {i}");
                i += 2;
                continue;
            }
            if roll == 2 && snap.is_none() {
                snap = Some((Go::snapshot(&mut a), i));
            }
            let n = 1 + (rng.next() % 3) as usize;
            let got = Forward::draft_n(&mut a, seq[i], n).unwrap();
            assert_eq!(got.len(), n, "{what} case {case}: drafts at {i}");
            // the chain to verify: right for `k` tokens, then wrong
            let k = (rng.next() % (n as u32 + 1)) as usize;
            let chain: Vec<u32> = (0..n).map(|j| if j < k { seq[i + 1 + j] } else { (seq[i + 1 + j] + 1) % VOCAB as u32 }).collect();
            let l = dense(Forward::eval_drafts_k(&mut a, seq[i], &chain, 0).unwrap());
            assert_eq!(bits(&l), bits(&want[i]), "{what} case {case}: first token of a wide pass at {i} ({n} drafts)");
            for j in 0..k {
                let l = dense(Forward::accept_draft_k(&mut a, 0).unwrap());
                assert_eq!(bits(&l), bits(&want[i + 1 + j]), "{what} case {case}: accepted draft {j} of {n} at {i}");
            }
            if k < n && roll % 2 == 0 {
                Go::reject(&mut a);
            }
            hist[k] += 1;
            i += 1 + k;
            assert_eq!(Go::n_past(&a), n_prefix + i);
        }
        // the state at rest: plain steps to the end, then back to a snapshot
        while i < seq.len() {
            let l = Go::eval(&mut a, &[seq[i]]);
            assert_eq!(bits(&l), bits(&want[i]), "{what} case {case}: plain tail at {i}");
            i += 1;
        }
        if let Some((id, at)) = snap {
            if Go::restore(&mut a, id).is_ok() {
                let l = Go::eval(&mut a, &[seq[at]]);
                assert_eq!(bits(&l), bits(&want[at]), "{what} case {case}: after restoring the snapshot at {at}");
            }
            Forward::drop_snapshot(&mut a, id);
        }
    }
    assert!(hist.iter().all(|h| *h >= 3), "{what}: accepted counts {hist:?}");
}

#[test]
fn wide_passes_equal_one_token_passes_bitwise() {
    each_backend_typed(&mut |what, be| match be {
        Be::Cpu => wide_equals_plain(&CpuBackend::new, what),
        Be::Nv => wide_equals_plain(&|| NvBackend::new().unwrap(), what),
        Be::Nv2 => {
            wide_equals_plain(&|| Nv2Backend::new().unwrap(), what);
            let twin = || Nv2Backend::with_options(Nv2Options { replicate: true, ..Default::default() }).unwrap();
            wide_equals_plain(&twin, "nv2 backend, replicated weights");
        }
    });
}

/// A block-quantised (Q5_K / Q6_K) trunk with an MTP block sharing
/// `token_embd.weight` (matching Qwen3.5 / VIGOR-27B Q5_K_M layout).
fn kquant_model(seed: u64) -> TempModel {
    let mut rng = Rng(seed);
    let mut b = Builder::default();
    let u = |b: &mut Builder, k: &str, v: usize| b.kv(&format!("qwen35.{k}"), Kv::U32(v as u32));
    b.kv("general.architecture", Kv::Str("qwen35".into()));
    u(&mut b, "block_count", N_LAYER + 1);
    u(&mut b, "nextn_predict_layers", 1);
    u(&mut b, "context_length", 4096);
    u(&mut b, "embedding_length", E);
    u(&mut b, "feed_forward_length", FF);
    u(&mut b, "attention.head_count", NH);
    u(&mut b, "attention.head_count_kv", NKV);
    u(&mut b, "attention.key_length", HD);
    u(&mut b, "attention.value_length", HD);
    u(&mut b, "rope.dimension_count", 16);
    u(&mut b, "ssm.conv_kernel", 4);
    u(&mut b, "ssm.state_size", GD);
    u(&mut b, "ssm.group_count", GNK);
    u(&mut b, "ssm.time_step_rank", GNV);
    u(&mut b, "ssm.inner_size", VALUE);
    u(&mut b, "full_attention_interval", 4);
    b.kv("qwen35.rope.dimension_sections", Kv::I32Arr(vec![3, 3, 2, 0]));
    b.kv("qwen35.rope.freq_base", Kv::F32(10000.0));
    b.kv("qwen35.attention.layer_norm_rms_epsilon", Kv::F32(1e-6));
    b.kv("tokenizer.ggml.add_bos_token", Kv::Bool(false));

    let gain = |rng: &mut Rng, n: usize| -> Vec<f32> { (0..n).map(|_| 1.0 + 0.3 * rng.uniform()).collect() };
    q5_k(&mut b, "token_embd.weight", E, VOCAB, &mut rng);
    q6k(&mut b, "output.weight", E, VOCAB, &mut rng);
    b.f32_tensor("output_norm.weight", &[E], &gain(&mut rng, E));
    for il in 0..N_LAYER {
        let n = |s: &str| format!("blk.{il}.{s}");
        if (il + 1) % 4 == 0 {
            q5_k(&mut b, &n("attn_q.weight"), E, 2 * ATTN_W, &mut rng);
            q5_k(&mut b, &n("attn_k.weight"), E, KV_W, &mut rng);
            q6k(&mut b, &n("attn_v.weight"), E, KV_W, &mut rng);
            q5_k(&mut b, &n("attn_output.weight"), ATTN_W, E, &mut rng);
            b.f32_tensor(&n("attn_q_norm.weight"), &[HD], &gain(&mut rng, HD));
            b.f32_tensor(&n("attn_k_norm.weight"), &[HD], &gain(&mut rng, HD));
        } else {
            q5_k(&mut b, &n("attn_qkv.weight"), E, CONV, &mut rng);
            q5_k(&mut b, &n("attn_gate.weight"), E, VALUE, &mut rng);
            q5_k(&mut b, &n("ssm_out.weight"), VALUE, E, &mut rng);
            q5_k(&mut b, &n("ssm_alpha.weight"), E, GNV, &mut rng);
            q5_k(&mut b, &n("ssm_beta.weight"), E, GNV, &mut rng);
            b.f32_tensor(&n("ssm_conv1d.weight"), &[4, CONV], &rng.vec(4 * CONV, 0.7));
            b.f32_tensor(&n("ssm_dt.bias"), &[GNV], &rng.vec(GNV, 1.0));
            let a: Vec<f32> = (0..GNV).map(|_| -(0.2 + rng.uniform().abs())).collect();
            b.f32_tensor(&n("ssm_a"), &[GNV], &a);
            b.f32_tensor(&n("ssm_norm.weight"), &[GD], &gain(&mut rng, GD));
        }
        q5_k(&mut b, &n("ffn_gate.weight"), E, FF, &mut rng);
        q5_k(&mut b, &n("ffn_up.weight"), E, FF, &mut rng);
        q6k(&mut b, &n("ffn_down.weight"), FF, E, &mut rng);
        b.f32_tensor(&n("attn_norm.weight"), &[E], &gain(&mut rng, E));
        b.f32_tensor(&n("post_attention_norm.weight"), &[E], &gain(&mut rng, E));
    }
    // ---- the MTP draft block (no nextn.embed_tokens: shares token_embd.weight)
    let n = |s: &str| format!("blk.{N_LAYER}.{s}");
    q5_k(&mut b, &n("nextn.eh_proj.weight"), 2 * E, E, &mut rng);
    q5_k(&mut b, &n("attn_q.weight"), E, 2 * ATTN_W, &mut rng);
    q5_k(&mut b, &n("attn_output.weight"), ATTN_W, E, &mut rng);
    q5_k(&mut b, &n("ffn_gate.weight"), E, FF, &mut rng);
    q5_k(&mut b, &n("ffn_up.weight"), E, FF, &mut rng);
    q6k(&mut b, &n("ffn_down.weight"), FF, E, &mut rng);
    q5_k(&mut b, &n("attn_k.weight"), E, KV_W, &mut rng);
    q6k(&mut b, &n("attn_v.weight"), E, KV_W, &mut rng);
    for s in ["attn_norm.weight", "post_attention_norm.weight", "nextn.enorm.weight", "nextn.hnorm.weight", "nextn.shared_head_norm.weight"] {
        b.f32_tensor(&n(s), &[E], &gain(&mut rng, E));
    }
    b.f32_tensor(&n("attn_q_norm.weight"), &[HD], &gain(&mut rng, HD));
    b.f32_tensor(&n("attn_k_norm.weight"), &[HD], &gain(&mut rng, HD));
    TempModel(b.write(&format!("kquant-draft-{seed}")))
}

#[test]
fn kquant_mtp_matches_cpu_reference() {
    use decodrs_api::Forward;
    let file = kquant_model(41);
    let cpu = CpuModel::load(&file.0).unwrap();
    let head = CpuMtp::load(&cpu).unwrap().expect("kquant draft head");
    let mut cst = cpu.new_state();
    let mut mst = MtpState::default();
    let mut gm = GpuModel::load_with(&file.0, CpuBackend::new(), GpuOptions { chunk: 8, ..GpuOptions::new(64) }).unwrap();
    assert!(!gm.is_ptq());
    assert!(gm.has_draft_head());
    assert_eq!(Forward::max_drafts(&gm), decodrs_model::gpu::MAX_LOGIT_ROWS - 1);

    // Prefill a chunk then compare MTP draft logits step-by-step against CpuMtp
    let prompt = toks(6, 410);
    let mut h_prev = vec![0f32; E];
    let mut cpu_h = Vec::new();
    cpu.eval_traced(&mut cst, &prompt, &mut |it| {
        if it.layer.is_none() && it.name == "result_norm" {
            cpu_h = it.data.to_vec();
        }
    });
    let mut prev_all = Vec::with_capacity(prompt.len() * E);
    prev_all.extend_from_slice(&h_prev);
    prev_all.extend_from_slice(&cpu_h[..(prompt.len() - 1) * E]);
    head.eval(&cpu, &mut mst, &prompt, &prev_all, false);
    h_prev.copy_from_slice(&cpu_h[(prompt.len() - 1) * E..]);

    Forward::eval(&mut gm, &prompt).unwrap();
    let steps = toks(5, 411);
    for &t in &steps {
        let cpu_logits = head.eval(&cpu, &mut mst, &[t], &h_prev, true).unwrap();
        let cpu_draft = argmax(&cpu_logits);
        let (gpu_draft, gpu_logits) = gm.draft_with_logits(t).unwrap().expect("draft");
        let max_diff = cpu_logits.iter().zip(&gpu_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 5e-2, "kquant MTP logits max_diff {max_diff} (cpu_draft {cpu_draft}, gpu_draft {gpu_draft})");
        assert_eq!(gpu_draft, cpu_draft, "kquant MTP draft token mismatch");
        cpu.eval_traced(&mut cst, &[t], &mut |it| {
            if it.layer.is_none() && it.name == "result_norm" {
                h_prev = it.data.to_vec();
            }
        });
        Forward::eval(&mut gm, &[t]).unwrap();
    }
}

fn kspec_equals_plain<B: Backend + Send>(mk: &dyn Fn() -> B, what: &str, tol: f32) {
    use decodrs_api::Forward;
    let file = kquant_model(42);
    let mut a = GpuModel::load_with(&file.0, mk(), GpuOptions { chunk: 16, ..GpuOptions::new(96) }).unwrap();
    let mut b = GpuModel::load_with(&file.0, mk(), GpuOptions { chunk: 16, mtp: false, ..GpuOptions::new(96) }).unwrap();
    assert_eq!(Forward::max_drafts(&a), decodrs_model::gpu::MAX_LOGIT_ROWS - 1, "{what}");
    assert_eq!(Forward::max_drafts(&b), 0, "{what}");
    let dense = |l: Logits| match l {
        Logits::Dense(v) => v,
        Logits::Sparse(_) => panic!("asked for every logit"),
    };
    let check = |got: &[f32], want: &[f32], msg: &str| {
        if tol == 0.0 {
            assert_eq!(bits(got), bits(want), "{msg}");
        } else {
            let d = got.iter().zip(want).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            assert!(d <= tol, "{msg}: max diff {d} > {tol}");
            assert_eq!(argmax(got), argmax(want), "{msg}: argmax mismatch");
        }
    };
    let mut hist = [0usize; 5];
    for (case, n_prefix) in [(0u64, 0usize), (1, 3), (2, 13)] {
        let prefix = toks(n_prefix, 240 + case);
        let seq = toks(55, 250 + case);
        let want = plain_logits(&mut b, &prefix, &seq);
        Go::reset(&mut a);
        if !prefix.is_empty() {
            Go::eval(&mut a, &prefix);
        }
        let mut rng = Rng(260 + case);
        let mut i = 0;
        let mut snap = None;
        while i + 5 < seq.len() {
            let roll = rng.next() % 12;
            if roll == 0 {
                let l = Go::eval(&mut a, &[seq[i]]);
                check(&l, &want[i], &format!("{what} case {case}: plain step at {i}"));
                i += 1;
                continue;
            }
            if roll == 1 {
                let l = Go::eval_draft(&mut a, seq[i], seq[i + 1]);
                check(&l, &want[i], &format!("{what} case {case}: 1-draft pass at {i}"));
                check(&Go::accept(&mut a), &want[i + 1], &format!("{what} case {case}: 1-draft accept at {i}"));
                i += 2;
                continue;
            }
            if roll == 2 && snap.is_none() {
                snap = Some((Go::snapshot(&mut a), i));
            }
            let n = 1 + (rng.next() % 4) as usize;
            let got = Forward::draft_n(&mut a, seq[i], n).unwrap();
            assert_eq!(got.len(), n, "{what} case {case}: drafts at {i}");
            let k = (rng.next() % (n as u32 + 1)) as usize;
            let chain: Vec<u32> = (0..n).map(|j| if j < k { seq[i + 1 + j] } else { (seq[i + 1 + j] + 1) % VOCAB as u32 }).collect();
            let l = dense(Forward::eval_drafts_k(&mut a, seq[i], &chain, 0).unwrap());
            check(&l, &want[i], &format!("{what} case {case}: kspec token at {i} ({n} drafts)"));
            for j in 0..k {
                let l = dense(Forward::accept_draft_k(&mut a, 0).unwrap());
                check(&l, &want[i + 1 + j], &format!("{what} case {case}: kspec accept {j}/{n} at {i}"));
            }
            if k < n && roll % 2 == 0 {
                Go::reject(&mut a);
            }
            hist[k] += 1;
            i += 1 + k;
            assert_eq!(Go::n_past(&a), n_prefix + i);
        }
        while i < seq.len() {
            let l = Go::eval(&mut a, &[seq[i]]);
            check(&l, &want[i], &format!("{what} case {case}: plain tail at {i}"));
            i += 1;
        }
        if let Some((id, at)) = snap {
            if Go::restore(&mut a, id).is_ok() {
                let l = Go::eval(&mut a, &[seq[at]]);
                check(&l, &want[at], &format!("{what} case {case}: after restore at {at}"));
            }
            Forward::drop_snapshot(&mut a, id);
        }
    }
    assert!(hist.iter().all(|h| *h >= 2), "{what}: accepted counts {hist:?}");
}

#[test]
fn kquant_mtp_speculative_equals_plain() {
    each_backend_typed(&mut |what, be| match be {
        Be::Cpu => kspec_equals_plain(&CpuBackend::new, what, 0.0),
        Be::Nv => kspec_equals_plain(&|| NvBackend::new().unwrap(), what, 2e-2),
        Be::Nv2 => kspec_equals_plain(&|| Nv2Backend::new().unwrap(), what, 2e-2),
    });
}

/// Synthetic Q5_K/Q6_K model sized to trigger symmetric 2-GPU TP=2
/// (`nk=8, nv=24 (rep=3), d=64 -> nk/2 * d = 256`; `nh=8, nkv=2, hd=64 -> nh/2 * hd = 256`;
/// `n_ff=512 = 2 * 256`).
fn tp2_kquant_model(seed: u64) -> TempModel {
    const TE: usize = 256;
    const TFF: usize = 512;
    const TNH: usize = 8;
    const TNKV: usize = 2;
    const THD: usize = 64;
    const TATTN: usize = TNH * THD;
    const TKV: usize = TNKV * THD;
    const TGNK: usize = 8;
    const TGNV: usize = 24;
    const TGD: usize = 64;
    const TVAL: usize = TGNV * TGD;
    const TCONV: usize = 2 * TGNK * TGD + TVAL;
    const TVOCAB: usize = 128;
    const TLAYERS: usize = 4;

    let mut rng = Rng(seed);
    let mut b = Builder::default();
    let u = |b: &mut Builder, k: &str, v: usize| b.kv(&format!("qwen35.{k}"), Kv::U32(v as u32));
    b.kv("general.architecture", Kv::Str("qwen35".into()));
    u(&mut b, "context_length", 128);
    u(&mut b, "embedding_length", TE);
    u(&mut b, "block_count", TLAYERS + 1);
    u(&mut b, "nextn_predict_layers", 1);
    u(&mut b, "feed_forward_length", TFF);
    u(&mut b, "attention.head_count", TNH);
    u(&mut b, "attention.head_count_kv", TNKV);
    u(&mut b, "attention.key_length", THD);
    u(&mut b, "attention.value_length", THD);
    u(&mut b, "rope.dimension_count", 16);
    u(&mut b, "ssm.conv_kernel", 4);
    u(&mut b, "ssm.state_size", TGD);
    u(&mut b, "ssm.group_count", TGNK);
    u(&mut b, "ssm.time_step_rank", TGNV);
    u(&mut b, "ssm.inner_size", TVAL);
    u(&mut b, "full_attention_interval", 4);
    b.kv("qwen35.rope.dimension_sections", Kv::I32Arr(vec![3, 3, 2, 0]));
    b.kv("qwen35.rope.freq_base", Kv::F32(10000.0));
    b.kv("qwen35.attention.layer_norm_rms_epsilon", Kv::F32(1e-6));
    b.kv("tokenizer.ggml.add_bos_token", Kv::Bool(false));

    let gain = |rng: &mut Rng, n: usize| -> Vec<f32> { (0..n).map(|_| 1.0 + 0.3 * rng.uniform()).collect() };
    q5_k(&mut b, "token_embd.weight", TE, TVOCAB, &mut rng);
    q6k(&mut b, "output.weight", TE, TVOCAB, &mut rng);
    b.f32_tensor("output_norm.weight", &[TE], &gain(&mut rng, TE));
    for il in 0..TLAYERS {
        let n = |s: &str| format!("blk.{il}.{s}");
        if (il + 1) % 4 == 0 {
            q5_k(&mut b, &n("attn_q.weight"), TE, 2 * TATTN, &mut rng);
            q5_k(&mut b, &n("attn_k.weight"), TE, TKV, &mut rng);
            q6k(&mut b, &n("attn_v.weight"), TE, TKV, &mut rng);
            q5_k(&mut b, &n("attn_output.weight"), TATTN, TE, &mut rng);
            b.f32_tensor(&n("attn_q_norm.weight"), &[THD], &gain(&mut rng, THD));
            b.f32_tensor(&n("attn_k_norm.weight"), &[THD], &gain(&mut rng, THD));
        } else {
            q5_k(&mut b, &n("attn_qkv.weight"), TE, TCONV, &mut rng);
            q5_k(&mut b, &n("attn_gate.weight"), TE, TVAL, &mut rng);
            q5_k(&mut b, &n("ssm_out.weight"), TVAL, TE, &mut rng);
            q5_k(&mut b, &n("ssm_alpha.weight"), TE, TGNV, &mut rng);
            q5_k(&mut b, &n("ssm_beta.weight"), TE, TGNV, &mut rng);
            b.f32_tensor(&n("ssm_conv1d.weight"), &[4, TCONV], &rng.vec(4 * TCONV, 0.7));
            b.f32_tensor(&n("ssm_dt.bias"), &[TGNV], &rng.vec(TGNV, 1.0));
            let a: Vec<f32> = (0..TGNV).map(|_| -(0.2 + rng.uniform().abs())).collect();
            b.f32_tensor(&n("ssm_a"), &[TGNV], &a);
            b.f32_tensor(&n("ssm_norm.weight"), &[TGD], &gain(&mut rng, TGD));
        }
        q5_k(&mut b, &n("ffn_gate.weight"), TE, TFF, &mut rng);
        q5_k(&mut b, &n("ffn_up.weight"), TE, TFF, &mut rng);
        q6k(&mut b, &n("ffn_down.weight"), TFF, TE, &mut rng);
        b.f32_tensor(&n("attn_norm.weight"), &[TE], &gain(&mut rng, TE));
        b.f32_tensor(&n("post_attention_norm.weight"), &[TE], &gain(&mut rng, TE));
    }
    // MTP draft block (shares token_embd.weight)
    let n = |s: &str| format!("blk.{TLAYERS}.{s}");
    q5_k(&mut b, &n("nextn.eh_proj.weight"), 2 * TE, TE, &mut rng);
    q5_k(&mut b, &n("attn_q.weight"), TE, 2 * TATTN, &mut rng);
    q5_k(&mut b, &n("attn_output.weight"), TATTN, TE, &mut rng);
    q5_k(&mut b, &n("ffn_gate.weight"), TE, TFF, &mut rng);
    q5_k(&mut b, &n("ffn_up.weight"), TE, TFF, &mut rng);
    q6k(&mut b, &n("ffn_down.weight"), TFF, TE, &mut rng);
    q5_k(&mut b, &n("attn_k.weight"), TE, TKV, &mut rng);
    q6k(&mut b, &n("attn_v.weight"), TE, TKV, &mut rng);
    for s in ["attn_norm.weight", "post_attention_norm.weight", "nextn.enorm.weight", "nextn.hnorm.weight", "nextn.shared_head_norm.weight"] {
        b.f32_tensor(&n(s), &[TE], &gain(&mut rng, TE));
    }
    b.f32_tensor(&n("attn_q_norm.weight"), &[THD], &gain(&mut rng, THD));
    b.f32_tensor(&n("attn_k_norm.weight"), &[THD], &gain(&mut rng, THD));
    TempModel(b.write(&format!("tp2-kquant-{seed}")))
}

#[test]
fn tp2_kquant_matches_single_gpu_and_cpu() {
    use decodrs_api::Forward;
    let Some(nv2) = Nv2Backend::try_new() else { return };
    let nv1 = NvBackend::new().unwrap();
    let file = tp2_kquant_model(77);
    let opts = GpuOptions { chunk: 16, ..GpuOptions::new(64) };
    let mut m1 = GpuModel::load_with(&file.0, nv1, opts.clone()).unwrap();
    let mut m2 = GpuModel::load_with(&file.0, nv2, opts).unwrap();
    let cpu = CpuModel::load(&file.0).unwrap();
    let mut cst = cpu.new_state();

    let check_close = |what: &str, a: &[f32], b: &[f32], tol: f32| {
        assert_eq!(a.len(), b.len(), "{what}: len mismatch");
        let max = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max <= tol, "{what}: max diff {max:.4e} > {tol:.4e}");
    };

    let dense = |l: decodrs_api::Logits| match l {
        decodrs_api::Logits::Dense(v) => v,
        decodrs_api::Logits::Sparse(_) => panic!("expected dense logits"),
    };

    // Prefill + decode steps
    let prompt: Vec<u32> = (0..10).map(|i| (i * 11 + 3) % 128).collect();
    let l_cpu = cpu.eval(&mut cst, &prompt);
    let l1 = Forward::eval(&mut m1, &prompt).unwrap();
    let l2 = Forward::eval(&mut m2, &prompt).unwrap();
    check_close("tp2 vs nv1 prefill", &l2, &l1, 5e-3);
    check_close("tp2 vs cpu prefill", &l2, &l_cpu, 5e-2);

    // Snapshot before stepping
    let snap2 = Forward::snapshot(&mut m2).unwrap();
    let mut step_want = Vec::new();
    for step in 0..8 {
        let tok = ((step * 17 + 5) % 128) as u32;
        let lc = cpu.eval(&mut cst, &[tok]);
        let g1 = Forward::eval(&mut m1, &[tok]).unwrap();
        let g2 = Forward::eval(&mut m2, &[tok]).unwrap();
        check_close(&format!("tp2 vs nv1 decode {step}"), &g2, &g1, 5e-3);
        check_close(&format!("tp2 vs cpu decode {step}"), &g2, &lc, 5e-2);
        step_want.push((tok, g1));
    }

    // Restore snapshot and replay via KSpec multi-draft speculation!
    Forward::restore(&mut m2, snap2).unwrap();
    let drafts = Forward::draft_n(&mut m2, step_want[0].0, 3).unwrap();
    assert_eq!(drafts.len(), 3);
    let chain = [step_want[1].0, step_want[2].0, (step_want[3].0 + 1) % 128];
    let l0 = dense(Forward::eval_drafts_k(&mut m2, step_want[0].0, &chain, 0).unwrap());
    check_close("tp2 kspec tok 0", &l0, &step_want[0].1, 2e-2);
    let l1a = dense(Forward::accept_draft_k(&mut m2, 0).unwrap());
    check_close("tp2 kspec accept 0", &l1a, &step_want[1].1, 2e-2);
    let l2a = dense(Forward::accept_draft_k(&mut m2, 0).unwrap());
    check_close("tp2 kspec accept 1", &l2a, &step_want[2].1, 2e-2);
    Forward::reject_draft(&mut m2);
    let l3 = Forward::eval(&mut m2, &[step_want[3].0]).unwrap();
    check_close("tp2 kspec after reject", &l3, &step_want[3].1, 2e-2);
    Forward::drop_snapshot(&mut m2, snap2);
}
