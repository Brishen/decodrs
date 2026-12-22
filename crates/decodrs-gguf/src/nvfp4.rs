//! NVFP4 (ggml type 40): 36-byte blocks of 64 weights.
//!
//! Layout (`block_nvfp4` in ggml-common.h): four UE4M3 scale bytes, one per
//! sub-block of 16 weights, then 32 bytes of 4-bit E2M1 codes. Inside a
//! sub-block, byte `j` holds weight `j` in its low nibble and weight `j + 8`
//! in its high nibble. A weight is `VALUES[code] * scale`, where the decoded
//! scale already carries the factor 0.5 that turns `VALUES` (twice the E2M1
//! value) back into the real number.

/// Weights per block.
pub const NVFP4_BLOCK: usize = 64;
/// Bytes per block.
pub const NVFP4_BLOCK_BYTES: usize = 36;
/// Weights per scale.
pub const NVFP4_SUB: usize = 16;

/// Twice the E2M1 value of each 4-bit code (`kvalues_fp4` in ggml).
pub const NVFP4_VALUES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Decode an unsigned E4M3 scale byte, times 0.5 (`ggml_ue4m3_to_fp32`).
/// 4 exponent bits (bias 7), 3 mantissa bits; 0 and 0x7F decode to zero and
/// the top bit is ignored, as in the reference.
pub fn ue4m3_scale(x: u8) -> f32 {
    let x = x & 0x7F;
    if x == 0 || x == 0x7F {
        return 0.0;
    }
    let exp = ((x >> 3) & 0xF) as i32;
    let man = (x & 7) as f32;
    let raw = if exp == 0 { man * 2f32.powi(-9) } else { (1.0 + man / 8.0) * 2f32.powi(exp - 7) };
    raw * 0.5
}

/// Dequantise NVFP4 blocks into `out` (64 weights per 36 bytes).
pub fn dequantize_nvfp4(data: &[u8], out: &mut [f32]) {
    assert_eq!(data.len() % NVFP4_BLOCK_BYTES, 0);
    assert_eq!(out.len(), data.len() / NVFP4_BLOCK_BYTES * NVFP4_BLOCK);
    for (blk, o) in data.chunks_exact(NVFP4_BLOCK_BYTES).zip(out.chunks_exact_mut(NVFP4_BLOCK)) {
        for s in 0..NVFP4_BLOCK / NVFP4_SUB {
            let d = ue4m3_scale(blk[s]);
            let qs = &blk[4 + s * 8..4 + s * 8 + 8];
            let ob = &mut o[s * NVFP4_SUB..(s + 1) * NVFP4_SUB];
            for (j, &q) in qs.iter().enumerate() {
                ob[j] = NVFP4_VALUES[(q & 0xF) as usize] as f32 * d;
                ob[j + 8] = NVFP4_VALUES[(q >> 4) as usize] as f32 * d;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_bytes() {
        assert_eq!(ue4m3_scale(0), 0.0);
        assert_eq!(ue4m3_scale(0x80), 0.0);
        assert_eq!(ue4m3_scale(0x7F), 0.0);
        assert_eq!(ue4m3_scale(0xFF), 0.0);
        assert_eq!(ue4m3_scale(7 << 3), 0.5); // exponent 0, mantissa 0: 1.0 * 0.5
        assert_eq!(ue4m3_scale((8 << 3) | 4), 1.5); // 1.5 * 2 * 0.5
        assert_eq!(ue4m3_scale(1), 2f32.powi(-10)); // subnormal
    }

    #[test]
    fn hand_computed_block() {
        let mut blk = [0u8; NVFP4_BLOCK_BYTES];
        blk[0] = 7 << 3; // sub-block 0: scale 0.5
        blk[3] = 8 << 3; // sub-block 3: scale 1.0
        blk[4] = 0x7F; // sub-block 0, j = 0: low code 15 (-12), high code 7 (12)
        blk[4 + 24 + 7] = 0x21; // sub-block 3, j = 7: low code 1, high code 2
        let mut out = [9.0f32; NVFP4_BLOCK];
        dequantize_nvfp4(&blk, &mut out);
        assert_eq!(out[0], -6.0);
        assert_eq!(out[8], 6.0);
        assert_eq!(out[48 + 7], 1.0);
        assert_eq!(out[48 + 15], 2.0);
        assert_eq!(out.iter().filter(|&&v| v != 0.0).count(), 4);
    }
}
