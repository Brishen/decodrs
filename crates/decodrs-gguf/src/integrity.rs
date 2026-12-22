//! Host-side data-integrity verification against `<shard>.sums` sidecars
//! (`docs/data-integrity.md`, enabled via `DECODRS_VERIFY_HOST=1`).
//!
//! Each 4 KiB block of a GGUF shard is summarised with the same three 64-bit
//! sums used by `decodrs-gpu/src/resident.rs` (`xor`, weighted sum `wsum`, and
//! mixing `hash`). When a mismatch is detected in the memory-mapped page cache,
//! the offending 4 KiB block is re-read directly from disk with `O_DIRECT`
//! (bypassing the page cache) so the report distinguishes a bad RAM page from
//! a corrupted disk block.

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use memmap2::Mmap;

pub const BLOCK: usize = 4096;
const MAGIC: &[u8; 8] = b"DECSUMS1";
const HEADER_LEN: usize = 64;
const ENTRY_LEN: usize = 24;

/// `DECODRS_VERIFY_HOST=1`.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DECODRS_VERIFY_HOST").is_ok_and(|v| v == "1"))
}

/// Sidecar path for `shard`: `<shard>.sums`.
pub fn sidecar_path(shard: &Path) -> PathBuf {
    let mut os = shard.as_os_str().to_os_string();
    os.push(".sums");
    PathBuf::from(os)
}

/// Three 64-bit block sums (identical definition to `decodrs-gpu/src/resident.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockSum {
    pub xor: u64,
    pub wsum: u64,
    pub hash: u64,
}

#[inline]
pub fn sum_block(block: &[u8]) -> BlockSum {
    let mut xor = 0u64;
    let mut wsum = 0u64;
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut i = 0u64;
    let mut chunks = block.chunks_exact(8);
    for c in &mut chunks {
        let w = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        xor ^= w;
        wsum = wsum.wrapping_add((i + 1).wrapping_mul(w));
        hash = (hash ^ w).wrapping_mul(0x100_0000_01b3).rotate_left(29);
        i += 1;
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut b = [0u8; 8];
        b[..rem.len()].copy_from_slice(rem);
        let w = u64::from_le_bytes(b);
        xor ^= w;
        wsum = wsum.wrapping_add((i + 1).wrapping_mul(w));
        hash = (hash ^ w).wrapping_mul(0x100_0000_01b3).rotate_left(29);
    }
    BlockSum { xor, wsum, hash }
}

/// Minimal zero-dependency SHA-256 for whole-shard identification in sidecar headers.
struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    len: usize,
    total_bits: u64,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            h: [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19],
            buf: [0; 64],
            len: 0,
            total_bits: 0,
        }
    }

    fn compress(h: &mut [u32; 8], b: &[u8; 64]) {
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
        ];
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut bb, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & bb) ^ (a & c) ^ (bb & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = bb;
            bb = a;
            a = t1.wrapping_add(t2);
        }
        for (dst, v) in h.iter_mut().zip([a, bb, c, d, e, f, g, hh]) {
            *dst = dst.wrapping_add(v);
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        if self.len > 0 {
            let take = (64 - self.len).min(data.len());
            self.buf[self.len..self.len + take].copy_from_slice(&data[..take]);
            self.len += take;
            data = &data[take..];
            if self.len == 64 {
                let blk = self.buf;
                Self::compress(&mut self.h, &blk);
                self.len = 0;
            }
        }
        while data.len() >= 64 {
            let blk: [u8; 64] = data[..64].try_into().unwrap();
            Self::compress(&mut self.h, &blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.len = data.len();
        }
    }

    fn finish(mut self) -> [u8; 32] {
        let bits = self.total_bits;
        self.buf[self.len] = 0x80;
        self.len += 1;
        if self.len > 56 {
            self.buf[self.len..64].fill(0);
            let blk = self.buf;
            Self::compress(&mut self.h, &blk);
            self.len = 0;
        }
        self.buf[self.len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bits.to_be_bytes());
        let blk = self.buf;
        Self::compress(&mut self.h, &blk);
        let mut out = [0u8; 32];
        for (i, &w) in self.h.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&w.to_be_bytes());
        }
        out
    }
}

pub fn hex_sha256(h: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for &b in h {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// Build `<shard>.sums` via one sequential read. Returns `(sidecar_path, sha256, n_blocks)`.
pub fn build_sidecar(shard: &Path) -> Result<(PathBuf, [u8; 32], usize), String> {
    let meta = std::fs::metadata(shard).map_err(|e| format!("{}: {e}", shard.display()))?;
    let file_size = meta.len();
    let mtime_secs = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    let n_blocks = (file_size as usize).div_ceil(BLOCK);
    let mut f = File::open(shard).map_err(|e| format!("{}: {e}", shard.display()))?;
    let mut sha = Sha256::new();
    let mut sums_bytes = Vec::with_capacity(n_blocks * ENTRY_LEN);
    let mut buf = vec![0u8; 4 << 20]; // 4 MiB sequential read buffer
    let mut leftover = Vec::new();
    loop {
        let n = f.read(&mut buf).map_err(|e| format!("{}: {e}", shard.display()))?;
        if n == 0 {
            break;
        }
        let slice = &buf[..n];
        sha.update(slice);
        if leftover.is_empty() {
            let full = (n / BLOCK) * BLOCK;
            for blk in slice[..full].chunks_exact(BLOCK) {
                let s = sum_block(blk);
                sums_bytes.extend_from_slice(&s.xor.to_le_bytes());
                sums_bytes.extend_from_slice(&s.wsum.to_le_bytes());
                sums_bytes.extend_from_slice(&s.hash.to_le_bytes());
            }
            if full < n {
                leftover.extend_from_slice(&slice[full..]);
            }
        } else {
            leftover.extend_from_slice(slice);
            let full = (leftover.len() / BLOCK) * BLOCK;
            for blk in leftover[..full].chunks_exact(BLOCK) {
                let s = sum_block(blk);
                sums_bytes.extend_from_slice(&s.xor.to_le_bytes());
                sums_bytes.extend_from_slice(&s.wsum.to_le_bytes());
                sums_bytes.extend_from_slice(&s.hash.to_le_bytes());
            }
            leftover.drain(..full);
        }
    }
    if !leftover.is_empty() {
        let s = sum_block(&leftover);
        sums_bytes.extend_from_slice(&s.xor.to_le_bytes());
        sums_bytes.extend_from_slice(&s.wsum.to_le_bytes());
        sums_bytes.extend_from_slice(&s.hash.to_le_bytes());
    }
    let digest = sha.finish();
    let dst = sidecar_path(shard);
    let tmp = dst.with_extension("sums.tmp");
    {
        let mut out = File::create(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
        out.write_all(MAGIC).map_err(|e| e.to_string())?;
        out.write_all(&file_size.to_le_bytes()).map_err(|e| e.to_string())?;
        out.write_all(&mtime_secs.to_le_bytes()).map_err(|e| e.to_string())?;
        out.write_all(&(BLOCK as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        out.write_all(&0u32.to_le_bytes()).map_err(|e| e.to_string())?;
        out.write_all(&digest).map_err(|e| e.to_string())?;
        out.write_all(&sums_bytes).map_err(|e| e.to_string())?;
        out.sync_all().map_err(|e| e.to_string())?;
    }
    std::fs::rename(&tmp, &dst).map_err(|e| format!("rename {} -> {}: {e}", tmp.display(), dst.display()))?;
    Ok((dst, digest, n_blocks))
}

/// Memory-mapped `<shard>.sums` verifier attached to a [`crate::GgufFile`].
pub struct Sidecar {
    shard_path: PathBuf,
    file_size: u64,
    sha256: [u8; 32],
    n_blocks: usize,
    mmap: Mmap,
}

impl Sidecar {
    /// Open `<shard>.sums` if present; returns `None` if no sidecar exists.
    pub fn open(shard: &Path, expected_size: u64) -> Option<Result<Self, String>> {
        let p = sidecar_path(shard);
        if !p.exists() {
            return None;
        }
        Some(Self::open_exact(shard, &p, expected_size))
    }

    fn open_exact(shard: &Path, p: &Path, expected_size: u64) -> Result<Self, String> {
        let f = File::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
        let mmap = unsafe { Mmap::map(&f).map_err(|e| format!("{}: {e}", p.display()))? };
        if mmap.len() < HEADER_LEN || &mmap[..8] != MAGIC {
            return Err(format!("{}: invalid sidecar header", p.display()));
        }
        let file_size = u64::from_le_bytes(mmap[8..16].try_into().unwrap());
        let block_size = u32::from_le_bytes(mmap[24..28].try_into().unwrap()) as usize;
        if block_size != BLOCK {
            return Err(format!("{}: unsupported block_size {block_size}", p.display()));
        }
        if file_size != expected_size {
            return Err(format!("{}: sidecar file_size {file_size} != shard size {expected_size}", p.display()));
        }
        let n_blocks = usize::try_from(file_size.div_ceil(BLOCK as u64))
            .map_err(|_| format!("{}: sidecar block count overflows usize", p.display()))?;
        let want_len = n_blocks
            .checked_mul(ENTRY_LEN)
            .and_then(|n| n.checked_add(HEADER_LEN))
            .ok_or_else(|| format!("{}: sidecar expected length overflows usize", p.display()))?;
        if mmap.len() != want_len {
            return Err(format!("{}: sidecar length {} != expected {want_len}", p.display(), mmap.len()));
        }
        let mut sha256 = [0u8; 32];
        sha256.copy_from_slice(&mmap[32..64]);
        Ok(Self { shard_path: shard.to_path_buf(), file_size, sha256, n_blocks, mmap })
    }

    pub fn sha256(&self) -> &[u8; 32] {
        &self.sha256
    }

    pub fn n_blocks(&self) -> usize {
        self.n_blocks
    }

    #[inline]
    fn expected_sum(&self, block_idx: usize) -> BlockSum {
        let o = HEADER_LEN + block_idx * ENTRY_LEN;
        BlockSum {
            xor: u64::from_le_bytes(self.mmap[o..o + 8].try_into().unwrap()),
            wsum: u64::from_le_bytes(self.mmap[o + 8..o + 16].try_into().unwrap()),
            hash: u64::from_le_bytes(self.mmap[o + 16..o + 24].try_into().unwrap()),
        }
    }

    /// Verify all 4 KiB blocks covering `[byte_off .. byte_off + len)` of `shard_mmap`.
    /// On mismatch, re-reads the block directly from disk (`O_DIRECT`) to classify
    /// bad RAM page cache vs bad disk block.
    pub fn verify_range(&self, shard_mmap: &[u8], byte_off: usize, len: usize, label: &str) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        let end = byte_off.saturating_add(len).min(shard_mmap.len());
        let b0 = byte_off / BLOCK;
        let b1 = end.div_ceil(BLOCK).min(self.n_blocks);
        for bi in b0..b1 {
            let off = bi * BLOCK;
            let blk_end = (off + BLOCK).min(shard_mmap.len());
            let cached = &shard_mmap[off..blk_end];
            let got = sum_block(cached);
            let want = self.expected_sum(bi);
            if got != want {
                return Err(self.diagnose_mismatch(bi, off, cached, got, want, label));
            }
        }
        Ok(())
    }

    fn diagnose_mismatch(&self, bi: usize, off: usize, cached: &[u8], got: BlockSum, want: BlockSum, label: &str) -> String {
        let disk = read_block_direct(&self.shard_path, off as u64, cached.len());
        match disk {
            Ok((disk_bytes, used_direct)) => {
                let disk_sum = sum_block(&disk_bytes);
                let cause = if !used_direct {
                    if disk_sum == want {
                        "BAD PAGE IN RAM (fallback cached re-read matches sidecar)"
                    } else {
                        "CORRUPTION CAUSE UNKNOWN (O_DIRECT unavailable; fallback cached re-read also mismatches sidecar)"
                    }
                } else if disk_sum == want {
                    "BAD PAGE IN RAM (O_DIRECT disk block matches sidecar)"
                } else if disk_sum == got {
                    "BAD BLOCK ON DISK (page cache matches O_DIRECT disk, both differ from sidecar)"
                } else {
                    "BOTH PAGE CACHE AND DISK DIFFER FROM SIDECAR"
                };
                let mut diffs = Vec::new();
                for (i, (&c, &d)) in cached.iter().zip(&disk_bytes).enumerate() {
                    if c != d {
                        diffs.push(format!("+{:#x}: ram={c:#04x} disk={d:#04x}", off + i));
                        if diffs.len() >= 8 {
                            break;
                        }
                    }
                }
                let diff_str = if diffs.is_empty() { "ram==disk".to_string() } else { diffs.join(", ") };
                format!(
                    "HOST DATA CORRUPTION: {} ({label}) block {bi} @ byte {off}: {cause} [diffs: {diff_str}] (file_size={})",
                    self.shard_path.display(),
                    self.file_size
                )
            }
            Err(e) => format!(
                "HOST DATA CORRUPTION: {} ({label}) block {bi} @ byte {off}: sum mismatch (O_DIRECT re-read failed: {e})",
                self.shard_path.display()
            ),
        }
    }
}

/// Read `len <= 4096` bytes at 4 KiB-aligned `off` bypassing the Linux page cache (`O_DIRECT`),
/// falling back to a plain read if the filesystem does not support `O_DIRECT` (e.g. tmpfs).
/// Returns `(bytes, used_o_direct)`.
fn read_block_direct(path: &Path, off: u64, len: usize) -> Result<(Vec<u8>, bool), String> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
        const O_DIRECT: i32 = 0o200000; // 0x10000 on ARM/ARM64 Linux
        #[cfg(not(any(target_arch = "aarch64", target_arch = "arm")))]
        const O_DIRECT: i32 = 0o40000; // 0x4000 on x86/x86_64/riscv64 Linux
        if let Ok(mut f) = OpenOptions::new().read(true).custom_flags(O_DIRECT).open(path) {
            // Allocate a 4 KiB-aligned buffer for O_DIRECT
            let mut raw = vec![0u8; BLOCK * 2];
            let ptr = raw.as_mut_ptr() as usize;
            let align_off = (BLOCK - (ptr % BLOCK)) % BLOCK;
            let aligned = &mut raw[align_off..align_off + BLOCK];
            if f.seek(SeekFrom::Start(off)).is_ok() {
                if let Ok(n) = f.read(aligned) {
                    if n >= len {
                        return Ok((aligned[..len].to_vec(), true));
                    }
                }
            }
        }
    }
    let mut f = File::open(path).map_err(|e| e.to_string())?;
    f.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok((buf, false))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_known_vector() {
        let mut s = Sha256::new();
        s.update(b"abc");
        assert_eq!(hex_sha256(&s.finish()), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }

    #[test]
    fn sidecar_build_verify_and_detect_ram_bitflip() {
        let dir = std::env::temp_dir().join(format!("decodrs-integrity-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let shard = dir.join("test.gguf");
        let mut data = vec![0u8; BLOCK * 3 + 777];
        for (i, b) in data.iter_mut().enumerate() {
            *b = ((i * 131 + 17) & 0xff) as u8;
        }
        std::fs::write(&shard, &data).unwrap();

        let (sp, digest, n_blk) = build_sidecar(&shard).unwrap();
        assert_eq!(n_blk, 4);
        assert!(sp.exists());
        let sc = Sidecar::open(&shard, data.len() as u64).unwrap().unwrap();
        assert_eq!(sc.sha256(), &digest);

        // Clean verification over partial and full ranges
        sc.verify_range(&data, 0, data.len(), "full").unwrap();
        sc.verify_range(&data, 3000, 2000, "straddle").unwrap();

        // Simulate a 1-bit RAM corruption in block 1 (while disk remains intact)
        let mut corrupted = data.clone();
        corrupted[BLOCK + 123] ^= 0x10;
        let err = sc.verify_range(&corrupted, BLOCK + 100, 64, "blk.0.weight").unwrap_err();
        assert!(err.contains("BAD PAGE IN RAM"), "unexpected report: {err}");
        assert!(err.contains("blk.0.weight"), "missing label: {err}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
