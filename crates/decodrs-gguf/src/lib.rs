//! Minimal, dependency-light GGUF (v2/v3) reader with CPU dequantisers.
//!
//! The file is memory-mapped; metadata and the tensor directory are parsed
//! eagerly, tensor data is borrowed straight from the map.
//!
//! ```no_run
//! use decodrs_gguf::GgufFile;
//! let g = GgufFile::open(std::path::Path::new("model.gguf")).unwrap();
//! let n_embd = g.meta_u32("qwen35.embedding_length").unwrap();
//! let t = g.tensor("output_norm.weight").unwrap();
//! let w: Vec<f32> = g.dequantize_f32(t).unwrap();
//! # let _ = (n_embd, w);
//! ```
//!
//! # File layout (little endian)
//!
//! ```text
//! u32 magic = "GGUF"      u32 version (2 or 3)
//! u64 n_tensors           u64 n_kv
//! n_kv    x { string key; u32 type; value }
//! n_tensors x { string name; u32 n_dims; u64 dims[n_dims]; u32 ggml_type; u64 offset }
//! padding to `general.alignment` (default 32)
//! tensor data; each tensor at data_start + offset
//! ```
//!
//! `string` is `u64 len` + bytes (no terminator). An array value is
//! `u32 elem_type; u64 count; elems...` — every element is consumed here, so
//! the stream never desyncs on large tokenizer arrays.
//!
//! Tensor `dims` are in ggml order: `dims[0]` is the innermost (fastest
//! varying) dimension. A linear layer's weight is `[n_in, n_out]` and is stored
//! as `n_out` rows of `n_in` elements.

// `chunks_exact(N)` + `zip` reads better here than `as_chunks::<N>().0.iter()`.
#![allow(clippy::chunks_exact_to_as_chunks)]

pub mod quant;
pub mod nvfp4;
pub mod dequant;
pub mod integrity;
pub mod iq_tables;
pub mod quant_iq;
pub mod quant_k_more;
pub mod quant_small;

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;

/// ggml tensor type ids used by this project.
pub mod ggml_type {
    pub const F32: u32 = 0;
    pub const F16: u32 = 1;
    pub const Q8_0: u32 = 8;
    pub const Q4_K: u32 = 12;
    pub const Q6_K: u32 = 14;
    pub const Q4_0: u32 = 2;
    pub const Q5_0: u32 = 6;
    pub const Q3_K: u32 = 11;
    pub const Q5_K: u32 = 13;
    pub const IQ3_XXS: u32 = 18;
    pub const IQ4_NL: u32 = 20;
    pub const IQ3_S: u32 = 21;
    pub const IQ2_S: u32 = 22;
    pub const IQ4_XS: u32 = 23;
    /// Upstream llama.cpp's 2-bit format (blocks of 64, codes -1..+2).
    pub const Q2_0: u32 = 42;
    pub const NVFP4: u32 = 40;
    pub const I8: u32 = 24;
    pub const I16: u32 = 25;
    pub const I32: u32 = 26;
    pub const I64: u32 = 27;
    pub const F64: u32 = 28;
    pub const BF16: u32 = 30;
    /// Fork-private 2-bit, group 128.
    pub const PQ2_0: u32 = 142;
    /// Fork-private ternary, group 128 (1.75 bpw).
    pub const PTQ1_0: u32 = 143;
}

/// `(block_size_in_elements, block_size_in_bytes)` for a ggml type, if known.
pub fn type_block(ggml_type: u32) -> Option<(u64, u64)> {
    use ggml_type::*;
    Some(match ggml_type {
        F32 | I32 => (1, 4),
        F16 | BF16 | I16 => (1, 2),
        I8 => (1, 1),
        I64 | F64 => (1, 8),
        Q8_0 => (32, 34),
        Q4_K => (256, 144),
        Q6_K => (256, 210),
        NVFP4 => (64, 36),
        PQ2_0 => (128, 34),
        PTQ1_0 => (128, 28),
        // remaining upstream block types, for nbytes only
        2 => (32, 18),    // Q4_0
        3 => (32, 20),    // Q4_1
        6 => (32, 22),    // Q5_0
        7 => (32, 24),    // Q5_1
        9 => (32, 40),    // Q8_1
        10 => (256, 84),  // Q2_K
        11 => (256, 110), // Q3_K
        13 => (256, 176), // Q5_K
        15 => (256, 292), // Q8_K
        34 => (256, 54),  // TQ1_0
        35 => (256, 66),  // TQ2_0
        IQ3_XXS => (256, 98),
        IQ4_NL => (32, 18),
        IQ3_S => (256, 110),
        IQ2_S => (256, 82),
        IQ4_XS => (256, 136),
        Q2_0 => (64, 18),
        _ => return None,
    })
}

/// Human-readable name of a ggml type id.
pub fn type_name(ggml_type: u32) -> &'static str {
    use ggml_type::*;
    match ggml_type {
        F32 => "F32",
        F16 => "F16",
        Q8_0 => "Q8_0",
        Q4_K => "Q4_K",
        Q6_K => "Q6_K",
        NVFP4 => "NVFP4",
        I8 => "I8",
        I16 => "I16",
        I32 => "I32",
        I64 => "I64",
        F64 => "F64",
        BF16 => "BF16",
        PQ2_0 => "PQ2_0",
        PTQ1_0 => "PTQ1_0",
        Q4_0 => "Q4_0",
        Q5_0 => "Q5_0",
        Q3_K => "Q3_K",
        Q5_K => "Q5_K",
        IQ3_XXS => "IQ3_XXS",
        IQ4_NL => "IQ4_NL",
        IQ3_S => "IQ3_S",
        IQ2_S => "IQ2_S",
        IQ4_XS => "IQ4_XS",
        Q2_0 => "Q2_0",
        _ => "?",
    }
}

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    /// Structurally invalid file.
    Format(String),
    /// A tensor type this crate cannot dequantise.
    UnsupportedType {
        tensor: String,
        ggml_type: u32,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "gguf io error: {e}"),
            Error::Format(m) => write!(f, "gguf format error: {m}"),
            Error::UnsupportedType { tensor, ggml_type } => {
                write!(f, "tensor '{tensor}': unsupported ggml type {ggml_type}")
            }
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

/// A GGUF array value, stored in a typed vector.
#[derive(Clone, Debug, PartialEq)]
pub enum MetaArray {
    U8(Vec<u8>),
    I8(Vec<i8>),
    U16(Vec<u16>),
    I16(Vec<i16>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    U64(Vec<u64>),
    I64(Vec<i64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    Bool(Vec<bool>),
    Str(Vec<String>),
    /// Nested arrays (rare).
    Array(Vec<MetaArray>),
}

impl MetaArray {
    pub fn len(&self) -> usize {
        match self {
            MetaArray::U8(v) => v.len(),
            MetaArray::I8(v) => v.len(),
            MetaArray::U16(v) => v.len(),
            MetaArray::I16(v) => v.len(),
            MetaArray::U32(v) => v.len(),
            MetaArray::I32(v) => v.len(),
            MetaArray::U64(v) => v.len(),
            MetaArray::I64(v) => v.len(),
            MetaArray::F32(v) => v.len(),
            MetaArray::F64(v) => v.len(),
            MetaArray::Bool(v) => v.len(),
            MetaArray::Str(v) => v.len(),
            MetaArray::Array(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Element type name, for dumps.
    pub fn elem_type_name(&self) -> &'static str {
        match self {
            MetaArray::U8(_) => "u8",
            MetaArray::I8(_) => "i8",
            MetaArray::U16(_) => "u16",
            MetaArray::I16(_) => "i16",
            MetaArray::U32(_) => "u32",
            MetaArray::I32(_) => "i32",
            MetaArray::U64(_) => "u64",
            MetaArray::I64(_) => "i64",
            MetaArray::F32(_) => "f32",
            MetaArray::F64(_) => "f64",
            MetaArray::Bool(_) => "bool",
            MetaArray::Str(_) => "str",
            MetaArray::Array(_) => "array",
        }
    }

    /// Any integer (or bool) array widened to i64.
    pub fn to_i64_vec(&self) -> Option<Vec<i64>> {
        Some(match self {
            MetaArray::U8(v) => v.iter().map(|&x| x as i64).collect(),
            MetaArray::I8(v) => v.iter().map(|&x| x as i64).collect(),
            MetaArray::U16(v) => v.iter().map(|&x| x as i64).collect(),
            MetaArray::I16(v) => v.iter().map(|&x| x as i64).collect(),
            MetaArray::U32(v) => v.iter().map(|&x| x as i64).collect(),
            MetaArray::I32(v) => v.iter().map(|&x| x as i64).collect(),
            MetaArray::U64(v) => v.iter().map(|&x| x as i64).collect(),
            MetaArray::I64(v) => v.clone(),
            MetaArray::Bool(v) => v.iter().map(|&x| x as i64).collect(),
            _ => return None,
        })
    }

    /// Any float array widened to f64 → f32.
    pub fn to_f32_vec(&self) -> Option<Vec<f32>> {
        Some(match self {
            MetaArray::F32(v) => v.clone(),
            MetaArray::F64(v) => v.iter().map(|&x| x as f32).collect(),
            _ => return None,
        })
    }
}

/// A GGUF metadata value.
#[derive(Clone, Debug, PartialEq)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    Str(String),
    Array(MetaArray),
}

impl MetaValue {
    /// Any integer or bool scalar as i64.
    pub fn as_i64(&self) -> Option<i64> {
        Some(match *self {
            MetaValue::U8(v) => v as i64,
            MetaValue::I8(v) => v as i64,
            MetaValue::U16(v) => v as i64,
            MetaValue::I16(v) => v as i64,
            MetaValue::U32(v) => v as i64,
            MetaValue::I32(v) => v as i64,
            MetaValue::U64(v) => v as i64,
            MetaValue::I64(v) => v,
            MetaValue::Bool(v) => v as i64,
            _ => return None,
        })
    }

    pub fn as_u32(&self) -> Option<u32> {
        self.as_i64().and_then(|v| u32::try_from(v).ok())
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            MetaValue::U64(v) => Some(v),
            _ => self.as_i64().and_then(|v| u64::try_from(v).ok()),
        }
    }

    /// Any float scalar as f32.
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            MetaValue::F32(v) => Some(v),
            MetaValue::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            MetaValue::Bool(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetaValue::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&MetaArray> {
        match self {
            MetaValue::Array(a) => Some(a),
            _ => None,
        }
    }
}

/// One entry of the tensor directory.
#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    /// Dimensions in ggml order (`dims[0]` innermost).
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    /// Byte offset relative to the start of the tensor-data section.
    pub offset: u64,
    /// On-disk size in bytes.
    pub nbytes: u64,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }
}

/// A memory-mapped GGUF file.
pub struct GgufFile {
    mmap: Mmap,
    version: u32,
    alignment: u64,
    data_start: u64,
    meta: Vec<(String, MetaValue)>,
    meta_index: HashMap<String, usize>,
    tensors: Vec<TensorInfo>,
    tensor_index: HashMap<String, usize>,
    sidecar: Option<integrity::Sidecar>,
}

/// Bounds-checked little-endian cursor over the mapped file.
struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| Error::Format(format!("unexpected EOF at byte {}", self.pos)))?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn arr<const N: usize>(&mut self) -> Result<[u8; N], Error> {
        Ok(self.take(N)?.try_into().unwrap())
    }
    fn u8(&mut self) -> Result<u8, Error> {
        Ok(self.arr::<1>()?[0])
    }
    fn u16(&mut self) -> Result<u16, Error> {
        Ok(u16::from_le_bytes(self.arr()?))
    }
    fn u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.arr()?))
    }
    fn u64(&mut self) -> Result<u64, Error> {
        Ok(u64::from_le_bytes(self.arr()?))
    }
    fn len(&mut self) -> Result<usize, Error> {
        let v = self.u64()?;
        usize::try_from(v).map_err(|_| Error::Format(format!("length {v} too large")))
    }
    fn string(&mut self) -> Result<String, Error> {
        let n = self.len()?;
        let bytes = self.take(n)?;
        // GGUF strings are UTF-8 by spec, but vocab entries may hold arbitrary
        // bytes; be lossy rather than fail.
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn scalar(&mut self, ty: u32) -> Result<MetaValue, Error> {
        Ok(match ty {
            0 => MetaValue::U8(self.u8()?),
            1 => MetaValue::I8(self.u8()? as i8),
            2 => MetaValue::U16(self.u16()?),
            3 => MetaValue::I16(self.u16()? as i16),
            4 => MetaValue::U32(self.u32()?),
            5 => MetaValue::I32(self.u32()? as i32),
            6 => MetaValue::F32(f32::from_le_bytes(self.arr()?)),
            7 => MetaValue::Bool(self.u8()? != 0),
            8 => MetaValue::Str(self.string()?),
            10 => MetaValue::U64(self.u64()?),
            11 => MetaValue::I64(self.u64()? as i64),
            12 => MetaValue::F64(f64::from_le_bytes(self.arr()?)),
            _ => return Err(Error::Format(format!("unknown metadata type {ty}"))),
        })
    }

    fn array(&mut self, depth: usize) -> Result<MetaArray, Error> {
        const MAX_ARRAY_DEPTH: usize = 32;
        if depth >= MAX_ARRAY_DEPTH {
            return Err(Error::Format("metadata array nesting too deep".into()));
        }
        let ty = self.u32()?;
        let n = self.len()?;
        let rem = self.buf.len().saturating_sub(self.pos);
        // fixed-size element types: bounds-check once, then convert
        macro_rules! fixed {
            ($variant:ident, $t:ty, $size:expr) => {{
                let total = n
                    .checked_mul($size)
                    .ok_or_else(|| Error::Format("array too large".into()))?;
                let bytes = self.take(total)?;
                MetaArray::$variant(
                    bytes
                        .chunks_exact($size)
                        .map(|c| <$t>::from_le_bytes(c.try_into().unwrap()))
                        .collect(),
                )
            }};
        }
        Ok(match ty {
            0 => MetaArray::U8(self.take(n)?.to_vec()),
            1 => MetaArray::I8(self.take(n)?.iter().map(|&b| b as i8).collect()),
            2 => fixed!(U16, u16, 2),
            3 => fixed!(I16, i16, 2),
            4 => fixed!(U32, u32, 4),
            5 => fixed!(I32, i32, 4),
            6 => fixed!(F32, f32, 4),
            7 => MetaArray::Bool(self.take(n)?.iter().map(|&b| b != 0).collect()),
            8 => {
                // Each GGUF string takes at least 8 bytes (u64 length prefix).
                let cap = n.min(rem / 8).min(1 << 18);
                let mut v = Vec::with_capacity(cap);
                for _ in 0..n {
                    v.push(self.string()?);
                }
                MetaArray::Str(v)
            }
            9 => {
                // Each nested array header takes at least 12 bytes (u32 type + u64 len).
                let cap = n.min(rem / 12).min(1 << 16);
                let mut v = Vec::with_capacity(cap);
                for _ in 0..n {
                    v.push(self.array(depth + 1)?);
                }
                MetaArray::Array(v)
            }
            10 => fixed!(U64, u64, 8),
            11 => fixed!(I64, i64, 8),
            12 => fixed!(F64, f64, 8),
            _ => return Err(Error::Format(format!("unknown array element type {ty}"))),
        })
    }

    fn value(&mut self) -> Result<MetaValue, Error> {
        let ty = self.u32()?;
        if ty == 9 {
            Ok(MetaValue::Array(self.array(0)?))
        } else {
            self.scalar(ty)
        }
    }
}

impl GgufFile {
    /// Map and parse a GGUF file.
    pub fn open(path: &Path) -> Result<Self, Error> {
        let file = File::open(path)?;
        // SAFETY: the mapping is read-only; we rely on the file not being
        // truncated while mapped (same assumption every mmap loader makes).
        let mmap = unsafe { Mmap::map(&file)? };
        let mut g = Self::parse(mmap)?;
        if integrity::enabled() {
            match integrity::Sidecar::open(path, g.mmap.len() as u64) {
                Some(Ok(sc)) => {
                    eprintln!("gguf   verify_host: loaded {}.sums ({} blocks)", path.display(), sc.n_blocks());
                    g.sidecar = Some(sc);
                }
                Some(Err(e)) => return Err(Error::Format(format!("host integrity sidecar invalid: {e}"))),
                None => eprintln!("gguf   verify_host: {}.sums not found; running unchecked", path.display()),
            }
        }
        Ok(g)
    }

    fn parse(mmap: Mmap) -> Result<Self, Error> {
        let mut r = Reader { buf: &mmap, pos: 0 };
        if r.take(4)? != b"GGUF" {
            return Err(Error::Format("bad magic (not a GGUF file)".into()));
        }
        let version = r.u32()?;
        if !(2..=3).contains(&version) {
            return Err(Error::Format(format!("unsupported GGUF version {version}")));
        }
        let n_tensors = r.len()?;
        let n_kv = r.len()?;

        // Each KV entry takes at least 12 bytes (8-byte key len + 4-byte value type).
        let kv_cap = n_kv.min(r.buf.len().saturating_sub(r.pos) / 12).min(1 << 16);
        let mut meta = Vec::with_capacity(kv_cap);
        let mut meta_index = HashMap::new();
        for _ in 0..n_kv {
            let key = r.string()?;
            let value = r.value()?;
            meta_index.insert(key.clone(), meta.len());
            meta.push((key, value));
        }

        // Each tensor header takes at least 24 bytes (name len + n_dims + ggml_type + offset).
        let tensor_cap = n_tensors.min(r.buf.len().saturating_sub(r.pos) / 24).min(1 << 18);
        let mut tensors = Vec::with_capacity(tensor_cap);
        for _ in 0..n_tensors {
            let name = r.string()?;
            let n_dims = r.u32()? as usize;
            if n_dims > 8 {
                return Err(Error::Format(format!("tensor '{name}': {n_dims} dims")));
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(r.u64()?);
            }
            let ggml_type = r.u32()?;
            let offset = r.u64()?;
            tensors.push(TensorInfo {
                name,
                dims,
                ggml_type,
                offset,
                nbytes: 0,
            });
        }

        let alignment = meta_index
            .get("general.alignment")
            .and_then(|&i| meta[i].1.as_u64())
            .unwrap_or(32);
        if alignment == 0 {
            return Err(Error::Format("general.alignment is 0".into()));
        }
        let data_start = (r.pos as u64)
            .div_ceil(alignment)
            .checked_mul(alignment)
            .ok_or_else(|| Error::Format("general.alignment overflows data_start".into()))?;
        let data_len = (mmap.len() as u64)
            .checked_sub(data_start)
            .ok_or_else(|| Error::Format("file ends before tensor data".into()))?;

        // Sizes: from the type table when known, otherwise from the gap to the
        // next tensor (so unknown fork-private types can still be read raw).
        let mut by_offset: Vec<usize> = (0..tensors.len()).collect();
        by_offset.sort_by_key(|&i| tensors[i].offset);
        for (k, &i) in by_offset.iter().enumerate() {
            let next = by_offset
                .get(k + 1)
                .map(|&j| tensors[j].offset)
                .unwrap_or(data_len);
            let t = &mut tensors[i];
            let n_el = t
                .dims
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| Error::Format(format!("tensor '{}': element count overflows u64", t.name)))?;
            t.nbytes = match type_block(t.ggml_type) {
                Some((blk, bytes)) => {
                    if n_el % blk != 0 {
                        return Err(Error::Format(format!(
                            "tensor '{}': {} elements not a multiple of block size {}",
                            t.name, n_el, blk
                        )));
                    }
                    (n_el / blk)
                        .checked_mul(bytes)
                        .ok_or_else(|| Error::Format(format!("tensor '{}': byte size overflows u64", t.name)))?
                }
                None => next.saturating_sub(t.offset),
            };
            let end = t.offset.checked_add(t.nbytes);
            if end.is_none_or(|e| e > data_len) {
                return Err(Error::Format(format!(
                    "tensor '{}' extends past end of file",
                    t.name
                )));
            }
        }

        let tensor_index = tensors
            .iter()
            .enumerate()
            .map(|(i, t)| (t.name.clone(), i))
            .collect();

        Ok(Self {
            mmap,
            version,
            alignment,
            data_start,
            meta,
            meta_index,
            tensors,
            tensor_index,
            sidecar: None,
        })
    }

    /// True if a `<shard>.sums` host-integrity sidecar is attached (`DECODRS_VERIFY_HOST=1`).
    #[inline]
    pub fn has_sidecar(&self) -> bool {
        self.sidecar.is_some()
    }

    /// Verify the 4 KiB file blocks covering `slice` (which must borrow from this file's mmap)
    /// against the attached sidecar. No-op if no sidecar is attached.
    #[inline]
    pub fn verify_slice(&self, slice: &[u8], label: &str) -> Result<(), String> {
        let Some(sc) = self.sidecar.as_ref() else {
            return Ok(());
        };
        if slice.is_empty() {
            return Ok(());
        }
        let base = self.mmap.as_ptr() as usize;
        let ptr = slice.as_ptr() as usize;
        if ptr < base || ptr.saturating_add(slice.len()) > base + self.mmap.len() {
            return Ok(());
        }
        sc.verify_range(&self.mmap, ptr - base, slice.len(), label)
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn alignment(&self) -> u64 {
        self.alignment
    }

    /// Absolute file offset of the tensor-data section.
    pub fn data_start(&self) -> u64 {
        self.data_start
    }

    /// Look up a metadata value.
    pub fn meta(&self, key: &str) -> Option<&MetaValue> {
        self.meta_index.get(key).map(|&i| &self.meta[i].1)
    }

    /// All metadata in file order.
    pub fn meta_iter(&self) -> impl Iterator<Item = (&str, &MetaValue)> {
        self.meta.iter().map(|(k, v)| (k.as_str(), v))
    }

    pub fn meta_u32(&self, key: &str) -> Option<u32> {
        self.meta(key)?.as_u32()
    }

    pub fn meta_u64(&self, key: &str) -> Option<u64> {
        self.meta(key)?.as_u64()
    }

    pub fn meta_i64(&self, key: &str) -> Option<i64> {
        self.meta(key)?.as_i64()
    }

    pub fn meta_f32(&self, key: &str) -> Option<f32> {
        self.meta(key)?.as_f32()
    }

    pub fn meta_bool(&self, key: &str) -> Option<bool> {
        self.meta(key)?.as_bool()
    }

    pub fn meta_str(&self, key: &str) -> Option<&str> {
        self.meta(key)?.as_str()
    }

    pub fn meta_array(&self, key: &str) -> Option<&MetaArray> {
        self.meta(key)?.as_array()
    }

    pub fn meta_str_array(&self, key: &str) -> Option<&[String]> {
        match self.meta_array(key)? {
            MetaArray::Str(v) => Some(v),
            _ => None,
        }
    }

    /// Integer (or bool) array widened to i64.
    pub fn meta_i64_array(&self, key: &str) -> Option<Vec<i64>> {
        self.meta_array(key)?.to_i64_vec()
    }

    pub fn meta_f32_array(&self, key: &str) -> Option<Vec<f32>> {
        self.meta_array(key)?.to_f32_vec()
    }

    /// The tensor directory in file order.
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_index.get(name).map(|&i| &self.tensors[i])
    }

    /// Raw on-disk bytes of a tensor.
    pub fn tensor_bytes(&self, t: &TensorInfo) -> &[u8] {
        let start = (self.data_start + t.offset) as usize;
        &self.mmap[start..start + t.nbytes as usize]
    }

    /// Byte range `(lo, hi)` within `self.mmap` aligned down to `page`, or `None` if out of bounds.
    fn checked_page_range(&self, t: &TensorInfo, page: usize) -> Option<(usize, usize)> {
        let start = usize::try_from(self.data_start.checked_add(t.offset)?).ok()?;
        let nbytes = usize::try_from(t.nbytes).ok()?;
        let hi = start.checked_add(nbytes)?;
        if hi > self.mmap.len() {
            return None;
        }
        let lo = start / page * page;
        Some((lo, hi))
    }

    /// Tell the kernel how tensor `t`'s pages will be read: `random` = small
    /// scattered reads (no readahead: a lookup table far larger than RAM),
    /// otherwise "will need soon" (start reading it in). A hint; errors are
    /// ignored.
    pub fn advise(&self, t: &TensorInfo, random: bool) {
        let page = 4096;
        let Some((lo, hi)) = self.checked_page_range(t, page) else { return };
        let advice = if random { memmap2::Advice::Random } else { memmap2::Advice::WillNeed };
        let _ = self.mmap.advise_range(advice, lo, hi - lo);
    }

    /// Unmap this process's pages of the whole file (`MADV_DONTNEED`): the
    /// mapping stays valid and reads it again from the page cache or the
    /// disk; the page cache may then drop the pages (nobody maps them).
    pub fn release_pages(&self) -> std::io::Result<()> {
        // SAFETY: a read-only shared file mapping: dropped pages are read
        // again from the file on the next access, contents unchanged.
        unsafe { self.mmap.unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, 0, self.mmap.len()) }
    }

    /// Read tensor `t` into the page cache by touching every page in order
    /// under a sequential-access hint (kernel readahead), then leave the
    /// random-access hint. Blocks for the whole read; returns the bytes
    /// touched. For a big lookup table read from a background thread.
    pub fn prefetch(&self, t: &TensorInfo) -> usize {
        let page = 4096;
        let Some((lo, hi)) = self.checked_page_range(t, page) else { return 0 };
        let _ = self.mmap.advise_range(memmap2::Advice::Sequential, lo, hi - lo);
        let mut acc = 0u8;
        let slice = &self.mmap[lo..hi];
        for b in slice.iter().step_by(page) {
            // SAFETY: `b` is a valid aligned reference into the read-only mmap slice.
            acc = acc.wrapping_add(unsafe { std::ptr::read_volatile(b) });
        }
        let _ = self.mmap.advise_range(memmap2::Advice::Random, lo, hi - lo);
        std::hint::black_box(acc);
        hi - lo
    }

    /// Dequantise a whole tensor to f32 (row-major in ggml order, i.e.
    /// `dims[0]` fastest). Supports every type of [`dequant::dequantize`].
    pub fn dequantize_f32(&self, t: &TensorInfo) -> Result<Vec<f32>, Error> {
        let bytes = self.tensor_bytes(t);
        let n = t.n_elements() as usize;
        let mut out = vec![0.0f32; n];
        self.dequantize_into(t, bytes, &mut out)?;
        Ok(out)
    }

    /// Dequantise rows `[row0, row0 + n_rows)` of a 2-D tensor, where a row is
    /// `dims[0]` elements (e.g. one token's embedding).
    pub fn dequantize_rows_f32(
        &self,
        t: &TensorInfo,
        row0: usize,
        n_rows: usize,
    ) -> Result<Vec<f32>, Error> {
        let n_in = *t.dims.first().unwrap_or(&1) as usize;
        let total_rows = t.n_elements() as usize / n_in.max(1);
        let row_end = row0.checked_add(n_rows).ok_or_else(|| {
            Error::Format(format!("tensor '{}': row range overflows usize", t.name))
        })?;
        if row_end > total_rows {
            return Err(Error::Format(format!(
                "tensor '{}': rows {}..{} out of range ({} rows)",
                t.name,
                row0,
                row_end,
                total_rows
            )));
        }
        let (blk, blk_bytes) = type_block(t.ggml_type).ok_or_else(|| Error::UnsupportedType {
            tensor: t.name.clone(),
            ggml_type: t.ggml_type,
        })?;
        if !(n_in as u64).is_multiple_of(blk) {
            return Err(Error::Format(format!(
                "tensor '{}': row length {} not a multiple of block size {}",
                t.name, n_in, blk
            )));
        }
        let row_bytes = (n_in / blk as usize)
            .checked_mul(blk_bytes as usize)
            .ok_or_else(|| Error::Format(format!("tensor '{}': row_bytes overflows usize", t.name)))?;
        let byte_lo = row0
            .checked_mul(row_bytes)
            .ok_or_else(|| Error::Format(format!("tensor '{}': byte offset overflows usize", t.name)))?;
        let byte_hi = row_end
            .checked_mul(row_bytes)
            .ok_or_else(|| Error::Format(format!("tensor '{}': byte end overflows usize", t.name)))?;
        let all = self.tensor_bytes(t);
        let bytes = all.get(byte_lo..byte_hi).ok_or_else(|| {
            Error::Format(format!("tensor '{}': byte range {}..{} exceeds tensor length {}", t.name, byte_lo, byte_hi, all.len()))
        })?;
        let n_out = n_rows
            .checked_mul(n_in)
            .ok_or_else(|| Error::Format(format!("tensor '{}': output size overflows usize", t.name)))?;
        let mut out = vec![0.0f32; n_out];
        self.dequantize_into(t, bytes, &mut out)?;
        Ok(out)
    }

    fn dequantize_into(&self, t: &TensorInfo, bytes: &[u8], out: &mut [f32]) -> Result<(), Error> {
        if dequant::dequantize(t.ggml_type, bytes, out) {
            Ok(())
        } else {
            Err(Error::UnsupportedType { tensor: t.name.clone(), ggml_type: t.ggml_type })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn s(buf: &mut Vec<u8>, v: &str) {
        buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
        buf.extend_from_slice(v.as_bytes());
    }

    /// Build a tiny GGUF v3 in memory exercising every KV type and three
    /// tensor types, then read it back.
    fn synth() -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&3u64.to_le_bytes()); // tensors
        b.extend_from_slice(&8u64.to_le_bytes()); // kvs

        s(&mut b, "general.architecture");
        b.extend_from_slice(&8u32.to_le_bytes());
        s(&mut b, "qwen35");

        s(&mut b, "a.u32");
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&7u32.to_le_bytes());

        s(&mut b, "a.f32");
        b.extend_from_slice(&6u32.to_le_bytes());
        b.extend_from_slice(&1.5f32.to_le_bytes());

        s(&mut b, "a.bool");
        b.extend_from_slice(&7u32.to_le_bytes());
        b.push(1);

        s(&mut b, "a.i64");
        b.extend_from_slice(&11u32.to_le_bytes());
        b.extend_from_slice(&(-5i64).to_le_bytes());

        // string array (must be fully consumed)
        s(&mut b, "a.strs");
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&8u32.to_le_bytes());
        b.extend_from_slice(&3u64.to_le_bytes());
        for v in ["x", "", "hello"] {
            s(&mut b, v);
        }

        // i32 array
        s(&mut b, "a.ints");
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&5u32.to_le_bytes());
        b.extend_from_slice(&4u64.to_le_bytes());
        for v in [11i32, 11, 10, 0] {
            b.extend_from_slice(&v.to_le_bytes());
        }

        // bool array
        s(&mut b, "a.bools");
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&7u32.to_le_bytes());
        b.extend_from_slice(&2u64.to_le_bytes());
        b.extend_from_slice(&[1, 0]);

        // tensors: f32 [2,2] @0, bf16 [4] @32, ptq1_0 [128,1] @64
        s(&mut b, "t.f32");
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&2u64.to_le_bytes());
        b.extend_from_slice(&2u64.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());

        s(&mut b, "t.bf16");
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&4u64.to_le_bytes());
        b.extend_from_slice(&30u32.to_le_bytes());
        b.extend_from_slice(&32u64.to_le_bytes());

        s(&mut b, "t.tern");
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&128u64.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&143u32.to_le_bytes());
        b.extend_from_slice(&64u64.to_le_bytes());

        while b.len() % 32 != 0 {
            b.push(0);
        }
        let data_start = b.len();
        for v in [1.0f32, 2.0, 3.0, 4.0] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.resize(data_start + 32, 0);
        for v in [1.0f32, -2.0, 0.5, 0.0] {
            b.extend_from_slice(&quant::f32_to_bf16(v).to_le_bytes());
        }
        b.resize(data_start + 64, 0);
        let mut blk = [0x80u8; 28]; // all-zero trits
        blk[0] = 0xAB; // +1 at element 0, -1 at 16/32/48/64
        blk[26..28].copy_from_slice(&quant::f32_to_f16(0.5).to_le_bytes());
        b.extend_from_slice(&blk);
        b
    }

    fn open_synth() -> GgufFile {
        let dir = std::env::temp_dir();
        let path = dir.join(format!(
            "decodrs-gguf-test-{}-{:?}.gguf",
            std::process::id(),
            std::thread::current().id()
        ));
        File::create(&path).unwrap().write_all(&synth()).unwrap();
        let g = GgufFile::open(&path).unwrap();
        std::fs::remove_file(&path).ok();
        g
    }

    #[test]
    fn synthetic_metadata() {
        let g = open_synth();
        assert_eq!(g.version(), 3);
        assert_eq!(g.meta_str("general.architecture"), Some("qwen35"));
        assert_eq!(g.meta_u32("a.u32"), Some(7));
        assert_eq!(g.meta_f32("a.f32"), Some(1.5));
        assert_eq!(g.meta_bool("a.bool"), Some(true));
        assert_eq!(g.meta_i64("a.i64"), Some(-5));
        assert_eq!(g.meta_u32("a.i64"), None);
        assert_eq!(
            g.meta_str_array("a.strs").unwrap(),
            &["x".to_string(), String::new(), "hello".to_string()]
        );
        assert_eq!(g.meta_i64_array("a.ints").unwrap(), vec![11, 11, 10, 0]);
        assert_eq!(g.meta_i64_array("a.bools").unwrap(), vec![1, 0]);
        assert!(g.meta("missing").is_none());
        assert_eq!(g.meta_iter().count(), 8);
    }

    #[test]
    fn synthetic_tensors() {
        let g = open_synth();
        assert_eq!(g.tensors().len(), 3);
        let t = g.tensor("t.f32").unwrap();
        assert_eq!((t.dims.clone(), t.nbytes), (vec![2, 2], 16));
        assert_eq!(g.dequantize_f32(t).unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(g.dequantize_rows_f32(t, 1, 1).unwrap(), vec![3.0, 4.0]);

        let t = g.tensor("t.bf16").unwrap();
        assert_eq!(t.nbytes, 8);
        assert_eq!(g.dequantize_f32(t).unwrap(), vec![1.0, -2.0, 0.5, 0.0]);

        let t = g.tensor("t.tern").unwrap();
        assert_eq!(t.nbytes, 28);
        assert_eq!(g.tensor_bytes(t)[0], 0xAB);
        let w = g.dequantize_f32(t).unwrap();
        assert_eq!(w[0], 0.5);
        assert_eq!(w[16], -0.5);
        assert_eq!(w.iter().filter(|&&v| v != 0.0).count(), 5);
    }

    #[test]
    fn rejects_garbage() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("decodrs-gguf-bad-{}.gguf", std::process::id()));
        File::create(&path).unwrap().write_all(b"NOPE....").unwrap();
        assert!(matches!(GgufFile::open(&path), Err(Error::Format(_))));
        // truncated mid-KV
        let mut b = synth();
        b.truncate(60);
        File::create(&path).unwrap().write_all(&b).unwrap();
        assert!(matches!(GgufFile::open(&path), Err(Error::Format(_))));

        // huge n_tensors / n_kv header must not OOM
        let mut bad_counts = Vec::new();
        bad_counts.extend_from_slice(b"GGUF");
        bad_counts.extend_from_slice(&3u32.to_le_bytes());
        bad_counts.extend_from_slice(&(1u64 << 40).to_le_bytes());
        bad_counts.extend_from_slice(&(1u64 << 40).to_le_bytes());
        File::create(&path).unwrap().write_all(&bad_counts).unwrap();
        assert!(matches!(GgufFile::open(&path), Err(Error::Format(_))));

        // deeply nested array must fail cleanly instead of overflowing the stack
        let mut nested = Vec::new();
        nested.extend_from_slice(b"GGUF");
        nested.extend_from_slice(&3u32.to_le_bytes());
        nested.extend_from_slice(&0u64.to_le_bytes()); // n_tensors
        nested.extend_from_slice(&1u64.to_le_bytes()); // n_kv
        nested.extend_from_slice(&1u64.to_le_bytes()); // key len
        nested.push(b'k');
        nested.extend_from_slice(&9u32.to_le_bytes()); // array value
        for _ in 0..64 {
            nested.extend_from_slice(&9u32.to_le_bytes()); // elem type = array
            nested.extend_from_slice(&1u64.to_le_bytes()); // len = 1
        }
        File::create(&path).unwrap().write_all(&nested).unwrap();
        assert!(matches!(GgufFile::open(&path), Err(Error::Format(_))));

        // MetaValue::as_u64 preserves values > i64::MAX
        assert_eq!(MetaValue::U64(u64::MAX).as_u64(), Some(u64::MAX));

        // prefetch on out-of-bounds TensorInfo must not UB
        let g = open_synth();
        let oob = TensorInfo { name: "bad".into(), dims: vec![1], ggml_type: 0, offset: u64::MAX - 8, nbytes: 64 };
        assert_eq!(g.prefetch(&oob), 0);

        std::fs::remove_file(&path).ok();
    }

    fn model_path() -> Option<std::path::PathBuf> {
        std::env::var_os("DECODRS_MODEL").map(Into::into)
    }

    /// Header counts of the real model. Run with
    /// `DECODRS_MODEL=/path/to/Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf cargo test`.
    #[test]
    fn real_model_header_counts() {
        let Some(path) = model_path() else {
            eprintln!("DECODRS_MODEL not set; skipping");
            return;
        };
        let g = GgufFile::open(&path).unwrap();
        assert_eq!(g.meta_str("general.architecture"), Some("qwen35"));
        assert_eq!(g.tensors().len(), 867);
        let count = |ty| g.tensors().iter().filter(|t| t.ggml_type == ty).count();
        assert_eq!(count(ggml_type::PTQ1_0), 402);
        assert_eq!(count(ggml_type::BF16), 96);
        // the directory must tile the data section without overlap
        let mut spans: Vec<_> = g.tensors().iter().map(|t| (t.offset, t.nbytes)).collect();
        spans.sort();
        for w in spans.windows(2) {
            assert!(w[0].0 + w[0].1 <= w[1].0, "overlapping tensors");
            assert!(
                w[1].0 - (w[0].0 + w[0].1) < g.alignment(),
                "unexplained gap"
            );
        }
        // the MTP head (blk.64) was grafted from a Q4_K_M donor
        assert_eq!(count(ggml_type::F32), 360);
        assert_eq!(count(ggml_type::Q8_0), 2);
        assert_eq!(count(ggml_type::Q4_K), 1);
        assert_eq!(count(ggml_type::Q6_K), 6);
        // every tensor type in this file is dequantisable; spot-check one of each
        for name in [
            "blk.0.ssm_conv1d.weight",
            "blk.0.ssm_alpha.weight",
            "blk.3.attn_k.weight",
            "blk.64.attn_k.weight",
            "blk.64.attn_output.weight",
        ] {
            let t = g.tensor(name).unwrap();
            let w = g.dequantize_f32(t).unwrap();
            assert_eq!(w.len() as u64, t.n_elements());
            assert!(w.iter().all(|v| v.is_finite()), "{name}");
            let rms = (w.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / w.len() as f64).sqrt();
            assert!(rms > 1e-4 && rms < 10.0, "{name}: implausible rms {rms}");
        }
        // Q4_K rows of the draft head's embedding table
        let t = g.tensor("blk.64.nextn.embed_tokens.weight").unwrap();
        let rows = g.dequantize_rows_f32(t, 1000, 2).unwrap();
        assert_eq!(rows.len(), 2 * 5120);
        assert!(rows.iter().all(|v| v.is_finite()) && rows.iter().any(|&v| v != 0.0));
        let t = g.tensor("output_norm.weight").unwrap();
        let w = g.dequantize_f32(t).unwrap();
        assert_eq!(
            w.len() as u32,
            g.meta_u32("qwen35.embedding_length").unwrap()
        );
        assert!(w.iter().all(|v| v.is_finite()));
    }
}
