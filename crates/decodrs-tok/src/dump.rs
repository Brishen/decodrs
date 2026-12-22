//! Reader for the `BTOKDUMP1` vocab dump written by `tools/dump_vocab.py`
//! (used by tests and tools; production feeds `VocabData` from the GGUF reader).
//!
//! Layout (little endian): `b"BTOKDUMP1\n"`, str model, str pre,
//! u32 n + n*str tokens, u32 n + n*i32 token types, u32 n + n*str merges,
//! 14 * i64 ids (bos eos eot eom unk sep padding mask fim_pre fim_suf fim_mid
//! fim_pad fim_rep fim_sep; -1 = absent), i8 add_bos (-1 = absent).
//! str = u32 len + bytes.

use crate::VocabData;

struct R<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> R<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.p.checked_add(n).ok_or_else(|| "truncated vocab dump".to_string())?;
        if end > self.b.len() {
            return Err("truncated vocab dump".into());
        }
        let s = &self.b[self.p..end];
        self.p = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn bytes(&mut self) -> Result<Vec<u8>, String> {
        let n = self.u32()? as usize;
        Ok(self.take(n)?.to_vec())
    }
    fn string(&mut self) -> Result<String, String> {
        String::from_utf8(self.bytes()?).map_err(|e| e.to_string())
    }
}

pub fn load(path: &std::path::Path) -> Result<VocabData, String> {
    let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut r = R { b: &data, p: 0 };
    if r.take(10)? != b"BTOKDUMP1\n" {
        return Err("not a BTOKDUMP1 file".into());
    }
    let mut v = VocabData {
        model: r.string()?,
        pre: r.string()?,
        ..Default::default()
    };
    let n = r.u32()? as usize;
    v.tokens = (0..n).map(|_| r.bytes()).collect::<Result<_, _>>()?;
    let n = r.u32()? as usize;
    v.token_types = (0..n)
        .map(|_| r.u32().map(|x| x as i32))
        .collect::<Result<_, _>>()?;
    let n = r.u32()? as usize;
    v.merges = (0..n).map(|_| r.string()).collect::<Result<_, _>>()?;
    let mut ids = [None; 14];
    for id in ids.iter_mut() {
        let x = i64::from_le_bytes(r.take(8)?.try_into().unwrap());
        *id = u32::try_from(x).ok();
    }
    v.bos_id = ids[0];
    v.eos_id = ids[1];
    v.eot_id = ids[2];
    v.eom_id = ids[3];
    v.pad_id = ids[6];
    v.fim_pad_id = ids[11];
    v.fim_rep_id = ids[12];
    v.fim_sep_id = ids[13];
    v.add_bos = r.take(1)?[0] as i8 == 1;
    Ok(v)
}
