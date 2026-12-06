//! GGUF v3 reader/writer. Owner: WS1.
//!
//! Layout: magic `GGUF`, u32 version (3), u64 tensor count, u64 metadata KV count, KV pairs,
//! tensor infos, padding to `general.alignment` (default 32), tensor data region.
//! All integers little-endian. Strings are u64 length + UTF-8 bytes.
//!
//! Dimension order: GGUF stores dims innermost-first; `TensorInfo::shape` is outermost-first,
//! so reader and writer reverse them.
//!
//! dtype map: GGUF type 0=F32, 1=F16, 30=BF16, 8=Q8_0. K-quants (Q4_0=2, Q4_K=12, Q5_K=13,
//! Q6_K=14) are readable through [`GgufFile::tensor_f32`] / [`GgufFile::transcode`] but are not
//! part of `ModelSource::tensors()` (the `DType` contract has no variant for them).
//!
//! Cautreo-private type id for `DType::QG { bits, group }` (not a real ggml type):
//! `QG_TYPE_BASE + bits * 256 + group` with `QG_TYPE_BASE = 0x1000` (4096), bits in 1..=8 and
//! group in {32, 64, 128}. Example: QG 4-bit group 32 = 4096 + 1024 + 32 = 5152.
//! Writer and reader are symmetric; other GGUF tools will reject these ids.

use crate::error::{FormatError, Result};
use crate::MetaValue;

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
pub const GGUF_VERSION: u32 = 3;
pub const DEFAULT_ALIGNMENT: u64 = 32;
pub const QG_TYPE_BASE: u32 = 0x1000;

const MAX_ARRAY_DEPTH: usize = 4;

// GGUF metadata value type ids.
const T_U8: u32 = 0;
const T_I8: u32 = 1;
const T_U16: u32 = 2;
const T_I16: u32 = 3;
const T_U32: u32 = 4;
const T_I32: u32 = 5;
const T_F32: u32 = 6;
const T_BOOL: u32 = 7;
const T_STR: u32 = 8;
const T_ARR: u32 = 9;
const T_U64: u32 = 10;
const T_I64: u32 = 11;
const T_F64: u32 = 12;

/// Bounds-checked little-endian cursor.
struct Cur<'a> {
    d: &'a [u8],
    p: usize,
}

impl<'a> Cur<'a> {
    fn remaining(&self) -> usize {
        self.d.len() - self.p
    }
    fn take(&mut self, n: usize, what: &'static str) -> Result<&'a [u8]> {
        if n > self.remaining() {
            return Err(FormatError::Truncated(what));
        }
        let s = &self.d[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    fn u8(&mut self, w: &'static str) -> Result<u8> {
        Ok(self.take(1, w)?[0])
    }
    fn u16(&mut self, w: &'static str) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2, w)?.try_into().unwrap()))
    }
    fn u32(&mut self, w: &'static str) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4, w)?.try_into().unwrap()))
    }
    fn u64(&mut self, w: &'static str) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8, w)?.try_into().unwrap()))
    }
    fn string(&mut self, w: &'static str) -> Result<String> {
        let n = self.u64(w)?;
        let n = usize::try_from(n).map_err(|_| FormatError::Invalid("string length".into()))?;
        let b = self.take(n, w)?;
        String::from_utf8(b.to_vec()).map_err(|_| FormatError::Invalid(format!("{w}: not UTF-8")))
    }
}

/// Parsed fixed header + metadata. Produced by [`parse_metadata`].
#[derive(Debug, Clone, PartialEq)]
pub struct GgufHeader {
    pub version: u32,
    pub tensor_count: u64,
    pub meta: Vec<(String, MetaValue)>,
}

fn read_value(c: &mut Cur, ty: u32, depth: usize) -> Result<MetaValue> {
    Ok(match ty {
        T_U8 => MetaValue::Int(c.u8("u8")? as i64),
        T_I8 => MetaValue::Int(c.u8("i8")? as i8 as i64),
        T_U16 => MetaValue::Int(c.u16("u16")? as i64),
        T_I16 => MetaValue::Int(c.u16("i16")? as i16 as i64),
        T_U32 => MetaValue::Int(c.u32("u32")? as i64),
        T_I32 => MetaValue::Int(c.u32("i32")? as i32 as i64),
        T_U64 => {
            let v = c.u64("u64")?;
            MetaValue::Int(i64::try_from(v).map_err(|_| {
                FormatError::Unsupported("u64 metadata value above i64::MAX".into())
            })?)
        }
        T_I64 => MetaValue::Int(c.u64("i64")? as i64),
        T_F32 => MetaValue::Float(f32::from_bits(c.u32("f32")?) as f64),
        T_F64 => MetaValue::Float(f64::from_bits(c.u64("f64")?)),
        T_BOOL => match c.u8("bool")? {
            0 => MetaValue::Bool(false),
            1 => MetaValue::Bool(true),
            b => return Err(FormatError::Invalid(format!("bool byte {b}"))),
        },
        T_STR => MetaValue::Str(c.string("string")?),
        T_ARR => {
            if depth >= MAX_ARRAY_DEPTH {
                return Err(FormatError::Invalid("array nesting too deep".into()));
            }
            let et = c.u32("array type")?;
            let n = c.u64("array count")?;
            // Every element takes at least one byte, so a larger count cannot be valid.
            if n > c.remaining() as u64 {
                return Err(FormatError::Invalid(format!("array count {n} too large")));
            }
            let mut v = Vec::with_capacity(n as usize);
            for _ in 0..n {
                v.push(read_value(c, et, depth + 1)?);
            }
            MetaValue::Array(v)
        }
        t => return Err(FormatError::Invalid(format!("unknown metadata type {t}"))),
    })
}

fn read_header(c: &mut Cur) -> Result<GgufHeader> {
    if c.take(4, "magic")? != GGUF_MAGIC {
        return Err(FormatError::Invalid("bad magic".into()));
    }
    let version = c.u32("version")?;
    if version != GGUF_VERSION {
        return Err(FormatError::Unsupported(format!("GGUF version {version}")));
    }
    let tensor_count = c.u64("tensor count")?;
    let kv_count = c.u64("kv count")?;
    // A KV pair needs at least 8 (key len) + 4 (type) bytes; an info at least 8+4+8+4+8.
    if kv_count > (c.remaining() / 12) as u64 {
        return Err(FormatError::Invalid(format!(
            "kv count {kv_count} too large"
        )));
    }
    let mut meta: Vec<(String, MetaValue)> = Vec::with_capacity(kv_count as usize);
    for _ in 0..kv_count {
        let key = c.string("key")?;
        let ty = c.u32("value type")?;
        let v = read_value(c, ty, 0)?;
        if meta.iter().any(|(k, _)| *k == key) {
            return Err(FormatError::Invalid(format!("duplicate key {key}")));
        }
        meta.push((key, v));
    }
    Ok(GgufHeader {
        version,
        tensor_count,
        meta,
    })
}

/// Parses the header and metadata only. Returns the header and the byte offset where tensor
/// infos begin.
pub fn parse_metadata(data: &[u8]) -> Result<(GgufHeader, usize)> {
    let mut c = Cur { d: data, p: 0 };
    let h = read_header(&mut c)?;
    Ok((h, c.p))
}

#[cfg(test)]
pub(crate) mod testutil {
    //! Raw byte builders used by tests (independent of the production writer).
    pub fn s(out: &mut Vec<u8>, v: &str) {
        out.extend((v.len() as u64).to_le_bytes());
        out.extend(v.as_bytes());
    }
    pub fn header(tensors: u64, kvs: u64) -> Vec<u8> {
        let mut o = b"GGUF".to_vec();
        o.extend(3u32.to_le_bytes());
        o.extend(tensors.to_le_bytes());
        o.extend(kvs.to_le_bytes());
        o
    }
}

#[cfg(test)]
mod tests {
    use super::testutil::*;
    use super::*;

    fn kv(o: &mut Vec<u8>, key: &str, ty: u32, val: &[u8]) {
        s(o, key);
        o.extend(ty.to_le_bytes());
        o.extend(val);
    }

    #[test]
    fn parses_all_scalar_types() {
        let mut o = header(0, 12);
        kv(&mut o, "u8", T_U8, &[200]);
        kv(&mut o, "i8", T_I8, &[0xff]);
        kv(&mut o, "u16", T_U16, &65535u16.to_le_bytes());
        kv(&mut o, "i16", T_I16, &(-2i16).to_le_bytes());
        kv(&mut o, "u32", T_U32, &4_000_000_000u32.to_le_bytes());
        kv(&mut o, "i32", T_I32, &(-5i32).to_le_bytes());
        kv(&mut o, "f32", T_F32, &1.5f32.to_le_bytes());
        kv(&mut o, "bool", T_BOOL, &[1]);
        let mut st = Vec::new();
        s(&mut st, "héllo");
        kv(&mut o, "str", T_STR, &st);
        kv(&mut o, "u64", T_U64, &42u64.to_le_bytes());
        kv(&mut o, "i64", T_I64, &(-7i64).to_le_bytes());
        kv(&mut o, "f64", T_F64, &(-0.25f64).to_le_bytes());
        let (h, pos) = parse_metadata(&o).unwrap();
        assert_eq!(pos, o.len());
        let get = |k: &str| h.meta.iter().find(|(n, _)| n == k).unwrap().1.clone();
        assert_eq!(get("u8"), MetaValue::Int(200));
        assert_eq!(get("i8"), MetaValue::Int(-1));
        assert_eq!(get("u16"), MetaValue::Int(65535));
        assert_eq!(get("i16"), MetaValue::Int(-2));
        assert_eq!(get("u32"), MetaValue::Int(4_000_000_000));
        assert_eq!(get("i32"), MetaValue::Int(-5));
        assert_eq!(get("f32"), MetaValue::Float(1.5));
        assert_eq!(get("bool"), MetaValue::Bool(true));
        assert_eq!(get("str"), MetaValue::Str("héllo".into()));
        assert_eq!(get("u64"), MetaValue::Int(42));
        assert_eq!(get("i64"), MetaValue::Int(-7));
        assert_eq!(get("f64"), MetaValue::Float(-0.25));
    }

    #[test]
    fn parses_arrays_including_nested() {
        let mut o = header(0, 2);
        let mut a = Vec::new();
        a.extend(T_STR.to_le_bytes());
        a.extend(2u64.to_le_bytes());
        s(&mut a, "a");
        s(&mut a, "bc");
        kv(&mut o, "strs", T_ARR, &a);
        let mut n = Vec::new();
        n.extend(T_ARR.to_le_bytes());
        n.extend(1u64.to_le_bytes());
        n.extend(T_U8.to_le_bytes());
        n.extend(2u64.to_le_bytes());
        n.extend([7u8, 8]);
        kv(&mut o, "nested", T_ARR, &n);
        let (h, _) = parse_metadata(&o).unwrap();
        assert_eq!(
            h.meta[0].1,
            MetaValue::Array(vec![
                MetaValue::Str("a".into()),
                MetaValue::Str("bc".into())
            ])
        );
        assert_eq!(
            h.meta[1].1,
            MetaValue::Array(vec![MetaValue::Array(vec![
                MetaValue::Int(7),
                MetaValue::Int(8)
            ])])
        );
    }

    #[test]
    fn rejects_bad_inputs() {
        assert!(parse_metadata(b"").is_err());
        assert!(parse_metadata(b"GGML\x03\0\0\0").is_err());
        let mut v2 = header(0, 0);
        v2[4] = 2;
        assert!(matches!(
            parse_metadata(&v2),
            Err(FormatError::Unsupported(_))
        ));
        // absurd kv count
        assert!(parse_metadata(&header(0, u64::MAX)).is_err());
        // absurd array count
        let mut o = header(0, 1);
        let mut a = Vec::new();
        a.extend(T_U8.to_le_bytes());
        a.extend(u64::MAX.to_le_bytes());
        kv(&mut o, "x", T_ARR, &a);
        assert!(parse_metadata(&o).is_err());
        // absurd string length
        let mut o = header(0, 1);
        o.extend(u64::MAX.to_le_bytes());
        assert!(parse_metadata(&o).is_err());
        // unknown type, bad bool, u64 overflow, duplicate key
        let mut o = header(0, 1);
        kv(&mut o, "x", 99, &[]);
        assert!(parse_metadata(&o).is_err());
        let mut o = header(0, 1);
        kv(&mut o, "x", T_BOOL, &[2]);
        assert!(parse_metadata(&o).is_err());
        let mut o = header(0, 1);
        kv(&mut o, "x", T_U64, &u64::MAX.to_le_bytes());
        assert!(parse_metadata(&o).is_err());
        let mut o = header(0, 2);
        kv(&mut o, "x", T_U8, &[1]);
        kv(&mut o, "x", T_U8, &[2]);
        assert!(parse_metadata(&o).is_err());
    }

    #[test]
    fn deep_nesting_is_rejected_not_overflowed() {
        let mut o = header(0, 1);
        s(&mut o, "x");
        for _ in 0..200 {
            o.extend(T_ARR.to_le_bytes());
            o.extend(1u64.to_le_bytes());
        }
        o.extend(T_ARR.to_le_bytes());
        assert!(parse_metadata(&o).is_err());
    }
}
