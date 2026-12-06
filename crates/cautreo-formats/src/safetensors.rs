//! safetensors reader (single file). Owner: WS1.
//!
//! Layout: u64 LE header length N, N bytes of JSON, then the data region. Each JSON entry is
//! `{"dtype": "F32", "shape": [..], "data_offsets": [begin, end]}` with offsets relative to the
//! data region; the optional `__metadata__` object (string -> string) becomes `MetaValue::Str`.
//! Shapes are outermost-first already. Supported dtypes: F32, F16, BF16; any other dtype is an
//! error (nothing is dropped silently). Sharded checkpoints (`model.safetensors.index.json`)
//! are not handled here.

use crate::error::{FormatError, Result};
use crate::{MetaValue, ModelSource, TensorInfo};
use cautreo_tensor::DType;
use sha2::{Digest, Sha256};

/// Largest accepted JSON header (the reference implementation uses the same 100 MB cap).
const MAX_HEADER: u64 = 100 * 1024 * 1024;

pub struct SafetensorsFile {
    data: Vec<u8>,
    data_start: usize,
    meta: Vec<(String, MetaValue)>,
    infos: Vec<TensorInfo>,
    sha: String,
}

fn dtype_of(s: &str) -> Result<DType> {
    match s {
        "F32" => Ok(DType::F32),
        "F16" => Ok(DType::F16),
        "BF16" => Ok(DType::BF16),
        other => Err(FormatError::Unsupported(format!(
            "safetensors dtype {other}"
        ))),
    }
}

fn bad(m: impl Into<String>) -> FormatError {
    FormatError::Invalid(m.into())
}

impl SafetensorsFile {
    pub fn parse(data: Vec<u8>) -> Result<Self> {
        let n = u64::from_le_bytes(
            data.get(..8)
                .ok_or(FormatError::Truncated("header length"))?
                .try_into()
                .unwrap(),
        );
        if n > MAX_HEADER {
            return Err(bad(format!("header length {n} too large")));
        }
        let n = n as usize;
        let data_start = 8usize
            .checked_add(n)
            .filter(|&e| e <= data.len())
            .ok_or(FormatError::Truncated("json header"))?;
        let json: serde_json::Value = serde_json::from_slice(&data[8..data_start])
            .map_err(|e| bad(format!("json header: {e}")))?;
        let obj = json
            .as_object()
            .ok_or_else(|| bad("header is not an object"))?;
        let region = (data.len() - data_start) as u64;

        let mut meta = Vec::new();
        let mut infos = Vec::new();
        for (name, v) in obj {
            if name == "__metadata__" {
                let m = v
                    .as_object()
                    .ok_or_else(|| bad("__metadata__ is not an object"))?;
                for (k, val) in m {
                    let s = val
                        .as_str()
                        .ok_or_else(|| bad(format!("__metadata__.{k} is not a string")))?;
                    meta.push((k.clone(), MetaValue::Str(s.to_string())));
                }
                continue;
            }
            let dtype = dtype_of(
                v.get("dtype")
                    .and_then(|d| d.as_str())
                    .ok_or_else(|| bad(format!("{name}: missing dtype")))?,
            )?;
            let shape = v
                .get("shape")
                .and_then(|s| s.as_array())
                .ok_or_else(|| bad(format!("{name}: missing shape")))?
                .iter()
                .map(|d| {
                    d.as_u64()
                        .and_then(|d| usize::try_from(d).ok())
                        .ok_or_else(|| bad(format!("{name}: bad dim")))
                })
                .collect::<Result<Vec<usize>>>()?;
            let offs = v
                .get("data_offsets")
                .and_then(|o| o.as_array())
                .filter(|o| o.len() == 2)
                .ok_or_else(|| bad(format!("{name}: bad data_offsets")))?;
            let (b, e) = match (offs[0].as_u64(), offs[1].as_u64()) {
                (Some(b), Some(e)) if b <= e => (b, e),
                _ => return Err(bad(format!("{name}: bad data_offsets"))),
            };
            if e > region {
                return Err(FormatError::Truncated("tensor data"));
            }
            let numel = shape
                .iter()
                .try_fold(1usize, |a, &d| a.checked_mul(d))
                .ok_or_else(|| bad(format!("{name}: element overflow")))?;
            let want = dtype
                .bytes_for(numel)
                .ok_or_else(|| bad(format!("{name}: size overflow")))?
                as u64;
            if e - b != want {
                return Err(bad(format!(
                    "{name}: data_offsets span {} bytes, shape needs {want}",
                    e - b
                )));
            }
            infos.push(TensorInfo {
                name: name.clone(),
                dtype,
                shape,
                offset: b,
                len: e - b,
            });
        }
        infos.sort_by(|a, b| a.offset.cmp(&b.offset).then_with(|| a.name.cmp(&b.name)));
        let sha = Sha256::digest(&data)
            .iter()
            .map(|x| format!("{x:02x}"))
            .collect();
        Ok(Self {
            data,
            data_start,
            meta,
            infos,
            sha,
        })
    }

    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let data = std::fs::read(path)
            .map_err(|e| FormatError::Invalid(format!("cannot read file: {e}")))?;
        Self::parse(data)
    }

    /// Length of the data region (bytes after the JSON header).
    pub(crate) fn data_len(&self) -> u64 {
        (self.data.len() - self.data_start) as u64
    }

    pub fn find(&self, name: &str) -> Option<&TensorInfo> {
        self.infos.iter().find(|t| t.name == name)
    }
}

impl ModelSource for SafetensorsFile {
    fn tensors(&self) -> &[TensorInfo] {
        &self.infos
    }
    fn meta(&self, key: &str) -> Option<&MetaValue> {
        self.meta.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
    fn tensor_bytes(&self, info: &TensorInfo) -> std::io::Result<&[u8]> {
        let range = usize::try_from(info.offset)
            .ok()
            .and_then(|o| self.data_start.checked_add(o))
            .and_then(|s| {
                usize::try_from(info.len)
                    .ok()
                    .and_then(|l| s.checked_add(l))
                    .map(|e| s..e)
            });
        range
            .and_then(|r| self.data.get(r))
            .ok_or_else(|| FormatError::Truncated("tensor data").into())
    }
    fn weights_sha256(&self) -> &str {
        &self.sha
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn build(header: serde_json::Value, data: &[u8]) -> Vec<u8> {
        let h = serde_json::to_vec(&header).unwrap();
        let mut o = (h.len() as u64).to_le_bytes().to_vec();
        o.extend(h);
        o.extend(data);
        o
    }

    fn sample() -> Vec<u8> {
        let a: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let mut data = a.clone();
        data.extend([0x00, 0x3c]); // f16 1.0
        data.extend([0x80, 0x3f]); // bf16 1.0
        build(
            json!({
                "__metadata__": {"format": "pt"},
                "w": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]},
                "h": {"dtype": "F16", "shape": [1], "data_offsets": [24, 26]},
                "b": {"dtype": "BF16", "shape": [1], "data_offsets": [26, 28]},
            }),
            &data,
        )
    }

    #[test]
    fn reads_tensors_and_metadata() {
        let f = SafetensorsFile::parse(sample()).unwrap();
        let t = f.tensors();
        assert_eq!(t.len(), 3);
        assert_eq!(t[0].name, "w");
        assert_eq!(t[0].shape, vec![2, 3]); // outermost first, not reversed
        assert_eq!(t[0].dtype, DType::F32);
        assert_eq!(t[1].dtype, DType::F16);
        assert_eq!(t[2].dtype, DType::BF16);
        assert_eq!(f.tensor_bytes(&t[0]).unwrap().len(), 24);
        assert_eq!(f.tensor_bytes(&t[1]).unwrap(), &[0x00, 0x3c]);
        assert_eq!(f.tensor_bytes(&t[2]).unwrap(), &[0x80, 0x3f]);
        assert_eq!(f.meta("format"), Some(&MetaValue::Str("pt".into())));
        assert_eq!(f.weights_sha256().len(), 64);
        assert!(f.find("w").is_some() && f.find("zz").is_none());
    }

    #[test]
    fn scalar_and_empty_file() {
        let f = SafetensorsFile::parse(build(json!({}), &[])).unwrap();
        assert!(f.tensors().is_empty());
        let f = SafetensorsFile::parse(build(
            json!({"s": {"dtype": "F32", "shape": [], "data_offsets": [0, 4]}}),
            &[0, 0, 0x80, 0x3f],
        ))
        .unwrap();
        assert_eq!(f.tensors()[0].shape, Vec::<usize>::new());
    }

    #[test]
    fn rejects_malformed() {
        let e = |h: serde_json::Value, d: &[u8]| SafetensorsFile::parse(build(h, d)).is_err();
        // size mismatch, out of range, reversed offsets, bad dtype, missing fields
        assert!(e(
            json!({"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}}),
            &[0; 8]
        ));
        assert!(e(
            json!({"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}),
            &[0; 4]
        ));
        assert!(e(
            json!({"a": {"dtype": "F32", "shape": [1], "data_offsets": [4, 0]}}),
            &[0; 8]
        ));
        assert!(matches!(
            SafetensorsFile::parse(build(
                json!({"a": {"dtype": "I64", "shape": [1], "data_offsets": [0, 8]}}),
                &[0; 8]
            )),
            Err(FormatError::Unsupported(_))
        ));
        assert!(e(
            json!({"a": {"shape": [1], "data_offsets": [0, 4]}}),
            &[0; 4]
        ));
        assert!(e(json!([1, 2]), &[]));
        // overflowing shape
        assert!(e(
            json!({"a": {"dtype": "F32", "shape": [u64::MAX, 2], "data_offsets": [0, 0]}}),
            &[]
        ));
        // absurd header length, not JSON
        let mut huge = u64::MAX.to_le_bytes().to_vec();
        huge.extend([0; 16]);
        assert!(SafetensorsFile::parse(huge).is_err());
        let mut junk = 4u64.to_le_bytes().to_vec();
        junk.extend(b"nope");
        assert!(SafetensorsFile::parse(junk).is_err());
        assert!(SafetensorsFile::parse(vec![]).is_err());
    }

    #[test]
    fn truncation_at_every_offset_never_panics() {
        let full = sample();
        assert!(SafetensorsFile::parse(full.clone()).is_ok());
        for n in 0..full.len() {
            assert!(
                SafetensorsFile::parse(full[..n].to_vec()).is_err(),
                "truncated at {n}"
            );
        }
    }

    #[test]
    fn forged_info_is_bounds_checked() {
        let f = SafetensorsFile::parse(sample()).unwrap();
        let mut t = f.tensors()[0].clone();
        t.offset = u64::MAX;
        assert!(f.tensor_bytes(&t).is_err());
        t.offset = 0;
        t.len = u64::MAX;
        assert!(f.tensor_bytes(&t).is_err());
    }
}
