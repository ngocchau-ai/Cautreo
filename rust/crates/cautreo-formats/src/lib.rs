//! Model file formats. CONTRACT (WS0): `ModelSource` is shared; WS1 owns gguf/safetensors.
use cautreo_tensor::DType;

pub mod chat;
pub mod error;
pub mod gguf;
pub mod hf;
pub mod safetensors;
pub mod spm;
pub mod tokenizer;
pub mod z3;

#[derive(Clone, Debug, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: DType,
    /// Outermost dimension first (rows, cols) for 2-D weights.
    pub shape: Vec<usize>,
    /// Byte offset inside the mapped data region.
    pub offset: u64,
    pub len: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum MetaValue {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Array(Vec<MetaValue>),
    /// Long array of strings kept compact (one byte arena + offsets) instead of one `Str` per
    /// element: a 250k-token vocabulary costs a few MB instead of tens. Readers that want the
    /// strings use `MetaValue::strs`.
    StrList(StrList),
    /// Long array of integers; `et` is the GGUF element type it was read as.
    IntList { et: u32, v: Vec<i64> },
}

/// Strings stored back to back; string `i` is `bytes[offs[i]..offs[i + 1]]`.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct StrList {
    bytes: Vec<u8>,
    offs: Vec<u32>,
}

impl StrList {
    pub fn new() -> Self {
        Self { bytes: Vec::new(), offs: vec![0] }
    }
    pub fn push(&mut self, s: &str) {
        self.bytes.extend_from_slice(s.as_bytes());
        self.offs.push(u32::try_from(self.bytes.len()).expect("string list above 4 GiB"));
    }
    pub fn len(&self) -> usize {
        self.offs.len().saturating_sub(1)
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn get(&self, i: usize) -> Option<&str> {
        let (a, b) = (*self.offs.get(i)? as usize, *self.offs.get(i + 1)? as usize);
        // SAFETY: only whole `&str`s are pushed, so every [offs[i], offs[i+1]) is valid UTF-8.
        Some(unsafe { std::str::from_utf8_unchecked(&self.bytes[a..b]) })
    }
    pub fn iter(&self) -> impl Iterator<Item = &str> + '_ {
        (0..self.len()).map(move |i| self.get(i).unwrap_or(""))
    }
}

impl MetaValue {
    /// The elements of a string array, either form; `None` if this is not one (or an element
    /// is not a string).
    pub fn strs(&self) -> Option<Vec<&str>> {
        match self {
            MetaValue::StrList(l) => Some(l.iter().collect()),
            MetaValue::Array(a) => a
                .iter()
                .map(|v| match v {
                    MetaValue::Str(s) => Some(s.as_str()),
                    _ => None,
                })
                .collect(),
            _ => None,
        }
    }

    /// The elements of an integer array, either form.
    pub fn ints(&self) -> Option<Vec<i64>> {
        match self {
            MetaValue::IntList { v, .. } => Some(v.clone()),
            MetaValue::Array(a) => a
                .iter()
                .map(|v| match v {
                    MetaValue::Int(i) => Some(*i),
                    _ => None,
                })
                .collect(),
            _ => None,
        }
    }
}

/// Anything that can hand out tensors + metadata (GGUF file, safetensors dir, Cautreo pack).
pub trait ModelSource {
    fn tensors(&self) -> &[TensorInfo];
    fn meta(&self, key: &str) -> Option<&MetaValue>;
    fn tensor_bytes(&self, info: &TensorInfo) -> std::io::Result<&[u8]>;
    /// SHA-256 of the weight files, hex; pins traces and NPS events to exact weights.
    fn weights_sha256(&self) -> &str;
}
