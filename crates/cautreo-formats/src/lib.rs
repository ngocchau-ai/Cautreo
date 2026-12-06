//! Model file formats. CONTRACT (WS0): `ModelSource` is shared; WS1 owns gguf/safetensors.
use cautreo_tensor::DType;

pub mod chat;
pub mod error;
pub mod gguf;
pub mod hf;
pub mod safetensors;
pub mod spm;
pub mod tokenizer;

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
}

/// Anything that can hand out tensors + metadata (GGUF file, safetensors dir, Cautreo pack).
pub trait ModelSource {
    fn tensors(&self) -> &[TensorInfo];
    fn meta(&self, key: &str) -> Option<&MetaValue>;
    fn tensor_bytes(&self, info: &TensorInfo) -> std::io::Result<&[u8]>;
    /// SHA-256 of the weight files, hex; pins traces and NPS events to exact weights.
    fn weights_sha256(&self) -> &str;
}
