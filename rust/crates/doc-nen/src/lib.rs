//! `doc-nen` reads the 91sLab compressed model formats straight from the mapped file, so that an
//! engine can use them without unpacking a model first.
//!
//! | published build | experts | embedding table |
//! |---|---|---|
//! | 12x  | [`ben`] tensors (GGUF types 208..=499) | [`table`] `BANG` |
//! | 5.3x, 6.1x | ordinary GGUF types | [`table`] `ZTAB3` |
//! | 6.4x | ordinary GGUF types | [`table`] `ZTAB4` |
//!
//! `ZTAB5` (Hy4.1-flash table) is read too. Dense tensors of these builds are ordinary GGUF
//! types (Q5_K, Q4_K, Q8_0, ...) and stay the engine's job.
//!
//! The crate has no dependencies, starts no threads, opens no files and knows no engine types.
//! It borrows the compressed bytes for each call. Everything read from a file is checked before
//! it is used as an offset: a damaged file gives an [`Error`], not a panic or a wild read.
//!
//! Results are the same bits as the reference C++ (`Qwen4-nen`), on every code path.

pub mod ben;
mod codebook;
mod num;
pub mod table;

pub use codebook::codebook;
pub use num::f16_to_f32;

/// Name of the 1-D I8 tensor that holds a compressed table inside a single-file GGUF.
pub const TABLE_TENSOR: &str = "per_layer_token_embd.nen";

/// Why a tensor or table was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
impl From<Error> for String {
    fn from(e: Error) -> String {
        e.0
    }
}

pub(crate) fn err<T>(m: impl Into<String>) -> Result<T, Error> {
    Err(Error(m.into()))
}
