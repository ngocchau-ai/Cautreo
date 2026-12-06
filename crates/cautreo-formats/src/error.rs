//! Error type shared by all format readers. Malformed input maps to an error, never a panic.
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FormatError {
    /// Input ended before a complete structure was read.
    Truncated(&'static str),
    /// Structure present but invalid (bad magic, absurd count, overflow, ...).
    Invalid(String),
    /// Valid but not supported by this reader.
    Unsupported(String),
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FormatError::Truncated(w) => write!(f, "truncated input while reading {w}"),
            FormatError::Invalid(m) => write!(f, "invalid input: {m}"),
            FormatError::Unsupported(m) => write!(f, "unsupported: {m}"),
        }
    }
}

impl std::error::Error for FormatError {}

impl From<FormatError> for std::io::Error {
    fn from(e: FormatError) -> Self {
        std::io::Error::new(std::io::ErrorKind::InvalidData, e)
    }
}

pub type Result<T> = std::result::Result<T, FormatError>;
