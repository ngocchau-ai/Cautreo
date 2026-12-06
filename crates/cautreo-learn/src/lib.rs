//! Learning rounds (goal A). Owner: WS10.
//! Pure numeric core, no external deps. See docs/specs/LEARN_R1.md and bench/sets/README.md.

pub mod linalg;
pub mod r1;
pub mod r2;
pub mod rng;
pub mod round;
pub mod split;
pub mod stats;

/// Errors of the learning crate.
#[derive(Clone, Debug, PartialEq)]
pub enum LearnError {
    /// A document of the held-out split H reached the learner.
    HeldOutLeak(String),
    /// Dimension mismatch between operands.
    Shape(String),
    /// Malformed or truncated binary / text input.
    Format(String),
    /// Matrix not positive definite (Cholesky failed).
    NotPositiveDefinite,
}

impl std::fmt::Display for LearnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LearnError::HeldOutLeak(id) => write!(f, "held-out document reached learner: {id}"),
            LearnError::Shape(s) => write!(f, "shape mismatch: {s}"),
            LearnError::Format(s) => write!(f, "bad format: {s}"),
            LearnError::NotPositiveDefinite => write!(f, "matrix not positive definite"),
        }
    }
}

impl std::error::Error for LearnError {}
