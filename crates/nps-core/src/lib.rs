//! NPS core: measures, scores, logs, gates. Never learns, never selects training data.
//! Platform-independent: signing and storage are injected by the host.

pub mod hash;
pub use hash::{hex, sha256, sha256_hex};
pub mod gate;
pub mod ledger;
pub mod stats;
pub use gate::gate;

pub trait Signer {
    fn key_id(&self) -> &str;
    fn sign(&self, msg: &[u8]) -> Vec<u8>;
}

pub trait Store {
    fn append(&mut self, record: &[u8]) -> std::io::Result<u64>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Allow,
    Warn,
    Block,
}

/// One audited event (one per request, never per token).
#[derive(Clone, Debug)]
pub struct Event {
    pub kind: &'static str,
    pub model_sha256: String,
    pub verdict: Verdict,
    pub detail: String,
}
