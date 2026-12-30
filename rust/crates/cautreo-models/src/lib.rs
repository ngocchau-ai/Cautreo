//! Generic decoder. CONTRACT (WS0): `ModelConfig` + `Model`; WS3 owns implementations.

/// Reads an environment knob once per process (one `OnceLock` per call site), so hot paths
/// never call `std::env::var` per layer or per token.
macro_rules! env_once {
    ($t:ty, $e:expr) => {{
        static V: std::sync::OnceLock<$t> = std::sync::OnceLock::new();
        *V.get_or_init(|| $e)
    }};
}

pub mod engine;
pub mod spec;
pub mod prof;

#[derive(Clone, Debug, PartialEq)]
pub enum Arch {
    Llama,
    Qwen2,
    Qwen3,
    Mistral,
    Gemma,
    Phi3,
    Granite,
    Olmo2,
    Other(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct MoeConfig {
    pub n_experts: usize,
    pub top_k: usize,
    pub expert_ffn_dim: usize,
    pub n_shared_experts: usize,
    pub norm_topk_prob: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModelConfig {
    pub arch: Arch,
    pub n_layers: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub vocab: usize,
    pub max_ctx: usize,
    pub rope_theta: f32,
    pub norm_eps: f32,
    pub tie_embeddings: bool,
    /// Qwen3/OLMo2-style per-head q/k RMSNorm.
    pub qk_norm: bool,
    pub moe: Option<MoeConfig>,
}

/// Per-sequence mutable state (KV cache lives here).
pub trait State: Send {}

pub trait Model: Send + Sync {
    fn config(&self) -> &ModelConfig;
    fn new_state(&self) -> Box<dyn State>;
    /// Runs `tokens` at positions continuing `state`; returns logits for the last token.
    fn forward(&self, tokens: &[u32], state: &mut dyn State) -> Result<Vec<f32>, String>;
    /// Independent deep copy of `state`: continuing the copy gives exactly what continuing the
    /// original would. Used to reuse a prompt prefix across requests. `None` if unsupported.
    fn fork_state(&self, _state: &dyn State) -> Option<Box<dyn State>> {
        None
    }
    /// Bytes of RAM `state` holds (prompt cache budget).
    fn state_bytes(&self, _state: &dyn State) -> usize {
        0
    }
}

pub mod attention;
pub mod config;
pub mod decoder;
pub mod ffn_probe;
#[cfg(test)]
mod hf_families;
pub mod kv1k;
pub mod layers;
pub mod moe;
pub mod prompt_cache;
pub mod qwen4;
pub mod residency;
pub mod rope;
#[cfg(any(test, feature = "testutil"))]
pub mod testutil;
/// Synthetic files of the format tests of `doc-nen`.
#[cfg(test)]
#[path = "../../doc-nen/tests/common/mod.rs"]
mod nen_samples;

pub use config::{config_from_source, RopeStyle, Scalars};
pub use decoder::{DecoderModel, Mark, Snapshot};
pub use qwen4::{MtpCache, MtpMark, Q4Mark, Qwen4Model};
pub use prompt_cache::{PromptCache, Reply};
pub use layers::{AttnKind, LayerPlan, LinearShape};
