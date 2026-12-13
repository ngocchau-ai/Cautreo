//! `ModelConfig` from GGUF-style metadata (llama, qwen2, qwen3 key layouts).
use crate::{Arch, ModelConfig, MoeConfig};
use cautreo_formats::{MetaValue, ModelSource};

/// How q/k head dimensions are paired for rotary embedding.
/// `Backend::rope` is NeoX half-split; `Interleaved` is realised by a permutation around it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeStyle {
    /// Pairs (i, i + d/2). Qwen, most HF-native layouts.
    NeoX,
    /// Pairs (2i, 2i+1). Llama-family GGUF files (q/k are permuted by the converter).
    Interleaved,
}

pub fn arch_from_name(name: &str) -> Arch {
    match name {
        "llama" => Arch::Llama,
        "qwen2" | "qwen2moe" => Arch::Qwen2,
        "qwen3" | "qwen3moe" | "qwen35" | "qwen35moe" => Arch::Qwen3,
        "mistral" | "mistral3" | "ministral3" => Arch::Mistral,
        n if n.starts_with("gemma") => Arch::Gemma,
        "phi3" => Arch::Phi3,
        "granite" => Arch::Granite,
        "olmo2" => Arch::Olmo2,
        other => Arch::Other(other.to_string()),
    }
}

pub fn rope_style_for(arch: &Arch) -> RopeStyle {
    match arch {
        Arch::Llama | Arch::Mistral | Arch::Granite => RopeStyle::Interleaved,
        _ => RopeStyle::NeoX,
    }
}

/// Rope layout: `cautreo.rope_layout` ("neox" | "interleaved") overrides the arch default.
/// HF checkpoints are NeoX even for llama-family archs; llama.cpp GGUF files are interleaved.
pub fn rope_style_from_source(src: &dyn ModelSource, arch: &Arch) -> Result<RopeStyle, String> {
    match src.meta("cautreo.rope_layout") {
        None => Ok(rope_style_for(arch)),
        Some(MetaValue::Str(s)) => match s.as_str() {
            "neox" => Ok(RopeStyle::NeoX),
            "interleaved" => Ok(RopeStyle::Interleaved),
            o => Err(format!(
                "`cautreo.rope_layout` must be \"neox\" or \"interleaved\", got `{o}`"
            )),
        },
        Some(o) => Err(format!("`cautreo.rope_layout` is not a string: {o:?}")),
    }
}

/// Optional scalar multipliers read by the decoder (Granite-style). Keys are `<arch>.<name>`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scalars {
    /// `attention.scale`; `None` = 1/sqrt(head_dim).
    pub attn_scale: Option<f32>,
    /// `embedding_scale`: multiplies token embeddings. Default 1.
    pub embedding_scale: f32,
    /// `residual_scale`: multiplies each sub-block output before the residual add. Default 1.
    pub residual_scale: f32,
    /// `logit_scale`: logits are DIVIDED by it (HF `logits / logits_scaling`). Default 1.
    pub logit_scale: f32,
}

pub fn scalars_from_source(src: &dyn ModelSource, arch_name: &str) -> Result<Scalars, String> {
    let k = |s: &str| format!("{arch_name}.{s}");
    let one = |name: &str| -> Result<f32, String> {
        let v = get_f32(src, &k(name))?.unwrap_or(1.0);
        if !v.is_finite() || v == 0.0 {
            return Err(format!(
                "metadata `{}` must be finite and non-zero",
                k(name)
            ));
        }
        Ok(v)
    };
    let attn_scale = get_f32(src, &k("attention.scale"))?;
    if let Some(s) = attn_scale {
        if !s.is_finite() || s <= 0.0 {
            return Err(format!(
                "metadata `{}` must be positive",
                k("attention.scale")
            ));
        }
    }
    Ok(Scalars {
        attn_scale,
        embedding_scale: one("embedding_scale")?,
        residual_scale: one("residual_scale")?,
        logit_scale: one("logit_scale")?,
    })
}

fn get_usize(src: &dyn ModelSource, key: &str) -> Result<Option<usize>, String> {
    match src.meta(key) {
        None => Ok(None),
        Some(MetaValue::Int(v)) if *v >= 0 => Ok(Some(*v as usize)),
        Some(other) => Err(format!(
            "metadata `{key}` must be a non-negative integer, got {other:?}"
        )),
    }
}

fn need_usize(src: &dyn ModelSource, key: &str) -> Result<usize, String> {
    get_usize(src, key)?.ok_or_else(|| format!("missing metadata `{key}`"))
}

fn get_f32(src: &dyn ModelSource, key: &str) -> Result<Option<f32>, String> {
    match src.meta(key) {
        None => Ok(None),
        Some(MetaValue::Float(v)) => Ok(Some(*v as f32)),
        Some(MetaValue::Int(v)) => Ok(Some(*v as f32)),
        Some(other) => Err(format!("metadata `{key}` must be a number, got {other:?}")),
    }
}

fn has_tensor(src: &dyn ModelSource, name: &str) -> bool {
    src.tensors().iter().any(|t| t.name == name)
}

/// MoE metadata (`<arch>.expert_count`, `expert_used_count`, `expert_feed_forward_length`,
/// `expert_shared_count`, `expert_weights_norm`). `None` for dense models.
/// `expert_weights_norm` defaults to true (Mixtral, Qwen3-MoE) except for `qwen2moe`.
fn moe_from_source(src: &dyn ModelSource, arch_name: &str) -> Result<Option<MoeConfig>, String> {
    let k = |s: &str| format!("{arch_name}.{s}");
    let n_experts = get_usize(src, &k("expert_count"))?.unwrap_or(0);
    if n_experts == 0 {
        return Ok(None);
    }
    let need = |s: &str| {
        get_usize(src, &k(s))?.ok_or_else(|| format!("MoE model: missing metadata `{}`", k(s)))
    };
    let top_k = need("expert_used_count")?;
    let expert_ffn_dim = need("expert_feed_forward_length")?;
    let n_shared_experts = get_usize(src, &k("expert_shared_count"))?.unwrap_or(0);
    let norm_topk_prob = match src.meta(&k("expert_weights_norm")) {
        None => arch_name != "qwen2moe",
        Some(MetaValue::Bool(b)) => *b,
        Some(MetaValue::Int(v)) => *v != 0,
        Some(o) => return Err(format!("MoE model: bad `expert_weights_norm`: {o:?}")),
    };
    if top_k == 0 || top_k > n_experts || expert_ffn_dim == 0 {
        return Err(format!(
            "MoE model: invalid expert_used_count {top_k} / expert_count {n_experts} / \
             expert_feed_forward_length {expert_ffn_dim}"
        ));
    }
    Ok(Some(MoeConfig {
        n_experts,
        top_k,
        expert_ffn_dim,
        n_shared_experts,
        norm_topk_prob,
    }))
}

/// Builds the contract `ModelConfig` from a model source (GGUF metadata + tensor list).
pub fn arch_name(src: &dyn ModelSource) -> Result<String, String> {
    match src.meta("general.architecture") {
        Some(MetaValue::Str(s)) => Ok(s.clone()),
        Some(other) => Err(format!("`general.architecture` is not a string: {other:?}")),
        None => Err("missing metadata `general.architecture`".into()),
    }
}

pub fn config_from_source(src: &dyn ModelSource) -> Result<ModelConfig, String> {
    let arch_name = arch_name(src)?;
    let arch = arch_from_name(&arch_name);
    let k = |s: &str| format!("{arch_name}.{s}");

    let moe = moe_from_source(src, &arch_name)?;
    // llama.cpp counts MTP/NextN draft blocks in `block_count`; they are not run in the main pass.
    let n_layers = need_usize(src, &k("block_count"))?
        .checked_sub(get_usize(src, &k("nextn_predict_layers"))?.unwrap_or(0))
        .ok_or("`nextn_predict_layers` exceeds `block_count`")?;
    let d_model = need_usize(src, &k("embedding_length"))?;
    let n_heads = need_usize(src, &k("attention.head_count"))?;
    let n_kv_heads = get_usize(src, &k("attention.head_count_kv"))?.unwrap_or(n_heads);
    // MoE models may omit the dense FFN width (every layer is sparse).
    let ffn_dim = match (&moe, get_usize(src, &k("feed_forward_length"))?) {
        (_, Some(f)) => f,
        (Some(m), None) => m.expert_ffn_dim,
        (None, None) => return Err(format!("missing metadata `{}`", k("feed_forward_length"))),
    };
    let max_ctx = need_usize(src, &k("context_length"))?;
    if n_heads == 0 || n_kv_heads == 0 || n_heads % n_kv_heads != 0 {
        return Err(format!(
            "invalid head counts: {n_heads} q heads, {n_kv_heads} kv heads"
        ));
    }
    let head_dim = match get_usize(src, &k("attention.key_length"))? {
        Some(h) => h,
        None if d_model % n_heads == 0 => d_model / n_heads,
        None => {
            return Err(format!(
                "d_model {d_model} not divisible by {n_heads} heads"
            ))
        }
    };
    if head_dim == 0 || head_dim % 2 != 0 {
        return Err(format!("head_dim {head_dim} must be even and non-zero"));
    }
    let rope_theta = get_f32(src, &k("rope.freq_base"))?.unwrap_or(10000.0);
    let norm_eps = get_f32(src, &k("attention.layer_norm_rms_epsilon"))?.ok_or_else(|| {
        format!(
            "missing metadata `{}`",
            k("attention.layer_norm_rms_epsilon")
        )
    })?;

    let vocab = match get_usize(src, &k("vocab_size"))? {
        Some(v) => v,
        None => {
            let t = src
                .tensors()
                .iter()
                .find(|t| t.name == "token_embd.weight")
                .ok_or("no `<arch>.vocab_size` and no `token_embd.weight` to infer vocab")?;
            match t.shape.as_slice() {
                [a, b] if *b == d_model => *a,
                [a, b] if *a == d_model => *b,
                s => {
                    return Err(format!(
                        "token_embd.weight shape {s:?} does not match d_model"
                    ))
                }
            }
        }
    };
    // Any layer: hybrid models may start with a linear-attention layer.
    let qk_norm = src
        .tensors()
        .iter()
        .any(|t| t.name.ends_with(".attn_q_norm.weight"));
    let tie_embeddings = !has_tensor(src, "output.weight");
    Ok(ModelConfig {
        arch,
        n_layers,
        d_model,
        n_heads,
        n_kv_heads,
        head_dim,
        ffn_dim,
        vocab,
        max_ctx,
        rope_theta,
        norm_eps,
        tie_embeddings,
        qk_norm,
        moe,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{SynthModel, SynthSpec};

    #[test]
    fn llama_config() {
        let spec = SynthSpec::tiny("llama");
        let c = config_from_source(&SynthModel::build(&spec)).unwrap();
        assert_eq!(c.arch, Arch::Llama);
        assert_eq!(
            (c.n_layers, c.d_model, c.n_heads, c.n_kv_heads, c.head_dim),
            (2, 32, 4, 2, 8)
        );
        assert_eq!((c.ffn_dim, c.vocab, c.max_ctx), (64, 48, 64));
        assert_eq!(c.rope_theta, 10000.0);
        assert!(!c.qk_norm && !c.tie_embeddings && c.moe.is_none());
        assert_eq!(rope_style_for(&c.arch), RopeStyle::Interleaved);
    }

    #[test]
    fn qwen2_and_qwen3() {
        let c2 = config_from_source(&SynthModel::build(&SynthSpec::tiny("qwen2"))).unwrap();
        assert_eq!(c2.arch, Arch::Qwen2);
        assert!(!c2.qk_norm);
        assert_eq!(rope_style_for(&c2.arch), RopeStyle::NeoX);
        let c3 = config_from_source(&SynthModel::build(&SynthSpec::tiny("qwen3"))).unwrap();
        assert_eq!(c3.arch, Arch::Qwen3);
        assert!(c3.qk_norm);
    }

    #[test]
    fn tied_embeddings_and_vocab_from_tensor() {
        let mut spec = SynthSpec::tiny("llama");
        spec.tie_embeddings = true;
        let mut m = SynthModel::build(&spec);
        m.set_meta("llama.vocab_size", cautreo_formats::MetaValue::Int(48));
        assert_eq!(config_from_source(&m).unwrap().vocab, 48);
        m.remove_meta("llama.vocab_size");
        let c = config_from_source(&m).unwrap();
        assert!(c.tie_embeddings);
        assert_eq!(c.vocab, 48);
    }

    #[test]
    fn defaults_and_head_dim_fallback() {
        let mut m = SynthModel::build(&SynthSpec::tiny("llama"));
        m.remove_meta("llama.attention.key_length");
        m.remove_meta("llama.attention.head_count_kv");
        m.remove_meta("llama.rope.freq_base");
        let c = config_from_source(&m).unwrap();
        assert_eq!(c.head_dim, 8); // 32 / 4
        assert_eq!(c.n_kv_heads, 4);
        assert_eq!(c.rope_theta, 10000.0);
    }

    #[test]
    fn errors_are_explicit() {
        let mut m = SynthModel::build(&SynthSpec::tiny("llama"));
        m.remove_meta("llama.block_count");
        let e = config_from_source(&m).unwrap_err();
        assert!(e.contains("llama.block_count"), "{e}");

        let mut m = SynthModel::build(&SynthSpec::tiny("llama"));
        m.remove_meta("general.architecture");
        assert!(config_from_source(&m).is_err());

        let mut m = SynthModel::build(&SynthSpec::tiny("llama"));
        m.set_meta("llama.attention.head_count_kv", MetaValue::Int(3));
        assert!(config_from_source(&m).unwrap_err().contains("head counts"));

        let mut m = SynthModel::build(&SynthSpec::tiny("llama"));
        m.set_meta("llama.expert_count", MetaValue::Int(8));
        assert!(config_from_source(&m).unwrap_err().contains("MoE"));

        let mut m = SynthModel::build(&SynthSpec::tiny("llama"));
        m.set_meta("llama.embedding_length", MetaValue::Str("x".into()));
        assert!(config_from_source(&m).is_err());
    }

    #[test]
    fn unknown_arch_is_other() {
        assert_eq!(arch_from_name("foo"), Arch::Other("foo".into()));
        assert_eq!(arch_from_name("gemma2"), Arch::Gemma);
    }
}
