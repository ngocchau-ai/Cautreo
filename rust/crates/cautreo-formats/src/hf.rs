//! Hugging Face model directory as a `ModelSource`. Owner: WS1.
//!
//! Reads `model.safetensors` or the shards listed in `model.safetensors.index.json`, renames
//! tensors to GGUF names (one table, [`map_name`]), and turns `config.json` into GGUF-style
//! metadata. `tokenizer.json` (byte-level BPE) is loaded by [`HfDir::tokenizer`].
//!
//! # Offsets
//! `TensorInfo::offset` is a global offset: shards are laid out back to back in sorted
//! file-name order and each tensor's offset is `shard_base + offset inside the shard`.
//!
//! # `weights_sha256`
//! SHA-256 (hex) over the concatenation of the per-shard SHA-256 hex strings (64 ASCII chars
//! each, no separators) in sorted file-name order. A single `model.safetensors` is one shard,
//! so its value is the SHA-256 of that hex string, not of the file; compare the per-file
//! hashes from [`HfDir::file_hashes`] with `bench/models.toml`.
//!
//! # RoPE layout
//! HF checkpoints store q/k in NeoX half-split order and weights are NOT permuted here
//! (llama.cpp's converter permutes them for GGUF). The metadata key `cautreo.rope_layout`
//! is `"neox"`: the model crate must use NeoX RoPE for HfDir sources whatever the arch says.
//!
//! # Caveats
//! The name table is architecture-blind: e.g. for Olmo2/3 `post_attention_layernorm` is a
//! post-attention norm, not the pre-FFN norm; part B handles such arch differences.

use crate::error::{FormatError, Result};
use crate::safetensors::SafetensorsFile;
use crate::tokenizer::BpeTokenizer;
use crate::{MetaValue, ModelSource, TensorInfo};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

fn bad(m: impl Into<String>) -> FormatError {
    FormatError::Invalid(m.into())
}

fn hex(d: &[u8]) -> String {
    d.iter().map(|x| format!("{x:02x}")).collect()
}

/// Outcome of mapping one HF tensor name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NameMap {
    /// Renamed to this GGUF name.
    Mapped(String),
    /// Not part of the text decoder (vision / audio towers); not loaded.
    Skipped,
    /// Unknown; kept under its HF name.
    Unmapped,
}

const SKIP_PREFIXES: &[&str] = &[
    "vision_tower.",
    "model.vision_tower.",
    "visual.",
    "model.visual.",
    "multi_modal_projector.",
    "model.multi_modal_projector.",
    "audio_tower.",
    "model.audio_tower.",
    "embed_vision.",
    "model.embed_vision.",
    "embed_audio.",
    "model.embed_audio.",
    // multi-token-prediction head of Qwen3.5 (`mtp.fc`, `mtp.layers.N.*`, `mtp.norm`, ...): unused
    "mtp.",
];

/// HF -> GGUF tensor name table.
pub fn map_name(hf: &str) -> NameMap {
    if SKIP_PREFIXES.iter().any(|p| hf.starts_with(p)) {
        return NameMap::Skipped;
    }
    // multimodal wrappers: strip to the plain `model.` / `lm_head.` layout
    let n = if let Some(r) = hf.strip_prefix("model.language_model.") {
        format!("model.{r}")
    } else if let Some(r) = hf.strip_prefix("language_model.model.") {
        format!("model.{r}")
    } else if let Some(r) = hf.strip_prefix("language_model.lm_head.") {
        format!("lm_head.{r}")
    } else {
        hf.to_string()
    };
    let top = match n.as_str() {
        "model.embed_tokens.weight" => Some("token_embd.weight"),
        "model.norm.weight" => Some("output_norm.weight"),
        "lm_head.weight" => Some("output.weight"),
        _ => None,
    };
    if let Some(t) = top {
        return NameMap::Mapped(t.to_string());
    }
    let Some(rest) = n.strip_prefix("model.layers.") else {
        return NameMap::Unmapped;
    };
    let Some((idx, tail)) = rest.split_once('.') else {
        return NameMap::Unmapped;
    };
    if idx.is_empty() || !idx.bytes().all(|b| b.is_ascii_digit()) {
        return NameMap::Unmapped;
    }
    // Gated DeltaNet tensors without a `.weight` suffix.
    match tail {
        "linear_attn.A_log" => return NameMap::Mapped(format!("blk.{idx}.ssm_a_log")),
        "linear_attn.dt_bias" => return NameMap::Mapped(format!("blk.{idx}.ssm_dt.bias")),
        _ => {}
    }
    let (module, kind) = match tail.rsplit_once('.') {
        Some((m, k @ ("weight" | "bias"))) => (m, k),
        _ => return NameMap::Unmapped,
    };
    let base = match module {
        "input_layernorm" => "attn_norm",
        "post_attention_layernorm" => "ffn_norm",
        "self_attn.q_proj" => "attn_q",
        "self_attn.k_proj" => "attn_k",
        "self_attn.v_proj" => "attn_v",
        "self_attn.o_proj" => "attn_output",
        "self_attn.q_norm" => "attn_q_norm",
        "self_attn.k_norm" => "attn_k_norm",
        "mlp.gate_proj" => "ffn_gate",
        "mlp.up_proj" => "ffn_up",
        "mlp.down_proj" => "ffn_down",
        "linear_attn.in_proj_qkv" => "attn_qkv",
        "linear_attn.in_proj_z" => "attn_gate",
        "linear_attn.in_proj_a" => "ssm_alpha",
        "linear_attn.in_proj_b" => "ssm_beta",
        "linear_attn.conv1d" => "ssm_conv1d",
        "linear_attn.norm" => "ssm_norm",
        "linear_attn.out_proj" => "ssm_out",
        _ => return NameMap::Unmapped,
    };
    NameMap::Mapped(format!("blk.{idx}.{base}.{kind}"))
}

/// `model_type` (from config.json) -> GGUF `general.architecture`.
pub fn arch_from_model_type(model_type: &str) -> String {
    match model_type {
        "qwen3_5_text" | "qwen3_5" => "qwen35".into(),
        "gemma4_text" => "gemma4".into(),
        "gemma3_text" => "gemma3".into(),
        other => other.into(),
    }
}

struct Shard {
    file: String,
    base: u64,
    len: u64,
    st: SafetensorsFile,
}

pub struct HfDir {
    dir: PathBuf,
    shards: Vec<Shard>,
    infos: Vec<TensorInfo>,
    meta: Vec<(String, MetaValue)>,
    unmapped: Vec<String>,
    skipped: Vec<String>,
    sha: String,
}

fn read_json(path: &Path) -> Result<Value> {
    let b = std::fs::read(path).map_err(|e| bad(format!("cannot read {}: {e}", path.display())))?;
    serde_json::from_slice(&b).map_err(|e| bad(format!("{}: {e}", path.display())))
}

fn safe_file_name(f: &str) -> Result<()> {
    if f.is_empty() || f.contains(['/', '\\', ':']) || f == ".." || f == "." {
        return Err(bad(format!("unsafe shard file name {f:?}")));
    }
    Ok(())
}

impl HfDir {
    /// Opens a Hugging Face model directory (needs `config.json` and safetensors weights).
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        let config = read_json(&dir.join("config.json"))?;

        // which shard holds which tensor (None = single file)
        let index_path = dir.join("model.safetensors.index.json");
        let mut weight_map: Option<Vec<(String, String)>> = None;
        let files: Vec<String> = if index_path.exists() {
            let idx = read_json(&index_path)?;
            let wm = idx
                .get("weight_map")
                .and_then(Value::as_object)
                .ok_or_else(|| bad("index: missing weight_map object"))?;
            let mut pairs = Vec::new();
            for (t, f) in wm {
                let f = f
                    .as_str()
                    .ok_or_else(|| bad(format!("index: weight_map[{t}] is not a string")))?;
                safe_file_name(f)?;
                pairs.push((t.clone(), f.to_string()));
            }
            let mut files: Vec<String> = pairs.iter().map(|(_, f)| f.clone()).collect();
            files.sort();
            files.dedup();
            if files.is_empty() {
                return Err(bad("index: weight_map is empty"));
            }
            weight_map = Some(pairs);
            files
        } else {
            vec!["model.safetensors".to_string()]
        };

        let mut shards = Vec::new();
        let mut base = 0u64;
        for f in files {
            let st = SafetensorsFile::open(dir.join(&f))?;
            let len = st.data_len();
            shards.push(Shard {
                file: f,
                base,
                len,
                st,
            });
            base = base
                .checked_add(len)
                .ok_or_else(|| bad("total weight size overflow"))?;
        }

        // names -> infos with global offsets
        let mut infos = Vec::new();
        let mut unmapped = Vec::new();
        let mut skipped = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for s in &shards {
            for t in s.st.tensors() {
                if let Some(wm) = &weight_map {
                    match wm.iter().find(|(n, _)| *n == t.name) {
                        Some((_, f)) if *f == s.file => {}
                        _ => {
                            return Err(bad(format!(
                                "tensor {} in {} is not listed for that shard in the index",
                                t.name, s.file
                            )))
                        }
                    }
                }
                let name = match map_name(&t.name) {
                    NameMap::Skipped => {
                        skipped.push(t.name.clone());
                        continue;
                    }
                    NameMap::Mapped(n) => n,
                    NameMap::Unmapped => {
                        unmapped.push(t.name.clone());
                        t.name.clone()
                    }
                };
                if !seen.insert(name.clone()) {
                    return Err(bad(format!("duplicate tensor name {name}")));
                }
                // depthwise conv weight `[channels, 1, kernel]` -> `[channels, kernel]`
                let mut shape = t.shape.clone();
                if name.ends_with(".ssm_conv1d.weight") {
                    if let [c, 1, k] = shape[..] {
                        shape = vec![c, k];
                    }
                }
                infos.push(TensorInfo {
                    name,
                    dtype: t.dtype,
                    shape,
                    offset: s.base + t.offset,
                    len: t.len,
                });
            }
        }
        if let Some(wm) = &weight_map {
            for (n, f) in wm {
                let present = shards
                    .iter()
                    .any(|s| s.file == *f && s.st.find(n).is_some());
                if !present {
                    return Err(bad(format!("index lists {n} in {f} but it is not there")));
                }
            }
        }

        let mut h = Sha256::new();
        for s in &shards {
            h.update(s.st.weights_sha256().as_bytes());
        }
        let sha = hex(&h.finalize());
        let meta = config_meta(&config)?;
        Ok(Self {
            dir,
            shards,
            infos,
            meta,
            unmapped,
            skipped,
            sha,
        })
    }

    /// `(file name, sha256 hex of that file)` in sorted file-name order.
    pub fn file_hashes(&self) -> Vec<(&str, &str)> {
        self.shards
            .iter()
            .map(|s| (s.file.as_str(), s.st.weights_sha256()))
            .collect()
    }

    /// HF names of tensors with no GGUF mapping (kept under their HF name).
    pub fn unmapped(&self) -> &[String] {
        &self.unmapped
    }

    /// HF names of tensors skipped on purpose (vision / audio towers).
    pub fn skipped(&self) -> &[String] {
        &self.skipped
    }

    /// Loads `tokenizer.json` if present (`Ok(None)` when the file does not exist).
    /// bos/eos come from `config.json` when set there.
    pub fn tokenizer(&self) -> Result<Option<BpeTokenizer>> {
        let p = self.dir.join("tokenizer.json");
        if !p.exists() {
            return Ok(None);
        }
        let mut t = bpe_from_tokenizer_json(&read_json(&p)?)?;
        let id = |k: &str| match self.meta(k) {
            Some(MetaValue::Int(i)) => u32::try_from(*i).ok(),
            _ => None,
        };
        t.bos = id("tokenizer.ggml.bos_token_id");
        t.eos = id("tokenizer.ggml.eos_token_id");
        Ok(Some(t))
    }
}

impl ModelSource for HfDir {
    fn tensors(&self) -> &[TensorInfo] {
        &self.infos
    }
    fn meta(&self, key: &str) -> Option<&MetaValue> {
        self.meta.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
    fn tensor_bytes(&self, info: &TensorInfo) -> std::io::Result<&[u8]> {
        if info.len == 0 {
            return Ok(&[]);
        }
        let i = self.shards.partition_point(|s| s.base <= info.offset);
        let s = i
            .checked_sub(1)
            .and_then(|i| self.shards.get(i))
            .filter(|s| info.offset - s.base < s.len)
            .ok_or(FormatError::Truncated("tensor data"))?;
        let mut local = info.clone();
        local.offset -= s.base;
        s.st.tensor_bytes(&local)
    }
    fn weights_sha256(&self) -> &str {
        &self.sha
    }
}

// ---------------------------------------------------------------- config.json -> metadata

fn config_meta(cfg: &Value) -> Result<Vec<(String, MetaValue)>> {
    // nested text_config wins, top level fills gaps
    let text = cfg.get("text_config").filter(|v| v.is_object());
    let get = |k: &str| -> Option<&Value> {
        text.and_then(|t| t.get(k))
            .filter(|v| !v.is_null())
            .or_else(|| cfg.get(k).filter(|v| !v.is_null()))
    };
    let int = |k: &str| get(k).and_then(Value::as_i64);
    let need = |k: &str| int(k).ok_or_else(|| bad(format!("config.json: missing integer {k}")));

    let model_type = get("model_type")
        .and_then(Value::as_str)
        .ok_or_else(|| bad("config.json: missing model_type"))?;
    let arch = arch_from_model_type(model_type);
    let mut m: Vec<(String, MetaValue)> = Vec::new();
    let mut put = |k: String, v: MetaValue| m.push((k, v));
    put("general.architecture".into(), MetaValue::Str(arch.clone()));
    put("cautreo.rope_layout".into(), MetaValue::Str("neox".into()));

    let hidden = need("hidden_size")?;
    let layers = need("num_hidden_layers")?;
    let heads = need("num_attention_heads")?;
    if heads <= 0 || hidden <= 0 || layers <= 0 {
        return Err(bad("config.json: non-positive size"));
    }
    let k = |s: &str| format!("{arch}.{s}");
    put(k("block_count"), MetaValue::Int(layers));
    put(k("embedding_length"), MetaValue::Int(hidden));
    put(k("attention.head_count"), MetaValue::Int(heads));
    put(
        k("attention.head_count_kv"),
        MetaValue::Int(int("num_key_value_heads").unwrap_or(heads)),
    );
    put(
        k("attention.key_length"),
        MetaValue::Int(int("head_dim").unwrap_or(hidden / heads)),
    );
    if let Some(v) = int("intermediate_size") {
        put(k("feed_forward_length"), MetaValue::Int(v));
    }
    if let Some(v) = int("max_position_embeddings") {
        put(k("context_length"), MetaValue::Int(v));
    }
    let theta = get("rope_theta")
        .or_else(|| get("rope_parameters").and_then(|r| r.get("rope_theta")))
        .or_else(|| get("rope_scaling").and_then(|r| r.get("rope_theta")))
        .and_then(Value::as_f64);
    if let Some(t) = theta {
        put(k("rope.freq_base"), MetaValue::Float(t));
    }
    if let Some(e) = get("rms_norm_eps").and_then(Value::as_f64) {
        put(k("attention.layer_norm_rms_epsilon"), MetaValue::Float(e));
    }
    if let Some(v) = int("vocab_size") {
        put(k("vocab_size"), MetaValue::Int(v));
    }
    put(
        k("tie_embeddings"),
        MetaValue::Bool(get("tie_word_embeddings").and_then(Value::as_bool) == Some(true)),
    );
    if arch == "granite" {
        for (src, key) in [
            ("attention_multiplier", "attention.scale"),
            ("embedding_multiplier", "embedding_scale"),
            ("residual_multiplier", "residual_scale"),
            ("logits_scaling", "logit_scale"),
        ] {
            if let Some(v) = get(src).and_then(Value::as_f64) {
                put(k(key), MetaValue::Float(v));
            }
        }
    }
    let head_dim = int("head_dim").unwrap_or(hidden / heads);
    for (key, v) in rope_and_variant_meta(&get, &arch, head_dim, model_type)? {
        put(key, v);
    }
    if let Some(w) = int("sliding_window") {
        put(k("attention.sliding_window"), MetaValue::Int(w));
    }
    if let Some(lt) = get("layer_types").and_then(Value::as_array) {
        let a = lt
            .iter()
            .map(|v| {
                v.as_str()
                    .map(|s| MetaValue::Str(s.to_string()))
                    .ok_or_else(|| bad("config.json: layer_types must be strings"))
            })
            .collect::<Result<Vec<_>>>()?;
        put(k("attention.layer_types"), MetaValue::Array(a));
    }
    let tok_id = |k: &str| match get(k) {
        Some(Value::Array(a)) => a.first().and_then(Value::as_i64),
        Some(v) => v.as_i64(),
        None => None,
    };
    if let Some(b) = tok_id("bos_token_id") {
        put("tokenizer.ggml.bos_token_id".into(), MetaValue::Int(b));
    }
    if let Some(e) = tok_id("eos_token_id") {
        put("tokenizer.ggml.eos_token_id".into(), MetaValue::Int(e));
    }
    Ok(m)
}

/// Rope scaling / partial rotary / output gate / norm offset / linear-attention dims.
/// Keys are documented in `cautreo-models` (`rope.rs`, `layers.rs`).
fn rope_and_variant_meta<'a>(
    get: &dyn Fn(&str) -> Option<&'a Value>,
    arch: &str,
    head_dim: i64,
    model_type: &str,
) -> Result<Vec<(String, MetaValue)>> {
    let k = |s: &str| format!("{arch}.{s}");
    let mut m = Vec::new();
    let rp = get("rope_parameters")
        .or_else(|| get("rope_scaling"))
        .filter(|v| v.is_object());
    let rf = |name: &str| rp.and_then(|r| r.get(name)).and_then(Value::as_f64);
    let rtype = rp
        .and_then(|r| r.get("rope_type").or_else(|| r.get("type")))
        .and_then(Value::as_str);
    // partial rotary: top level (older) or inside rope_parameters (v5)
    let prf = get("partial_rotary_factor")
        .and_then(Value::as_f64)
        .or_else(|| rf("partial_rotary_factor"));
    if let Some(f) = prf.filter(|f| *f > 0.0 && *f < 1.0) {
        let rot = (head_dim as f64 * f) as i64;
        if rot < 2 || rot % 2 != 0 {
            return Err(bad(format!(
                "config.json: partial_rotary_factor {f} gives odd/empty rotary dim {rot}"
            )));
        }
        m.push((k("rope.dimension_count"), MetaValue::Int(rot)));
    }
    if let Some(sec) = rp
        .and_then(|r| r.get("mrope_section"))
        .and_then(Value::as_array)
    {
        let ints = sec
            .iter()
            .map(|v| v.as_i64().map(MetaValue::Int))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| bad("config.json: mrope_section must be integers"))?;
        m.push((k("rope.mrope_section"), MetaValue::Array(ints)));
    }
    if rtype == Some("yarn") {
        let need = |n: &str| {
            rf(n).ok_or_else(|| bad(format!("config.json: yarn rope_parameters.{n} missing")))
        };
        m.push((k("rope.scaling.type"), MetaValue::Str("yarn".into())));
        m.push((k("rope.scaling.factor"), MetaValue::Float(need("factor")?)));
        let orig = rf("original_max_position_embeddings")
            .or_else(|| get("max_position_embeddings").and_then(Value::as_f64))
            .ok_or_else(|| bad("config.json: yarn needs original_max_position_embeddings"))?;
        m.push((
            k("rope.scaling.original_context_length"),
            MetaValue::Float(orig),
        ));
        for (src, key) in [
            ("beta_fast", "yarn_beta_fast"),
            ("beta_slow", "yarn_beta_slow"),
            ("mscale", "yarn_mscale"),
            ("mscale_all_dim", "yarn_mscale_all_dim"),
            ("attention_factor", "yarn_attention_factor"),
        ] {
            if let Some(v) = rf(src) {
                m.push((k(&format!("rope.scaling.{key}")), MetaValue::Float(v)));
            }
        }
        if let Some(t) = rp.and_then(|r| r.get("truncate")).and_then(Value::as_bool) {
            m.push((k("rope.scaling.yarn_truncate"), MetaValue::Bool(t)));
        }
    }
    if let Some(b) = rf("llama_4_scaling_beta") {
        m.push((k("rope.llama4_scaling_beta"), MetaValue::Float(b)));
        // llama-4 scaling divides by original_max_position_embeddings even without yarn
        if rtype != Some("yarn") {
            let orig = rf("original_max_position_embeddings").ok_or_else(|| {
                bad("config.json: llama_4_scaling_beta needs original_max_position_embeddings")
            })?;
            m.push((
                k("rope.scaling.original_context_length"),
                MetaValue::Float(orig),
            ));
        }
    }
    if get("attn_output_gate").and_then(Value::as_bool) == Some(true) {
        m.push((k("attention.output_gate"), MetaValue::Bool(true)));
    }
    // Qwen3-Next / Qwen3.5 zero-centred RMSNorm: (1 + w) * x_normed
    if matches!(model_type, "qwen3_5_text" | "qwen3_5" | "qwen3_next") {
        m.push(("cautreo.norm_weight_offset".into(), MetaValue::Float(1.0)));
    }
    // Gated DeltaNet dims
    if let Some(ck) = get("linear_conv_kernel_dim").and_then(Value::as_i64) {
        let gi = |n: &str| {
            get(n)
                .and_then(Value::as_i64)
                .ok_or_else(|| bad(format!("config.json: missing integer {n}")))
        };
        let (nk, nv) = (gi("linear_num_key_heads")?, gi("linear_num_value_heads")?);
        let (dk, dv) = (gi("linear_key_head_dim")?, gi("linear_value_head_dim")?);
        m.push((k("ssm.conv_kernel"), MetaValue::Int(ck)));
        m.push((k("ssm.state_size"), MetaValue::Int(dk)));
        m.push((k("ssm.group_count"), MetaValue::Int(nk)));
        m.push((k("ssm.time_step_rank"), MetaValue::Int(nv)));
        m.push((k("ssm.inner_size"), MetaValue::Int(nv * dv)));
        // HF weights keep V heads grouped per K head (repeat-interleave).
        m.push(("cautreo.linear_v_order".into(), MetaValue::Str("grouped".into())));
    }
    if get("layer_types").is_none() {
        if let Some(n) = get("full_attention_interval").and_then(Value::as_i64) {
            m.push((k("full_attention_interval"), MetaValue::Int(n)));
        }
    }
    Ok(m)
}

// ---------------------------------------------------------------- tokenizer.json

/// Builds a byte-level BPE tokenizer from a parsed HF `tokenizer.json`.
/// `model.type` must be `BPE`; every `added_tokens` entry becomes a special token.
pub fn bpe_from_tokenizer_json(j: &Value) -> Result<BpeTokenizer> {
    let model = j
        .get("model")
        .ok_or_else(|| bad("tokenizer.json: missing model"))?;
    match model.get("type").and_then(Value::as_str) {
        Some("BPE") => {}
        other => {
            return Err(FormatError::Unsupported(format!(
                "tokenizer.json model.type {other:?} (only BPE)"
            )))
        }
    }
    let vocab = model
        .get("vocab")
        .and_then(Value::as_object)
        .ok_or_else(|| bad("tokenizer.json: missing model.vocab"))?;
    let mut slots: Vec<(u64, String, bool)> = Vec::new();
    for (t, id) in vocab {
        let id = id
            .as_u64()
            .ok_or_else(|| bad(format!("tokenizer.json: bad id for {t:?}")))?;
        slots.push((id, t.clone(), false));
    }
    if let Some(added) = j.get("added_tokens").and_then(Value::as_array) {
        for a in added {
            let id = a
                .get("id")
                .and_then(Value::as_u64)
                .ok_or_else(|| bad("tokenizer.json: added token without id"))?;
            let c = a
                .get("content")
                .and_then(Value::as_str)
                .ok_or_else(|| bad("tokenizer.json: added token without content"))?;
            slots.push((id, c.to_string(), true));
        }
    }
    let max = slots.iter().map(|s| s.0).max().map_or(0, |m| m + 1);
    if max > 4_000_000 {
        return Err(bad(format!("tokenizer.json: absurd vocab size {max}")));
    }
    let mut tokens = vec![String::new(); max as usize];
    let mut special = vec![false; max as usize];
    // vocab first, added tokens (pushed last) override their slot
    for (id, t, sp) in slots {
        tokens[id as usize] = t;
        special[id as usize] = sp;
    }
    let merges = match model.get("merges").and_then(Value::as_array) {
        Some(a) => a
            .iter()
            .map(|m| match m {
                Value::String(s) => Ok(s.clone()),
                Value::Array(p) if p.len() == 2 => match (p[0].as_str(), p[1].as_str()) {
                    (Some(l), Some(r)) => Ok(format!("{l} {r}")),
                    _ => Err(bad("tokenizer.json: merge pair is not two strings")),
                },
                _ => Err(bad("tokenizer.json: bad merge entry")),
            })
            .collect::<Result<Vec<_>>>()?,
        None => return Err(bad("tokenizer.json: missing model.merges")),
    };
    BpeTokenizer::from_vocab(tokens, &merges, &special)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cautreo_tensor::DType;
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Tmp(PathBuf);
    impl Tmp {
        fn new() -> Self {
            static N: AtomicUsize = AtomicUsize::new(0);
            let p = std::env::temp_dir().join(format!(
                "cautreo_hf_test_{}_{}",
                std::process::id(),
                N.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&p).unwrap();
            Tmp(p)
        }
        fn write(&self, name: &str, data: &[u8]) {
            std::fs::write(self.0.join(name), data).unwrap();
        }
    }
    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    type T = (&'static str, &'static str, Vec<usize>, Vec<u8>);

    /// safetensors bytes with tensors laid out in order.
    fn st(ts: &[T]) -> Vec<u8> {
        let mut h = serde_json::Map::new();
        let mut data: Vec<u8> = Vec::new();
        for (n, d, s, b) in ts {
            h.insert(
                n.to_string(),
                json!({"dtype": d, "shape": s, "data_offsets": [data.len(), data.len() + b.len()]}),
            );
            data.extend(b);
        }
        let h = serde_json::to_vec(&Value::Object(h)).unwrap();
        let mut o = (h.len() as u64).to_le_bytes().to_vec();
        o.extend(h);
        o.extend(data);
        o
    }

    fn f32s(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn sha_hex(b: &[u8]) -> String {
        hex(&Sha256::digest(b))
    }

    fn config() -> Value {
        json!({
            "model_type": "granite", "hidden_size": 8, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "intermediate_size": 16,
            "max_position_embeddings": 64, "rope_theta": 10000000, "rms_norm_eps": 1e-5,
            "vocab_size": 4, "tie_word_embeddings": false,
            "attention_multiplier": 0.5, "embedding_multiplier": 2.0,
            "residual_multiplier": 0.25, "logits_scaling": 4.0,
            "bos_token_id": 1, "eos_token_id": 2
        })
    }

    fn tok_json() -> Value {
        json!({
            "added_tokens": [{"id": 3, "content": "<s>", "special": true}],
            "model": {"type": "BPE",
                "vocab": {"a": 0, "b": 1, "ab": 2},
                "merges": ["a b"]}
        })
    }

    const SH1: &str = "model-00001-of-00002.safetensors";
    const SH2: &str = "model-00002-of-00002.safetensors";

    fn make_dir() -> (Tmp, Vec<u8>, Vec<u8>) {
        let t = Tmp::new();
        let s1 = st(&[
            (
                "model.embed_tokens.weight",
                "F32",
                vec![4, 8],
                f32s(&[1.0; 32]),
            ),
            (
                "model.layers.0.self_attn.q_proj.weight",
                "F32",
                vec![8, 8],
                f32s(&[2.0; 64]),
            ),
        ]);
        let s2 = st(&[
            (
                "model.layers.0.mlp.down_proj.weight",
                "BF16",
                vec![8, 16],
                [0x80u8, 0x3f].repeat(128),
            ),
            ("model.norm.weight", "F32", vec![8], f32s(&[3.0; 8])),
            ("model.rotary.weird", "F32", vec![1], f32s(&[9.0])),
            ("vision_tower.blk.weight", "F32", vec![1], f32s(&[7.0])),
        ]);
        t.write(SH1, &s1);
        t.write(SH2, &s2);
        t.write(
            "model.safetensors.index.json",
            json!({"metadata": {}, "weight_map": {
                "model.embed_tokens.weight": SH1,
                "model.layers.0.self_attn.q_proj.weight": SH1,
                "model.layers.0.mlp.down_proj.weight": SH2,
                "model.norm.weight": SH2,
                "model.rotary.weird": SH2,
                "vision_tower.blk.weight": SH2,
            }})
            .to_string()
            .as_bytes(),
        );
        t.write("config.json", config().to_string().as_bytes());
        t.write("tokenizer.json", tok_json().to_string().as_bytes());
        (t, s1, s2)
    }

    #[test]
    fn sharded_dir_names_shapes_bytes_sha() {
        let (t, s1, s2) = make_dir();
        let d = HfDir::open(&t.0).unwrap();
        let mut names: Vec<&str> = d.tensors().iter().map(|t| t.name.as_str()).collect();
        names.sort();
        assert_eq!(
            names,
            [
                "blk.0.attn_q.weight",
                "blk.0.ffn_down.weight",
                "model.rotary.weird",
                "output_norm.weight",
                "token_embd.weight",
            ]
        );
        assert_eq!(d.unmapped(), ["model.rotary.weird"]);
        assert_eq!(d.skipped(), ["vision_tower.blk.weight"]);
        let by = |n: &str| d.tensors().iter().find(|t| t.name == n).unwrap().clone();
        let (emb, q, down, norm) = (
            by("token_embd.weight"),
            by("blk.0.attn_q.weight"),
            by("blk.0.ffn_down.weight"),
            by("output_norm.weight"),
        );
        assert_eq!((q.dtype, q.shape.clone()), (DType::F32, vec![8, 8]));
        assert_eq!((down.dtype, down.shape.clone()), (DType::BF16, vec![8, 16]));
        assert_eq!(emb.shape, vec![4, 8]);
        assert_eq!(d.tensor_bytes(&emb).unwrap(), &f32s(&[1.0; 32])[..]);
        assert_eq!(d.tensor_bytes(&q).unwrap(), &f32s(&[2.0; 64])[..]);
        assert_eq!(
            d.tensor_bytes(&down).unwrap(),
            &[0x80u8, 0x3f].repeat(128)[..]
        );
        assert_eq!(d.tensor_bytes(&norm).unwrap(), &f32s(&[3.0; 8])[..]);
        // sha = sha256(hex(shard1) ++ hex(shard2))
        let (h1, h2) = (sha_hex(&s1), sha_hex(&s2));
        assert_eq!(d.file_hashes(), [(SH1, h1.as_str()), (SH2, h2.as_str())]);
        assert_eq!(d.weights_sha256(), sha_hex(format!("{h1}{h2}").as_bytes()));
    }

    #[test]
    fn single_file_dir() {
        let t = Tmp::new();
        let s = st(&[("lm_head.weight", "F32", vec![2, 2], f32s(&[1.0; 4]))]);
        t.write("model.safetensors", &s);
        t.write("config.json", config().to_string().as_bytes());
        let d = HfDir::open(&t.0).unwrap();
        assert_eq!(d.tensors()[0].name, "output.weight");
        assert_eq!(d.file_hashes().len(), 1);
        assert!(d.tokenizer().unwrap().is_none());
    }

    #[test]
    fn metadata_from_config() {
        let (t, _, _) = make_dir();
        let d = HfDir::open(&t.0).unwrap();
        let i = |k: &str| d.meta(k).cloned();
        let int = |v: i64| Some(MetaValue::Int(v));
        let flt = |v: f64| Some(MetaValue::Float(v));
        assert_eq!(
            i("general.architecture"),
            Some(MetaValue::Str("granite".into()))
        );
        assert_eq!(
            i("cautreo.rope_layout"),
            Some(MetaValue::Str("neox".into()))
        );
        assert_eq!(i("granite.block_count"), int(2));
        assert_eq!(i("granite.embedding_length"), int(8));
        assert_eq!(i("granite.feed_forward_length"), int(16));
        assert_eq!(i("granite.attention.head_count"), int(4));
        assert_eq!(i("granite.attention.head_count_kv"), int(2));
        assert_eq!(i("granite.attention.key_length"), int(2));
        assert_eq!(i("granite.context_length"), int(64));
        assert_eq!(i("granite.rope.freq_base"), flt(1e7));
        assert_eq!(i("granite.attention.layer_norm_rms_epsilon"), flt(1e-5));
        assert_eq!(i("granite.vocab_size"), int(4));
        assert_eq!(i("granite.tie_embeddings"), Some(MetaValue::Bool(false)));
        assert_eq!(i("granite.attention.scale"), flt(0.5));
        assert_eq!(i("granite.embedding_scale"), flt(2.0));
        assert_eq!(i("granite.residual_scale"), flt(0.25));
        assert_eq!(i("granite.logit_scale"), flt(4.0));
        assert_eq!(i("tokenizer.ggml.eos_token_id"), int(2));
    }

    #[test]
    fn nested_text_config_layer_types_and_head_dim() {
        let cfg = json!({
            "model_type": "qwen3_5", "tie_word_embeddings": true,
            "text_config": {
                "model_type": "qwen3_5_text", "hidden_size": 16, "num_hidden_layers": 3,
                "num_attention_heads": 4, "head_dim": 8, "sliding_window": 128,
                "layer_types": ["linear_attention", "linear_attention", "full_attention"],
                "rope_parameters": {"rope_theta": 5000000.0}
            }
        });
        let m = config_meta(&cfg).unwrap();
        let get = |k: &str| m.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
        assert_eq!(
            get("general.architecture"),
            Some(MetaValue::Str("qwen35".into()))
        );
        assert_eq!(get("qwen35.attention.key_length"), Some(MetaValue::Int(8)));
        assert_eq!(
            get("qwen35.attention.head_count_kv"),
            Some(MetaValue::Int(4))
        );
        assert_eq!(
            get("qwen35.attention.sliding_window"),
            Some(MetaValue::Int(128))
        );
        assert_eq!(get("qwen35.rope.freq_base"), Some(MetaValue::Float(5e6)));
        assert_eq!(get("qwen35.tie_embeddings"), Some(MetaValue::Bool(true)));
        assert_eq!(get("granite.attention.scale"), None);
        match get("qwen35.attention.layer_types") {
            Some(MetaValue::Array(a)) => assert_eq!(a.len(), 3),
            o => panic!("{o:?}"),
        }
        assert!(config_meta(&json!({"model_type": "llama"})).is_err());
    }

    #[test]
    fn name_table() {
        let ok = |s: &str| NameMap::Mapped(s.to_string());
        let cases = [
            (
                "model.layers.12.input_layernorm.weight",
                "blk.12.attn_norm.weight",
            ),
            ("model.layers.3.self_attn.q_proj.bias", "blk.3.attn_q.bias"),
            (
                "model.layers.3.self_attn.o_proj.weight",
                "blk.3.attn_output.weight",
            ),
            (
                "model.layers.3.self_attn.k_norm.weight",
                "blk.3.attn_k_norm.weight",
            ),
            (
                "model.layers.0.post_attention_layernorm.weight",
                "blk.0.ffn_norm.weight",
            ),
            (
                "model.layers.0.mlp.gate_proj.weight",
                "blk.0.ffn_gate.weight",
            ),
            ("model.layers.0.mlp.up_proj.weight", "blk.0.ffn_up.weight"),
            (
                "model.language_model.layers.1.mlp.up_proj.weight",
                "blk.1.ffn_up.weight",
            ),
            (
                "language_model.model.embed_tokens.weight",
                "token_embd.weight",
            ),
            ("model.language_model.norm.weight", "output_norm.weight"),
            ("language_model.lm_head.weight", "output.weight"),
        ];
        for (hf, gg) in cases {
            assert_eq!(map_name(hf), ok(gg), "{hf}");
        }
        assert_eq!(
            map_name("model.visual.blocks.0.attn.qkv.weight"),
            NameMap::Skipped
        );
        for u in [
            "model.layers.0.pre_feedforward_layernorm.weight",
            "model.layers.x.mlp.up_proj.weight",
            "model.layers.0.mlp.up_proj.scale",
        ] {
            assert_eq!(map_name(u), NameMap::Unmapped, "{u}");
        }
    }

    #[test]
    fn malformed_index_and_files_are_errors() {
        let (t, _, _) = make_dir();
        let idx = "model.safetensors.index.json";
        t.write(idx, b"{not json");
        assert!(HfDir::open(&t.0).is_err());
        t.write(idx, b"{\"weight_map\": 3}");
        assert!(HfDir::open(&t.0).is_err());
        t.write(
            idx,
            json!({"weight_map": {"a": "../evil.safetensors"}})
                .to_string()
                .as_bytes(),
        );
        assert!(HfDir::open(&t.0).is_err());
        // tensor listed for the wrong shard
        t.write(
            idx,
            json!({"weight_map": {"model.norm.weight": SH1}})
                .to_string()
                .as_bytes(),
        );
        assert!(HfDir::open(&t.0).is_err());
        // missing config / weights
        let e = Tmp::new();
        assert!(HfDir::open(&e.0).is_err());
        e.write("config.json", config().to_string().as_bytes());
        assert!(HfDir::open(&e.0).is_err());
    }

    #[test]
    fn forged_info_is_bounds_checked() {
        let (t, _, _) = make_dir();
        let d = HfDir::open(&t.0).unwrap();
        let mut i = d.tensors()[0].clone();
        i.offset = u64::MAX - 1;
        assert!(d.tensor_bytes(&i).is_err());
    }

    #[test]
    fn tokenizer_json() {
        let (t, _, _) = make_dir();
        let d = HfDir::open(&t.0).unwrap();
        let tk = d.tokenizer().unwrap().unwrap();
        assert_eq!(tk.vocab_size(), 4);
        assert_eq!(tk.encode("ab").unwrap(), vec![2]);
        assert_eq!(tk.encode("<s>ab").unwrap(), vec![3, 2]);
        assert_eq!((tk.bos, tk.eos), (Some(1), Some(2)));
        // pair-style merges
        let mut j = tok_json();
        j["model"]["merges"] = json!([["a", "b"]]);
        assert_eq!(
            bpe_from_tokenizer_json(&j).unwrap().encode("ab").unwrap(),
            vec![2]
        );
        // non-BPE and broken merges are errors
        let mut j = tok_json();
        j["model"]["type"] = json!("Unigram");
        assert!(matches!(
            bpe_from_tokenizer_json(&j),
            Err(FormatError::Unsupported(_))
        ));
        let mut j = tok_json();
        j["model"]["merges"] = json!(["a zz"]);
        assert!(bpe_from_tokenizer_json(&j).is_err());
        assert!(bpe_from_tokenizer_json(&json!({})).is_err());
    }

    #[test]
    fn qwen35_and_ministral3_names() {
        let m = |n: &str| match map_name(n) {
            NameMap::Mapped(x) => x,
            o => panic!("{n}: {o:?}"),
        };
        let q = "model.language_model.layers.7.";
        for (hf, want) in [
            ("linear_attn.in_proj_qkv.weight", "attn_qkv.weight"),
            ("linear_attn.in_proj_z.weight", "attn_gate.weight"),
            ("linear_attn.in_proj_a.weight", "ssm_alpha.weight"),
            ("linear_attn.in_proj_b.weight", "ssm_beta.weight"),
            ("linear_attn.conv1d.weight", "ssm_conv1d.weight"),
            ("linear_attn.A_log", "ssm_a_log"),
            ("linear_attn.dt_bias", "ssm_dt.bias"),
            ("linear_attn.norm.weight", "ssm_norm.weight"),
            ("linear_attn.out_proj.weight", "ssm_out.weight"),
            ("self_attn.q_norm.weight", "attn_q_norm.weight"),
            ("post_attention_layernorm.weight", "ffn_norm.weight"),
        ] {
            assert_eq!(m(&format!("{q}{hf}")), format!("blk.7.{want}"), "{hf}");
        }
        assert_eq!(
            m("model.language_model.embed_tokens.weight"),
            "token_embd.weight"
        );
        assert_eq!(m("model.language_model.norm.weight"), "output_norm.weight");
        assert_eq!(
            m("language_model.model.layers.3.self_attn.o_proj.weight"),
            "blk.3.attn_output.weight"
        );
        assert_eq!(m("language_model.model.norm.weight"), "output_norm.weight");
        for skip in [
            "mtp.fc.weight",
            "mtp.layers.0.self_attn.q_proj.weight",
            "mtp.norm.weight",
            "model.visual.blocks.0.attn.qkv.weight",
            "vision_tower.transformer.layers.0.ffn_norm.weight",
            "multi_modal_projector.patch_merger.merging_layer.weight",
        ] {
            assert_eq!(map_name(skip), NameMap::Skipped, "{skip}");
        }
    }
}
