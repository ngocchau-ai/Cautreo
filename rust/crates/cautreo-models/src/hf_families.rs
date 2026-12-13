//! End-to-end checks of the Ministral 3 and Qwen3.5 families through `HfDir` (unit level; real-model
//! parity against HF vectors runs on Kaggle later, `cautreo parity <hf_dir>`).
//!
//! Method: a random-weight synthetic model with GGUF names ("twin A") is exported to a Hugging Face
//! directory that uses the tensor names / shapes / config layout OBSERVED on the real repos
//! (2026-12-06, safetensors headers + `config.json` of the HF hub):
//!
//! `Qwen/Qwen3.5-0.8B` (`Qwen3_5ForConditionalGeneration`, 488 tensors, 1 file
//! `model.safetensors-00001-of-00001.safetensors` + index; BF16 except `A_log`/`norm` F32):
//! ```text
//! model.language_model.embed_tokens.weight            [248320,1024]   (tied: no lm_head)
//! model.language_model.norm.weight                    [1024]
//! model.language_model.layers.N.input_layernorm.weight / post_attention_layernorm.weight [1024]
//! model.language_model.layers.N.mlp.{gate,up,down}_proj.weight
//! linear_attention layers (18 of 24):
//!   .linear_attn.in_proj_qkv.weight [6144,1024]  (q 2048 | k 2048 | v 2048, head-major)
//!   .linear_attn.in_proj_z.weight   [2048,1024]  .in_proj_a.weight [16,1024]  .in_proj_b.weight [16,1024]
//!   .linear_attn.conv1d.weight      [6144,1,4]   .A_log [16] F32   .dt_bias [16]   .norm.weight [128] F32
//!   .linear_attn.out_proj.weight    [1024,2048]
//! full_attention layers (6 of 24):
//!   .self_attn.q_proj.weight [4096,1024] (= 8 heads * 2 * 256: per head [q | gate])
//!   .self_attn.k_proj.weight [512,1024]  .v_proj.weight [512,1024]  .o_proj.weight [1024,2048]
//!   .self_attn.q_norm.weight / k_norm.weight [256]
//! model.visual.*            (153 tensors, skipped)
//! mtp.fc.weight, mtp.layers.0.*, mtp.norm.weight, mtp.pre_fc_norm_*  (skipped)
//! ```
//! `mistralai/Ministral-3-3B-Instruct-2512-BF16` (`Mistral3ForConditionalGeneration`, 458 tensors,
//! `model-0000{1,2}-of-00002.safetensors` + index; also an unused `consolidated.safetensors`):
//! ```text
//! language_model.model.embed_tokens.weight  (tied: no lm_head)   language_model.model.norm.weight
//! language_model.model.layers.N.{input_layernorm,post_attention_layernorm}.weight
//! language_model.model.layers.N.self_attn.{q,k,v,o}_proj.weight   (no q/k norm, no bias)
//! language_model.model.layers.N.mlp.{gate,up,down}_proj.weight
//! multi_modal_projector.*, vision_tower.*   (skipped)
//! ```
//! Twin B reads the exported directory through `HfDir`. Both twins must give the same logits, which
//! checks the name map, the conv squeeze, `A_log`, the `(1 + w)` norms, the q/gate split, the rope
//! metadata translation and the decoder in one go.
use crate::decoder::DecoderModel;
use crate::testutil::{SynthModel, SynthSpec};
use crate::Model;
use cautreo_formats::hf::HfDir;
use cautreo_formats::{MetaValue, ModelSource};
use std::path::PathBuf;

struct Tmp(PathBuf);
impl Tmp {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!("cautreo_fam_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Tmp(p)
    }
}
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[derive(Clone, Copy)]
enum Tx {
    Id,
    /// stored weight = synthetic weight - 1 (HF zero-centred norm)
    Minus1,
    /// `[C,K]` -> `[C,1,K]`
    ConvUnsqueeze,
    /// `A_log = ln(-ssm_a)`
    ALog,
}

/// GGUF-style synthetic name -> (HF name, transform). `lp` is the language-model prefix.
fn to_hf(name: &str, lp: &str, centred: bool) -> (String, Tx) {
    let n1 = if centred { Tx::Minus1 } else { Tx::Id };
    match name {
        "token_embd.weight" => return (format!("{lp}embed_tokens.weight"), Tx::Id),
        "output_norm.weight" => return (format!("{lp}norm.weight"), n1),
        _ => {}
    }
    let rest = name.strip_prefix("blk.").unwrap();
    let (l, tail) = rest.split_once('.').unwrap();
    let (t, tx) = match tail {
        "attn_norm.weight" => ("input_layernorm.weight", n1),
        "ffn_norm.weight" => ("post_attention_layernorm.weight", n1),
        "attn_q.weight" => ("self_attn.q_proj.weight", Tx::Id),
        "attn_k.weight" => ("self_attn.k_proj.weight", Tx::Id),
        "attn_v.weight" => ("self_attn.v_proj.weight", Tx::Id),
        "attn_output.weight" => ("self_attn.o_proj.weight", Tx::Id),
        "attn_q_norm.weight" => ("self_attn.q_norm.weight", n1),
        "attn_k_norm.weight" => ("self_attn.k_norm.weight", n1),
        "ffn_gate.weight" => ("mlp.gate_proj.weight", Tx::Id),
        "ffn_up.weight" => ("mlp.up_proj.weight", Tx::Id),
        "ffn_down.weight" => ("mlp.down_proj.weight", Tx::Id),
        "attn_qkv.weight" => ("linear_attn.in_proj_qkv.weight", Tx::Id),
        "attn_gate.weight" => ("linear_attn.in_proj_z.weight", Tx::Id),
        "ssm_alpha.weight" => ("linear_attn.in_proj_a.weight", Tx::Id),
        "ssm_beta.weight" => ("linear_attn.in_proj_b.weight", Tx::Id),
        "ssm_conv1d.weight" => ("linear_attn.conv1d.weight", Tx::ConvUnsqueeze),
        "ssm_a" => ("linear_attn.A_log", Tx::ALog),
        "ssm_dt.bias" => ("linear_attn.dt_bias", Tx::Id),
        "ssm_norm.weight" => ("linear_attn.norm.weight", Tx::Id), // plain weight, no offset
        "ssm_out.weight" => ("linear_attn.out_proj.weight", Tx::Id),
        other => panic!("unexpected synthetic tensor {other}"),
    };
    (format!("{lp}layers.{l}.{t}"), tx)
}

fn write_safetensors(path: &std::path::Path, ts: &[(String, Vec<usize>, Vec<f32>)]) {
    let mut sorted: Vec<&(String, Vec<usize>, Vec<f32>)> = ts.iter().collect();
    sorted.sort_by(|a, b| a.0.cmp(&b.0));
    let (mut hdr, mut data) = (String::from("{"), Vec::<u8>::new());
    for (i, (n, s, v)) in sorted.iter().enumerate() {
        let b = data.len();
        data.extend(v.iter().flat_map(|x| x.to_le_bytes()));
        let shape: Vec<String> = s.iter().map(|d| d.to_string()).collect();
        if i > 0 {
            hdr.push(',');
        }
        hdr.push_str(&format!(
            "\"{n}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{b},{}]}}",
            shape.join(","),
            data.len()
        ));
    }
    hdr.push('}');
    let mut out = (hdr.len() as u64).to_le_bytes().to_vec();
    out.extend(hdr.as_bytes());
    out.extend(data);
    std::fs::write(path, out).unwrap();
}

/// Exports `src` to an HF directory (`config` is the config.json text) plus decoy tensors.
fn export(src: &SynthModel, dir: &Tmp, config: &str, lp: &str, centred: bool, decoys: &[&str]) {
    let mut ts: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    for t in src.tensors() {
        let (name, tx) = to_hf(&t.name, lp, centred);
        let mut v = src.tensor_f32(&t.name);
        let mut shape = t.shape.clone();
        match tx {
            Tx::Id => {}
            Tx::Minus1 => v.iter_mut().for_each(|x| *x -= 1.0),
            Tx::ConvUnsqueeze => shape = vec![shape[0], 1, shape[1]],
            Tx::ALog => v.iter_mut().for_each(|x| *x = (-*x).ln()),
        }
        ts.push((name, shape, v));
    }
    for d in decoys {
        ts.push((d.to_string(), vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]));
    }
    write_safetensors(&dir.0.join("model.safetensors"), &ts);
    std::fs::write(dir.0.join("config.json"), config).unwrap();
}

fn logits<S: ModelSource + Send + Sync>(m: &DecoderModel<S>, toks: &[u32]) -> Vec<f32> {
    m.forward(toks, m.new_state().as_mut()).unwrap()
}

fn max_rel(a: &[f32], b: &[f32]) -> f32 {
    let sc = b.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / sc
}

const PROMPT: [u32; 9] = [3, 17, 5, 5, 40, 1, 22, 9, 30];

#[test]
fn qwen35_hf_dir_matches_synthetic_twin() {
    let mut spec = SynthSpec::tiny("qwen35");
    let types = [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ];
    spec.n_layers = 4;
    spec.layer_types = Some(types.iter().map(|t| t.to_string()).collect());
    spec.output_gate = true;
    spec.qk_norm = true;
    spec.tie_embeddings = true;
    let mut twin_a = SynthModel::build(&spec);
    // synthetic weights are in HF (grouped) V-head order
    twin_a.set_meta("cautreo.linear_v_order", MetaValue::Str("grouped".into()));
    twin_a.set_meta("qwen35.rope.dimension_count", MetaValue::Int(4));
    twin_a.set_meta(
        "qwen35.rope.mrope_section",
        MetaValue::Array(vec![
            MetaValue::Int(1),
            MetaValue::Int(1),
            MetaValue::Int(0),
        ]),
    );
    let lt: Vec<String> = types.iter().map(|t| format!("\"{t}\"")).collect();
    let config = format!(
        r#"{{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5",
        "tie_word_embeddings":true,
        "text_config":{{"model_type":"qwen3_5_text","hidden_size":32,"num_hidden_layers":4,
        "num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"intermediate_size":64,
        "vocab_size":48,"max_position_embeddings":64,"rms_norm_eps":1e-05,
        "tie_word_embeddings":true,"attn_output_gate":true,"full_attention_interval":4,
        "layer_types":[{}],"linear_conv_kernel_dim":4,"linear_key_head_dim":4,
        "linear_num_key_heads":2,"linear_value_head_dim":6,"linear_num_value_heads":4,
        "mtp_num_hidden_layers":1,
        "rope_parameters":{{"mrope_interleaved":true,"mrope_section":[1,1,0],
        "rope_type":"default","rope_theta":10000,"partial_rotary_factor":0.5}}}},
        "vision_config":{{"model_type":"qwen3_5"}}}}"#,
        lt.join(",")
    );
    let dir = Tmp::new("qwen35");
    export(
        &twin_a,
        &dir,
        &config,
        "model.language_model.",
        true,
        &[
            "model.visual.patch_embed.proj.weight",
            "mtp.fc.weight",
            "mtp.layers.0.mlp.up_proj.weight",
            "mtp.norm.weight",
        ],
    );
    let hf = HfDir::open(&dir.0).unwrap();
    assert!(hf.unmapped().is_empty(), "{:?}", hf.unmapped());
    assert_eq!(hf.skipped().len(), 4);
    // metadata translation
    let int = |k: &str| match hf.meta(k) {
        Some(MetaValue::Int(i)) => *i,
        o => panic!("{k}: {o:?}"),
    };
    assert_eq!(int("qwen35.rope.dimension_count"), 4);
    assert_eq!(int("qwen35.ssm.inner_size"), 24);
    assert_eq!(int("qwen35.ssm.state_size"), 4);
    assert_eq!(int("qwen35.ssm.group_count"), 2);
    assert_eq!(int("qwen35.ssm.time_step_rank"), 4);
    assert_eq!(int("qwen35.ssm.conv_kernel"), 4);
    assert_eq!(
        hf.meta("qwen35.attention.output_gate"),
        Some(&MetaValue::Bool(true))
    );
    assert_eq!(
        hf.meta("cautreo.norm_weight_offset"),
        Some(&MetaValue::Float(1.0))
    );
    assert!(hf.meta("qwen35.rope.scaling.type").is_none());
    let conv = hf
        .tensors()
        .iter()
        .find(|t| t.name == "blk.0.ssm_conv1d.weight")
        .unwrap();
    assert_eq!(conv.shape, vec![24 + 2 * 8, 4]);

    let a = DecoderModel::load(twin_a).unwrap();
    let b = DecoderModel::load(hf).unwrap();
    let (la, lb) = (logits(&a, &PROMPT), logits(&b, &PROMPT));
    let e = max_rel(&lb, &la);
    assert!(e <= 1e-4, "HfDir vs synthetic twin: rel err {e}");
    assert!(la.iter().all(|v| v.is_finite()));
}

#[test]
fn ministral3_hf_dir_matches_synthetic_twin() {
    let mut spec = SynthSpec::tiny("ministral3");
    spec.tie_embeddings = true;
    let mut twin_a = SynthModel::build(&spec);
    let mut plain = SynthModel::build(&spec);
    plain.set_meta("cautreo.rope_layout", MetaValue::Str("neox".into()));
    let f = |v: f64| MetaValue::Float(v);
    twin_a.set_meta("cautreo.rope_layout", MetaValue::Str("neox".into()));
    twin_a.set_meta(
        "ministral3.rope.scaling.type",
        MetaValue::Str("yarn".into()),
    );
    for (k, v) in [
        ("factor", 4.0),
        ("original_context_length", 4.0),
        ("yarn_beta_fast", 32.0),
        ("yarn_beta_slow", 1.0),
        ("yarn_mscale", 1.0),
        ("yarn_mscale_all_dim", 1.0),
    ] {
        twin_a.set_meta(&format!("ministral3.rope.scaling.{k}"), f(v));
    }
    twin_a.set_meta("ministral3.rope.llama4_scaling_beta", f(0.5));
    let config = r#"{"architectures":["Mistral3ForConditionalGeneration"],"model_type":"mistral3",
        "text_config":{"model_type":"ministral3","hidden_size":32,"num_hidden_layers":2,
        "num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"intermediate_size":64,
        "vocab_size":48,"max_position_embeddings":64,"rms_norm_eps":1e-05,
        "sliding_window":null,"tie_word_embeddings":true,
        "rope_parameters":{"beta_fast":32.0,"beta_slow":1.0,"factor":4.0,
        "llama_4_scaling_beta":0.5,"mscale":1.0,"mscale_all_dim":1.0,
        "original_max_position_embeddings":4,"rope_theta":10000.0,"rope_type":"yarn",
        "type":"yarn"}},
        "vision_config":{"model_type":"pixtral"}}"#;
    let dir = Tmp::new("ministral3");
    export(
        &twin_a,
        &dir,
        config,
        "language_model.model.",
        false,
        &[
            "multi_modal_projector.linear_1.weight",
            "vision_tower.transformer.layers.0.attention.q_proj.weight",
        ],
    );
    let hf = HfDir::open(&dir.0).unwrap();
    assert!(hf.unmapped().is_empty(), "{:?}", hf.unmapped());
    assert_eq!(hf.skipped().len(), 2);
    assert!(hf.meta("cautreo.norm_weight_offset").is_none());
    assert!(hf.meta("ministral3.rope.dimension_count").is_none());
    for k in [
        "rope.scaling.factor",
        "rope.scaling.original_context_length",
        "rope.scaling.yarn_beta_fast",
        "rope.scaling.yarn_beta_slow",
        "rope.scaling.yarn_mscale",
        "rope.scaling.yarn_mscale_all_dim",
        "rope.llama4_scaling_beta",
    ] {
        let k = format!("ministral3.{k}");
        assert_eq!(hf.meta(&k), twin_a.meta(&k), "{k}");
    }
    let a = DecoderModel::load(twin_a).unwrap();
    let b = DecoderModel::load(hf).unwrap();
    let p = DecoderModel::load(plain).unwrap();
    let (la, lb) = (logits(&a, &PROMPT), logits(&b, &PROMPT));
    let e = max_rel(&lb, &la);
    assert!(e <= 1e-5, "HfDir vs synthetic twin: rel err {e}");
    // YaRN + llama4 scaling actually change the logits for positions past the original window
    assert!(max_rel(&la, &logits(&p, &PROMPT)) > 1e-3);
}

/// llama.cpp's Qwen3.5 converter moves V heads from grouped (HF) to tiled order; the tiled loader
/// path on the reordered weights must give the same logits as the grouped path on the originals.
#[test]
fn qwen35_tiled_v_heads_match_grouped() {
    use crate::testutil::SYNTH_LINEAR;
    let (nk, nv, dk, dv, _) = SYNTH_LINEAR;
    let ratio = nv / nk;
    let mut spec = SynthSpec::tiny("qwen35");
    let types = ["linear_attention", "full_attention"];
    spec.n_layers = 2;
    spec.layer_types = Some(types.iter().map(|t| t.to_string()).collect());
    spec.output_gate = true;
    spec.qk_norm = true;
    let mut grouped = SynthModel::build(&spec).dequantized_f32();
    grouped.set_meta("cautreo.linear_v_order", MetaValue::Str("grouped".into()));
    // tiled slot t holds grouped head kh * ratio + j, with j = t / nk, kh = t % nk
    let src_head = |t: usize| (t % nk) * ratio + t / nk;
    // permute `nv` blocks of `blk` values starting at `off` inside one slice
    let perm = |v: &[f32], off: usize, blk: usize| -> Vec<f32> {
        let mut o = v.to_vec();
        for t in 0..nv {
            let g = src_head(t);
            o[off + t * blk..off + (t + 1) * blk].copy_from_slice(&v[off + g * blk..off + (g + 1) * blk]);
        }
        o
    };
    let kd = nk * dk;
    let mut tiled = grouped.map_f32(|name, shape, vals| {
        if !name.starts_with("blk.0.") {
            return vals;
        }
        let cols = *shape.last().unwrap();
        let rows = vals.len() / cols;
        let by_rows = |off_rows: usize, blk_rows: usize| perm(&vals, off_rows * cols, blk_rows * cols);
        match &name[6..] {
            "attn_qkv.weight" => by_rows(2 * kd, dv),
            "attn_gate.weight" => by_rows(0, dv),
            "ssm_alpha.weight" | "ssm_beta.weight" => by_rows(0, 1),
            "ssm_conv1d.weight" => by_rows(2 * kd, dv),
            "ssm_a" | "ssm_a_log" | "ssm_dt.bias" => perm(&vals, 0, 1),
            "ssm_out.weight" => {
                let mut o = vals.clone();
                for r in 0..rows {
                    let row = perm(&vals[r * cols..(r + 1) * cols], 0, dv);
                    o[r * cols..(r + 1) * cols].copy_from_slice(&row);
                }
                o
            }
            _ => vals,
        }
    });
    tiled.set_meta("cautreo.linear_v_order", MetaValue::Str("tiled".into()));
    let mut tiled_default = tiled.map_f32(|_, _, v| v);
    tiled_default.remove_meta("cautreo.linear_v_order");
    let a = DecoderModel::load(grouped).unwrap();
    let b = DecoderModel::load(tiled).unwrap();
    let c = DecoderModel::load(tiled_default).unwrap();
    let (la, lb, lc) = (logits(&a, &PROMPT), logits(&b, &PROMPT), logits(&c, &PROMPT));
    let e = max_rel(&la, &lb);
    // f16 KV: different summation order upstream can flip a K/V rounding
    assert!(e <= 1e-4, "tiled vs grouped: rel err {e}");
    assert_eq!(lb, lc, "qwen35 GGUF must default to tiled");
    assert!(la.iter().all(|v| v.is_finite()));
}
