//! `cautreo-quant pack <hf_dir>`: an HF safetensors directory (BF16 + F32) packs into a GGUF
//! that carries every metadata key the decoder needs and decodes like the source.
use cautreo_formats::gguf::GgufFile;
use cautreo_formats::hf::HfDir;
use cautreo_formats::{MetaValue, ModelSource};
use cautreo_models::testutil::{SynthModel, SynthSpec};
use cautreo_models::{DecoderModel, Model};
use cautreo_quant::tool::{pack_model, PackOptions};
use serde_json::json;
use std::path::PathBuf;

struct Tmp(PathBuf);
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn hf_name(gguf: &str) -> String {
    match gguf {
        "token_embd.weight" => return "model.embed_tokens.weight".into(),
        "output.weight" => return "lm_head.weight".into(),
        "output_norm.weight" => return "model.norm.weight".into(),
        _ => {}
    }
    let rest = gguf.strip_prefix("blk.").unwrap();
    let (l, tail) = rest.split_once('.').unwrap();
    let m = match tail.strip_suffix(".weight").unwrap() {
        "attn_norm" => "input_layernorm",
        "ffn_norm" => "post_attention_layernorm",
        "attn_q" => "self_attn.q_proj",
        "attn_k" => "self_attn.k_proj",
        "attn_v" => "self_attn.v_proj",
        "attn_output" => "self_attn.o_proj",
        "ffn_gate" => "mlp.gate_proj",
        "ffn_up" => "mlp.up_proj",
        "ffn_down" => "mlp.down_proj",
        o => panic!("{o}"),
    };
    format!("model.layers.{l}.{m}.weight")
}

/// Writes the synthetic tiny model as an HF directory: 2-D weights BF16, the rest F32.
fn write_hf_dir(spec: &SynthSpec) -> Tmp {
    let dir = std::env::temp_dir().join(format!("cautreo_quant_hf_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let m = SynthModel::build(spec);
    let mut header = serde_json::Map::new();
    let mut data: Vec<u8> = Vec::new();
    for t in m.tensors() {
        let vals = m.tensor_f32(&t.name);
        let (dtype, bytes): (&str, Vec<u8>) = if t.shape.len() == 2 {
            (
                "BF16",
                vals.iter()
                    .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                    .collect(),
            )
        } else {
            ("F32", vals.iter().flat_map(|v| v.to_le_bytes()).collect())
        };
        header.insert(
            hf_name(&t.name),
            json!({"dtype": dtype, "shape": t.shape,
                   "data_offsets": [data.len(), data.len() + bytes.len()]}),
        );
        data.extend(bytes);
    }
    let h = serde_json::to_vec(&header).unwrap();
    let mut file = (h.len() as u64).to_le_bytes().to_vec();
    file.extend(h);
    file.extend(data);
    std::fs::write(dir.join("model.safetensors"), file).unwrap();
    let cfg = json!({
        "model_type": "granite", "hidden_size": spec.d_model,
        "num_hidden_layers": spec.n_layers, "num_attention_heads": spec.n_heads,
        "num_key_value_heads": spec.n_kv_heads, "intermediate_size": spec.ffn_dim,
        "max_position_embeddings": spec.max_ctx, "rope_theta": 10000.0,
        "rms_norm_eps": 1e-5, "vocab_size": spec.vocab, "tie_word_embeddings": false,
        "attention_multiplier": 0.25, "embedding_multiplier": 2.0,
        "residual_multiplier": 0.5, "logits_scaling": 4.0,
        "bos_token_id": 1, "eos_token_id": 2
    });
    std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
    Tmp(dir)
}

#[test]
fn hf_dir_packs_with_all_decoder_metadata_and_decodes_like_the_source() {
    let tmp = write_hf_dir(&SynthSpec::tiny("llama"));
    let hf = HfDir::open(&tmp.0).unwrap();
    let o = PackOptions {
        target_bpw: 10.0,
        lo: 8,
        hi: 8,
        group: 32,
        block_rows: 16,
        ..Default::default()
    };
    let (bytes, rep) = pack_model(&hf, &o).unwrap();
    assert!(rep.true_bpw() <= 10.0, "{}", rep.true_bpw());
    let f = GgufFile::parse(bytes).unwrap();

    for key in [
        "general.architecture",
        "cautreo.rope_layout",
        "granite.block_count",
        "granite.embedding_length",
        "granite.attention.head_count",
        "granite.attention.head_count_kv",
        "granite.attention.key_length",
        "granite.feed_forward_length",
        "granite.context_length",
        "granite.rope.freq_base",
        "granite.attention.layer_norm_rms_epsilon",
        "granite.tie_embeddings",
        "granite.attention.scale",
        "granite.embedding_scale",
        "granite.residual_scale",
        "granite.logit_scale",
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
    ] {
        let want = hf.meta(key).unwrap_or_else(|| panic!("source lacks {key}"));
        assert_eq!(f.meta(key), Some(want), "{key}");
    }
    assert!(matches!(
        f.meta("granite.attention.scale"),
        Some(MetaValue::Float(_))
    ));

    let a = DecoderModel::load(hf).unwrap();
    let b = DecoderModel::load(f).unwrap();
    let prompt = [3u32, 17, 5, 5, 40, 1, 22, 9, 30];
    let la = a.forward(&prompt, a.new_state().as_mut()).unwrap();
    let lb = b.forward(&prompt, b.new_state().as_mut()).unwrap();
    let scale = la.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    let err = la
        .iter()
        .zip(&lb)
        .fold(0f32, |m, (x, y)| m.max((x - y).abs()))
        / scale;
    assert!(err < 0.05, "8-bit pack of BF16 source drifted: {err}");
}
