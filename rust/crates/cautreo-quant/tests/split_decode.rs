//! End to end: a synthetic model packed with mixed bits (split tensors `W.qg.<k>`) loads in the
//! decoder and produces the same logits as a model built from the dequantised weights.
use cautreo_formats::gguf::{GgufFile, GgufWriter};
use cautreo_formats::MetaValue;
use cautreo_kernels::dequant_row;
use cautreo_models::testutil::{SynthModel, SynthSpec};
use cautreo_models::{DecoderModel, Model};
use cautreo_quant::tool::{load_mixed, pack_model, PackOptions, SourceAdapter};
use cautreo_tensor::DType;

const KEYS: &[&str] = &[
    "block_count",
    "embedding_length",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "feed_forward_length",
    "context_length",
    "rope.freq_base",
    "attention.layer_norm_rms_epsilon",
    "vocab_size",
    "tie_embeddings",
];

fn packed(spec: &SynthSpec) -> Vec<u8> {
    let m = SynthModel::build(spec);
    let mut keys = vec!["general.architecture".to_string()];
    keys.extend(KEYS.iter().map(|k| format!("{}.{k}", spec.arch)));
    let src = SourceAdapter { src: &m, keys };
    let o = PackOptions {
        target_bpw: 5.0,
        lo: 2,
        hi: 5,
        group: 32,
        block_rows: 8,
        ..Default::default()
    };
    let (bytes, rep) = pack_model(&src, &o).unwrap();
    assert!(rep.true_bpw() <= 5.0);
    bytes
}

/// Same model with every split tensor re-assembled as one F32 tensor and everything else F32.
fn dequantised_twin(f: &GgufFile) -> Vec<u8> {
    let mut w = GgufWriter::new();
    for (k, v) in f.metadata() {
        if !k.starts_with("cautreo.split.") {
            w.meta(k, v.clone());
        }
    }
    for t in f.all_tensors() {
        if t.name.contains(".qg.") {
            continue;
        }
        let vals = f.tensor_f32(&t.name).unwrap();
        let bytes = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        w.tensor(&t.name, DType::F32, &t.shape, bytes).unwrap();
    }
    let split_names: Vec<String> = f
        .metadata()
        .iter()
        .filter_map(|(k, _)| k.strip_prefix("cautreo.split.").map(str::to_string))
        .collect();
    for name in split_names {
        let parts = load_mixed(f, &name).unwrap();
        let (mut rows, mut cols) = (0, 0);
        let mut vals = Vec::new();
        for (range, v) in &parts {
            cols = v.cols;
            rows = range.end;
            for r in 0..v.rows {
                let mut row = vec![0f32; v.cols];
                dequant_row(v.dtype, v.row(r), &mut row);
                vals.extend(row);
            }
        }
        let bytes = vals.iter().flat_map(|v: &f32| v.to_le_bytes()).collect();
        w.tensor(&name, DType::F32, &[rows, cols], bytes).unwrap();
    }
    w.to_bytes().unwrap()
}

fn rel_err(a: &[f32], b: &[f32]) -> f32 {
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

#[test]
fn split_model_loads_generates_and_matches_dequantised_twin() {
    let spec = SynthSpec::tiny("llama");
    let bytes = packed(&spec);
    let f = GgufFile::parse(bytes.clone()).unwrap();

    // genuinely mixed: more than one bit width among the sub-tensors
    let mut widths = std::collections::BTreeSet::new();
    for t in f.all_tensors().iter().filter(|t| t.name.contains(".qg.")) {
        if let cautreo_formats::gguf::GgmlType::Qg { bits, .. } = t.ggml_type {
            widths.insert(bits);
        }
    }
    assert!(widths.len() > 1, "{widths:?}");
    assert!(f.find("blk.0.ffn_up.weight").is_none());
    assert!(matches!(
        cautreo_formats::ModelSource::meta(&f, "cautreo.split.blk.0.ffn_up.weight"),
        Some(MetaValue::Array(_))
    ));

    let twin_bytes = dequantised_twin(&f);
    let twin = DecoderModel::load(GgufFile::parse(twin_bytes).unwrap()).unwrap();
    let m = DecoderModel::load(f).unwrap();

    let prompt = [3u32, 17, 5, 5, 40, 1, 22, 9, 30];
    let a = m.forward(&prompt, m.new_state().as_mut()).unwrap();
    let b = twin.forward(&prompt, twin.new_state().as_mut()).unwrap();
    assert!(a.iter().all(|v| v.is_finite()));
    let e = rel_err(&a, &b);
    // A1: the 8-bit sub-tensors are Q8_0, multiplied with int8 activations (~1e-2 rel err).
    let tol = if cautreo_kernels::q8_int8() { 5e-2 } else { 1e-4 };
    assert!(e <= tol, "rel err {e}");

    // all positions and incremental decoding agree too
    let all_a = m.forward_all(&prompt, m.new_state().as_mut()).unwrap();
    let all_b = twin
        .forward_all(&prompt, twin.new_state().as_mut())
        .unwrap();
    for (x, y) in all_a.iter().zip(&all_b) {
        assert!(rel_err(x, y) <= tol);
    }
}

#[test]
fn incomplete_split_is_a_load_error() {
    let spec = SynthSpec::tiny("llama");
    let f = GgufFile::parse(packed(&spec)).unwrap();
    // drop one sub-tensor: rebuild without `blk.0.ffn_up.weight.qg.0`
    let mut w = GgufWriter::new();
    for (k, v) in f.metadata() {
        w.meta(k, v.clone());
    }
    for t in f.all_tensors() {
        if t.name == "blk.0.ffn_up.weight.qg.0" {
            continue;
        }
        w.tensor(
            &t.name,
            t.ggml_type.dtype().unwrap(),
            &t.shape,
            f.tensor_raw(&t.name).unwrap().to_vec(),
        )
        .unwrap();
    }
    let g = GgufFile::parse(w.to_bytes().unwrap()).unwrap();
    let err = DecoderModel::load(g).err().expect("must fail");
    assert!(err.contains("blk.0.ffn_up.weight.qg.0"), "{err}");
}
