//! Records a teacher trace over a text file for an R1 round (W10-6).
//! The text is tokenised with the HF tokenizer, cut into non-overlapping documents of `--doc-tokens`
//! tokens with ids `wt-00000`, `wt-00001`, ... and the teacher (an HF dir or a GGUF, BF16/F16) is run on each.
//! Also writes the H id list (ids whose bucket is H under the committed split rule) to `--heldout-out`.
//! cargo run --release -p cautreo-learn --example record_text -- --model <hf_dir> --tokenizer <hf_dir> \
//!   --text-file wiki.raw --out t.ctrc --heldout-out H.txt --weights-sha <hex> --tokenizer-sha <hex> \
//!   [--top-k 32] [--doc-tokens 512] [--max-tokens 16384] [--license Apache-2.0] [--dtype bf16]
use cautreo_formats::hf::HfDir;
use cautreo_learn::split::{assign_default, HeldOut, Split};
use cautreo_models::DecoderModel;
use cautreo_teach::{record_trace, TraceHeader};
use std::collections::HashMap;

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut o: HashMap<&str, String> = HashMap::new();
    let mut it = args.iter();
    while let Some(k) = it.next() {
        let v = it.next().ok_or(format!("{k} needs a value"))?;
        o.insert(k.trim_start_matches("--"), v.clone());
    }
    let get = |k: &str| o.get(k).cloned().ok_or(format!("missing --{k}"));
    let num = |k: &str, d: usize| -> Result<usize, String> {
        o.get(k)
            .map_or(Ok(d), |s| s.parse().map_err(|e| format!("--{k}: {e}")))
    };
    let (top_k, doc_tokens, max_tokens) = (
        num("top-k", 32)?,
        num("doc-tokens", 512)?,
        num("max-tokens", 16384)?,
    );
    if doc_tokens < 2 {
        return Err("--doc-tokens must be >= 2".into());
    }

    let tok = HfDir::open(get("tokenizer")?)
        .map_err(|e| e.to_string())?
        .tokenizer()
        .map_err(|e| e.to_string())?
        .ok_or("no tokenizer.json")?;
    let text = std::fs::read_to_string(get("text-file")?).map_err(|e| e.to_string())?;
    let ids = tok.encode(&text).map_err(|e| e.to_string())?;
    let ids = &ids[..ids.len().min(max_tokens)];
    let docs: Vec<(String, Vec<u32>)> = ids
        .chunks(doc_tokens)
        .enumerate()
        .filter(|(_, c)| c.len() >= 2)
        .map(|(i, c)| (format!("wt-{i:05}"), c.to_vec()))
        .collect();
    let h: Vec<String> = docs
        .iter()
        .filter(|(id, _)| assign_default(id) == Split::H)
        .map(|(id, _)| id.clone())
        .collect();
    HeldOut::from_ids(h.iter().cloned())
        .write_file(std::path::Path::new(&get("heldout-out")?))
        .map_err(|e| e.to_string())?;
    println!("docs {} (H {}), tokens {}", docs.len(), h.len(), ids.len());

    let model = DecoderModel::load(HfDir::open(get("model")?).map_err(|e| e.to_string())?)?;
    let header = TraceHeader {
        format_version: 1,
        teacher_weights_sha256: get("weights-sha")?,
        tokenizer_sha256: get("tokenizer-sha")?,
        teacher_dtype: o.get("dtype").cloned().unwrap_or_else(|| "bf16".into()),
        top_k: 0,
        license: o
            .get("license")
            .cloned()
            .unwrap_or_else(|| "Apache-2.0".into()),
    };
    let top_k = u16::try_from(top_k).map_err(|e| e.to_string())?;
    let s = record_trace(
        &model,
        docs,
        top_k,
        &header,
        std::path::Path::new(&get("out")?),
    )
    .map_err(|e| e.to_string())?;
    println!("recorded {s:?}");
    Ok(())
}
