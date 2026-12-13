//! One R1 round from files: student GGUF + teacher trace (`<trace>` and `<trace>.docs`) + H id list.
//! cargo run --release -p cautreo-learn --example r1_round -- --student s.gguf --trace t.ctrc \
//!   --heldout bench/sets/heldout_H.txt --out bench/results/<date>_r1_round.json [--subset 4096]
use cautreo_formats::gguf::GgufFile;
use cautreo_learn::round::{r1_round, R1Config, ReportMeta};
use cautreo_learn::split::HeldOut;
use cautreo_models::DecoderModel;
use cautreo_teach::{doc_index_path, read_trace, DocIndex};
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
    let trace_path = std::path::PathBuf::from(get("trace")?);
    let (header, steps) = read_trace(&std::fs::read(&trace_path).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let idx = DocIndex::from_bytes(
        &std::fs::read(doc_index_path(&trace_path)).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    let student_path = get("student")?;
    let src = GgufFile::open(&student_path).map_err(|e| e.to_string())?;
    let student = DecoderModel::load(src)?;
    let heldout =
        HeldOut::read_file(std::path::Path::new(&get("heldout")?)).map_err(|e| e.to_string())?;
    let cfg = R1Config {
        k_vocab_subset: o.get("subset").map_or(4096, |s| s.parse().unwrap_or(4096)),
        ranks: vec![4, 8, 16, 32, 64],
        lambdas: vec![1e-2, 1e-1, 1.0, 10.0, 100.0],
    };
    let rep = r1_round(&student, &steps, &idx, &heldout, &cfg).map_err(|e| e.to_string())?;
    println!(
        "G = {:?}  M_before = {:.6}  M_after = {:.6}  rank {}  lambda {}  rolled_back {}",
        rep.gap_closure, rep.m_before, rep.m_after, rep.rank, rep.lambda, rep.rolled_back
    );
    if let Some(out) = o.get("out") {
        let meta = ReportMeta {
            name: "r1_round".into(),
            date: o.get("date").cloned().unwrap_or_default(),
            commit: o.get("commit").cloned().unwrap_or_default(),
            command: args.join(" "),
            model_id: student_path,
            weights_sha256: header.teacher_weights_sha256.clone(),
            dtype: o.get("dtype").cloned().unwrap_or_default(),
            true_bpw: o.get("bpw").and_then(|s| s.parse().ok()).unwrap_or(0.0),
            os: std::env::consts::OS.into(),
            cpu: std::env::consts::ARCH.into(),
            runner_kind: o.get("runner").cloned().unwrap_or_else(|| "cloud".into()),
        };
        std::fs::write(out, rep.to_json(&meta)).map_err(|e| e.to_string())?;
    }
    Ok(())
}
