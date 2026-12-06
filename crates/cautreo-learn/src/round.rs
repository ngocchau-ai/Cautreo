//! W10-3 integration: one R1 learning round on top of a teacher trace (WS7) and a student model.
//! Design: docs/specs/LEARN_R1.md. Only split L reaches the statistics (every document goes through
//! `GuardedLearner`), (rank, lambda) are chosen on V, and H is evaluated exactly once for the report.
//!
//! Metric M (report): mean over positions of KL(q_T || q_S), where q_T is the teacher's top-k
//! logprobs renormalised over those k ids and q_S is the softmax of the (corrected) student logits at
//! the same k ids. M_teacher = 0 by definition, so gap closure is `(M_before - M_after) / M_before`.
//! Target: for position t with teacher top-k ids I_t and student logits s, `d_i = lp_T(i) - s_i` for
//! i in I_t and `d_i = lp_T(floor) - s_i` for subset ids outside I_t (floor = the k-th teacher
//! logprob, an upper bound of the unseen value); `y_i = d_i - mean_{i in S} d_i` (centred, because a
//! shift common to all ids does not change the softmax).

use crate::r1::{gap_closure, ridge_solve, Corrector};
use crate::split::{assert_no_heldout, assign_default, GuardedLearner, HeldOut, Split};
use crate::LearnError;
use cautreo_formats::ModelSource;
use cautreo_models::{DecoderModel, Model};
use cautreo_teach::{DocIndex, TraceStep};
use std::collections::HashMap;

/// Round configuration.
#[derive(Clone, Debug)]
pub struct R1Config {
    /// Cap on the size of the vocab subset S.
    pub k_vocab_subset: usize,
    /// Candidate ranks (clamped to `min(d, m)`).
    pub ranks: Vec<usize>,
    /// Candidate ridge strengths.
    pub lambdas: Vec<f64>,
}

/// Result of a round. `corrector` is `None` when the round was rolled back (no gain on V).
#[derive(Clone, Debug)]
pub struct R1Report {
    pub subset: Vec<u32>,
    pub corrector: Option<Corrector>,
    pub rank: usize,
    pub lambda: f64,
    pub rolled_back: bool,
    pub docs_l: usize,
    pub docs_v: usize,
    pub docs_h: usize,
    /// Documents that were neither in H nor assigned to L/V (not used at all).
    pub docs_skipped: usize,
    pub positions_l: u64,
    pub positions_v: usize,
    pub positions_h: usize,
    pub m_v_before: f64,
    pub m_v_after: f64,
    pub m_before: f64,
    pub m_after: f64,
    /// Reference value of the metric for the teacher itself.
    pub m_teacher: f64,
    pub gap_closure: Option<f64>,
}

/// Metadata for the bench JSON.
#[derive(Clone, Debug)]
pub struct ReportMeta {
    pub name: String,
    pub date: String,
    pub commit: String,
    pub command: String,
    pub model_id: String,
    pub weights_sha256: String,
    pub dtype: String,
    pub true_bpw: f64,
    pub os: String,
    pub cpu: String,
    pub runner_kind: String,
}

fn num(v: f64) -> String {
    if v.is_finite() {
        format!("{v:e}")
    } else {
        "null".into()
    }
}

fn esc(s: &str) -> String {
    let mut o = String::new();
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o
}

impl R1Report {
    /// Bench-schema JSON (bench/schema.json), label MEASURED.
    pub fn to_json(&self, m: &ReportMeta) -> String {
        let g = self.gap_closure.map_or("null".to_string(), num);
        format!(
            "{{\"schema\":1,\"name\":\"{}\",\"date\":\"{}\",\"commit\":\"{}\",\n \
             \"runner\":{{\"kind\":\"{}\",\"os\":\"{}\",\"cpu\":\"{}\"}},\n \
             \"model\":{{\"id\":\"{}\",\"weights_sha256\":\"{}\",\"dtype\":\"{}\",\"true_bpw\":{}}},\n \
             \"metrics\":{{\"metric\":\"mean KL(teacher top-k renormalised || student) on split H\",\
             \"gap_closure\":{g},\"m_before\":{},\"m_after\":{},\"m_teacher\":{},\
             \"m_v_before\":{},\"m_v_after\":{},\"rank\":{},\"lambda\":{},\"rolled_back\":{},\
             \"subset_size\":{},\"docs_l\":{},\"docs_v\":{},\"docs_h\":{},\"docs_skipped\":{},\
             \"positions_l\":{},\"positions_v\":{},\"positions_h\":{}}},\n \
             \"command\":\"{}\",\"label\":\"MEASURED\"}}\n",
            esc(&m.name),
            esc(&m.date),
            esc(&m.commit),
            esc(&m.runner_kind),
            esc(&m.os),
            esc(&m.cpu),
            esc(&m.model_id),
            esc(&m.weights_sha256),
            esc(&m.dtype),
            num(m.true_bpw),
            num(self.m_before),
            num(self.m_after),
            num(self.m_teacher),
            num(self.m_v_before),
            num(self.m_v_after),
            self.rank,
            num(self.lambda),
            self.rolled_back,
            self.subset.len(),
            self.docs_l,
            self.docs_v,
            self.docs_h,
            self.docs_skipped,
            self.positions_l,
            self.positions_v,
            self.positions_h,
            esc(&m.command),
        )
    }
}

/// A scored position kept for V / H evaluation.
struct Pos {
    h: Vec<f32>,
    /// Student logits at the teacher top-k ids of this step.
    s_topk: Vec<f32>,
    step: usize,
}

/// Mean KL(q_T || q_S) over `pos`; `corr` shifts the student logits on S.
fn mean_kl(
    pos: &[Pos],
    steps: &[TraceStep],
    sidx: &HashMap<u32, usize>,
    m: usize,
    corr: Option<&Corrector>,
) -> f64 {
    if pos.is_empty() {
        return 0.0;
    }
    let mut buf = vec![0.0f32; m];
    let mut tot = 0.0;
    for p in pos {
        let step = &steps[p.step];
        buf.iter_mut().for_each(|b| *b = 0.0);
        if let Some(c) = corr {
            c.apply(&p.h, &mut buf);
        }
        let s: Vec<f64> = step
            .topk
            .iter()
            .zip(&p.s_topk)
            .map(|(&(id, _), &l)| f64::from(l) + sidx.get(&id).map_or(0.0, |&j| f64::from(buf[j])))
            .collect();
        tot += kl_topk(&step.topk, &s);
    }
    tot / pos.len() as f64
}

/// KL(softmax(teacher lps) || softmax(student logits)) over the same ids.
fn kl_topk(topk: &[(u32, f32)], s: &[f64]) -> f64 {
    let lse = |v: &[f64]| {
        let m = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        m + v.iter().map(|x| (x - m).exp()).sum::<f64>().ln()
    };
    let t: Vec<f64> = topk.iter().map(|&(_, lp)| f64::from(lp)).collect();
    let (lt, ls) = (lse(&t), lse(s));
    t.iter()
        .zip(s)
        .map(|(a, b)| {
            let qt = (a - lt).exp();
            qt * ((a - lt) - (b - ls))
        })
        .sum()
}

/// Runs one R1 round. `index` must be the validated sidecar of the trace `steps`.
/// Documents in `heldout` form H, the others are split L / V by `assign_default`.
pub fn r1_round<S>(
    student: &DecoderModel<S>,
    steps: &[TraceStep],
    index: &DocIndex,
    heldout: &HeldOut,
    cfg: &R1Config,
) -> Result<R1Report, LearnError>
where
    S: ModelSource + Send + Sync,
{
    let fmt = |s: String| LearnError::Format(s);
    index
        .validate(steps.len() as u64, index.trace_crc)
        .map_err(|e| fmt(format!("doc index: {e}")))?;
    let docs = index
        .documents(steps)
        .map_err(|e| fmt(format!("doc index: {e}")))?;
    let d = student.config().d_model;
    let vocab = student.config().vocab;

    // Partition documents.
    let (mut l_docs, mut v_docs, mut h_docs, mut skipped) = (vec![], vec![], vec![], 0usize);
    for (i, e) in index.entries.iter().enumerate() {
        if heldout.contains(&e.doc_id) {
            h_docs.push(i);
        } else {
            match assign_default(&e.doc_id) {
                Split::L => l_docs.push(i),
                Split::V => v_docs.push(i),
                Split::H => skipped += 1,
            }
        }
    }
    assert_no_heldout(
        l_docs.iter().map(|&i| index.entries[i].doc_id.as_str()),
        heldout,
    )?;
    assert_no_heldout(
        v_docs.iter().map(|&i| index.entries[i].doc_id.as_str()),
        heldout,
    )?;
    if l_docs.is_empty() || v_docs.is_empty() || h_docs.is_empty() {
        return Err(fmt(
            "need at least one document in each of L, V and H".into()
        ));
    }

    // Subset S: ids ranked by teacher probability mass over L, capped.
    let mut mass: HashMap<u32, f64> = HashMap::new();
    for &i in &l_docs {
        let e = &index.entries[i];
        for s in &steps[e.start_step as usize..(e.start_step + e.len) as usize] {
            for &(id, lp) in &s.topk {
                if id as usize >= vocab {
                    return Err(fmt(format!(
                        "teacher id {id} outside student vocab {vocab}"
                    )));
                }
                *mass.entry(id).or_insert(0.0) += f64::from(lp).exp();
            }
        }
    }
    let mut ranked: Vec<(u32, f64)> = mass.into_iter().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    ranked.truncate(cfg.k_vocab_subset.max(1));
    let mut subset: Vec<u32> = ranked.into_iter().map(|x| x.0).collect();
    subset.sort_unstable();
    let m = subset.len();
    let sidx: HashMap<u32, usize> = subset.iter().enumerate().map(|(j, &id)| (id, j)).collect();

    // Student pass per document.
    let forward = |tokens: &[u32]| {
        let mut st = student.new_state();
        student
            .forward_all_with_hidden(tokens, st.as_mut())
            .map_err(fmt)
    };
    let mut learner = GuardedLearner::new(d, m, heldout.clone());
    let mut positions_l = 0u64;
    for &i in &l_docs {
        let e = &index.entries[i];
        let (logits, hidden) = forward(&docs[i].1)?;
        let (mut x, mut y) = (Vec::new(), Vec::new());
        for p in 1..docs[i].1.len() {
            let step = &steps[e.start_step as usize + p - 1];
            x.extend_from_slice(&hidden[p - 1]);
            y.extend(target_row(step, &logits[p - 1], &subset, &sidx));
        }
        positions_l += (docs[i].1.len() - 1) as u64;
        learner.observe(&e.doc_id, &x, &y)?;
    }
    let collect = |idx: &[usize]| -> Result<Vec<Pos>, LearnError> {
        let mut out = Vec::new();
        for &i in idx {
            let e = &index.entries[i];
            let (logits, hidden) = forward(&docs[i].1)?;
            for p in 1..docs[i].1.len() {
                let si = e.start_step as usize + p - 1;
                let lg = &logits[p - 1];
                out.push(Pos {
                    h: hidden[p - 1].clone(),
                    s_topk: steps[si]
                        .topk
                        .iter()
                        .map(|&(id, _)| lg[id as usize])
                        .collect(),
                    step: si,
                });
            }
        }
        Ok(out)
    };
    let pos_v = collect(&v_docs)?;
    let stats = learner.stats();

    // Select (rank, lambda) on V by the report metric.
    let m_v_before = mean_kl(&pos_v, steps, &sidx, m, None);
    let rank_cap = d.min(m);
    let mut best: Option<(f64, Corrector, usize, f64)> = None;
    for &lam in &cfg.lambdas {
        let Ok(w) = ridge_solve(stats, lam) else {
            continue;
        };
        for &r in &cfg.ranks {
            let r = r.clamp(1, rank_cap);
            let c = Corrector::from_dense(&w, d, m, r)?;
            let e = mean_kl(&pos_v, steps, &sidx, m, Some(&c));
            if e.is_finite() && best.as_ref().is_none_or(|b| e < b.0) {
                best = Some((e, c, r, lam));
            }
        }
    }
    let (corrector, rank, lambda, m_v_after) = match best {
        Some((e, c, r, lam)) if e < m_v_before => (Some(c), r, lam, e),
        Some((_, _, r, lam)) => (None, r, lam, m_v_before),
        None => return Err(LearnError::NotPositiveDefinite),
    };

    // H: evaluated once, for the report.
    let pos_h = collect(&h_docs)?;
    let m_before = mean_kl(&pos_h, steps, &sidx, m, None);
    let m_after = mean_kl(&pos_h, steps, &sidx, m, corrector.as_ref());
    let m_teacher = 0.0;
    Ok(R1Report {
        subset,
        rolled_back: corrector.is_none(),
        corrector,
        rank,
        lambda,
        docs_l: l_docs.len(),
        docs_v: v_docs.len(),
        docs_h: h_docs.len(),
        docs_skipped: skipped,
        positions_l,
        positions_v: pos_v.len(),
        positions_h: pos_h.len(),
        m_v_before,
        m_v_after,
        m_before,
        m_after,
        m_teacher,
        gap_closure: gap_closure(m_before, m_after, m_teacher),
    })
}

/// Target row `y` (length m) for one position, see the module doc.
fn target_row(
    step: &TraceStep,
    logits: &[f32],
    subset: &[u32],
    sidx: &HashMap<u32, usize>,
) -> Vec<f32> {
    let floor = step.topk.last().map_or(0.0, |x| x.1);
    let mut d: Vec<f64> = subset
        .iter()
        .map(|&id| f64::from(floor) - f64::from(logits[id as usize]))
        .collect();
    for &(id, lp) in &step.topk {
        if let Some(&j) = sidx.get(&id) {
            d[j] = f64::from(lp) - f64::from(logits[id as usize]);
        }
    }
    let mean = d.iter().sum::<f64>() / d.len() as f64;
    d.iter().map(|v| (v - mean) as f32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;
    use cautreo_formats::{MetaValue, TensorInfo};
    use cautreo_models::testutil::{SynthModel, SynthSpec};
    use cautreo_teach::{doc_index_path, read_trace, record_trace, TraceHeader};

    /// Same weights as `inner` except the lm head, replaced by `head` (f32 bytes).
    struct HeadSwap {
        inner: SynthModel,
        head: Vec<u8>,
    }

    impl ModelSource for HeadSwap {
        fn tensors(&self) -> &[TensorInfo] {
            self.inner.tensors()
        }
        fn meta(&self, key: &str) -> Option<&MetaValue> {
            self.inner.meta(key)
        }
        fn tensor_bytes(&self, info: &TensorInfo) -> std::io::Result<&[u8]> {
            if info.name == "output.weight" {
                Ok(&self.head)
            } else {
                self.inner.tensor_bytes(info)
            }
        }
        fn weights_sha256(&self) -> &str {
            "student"
        }
    }

    fn spec() -> SynthSpec {
        let mut s = SynthSpec::tiny("llama");
        s.tie_embeddings = false;
        s.max_ctx = 64;
        s
    }

    /// Student = teacher with `W' = W + scale * sum_r a_r b_r^T` (rank `err_rank`).
    fn student(err_rank: usize, scale: f32) -> DecoderModel<HeadSwap> {
        let base = SynthModel::build(&spec());
        let w = base.tensor_f32("output.weight");
        let (v, d) = (spec().vocab, spec().d_model);
        let mut rng = Rng::new(99);
        let mut w2 = w.clone();
        for _ in 0..err_rank {
            let a: Vec<f64> = (0..v).map(|_| rng.gauss()).collect();
            let b: Vec<f64> = (0..d).map(|_| rng.gauss()).collect();
            for j in 0..v {
                for i in 0..d {
                    w2[j * d + i] += scale * (a[j] * b[i]) as f32;
                }
            }
        }
        let head = w2.iter().flat_map(|x| x.to_le_bytes()).collect();
        DecoderModel::load(HeadSwap { inner: base, head }).unwrap()
    }

    fn header() -> TraceHeader {
        TraceHeader {
            format_version: 1,
            teacher_weights_sha256: "a".repeat(64),
            tokenizer_sha256: "b".repeat(64),
            teacher_dtype: "f32".into(),
            top_k: 0,
            license: "MIT".into(),
        }
    }

    fn corpus(n: usize, len: usize) -> Vec<(String, Vec<u32>)> {
        let mut rng = Rng::new(5);
        (0..n)
            .map(|i| {
                let t = (0..len)
                    .map(|_| (rng.next_u64() % spec().vocab as u64) as u32)
                    .collect();
                (format!("doc-{i:05}"), t)
            })
            .collect()
    }

    fn record(docs: &[(String, Vec<u32>)], tag: &str) -> (Vec<TraceStep>, DocIndex) {
        let teacher = DecoderModel::load(SynthModel::build(&spec())).unwrap();
        let p = std::env::temp_dir().join(format!("cautreo-r1-{}-{tag}", std::process::id()));
        record_trace(&teacher, docs.to_vec(), 8, &header(), &p).unwrap();
        let (_, steps) = read_trace(&std::fs::read(&p).unwrap()).unwrap();
        let idx = DocIndex::from_bytes(&std::fs::read(doc_index_path(&p)).unwrap()).unwrap();
        let _ = std::fs::remove_file(&p);
        let _ = std::fs::remove_file(doc_index_path(&p));
        (steps, idx)
    }

    fn cfg() -> R1Config {
        R1Config {
            k_vocab_subset: 48,
            ranks: vec![1, 2, 4],
            lambdas: vec![1e-3, 1e-1, 10.0],
        }
    }

    #[test]
    fn synthetic_end_to_end_closes_the_gap_on_heldout() {
        let docs = corpus(160, 24);
        let (steps, idx) = record(&docs, "e2e");
        let heldout = HeldOut::from_corpus(docs.iter().map(|d| d.0.as_str()));
        let st = student(2, 0.6);
        let rep = r1_round(&st, &steps, &idx, &heldout, &cfg()).unwrap();
        eprintln!(
            "G={:?} before={} after={} rank={} lambda={} S={} L/V/H={}/{}/{} pos={}/{}/{}",
            rep.gap_closure,
            rep.m_before,
            rep.m_after,
            rep.rank,
            rep.lambda,
            rep.subset.len(),
            rep.docs_l,
            rep.docs_v,
            rep.docs_h,
            rep.positions_l,
            rep.positions_v,
            rep.positions_h
        );
        assert!(!rep.rolled_back);
        assert!(rep.m_before > 1e-3, "student must be measurably worse");
        let g = rep.gap_closure.unwrap();
        assert!(g > 0.5, "gap closure on H too low: {g}");
        assert_eq!(rep.m_teacher, 0.0);
        let json = rep.to_json(&ReportMeta {
            name: "r1_round_synthetic".into(),
            date: "2026-12-06".into(),
            commit: "test".into(),
            command: "cargo test".into(),
            model_id: "synthetic".into(),
            weights_sha256: String::new(),
            dtype: "f32".into(),
            true_bpw: 32.0,
            os: "test".into(),
            cpu: "test".into(),
            runner_kind: "local-dev".into(),
        });
        assert!(json.contains("\"gap_closure\":") && json.contains("\"label\":\"MEASURED\""));
    }

    #[test]
    fn heldout_documents_never_reach_the_learner() {
        let docs = corpus(120, 16);
        let (steps, idx) = record(&docs, "guard");
        let heldout = HeldOut::from_corpus(docs.iter().map(|d| d.0.as_str()));
        let st = student(2, 0.6);
        let base = r1_round(&st, &steps, &idx, &heldout, &cfg()).unwrap();

        // Statistics saw exactly the L positions and nothing from H.
        let l_pos: u64 = idx
            .entries
            .iter()
            .filter(|e| !heldout.contains(&e.doc_id) && assign_default(&e.doc_id) == Split::L)
            .map(|e| e.len)
            .sum();
        assert_eq!(base.positions_l, l_pos);

        // Corrupt the teacher values of every H document: the fit must not change at all.
        let mut steps2 = steps.clone();
        for e in &idx.entries {
            if heldout.contains(&e.doc_id) {
                for s in &mut steps2[e.start_step as usize..(e.start_step + e.len) as usize] {
                    s.topk.reverse();
                    for (k, x) in s.topk.iter_mut().enumerate() {
                        x.1 = -(k as f32);
                    }
                    s.topk.sort_by(|a, b| b.1.total_cmp(&a.1));
                }
            }
        }
        let alt = r1_round(&st, &steps2, &idx, &heldout, &cfg()).unwrap();
        assert_eq!(base.corrector, alt.corrector);
        assert_eq!(base.subset, alt.subset);
        assert_eq!((base.rank, base.lambda), (alt.rank, alt.lambda));
        assert_eq!(base.m_v_after, alt.m_v_after);
        assert_ne!(base.m_before, alt.m_before, "H metric must see the H data");

        // The guard itself refuses an H document.
        let any_h = idx
            .entries
            .iter()
            .find(|e| heldout.contains(&e.doc_id))
            .unwrap();
        let mut gl = GuardedLearner::new(2, 2, heldout.clone());
        assert!(matches!(
            gl.observe(&any_h.doc_id, &[0.0, 0.0], &[0.0, 0.0]),
            Err(LearnError::HeldOutLeak(_))
        ));
        assert_eq!(gl.stats().n(), 0);
    }

    #[test]
    fn identical_student_rolls_back() {
        let docs = corpus(120, 16);
        let (steps, idx) = record(&docs, "same");
        let heldout = HeldOut::from_corpus(docs.iter().map(|d| d.0.as_str()));
        let st = student(0, 0.0);
        let rep = r1_round(&st, &steps, &idx, &heldout, &cfg()).unwrap();
        assert!(rep.rolled_back && rep.corrector.is_none());
        assert!(rep.m_before < 1e-6);
        assert_eq!(rep.m_before, rep.m_after);
    }
}
