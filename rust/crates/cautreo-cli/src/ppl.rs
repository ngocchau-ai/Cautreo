//! `cautreo ppl`: perplexity of a model over a text file (plan/08_EVIDENCE.md: fixed token
//! count, fixed stride).
//!
//! The text is tokenised once; the first `--max-tokens` ids are cut into windows of `ctx`
//! tokens that start every `stride` tokens. Each window starts from a fresh state (no KV
//! carry-over). With `ctx == stride` the windows do not overlap and every window scores its
//! tokens 1..ctx (token 0 has no context, so it is only ever an input). With `stride < ctx`
//! each token is scored once, in the first window that holds it, with as much context as that
//! window gives it. `ppl = exp(mean NLL)`, NLL in nats via an f64 log-sum-exp.
use crate::parity::log_sum_exp;
use cautreo_formats::hf::HfDir;
use cautreo_formats::tokenizer::BpeTokenizer;
use cautreo_formats::{ModelSource, TensorInfo};
use cautreo_models::DecoderModel;
use cautreo_models::Model;
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq)]
pub struct PplStats {
    pub nll_sum: f64,
    pub tokens_scored: usize,
    pub windows: usize,
}

impl PplStats {
    pub fn mean_nll(&self) -> f64 {
        self.nll_sum / self.tokens_scored as f64
    }
    pub fn ppl(&self) -> f64 {
        self.mean_nll().exp()
    }
}

/// Perplexity statistics of `model` over `ids` (see the module docs for the windowing).
pub fn perplexity<S: ModelSource + Send + Sync>(
    model: &DecoderModel<S>,
    ids: &[u32],
    ctx: usize,
    stride: usize,
) -> Result<PplStats, String> {
    if ctx < 2 || stride == 0 || stride > ctx {
        return Err("ppl: need ctx >= 2 and 1 <= stride <= ctx".into());
    }
    let n = ids.len();
    if n < 2 {
        return Err("ppl: need at least 2 tokens".into());
    }
    let (mut nll_sum, mut scored, mut windows) = (0f64, 0usize, 0usize);
    // Experiment probe (05l E3): CAUTREO_PPL_DUMP=f writes, per scored position, the argmax and
    // the top-32 log-probs; CAUTREO_PPL_REF=f compares against such a file (top-1 agreement and
    // KL(ref || this) over the reference's top 32).
    let dump = std::env::var("CAUTREO_PPL_DUMP").ok();
    // CAUTREO_PPL_REF may list several files separated by commas; one probe line each.
    let refs: Vec<Vec<(u32, Vec<(u32, f32)>)>> = std::env::var("CAUTREO_PPL_REF").ok().into_iter().flat_map(|v| v.split(',').map(str::to_string).collect::<Vec<_>>()).map(|f| {
        let b = std::fs::read(&f).unwrap_or_default();
        b.chunks_exact(4 + 32 * 8)
            .map(|c| {
                let u = |o: usize| u32::from_le_bytes(c[o..o + 4].try_into().unwrap());
                (u(0), (0..32).map(|k| (u(4 + 8 * k), f32::from_bits(u(8 + 8 * k)))).collect())
            })
            .collect()
    }).collect();
    let refv = (!refs.is_empty()).then_some(());
    let mut dbuf: Vec<u8> = Vec::new();
    let (mut agree, mut kl, mut cmp) = (vec![0usize; refs.len()], vec![0f64; refs.len()], vec![0usize; refs.len()]);
    let (mut start, mut covered) = (0usize, 0usize);
    loop {
        let end = (start + ctx).min(n);
        // absolute positions scored by this window: [lo, end)
        let lo = covered.max(start + 1);
        if lo < end {
            let mut state = model.new_state();
            let mut err = None;
            model.forward_each(&ids[start..end], state.as_mut(), &mut |i, logits| {
                let p = start + i + 1; // logits at i predict the token at p
                if p < lo || p >= end {
                    return;
                }
                let Some(l) = logits.get(ids[p] as usize) else {
                    err = Some(format!("token {} outside vocab {}", ids[p], logits.len()));
                    return;
                };
                let lse = log_sum_exp(logits);
                nll_sum += lse - *l as f64;
                if dump.is_some() || refv.is_some() {
                    let am = logits.iter().enumerate().fold((0usize, f32::MIN), |a, (i, &v)| if v > a.1 { (i, v) } else { a }).0 as u32;
                    if dump.is_some() {
                        let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
                        idx.select_nth_unstable_by(31, |a, b| logits[*b as usize].total_cmp(&logits[*a as usize]));
                        dbuf.extend_from_slice(&am.to_le_bytes());
                        for &i in &idx[..32] {
                            dbuf.extend_from_slice(&i.to_le_bytes());
                            dbuf.extend_from_slice(&((logits[i as usize] as f64 - lse) as f32).to_bits().to_le_bytes());
                        }
                    }
                    for (k, rf) in refs.iter().enumerate() {
                        if let Some(r) = rf.get(scored) {
                            cmp[k] += 1;
                            agree[k] += (r.0 == am) as usize;
                            kl[k] += r.1.iter().map(|&(i, lp)| (lp as f64).exp() * (lp as f64 - (logits[i as usize] as f64 - lse))).sum::<f64>();
                        }
                    }
                }
                scored += 1;
            })?;
            if let Some(e) = err {
                return Err(e);
            }
            windows += 1;
            covered = end;
        }
        if end == n {
            break;
        }
        start += stride;
    }
    if scored == 0 {
        return Err("ppl: no token was scored".into());
    }
    if let Some(f) = dump {
        std::fs::write(&f, &dbuf).map_err(|e| format!("{f}: {e}"))?;
    }
    for k in 0..refs.len() {
        if cmp[k] > 0 {
            eprintln!("probe: compared {} positions, top1 agree {:.4}, KL {:.5}", cmp[k], agree[k] as f64 / cmp[k] as f64, kl[k] / cmp[k] as f64);
        }
    }
    Ok(PplStats {
        nll_sum,
        tokens_scored: scored,
        windows,
    })
}

/// Tokenises `text`; with a token budget only a generous prefix of the text is encoded first.
pub fn tokenize_budget(
    tok: &BpeTokenizer,
    text: &str,
    max_tokens: Option<usize>,
) -> Result<Vec<u32>, String> {
    let enc = |s: &str| tok.encode(s).map_err(|e| e.to_string());
    let Some(budget) = max_tokens else {
        return enc(text);
    };
    let mut cut = text.len().min(budget.saturating_mul(12));
    while !text.is_char_boundary(cut) {
        cut -= 1;
    }
    let mut ids = enc(&text[..cut])?;
    if ids.len() < budget && cut < text.len() {
        ids = enc(text)?;
    }
    ids.truncate(budget);
    Ok(ids)
}

/// True bits per weight over ALL tensors (`bytes * 8 / weights`) and a dtype label listing the
/// storage types by weight count, largest first.
pub fn weight_stats(tensors: &[TensorInfo]) -> (f64, String) {
    let (mut elems, mut bytes) = (0f64, 0f64);
    let mut by: BTreeMap<String, f64> = BTreeMap::new();
    for t in tensors {
        let n = t.shape.iter().product::<usize>() as f64;
        elems += n;
        bytes += t.len as f64;
        *by.entry(format!("{:?}", t.dtype)).or_default() += n;
    }
    let mut v: Vec<_> = by.into_iter().collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    let label = v
        .iter()
        .map(|(d, _)| d.as_str())
        .collect::<Vec<_>>()
        .join("+");
    let bpw = if elems > 0.0 {
        bytes * 8.0 / elems
    } else {
        0.0
    };
    (bpw, label)
}

/// Tokenizer from an HF directory (`--tokenizer`).
pub fn hf_tokenizer(dir: &str) -> Result<BpeTokenizer, String> {
    HfDir::open(dir)
        .map_err(|e| format!("{dir}: {e}"))?
        .tokenizer()
        .map_err(|e| format!("{dir}: {e}"))?
        .ok_or_else(|| format!("{dir}: no tokenizer.json"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cautreo_models::testutil::{SynthModel, SynthSpec};

    fn synth() -> DecoderModel<SynthModel> {
        DecoderModel::load(SynthModel::build(&SynthSpec::tiny("llama"))).unwrap()
    }

    const IDS: [u32; 12] = [3, 17, 5, 5, 40, 1, 22, 9, 30, 2, 8, 11];

    /// Mean NLL by hand: fresh forward_all per window, score tokens 1..len of each window.
    fn by_hand(m: &DecoderModel<SynthModel>, ctx: usize) -> (f64, usize) {
        let (mut sum, mut n) = (0f64, 0usize);
        for w in IDS.chunks(ctx) {
            if w.len() < 2 {
                continue;
            }
            let all = m.forward_all(w, m.new_state().as_mut()).unwrap();
            for j in 1..w.len() {
                let l = &all[j - 1];
                let lse = l.iter().map(|v| (*v as f64).exp()).sum::<f64>().ln();
                sum += lse - l[w[j] as usize] as f64;
                n += 1;
            }
        }
        (sum, n)
    }

    #[test]
    fn ppl_equals_exp_mean_nll_computed_by_hand() {
        let m = synth();
        for ctx in [5usize, 4, 12] {
            let (sum, n) = by_hand(&m, ctx);
            let s = perplexity(&m, &IDS, ctx, ctx).unwrap();
            assert_eq!(s.tokens_scored, n, "ctx {ctx}");
            assert!((s.mean_nll() - sum / n as f64).abs() < 1e-6, "ctx {ctx}");
            assert!((s.ppl() - (sum / n as f64).exp()).abs() < 1e-4 * s.ppl());
            assert!(s.ppl() > 1.0 && s.ppl().is_finite());
        }
    }

    #[test]
    fn ctx_12_with_one_window_scores_eleven_tokens() {
        let s = perplexity(&synth(), &IDS, 12, 12).unwrap();
        assert_eq!((s.tokens_scored, s.windows), (11, 1));
    }

    #[test]
    fn overlapping_windows_score_every_token_once() {
        let m = synth();
        let s = perplexity(&m, &IDS, 8, 4).unwrap();
        assert_eq!(s.tokens_scored, IDS.len() - 1);
        // the first window sees tokens 1..8 with full left context
        let all = m.forward_all(&IDS, m.new_state().as_mut()).unwrap();
        let first: f64 = (1..8)
            .map(|j| {
                let l = &all[j - 1];
                log_sum_exp(l) - l[IDS[j] as usize] as f64
            })
            .sum();
        assert!(s.nll_sum > first); // later windows add more tokens
    }

    #[test]
    fn bad_arguments_are_errors() {
        let m = synth();
        assert!(perplexity(&m, &IDS, 1, 1).is_err());
        assert!(perplexity(&m, &IDS, 4, 5).is_err());
        assert!(perplexity(&m, &IDS, 4, 0).is_err());
        assert!(perplexity(&m, &IDS[..1], 4, 4).is_err());
        assert!(perplexity(&m, &[3, 4000], 4, 4).is_err());
    }

    #[test]
    fn weight_stats_counts_all_tensors() {
        let m = SynthModel::build(&SynthSpec::tiny("llama"));
        let (bpw, label) = weight_stats(m.tensors());
        assert_eq!(bpw, 32.0);
        assert_eq!(label, "F32");
    }
}
