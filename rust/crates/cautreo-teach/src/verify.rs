//! Replay verifier: sample positions of a trace and compare with local logits.
use crate::{TraceHeader, TraceStep};

#[derive(Clone, Debug, PartialEq)]
pub struct VerifyReport {
    /// Number of positions actually compared.
    pub positions: usize,
    /// Fraction of positions where the local argmax equals the teacher top-1.
    pub top1_agree: f32,
    /// Mean of |teacher top-k ∩ local top-k| / k over positions.
    pub topk_overlap_mean: f32,
    /// Max |local logprob - teacher logprob| over the teacher's top-k ids.
    pub max_abs_logprob_diff: f32,
}

struct XorShift(u64);
impl XorShift {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

/// Deterministic choice of `n` distinct positions out of `len` (partial Fisher-Yates), sorted.
fn sample_positions(len: usize, n: usize, seed: u64) -> Vec<usize> {
    let n = n.min(len);
    let s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    let mut rng = XorShift(if s == 0 { 1 } else { s });
    let mut idx: Vec<usize> = (0..len).collect();
    for i in 0..n {
        let j = i + (rng.next() % (len - i) as u64) as usize;
        idx.swap(i, j);
    }
    idx.truncate(n);
    idx.sort_unstable();
    idx
}

/// `logits(prefix)` returns the local logits for the token after `prefix`
/// (the trace tokens before the sampled step).
pub fn verify_sample(
    _header: &TraceHeader,
    steps: &[TraceStep],
    n: usize,
    seed: u64,
    mut logits: impl FnMut(&[u32]) -> Vec<f32>,
) -> VerifyReport {
    let pos = sample_positions(steps.len(), n, seed);
    let tokens: Vec<u32> = steps.iter().map(|s| s.token).collect();
    let (mut agree, mut overlap, mut maxd, mut used) = (0usize, 0.0f64, 0.0f32, 0usize);
    for &p in &pos {
        let step = &steps[p];
        if step.topk.is_empty() {
            continue;
        }
        let lg = logits(&tokens[..p]);
        used += 1;
        let m = lg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = m as f64 + lg.iter().map(|&x| ((x - m) as f64).exp()).sum::<f64>().ln();
        let mut order: Vec<u32> = (0..lg.len() as u32).collect();
        order.sort_by(|&a, &b| lg[b as usize].total_cmp(&lg[a as usize]).then(a.cmp(&b)));
        let k = step.topk.len();
        if order.first() == Some(&step.topk[0].0) {
            agree += 1;
        }
        let local_top = &order[..k.min(order.len())];
        let common = step
            .topk
            .iter()
            .filter(|(id, _)| local_top.contains(id))
            .count();
        overlap += common as f64 / k as f64;
        for &(id, lp) in &step.topk {
            let d = match lg.get(id as usize) {
                Some(&x) => ((x as f64 - lse) as f32 - lp).abs(),
                None => f32::INFINITY,
            };
            let d = if d.is_nan() { f32::INFINITY } else { d };
            if d > maxd {
                maxd = d;
            }
        }
    }
    if used == 0 {
        return VerifyReport {
            positions: 0,
            top1_agree: 0.0,
            topk_overlap_mean: 0.0,
            max_abs_logprob_diff: 0.0,
        };
    }
    VerifyReport {
        positions: used,
        top1_agree: agree as f32 / used as f32,
        topk_overlap_mean: (overlap / used as f64) as f32,
        max_abs_logprob_diff: maxd,
    }
}

/// A report passes only if it compared at least one position and meets both thresholds.
pub fn passes(report: &VerifyReport, min_top1: f32, min_overlap: f32) -> bool {
    report.positions > 0 && report.top1_agree >= min_top1 && report.topk_overlap_mean >= min_overlap
}

#[cfg(test)]
mod tests {
    use super::*;

    const V: usize = 16;

    fn fake_logits(prefix: &[u32]) -> Vec<f32> {
        let h = prefix
            .iter()
            .fold(17u32, |a, &t| a.wrapping_mul(31).wrapping_add(t));
        (0..V)
            .map(|i| {
                (((h.wrapping_add((i as u32).wrapping_mul(2654435761))) >> 8) % 1000) as f32 / 100.0
            })
            .collect()
    }

    fn header() -> TraceHeader {
        TraceHeader {
            format_version: 1,
            teacher_weights_sha256: "a".repeat(64),
            tokenizer_sha256: "b".repeat(64),
            teacher_dtype: "bf16".into(),
            top_k: 4,
            license: "MIT".into(),
        }
    }

    fn make_steps(n: usize, f: impl Fn(&[u32]) -> Vec<f32>) -> Vec<TraceStep> {
        let mut toks: Vec<u32> = Vec::new();
        let mut out = Vec::new();
        for i in 0..n {
            let lg = f(&toks);
            let m = lg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse = m + lg.iter().map(|x| (x - m).exp()).sum::<f32>().ln();
            let mut o: Vec<usize> = (0..lg.len()).collect();
            o.sort_by(|&a, &b| lg[b].total_cmp(&lg[a]).then(a.cmp(&b)));
            let topk = o[..4].iter().map(|&j| (j as u32, lg[j] - lse)).collect();
            let tok = (i * 5 % V) as u32;
            out.push(TraceStep { token: tok, topk });
            toks.push(tok);
        }
        out
    }

    #[test]
    fn exact_match_passes() {
        let steps = make_steps(50, fake_logits);
        let r = verify_sample(&header(), &steps, 20, 1, fake_logits);
        assert_eq!(r.positions, 20);
        assert_eq!(r.top1_agree, 1.0);
        assert_eq!(r.topk_overlap_mean, 1.0);
        assert!(r.max_abs_logprob_diff < 1e-4, "{r:?}");
        assert!(passes(&r, 0.99, 0.99));
    }

    #[test]
    fn perturbed_fails() {
        let steps = make_steps(50, fake_logits);
        let bad = |p: &[u32]| {
            let mut l = fake_logits(p);
            l.reverse();
            l
        };
        let r = verify_sample(&header(), &steps, 20, 1, bad);
        assert!(!passes(&r, 0.9, 0.9), "{r:?}");
        assert!(r.max_abs_logprob_diff > 0.1);
    }

    #[test]
    fn sampling_is_deterministic_and_distinct() {
        let a = sample_positions(100, 10, 42);
        assert_eq!(a, sample_positions(100, 10, 42));
        assert_ne!(a, sample_positions(100, 10, 43));
        let mut d = a.clone();
        d.dedup();
        assert_eq!(d.len(), 10);
        assert_eq!(sample_positions(5, 50, 0).len(), 5);
    }

    #[test]
    fn prefix_is_tokens_before_step() {
        let steps = make_steps(6, fake_logits);
        let mut seen = Vec::new();
        verify_sample(&header(), &steps, 6, 9, |p| {
            seen.push(p.len());
            fake_logits(p)
        });
        seen.sort_unstable();
        assert_eq!(seen, vec![0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn empty_trace_does_not_pass() {
        let r = verify_sample(&header(), &[], 5, 1, fake_logits);
        assert_eq!(r.positions, 0);
        assert!(!passes(&r, 0.0, 0.0));
    }

    #[test]
    fn out_of_range_id_is_infinite_diff() {
        let steps = vec![TraceStep {
            token: 1,
            topk: vec![(999, -0.1)],
        }];
        let r = verify_sample(&header(), &steps, 1, 1, fake_logits);
        assert!(r.max_abs_logprob_diff.is_infinite());
    }
}
