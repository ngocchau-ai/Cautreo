//! Token sampler: greedy, or temperature / top-k / top-p with a deterministic seeded PRNG.

#[derive(Clone, Debug, PartialEq)]
pub struct SamplerConfig {
    /// 0.0 means greedy (argmax, lowest index wins ties).
    pub temperature: f32,
    /// 0 disables top-k.
    pub top_k: usize,
    /// 1.0 (or more) disables top-p. Keeps the smallest prefix whose mass reaches `top_p`.
    pub top_p: f32,
    pub seed: u64,
}

impl SamplerConfig {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            seed: 0,
        }
    }
}

pub struct Sampler {
    cfg: SamplerConfig,
    state: u64,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig) -> Self {
        let state = cfg.seed;
        Self { cfg, state }
    }

    /// SplitMix64 step.
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1) with 53 bits.
    fn next_unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Picks a token id. Non-finite logits are never chosen; errors if none is finite.
    pub fn sample(&mut self, logits: &[f32]) -> Result<u32, String> {
        let mut cand: Vec<(usize, f32)> = logits
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, l)| l.is_finite())
            .collect();
        if cand.is_empty() {
            return Err("no finite logits to sample from".into());
        }
        // Descending by logit, ties by lower index (stable sort keeps index order).
        cand.sort_by(|a, b| b.1.total_cmp(&a.1));
        if self.cfg.temperature <= 0.0 {
            return Ok(cand[0].0 as u32);
        }
        if self.cfg.top_k > 0 && cand.len() > self.cfg.top_k {
            cand.truncate(self.cfg.top_k);
        }
        let t = self.cfg.temperature as f64;
        let max = cand[0].1 as f64;
        let mut probs: Vec<f64> = cand
            .iter()
            .map(|(_, l)| ((*l as f64 - max) / t).exp())
            .collect();
        let z: f64 = probs.iter().sum();
        probs.iter_mut().for_each(|p| *p /= z);
        if self.cfg.top_p < 1.0 {
            let mut cum = 0.0;
            let mut keep = probs.len();
            for (i, p) in probs.iter().enumerate() {
                cum += p;
                if cum >= self.cfg.top_p as f64 {
                    keep = i + 1;
                    break;
                }
            }
            probs.truncate(keep);
            cand.truncate(keep);
            let z: f64 = probs.iter().sum();
            probs.iter_mut().for_each(|p| *p /= z);
        }
        let r = self.next_unit();
        let mut cum = 0.0;
        for (p, (idx, _)) in probs.iter().zip(&cand) {
            cum += p;
            if r < cum {
                return Ok(*idx as u32);
            }
        }
        Ok(cand[cand.len() - 1].0 as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(t: f32, k: usize, p: f32, seed: u64) -> SamplerConfig {
        SamplerConfig {
            temperature: t,
            top_k: k,
            top_p: p,
            seed,
        }
    }

    const LOGITS: [f32; 6] = [0.5, 2.0, -1.0, 2.0, 1.0, 0.0];

    #[test]
    fn greedy_is_argmax_lowest_index_on_ties() {
        let mut s = Sampler::new(SamplerConfig::greedy());
        for _ in 0..5 {
            assert_eq!(s.sample(&LOGITS).unwrap(), 1);
        }
    }

    #[test]
    fn same_seed_same_sequence_different_seed_differs() {
        let run = |seed| {
            let mut s = Sampler::new(cfg(1.0, 0, 1.0, seed));
            (0..64)
                .map(|_| s.sample(&LOGITS).unwrap())
                .collect::<Vec<_>>()
        };
        assert_eq!(run(5), run(5));
        assert_ne!(run(5), run(6));
    }

    #[test]
    fn top_k_restricts_support() {
        let mut s = Sampler::new(cfg(5.0, 2, 1.0, 1));
        for _ in 0..300 {
            let t = s.sample(&LOGITS).unwrap();
            assert!(t == 1 || t == 3, "got {t}");
        }
    }

    #[test]
    fn top_p_restricts_support() {
        // Low temperature: token 1 and 3 hold ~all mass; top_p 0.5 keeps only the first.
        let mut s = Sampler::new(cfg(1.0, 0, 0.3, 9));
        for _ in 0..100 {
            assert_eq!(s.sample(&LOGITS).unwrap(), 1);
        }
        // top_p 1.0 allows others eventually
        let mut s = Sampler::new(cfg(3.0, 0, 1.0, 9));
        let seen: std::collections::HashSet<u32> =
            (0..500).map(|_| s.sample(&LOGITS).unwrap()).collect();
        assert!(seen.len() >= 4);
    }

    #[test]
    fn distribution_follows_softmax() {
        let logits = [0.0f32, (3.0f32).ln()]; // p = 0.25 / 0.75
        let mut s = Sampler::new(cfg(1.0, 0, 1.0, 123));
        let n = 20000;
        let ones = (0..n).filter(|_| s.sample(&logits).unwrap() == 1).count();
        let f = ones as f64 / n as f64;
        assert!((f - 0.75).abs() < 0.02, "freq {f}");
    }

    #[test]
    fn temperature_sharpens() {
        let count = |t| {
            let mut s = Sampler::new(cfg(t, 0, 1.0, 3));
            (0..2000)
                .filter(|_| s.sample(&LOGITS).unwrap() == 1)
                .count()
        };
        assert!(count(0.2) > count(2.0));
    }

    #[test]
    fn non_finite_logits_are_skipped() {
        let l = [f32::NAN, 1.0, f32::NEG_INFINITY, f32::INFINITY];
        let mut s = Sampler::new(cfg(1.0, 0, 1.0, 1));
        assert_eq!(s.sample(&l).unwrap(), 1);
        assert!(s.sample(&[f32::NAN, f32::NAN]).is_err());
    }
}
