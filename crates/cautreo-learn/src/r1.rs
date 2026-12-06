//! W10-3 (pure part): R1 closed-form low-rank logit corrector. Design in docs/specs/LEARN_R1.md.
#![allow(clippy::needless_range_loop)]

use crate::linalg::{cholesky, cholesky_solve, jacobi_eigen, matmul};
use crate::stats::Stats;
use crate::LearnError;

/// Full ridge solution W = (X^T X + lambda I)^-1 X^T Y, `d x m` row-major.
pub fn ridge_solve(stats: &Stats, lambda: f64) -> Result<Vec<f64>, LearnError> {
    let d = stats.d();
    let mut a = stats.xtx().to_vec();
    for i in 0..d {
        a[i * d + i] += lambda;
    }
    cholesky(&mut a, d)?;
    let mut w = stats.xty().to_vec();
    cholesky_solve(&a, d, &mut w, stats.m());
    Ok(w)
}

/// Rank-r factorisation W_r = A B with A `d x r`, B `r x m`.
#[derive(Clone, Debug, PartialEq)]
pub struct Corrector {
    d: usize,
    m: usize,
    r: usize,
    a: Vec<f64>,
    b: Vec<f64>,
}

impl Corrector {
    /// Truncates `w` (`d x m`) to rank `r` by projecting on the top-r eigenvectors V of W^T W
    /// (Jacobi): W_r = W V V^T. This is the best rank-r approximation in Frobenius norm.
    pub fn from_dense(w: &[f64], d: usize, m: usize, r: usize) -> Result<Self, LearnError> {
        if w.len() != d * m {
            return Err(LearnError::Shape("w len != d*m".into()));
        }
        let r = r.min(m).min(d);
        let mut wtw = vec![0.0; m * m];
        for i in 0..m {
            for j in 0..m {
                wtw[i * m + j] = (0..d).map(|k| w[k * m + i] * w[k * m + j]).sum();
            }
        }
        let (_, vecs) = jacobi_eigen(&wtw, m);
        let mut v = vec![0.0; m * r]; // m x r
        for i in 0..m {
            for k in 0..r {
                v[i * r + k] = vecs[i * m + k];
            }
        }
        let a = matmul(w, &v, d, m, r);
        let mut b = vec![0.0; r * m];
        for k in 0..r {
            for j in 0..m {
                b[k * m + j] = v[j * r + k];
            }
        }
        Ok(Corrector { d, m, r, a, b })
    }

    /// Ridge fit from statistics, then truncation.
    pub fn fit(stats: &Stats, lambda: f64, rank: usize) -> Result<Self, LearnError> {
        let w = ridge_solve(stats, lambda)?;
        Self::from_dense(&w, stats.d(), stats.m(), rank)
    }

    pub fn rank(&self) -> usize {
        self.r
    }

    /// logits' = logits + h W_r, in place on the subset logits (length m).
    pub fn apply(&self, h: &[f32], logits: &mut [f32]) {
        assert_eq!(h.len(), self.d);
        assert_eq!(logits.len(), self.m);
        let mut z = vec![0.0f64; self.r];
        for (i, &hi) in h.iter().enumerate() {
            let hi = f64::from(hi);
            for (k, zk) in z.iter_mut().enumerate() {
                *zk += hi * self.a[i * self.r + k];
            }
        }
        for (k, zk) in z.iter().enumerate() {
            for (j, l) in logits.iter_mut().enumerate() {
                *l += (zk * self.b[k * self.m + j]) as f32;
            }
        }
    }

    /// Mean squared error (per target cell) of `y - h W_r` over n samples.
    pub fn mse(&self, x: &[f32], y: &[f32]) -> f64 {
        let n = x.len() / self.d;
        let mut tot = 0.0;
        let mut buf = vec![0.0f32; self.m];
        for (xr, yr) in x.chunks_exact(self.d).zip(y.chunks_exact(self.m)) {
            buf.iter_mut().for_each(|b| *b = 0.0);
            self.apply(xr, &mut buf);
            tot += buf
                .iter()
                .zip(yr)
                .map(|(p, t)| f64::from(*t - *p).powi(2))
                .sum::<f64>();
        }
        tot / (n * self.m) as f64
    }
}

/// Picks lambda from `grid` (and a fixed rank) by MSE on split V samples. Returns (lambda, mse).
pub fn select_lambda(
    stats: &Stats,
    xv: &[f32],
    yv: &[f32],
    grid: &[f64],
    rank: usize,
) -> Result<(f64, f64), LearnError> {
    let mut best: Option<(f64, f64)> = None;
    for &lam in grid {
        let Ok(c) = Corrector::fit(stats, lam, rank) else {
            continue; // lambda too small for this data: not positive definite
        };
        let e = c.mse(xv, yv);
        let better = match best {
            None => true,
            Some((_, be)) => e < be,
        };
        if e.is_finite() && better {
            best = Some((lam, e));
        }
    }
    best.ok_or(LearnError::NotPositiveDefinite)
}

/// Gap closure G = (M_before - M_after) / (M_before - M_teacher). `None` for NaN or a zero
/// (or non-finite) denominator.
pub fn gap_closure(m_before: f64, m_after: f64, m_teacher: f64) -> Option<f64> {
    let den = m_before - m_teacher;
    let g = (m_before - m_after) / den;
    if den == 0.0 || !g.is_finite() {
        None
    } else {
        Some(g)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    const D: usize = 16;
    const M: usize = 12;

    /// Teacher logits are arbitrary; student = teacher - h*E (rank 2) + noise,
    /// so target y = teacher - student = h*E + noise.
    struct Synth {
        e: Vec<f64>,
        rng: Rng,
        noise: f64,
    }

    impl Synth {
        fn new(rank: usize, noise: f64, seed: u64) -> Self {
            let mut rng = Rng::new(seed);
            let u: Vec<f64> = (0..D * rank).map(|_| rng.gauss()).collect();
            let v: Vec<f64> = (0..rank * M).map(|_| rng.gauss()).collect();
            Synth {
                e: matmul(&u, &v, D, rank, M),
                rng,
                noise,
            }
        }
        /// Returns (h, teacher_minus_student).
        fn sample(&mut self, n: usize) -> (Vec<f32>, Vec<f32>) {
            let h: Vec<f32> = (0..n * D).map(|_| self.rng.gauss() as f32).collect();
            let mut y = vec![0.0f32; n * M];
            for s in 0..n {
                for j in 0..M {
                    let mut v: f64 = (0..D)
                        .map(|i| f64::from(h[s * D + i]) * self.e[i * M + j])
                        .sum();
                    v += self.noise * self.rng.gauss();
                    y[s * M + j] = v as f32;
                }
            }
            (h, y)
        }
    }

    /// M = mean squared logit error to teacher on the subset (teacher itself has M = 0).
    fn metric(c: Option<&Corrector>, h: &[f32], y: &[f32]) -> f64 {
        match c {
            None => y.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / y.len() as f64,
            Some(c) => c.mse(h, y),
        }
    }

    fn stats_of(h: &[f32], y: &[f32]) -> Stats {
        let mut s = Stats::new(D, M);
        s.add_batch(h, y).unwrap();
        s
    }

    #[test]
    fn r1_recovers_low_rank_error_on_heldout() {
        let mut syn = Synth::new(2, 0.05, 21);
        let (hl, yl) = syn.sample(4000);
        let (hv, yv) = syn.sample(1000);
        let (hh, yh) = syn.sample(1000);
        let stats = stats_of(&hl, &yl);

        let grid = [1e-6, 1e-3, 1.0, 100.0, 1e4];
        let (lam, _) = select_lambda(&stats, &hv, &yv, &grid, 2).unwrap();
        let c = Corrector::fit(&stats, lam, 2).unwrap();

        let before = metric(None, &hh, &yh);
        let after = metric(Some(&c), &hh, &yh);
        let g = gap_closure(before, after, 0.0).unwrap();
        println!("synthetic R1 rank2 lambda={lam} G={g:.6}");
        assert!(g > 0.99, "G={g}");
    }

    #[test]
    fn rank_truncation_matters_and_full_rank_not_worse() {
        let mut syn = Synth::new(2, 0.05, 5);
        let (hl, yl) = syn.sample(4000);
        let (hh, yh) = syn.sample(1000);
        let stats = stats_of(&hl, &yl);
        let before = metric(None, &hh, &yh);
        let g = |r| {
            let c = Corrector::fit(&stats, 1e-3, r).unwrap();
            gap_closure(before, metric(Some(&c), &hh, &yh), 0.0).unwrap()
        };
        let (g1, g2, gfull) = (g(1), g(2), g(M));
        println!("synthetic R1 G rank1={g1:.4} rank2={g2:.6} full={gfull:.6}");
        assert!(g1 < g2 - 0.05, "{g1} {g2}");
        assert!(g2 > 0.99 && gfull > 0.99);
    }

    #[test]
    fn corrector_apply_matches_dense_product() {
        let mut syn = Synth::new(3, 0.0, 9);
        let (h, y) = syn.sample(500);
        let stats = stats_of(&h, &y);
        let w = ridge_solve(&stats, 1e-9).unwrap();
        let c = Corrector::from_dense(&w, D, M, M).unwrap();
        let mut out = vec![0.5f32; M];
        c.apply(&h[..D], &mut out);
        for j in 0..M {
            let dense: f64 = (0..D).map(|i| f64::from(h[i]) * w[i * M + j]).sum();
            assert!((f64::from(out[j]) - 0.5 - dense).abs() < 1e-4);
        }
    }

    #[test]
    fn pure_noise_does_not_claim_gain_on_heldout() {
        // No structure: target independent of h. Strong lambda must keep G near 0 (not large).
        let mut syn = Synth::new(1, 0.0, 3);
        syn.e = vec![0.0; D * M];
        syn.noise = 1.0;
        let (hl, yl) = syn.sample(2000);
        let (hh, yh) = syn.sample(2000);
        let c = Corrector::fit(&stats_of(&hl, &yl), 1e3, 2).unwrap();
        let g = gap_closure(metric(None, &hh, &yh), metric(Some(&c), &hh, &yh), 0.0).unwrap();
        assert!(g.abs() < 0.02, "G={g}");
    }

    #[test]
    fn gap_closure_edge_cases() {
        assert_eq!(gap_closure(2.0, 1.0, 0.0), Some(0.5));
        assert_eq!(gap_closure(1.0, 1.0, 1.0), None);
        assert_eq!(gap_closure(f64::NAN, 1.0, 0.0), None);
        assert_eq!(gap_closure(2.0, f64::NAN, 0.0), None);
        assert_eq!(gap_closure(f64::INFINITY, 1.0, 0.0), None);
        assert!(gap_closure(1.0, 2.0, 0.0).unwrap() < 0.0); // regression is negative
    }

    #[test]
    fn select_lambda_errors_when_nothing_solvable() {
        let stats = Stats::new(D, M); // all zeros: only lambda > 0 is solvable
        let (hv, yv) = Synth::new(1, 0.0, 1).sample(10);
        assert!(select_lambda(&stats, &hv, &yv, &[0.0], 2).is_err());
        assert!(select_lambda(&stats, &hv, &yv, &[1.0], 2).is_ok());
    }
}
