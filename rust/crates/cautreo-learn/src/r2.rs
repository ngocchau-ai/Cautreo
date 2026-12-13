//! W10-4 (pure part): R2 per-group scale/zero refit by coordinate descent, no backprop.
//!
//! One output row of a weight matrix, quantised per group of `group` input columns:
//! `w_i = scale_g * (code_i - zero_g)`. Given calibration inputs X (n x d) and the target outputs t
//! (n, e.g. the teacher layer output for this row), each group solves an exact 2x2 least squares
//! for (scale, scale*zero) with the other groups fixed. Sweeps never increase the training error.
//! The refit is accepted only if the held-out (split V) error does not regress; otherwise the
//! original parameters are returned unchanged (rollback).
#![allow(clippy::needless_range_loop)]

use crate::LearnError;

#[derive(Clone, Debug, PartialEq)]
pub struct RowQuant {
    /// Integer codes stored as f32, length d.
    pub codes: Vec<f32>,
    pub group: usize,
    pub scales: Vec<f64>,
    pub zeros: Vec<f64>,
}

impl RowQuant {
    fn check(&self) -> Result<(), LearnError> {
        let d = self.codes.len();
        if self.group == 0 || !d.is_multiple_of(self.group) {
            return Err(LearnError::Shape("d not a multiple of group".into()));
        }
        let g = d / self.group;
        if self.scales.len() != g || self.zeros.len() != g {
            return Err(LearnError::Shape("scales/zeros length != groups".into()));
        }
        Ok(())
    }

    /// Dequantised weights.
    pub fn dequant(&self) -> Vec<f64> {
        self.codes
            .iter()
            .enumerate()
            .map(|(i, &q)| {
                let g = i / self.group;
                self.scales[g] * (f64::from(q) - self.zeros[g])
            })
            .collect()
    }

    /// Mean squared error of `x w - t` over n samples.
    pub fn mse(&self, x: &[f32], t: &[f32]) -> f64 {
        let w = self.dequant();
        let d = w.len();
        let n = t.len();
        let mut tot = 0.0;
        for (xr, &ti) in x.chunks_exact(d).zip(t) {
            let p: f64 = xr.iter().zip(&w).map(|(a, b)| f64::from(*a) * b).sum();
            tot += (p - f64::from(ti)).powi(2);
        }
        tot / n as f64
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RefitOutcome {
    /// Refitted parameters if accepted, otherwise a clone of the original.
    pub params: RowQuant,
    pub accepted: bool,
    pub train_mse_before: f64,
    pub train_mse_after: f64,
    pub val_mse_before: f64,
    pub val_mse_after: f64,
}

/// Refits scales and zeros of one row. `x`/`t` is the learning split (L), `xv`/`tv` the selection
/// split (V). `sweeps` coordinate-descent passes over the groups.
pub fn refit_row(
    q: &RowQuant,
    x: &[f32],
    t: &[f32],
    xv: &[f32],
    tv: &[f32],
    sweeps: usize,
) -> Result<RefitOutcome, LearnError> {
    q.check()?;
    let d = q.codes.len();
    let ng = d / q.group;
    let n = t.len();
    if n == 0 || x.len() != n * d || tv.is_empty() || xv.len() != tv.len() * d {
        return Err(LearnError::Shape("x/t or xv/tv sizes inconsistent".into()));
    }
    // Per sample and group: a = sum x_i q_i, c = sum x_i.
    let mut a = vec![0.0f64; n * ng];
    let mut c = vec![0.0f64; n * ng];
    for s in 0..n {
        for i in 0..d {
            let xi = f64::from(x[s * d + i]);
            a[s * ng + i / q.group] += xi * f64::from(q.codes[i]);
            c[s * ng + i / q.group] += xi;
        }
    }
    let mut scales = q.scales.clone();
    let mut offs: Vec<f64> = q.scales.iter().zip(&q.zeros).map(|(s, z)| s * z).collect();
    // residual r = t - sum_g (s_g a_g - o_g c_g)
    let mut r: Vec<f64> = (0..n)
        .map(|s| {
            let p: f64 = (0..ng)
                .map(|g| scales[g] * a[s * ng + g] - offs[g] * c[s * ng + g])
                .sum();
            f64::from(t[s]) - p
        })
        .collect();
    for _ in 0..sweeps {
        for g in 0..ng {
            let (mut aa, mut ac, mut cc, mut ar, mut cr) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for s in 0..n {
                let (ag, cg) = (a[s * ng + g], c[s * ng + g]);
                // residual with this group's contribution removed
                let rg = r[s] + scales[g] * ag - offs[g] * cg;
                aa += ag * ag;
                ac += ag * cg;
                cc += cg * cg;
                ar += ag * rg;
                cr += cg * rg;
            }
            // pred_g = s*a + u*c with u = -offset
            let det = aa * cc - ac * ac;
            if !det.is_finite() || det <= 1e-12 * aa * cc || aa == 0.0 || cc == 0.0 {
                continue;
            }
            let s_new = (ar * cc - cr * ac) / det;
            let u_new = (aa * cr - ac * ar) / det;
            if !s_new.is_finite() || !u_new.is_finite() || s_new.abs() < 1e-12 {
                continue;
            }
            let o_new = -u_new;
            for s in 0..n {
                let (ag, cg) = (a[s * ng + g], c[s * ng + g]);
                r[s] += (scales[g] - s_new) * ag - (offs[g] - o_new) * cg;
            }
            scales[g] = s_new;
            offs[g] = o_new;
        }
    }
    let refit = RowQuant {
        codes: q.codes.clone(),
        group: q.group,
        zeros: scales.iter().zip(&offs).map(|(s, o)| o / s).collect(),
        scales,
    };
    let (tb, ta) = (q.mse(x, t), refit.mse(x, t));
    let (vb, va) = (q.mse(xv, tv), refit.mse(xv, tv));
    let accepted = va.is_finite() && ta.is_finite() && va <= vb;
    Ok(RefitOutcome {
        params: if accepted { refit } else { q.clone() },
        accepted,
        train_mse_before: tb,
        train_mse_after: ta,
        val_mse_before: vb,
        val_mse_after: va,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    const D: usize = 64;
    const G: usize = 16;

    struct Case {
        q: RowQuant,
        w_true: Vec<f64>,
        rng: Rng,
    }

    /// 3-bit codes from the true weights, then deliberately miscalibrated scales and zeros.
    fn case(seed: u64) -> Case {
        let mut rng = Rng::new(seed);
        let w_true: Vec<f64> = (0..D).map(|_| rng.gauss() * 0.5).collect();
        let ng = D / G;
        let (mut codes, mut scales, mut zeros) = (vec![0.0f32; D], vec![0.0; ng], vec![0.0; ng]);
        for g in 0..ng {
            let blk = &w_true[g * G..(g + 1) * G];
            let (lo, hi) = blk
                .iter()
                .fold((f64::MAX, f64::MIN), |(l, h), &v| (l.min(v), h.max(v)));
            let s0 = (hi - lo) / 7.0;
            let z0 = -lo / s0;
            for (i, &v) in blk.iter().enumerate() {
                codes[g * G + i] = (v / s0 + z0).round().clamp(0.0, 7.0) as f32;
            }
            scales[g] = s0 * (1.2 + 0.1 * g as f64); // bad scale
            zeros[g] = z0 + 0.7 - 0.3 * g as f64; // bad zero
        }
        Case {
            q: RowQuant {
                codes,
                group: G,
                scales,
                zeros,
            },
            w_true,
            rng,
        }
    }

    impl Case {
        fn data(&mut self, n: usize) -> (Vec<f32>, Vec<f32>) {
            let x: Vec<f32> = (0..n * D).map(|_| self.rng.gauss() as f32).collect();
            let t = x
                .as_chunks::<D>()
                .0
                .iter()
                .map(|r| {
                    r.iter()
                        .zip(&self.w_true)
                        .map(|(a, b)| f64::from(*a) * b)
                        .sum::<f64>() as f32
                })
                .collect();
            (x, t)
        }
    }

    #[test]
    fn refit_reduces_error_on_heldout_split() {
        let mut c = case(42);
        let (x, t) = c.data(512);
        let (xv, tv) = c.data(256);
        let (xh, th) = c.data(256);
        let out = refit_row(&c.q, &x, &t, &xv, &tv, 6).unwrap();
        assert!(out.accepted);
        assert!(out.train_mse_after <= out.train_mse_before);
        let (hb, ha) = (c.q.mse(&xh, &th), out.params.mse(&xh, &th));
        println!("synthetic R2 heldout mse before={hb:.5} after={ha:.5}");
        assert!(ha < 0.5 * hb, "{hb} -> {ha}");
        assert_eq!(out.params.codes, c.q.codes);
    }

    #[test]
    fn coordinate_descent_never_increases_train_error() {
        let mut c = case(8);
        let (x, t) = c.data(300);
        let (xv, tv) = c.data(100);
        let mut prev = f64::MAX;
        for sweeps in 0..5 {
            let o = refit_row(&c.q, &x, &t, &xv, &tv, sweeps).unwrap();
            assert!(
                o.train_mse_after <= prev + 1e-12,
                "{sweeps}: {prev} < {}",
                o.train_mse_after
            );
            prev = o.train_mse_after;
        }
    }

    #[test]
    fn rollback_when_heldout_regresses() {
        let mut c = case(1);
        let (x, t) = c.data(256);
        let (xv, tv) = c.data(128);
        // Validation targets equal the original params' own outputs: V error is 0 before, so any
        // refit trained on the (different) learning targets must regress on V.
        let w0 = c.q.dequant();
        let tv_bad: Vec<f32> = xv
            .as_chunks::<D>()
            .0
            .iter()
            .map(|r| {
                r.iter()
                    .zip(&w0)
                    .map(|(a, b)| f64::from(*a) * b)
                    .sum::<f64>() as f32
            })
            .collect();
        let _ = tv;
        let out = refit_row(&c.q, &x, &t, &xv, &tv_bad, 4).unwrap();
        assert!(out.val_mse_after > out.val_mse_before);
        assert!(!out.accepted);
        assert_eq!(out.params, c.q);
    }

    #[test]
    fn rejects_bad_shapes() {
        let c = case(2);
        assert!(refit_row(&c.q, &[1.0; D], &[1.0, 2.0], &[1.0; D], &[1.0], 1).is_err());
        let mut bad = c.q.clone();
        bad.scales.pop();
        assert!(refit_row(&bad, &[1.0; D], &[1.0], &[1.0; D], &[1.0], 1).is_err());
    }
}
