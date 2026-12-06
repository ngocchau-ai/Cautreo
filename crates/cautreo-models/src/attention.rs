//! Grouped-query attention with rotary embedding, on top of the `Backend` trait.
//! KV layout per layer: `[position][kv_head][head_dim]`, f32.
use crate::config::RopeStyle;
use cautreo_kernels::Backend;

#[derive(Clone, Copy, Debug)]
pub struct AttnShape {
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    pub rope_style: RopeStyle,
    /// Score multiplier; `None` = 1/sqrt(head_dim). Granite: `<arch>.attention.scale`.
    pub scale: Option<f32>,
}

impl AttnShape {
    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
    /// Effective attention score scale.
    pub fn score_scale(&self) -> f64 {
        match self.scale {
            Some(s) => s as f64,
            None => 1.0 / (self.head_dim as f64).sqrt(),
        }
    }
}

/// Applies RoPE at `pos` to `n_heads` consecutive heads of `x`, in place.
pub fn rope_heads(be: &dyn Backend, s: &AttnShape, x: &mut [f32], n_heads: usize, pos: usize) {
    let d = s.head_dim;
    debug_assert_eq!(x.len(), n_heads * d);
    let mut tmp = vec![0f32; d];
    for head in x.chunks_exact_mut(d) {
        match s.rope_style {
            RopeStyle::NeoX => be.rope(head, pos, s.rope_theta),
            RopeStyle::Interleaved => {
                // (2i, 2i+1) pairs -> (i, i+d/2) pairs, rotate, and back.
                for i in 0..d / 2 {
                    tmp[i] = head[2 * i];
                    tmp[i + d / 2] = head[2 * i + 1];
                }
                be.rope(&mut tmp, pos, s.rope_theta);
                for i in 0..d / 2 {
                    head[2 * i] = tmp[i];
                    head[2 * i + 1] = tmp[i + d / 2];
                }
            }
        }
    }
}

/// Causal attention for ONE query token (already roped) over the first `n_ctx` cached positions
/// (the query's own position is the last one). `out` has `q_dim` entries.
pub fn attend(
    be: &dyn Backend,
    s: &AttnShape,
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_ctx: usize,
    out: &mut [f32],
) {
    let (hd, kvd) = (s.head_dim, s.kv_dim());
    let group = s.n_heads / s.n_kv_heads;
    let scale = s.score_scale();
    let mut scores = vec![0f32; n_ctx];
    for h in 0..s.n_heads {
        let kvh = h / group;
        let qh = &q[h * hd..(h + 1) * hd];
        for (t, sc) in scores.iter_mut().enumerate() {
            let kh = &k_cache[t * kvd + kvh * hd..t * kvd + (kvh + 1) * hd];
            let dot: f64 = qh.iter().zip(kh).map(|(a, b)| *a as f64 * *b as f64).sum();
            *sc = (dot * scale) as f32;
        }
        be.softmax(&mut scores);
        let oh = &mut out[h * hd..(h + 1) * hd];
        for (i, o) in oh.iter_mut().enumerate() {
            let acc: f64 = scores
                .iter()
                .enumerate()
                .map(|(t, w)| *w as f64 * v_cache[t * kvd + kvh * hd + i] as f64)
                .sum();
            *o = acc as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::SplitMix;
    use cautreo_kernels::scalar::Scalar;

    /// Independent f64 reference: own RoPE, own softmax, loops written differently.
    fn naive(
        s: &AttnShape,
        q: &[Vec<f32>],
        k: &[Vec<f32>],
        v: &[Vec<f32>],
        upto: usize,
    ) -> Vec<f64> {
        let hd = s.head_dim;
        let rot = |x: &[f32], pos: usize, h: usize| -> Vec<f64> {
            let base = &x[h * hd..(h + 1) * hd];
            let mut r = vec![0f64; hd];
            for i in 0..hd / 2 {
                let ang = pos as f64 * (s.rope_theta as f64).powf(-2.0 * i as f64 / hd as f64);
                let (sn, cs) = ang.sin_cos();
                let (ia, ib) = match s.rope_style {
                    RopeStyle::NeoX => (i, i + hd / 2),
                    RopeStyle::Interleaved => (2 * i, 2 * i + 1),
                };
                let (a, b) = (base[ia] as f64, base[ib] as f64);
                r[ia] = a * cs - b * sn;
                r[ib] = a * sn + b * cs;
            }
            r
        };
        let mut out = vec![0f64; s.n_heads * hd];
        for h in 0..s.n_heads {
            let kvh = h * s.n_kv_heads / s.n_heads;
            let qr = rot(&q[upto], upto, h);
            let logits: Vec<f64> = (0..=upto)
                .map(|t| {
                    let kr = rot(&k[t], t, kvh);
                    qr.iter().zip(&kr).map(|(a, b)| a * b).sum::<f64>() / (hd as f64).sqrt()
                })
                .collect();
            let m = logits.iter().cloned().fold(f64::MIN, f64::max);
            let ex: Vec<f64> = logits.iter().map(|l| (l - m).exp()).collect();
            let z: f64 = ex.iter().sum();
            for t in 0..=upto {
                for i in 0..hd {
                    out[h * hd + i] += ex[t] / z * v[t][kvh * hd + i] as f64;
                }
            }
        }
        out
    }

    fn check(style: RopeStyle) {
        let s = AttnShape {
            n_heads: 6,
            n_kv_heads: 2,
            head_dim: 16,
            rope_theta: 10000.0,
            rope_style: style,
            scale: None,
        };
        let n = 9;
        let mut rng = SplitMix(42);
        let mut gen = |dim: usize| -> Vec<Vec<f32>> {
            (0..n)
                .map(|_| (0..dim).map(|_| rng.noise()).collect())
                .collect()
        };
        let (q, k, v) = (gen(s.q_dim()), gen(s.kv_dim()), gen(s.kv_dim()));
        let be = Scalar;
        // Fill the cache incrementally exactly like the decoder does.
        let (mut kc, mut vc) = (Vec::new(), Vec::new());
        for t in 0..n {
            let mut kr = k[t].clone();
            rope_heads(&be, &s, &mut kr, s.n_kv_heads, t);
            kc.extend_from_slice(&kr);
            vc.extend_from_slice(&v[t]);
            let mut qr = q[t].clone();
            rope_heads(&be, &s, &mut qr, s.n_heads, t);
            let mut out = vec![0f32; s.q_dim()];
            attend(&be, &s, &qr, &kc, &vc, t + 1, &mut out);
            let want = naive(&s, &q, &k, &v, t);
            let scale = want.iter().fold(0f64, |m, x| m.max(x.abs()));
            let err = out
                .iter()
                .zip(&want)
                .fold(0f64, |m, (a, b)| m.max((*a as f64 - b).abs()));
            assert!(
                err / scale <= 1e-5,
                "{style:?} pos {t}: rel err {}",
                err / scale
            );
        }
    }

    #[test]
    fn matches_naive_neox() {
        check(RopeStyle::NeoX);
    }

    #[test]
    fn matches_naive_interleaved() {
        check(RopeStyle::Interleaved);
    }

    #[test]
    fn single_position_returns_value() {
        let s = AttnShape {
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 4,
            rope_theta: 10000.0,
            rope_style: RopeStyle::NeoX,
            scale: None,
        };
        let q = vec![0.3; 8];
        let k = vec![0.1, 0.2, 0.3, 0.4];
        let v = vec![1.0, 2.0, 3.0, 4.0];
        let mut out = vec![0f32; 8];
        attend(&Scalar, &s, &q, &k, &v, 1, &mut out);
        assert_eq!(&out[..4], &v[..]);
        assert_eq!(&out[4..], &v[..]);
    }
}
