//! RoPE variants beyond plain full-width RoPE: partial rotary, YaRN, llama-4 query scaling.
//!
//! Plain RoPE and partial rotary go through `Backend::rope` (applied to the head prefix slice:
//! `Backend::rope` derives `theta^(-2i/len)` from the slice length, which is exactly the HF
//! partial-rotary frequency set `theta^(-2i/rot_dim)`). YaRN needs its own frequency table, so that
//! path is a scalar f64 reference inside this module (no backend hook for a custom table yet).
//!
//! # Metadata keys (`<a>` = `general.architecture`)
//! * `<a>.rope.dimension_count`: rotated dims per head (default `head_dim`). Qwen3.5: `64` of 256
//!   (`partial_rotary_factor` 0.25). Only the first `rot_dim` dims of every head rotate, in the
//!   layout selected by `cautreo.rope_layout` within that prefix.
//! * `<a>.rope.scaling.type` = `"yarn"` enables YaRN, with `rope.scaling.factor`,
//!   `rope.scaling.original_context_length`, optional `rope.scaling.yarn_beta_fast` (32),
//!   `yarn_beta_slow` (1), `yarn_mscale`, `yarn_mscale_all_dim`, `yarn_attention_factor`,
//!   `yarn_truncate` (true). Any other scaling type is not supported here and is ignored by the
//!   loaders (they emit no key for it).
//! * `<a>.rope.llama4_scaling_beta` (Ministral 3): query scale `1 + beta*ln(1 + floor(pos / orig))`
//!   with `orig = rope.scaling.original_context_length`. It is a scalar on q, so it commutes with
//!   the rotation: where it is applied relative to RoPE does not matter.
//! * `<a>.rope.mrope_section` (Qwen3.5, `[11,11,10]`, `mrope_interleaved`): informational. For
//!   text-only input the HF code feeds the same position to the three axes, and interleaving three
//!   copies of identical frequencies is the plain frequency table, so it reduces to standard RoPE
//!   over the rotary dims. The loader only checks `sum(section) * 2 == rot_dim`.
//!
//! # HF YaRN (`_compute_yarn_parameters`, transformers 5) [HYPOTHESIS until Kaggle parity]
//! `inv_freq_i = interp_i * (1 - e_i) + extrap_i * e_i` with `extrap = theta^(-2i/d)`,
//! `interp = extrap / factor`, `e_i = 1 - ramp(i; low, high)`, `low/high` the dimension indices
//! whose wavelength makes `beta_fast` / `beta_slow` rotations over `original_max` positions
//! (floored / ceiled when `truncate`, clamped to `[0, d-1]`). `cos`/`sin` (hence q and k) are
//! multiplied by `attention_factor`: explicit value, else `get_mscale(factor, mscale) /
//! get_mscale(factor, mscale_all_dim)` when both are non-zero, else `get_mscale(factor)`, with
//! `get_mscale(s, m) = 1` for `s <= 1` and `0.1 m ln(s) + 1` otherwise.
use crate::config::RopeStyle;
use cautreo_formats::{MetaValue, ModelSource};
use cautreo_kernels::Backend;

/// Resolved RoPE variant of a model.
#[derive(Clone, Debug, PartialEq)]
pub struct RopeParams {
    /// Rotated dims per head (even, `<= head_dim`).
    pub rot_dim: usize,
    /// YaRN inverse frequencies (`rot_dim / 2` entries); `None` = `theta^(-2i/rot_dim)`.
    pub yarn_inv_freq: Option<Vec<f64>>,
    /// Multiplier on the rotated dims (YaRN attention factor); 1 otherwise.
    pub attn_factor: f64,
    /// Llama-4 query scaling `(beta, original_max_position_embeddings)`.
    pub llama4: Option<(f64, usize)>,
}

fn get_f64(src: &dyn ModelSource, key: &str) -> Result<Option<f64>, String> {
    match src.meta(key) {
        None => Ok(None),
        Some(MetaValue::Float(v)) => Ok(Some(*v)),
        Some(MetaValue::Int(v)) => Ok(Some(*v as f64)),
        Some(o) => Err(format!("metadata `{key}` must be a number, got {o:?}")),
    }
}

/// `get_mscale` of HF YaRN.
pub fn yarn_get_mscale(scale: f64, mscale: f64) -> f64 {
    if scale <= 1.0 {
        1.0
    } else {
        0.1 * mscale * scale.ln() + 1.0
    }
}

/// HF YaRN attention factor.
pub fn yarn_attention_factor(
    factor: f64,
    mscale: Option<f64>,
    mscale_all_dim: Option<f64>,
    explicit: Option<f64>,
) -> f64 {
    if let Some(a) = explicit {
        return a;
    }
    match (mscale, mscale_all_dim) {
        (Some(m), Some(a)) if m != 0.0 && a != 0.0 => {
            yarn_get_mscale(factor, m) / yarn_get_mscale(factor, a)
        }
        _ => yarn_get_mscale(factor, 1.0),
    }
}

/// YaRN inverse frequencies for `rot_dim` rotated dims (see module docs).
pub fn yarn_inv_freq(
    rot_dim: usize,
    theta: f64,
    factor: f64,
    original_max: f64,
    beta_fast: f64,
    beta_slow: f64,
    truncate: bool,
) -> Vec<f64> {
    let dim = rot_dim as f64;
    let corr = |rotations: f64| {
        dim * (original_max / (rotations * 2.0 * std::f64::consts::PI)).ln() / (2.0 * theta.ln())
    };
    let (mut low, mut high) = (corr(beta_fast), corr(beta_slow));
    if truncate {
        low = low.floor();
        high = high.ceil();
    }
    low = low.max(0.0);
    high = high.min(dim - 1.0);
    if low == high {
        high += 0.001;
    }
    (0..rot_dim / 2)
        .map(|i| {
            let extrap = theta.powf(-(2.0 * i as f64) / dim);
            let interp = extrap / factor;
            let ramp = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
            let e = 1.0 - ramp;
            interp * (1.0 - e) + extrap * e
        })
        .collect()
}

/// Llama-4 / Ministral-3 query scale at `pos`.
pub fn llama4_scale(pos: usize, beta: f64, original_max: usize) -> f64 {
    1.0 + beta * (1.0 + (pos / original_max.max(1)) as f64).ln()
}

impl RopeParams {
    /// Plain full-width RoPE.
    pub fn plain(head_dim: usize) -> Self {
        Self {
            rot_dim: head_dim,
            yarn_inv_freq: None,
            attn_factor: 1.0,
            llama4: None,
        }
    }

    /// True when `rope_heads` (plain RoPE over the whole head) is exactly equivalent.
    pub fn is_plain(&self, head_dim: usize) -> bool {
        self.rot_dim == head_dim && self.yarn_inv_freq.is_none() && self.llama4.is_none()
    }

    pub fn from_source(src: &dyn ModelSource, head_dim: usize, theta: f32) -> Result<Self, String> {
        let a = match src.meta("general.architecture") {
            Some(MetaValue::Str(s)) => s.clone(),
            _ => return Err("missing metadata `general.architecture`".into()),
        };
        let k = |s: &str| format!("{a}.{s}");
        let rot_dim = match src.meta(&k("rope.dimension_count")) {
            None => head_dim,
            Some(MetaValue::Int(v)) if *v > 0 => *v as usize,
            Some(o) => return Err(format!("bad `{}`: {o:?}", k("rope.dimension_count"))),
        };
        if rot_dim > head_dim || rot_dim % 2 != 0 {
            return Err(format!(
                "rope.dimension_count {rot_dim} must be even and <= head_dim {head_dim}"
            ));
        }
        if let Some(MetaValue::Array(sec)) = src.meta(&k("rope.mrope_section")) {
            let sum: i64 = sec
                .iter()
                .map(|v| if let MetaValue::Int(i) = v { *i } else { -1 })
                .sum();
            if sum < 0 || sum as usize * 2 != rot_dim {
                return Err(format!(
                    "rope.mrope_section {sec:?} does not cover rot_dim {rot_dim}"
                ));
            }
        }
        let typ = match src.meta(&k("rope.scaling.type")) {
            None => None,
            Some(MetaValue::Str(s)) => Some(s.as_str()),
            Some(o) => return Err(format!("bad `{}`: {o:?}", k("rope.scaling.type"))),
        };
        let orig = get_f64(src, &k("rope.scaling.original_context_length"))?;
        let (mut yarn_inv, mut attn_factor) = (None, 1.0);
        match typ {
            None | Some("none") | Some("default") => {}
            Some("yarn") => {
                let factor = get_f64(src, &k("rope.scaling.factor"))?
                    .filter(|f| *f > 0.0)
                    .ok_or("yarn: missing/invalid `rope.scaling.factor`")?;
                let orig = orig
                    .filter(|o| *o > 0.0)
                    .ok_or("yarn: missing `rope.scaling.original_context_length`")?;
                let bf = get_f64(src, &k("rope.scaling.yarn_beta_fast"))?.unwrap_or(32.0);
                let bs = get_f64(src, &k("rope.scaling.yarn_beta_slow"))?.unwrap_or(1.0);
                let truncate = !matches!(
                    src.meta(&k("rope.scaling.yarn_truncate")),
                    Some(MetaValue::Bool(false))
                );
                yarn_inv = Some(yarn_inv_freq(
                    rot_dim,
                    theta as f64,
                    factor,
                    orig,
                    bf,
                    bs,
                    truncate,
                ));
                attn_factor = yarn_attention_factor(
                    factor,
                    get_f64(src, &k("rope.scaling.yarn_mscale"))?,
                    get_f64(src, &k("rope.scaling.yarn_mscale_all_dim"))?,
                    get_f64(src, &k("rope.scaling.yarn_attention_factor"))?,
                );
            }
            Some(o) => return Err(format!("unsupported rope.scaling.type `{o}`")),
        }
        let llama4 = match get_f64(src, &k("rope.llama4_scaling_beta"))? {
            None => None,
            Some(b) => {
                let o = orig.filter(|o| *o >= 1.0).ok_or(
                    "llama4 scaling needs `rope.scaling.original_context_length` (HF: \
                     original_max_position_embeddings)",
                )?;
                Some((b, o as usize))
            }
        };
        Ok(Self {
            rot_dim,
            yarn_inv_freq: yarn_inv,
            attn_factor,
            llama4,
        })
    }
}

/// Rotates `x[..rot_dim]` of every head in place at `pos` (`n_heads` heads of `head_dim`), then
/// applies the llama-4 scale to the whole head when `is_query`.
#[allow(clippy::too_many_arguments)]
pub fn rope_heads_ext(
    be: &dyn Backend,
    style: RopeStyle,
    theta: f32,
    rp: &RopeParams,
    head_dim: usize,
    x: &mut [f32],
    pos: usize,
    is_query: bool,
) {
    let r = rp.rot_dim;
    let qs = match (is_query, rp.llama4) {
        (true, Some((b, o))) => llama4_scale(pos, b, o) as f32,
        _ => 1.0,
    };
    let mut tmp = vec![0f32; r];
    // The rotation angles depend only on `pos`, `rot_dim` and `theta`, identical for every head
    // of this call: build the (cos, sin) table once per call instead of once per head.
    // Same f64 `powf` + `sin_cos` as `Scalar::rope`, so every head's bits are unchanged.
    let mut cs: Vec<(f64, f64)> = Vec::new();
    if rp.yarn_inv_freq.is_none() && style == RopeStyle::NeoX {
        cs.reserve(r / 2);
        for i in 0..r / 2 {
            let freq = (theta as f64).powf(-((2 * i) as f64) / r as f64);
            cs.push((pos as f64 * freq).sin_cos());
        }
    }
    for head in x.chunks_exact_mut(head_dim) {
        let rot = &mut head[..r];
        if let Some(inv) = &rp.yarn_inv_freq {
            // Scalar f64 path: custom frequency table + attention factor on cos/sin.
            let pairs = |i: usize| match style {
                RopeStyle::NeoX => (i, i + r / 2),
                RopeStyle::Interleaved => (2 * i, 2 * i + 1),
            };
            for (i, f) in inv.iter().enumerate() {
                let (s, c) = (pos as f64 * f).sin_cos();
                let (ia, ib) = pairs(i);
                let (a, b) = (rot[ia] as f64, rot[ib] as f64);
                rot[ia] = ((a * c - b * s) * rp.attn_factor) as f32;
                rot[ib] = ((a * s + b * c) * rp.attn_factor) as f32;
            }
        } else {
            match style {
                RopeStyle::NeoX => {
                    let half = r / 2;
                    for i in 0..half {
                        let (s, c) = cs[i];
                        let (a, b) = (rot[i] as f64, rot[i + half] as f64);
                        rot[i] = (a * c - b * s) as f32;
                        rot[i + half] = (a * s + b * c) as f32;
                    }
                }
                RopeStyle::Interleaved => {
                    for i in 0..r / 2 {
                        tmp[i] = rot[2 * i];
                        tmp[i + r / 2] = rot[2 * i + 1];
                    }
                    be.rope(&mut tmp, pos, theta);
                    for i in 0..r / 2 {
                        rot[2 * i] = tmp[i];
                        rot[2 * i + 1] = tmp[i + r / 2];
                    }
                }
            }
        }
        if qs != 1.0 {
            head.iter_mut().for_each(|v| *v *= qs);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::SplitMix;
    use cautreo_kernels::scalar::Scalar;

    #[test]
    fn yarn_factors_match_hf_formulas() {
        // Ministral 3: factor 16, mscale == mscale_all_dim -> attention factor exactly 1.
        assert_eq!(yarn_attention_factor(16.0, Some(1.0), Some(1.0), None), 1.0);
        // Only factor given: 0.1 ln(16) + 1.
        let a = yarn_attention_factor(16.0, None, None, None);
        assert!((a - (0.1 * 16f64.ln() + 1.0)).abs() < 1e-15);
        // Different mscales: ratio of the two get_mscale values.
        let r = yarn_attention_factor(4.0, Some(1.0), Some(0.5), None);
        assert!((r - (0.1 * 4f64.ln() + 1.0) / (0.05 * 4f64.ln() + 1.0)).abs() < 1e-15);
        assert_eq!(
            yarn_attention_factor(4.0, Some(1.0), Some(0.5), Some(0.7)),
            0.7
        );
        assert_eq!(yarn_get_mscale(1.0, 3.0), 1.0);
    }

    #[test]
    fn yarn_inv_freq_limits() {
        // Ministral 3 text: d=128, theta 1e6, factor 16, orig 16384.
        let f = yarn_inv_freq(128, 1e6, 16.0, 16384.0, 32.0, 1.0, true);
        assert_eq!(f.len(), 64);
        // Highest frequency (wavelength 2pi << orig/32): untouched.
        assert!((f[0] - 1.0).abs() < 1e-15);
        // Lowest frequency (fewer than 1 rotation over orig): fully interpolated.
        let extrap_last = 1e6f64.powf(-126.0 / 128.0);
        assert!((f[63] - extrap_last / 16.0).abs() < 1e-18);
        // Monotone non-increasing and between interp and extrap everywhere.
        for i in 0..64 {
            let e = 1e6f64.powf(-(2.0 * i as f64) / 128.0);
            assert!(f[i] <= e * (1.0 + 1e-12) && f[i] >= e / 16.0 * (1.0 - 1e-12));
            if i > 0 {
                assert!(f[i] <= f[i - 1]);
            }
        }
    }

    /// Reference written from the definition: a dim is "extrapolated" when it makes at least
    /// `beta_fast` rotations over `orig`, "interpolated" below `beta_slow`, blended linearly in
    /// the dimension index in between (indices from the log-wavelength relation, ceil/floor).
    #[test]
    fn yarn_inv_freq_matches_rotation_definition() {
        let (d, theta, factor, orig) = (64usize, 10000.0f64, 8.0f64, 2048.0f64);
        let got = yarn_inv_freq(d, theta, factor, orig, 32.0, 1.0, true);
        let rotations =
            |i: usize| orig * theta.powf(-2.0 * i as f64 / d as f64) / (2.0 * std::f64::consts::PI);
        // continuous index where rotations == beta: i* = -(d/2) log_theta(beta 2pi / orig)
        let idx = |beta: f64| {
            -(d as f64 / 2.0) * (beta * 2.0 * std::f64::consts::PI / orig).ln() / theta.ln()
        };
        let (lo, hi) = (
            idx(32.0).floor().max(0.0),
            idx(1.0).ceil().min(d as f64 - 1.0),
        );
        assert!(rotations(0) > 32.0);
        for (i, g) in got.iter().enumerate() {
            let extrap = theta.powf(-2.0 * i as f64 / d as f64);
            let want = if (i as f64) <= lo {
                extrap
            } else if (i as f64) >= hi {
                extrap / factor
            } else {
                let t = (i as f64 - lo) / (hi - lo);
                extrap / factor * t + extrap * (1.0 - t)
            };
            assert!(
                (g - want).abs() <= 1e-14 * want.max(1e-9),
                "i={i} {g} vs {want}"
            );
        }
    }

    #[test]
    fn llama4_scale_values() {
        assert_eq!(llama4_scale(0, 0.1, 16384), 1.0);
        assert_eq!(llama4_scale(16383, 0.1, 16384), 1.0);
        assert!((llama4_scale(16384, 0.1, 16384) - (1.0 + 0.1 * 2f64.ln())).abs() < 1e-15);
        assert!((llama4_scale(5 * 16384 + 3, 0.1, 16384) - (1.0 + 0.1 * 6f64.ln())).abs() < 1e-15);
    }

    /// Independent f64 rotation of the first `r` dims of one head (NeoX pairs), optional table.
    fn naive_rot(x: &[f32], r: usize, pos: usize, inv: &[f64], fac: f64, ileave: bool) -> Vec<f64> {
        let mut o: Vec<f64> = x.iter().map(|v| *v as f64).collect();
        for (i, f) in inv.iter().enumerate() {
            let ang = pos as f64 * f;
            let (ia, ib) = if ileave {
                (2 * i, 2 * i + 1)
            } else {
                (i, i + r / 2)
            };
            let (a, b) = (x[ia] as f64, x[ib] as f64);
            o[ia] = (a * ang.cos() - b * ang.sin()) * fac;
            o[ib] = (a * ang.sin() + b * ang.cos()) * fac;
        }
        o
    }

    #[test]
    fn rope_heads_ext_matches_naive() {
        let (hd, nh, theta) = (16usize, 3usize, 10000.0f32);
        let mut rng = SplitMix(31);
        let x: Vec<f32> = (0..hd * nh).map(|_| rng.noise()).collect();
        let yarn_cases = [
            (16usize, true),
            (8, true),
            (8, false), // partial rotary, interleaved inside the prefix
        ];
        for (r, neox) in yarn_cases {
            for pos in [0usize, 1, 7, 100] {
                // plain / partial through Backend::rope
                let rp = RopeParams {
                    rot_dim: r,
                    yarn_inv_freq: None,
                    attn_factor: 1.0,
                    llama4: None,
                };
                let style = if neox {
                    RopeStyle::NeoX
                } else {
                    RopeStyle::Interleaved
                };
                let mut got = x.clone();
                rope_heads_ext(&Scalar, style, theta, &rp, hd, &mut got, pos, true);
                let inv: Vec<f64> = (0..r / 2)
                    .map(|i| (theta as f64).powf(-2.0 * i as f64 / r as f64))
                    .collect();
                for h in 0..nh {
                    let want = naive_rot(&x[h * hd..(h + 1) * hd], r, pos, &inv, 1.0, !neox);
                    for i in 0..hd {
                        assert!(
                            (got[h * hd + i] as f64 - want[i]).abs() < 1e-5,
                            "plain r={r}"
                        );
                    }
                }
                // pass-through dims untouched
                for h in 0..nh {
                    assert_eq!(&got[h * hd + r..(h + 1) * hd], &x[h * hd + r..(h + 1) * hd]);
                }
                // YaRN table + attention factor + llama4 scale
                let yinv = yarn_inv_freq(r, theta as f64, 4.0, 32.0, 32.0, 1.0, true);
                let rp = RopeParams {
                    rot_dim: r,
                    yarn_inv_freq: Some(yinv.clone()),
                    attn_factor: 1.2,
                    llama4: Some((0.1, 8)),
                };
                let mut gq = x.clone();
                let mut gk = x.clone();
                rope_heads_ext(&Scalar, style, theta, &rp, hd, &mut gq, pos, true);
                rope_heads_ext(&Scalar, style, theta, &rp, hd, &mut gk, pos, false);
                let qs = 1.0 + 0.1 * (1.0 + (pos / 8) as f64).ln();
                for h in 0..nh {
                    let want = naive_rot(&x[h * hd..(h + 1) * hd], r, pos, &yinv, 1.2, !neox);
                    for i in 0..hd {
                        assert!((gk[h * hd + i] as f64 - want[i]).abs() < 1e-5, "yarn k");
                        assert!(
                            (gq[h * hd + i] as f64 - want[i] * qs).abs() < 1e-5,
                            "yarn q"
                        );
                    }
                }
            }
        }
    }
}
