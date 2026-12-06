//! Per-layer attention type: full causal, sliding-window causal, or Gated DeltaNet linear attention.
//!
//! The public `ModelConfig` contract is untouched; the per-layer plan lives in [`LayerPlan`], derived
//! from the same `ModelSource` metadata (see [`LayerPlan::from_source`]).
//!
//! # Metadata keys (`<a>` = `general.architecture`)
//! Priority: `layer_types` > `full_attention_interval` > sliding window keys > all full.
//! * `<a>.attention.layer_types`: array of strings, HF `layer_types` verbatim
//!   (`full_attention` | `sliding_attention` | `linear_attention`). [DESIGN: HF names, no GGUF key known]
//! * `<a>.full_attention_interval` (llama.cpp qwen3next): every N-th layer (1-based) is full
//!   attention, all others are linear (Gated DeltaNet).
//! * `<a>.attention.sliding_window` (int W): visible keys of a sliding layer are the last W
//!   positions including the query itself (`pos - j < W`, as HF Gemma/OLMo).
//! * `<a>.attention.sliding_window_pattern`: int N (every N-th layer, 1-based, is full, others slide;
//!   Gemma 3 convention) or an array with one entry per layer (bool/int, true/non-zero = sliding).
//!   Missing pattern with a window set means every layer slides (Mistral style).
//! * Linear layers need `<a>.ssm.conv_kernel`, `<a>.ssm.state_size` (= head_k_dim),
//!   `<a>.ssm.group_count` (= num_k_heads), `<a>.ssm.time_step_rank` (= num_v_heads) and
//!   `<a>.ssm.inner_size` (= num_v_heads * head_v_dim).
//!
//! # Tensor names of a linear layer (llama.cpp qwen3next names; single mapping table)
//! | HF `Qwen3NextGatedDeltaNet`       | tensor                      | shape (row-major)        |
//! |-----------------------------------|-----------------------------|--------------------------|
//! | in_proj_qkvz (q,k,v part)         | `blk.N.attn_qkv.weight`     | [2*key_dim+value_dim, d] |
//! | in_proj_qkvz (z part)             | `blk.N.attn_gate.weight`    | [value_dim, d]           |
//! | in_proj_ba (a part)               | `blk.N.ssm_alpha.weight`    | [num_v_heads, d]         |
//! | in_proj_ba (b part)               | `blk.N.ssm_beta.weight`     | [num_v_heads, d]         |
//! | conv1d.weight                     | `blk.N.ssm_conv1d.weight`   | [conv_dim, kernel]       |
//! | -exp(A_log)                       | `blk.N.ssm_a`               | [num_v_heads]            |
//! | dt_bias                           | `blk.N.ssm_dt.bias`         | [num_v_heads]            |
//! | norm.weight (gated RMSNorm)       | `blk.N.ssm_norm.weight`     | [head_v_dim]             |
//! | out_proj                          | `blk.N.ssm_out.weight`      | [d, value_dim]           |
//!
//! q/k/v are contiguous in the `attn_qkv` output (q: key_dim, k: key_dim, v: value_dim, head-major);
//! HF's grouped `in_proj_qkvz` interleaving must be undone by the converter. The conv weight is
//! channel-major `[channel][tap]`; if a real converter stores `[tap][channel]` (GGUF ne order), that is
//! a W3-7 loader concern. `ssm_a` is stored already negated (`-exp(A_log)`), as llama.cpp does.
//!
//! # Gated DeltaNet recurrence [HYPOTHESIS until HF parity: no Qwen3.5 reference vectors exist yet]
//! Per token, per v-head h (k/q heads are repeat-interleaved when num_v_heads > num_k_heads):
//! 1. `x = SiLU(causal_depthwise_conv1d(qkv))`, taps `w[0..K]`, `y_t = sum_j w[j] x_{t-(K-1)+j}`,
//!    zero history at sequence start, no conv bias. Last K-1 pre-conv inputs are the conv state.
//! 2. q, k: L2-normalised per head (`x * rsqrt(sum x^2 + 1e-6)`); q additionally scaled by `1/sqrt(d_k)`.
//! 3. `g = ssm_a * softplus(a + dt_bias)` (<= 0), `alpha = exp(g)`, `beta = sigmoid(b)`.
//! 4. State `S` is `[d_k][d_v]`: `S <- alpha S`; `delta = beta (v - S^T k)`; `S <- S + k delta^T`
//!    (equals `S_t = alpha S_{t-1} + beta (v - alpha S_{t-1}^T k) k^T` in the `[d_v][d_k]` orientation).
//! 5. `o = S^T q`.
//! 6. Gated RMSNorm per head over d_v: `rmsnorm(o; norm_weight, eps = model norm_eps) * SiLU(z)`
//!    (norm first, then gate). Then `ssm_out` projection.
//!
//! HF Qwen3.5 stores `A_log` (`ssm_a_log`, decoder applies `-exp`) and separate `in_proj_qkv`/`in_proj_z`/
//! `in_proj_a`/`in_proj_b`; the fused Qwen3-Next `in_proj_qkvz`/`in_proj_ba` layout is not mapped.
//!
//! Not covered (documented gaps): the
//! MoE FFN of Qwen3-Next, the chunked (parallel) delta rule (the recurrent form is exact but O(T) serial).
//!
//! KV cache note: sliding layers keep the full K/V history and only mask by offset; a ring buffer
//! keeping W positions is a memory optimisation left for later (rollback on error needs the entries).
use crate::attention::{attend, AttnShape};
use cautreo_formats::{MetaValue, ModelSource};
use cautreo_kernels::Backend;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnKind {
    Full,
    /// Causal attention over the last `window` positions (including the query).
    Sliding(usize),
    /// Gated DeltaNet recurrent layer.
    Linear,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinearShape {
    pub n_k_heads: usize,
    pub n_v_heads: usize,
    pub d_k: usize,
    pub d_v: usize,
    pub conv_kernel: usize,
}

impl LinearShape {
    pub fn key_dim(&self) -> usize {
        self.n_k_heads * self.d_k
    }
    pub fn value_dim(&self) -> usize {
        self.n_v_heads * self.d_v
    }
    pub fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LayerPlan {
    pub kinds: Vec<AttnKind>,
    pub linear: Option<LinearShape>,
}

fn meta_usize(src: &dyn ModelSource, key: &str) -> Result<Option<usize>, String> {
    match src.meta(key) {
        None => Ok(None),
        Some(MetaValue::Int(v)) if *v >= 0 => Ok(Some(*v as usize)),
        Some(o) => Err(format!(
            "metadata `{key}` must be a non-negative integer, got {o:?}"
        )),
    }
}

impl LayerPlan {
    pub fn all_full(n_layers: usize) -> Self {
        Self {
            kinds: vec![AttnKind::Full; n_layers],
            linear: None,
        }
    }

    pub fn has_linear(&self) -> bool {
        self.kinds.contains(&AttnKind::Linear)
    }

    pub fn from_source(src: &dyn ModelSource, n_layers: usize) -> Result<Self, String> {
        let a = match src.meta("general.architecture") {
            Some(MetaValue::Str(s)) => s.clone(),
            _ => return Err("missing metadata `general.architecture`".into()),
        };
        let k = |s: &str| format!("{a}.{s}");
        let window = meta_usize(src, &k("attention.sliding_window"))?;
        let kinds: Vec<AttnKind> = if let Some(v) = src.meta(&k("attention.layer_types")) {
            let MetaValue::Array(items) = v else {
                return Err("`layer_types` must be an array of strings".into());
            };
            if items.len() != n_layers {
                return Err(format!(
                    "`layer_types` has {} entries, model has {n_layers} layers",
                    items.len()
                ));
            }
            items
                .iter()
                .map(|it| match it {
                    MetaValue::Str(s) if s == "full_attention" => Ok(AttnKind::Full),
                    MetaValue::Str(s) if s == "linear_attention" => Ok(AttnKind::Linear),
                    MetaValue::Str(s) if s == "sliding_attention" => window
                        .filter(|w| *w > 0)
                        .map(AttnKind::Sliding)
                        .ok_or_else(|| {
                            "sliding_attention layer needs `attention.sliding_window` > 0"
                                .to_string()
                        }),
                    other => Err(format!("unknown layer type {other:?}")),
                })
                .collect::<Result<_, _>>()?
        } else if let Some(n) = meta_usize(src, &k("full_attention_interval"))? {
            if n == 0 {
                return Err("`full_attention_interval` must be > 0".into());
            }
            (0..n_layers)
                .map(|i| {
                    if (i + 1) % n == 0 {
                        AttnKind::Full
                    } else {
                        AttnKind::Linear
                    }
                })
                .collect()
        } else if let Some(w) = window.filter(|w| *w > 0) {
            let slide = |i: usize| -> Result<bool, String> {
                match src.meta(&k("attention.sliding_window_pattern")) {
                    None => Ok(true),
                    Some(MetaValue::Int(n)) if *n > 0 => Ok(!(i + 1).is_multiple_of(*n as usize)),
                    Some(MetaValue::Array(v)) => match v.get(i) {
                        Some(MetaValue::Bool(b)) => Ok(*b),
                        Some(MetaValue::Int(n)) => Ok(*n != 0),
                        _ => Err(
                            "`sliding_window_pattern` array must hold one bool/int per layer"
                                .into(),
                        ),
                    },
                    Some(o) => Err(format!("bad `sliding_window_pattern`: {o:?}")),
                }
            };
            (0..n_layers)
                .map(|i| {
                    Ok(if slide(i)? {
                        AttnKind::Sliding(w)
                    } else {
                        AttnKind::Full
                    })
                })
                .collect::<Result<_, String>>()?
        } else {
            vec![AttnKind::Full; n_layers]
        };
        let linear = if kinds.contains(&AttnKind::Linear) {
            let need = |s: &str| -> Result<usize, String> {
                meta_usize(src, &k(s))?.ok_or_else(|| format!("missing metadata `{}`", k(s)))
            };
            let n_v = need("ssm.time_step_rank")?;
            let inner = need("ssm.inner_size")?;
            let sh = LinearShape {
                n_k_heads: need("ssm.group_count")?,
                n_v_heads: n_v,
                d_k: need("ssm.state_size")?,
                d_v: inner.checked_div(n_v).unwrap_or(0),
                conv_kernel: need("ssm.conv_kernel")?,
            };
            if sh.n_k_heads == 0
                || sh.n_v_heads == 0
                || sh.d_k == 0
                || sh.d_v == 0
                || sh.conv_kernel == 0
                || !sh.n_v_heads.is_multiple_of(sh.n_k_heads)
                || sh.value_dim() != inner
            {
                return Err(format!(
                    "inconsistent linear-attention metadata: {sh:?}, inner_size {inner}"
                ));
            }
            Some(sh)
        } else {
            None
        };
        Ok(Self { kinds, linear })
    }
}

/// Causal attention for one query over the last `window` cached positions (`n_ctx` = positions held,
/// query is the last). `window >= n_ctx` equals [`attend`].
#[allow(clippy::too_many_arguments)]
pub fn attend_window(
    be: &dyn Backend,
    s: &AttnShape,
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_ctx: usize,
    window: usize,
    out: &mut [f32],
) {
    let start = n_ctx.saturating_sub(window.max(1));
    let kvd = s.kv_dim();
    attend(
        be,
        s,
        q,
        &k_cache[start * kvd..],
        &v_cache[start * kvd..],
        n_ctx - start,
        out,
    );
}

/// Small f32 parameters of a linear layer.
pub struct LinearParams {
    /// `[conv_dim][kernel]`
    pub conv: Vec<f32>,
    /// `-exp(A_log)`, one per v-head
    pub ssm_a: Vec<f32>,
    pub dt_bias: Vec<f32>,
    /// `[d_v]`
    pub norm: Vec<f32>,
}

/// Recurrent state of one linear layer for one sequence.
#[derive(Clone, Debug)]
pub struct LinearState {
    /// `[n_v_heads][d_k][d_v]`
    s: Vec<f32>,
    /// `[conv_dim][kernel - 1]`, oldest first
    conv: Vec<f32>,
}

impl LinearState {
    pub fn new(sh: &LinearShape) -> Self {
        Self {
            s: vec![0.0; sh.n_v_heads * sh.d_k * sh.d_v],
            conv: vec![0.0; sh.conv_dim() * (sh.conv_kernel - 1)],
        }
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn l2norm(x: &mut [f32]) {
    let n: f32 = x.iter().map(|v| v * v).sum::<f32>() + 1e-6;
    let r = 1.0 / n.sqrt();
    x.iter_mut().for_each(|v| *v *= r);
}

/// One Gated DeltaNet step. `qkv` is the projected (pre-conv) `conv_dim` vector, `z` the
/// `value_dim` gate, `a`/`b` the `n_v_heads` gate inputs. `out` (`value_dim`) receives the
/// gated-RMSNorm output, ready for `ssm_out`.
#[allow(clippy::too_many_arguments)]
pub fn linear_step(
    sh: &LinearShape,
    p: &LinearParams,
    eps: f32,
    st: &mut LinearState,
    qkv: &[f32],
    z: &[f32],
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
) {
    let (dk, dv, ks) = (sh.d_k, sh.d_v, sh.conv_kernel);
    let (kd, cd) = (sh.key_dim(), sh.conv_dim());
    let km1 = ks - 1;
    let mut x = vec![0f32; cd];
    for (c, xc) in x.iter_mut().enumerate() {
        let wc = &p.conv[c * ks..(c + 1) * ks];
        let hist = &mut st.conv[c * km1..(c + 1) * km1];
        let mut acc = wc[km1] * qkv[c];
        for (w, h) in wc.iter().zip(hist.iter()) {
            acc += w * h;
        }
        if km1 > 0 {
            hist.copy_within(1.., 0);
            hist[km1 - 1] = qkv[c];
        }
        *xc = silu(acc);
    }
    let ratio = sh.n_v_heads / sh.n_k_heads;
    let mut q = vec![0f32; dk];
    let mut k = vec![0f32; dk];
    let mut delta = vec![0f32; dv];
    for h in 0..sh.n_v_heads {
        let kh = h / ratio;
        q.copy_from_slice(&x[kh * dk..(kh + 1) * dk]);
        k.copy_from_slice(&x[kd + kh * dk..kd + (kh + 1) * dk]);
        l2norm(&mut q);
        l2norm(&mut k);
        q.iter_mut().for_each(|v| *v /= (dk as f32).sqrt());
        let v = &x[2 * kd + h * dv..2 * kd + (h + 1) * dv];
        let sp = {
            let t = a[h] + p.dt_bias[h];
            if t > 20.0 {
                t
            } else {
                t.exp().ln_1p()
            }
        };
        let alpha = (p.ssm_a[h] * sp).exp();
        let beta = 1.0 / (1.0 + (-b[h]).exp());
        let s = &mut st.s[h * dk * dv..(h + 1) * dk * dv];
        s.iter_mut().for_each(|e| *e *= alpha);
        for j in 0..dv {
            let kv: f32 = (0..dk).map(|i| s[i * dv + j] * k[i]).sum();
            delta[j] = beta * (v[j] - kv);
        }
        for i in 0..dk {
            for j in 0..dv {
                s[i * dv + j] += k[i] * delta[j];
            }
        }
        let oh = &mut out[h * dv..(h + 1) * dv];
        for (j, o) in oh.iter_mut().enumerate() {
            *o = (0..dk).map(|i| s[i * dv + j] * q[i]).sum();
        }
        let ms: f32 = oh.iter().map(|v| v * v).sum::<f32>() / dv as f32;
        let r = 1.0 / (ms + eps).sqrt();
        for (j, o) in oh.iter_mut().enumerate() {
            *o = *o * r * p.norm[j] * silu(z[h * dv + j]);
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::config::RopeStyle;
    use crate::testutil::SplitMix;
    use cautreo_kernels::scalar::Scalar;

    fn shape() -> LinearShape {
        LinearShape {
            n_k_heads: 2,
            n_v_heads: 4,
            d_k: 4,
            d_v: 5,
            conv_kernel: 3,
        }
    }

    fn params(sh: &LinearShape, rng: &mut SplitMix) -> LinearParams {
        LinearParams {
            conv: (0..sh.conv_dim() * sh.conv_kernel)
                .map(|_| rng.noise() * 0.6)
                .collect(),
            ssm_a: (0..sh.n_v_heads).map(|_| -(0.2 + rng.next_f32())).collect(),
            dt_bias: (0..sh.n_v_heads).map(|_| rng.noise() * 0.5).collect(),
            norm: (0..sh.d_v).map(|_| 1.0 + 0.2 * rng.noise()).collect(),
        }
    }

    pub(crate) type Seq = Vec<Vec<f32>>;

    /// Independent f64 reference over a WHOLE sequence: zero-padded conv computed per position from
    /// the raw inputs, state update written in matrix form `S' = (I - beta k k^T) alpha S + beta k v^T`.
    pub(crate) fn naive(
        sh: &LinearShape,
        p: &LinearParams,
        eps: f64,
        ins: (&Seq, &Seq, &Seq, &Seq),
    ) -> Vec<Vec<f64>> {
        let (qkv, z, a, b) = ins;
        let (dk, dv, ks, kd) = (sh.d_k, sh.d_v, sh.conv_kernel, sh.key_dim());
        let sil = |x: f64| x / (1.0 + (-x).exp());
        let mut states = vec![vec![vec![0f64; dv]; dk]; sh.n_v_heads];
        let mut outs = Vec::new();
        for t in 0..qkv.len() {
            let x: Vec<f64> = (0..sh.conv_dim())
                .map(|c| {
                    let mut acc = 0f64;
                    for j in 0..ks {
                        // tap j multiplies the input at time t - (ks-1) + j
                        let ti = t as isize - (ks as isize - 1) + j as isize;
                        if ti >= 0 {
                            acc += p.conv[c * ks + j] as f64 * qkv[ti as usize][c] as f64;
                        }
                    }
                    sil(acc)
                })
                .collect();
            let mut o_t = vec![0f64; sh.value_dim()];
            for h in 0..sh.n_v_heads {
                let kh = h * sh.n_k_heads / sh.n_v_heads;
                let nrm = |s: &[f64]| -> Vec<f64> {
                    let n = (s.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt();
                    s.iter().map(|v| v / n).collect()
                };
                let q: Vec<f64> = nrm(&x[kh * dk..(kh + 1) * dk])
                    .iter()
                    .map(|v| v / (dk as f64).sqrt())
                    .collect();
                let k = nrm(&x[kd + kh * dk..kd + (kh + 1) * dk]);
                let v = &x[2 * kd + h * dv..2 * kd + (h + 1) * dv];
                let tt = a[t][h] as f64 + p.dt_bias[h] as f64;
                let alpha = (p.ssm_a[h] as f64 * (1.0 + tt.exp()).ln()).exp();
                let beta = 1.0 / (1.0 + (-(b[t][h] as f64)).exp());
                let mut s_new = vec![vec![0f64; dv]; dk];
                for i in 0..dk {
                    for j in 0..dv {
                        let mut acc = beta * k[i] * v[j];
                        for l in 0..dk {
                            let m = if i == l { 1.0 } else { 0.0 } - beta * k[i] * k[l];
                            acc += m * alpha * states[h][l][j];
                        }
                        s_new[i][j] = acc;
                    }
                }
                states[h] = s_new;
                let o: Vec<f64> = (0..dv)
                    .map(|j| (0..dk).map(|i| states[h][i][j] * q[i]).sum())
                    .collect();
                let r = 1.0 / (o.iter().map(|v| v * v).sum::<f64>() / dv as f64 + eps).sqrt();
                for j in 0..dv {
                    o_t[h * dv + j] = o[j] * r * p.norm[j] as f64 * sil(z[t][h * dv + j] as f64);
                }
            }
            outs.push(o_t);
        }
        outs
    }

    fn rel(out: &[f32], want: &[f64]) -> f64 {
        let scale = want.iter().fold(1e-6f64, |m, x| m.max(x.abs()));
        out.iter()
            .zip(want)
            .fold(0f64, |m, (x, y)| m.max((*x as f64 - y).abs()))
            / scale
    }

    #[test]
    fn recurrent_matches_naive_full_sequence() {
        let sh = shape();
        let mut rng = SplitMix(5);
        let p = params(&sh, &mut rng);
        let n = 12;
        let mut gen = |d: usize| -> Seq {
            (0..n)
                .map(|_| (0..d).map(|_| rng.noise()).collect())
                .collect()
        };
        let (qkv, z, a, b) = (
            gen(sh.conv_dim()),
            gen(sh.value_dim()),
            gen(sh.n_v_heads),
            gen(sh.n_v_heads),
        );
        let eps = 1e-5f32;
        let want = naive(&sh, &p, eps as f64, (&qkv, &z, &a, &b));
        let mut st = LinearState::new(&sh);
        let mut out = vec![0f32; sh.value_dim()];
        for t in 0..n {
            linear_step(
                &sh, &p, eps, &mut st, &qkv[t], &z[t], &a[t], &b[t], &mut out,
            );
            let e = rel(&out, &want[t]);
            assert!(e <= 1e-4, "t={t} rel err {e}");
        }
        // Prefix recomputation from scratch agrees with the carried state at every length.
        for cut in [1usize, 5, 11] {
            let mut st2 = LinearState::new(&sh);
            for t in 0..=cut {
                linear_step(
                    &sh, &p, eps, &mut st2, &qkv[t], &z[t], &a[t], &b[t], &mut out,
                );
            }
            assert!(rel(&out, &want[cut]) <= 1e-4);
        }
    }

    #[test]
    fn history_changes_output() {
        let sh = shape();
        let mut rng = SplitMix(9);
        let p = params(&sh, &mut rng);
        let mut gen = |d: usize| -> Vec<f32> { (0..d).map(|_| rng.noise()).collect() };
        let (x0, x1, z, a, b) = (
            gen(sh.conv_dim()),
            gen(sh.conv_dim()),
            gen(sh.value_dim()),
            gen(4),
            gen(4),
        );
        let (mut s1, mut s2) = (LinearState::new(&sh), LinearState::new(&sh));
        let mut o1 = vec![0f32; sh.value_dim()];
        let mut o2 = o1.clone();
        linear_step(&sh, &p, 1e-5, &mut s1, &x0, &z, &a, &b, &mut o1);
        linear_step(&sh, &p, 1e-5, &mut s1, &x1, &z, &a, &b, &mut o1);
        linear_step(&sh, &p, 1e-5, &mut s2, &x1, &z, &a, &b, &mut o2);
        assert!(o1.iter().zip(&o2).any(|(x, y)| (x - y).abs() > 1e-3));
    }

    fn naive_window(
        s: &AttnShape,
        q: &[f32],
        ks: &Seq,
        vs: &Seq,
        upto: usize,
        w: usize,
    ) -> Vec<f64> {
        let hd = s.head_dim;
        let lo = (upto + 1).saturating_sub(w);
        let mut out = vec![0f64; s.n_heads * hd];
        for h in 0..s.n_heads {
            let kvh = h * s.n_kv_heads / s.n_heads;
            let lg: Vec<f64> = (lo..=upto)
                .map(|t| {
                    (0..hd)
                        .map(|i| q[h * hd + i] as f64 * ks[t][kvh * hd + i] as f64)
                        .sum::<f64>()
                        / (hd as f64).sqrt()
                })
                .collect();
            let m = lg.iter().cloned().fold(f64::MIN, f64::max);
            let ex: Vec<f64> = lg.iter().map(|l| (l - m).exp()).collect();
            let zs: f64 = ex.iter().sum();
            for (idx, t) in (lo..=upto).enumerate() {
                for i in 0..hd {
                    out[h * hd + i] += ex[idx] / zs * vs[t][kvh * hd + i] as f64;
                }
            }
        }
        out
    }

    #[test]
    fn sliding_window_matches_naive_masked_beyond_window() {
        let s = AttnShape {
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 8,
            rope_theta: 10000.0,
            rope_style: RopeStyle::NeoX,
            scale: None,
        };
        let n = 14;
        let mut rng = SplitMix(77);
        let mut gen = |d: usize| -> Seq {
            (0..n)
                .map(|_| (0..d).map(|_| rng.noise()).collect())
                .collect()
        };
        let (q, k, v) = (gen(s.q_dim()), gen(s.kv_dim()), gen(s.kv_dim()));
        for w in [1usize, 3, 5, 14, 40] {
            let (mut kc, mut vc) = (Vec::new(), Vec::new());
            for t in 0..n {
                kc.extend_from_slice(&k[t]);
                vc.extend_from_slice(&v[t]);
                let mut out = vec![0f32; s.q_dim()];
                attend_window(&Scalar, &s, &q[t], &kc, &vc, t + 1, w, &mut out);
                let want = naive_window(&s, &q[t], &k, &v, t, w);
                let err = out
                    .iter()
                    .zip(&want)
                    .fold(0f64, |m, (a, b)| m.max((*a as f64 - b).abs()));
                assert!(err <= 1e-5, "w={w} t={t} err {err}");
            }
        }
    }

    #[test]
    fn window_actually_masks() {
        let s = AttnShape {
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 2,
            rope_theta: 10000.0,
            rope_style: RopeStyle::NeoX,
            scale: None,
        };
        let (kc, vc) = (vec![0.0, 0.0, 0.0, 0.0], vec![1.0, 1.0, 5.0, 5.0]);
        let mut out = vec![0f32; 2];
        attend_window(&Scalar, &s, &[0.0, 0.0], &kc, &vc, 2, 1, &mut out);
        assert_eq!(out, vec![5.0, 5.0]);
        attend_window(&Scalar, &s, &[0.0, 0.0], &kc, &vc, 2, 2, &mut out);
        assert_eq!(out, vec![3.0, 3.0]);
    }
}
