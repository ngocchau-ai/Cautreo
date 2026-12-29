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
    /// V-head to K-head mapping when `n_v_heads > n_k_heads`. `false` (HF order): v-head `h` uses
    /// k-head `h / ratio` (repeat-interleave). `true` (llama.cpp Qwen3.5 converter, which reorders V
    /// heads so ggml can broadcast): k-head `h % n_k_heads`. Key `cautreo.linear_v_order`
    /// ("grouped" | "tiled"); default tiled for GGUF archs `qwen35`/`qwen35moe`, grouped otherwise.
    pub v_tiled: bool,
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
            let v_tiled = match src.meta("cautreo.linear_v_order") {
                None => matches!(a.as_str(), "qwen35" | "qwen35moe"),
                Some(MetaValue::Str(o)) if o == "tiled" => true,
                Some(MetaValue::Str(o)) if o == "grouped" => false,
                Some(o) => {
                    return Err(format!(
                        "`cautreo.linear_v_order` must be \"grouped\" or \"tiled\", got {o:?}"
                    ))
                }
            };
            let sh = LinearShape {
                v_tiled,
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
    k_cache: &[u16],
    v_cache: &[u16],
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
    /// Output gate `sigmoid(z)` instead of `silu(z)` (Qwen4 gated delta net).
    pub sigmoid_gate: bool,
}

/// Recurrent state of one linear layer for one sequence.
#[derive(Debug)]
pub struct LinearState {
    /// `[n_v_heads][d_k][d_v]`
    s: Vec<f32>,
    /// `[conv_dim][kernel - 1]`, oldest first
    conv: Vec<f32>,
}

impl Clone for LinearState {
    fn clone(&self) -> Self {
        Self { s: self.s.clone(), conv: self.conv.clone() }
    }
    /// Reuses the buffers (speculative decoding marks the state every step).
    fn clone_from(&mut self, o: &Self) {
        self.s.clone_from(&o.s);
        self.conv.clone_from(&o.conv);
    }
}

impl LinearState {
    /// Bytes held (recurrent matrix + conv history).
    pub fn bytes(&self) -> usize {
        (self.s.len() + self.conv.len()) * 4
    }
    /// Raw recurrent matrix (`[n_v_heads][d_k][d_v]`, f32 LE on disk) and conv history.
    pub fn parts(&self) -> (&[f32], &[f32]) {
        (&self.s, &self.conv)
    }
    /// Rebuilds a linear state from its two raw f32 buffers (state-file load).
    pub fn from_parts(s: Vec<f32>, conv: Vec<f32>) -> Self {
        LinearState { s, conv }
    }
    /// The state is written once here (not left to lazily-zeroed pages), so the first prefill
    /// does not pay the page faults inside its timed, parallel recurrence.
    pub fn new(sh: &LinearShape) -> Self {
        let mut s = Vec::with_capacity(sh.n_v_heads * sh.d_k * sh.d_v);
        s.resize(sh.n_v_heads * sh.d_k * sh.d_v, 0.0);
        prefault(&mut s);
        Self { s, conv: vec![0.0; sh.conv_dim() * (sh.conv_kernel - 1)] }
    }
}

/// `dst = src` for a session's linear states, copied by 4 threads (speculative decoding marks
/// and rolls back ~50 MB of recurrence per verify pass; one thread copies it at ~5 GB/s).
pub fn copy_states_par(dst: &mut Vec<Option<LinearState>>, src: &[Option<LinearState>]) {
    let same = dst.len() == src.len()
        && dst.iter().zip(src).all(|(a, b)| match (a, b) {
            (Some(a), Some(b)) => a.s.len() == b.s.len() && a.conv.len() == b.conv.len(),
            (None, None) => true,
            _ => false,
        });
    if !same {
        dst.clone_from(&src.to_vec());
        return;
    }
    struct P(*mut f32, *const f32, usize);
    // SAFETY: disjoint destination slices, each written by one chunk; sources are read only.
    unsafe impl Sync for P {}
    unsafe impl Send for P {}
    let mut jobs: Vec<P> = Vec::new();
    for (a, b) in dst.iter_mut().zip(src) {
        if let (Some(a), Some(b)) = (a.as_mut(), b.as_ref()) {
            jobs.push(P(a.s.as_mut_ptr(), b.s.as_ptr(), a.s.len()));
            jobs.push(P(a.conv.as_mut_ptr(), b.conv.as_ptr(), a.conv.len()));
        }
    }
    let th = 4usize;
    let jobs = &jobs;
    cautreo_kernels::parallel::run_chunks(th, &|ci| {
        for (i, j) in jobs.iter().enumerate() {
            if i % th == ci {
                // SAFETY: see `P`; lengths equal (checked above).
                unsafe { std::ptr::copy_nonoverlapping(j.1, j.0, j.2) };
            }
        }
    });
}

/// Touches every page of `v` (keeping it zero) so the kernel maps it now.
fn prefault(v: &mut [f32]) {
    for e in v.iter_mut().step_by(1024) {
        // SAFETY: `e` is a valid, exclusive reference.
        unsafe { std::ptr::write_volatile(e, 0.0) };
    }
}

#[allow(dead_code)]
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
    linear_step_th(sh, p, eps, st, qkv, z, a, b, out, 1)
}

/// Causal depthwise conv of `n` tokens (row-major `qkv` -> `x`, both `n x conv_dim`), SiLU
/// applied, history updated. Channel-major; per value the same sum in the same order as one
/// token at a time: `w[k-1]*x_t + w[0]*h_0 + ... + w[k-2]*h_{k-2}`.
fn conv_tokens(
    sh: &LinearShape,
    p: &LinearParams,
    hist: &mut [f32],
    chans: std::ops::Range<usize>,
    n: usize,
    qkv: &[f32],
    x: &mut [f32],
) {
    // Token-outer, channel-inner: rows of `qkv` and `x` are read and written in order. The
    // channel-outer order walks a column with a `cd * 4`-byte stride, so all its lines fall in
    // the same few cache sets and every access misses (measured: the conv alone took longer
    // than the whole recurrence at 64 tokens and 4x longer at 128). Per channel the sum is
    // still `w[k-1] * v` then `+= w[i] * in[t-k+1+i]` for i ascending, so results are identical.
    let (ks, cd) = (sh.conv_kernel, sh.conv_dim());
    let km1 = ks - 1;
    assert!(km1 <= 8, "conv kernel above 9 taps");
    let (c0, c1) = (chans.start, chans.end);
    if c0 >= c1 {
        return;
    }
    let w = c1 - c0;
    assert!(qkv.len() >= n * cd && x.len() >= n * cd && c1 <= cd && hist.len() >= c1 * km1);
    // weights transposed to [tap][channel] for the chunk, and the old history to [slot][channel]
    let mut wt = vec![0f32; ks * w];
    let mut ho = vec![0f32; km1 * w];
    for c in c0..c1 {
        for i in 0..ks {
            wt[i * w + c - c0] = p.conv[c * ks + i];
        }
        for j in 0..km1 {
            ho[j * w + c - c0] = hist[c * km1 + j];
        }
    }
    let wl = &wt[km1 * w..];
    let mut acc = vec![0f32; w];
    for t in 0..n {
        let v = &qkv[t * cd + c0..t * cd + c1];
        acc.iter_mut().zip(v).zip(wl).for_each(|((a, v), w)| *a = w * v);
        for i in 0..km1 {
            let wi = &wt[i * w..(i + 1) * w];
            // input of token t - km1 + i
            let m = t + i;
            let src = if m >= km1 { &qkv[(m - km1) * cd + c0..(m - km1) * cd + c1] } else { &ho[m * w..(m + 1) * w] };
            acc.iter_mut().zip(wi).zip(src).for_each(|((a, w), h)| *a += w * h);
        }
        x[t * cd + c0..t * cd + c1].iter_mut().zip(&acc).for_each(|(o, a)| *o = *a);
        cautreo_kernels::fast::silu_slice(&mut x[t * cd + c0..t * cd + c1]);
    }
    // new history: inputs of tokens n-km1 .. n-1
    for j in 0..km1 {
        let m = n + j;
        for c in c0..c1 {
            hist[c * km1 + j] = if m >= km1 { qkv[(m - km1) * cd + c] } else { ho[m * w + c - c0] };
        }
    }
}

#[cfg(test)]
/// Scratch of one head step.
struct HeadBuf {
    q: Vec<f32>,
    k: Vec<f32>,
    kv: Vec<f32>,
}

#[cfg(test)]
impl HeadBuf {
    fn new(sh: &LinearShape) -> Self {
        Self { q: vec![0.0; sh.d_k], k: vec![0.0; sh.d_k], kv: vec![0.0; sh.d_v] }
    }
}

#[cfg(test)]
/// One v-head of one token: state `s` (`d_k x d_v`) and output `oh` (`d_v`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn head_body(
    sh: &LinearShape,
    p: &LinearParams,
    eps: f32,
    h: usize,
    x: &[f32],
    z: &[f32],
    a: &[f32],
    b: &[f32],
    s: &mut [f32],
    oh: &mut [f32],
    hb: &mut HeadBuf,
) {
    let (dk, dv, kd, nv) = (sh.d_k, sh.d_v, sh.key_dim(), sh.n_v_heads);
    let kh = if sh.v_tiled { h % sh.n_k_heads } else { h / (nv / sh.n_k_heads) };
    let (q, k, kv) = (&mut hb.q, &mut hb.k, &mut hb.kv);
    q.copy_from_slice(&x[kh * dk..(kh + 1) * dk]);
    k.copy_from_slice(&x[kd + kh * dk..kd + (kh + 1) * dk]);
    l2norm(q);
    l2norm(k);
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
    // Row-major passes; per column j the sums still run over i = 0..dk in order, so this is the
    // same arithmetic as the column-wise form of the reference.
    kv.iter_mut().for_each(|e| *e = 0.0);
    for (i, row) in s.chunks_exact_mut(dv).enumerate() {
        let ki = k[i];
        for (e, r) in kv.iter_mut().zip(row.iter_mut()) {
            *r *= alpha;
            *e += *r * ki;
        }
    }
    for (e, vj) in kv.iter_mut().zip(v) {
        *e = beta * (vj - *e); // delta
    }
    oh.iter_mut().for_each(|e| *e = 0.0);
    for (i, row) in s.chunks_exact_mut(dv).enumerate() {
        let (ki, qi) = (k[i], q[i]);
        for ((r, d), o) in row.iter_mut().zip(kv.iter()).zip(oh.iter_mut()) {
            *r += ki * d;
            *o += *r * qi;
        }
    }
    let ms: f32 = oh.iter().map(|v| v * v).sum::<f32>() / dv as f32;
    let r = 1.0 / (ms + eps).sqrt();
    for (j, o) in oh.iter_mut().enumerate() {
        *o = *o * r * p.norm[j] * silu(z[h * dv + j]);
    }
}

#[cfg(test)]
/// `head_body` compiled for AVX2 (wider vectors only: no fused multiply-adds are formed, so the
/// result is bit-identical to the baseline build).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn head_avx2(
    sh: &LinearShape,
    p: &LinearParams,
    eps: f32,
    h: usize,
    x: &[f32],
    z: &[f32],
    a: &[f32],
    b: &[f32],
    s: &mut [f32],
    oh: &mut [f32],
    hb: &mut HeadBuf,
) {
    head_body(sh, p, eps, h, x, z, a, b, s, oh, hb)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn head(
    sh: &LinearShape,
    p: &LinearParams,
    eps: f32,
    h: usize,
    x: &[f32],
    z: &[f32],
    a: &[f32],
    b: &[f32],
    s: &mut [f32],
    oh: &mut [f32],
    hb: &mut HeadBuf,
) {
    #[cfg(target_arch = "x86_64")]
    {
        static AVX2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *AVX2.get_or_init(|| is_x86_feature_detected!("avx2")) {
            // SAFETY: AVX2 detected.
            return unsafe { head_avx2(sh, p, eps, h, x, z, a, b, s, oh, hb) };
        }
    }
    head_body(sh, p, eps, h, x, z, a, b, s, oh, hb)
}

/// Columns of the state handled together by `head_seq`: a `d_k x JB` block (16 KiB for
/// `d_k = 128`) stays in L1 through all tokens.
const JB: usize = 32;

/// Per-token values of one v-head that do not depend on the state.
struct SeqBuf {
    q: Vec<f32>,
    k: Vec<f32>,
    al: Vec<f32>,
    be: Vec<f32>,
}

/// One v-head through `n` tokens. Each state column `j` only ever meets column `j` of the
/// delta and of the output, so the columns are processed in L1-sized blocks across all tokens;
/// per column the sums run over `i = 0..d_k` in the same order as `head_body`, and the final
/// gated RMSNorm runs over the whole row afterwards, so the result is bit-identical to `n` calls
/// of `head_body`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn head_seq_body(
    sh: &LinearShape,
    p: &LinearParams,
    eps: f32,
    h: usize,
    n: usize,
    x: &[f32],
    z: &[f32],
    a: &[f32],
    b: &[f32],
    s: &mut [f32],
    out: &mut [f32],
    sb: &mut SeqBuf,
) {
    let (dk, dv, kd, nv, cd, vd) =
        (sh.d_k, sh.d_v, sh.key_dim(), sh.n_v_heads, sh.conv_dim(), sh.value_dim());
    let kh = if sh.v_tiled { h % sh.n_k_heads } else { h / (nv / sh.n_k_heads) };
    sb.q.resize(n * dk, 0.0);
    sb.k.resize(n * dk, 0.0);
    sb.al.resize(n, 0.0);
    sb.be.resize(n, 0.0);
    for t in 0..n {
        let xt = &x[t * cd..(t + 1) * cd];
        let q = &mut sb.q[t * dk..(t + 1) * dk];
        q.copy_from_slice(&xt[kh * dk..(kh + 1) * dk]);
        l2norm(q);
        q.iter_mut().for_each(|v| *v /= (dk as f32).sqrt());
        let k = &mut sb.k[t * dk..(t + 1) * dk];
        k.copy_from_slice(&xt[kd + kh * dk..kd + (kh + 1) * dk]);
        l2norm(k);
        let sp = {
            let u = a[t * nv + h] + p.dt_bias[h];
            if u > 20.0 {
                u
            } else {
                u.exp().ln_1p()
            }
        };
        sb.al[t] = (p.ssm_a[h] * sp).exp();
        sb.be[t] = 1.0 / (1.0 + (-b[t * nv + h]).exp());
    }
    let mut jb = 0;
    while jb < dv {
        let w = (dv - jb).min(JB);
        #[cfg(target_arch = "x86_64")]
        if w == JB && simd512() {
            // SAFETY: AVX-512F detected; all slices are bounds-checked by the asserts inside.
            unsafe { block32_avx512(dk, dv, cd, vd, kd, h, jb, n, x, s, out, sb) };
            jb += w;
            continue;
        }
        #[cfg(target_arch = "x86_64")]
        if w == JB && simd256() {
            // SAFETY: AVX2 detected; the asserts inside bound every pointer.
            unsafe { block32_avx2(dk, dv, cd, vd, kd, h, jb, n, x, s, out, sb) };
            jb += w;
            continue;
        }
        for t in 0..n {
            let (q, k) = (&sb.q[t * dk..(t + 1) * dk], &sb.k[t * dk..(t + 1) * dk]);
            let (alpha, beta) = (sb.al[t], sb.be[t]);
            let v = &x[t * cd + 2 * kd + h * dv + jb..][..w];
            let mut kv = [0f32; JB];
            let kv = &mut kv[..w];
            for i in 0..dk {
                let ki = k[i];
                let row = &mut s[i * dv + jb..][..w];
                for (e, r) in kv.iter_mut().zip(row.iter_mut()) {
                    *r *= alpha;
                    *e += *r * ki;
                }
            }
            for (e, vj) in kv.iter_mut().zip(v) {
                *e = beta * (vj - *e);
            }
            let mut o = [0f32; JB];
            let o = &mut o[..w];
            for i in 0..dk {
                let (ki, qi) = (k[i], q[i]);
                let row = &mut s[i * dv + jb..][..w];
                for ((r, d), oo) in row.iter_mut().zip(kv.iter()).zip(o.iter_mut()) {
                    *r += ki * d;
                    *oo += *r * qi;
                }
            }
            out[t * vd + h * dv + jb..][..w].copy_from_slice(o);
        }
        jb += w;
    }
    for t in 0..n {
        let oh = &mut out[t * vd + h * dv..][..dv];
        let ms: f32 = oh.iter().map(|v| v * v).sum::<f32>() / dv as f32;
        let r = 1.0 / (ms + eps).sqrt();
        let zt = &z[t * vd + h * dv..][..dv];
        let mut gz = vec![0f32; dv];
        if p.sigmoid_gate {
            cautreo_kernels::fast::sigm_slice(zt, &mut gz);
        } else {
            gz.copy_from_slice(zt);
            cautreo_kernels::fast::silu_slice(&mut gz);
        }
        for (j, o) in oh.iter_mut().enumerate() {
            *o = *o * r * p.norm[j] * gz[j];
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn simd512() -> bool {
    static L: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *L.get_or_init(|| {
        std::env::var_os("CAUTREO_LIN_SIMD").is_none_or(|v| v != "0") && is_x86_feature_detected!("avx512f")
    })
}

/// AVX2 is used for the linear-attention block loop when AVX-512 is absent.
#[cfg(target_arch = "x86_64")]
fn simd256() -> bool {
    static L: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *L.get_or_init(|| {
        std::env::var_os("CAUTREO_LIN_SIMD").is_none_or(|v| v != "0") && is_x86_feature_detected!("avx2")
    })
}

/// One 32-column block of one head through all `n` tokens, the same arithmetic as the generic
/// block loop of `head_seq_body` (separate multiplies and adds, sums over `i` in order). The
/// decayed row `alpha * r` is recomputed in the second pass instead of being stored in the
/// first, which gives the same rounded value.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn block32_avx512(
    dk: usize,
    dv: usize,
    cd: usize,
    vd: usize,
    kd: usize,
    h: usize,
    jb: usize,
    n: usize,
    x: &[f32],
    s: &mut [f32],
    out: &mut [f32],
    sb: &SeqBuf,
) {
    use std::arch::x86_64::*;
    assert!(jb + JB <= dv && s.len() >= dk * dv && sb.q.len() >= n * dk && sb.k.len() >= n * dk);
    assert!(sb.al.len() >= n && sb.be.len() >= n && x.len() >= n * cd && out.len() >= n * vd);
    assert!(2 * kd + h * dv + jb + JB <= cd && h * dv + jb + JB <= vd);
    // SAFETY: the asserts above keep every pointer below inside its slice.
    unsafe {
        let sp = s.as_mut_ptr().add(jb);
        for t in 0..n {
            let (q, k) = (sb.q.as_ptr().add(t * dk), sb.k.as_ptr().add(t * dk));
            let (al, be) = (_mm512_set1_ps(sb.al[t]), _mm512_set1_ps(sb.be[t]));
            let (mut e0, mut e1) = (_mm512_setzero_ps(), _mm512_setzero_ps());
            for i in 0..dk {
                let row = sp.add(i * dv);
                let ki = _mm512_set1_ps(*k.add(i));
                let r0 = _mm512_mul_ps(_mm512_loadu_ps(row), al);
                let r1 = _mm512_mul_ps(_mm512_loadu_ps(row.add(16)), al);
                e0 = _mm512_add_ps(e0, _mm512_mul_ps(r0, ki));
                e1 = _mm512_add_ps(e1, _mm512_mul_ps(r1, ki));
            }
            let v = x.as_ptr().add(t * cd + 2 * kd + h * dv + jb);
            let d0 = _mm512_mul_ps(be, _mm512_sub_ps(_mm512_loadu_ps(v), e0));
            let d1 = _mm512_mul_ps(be, _mm512_sub_ps(_mm512_loadu_ps(v.add(16)), e1));
            let (mut o0, mut o1) = (_mm512_setzero_ps(), _mm512_setzero_ps());
            for i in 0..dk {
                let row = sp.add(i * dv);
                let (ki, qi) = (_mm512_set1_ps(*k.add(i)), _mm512_set1_ps(*q.add(i)));
                let r0 = _mm512_add_ps(_mm512_mul_ps(_mm512_loadu_ps(row), al), _mm512_mul_ps(ki, d0));
                let r1 = _mm512_add_ps(_mm512_mul_ps(_mm512_loadu_ps(row.add(16)), al), _mm512_mul_ps(ki, d1));
                _mm512_storeu_ps(row, r0);
                _mm512_storeu_ps(row.add(16), r1);
                o0 = _mm512_add_ps(o0, _mm512_mul_ps(r0, qi));
                o1 = _mm512_add_ps(o1, _mm512_mul_ps(r1, qi));
            }
            let op = out.as_mut_ptr().add(t * vd + h * dv + jb);
            _mm512_storeu_ps(op, o0);
            _mm512_storeu_ps(op.add(16), o1);
        }
    }
}

/// One 32-column block of one head through all `n` tokens with AVX2 (8 lanes x 4), the same
/// arithmetic as `block32_avx512`: separate multiplies and adds, sums over `i` in order, so
/// the bits equal the scalar block loop of `head_seq_body`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn block32_avx2(
    dk: usize,
    dv: usize,
    cd: usize,
    vd: usize,
    kd: usize,
    h: usize,
    jb: usize,
    n: usize,
    x: &[f32],
    s: &mut [f32],
    out: &mut [f32],
    sb: &SeqBuf,
) {
    use std::arch::x86_64::*;
    assert!(jb + JB <= dv && s.len() >= dk * dv && sb.q.len() >= n * dk && sb.k.len() >= n * dk);
    assert!(sb.al.len() >= n && sb.be.len() >= n && x.len() >= n * cd && out.len() >= n * vd);
    assert!(2 * kd + h * dv + jb + JB <= cd && h * dv + jb + JB <= vd);
    // SAFETY: the asserts above keep every pointer below inside its slice.
    unsafe {
        let sp = s.as_mut_ptr().add(jb);
        for t in 0..n {
            let (q, k) = (sb.q.as_ptr().add(t * dk), sb.k.as_ptr().add(t * dk));
            let (al, be) = (_mm256_set1_ps(sb.al[t]), _mm256_set1_ps(sb.be[t]));
            let mut e = [_mm256_setzero_ps(); 4];
            for i in 0..dk {
                let row = sp.add(i * dv);
                let ki = _mm256_set1_ps(*k.add(i));
                for u in 0..4 {
                    let r = _mm256_mul_ps(_mm256_loadu_ps(row.add(8 * u)), al);
                    e[u] = _mm256_add_ps(e[u], _mm256_mul_ps(r, ki));
                }
            }
            let v = x.as_ptr().add(t * cd + 2 * kd + h * dv + jb);
            let mut d = [_mm256_setzero_ps(); 4];
            for u in 0..4 {
                d[u] = _mm256_mul_ps(be, _mm256_sub_ps(_mm256_loadu_ps(v.add(8 * u)), e[u]));
            }
            let mut o = [_mm256_setzero_ps(); 4];
            for i in 0..dk {
                let row = sp.add(i * dv);
                let (ki, qi) = (_mm256_set1_ps(*k.add(i)), _mm256_set1_ps(*q.add(i)));
                for u in 0..4 {
                    let r = _mm256_add_ps(
                        _mm256_mul_ps(_mm256_loadu_ps(row.add(8 * u)), al),
                        _mm256_mul_ps(ki, d[u]),
                    );
                    _mm256_storeu_ps(row.add(8 * u), r);
                    o[u] = _mm256_add_ps(o[u], _mm256_mul_ps(r, qi));
                }
            }
            let op = out.as_mut_ptr().add(t * vd + h * dv + jb);
            for u in 0..4 {
                _mm256_storeu_ps(op.add(8 * u), o[u]);
            }
        }
    }
}

/// `head_seq_body` with AVX-512F enabled: wider vectors only; no multiply-add is fused, so the
/// result is bit-identical to the baseline build.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn head_seq_avx512(
    sh: &LinearShape,
    p: &LinearParams,
    eps: f32,
    h: usize,
    n: usize,
    x: &[f32],
    z: &[f32],
    a: &[f32],
    b: &[f32],
    s: &mut [f32],
    out: &mut [f32],
    sb: &mut SeqBuf,
) {
    head_seq_body(sh, p, eps, h, n, x, z, a, b, s, out, sb)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn head_seq_avx2(
    sh: &LinearShape,
    p: &LinearParams,
    eps: f32,
    h: usize,
    n: usize,
    x: &[f32],
    z: &[f32],
    a: &[f32],
    b: &[f32],
    s: &mut [f32],
    out: &mut [f32],
    sb: &mut SeqBuf,
) {
    head_seq_body(sh, p, eps, h, n, x, z, a, b, s, out, sb)
}

#[allow(clippy::too_many_arguments)]
fn head_seq(
    sh: &LinearShape,
    p: &LinearParams,
    eps: f32,
    h: usize,
    n: usize,
    x: &[f32],
    z: &[f32],
    a: &[f32],
    b: &[f32],
    s: &mut [f32],
    out: &mut [f32],
    sb: &mut SeqBuf,
) {
    #[cfg(target_arch = "x86_64")]
    {
        static LVL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let lvl = *LVL.get_or_init(|| {
            if std::env::var_os("CAUTREO_LIN_SIMD").is_some_and(|v| v == "0") {
                0
            } else if is_x86_feature_detected!("avx512f") {
                2
            } else if is_x86_feature_detected!("avx2") {
                1
            } else {
                0
            }
        });
        // SAFETY: the feature was detected at run time.
        match lvl {
            2 => return unsafe { head_seq_avx512(sh, p, eps, h, n, x, z, a, b, s, out, sb) },
            1 => return unsafe { head_seq_avx2(sh, p, eps, h, n, x, z, a, b, s, out, sb) },
            _ => {}
        }
    }
    head_seq_body(sh, p, eps, h, n, x, z, a, b, s, out, sb)
}

struct Ptr(*mut f32, *mut f32);
// SAFETY: users touch disjoint per-head (or per-channel-range) slices only (see the callers).
unsafe impl Sync for Ptr {}

/// `linear_step` with the v-heads spread over `th` pool threads. Every head owns its own slice of
/// the state and of `out`, and the per-head arithmetic is the same in the same order, so the
/// result is bit-identical for any `th`.
#[allow(clippy::too_many_arguments)]
pub fn linear_step_th(
    sh: &LinearShape,
    p: &LinearParams,
    eps: f32,
    st: &mut LinearState,
    qkv: &[f32],
    z: &[f32],
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    th: usize,
) {
    linear_prefill(sh, p, eps, st, 1, qkv, z, a, b, out, th)
}

/// `n` consecutive tokens (row-major `qkv`, `z`, `a`, `b`, `out`), bit-identical to `n` calls of
/// `linear_step`. The conv runs first, split over channel ranges; then each pool thread takes a
/// fixed set of heads through all `n` tokens (`head_seq`).
#[allow(clippy::too_many_arguments)]
pub fn linear_prefill(
    sh: &LinearShape,
    p: &LinearParams,
    eps: f32,
    st: &mut LinearState,
    n: usize,
    qkv: &[f32],
    z: &[f32],
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    th: usize,
) {
    linear_prefill_from(sh, p, eps, None, st, n, qkv, z, a, b, out, th)
}

/// `linear_prefill` that starts from the state `from` and writes the new one into `st` (whatever
/// `st` held is overwritten); `from` stays untouched, so a speculative step needs no copy of the
/// state beforehand. Each head is copied right before it is stepped, while it is in cache.
#[allow(clippy::too_many_arguments)]
pub fn linear_prefill_from(
    sh: &LinearShape,
    p: &LinearParams,
    eps: f32,
    from: Option<&LinearState>,
    st: &mut LinearState,
    n: usize,
    qkv: &[f32],
    z: &[f32],
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    th: usize,
) {
    let (dk, dv, cd, vd, nv) = (sh.d_k, sh.d_v, sh.conv_dim(), sh.value_dim(), sh.n_v_heads);
    assert!(qkv.len() >= n * cd && z.len() >= n * vd && a.len() >= n * nv && b.len() >= n * nv);
    assert!(out.len() >= n * vd && st.s.len() == nv * dk * dv);
    thread_local! {
        /// Conv output scratch, kept across calls so its pages are mapped once.
        static XBUF: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    if let Some(f) = from {
        assert!(f.s.len() == st.s.len() && f.conv.len() == st.conv.len());
        st.conv.copy_from_slice(&f.conv);
    }
    let mut x = XBUF.with(|b| std::mem::take(&mut *b.borrow_mut()));
    if x.len() < n * cd {
        x.resize(n * cd, 0.0);
    }
    let _t0 = std::time::Instant::now();
    let km1 = sh.conv_kernel - 1;
    // Small steps (decode) are not worth waking the pool for the conv.
    let tc = if n * cd >= 1 << 15 { th.max(1) } else { 1 };
    {
        let _sp2 = crate::prof::span2(4);
        let xp = Ptr(x.as_mut_ptr(), st.conv.as_mut_ptr());
        let xp = &xp;
        cautreo_kernels::parallel::run_chunks(tc, &|ci| {
            let (c0, c1) = (cd * ci / tc, cd * (ci + 1) / tc);
            // SAFETY: chunk ci writes x[t*cd + c] and conv[c*km1..] for c in c0..c1 only.
            let xs = unsafe { std::slice::from_raw_parts_mut(xp.0, n * cd) };
            let hs = unsafe { std::slice::from_raw_parts_mut(xp.1, cd * km1) };
            conv_tokens(sh, p, hs, c0..c1, n, qkv, xs);
        });
    }
    LINPROF[0].fetch_add(_t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    let _t1 = std::time::Instant::now();
    let th = th.clamp(1, nv);
    let ptr = Ptr(st.s.as_mut_ptr(), out.as_mut_ptr());
    let (ptr, xr) = (&ptr, &x[..n * cd]);
    let _sp2h = crate::prof::span2(5);
    cautreo_kernels::parallel::run_chunks(th, &|ci| {
        let mut sb = SeqBuf { q: Vec::new(), k: Vec::new(), al: Vec::new(), be: Vec::new() };
        for h in (ci..nv).step_by(th) {
            // SAFETY: head h is handled by one chunk only; it touches s[h*dk*dv..][..dk*dv] and,
            // per token t, out[t*vd + h*dv..][..dv], disjoint from every other head.
            let s = unsafe { std::slice::from_raw_parts_mut(ptr.0.add(h * dk * dv), dk * dv) };
            let o = unsafe { std::slice::from_raw_parts_mut(ptr.1, n * vd) };
            if let Some(f) = from {
                s.copy_from_slice(&f.s[h * dk * dv..(h + 1) * dk * dv]);
            }
            head_seq(sh, p, eps, h, n, xr, z, a, b, s, o, &mut sb);
        }
    });
    drop(_sp2h);
    LINPROF[1].fetch_add(_t1.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    XBUF.with(|b| *b.borrow_mut() = x);
}

/// Profiling: ns in conv / head recurrence.
pub static LINPROF: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::config::RopeStyle;
    use crate::testutil::SplitMix;
    use cautreo_kernels::scalar::Scalar;

    fn shape() -> LinearShape {
        LinearShape {
            v_tiled: false,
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
            sigmoid_gate: false,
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
    fn threaded_linear_step_is_bit_identical() {
        let sh = LinearShape { n_v_heads: 8, ..shape() };
        let mut rng = SplitMix(21);
        let p = params(&sh, &mut rng);
        let mut gen = |d: usize| -> Vec<f32> { (0..d).map(|_| rng.noise()).collect() };
        let steps: Vec<_> = (0..6)
            .map(|_| (gen(sh.conv_dim()), gen(sh.value_dim()), gen(8), gen(8)))
            .collect();
        let run = |th: usize| {
            let mut st = LinearState::new(&sh);
            let mut outs = Vec::new();
            for (x, z, a, b) in &steps {
                let mut o = vec![0f32; sh.value_dim()];
                linear_step_th(&sh, &p, 1e-5, &mut st, x, z, a, b, &mut o, th);
                outs.push(o);
            }
            (outs, st.s)
        };
        let want = run(1);
        for th in [2, 3, 8, 16] {
            assert_eq!(run(th), want, "th {th}");
        }
    }

    /// Per-token reference: conv for one token, then `head` (the original one-token body) for
    /// every head.
    fn tokenwise(sh: &LinearShape, p: &LinearParams, st: &mut LinearState, qkv: &[f32], z: &[f32], a: &[f32], b: &[f32], out: &mut [f32]) {
        let (dk, dv, cd, nv) = (sh.d_k, sh.d_v, sh.conv_dim(), sh.n_v_heads);
        let mut x = vec![0f32; cd];
        conv_tokens(sh, p, &mut st.conv, 0..cd, 1, qkv, &mut x);
        let mut hb = HeadBuf::new(sh);
        for h in 0..nv {
            let s = &mut st.s[h * dk * dv..(h + 1) * dk * dv];
            head(sh, p, 1e-5, h, &x, z, a, b, s, &mut out[h * dv..(h + 1) * dv], &mut hb);
        }
    }

    #[test]
    fn blocked_prefill_matches_tokenwise_reference() {
        for (dk, dv, nv, nk, n) in [(4usize, 5usize, 4usize, 2usize, 7usize), (9, 70, 6, 3, 11), (16, 64, 4, 2, 33), (8, 32, 2, 1, 1)] {
            let sh = LinearShape { d_k: dk, d_v: dv, n_v_heads: nv, n_k_heads: nk, ..shape() };
            let mut rng = SplitMix(31 + dv as u64);
            let p = params(&sh, &mut rng);
            let mut gen = |d: usize| -> Vec<f32> { (0..d).map(|_| rng.noise()).collect() };
            let (cd, vd) = (sh.conv_dim(), sh.value_dim());
            let (qkv, z, a, b) = (gen(n * cd), gen(n * vd), gen(n * nv), gen(n * nv));
            let mut st = LinearState::new(&sh);
            let mut want = vec![0f32; n * vd];
            for t in 0..n {
                tokenwise(&sh, &p, &mut st, &qkv[t * cd..][..cd], &z[t * vd..][..vd], &a[t * nv..][..nv], &b[t * nv..][..nv], &mut want[t * vd..][..vd]);
            }
            for th in [1usize, 3, 4] {
                let mut s2 = LinearState::new(&sh);
                let mut got = vec![0f32; n * vd];
                linear_prefill(&sh, &p, 1e-5, &mut s2, n, &qkv, &z, &a, &b, &mut got, th);
                assert!(got.iter().zip(&want).all(|(x, y)| x.to_bits() == y.to_bits()), "out dv {dv} th {th}");
                assert!(s2.s.iter().zip(&st.s).all(|(x, y)| x.to_bits() == y.to_bits()), "state dv {dv} th {th}");
                assert_eq!(s2.conv, st.conv, "conv dv {dv} th {th}");
            }
            // the same tokens in uneven pieces (some shorter than the conv history)
            for th in [1usize, 4] {
                let mut s3 = LinearState::new(&sh);
                let mut got = vec![0f32; n * vd];
                let mut t0 = 0;
                for (i, len) in [1usize, 2, 5, 1, 3, 40].iter().cycle().enumerate() {
                    if t0 >= n || i > 64 {
                        break;
                    }
                    let m = (*len).min(n - t0);
                    linear_prefill(&sh, &p, 1e-5, &mut s3, m, &qkv[t0 * cd..], &z[t0 * vd..], &a[t0 * nv..], &b[t0 * nv..], &mut got[t0 * vd..], th);
                    t0 += m;
                }
                assert!(got.iter().zip(&want).all(|(x, y)| x.to_bits() == y.to_bits()), "pieces out dv {dv} th {th}");
                assert_eq!(s3.conv, st.conv, "pieces conv dv {dv} th {th}");
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_prefill_real_shape() {
        let sh = LinearShape { d_k: 128, d_v: 128, n_v_heads: 32, n_k_heads: 16, conv_kernel: 4, v_tiled: false };
        let mut rng = SplitMix(5);
        let p = params(&sh, &mut rng);
        let n = 64;
        let mut gen = |d: usize| -> Vec<f32> { (0..d).map(|_| rng.noise()).collect() };
        let (cd, vd, nv) = (sh.conv_dim(), sh.value_dim(), sh.n_v_heads);
        let (qkv, z, a, b) = (gen(n * cd), gen(n * vd), gen(n * nv), gen(n * nv));
        for th in [1usize, 4] {
            let mut st = LinearState::new(&sh);
            let mut o = vec![0f32; n * vd];
            for rep in 0..4 {
                let t0 = std::time::Instant::now();
                linear_prefill(&sh, &p, 1e-5, &mut st, n, &qkv, &z, &a, &b, &mut o, th);
                eprintln!("th {th} rep {rep}: {:.2}ms", t0.elapsed().as_secs_f64() * 1e3);
            }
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
                crate::attention::kv_push(&mut kc, &k[t]);
                crate::attention::kv_push(&mut vc, &v[t]);
                let mut out = vec![0f32; s.q_dim()];
                attend_window(&Scalar, &s, &q[t], &kc, &vc, t + 1, w, &mut out);
                let want = naive_window(&s, &q[t], &k, &v, t, w);
                let err = out
                    .iter()
                    .zip(&want)
                    .fold(0f64, |m, (a, b)| m.max((*a as f64 - b).abs()));
                // the f16 cache rounds K and V to 11 significant bits
                assert!(err <= 2e-3, "w={w} t={t} err {err}");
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
        let (mut kc, mut vc) = (Vec::new(), Vec::new());
        crate::attention::kv_push(&mut kc, &[0.0, 0.0, 0.0, 0.0]);
        crate::attention::kv_push(&mut vc, &[1.0, 1.0, 5.0, 5.0]);
        let mut out = vec![0f32; 2];
        attend_window(&Scalar, &s, &[0.0, 0.0], &kc, &vc, 2, 1, &mut out);
        assert_eq!(out, vec![5.0, 5.0]);
        attend_window(&Scalar, &s, &[0.0, 0.0], &kc, &vc, 2, 2, &mut out);
        assert_eq!(out, vec![3.0, 3.0]);
    }
}
