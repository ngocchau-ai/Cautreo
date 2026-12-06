//! Generic pre-norm decoder (RMSNorm, RoPE, GQA, SwiGLU; optional qk-norm, qkv bias, tied
//! embeddings) driven by a `ModelSource`. All matmuls go through `&dyn Backend`.
//!
//! `State` (a contract trait with no methods) cannot be downcast, so the KV cache is not stored
//! in the state object itself. Each model owns a registry `address of state -> KvCache`; the
//! state handed out by `new_state` is a small handle whose heap address is the key (and whose
//! `Drop` frees the entry). `forward` recovers the key from the `&mut dyn State` data pointer.
//! No `unsafe`, no contract change. A foreign or forged state is rejected with an error.
use crate::attention::{attend, rope_heads, AttnShape};
use crate::config::{
    arch_name, config_from_source, rope_style_from_source, scalars_from_source, Scalars,
};
use crate::layers::{
    attend_window, linear_step, AttnKind, LayerPlan, LinearParams, LinearShape, LinearState,
};
use crate::moe::{moe_ffn, ExpertStore, MoeLayer};
use crate::rope::{rope_heads_ext, RopeParams};
use crate::{Model, ModelConfig, State};
use cautreo_formats::{MetaValue, ModelSource, TensorInfo};
use cautreo_kernels::{dequant_row, Backend};
use cautreo_tensor::WeightView;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, Mutex};

/// Per-position callback: (index within the call's tokens, logits, final hidden state after the
/// output norm and before the lm head).
type EachHFn<'a> = dyn FnMut(usize, &[f32], &[f32]) + 'a;

const DEFAULT_PREFILL_BATCH: usize = 64;

struct FullAttn {
    wq: TensorInfo,
    wk: TensorInfo,
    wv: TensorInfo,
    wo: TensorInfo,
    bq: Option<Vec<f32>>,
    bk: Option<Vec<f32>>,
    bv: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    /// `wq` has `2 * q_dim` rows, per head `[q (head_dim), gate (head_dim)]` (Qwen3.5 output gate).
    out_gate: bool,
}

/// Gated DeltaNet weights (tensor names: see `layers` module docs).
struct LinAttn {
    qkv: TensorInfo,
    gate: TensorInfo,
    alpha: TensorInfo,
    beta: TensorInfo,
    out: TensorInfo,
    params: LinearParams,
}

enum Attn {
    Full(FullAttn),
    Linear(LinAttn),
}

struct Layer {
    attn_norm: Vec<f32>,
    kind: AttnKind,
    attn: Attn,
    ffn_norm: Vec<f32>,
    ffn: Ffn,
}

#[allow(clippy::large_enum_variant)] // a handful of layers; boxing buys nothing
enum Ffn {
    Dense {
        gate: TensorInfo,
        up: TensorInfo,
        down: TensorInfo,
    },
    Moe(MoeLayer),
}

#[derive(Default)]
struct KvCache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    /// Recurrent state of linear-attention layers (`None` for KV layers).
    lin: Vec<Option<LinearState>>,
    len: usize,
}

type Registry = Mutex<HashMap<usize, KvCache>>;

/// Opaque per-sequence handle returned by `DecoderModel::new_state`.
pub struct DecoderState {
    key: usize,
    reg: Arc<Registry>,
}

impl State for DecoderState {}

impl Drop for DecoderState {
    fn drop(&mut self) {
        if let Ok(mut m) = self.reg.lock() {
            m.remove(&self.key);
        }
    }
}

pub struct DecoderModel<S: ModelSource + Send + Sync> {
    src: S,
    cfg: ModelConfig,
    shape: AttnShape,
    rope: RopeParams,
    scalars: Scalars,
    plan: LayerPlan,
    be: Box<dyn Backend>,
    embd: TensorInfo,
    out_norm: Vec<f32>,
    output: Option<TensorInfo>,
    layers: Vec<Layer>,
    /// Row-block split weights (`cautreo.split.<name>`): name -> (output rows, sub-tensor).
    splits: Splits,
    experts: ExpertStore,
    prefill_batch: usize,
    reg: Arc<Registry>,
}

pub(crate) fn find<'a>(src: &'a dyn ModelSource, name: &str) -> Option<&'a TensorInfo> {
    src.tensors().iter().find(|t| t.name == name)
}

/// `cautreo.norm_weight_offset`: added to the stored weight of the model-level RMSNorms
/// (input / post-attention / final / q / k). Qwen3-Next style zero-centred norms use 1.0
/// (`(1 + w) * x_normed`). The linear-attention gated norm is NOT offset.
fn norm_weight_offset(src: &dyn ModelSource) -> Result<f32, String> {
    match src.meta("cautreo.norm_weight_offset") {
        None => Ok(0.0),
        Some(cautreo_formats::MetaValue::Float(v)) => Ok(*v as f32),
        Some(cautreo_formats::MetaValue::Int(v)) => Ok(*v as f32),
        Some(o) => Err(format!(
            "`cautreo.norm_weight_offset` is not a number: {o:?}"
        )),
    }
}

fn add_offset(w: &mut [f32], off: f32) {
    if off != 0.0 {
        w.iter_mut().for_each(|v| *v += off);
    }
}

fn load_vec(src: &dyn ModelSource, name: &str, n: usize) -> Result<Vec<f32>, String> {
    let t = find(src, name).ok_or_else(|| format!("missing tensor `{name}`"))?;
    if t.shape.iter().product::<usize>() != n {
        return Err(format!(
            "tensor `{name}` has shape {:?}, want {n} elements",
            t.shape
        ));
    }
    let bytes = src.tensor_bytes(t).map_err(|e| format!("`{name}`: {e}"))?;
    let mut out = vec![0f32; n];
    if t.dtype.bytes_for(n) != Some(bytes.len()) {
        return Err(format!("tensor `{name}` byte length mismatch"));
    }
    dequant_row(t.dtype, bytes, &mut out);
    Ok(out)
}

pub(crate) fn load_mat(
    src: &dyn ModelSource,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<TensorInfo, String> {
    let t = find(src, name).ok_or_else(|| format!("missing tensor `{name}`"))?;
    if t.shape != [rows, cols] {
        return Err(format!(
            "tensor `{name}` has shape {:?}, want [{rows}, {cols}]",
            t.shape
        ));
    }
    let bytes = src.tensor_bytes(t).map_err(|e| format!("`{name}`: {e}"))?;
    WeightView::new(t.dtype, rows, cols, bytes).map_err(|e| format!("`{name}`: {e}"))?;
    Ok(t.clone())
}

/// Mixed-bit weights written by `cautreo-quant pack`: tensor `W` is absent and stored as row
/// blocks `W.qg.<k>` listed by metadata `cautreo.split.W` = `[[row_start, row_end, bits], ..]`.
type Splits = HashMap<String, Vec<(Range<usize>, TensorInfo)>>;

/// Like `load_mat`, but also accepts a row-block split `name`. A split matrix is recorded in
/// `splits` and a placeholder `TensorInfo` (same name and shape, no bytes) is returned;
/// `DecoderModel::mv` resolves the placeholder through `splits`.
fn load_lin(
    src: &dyn ModelSource,
    splits: &mut Splits,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<TensorInfo, String> {
    if find(src, name).is_some() {
        return load_mat(src, name, rows, cols);
    }
    let key = format!("cautreo.split.{name}");
    let Some(MetaValue::Array(items)) = src.meta(&key) else {
        return Err(format!("missing tensor `{name}`"));
    };
    let mut parts = Vec::with_capacity(items.len());
    let mut next = 0usize;
    for (k, it) in items.iter().enumerate() {
        let (s, e) = match it {
            MetaValue::Array(a) => match a.as_slice() {
                [MetaValue::Int(s), MetaValue::Int(e), MetaValue::Int(_)] if *s >= 0 && e > s => {
                    (*s as usize, *e as usize)
                }
                _ => return Err(format!("`{key}`[{k}]: want [start, end, bits]")),
            },
            _ => return Err(format!("`{key}`[{k}]: not an array")),
        };
        if s != next {
            return Err(format!("`{key}`[{k}]: gap or overlap at row {s}"));
        }
        next = e;
        let sub = load_mat(src, &format!("{name}.qg.{k}"), e - s, cols)?;
        parts.push((s..e, sub));
    }
    if next != rows {
        return Err(format!("`{key}` covers {next} rows, want {rows}"));
    }
    splits.insert(name.to_string(), parts);
    Ok(TensorInfo {
        name: name.to_string(),
        dtype: cautreo_tensor::DType::F32,
        shape: vec![rows, cols],
        offset: 0,
        len: 0,
    })
}

impl<S: ModelSource + Send + Sync> DecoderModel<S> {
    /// Entry point for loaders: config from metadata, weights resolved by GGUF tensor names.
    pub fn load(src: S) -> Result<Self, String> {
        Self::load_with_backend(src, cautreo_kernels::detect())
    }

    pub fn load_with_backend(src: S, be: Box<dyn Backend>) -> Result<Self, String> {
        let cfg = config_from_source(&src)?;
        let scalars = scalars_from_source(&src, &arch_name(&src)?)?;
        let (d, hd) = (cfg.d_model, cfg.head_dim);
        let (q_dim, kv_dim) = (cfg.n_heads * hd, cfg.n_kv_heads * hd);
        let s: &dyn ModelSource = &src;
        let embd = load_mat(s, "token_embd.weight", cfg.vocab, d)?;
        let output = if cfg.tie_embeddings {
            None
        } else {
            Some(load_mat(s, "output.weight", cfg.vocab, d)?)
        };
        let norm_off = norm_weight_offset(s)?;
        let out_gate = matches!(
            s.meta(&format!("{}.attention.output_gate", arch_name(s)?)),
            Some(cautreo_formats::MetaValue::Bool(true))
        );
        let mut out_norm = load_vec(s, "output_norm.weight", d)?;
        add_offset(&mut out_norm, norm_off);
        let opt = |name: &str, n: usize| -> Result<Option<Vec<f32>>, String> {
            if find(s, name).is_some() {
                load_vec(s, name, n).map(Some)
            } else {
                Ok(None)
            }
        };
        let plan = LayerPlan::from_source(s, cfg.n_layers)?;
        let mut splits = Splits::new();
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let p = |x: &str| format!("blk.{l}.{x}");
            let kind = plan.kinds[l];
            let attn = if kind == AttnKind::Linear {
                let sh = plan.linear.ok_or("linear layer without ssm metadata")?;
                let (nv, vd, cd) = (sh.n_v_heads, sh.value_dim(), sh.conv_dim());
                Attn::Linear(LinAttn {
                    qkv: load_lin(s, &mut splits, &p("attn_qkv.weight"), cd, d)?,
                    gate: load_lin(s, &mut splits, &p("attn_gate.weight"), vd, d)?,
                    alpha: load_lin(s, &mut splits, &p("ssm_alpha.weight"), nv, d)?,
                    beta: load_lin(s, &mut splits, &p("ssm_beta.weight"), nv, d)?,
                    out: load_lin(s, &mut splits, &p("ssm_out.weight"), d, vd)?,
                    params: LinearParams {
                        conv: load_vec(s, &p("ssm_conv1d.weight"), cd * sh.conv_kernel)?,
                        ssm_a: if find(s, &p("ssm_a")).is_some() {
                            load_vec(s, &p("ssm_a"), nv)?
                        } else {
                            // HF stores `A_log`; the recurrence wants `-exp(A_log)`.
                            let mut a = load_vec(s, &p("ssm_a_log"), nv)?;
                            a.iter_mut().for_each(|v| *v = -v.exp());
                            a
                        },
                        dt_bias: load_vec(s, &p("ssm_dt.bias"), nv)?,
                        norm: load_vec(s, &p("ssm_norm.weight"), sh.d_v)?,
                    },
                })
            } else {
                let q_rows = if out_gate { 2 * q_dim } else { q_dim };
                Attn::Full(FullAttn {
                    out_gate,
                    wq: load_lin(s, &mut splits, &p("attn_q.weight"), q_rows, d)?,
                    wk: load_lin(s, &mut splits, &p("attn_k.weight"), kv_dim, d)?,
                    wv: load_lin(s, &mut splits, &p("attn_v.weight"), kv_dim, d)?,
                    wo: load_lin(s, &mut splits, &p("attn_output.weight"), d, q_dim)?,
                    bq: opt(&p("attn_q.bias"), q_rows)?,
                    bk: opt(&p("attn_k.bias"), kv_dim)?,
                    bv: opt(&p("attn_v.bias"), kv_dim)?,
                    q_norm: if cfg.qk_norm {
                        let mut w = load_vec(s, &p("attn_q_norm.weight"), hd)?;
                        add_offset(&mut w, norm_off);
                        Some(w)
                    } else {
                        None
                    },
                    k_norm: if cfg.qk_norm {
                        let mut w = load_vec(s, &p("attn_k_norm.weight"), hd)?;
                        add_offset(&mut w, norm_off);
                        Some(w)
                    } else {
                        None
                    },
                })
            };
            let ffn = match &cfg.moe {
                Some(m) if find(s, &p("ffn_gate_inp.weight")).is_some() => {
                    Ffn::Moe(MoeLayer::load(s, l, m, d)?)
                }
                _ => Ffn::Dense {
                    gate: load_lin(s, &mut splits, &p("ffn_gate.weight"), cfg.ffn_dim, d)?,
                    up: load_lin(s, &mut splits, &p("ffn_up.weight"), cfg.ffn_dim, d)?,
                    down: load_lin(s, &mut splits, &p("ffn_down.weight"), d, cfg.ffn_dim)?,
                },
            };
            let mut attn_norm = load_vec(s, &p("attn_norm.weight"), d)?;
            add_offset(&mut attn_norm, norm_off);
            let mut ffn_norm = load_vec(s, &p("ffn_norm.weight"), d)?;
            add_offset(&mut ffn_norm, norm_off);
            layers.push(Layer {
                attn_norm,
                kind,
                attn,
                ffn_norm,
                ffn,
            });
        }
        let shape = AttnShape {
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: hd,
            rope_theta: cfg.rope_theta,
            rope_style: rope_style_from_source(s, &cfg.arch)?,
            scale: scalars.attn_scale,
        };
        let rope = RopeParams::from_source(s, hd, cfg.rope_theta)?;
        Ok(Self {
            src,
            cfg,
            shape,
            rope,
            scalars,
            plan,
            be,
            embd,
            out_norm,
            output,
            layers,
            splits,
            experts: ExpertStore::unbounded(),
            prefill_batch: DEFAULT_PREFILL_BATCH,
            reg: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    /// Number of prompt tokens processed together per layer sweep (>= 1).
    pub fn with_prefill_batch(mut self, n: usize) -> Self {
        self.prefill_batch = n.max(1);
        self
    }

    /// Replaces the expert residency store (capacity in experts over all layers, eviction
    /// policy). Logits do not depend on it. Errors if it cannot hold one token's `top_k` experts.
    pub fn set_expert_store(&mut self, store: ExpertStore) -> Result<(), String> {
        if let Some(m) = &self.cfg.moe {
            if store.capacity() < m.top_k {
                return Err(format!(
                    "expert capacity {} < top_k {}",
                    store.capacity(),
                    m.top_k
                ));
            }
        }
        self.experts = store;
        Ok(())
    }

    /// Expert residency store (stats, routing trace).
    pub fn expert_store(&self) -> &ExpertStore {
        &self.experts
    }

    pub fn source(&self) -> &S {
        &self.src
    }

    /// Number of positions already held in `state`'s KV cache, or `None` for a foreign state.
    pub fn state_len(&self, state: &dyn State) -> Option<usize> {
        let key = state as *const dyn State as *const () as usize;
        self.reg.lock().ok()?.get(&key).map(|c| c.len)
    }

    fn mv(&self, t: &TensorInfo, x: &[f32], y: &mut [f32]) -> Result<(), String> {
        if let Some(parts) = self.splits.get(&t.name) {
            for (rows, sub) in parts {
                let bytes = self
                    .src
                    .tensor_bytes(sub)
                    .map_err(|e| format!("`{}`: {e}", sub.name))?;
                let w = WeightView::new(sub.dtype, sub.shape[0], sub.shape[1], bytes)
                    .map_err(|e| format!("`{}`: {e}", sub.name))?;
                self.be.matvec(&w, x, &mut y[rows.clone()]);
            }
            return Ok(());
        }
        let bytes = self
            .src
            .tensor_bytes(t)
            .map_err(|e| format!("`{}`: {e}", t.name))?;
        let w = WeightView::new(t.dtype, t.shape[0], t.shape[1], bytes)
            .map_err(|e| format!("`{}`: {e}", t.name))?;
        self.be.matvec(&w, x, y);
        Ok(())
    }

    fn head_norm(&self, x: &mut [f32], w: &[f32]) {
        let mut out = vec![0f32; self.cfg.head_dim];
        for h in x.chunks_exact_mut(self.cfg.head_dim) {
            self.be.rmsnorm(h, w, self.cfg.norm_eps, &mut out);
            h.copy_from_slice(&out);
        }
    }

    /// Runs one chunk of tokens through all layers (layer-major), extending the KV cache.
    /// Returns the final hidden states of all `toks.len()` positions (`n * d`).
    fn run_chunk(&self, toks: &[u32], cache: &mut KvCache) -> Result<Vec<f32>, String> {
        let c = &self.cfg;
        let (d, n) = (c.d_model, toks.len());
        let (q_dim, kv_dim) = (self.shape.q_dim(), self.shape.kv_dim());
        let p0 = cache.len;
        let emb_bytes = self
            .src
            .tensor_bytes(&self.embd)
            .map_err(|e| format!("token_embd.weight: {e}"))?;
        let emb = WeightView::new(self.embd.dtype, c.vocab, d, emb_bytes)
            .map_err(|e| format!("token_embd.weight: {e}"))?;
        let mut x = vec![0f32; n * d];
        for (t, tok) in toks.iter().enumerate() {
            dequant_row(
                emb.dtype,
                emb.row(*tok as usize),
                &mut x[t * d..(t + 1) * d],
            );
        }
        if self.scalars.embedding_scale != 1.0 {
            x.iter_mut()
                .for_each(|v| *v *= self.scalars.embedding_scale);
        }
        let rs = self.scalars.residual_scale;
        let (mut h, mut q, mut k, mut v) = (
            vec![0f32; d],
            vec![0f32; q_dim],
            vec![0f32; kv_dim],
            vec![0f32; kv_dim],
        );
        let (mut qraw, mut gate) = (Vec::<f32>::new(), vec![0f32; q_dim]);
        let lin_sh = self.plan.linear.unwrap_or(LinearShape {
            n_k_heads: 0,
            n_v_heads: 0,
            d_k: 0,
            d_v: 0,
            conv_kernel: 1,
        });
        let (mut lqkv, mut lz) = (
            vec![0f32; lin_sh.conv_dim()],
            vec![0f32; lin_sh.value_dim()],
        );
        let (mut la_, mut lb) = (vec![0f32; lin_sh.n_v_heads], vec![0f32; lin_sh.n_v_heads]);
        let (mut ctx, mut o) = (vec![0f32; q_dim.max(lin_sh.value_dim())], vec![0f32; d]);
        let (mut g, mut u, mut f) = (vec![0f32; c.ffn_dim], vec![0f32; c.ffn_dim], vec![0f32; d]);
        for (li, l) in self.layers.iter().enumerate() {
            for t in 0..n {
                let pos = p0 + t;
                let xt = &mut x[t * d..(t + 1) * d];
                self.be.rmsnorm(xt, &l.attn_norm, c.norm_eps, &mut h);
                match &l.attn {
                    Attn::Full(fa) => {
                        if fa.out_gate {
                            // wq rows per head: [q (hd), gate (hd)] (HF `chunk(2, dim=-1)`).
                            let hd = c.head_dim;
                            qraw.resize(2 * q_dim, 0.0);
                            self.mv(&fa.wq, &h, &mut qraw)?;
                            if let Some(b) = &fa.bq {
                                qraw.iter_mut().zip(b).for_each(|(a, b)| *a += b);
                            }
                            for hh in 0..c.n_heads {
                                q[hh * hd..(hh + 1) * hd]
                                    .copy_from_slice(&qraw[2 * hh * hd..(2 * hh + 1) * hd]);
                                gate[hh * hd..(hh + 1) * hd]
                                    .copy_from_slice(&qraw[(2 * hh + 1) * hd..(2 * hh + 2) * hd]);
                            }
                        } else {
                            self.mv(&fa.wq, &h, &mut q)?;
                        }
                        self.mv(&fa.wk, &h, &mut k)?;
                        self.mv(&fa.wv, &h, &mut v)?;
                        // with the output gate the q bias was already added to the doubled projection
                        let bq = if fa.out_gate { &None } else { &fa.bq };
                        for (buf, bias) in [(&mut q, bq), (&mut k, &fa.bk), (&mut v, &fa.bv)] {
                            if let Some(b) = bias {
                                buf.iter_mut().zip(b).for_each(|(a, b)| *a += b);
                            }
                        }
                        if let (Some(qn), Some(kn)) = (&fa.q_norm, &fa.k_norm) {
                            self.head_norm(&mut q, qn);
                            self.head_norm(&mut k, kn);
                        }
                        if self.rope.is_plain(c.head_dim) {
                            rope_heads(self.be.as_ref(), &self.shape, &mut q, c.n_heads, pos);
                            rope_heads(self.be.as_ref(), &self.shape, &mut k, c.n_kv_heads, pos);
                        } else {
                            let (st, th) = (self.shape.rope_style, self.shape.rope_theta);
                            let hd = c.head_dim;
                            rope_heads_ext(
                                self.be.as_ref(),
                                st,
                                th,
                                &self.rope,
                                hd,
                                &mut q,
                                pos,
                                true,
                            );
                            rope_heads_ext(
                                self.be.as_ref(),
                                st,
                                th,
                                &self.rope,
                                hd,
                                &mut k,
                                pos,
                                false,
                            );
                        }
                        cache.k[li].extend_from_slice(&k);
                        cache.v[li].extend_from_slice(&v);
                        match l.kind {
                            AttnKind::Sliding(w) => attend_window(
                                self.be.as_ref(),
                                &self.shape,
                                &q,
                                &cache.k[li],
                                &cache.v[li],
                                pos + 1,
                                w,
                                &mut ctx[..q_dim],
                            ),
                            _ => attend(
                                self.be.as_ref(),
                                &self.shape,
                                &q,
                                &cache.k[li],
                                &cache.v[li],
                                pos + 1,
                                &mut ctx[..q_dim],
                            ),
                        }
                        if fa.out_gate {
                            // attention output * sigmoid(gate) before o_proj
                            ctx[..q_dim]
                                .iter_mut()
                                .zip(&gate)
                                .for_each(|(a, g)| *a *= 1.0 / (1.0 + (-g).exp()));
                        }
                        self.mv(&fa.wo, &ctx[..q_dim], &mut o)?;
                    }
                    Attn::Linear(la) => {
                        let sh = self.plan.linear.as_ref().ok_or("missing linear shape")?;
                        let st = cache.lin[li].as_mut().ok_or("missing linear state")?;
                        self.mv(&la.qkv, &h, &mut lqkv)?;
                        self.mv(&la.gate, &h, &mut lz)?;
                        self.mv(&la.alpha, &h, &mut la_)?;
                        self.mv(&la.beta, &h, &mut lb)?;
                        linear_step(
                            sh,
                            &la.params,
                            c.norm_eps,
                            st,
                            &lqkv,
                            &lz,
                            &la_,
                            &lb,
                            &mut ctx[..sh.value_dim()],
                        );
                        self.mv(&la.out, &ctx[..sh.value_dim()], &mut o)?;
                    }
                }
                xt.iter_mut().zip(&o).for_each(|(a, b)| *a += b * rs);

                self.be.rmsnorm(xt, &l.ffn_norm, c.norm_eps, &mut h);
                match &l.ffn {
                    Ffn::Dense { gate, up, down } => {
                        self.mv(gate, &h, &mut g)?;
                        self.mv(up, &h, &mut u)?;
                        self.be.silu_mul(&mut g, &u);
                        self.mv(down, &g, &mut f)?;
                    }
                    Ffn::Moe(m) => {
                        let mc = c.moe.as_ref().ok_or("MoE layer without MoE config")?;
                        moe_ffn(
                            self.be.as_ref(),
                            &self.src,
                            &self.experts,
                            mc,
                            m,
                            li,
                            &h,
                            &mut f,
                        )?;
                    }
                }
                xt.iter_mut().zip(&f).for_each(|(a, b)| *a += b * rs);
            }
        }
        cache.len += n;
        Ok(x)
    }

    fn logits(&self, last: &[f32]) -> Result<Vec<f32>, String> {
        self.logits_hidden(last).map(|(l, _)| l)
    }

    /// Logits plus the normed final hidden state that feeds the lm head.
    fn logits_hidden(&self, last: &[f32]) -> Result<(Vec<f32>, Vec<f32>), String> {
        let mut h = vec![0f32; self.cfg.d_model];
        self.be
            .rmsnorm(last, &self.out_norm, self.cfg.norm_eps, &mut h);
        let mut out = vec![0f32; self.cfg.vocab];
        self.mv(self.output.as_ref().unwrap_or(&self.embd), &h, &mut out)?;
        if self.scalars.logit_scale != 1.0 {
            out.iter_mut().for_each(|v| *v /= self.scalars.logit_scale);
        }
        Ok((out, h))
    }

    /// Runs all tokens; with `each`, logits of EVERY position are produced and passed to it
    /// (`index within tokens`, logits); the return value is always the last position's logits.
    fn run(
        &self,
        tokens: &[u32],
        cache: &mut KvCache,
        mut each: Option<&mut EachHFn>,
    ) -> Result<Vec<f32>, String> {
        let d = self.cfg.d_model;
        let (mut last, mut base) = (Vec::new(), 0);
        for chunk in tokens.chunks(self.prefill_batch) {
            let x = self.run_chunk(chunk, cache)?;
            if let Some(f) = each.as_mut() {
                for (i, row) in x.chunks_exact(d).enumerate() {
                    let (l, h) = self.logits_hidden(row)?;
                    f(base + i, &l, &h);
                    if base + i + 1 == tokens.len() {
                        last = l;
                    }
                }
            } else {
                last = x[x.len() - d..].to_vec();
            }
            base += chunk.len();
        }
        if each.is_some() {
            Ok(last)
        } else {
            self.logits(&last)
        }
    }

    /// Like `Model::forward` but returns logits for every input position (`tokens.len()` vectors
    /// of `vocab` floats). Allocates `tokens.len() * vocab` floats; use `forward_each` to stream.
    pub fn forward_all(
        &self,
        tokens: &[u32],
        state: &mut dyn State,
    ) -> Result<Vec<Vec<f32>>, String> {
        let mut all = Vec::with_capacity(tokens.len());
        self.forward_each(tokens, state, &mut |_, l| all.push(l.to_vec()))?;
        Ok(all)
    }

    /// Streams the logits of every input position to `each(index, logits)`.
    pub fn forward_each(
        &self,
        tokens: &[u32],
        state: &mut dyn State,
        each: &mut dyn FnMut(usize, &[f32]),
    ) -> Result<(), String> {
        self.forward_impl(tokens, state, Some(&mut |i, l, _| each(i, l)))
            .map(|_| ())
    }

    /// Like `forward_all`, additionally returns the final hidden state of every position (after
    /// the output norm, before the lm head; `tokens.len()` vectors of `d_model` floats). The
    /// logits are bit-identical to `forward_all` (same code path).
    #[allow(clippy::type_complexity)]
    pub fn forward_all_with_hidden(
        &self,
        tokens: &[u32],
        state: &mut dyn State,
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>), String> {
        let mut logits = Vec::with_capacity(tokens.len());
        let mut hidden = Vec::with_capacity(tokens.len());
        self.forward_impl(
            tokens,
            state,
            Some(&mut |_, l, h| {
                logits.push(l.to_vec());
                hidden.push(h.to_vec());
            }),
        )?;
        Ok((logits, hidden))
    }
}

impl<S: ModelSource + Send + Sync> Model for DecoderModel<S> {
    fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    fn new_state(&self) -> Box<dyn State> {
        let mut st = Box::new(DecoderState {
            key: 0,
            reg: self.reg.clone(),
        });
        st.key = &*st as *const DecoderState as usize;
        let cache = KvCache {
            k: vec![Vec::new(); self.cfg.n_layers],
            v: vec![Vec::new(); self.cfg.n_layers],
            lin: self
                .plan
                .kinds
                .iter()
                .map(|k| match (k, &self.plan.linear) {
                    (AttnKind::Linear, Some(sh)) => Some(LinearState::new(sh)),
                    _ => None,
                })
                .collect(),
            len: 0,
        };
        if let Ok(mut m) = self.reg.lock() {
            m.insert(st.key, cache);
        }
        st
    }

    fn forward(&self, tokens: &[u32], state: &mut dyn State) -> Result<Vec<f32>, String> {
        self.forward_impl(tokens, state, None)
    }
}

impl<S: ModelSource + Send + Sync> DecoderModel<S> {
    fn forward_impl(
        &self,
        tokens: &[u32],
        state: &mut dyn State,
        each: Option<&mut EachHFn>,
    ) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Err("forward called with no tokens".into());
        }
        let key = state as *const dyn State as *const () as usize;
        let mut cache = {
            let mut m = self.reg.lock().map_err(|_| "state registry poisoned")?;
            m.remove(&key)
                .ok_or("state does not belong to this model (use Model::new_state)")?
        };
        let old_len = cache.len;
        let lin_snapshot = cache.lin.clone();
        let res = if let Some(bad) = tokens.iter().find(|t| **t as usize >= self.cfg.vocab) {
            Err(format!("token {bad} out of vocab {}", self.cfg.vocab))
        } else if old_len + tokens.len() > self.cfg.max_ctx {
            Err(format!(
                "context overflow: {} cached + {} new > max {}",
                old_len,
                tokens.len(),
                self.cfg.max_ctx
            ))
        } else {
            self.run(tokens, &mut cache, each)
        };
        if res.is_err() {
            // Roll the cache back to the last consistent position.
            cache.len = old_len;
            cache.lin = lin_snapshot;
            let kvd = self.shape.kv_dim();
            for l in 0..self.cfg.n_layers {
                cache.k[l].truncate(old_len * kvd);
                cache.v[l].truncate(old_len * kvd);
            }
        }
        if let Ok(mut m) = self.reg.lock() {
            m.insert(key, cache);
        }
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{SynthModel, SynthSpec};
    use cautreo_tensor::DType;

    fn model(arch: &str, mutate: impl Fn(&mut SynthSpec)) -> DecoderModel<SynthModel> {
        let mut spec = SynthSpec::tiny(arch);
        mutate(&mut spec);
        DecoderModel::load(SynthModel::build(&spec)).unwrap()
    }

    fn rel_err(a: &[f32], b: &[f32]) -> f32 {
        let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
    }

    fn argmax(v: &[f32]) -> usize {
        v.iter()
            .enumerate()
            .fold(
                (0, f32::MIN),
                |b, (i, x)| if *x > b.1 { (i, *x) } else { b },
            )
            .0
    }

    const PROMPT: [u32; 9] = [3, 17, 5, 5, 40, 1, 22, 9, 30];

    /// Incremental decode with KV cache == full-sequence recompute, for every prefix.
    fn incremental_matches_recompute(m: &DecoderModel<SynthModel>) {
        let mut inc = m.new_state();
        for (i, t) in PROMPT.iter().enumerate() {
            let a = m.forward(&[*t], inc.as_mut()).unwrap();
            let mut fresh = m.new_state();
            let b = m.forward(&PROMPT[..=i], fresh.as_mut()).unwrap();
            let e = rel_err(&a, &b);
            assert!(e <= 1e-5, "prefix {i}: rel err {e}");
            assert_eq!(a.len(), m.config().vocab);
        }
        assert_eq!(m.state_len(inc.as_ref()), Some(PROMPT.len()));
    }

    #[test]
    fn llama_incremental_equals_recompute() {
        incremental_matches_recompute(&model("llama", |_| {}));
    }

    #[test]
    fn qwen2_bias_incremental() {
        incremental_matches_recompute(&model("qwen2", |_| {}));
    }

    #[test]
    fn qwen3_qk_norm_incremental() {
        let m = model("qwen3", |_| {});
        assert!(m.config().qk_norm);
        incremental_matches_recompute(&m);
    }

    #[test]
    fn tied_embeddings_work() {
        let m = model("llama", |s| s.tie_embeddings = true);
        assert!(m.config().tie_embeddings);
        incremental_matches_recompute(&m);
    }

    #[test]
    fn logits_are_finite_and_sensitive_to_input() {
        let m = model("llama", |_| {});
        let a = m.forward(&[1, 2, 3], m.new_state().as_mut()).unwrap();
        let b = m.forward(&[1, 2, 4], m.new_state().as_mut()).unwrap();
        assert!(a.iter().all(|v| v.is_finite()));
        assert!(rel_err(&a, &b) > 1e-3);
    }

    #[test]
    fn quantised_weights_match_dequantised_twin() {
        for dt in [DType::F16, DType::BF16, DType::Q8_0] {
            let mut spec = SynthSpec::tiny("llama");
            spec.dtype = dt;
            let src = SynthModel::build(&spec);
            let twin = DecoderModel::load(src.dequantized_f32()).unwrap();
            let m = DecoderModel::load(src).unwrap();
            let a = m.forward(&PROMPT, m.new_state().as_mut()).unwrap();
            let b = twin.forward(&PROMPT, twin.new_state().as_mut()).unwrap();
            assert!(rel_err(&a, &b) <= 1e-5, "{dt:?}");
        }
    }

    #[test]
    fn greedy_generation_is_deterministic() {
        let m = model("llama", |_| {});
        let run = || {
            let mut st = m.new_state();
            let mut logits = m.forward(&[1, 2, 3], st.as_mut()).unwrap();
            let mut out = Vec::new();
            for _ in 0..12 {
                let t = argmax(&logits) as u32;
                out.push(t);
                logits = m.forward(&[t], st.as_mut()).unwrap();
            }
            out
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn errors_and_rollback() {
        let m = model("llama", |s| s.max_ctx = 6);
        let mut st = m.new_state();
        assert!(m.forward(&[], st.as_mut()).is_err());
        assert!(m.forward(&[48], st.as_mut()).unwrap_err().contains("vocab"));
        let before = m.forward(&[1, 2, 3], st.as_mut()).unwrap();
        assert!(m
            .forward(&[1, 2, 3, 4], st.as_mut())
            .unwrap_err()
            .contains("overflow"));
        assert_eq!(m.state_len(st.as_ref()), Some(3));
        // State still usable and consistent after the failed call.
        let after = m.forward(&[4], st.as_mut()).unwrap();
        let mut fresh = m.new_state();
        let want = m.forward(&[1, 2, 3, 4], fresh.as_mut()).unwrap();
        assert!(rel_err(&after, &want) <= 1e-5);
        assert!(before.len() == after.len());
        // A state from another model instance is refused.
        let other = model("llama", |_| {});
        let mut foreign = other.new_state();
        assert!(m.forward(&[1], foreign.as_mut()).is_err());
    }

    #[test]
    fn state_drop_frees_cache() {
        let m = model("llama", |_| {});
        {
            let mut st = m.new_state();
            m.forward(&[1], st.as_mut()).unwrap();
            assert_eq!(m.reg.lock().unwrap().len(), 1);
        }
        assert!(m.reg.lock().unwrap().is_empty());
    }

    #[test]
    fn missing_tensor_is_reported() {
        // Metadata claims 4 layers, tensors only exist for 2.
        let mut lie = SynthModel::build(&SynthSpec::tiny("qwen3"));
        lie.set_meta("qwen3.block_count", cautreo_formats::MetaValue::Int(4));
        let e = DecoderModel::load(lie).err().unwrap();
        assert!(e.contains("blk.2"), "{e}");
    }

    #[test]
    fn batched_prefill_equals_token_by_token() {
        for arch in ["llama", "qwen3"] {
            let spec = SynthSpec::tiny(arch);
            let one = DecoderModel::load(SynthModel::build(&spec))
                .unwrap()
                .with_prefill_batch(1);
            let want = one.forward(&PROMPT, one.new_state().as_mut()).unwrap();
            for b in [2, 4, 9, 64] {
                let m = DecoderModel::load(SynthModel::build(&spec))
                    .unwrap()
                    .with_prefill_batch(b);
                let got = m.forward(&PROMPT, m.new_state().as_mut()).unwrap();
                assert!(rel_err(&got, &want) <= 1e-5, "{arch} batch {b}");
                // Prefill in two calls then decode continues identically.
                let mut st = m.new_state();
                m.forward(&PROMPT[..5], st.as_mut()).unwrap();
                let split = m.forward(&PROMPT[5..], st.as_mut()).unwrap();
                assert!(rel_err(&split, &want) <= 1e-5);
            }
        }
    }

    fn spec_with(arch: &str, types: &[&str], window: Option<usize>) -> SynthSpec {
        let mut spec = SynthSpec::tiny(arch);
        spec.n_layers = types.len();
        spec.layer_types = Some(types.iter().map(|t| t.to_string()).collect());
        spec.sliding_window = window;
        spec
    }

    fn load(spec: &SynthSpec) -> DecoderModel<SynthModel> {
        DecoderModel::load(SynthModel::build(spec)).unwrap()
    }

    #[test]
    fn sliding_window_decoder() {
        let types = ["sliding_attention", "full_attention"];
        let m = load(&spec_with("llama", &types, Some(3)));
        assert_eq!(m.plan.kinds, [AttnKind::Sliding(3), AttnKind::Full]);
        incremental_matches_recompute(&m);
        // Window larger than the context == plain full attention (same weights).
        let wide = load(&spec_with("llama", &["sliding_attention"; 2], Some(64)));
        let full = load(&SynthSpec::tiny("llama"));
        let a = wide.forward(&PROMPT, wide.new_state().as_mut()).unwrap();
        let b = full.forward(&PROMPT, full.new_state().as_mut()).unwrap();
        assert!(rel_err(&a, &b) <= 1e-6);
        // Window smaller than the 9-token prompt must change the result.
        let narrow = load(&spec_with("llama", &["sliding_attention"; 2], Some(3)));
        let c = narrow
            .forward(&PROMPT, narrow.new_state().as_mut())
            .unwrap();
        assert!(rel_err(&c, &b) > 1e-3);
        // Tokens beyond the window do not influence the last logits of an all-sliding stack
        // only through one hop; with 2 layers the receptive field is 2*(W-1)+1 = 5 positions.
        let mut other = PROMPT;
        other[0] = 47;
        other[1] = 46;
        let d = narrow.forward(&other, narrow.new_state().as_mut()).unwrap();
        assert!(rel_err(&c, &d) <= 1e-6);
    }

    const HYBRID: [&str; 3] = ["linear_attention", "linear_attention", "full_attention"];

    #[test]
    fn hybrid_linear_state_carries_across_calls() {
        let m = load(&spec_with("qwen3next", &HYBRID, None));
        assert_eq!(
            m.plan
                .kinds
                .iter()
                .filter(|k| **k == AttnKind::Linear)
                .count(),
            2
        );
        incremental_matches_recompute(&m);
        let want = m.forward(&PROMPT, m.new_state().as_mut()).unwrap();
        for cut in [1, 4, 8] {
            let mut st = m.new_state();
            m.forward(&PROMPT[..cut], st.as_mut()).unwrap();
            let got = m.forward(&PROMPT[cut..], st.as_mut()).unwrap();
            assert!(rel_err(&got, &want) <= 1e-5, "cut {cut}");
        }
        for b in [1, 2, 5] {
            let mb = load(&spec_with("qwen3next", &HYBRID, None)).with_prefill_batch(b);
            let got = mb.forward(&PROMPT, mb.new_state().as_mut()).unwrap();
            assert!(rel_err(&got, &want) <= 1e-5, "batch {b}");
        }
    }

    #[test]
    fn hybrid_rollback_restores_linear_state() {
        let mut spec = spec_with("qwen3next", &HYBRID, None);
        spec.max_ctx = 6;
        let m = load(&spec);
        let mut st = m.new_state();
        m.forward(&[1, 2, 3], st.as_mut()).unwrap();
        assert!(m.forward(&[4, 5, 6, 7], st.as_mut()).is_err());
        let after = m.forward(&[4], st.as_mut()).unwrap();
        let want = m.forward(&[1, 2, 3, 4], m.new_state().as_mut()).unwrap();
        assert!(rel_err(&after, &want) <= 1e-5);
    }

    /// Whole-model f64 reference for a single linear-attention layer (checks tensor wiring,
    /// q/k/v split order, gate, residual and FFN independently of `decoder.rs`).
    #[test]
    fn single_linear_layer_model_matches_naive_reference() {
        use crate::layers::tests::{naive, Seq};
        use crate::layers::{LinearParams, LinearShape};
        use crate::testutil::SYNTH_LINEAR;
        let spec = spec_with("qwen3next", &["linear_attention"], None);
        let src = SynthModel::build(&spec);
        let (nk, nv, dk, dv, ks) = SYNTH_LINEAR;
        let sh = LinearShape {
            n_k_heads: nk,
            n_v_heads: nv,
            d_k: dk,
            d_v: dv,
            conv_kernel: ks,
        };
        let t = |n: &str| src.tensor_f32(n);
        let d = spec.d_model;
        let mv = |w: &[f32], rows: usize, x: &[f64]| -> Vec<f64> {
            (0..rows)
                .map(|r| (0..x.len()).map(|c| w[r * x.len() + c] as f64 * x[c]).sum())
                .collect()
        };
        let rms = |x: &[f64], w: &[f32]| -> Vec<f64> {
            let r = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + 1e-5).sqrt();
            x.iter().zip(w).map(|(v, w)| v * r * *w as f64).collect()
        };
        let (emb, an, fnorm) = (
            t("token_embd.weight"),
            t("blk.0.attn_norm.weight"),
            t("blk.0.ffn_norm.weight"),
        );
        let (mut qkv, mut z, mut a, mut b): (Seq, Seq, Seq, Seq) = Default::default();
        let mut xs: Vec<Vec<f64>> = Vec::new();
        for tok in PROMPT {
            let x: Vec<f64> = emb[tok as usize * d..(tok as usize + 1) * d]
                .iter()
                .map(|v| *v as f64)
                .collect();
            let h = rms(&x, &an);
            let f = |n: &str, rows: usize| -> Vec<f32> {
                mv(&t(n), rows, &h).iter().map(|v| *v as f32).collect()
            };
            qkv.push(f("blk.0.attn_qkv.weight", sh.conv_dim()));
            z.push(f("blk.0.attn_gate.weight", sh.value_dim()));
            a.push(f("blk.0.ssm_alpha.weight", nv));
            b.push(f("blk.0.ssm_beta.weight", nv));
            xs.push(x);
        }
        let params = LinearParams {
            conv: t("blk.0.ssm_conv1d.weight"),
            ssm_a: t("blk.0.ssm_a"),
            dt_bias: t("blk.0.ssm_dt.bias"),
            norm: t("blk.0.ssm_norm.weight"),
        };
        let outs = naive(&sh, &params, 1e-5, (&qkv, &z, &a, &b));
        let last = PROMPT.len() - 1;
        let o = mv(&t("blk.0.ssm_out.weight"), d, &outs[last]);
        let mut x: Vec<f64> = xs[last].iter().zip(&o).map(|(a, b)| a + b).collect();
        let h = rms(&x, &fnorm);
        let g = mv(&t("blk.0.ffn_gate.weight"), spec.ffn_dim, &h);
        let u = mv(&t("blk.0.ffn_up.weight"), spec.ffn_dim, &h);
        let act: Vec<f64> = g
            .iter()
            .zip(&u)
            .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
            .collect();
        let f = mv(&t("blk.0.ffn_down.weight"), d, &act);
        x.iter_mut().zip(&f).for_each(|(a, b)| *a += b);
        let want: Vec<f32> = mv(
            &t("output.weight"),
            spec.vocab,
            &rms(&x, &t("output_norm.weight")),
        )
        .iter()
        .map(|v| *v as f32)
        .collect();
        let m = DecoderModel::load(src).unwrap();
        let got = m.forward(&PROMPT, m.new_state().as_mut()).unwrap();
        assert!(
            rel_err(&got, &want) <= 1e-4,
            "rel err {}",
            rel_err(&got, &want)
        );
    }

    /// Naive f64 reference of a 1-layer llama-style model with all config scalars.
    fn naive_scaled(
        src: &SynthModel,
        spec: &SynthSpec,
        neox: bool,
        sc: (Option<f64>, f64, f64, f64),
    ) -> Vec<f32> {
        let (attn_scale, emb_s, res_s, log_s) = sc;
        let t = |n: &str| src.tensor_f32(n);
        let (d, hd) = (spec.d_model, spec.head_dim);
        let (nh, nkv) = (spec.n_heads, spec.n_kv_heads);
        let mv = |w: &[f32], rows: usize, x: &[f64]| -> Vec<f64> {
            (0..rows)
                .map(|r| (0..x.len()).map(|c| w[r * x.len() + c] as f64 * x[c]).sum())
                .collect()
        };
        let rms = |x: &[f64], w: &[f32]| -> Vec<f64> {
            let r = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + 1e-5).sqrt();
            x.iter().zip(w).map(|(v, w)| v * r * *w as f64).collect()
        };
        let rot = |v: &[f64], pos: usize| -> Vec<f64> {
            let mut r = v.to_vec();
            for h in 0..v.len() / hd {
                for i in 0..hd / 2 {
                    let ang = pos as f64 * 10000f64.powf(-2.0 * i as f64 / hd as f64);
                    let (sn, cs) = ang.sin_cos();
                    let (ia, ib) = if neox {
                        (i, i + hd / 2)
                    } else {
                        (2 * i, 2 * i + 1)
                    };
                    let (a, b) = (v[h * hd + ia], v[h * hd + ib]);
                    r[h * hd + ia] = a * cs - b * sn;
                    r[h * hd + ib] = a * sn + b * cs;
                }
            }
            r
        };
        let emb = t("token_embd.weight");
        let sm = attn_scale.unwrap_or(1.0 / (hd as f64).sqrt());
        let mut xs: Vec<Vec<f64>> = PROMPT
            .iter()
            .map(|tok| {
                let o = *tok as usize * d;
                emb[o..o + d].iter().map(|v| *v as f64 * emb_s).collect()
            })
            .collect();
        let (mut ks, mut vs): (Vec<Vec<f64>>, Vec<Vec<f64>>) = (vec![], vec![]);
        let mut qs: Vec<Vec<f64>> = vec![];
        for (pos, x) in xs.iter().enumerate() {
            let h = rms(x, &t("blk.0.attn_norm.weight"));
            qs.push(rot(&mv(&t("blk.0.attn_q.weight"), nh * hd, &h), pos));
            ks.push(rot(&mv(&t("blk.0.attn_k.weight"), nkv * hd, &h), pos));
            vs.push(mv(&t("blk.0.attn_v.weight"), nkv * hd, &h));
        }
        for pos in 0..xs.len() {
            let mut ctx = vec![0f64; nh * hd];
            for h in 0..nh {
                let kvh = h * nkv / nh;
                let lg: Vec<f64> = (0..=pos)
                    .map(|p| {
                        (0..hd)
                            .map(|i| qs[pos][h * hd + i] * ks[p][kvh * hd + i])
                            .sum::<f64>()
                            * sm
                    })
                    .collect();
                let m = lg.iter().cloned().fold(f64::MIN, f64::max);
                let ex: Vec<f64> = lg.iter().map(|l| (l - m).exp()).collect();
                let z: f64 = ex.iter().sum();
                for (p, e) in ex.iter().enumerate() {
                    for i in 0..hd {
                        ctx[h * hd + i] += e / z * vs[p][kvh * hd + i];
                    }
                }
            }
            let o = mv(&t("blk.0.attn_output.weight"), d, &ctx);
            xs[pos]
                .iter_mut()
                .zip(&o)
                .for_each(|(a, b)| *a += b * res_s);
        }
        let x = xs.last_mut().unwrap();
        let h = rms(x, &t("blk.0.ffn_norm.weight"));
        let g = mv(&t("blk.0.ffn_gate.weight"), spec.ffn_dim, &h);
        let u = mv(&t("blk.0.ffn_up.weight"), spec.ffn_dim, &h);
        let act: Vec<f64> = g
            .iter()
            .zip(&u)
            .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
            .collect();
        let f = mv(&t("blk.0.ffn_down.weight"), d, &act);
        x.iter_mut().zip(&f).for_each(|(a, b)| *a += b * res_s);
        mv(
            &t("output.weight"),
            spec.vocab,
            &rms(x, &t("output_norm.weight")),
        )
        .iter()
        .map(|v| (*v / log_s) as f32)
        .collect()
    }

    /// Naive f64 1-layer full-attention reference with the W3-8 variants: output gate, zero-centred
    /// norms (`off`), partial rotary (`rot`), explicit inverse-frequency table + cos/sin factor,
    /// llama-4 query scale. Qwen3-style q/k head norms are always on (arch "qwen3").
    struct Variant {
        gate: bool,
        off: f64,
        rot: usize,
        inv: Option<Vec<f64>>,
        fac: f64,
        llama4: Option<(f64, usize)>,
    }

    fn naive_variant(src: &SynthModel, spec: &SynthSpec, v: &Variant) -> Vec<f32> {
        let t = |n: &str| src.tensor_f32(n);
        let (d, hd, nh, nkv) = (spec.d_model, spec.head_dim, spec.n_heads, spec.n_kv_heads);
        let mv = |w: &[f32], rows: usize, x: &[f64]| -> Vec<f64> {
            (0..rows)
                .map(|r| (0..x.len()).map(|c| w[r * x.len() + c] as f64 * x[c]).sum())
                .collect()
        };
        let rms = |x: &[f64], w: &[f32]| -> Vec<f64> {
            let r = 1.0 / (x.iter().map(|a| a * a).sum::<f64>() / x.len() as f64 + 1e-5).sqrt();
            x.iter()
                .zip(w)
                .map(|(a, w)| a * r * (*w as f64 + v.off))
                .collect()
        };
        let inv: Vec<f64> = v.inv.clone().unwrap_or_else(|| {
            (0..v.rot / 2)
                .map(|i| 10000f64.powf(-2.0 * i as f64 / v.rot as f64))
                .collect()
        });
        let rot = |x: &[f64], pos: usize| -> Vec<f64> {
            let mut r = x.to_vec();
            for h in 0..x.len() / hd {
                for (i, f) in inv.iter().enumerate() {
                    let (sn, cs) = (pos as f64 * f).sin_cos();
                    let (a, b) = (x[h * hd + i], x[h * hd + i + v.rot / 2]);
                    r[h * hd + i] = (a * cs - b * sn) * v.fac;
                    r[h * hd + i + v.rot / 2] = (a * sn + b * cs) * v.fac;
                }
            }
            r
        };
        let (emb, qn, kn) = (
            t("token_embd.weight"),
            t("blk.0.attn_q_norm.weight"),
            t("blk.0.attn_k_norm.weight"),
        );
        let mut xs: Vec<Vec<f64>> = PROMPT
            .iter()
            .map(|tok| {
                let o = *tok as usize * d;
                emb[o..o + d].iter().map(|a| *a as f64).collect()
            })
            .collect();
        let (mut qs, mut ks, mut vs, mut gs) = (vec![], vec![], vec![], vec![]);
        for (pos, x) in xs.iter().enumerate() {
            let h = rms(x, &t("blk.0.attn_norm.weight"));
            let qrows = if v.gate { 2 * nh * hd } else { nh * hd };
            let qr = mv(&t("blk.0.attn_q.weight"), qrows, &h);
            let (mut q, mut g) = (vec![], vec![]);
            for hh in 0..nh {
                let base = if v.gate { 2 * hh * hd } else { hh * hd };
                q.extend(rms(&qr[base..base + hd], &qn));
                if v.gate {
                    g.extend_from_slice(&qr[base + hd..base + 2 * hd]);
                }
            }
            let mut k = vec![];
            let kr = mv(&t("blk.0.attn_k.weight"), nkv * hd, &h);
            for hh in 0..nkv {
                k.extend(rms(&kr[hh * hd..(hh + 1) * hd], &kn));
            }
            let mut q = rot(&q, pos);
            if let Some((b, o)) = v.llama4 {
                let s = 1.0 + b * (1.0 + (pos / o) as f64).ln();
                q.iter_mut().for_each(|a| *a *= s);
            }
            qs.push(q);
            ks.push(rot(&k, pos));
            vs.push(mv(&t("blk.0.attn_v.weight"), nkv * hd, &h));
            gs.push(g);
        }
        let sm = 1.0 / (hd as f64).sqrt();
        let last = xs.len() - 1;
        for pos in 0..xs.len() {
            let mut ctx = vec![0f64; nh * hd];
            for h in 0..nh {
                let kvh = h * nkv / nh;
                let lg: Vec<f64> = (0..=pos)
                    .map(|p| {
                        (0..hd)
                            .map(|i| qs[pos][h * hd + i] * ks[p][kvh * hd + i])
                            .sum::<f64>()
                            * sm
                    })
                    .collect();
                let m = lg.iter().cloned().fold(f64::MIN, f64::max);
                let ex: Vec<f64> = lg.iter().map(|l| (l - m).exp()).collect();
                let z: f64 = ex.iter().sum();
                for (p, e) in ex.iter().enumerate() {
                    for i in 0..hd {
                        ctx[h * hd + i] += e / z * vs[p][kvh * hd + i];
                    }
                }
            }
            if v.gate {
                ctx.iter_mut()
                    .zip(&gs[pos])
                    .for_each(|(a, g)| *a /= 1.0 + (-g).exp());
            }
            let o = mv(&t("blk.0.attn_output.weight"), d, &ctx);
            xs[pos].iter_mut().zip(&o).for_each(|(a, b)| *a += b);
        }
        let x = &mut xs[last];
        let h = rms(x, &t("blk.0.ffn_norm.weight"));
        let g = mv(&t("blk.0.ffn_gate.weight"), spec.ffn_dim, &h);
        let u = mv(&t("blk.0.ffn_up.weight"), spec.ffn_dim, &h);
        let act: Vec<f64> = g
            .iter()
            .zip(&u)
            .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
            .collect();
        let f = mv(&t("blk.0.ffn_down.weight"), d, &act);
        x.iter_mut().zip(&f).for_each(|(a, b)| *a += b);
        mv(
            &t("output.weight"),
            spec.vocab,
            &rms(x, &t("output_norm.weight")),
        )
        .iter()
        .map(|a| *a as f32)
        .collect()
    }

    #[test]
    fn w3_8_variants_match_naive_reference() {
        use cautreo_formats::MetaValue as M;
        let mut spec = SynthSpec::tiny("qwen3");
        spec.n_layers = 1;
        // (name, gate, offset, rot_dim, yarn(factor, orig), llama4 beta)
        type Case = (
            &'static str,
            bool,
            f64,
            usize,
            Option<(f64, f64)>,
            Option<f64>,
        );
        let cases: [Case; 7] = [
            ("baseline", false, 0.0, 8, None, None),
            ("gate", true, 0.0, 8, None, None),
            ("offset", false, 1.0, 8, None, None),
            ("partial", false, 0.0, 4, None, None),
            ("yarn", false, 0.0, 8, Some((4.0, 4.0)), None),
            ("llama4", false, 0.0, 8, None, Some(0.5)),
            ("all", true, 1.0, 4, Some((8.0, 4.0)), Some(0.3)),
        ];
        let mut outs = Vec::new();
        for (name, gate, off, rot, yarn, l4) in cases {
            spec.output_gate = gate;
            let mut src = SynthModel::build(&spec);
            if off != 0.0 {
                src.set_meta("cautreo.norm_weight_offset", M::Float(off));
            }
            src.set_meta("qwen3.rope.dimension_count", M::Int(rot as i64));
            let (mut inv, mut fac) = (None, 1.0);
            let mut orig = 4usize;
            if let Some((factor, o)) = yarn {
                orig = o as usize;
                src.set_meta("qwen3.rope.scaling.type", M::Str("yarn".into()));
                src.set_meta("qwen3.rope.scaling.factor", M::Float(factor));
                src.set_meta("qwen3.rope.scaling.original_context_length", M::Float(o));
                src.set_meta("qwen3.rope.scaling.yarn_mscale", M::Float(1.0));
                src.set_meta("qwen3.rope.scaling.yarn_mscale_all_dim", M::Float(0.5));
                fac = (0.1 * factor.ln() + 1.0) / (0.05 * factor.ln() + 1.0);
                // definition-based table: extrapolate above beta_fast rotations, interpolate
                // below beta_slow, linear in the dim index in between (floor/ceil, clamped).
                let (r, th) = (rot as f64, 10000f64);
                let pi2 = 2.0 * std::f64::consts::PI;
                let idx = |b: f64| -(r / 2.0) * (b * pi2 / o).ln() / th.ln();
                let lo = idx(32.0).floor().max(0.0);
                let mut hi = idx(1.0).ceil().min(r - 1.0);
                if lo == hi {
                    hi += 0.001;
                }
                inv = Some(
                    (0..rot / 2)
                        .map(|i| {
                            let e = th.powf(-2.0 * i as f64 / r);
                            let t = ((i as f64 - lo) / (hi - lo)).clamp(0.0, 1.0);
                            e / factor * t + e * (1.0 - t)
                        })
                        .collect(),
                );
            }
            if let Some(b) = l4 {
                src.set_meta("qwen3.rope.llama4_scaling_beta", M::Float(b));
                src.set_meta(
                    "qwen3.rope.scaling.original_context_length",
                    M::Float(orig as f64),
                );
            }
            let v = Variant {
                gate,
                off,
                rot,
                inv,
                fac,
                llama4: l4.map(|b| (b, orig)),
            };
            let want = naive_variant(&src, &spec, &v);
            let m = DecoderModel::load(src).unwrap();
            let got = m.forward(&PROMPT, m.new_state().as_mut()).unwrap();
            let err = rel_err(&got, &want);
            assert!(err <= 1e-4, "{name}: rel err {err}");
            // incremental decode agrees with recompute for every variant
            incremental_matches_recompute(&m);
            outs.push(got);
        }
        // every variant really changes the output (the reference is not vacuous)
        for (i, o) in outs.iter().enumerate().skip(1) {
            assert!(rel_err(o, &outs[0]) > 1e-3, "case {i} equals baseline");
        }
    }

    #[test]
    fn bad_rope_metadata_is_rejected() {
        use cautreo_formats::MetaValue as M;
        let spec = SynthSpec::tiny("qwen3");
        let mut s = SynthModel::build(&spec);
        s.set_meta("qwen3.rope.dimension_count", M::Int(3));
        assert!(DecoderModel::load(s).is_err());
        let mut s = SynthModel::build(&spec);
        s.set_meta("qwen3.rope.scaling.type", M::Str("yarn".into()));
        assert!(DecoderModel::load(s).is_err()); // no factor
        let mut s = SynthModel::build(&spec);
        let sec = |v: [i64; 3]| M::Array(v.iter().map(|i| M::Int(*i)).collect());
        s.set_meta("qwen3.rope.mrope_section", sec([1, 1, 1]));
        assert!(DecoderModel::load(s).is_err()); // 3*2 != 8
        let mut s = SynthModel::build(&spec);
        s.set_meta("qwen3.rope.mrope_section", sec([2, 1, 1]));
        assert!(DecoderModel::load(s).is_ok());
    }

    #[test]
    fn config_scalars_match_naive_reference() {
        use cautreo_formats::MetaValue as M;
        let mut spec = SynthSpec::tiny("llama");
        spec.n_layers = 1;
        let cases: [(&str, Option<f64>, f64, f64, f64); 6] = [
            ("defaults", None, 1.0, 1.0, 1.0),
            ("attn", Some(0.3), 1.0, 1.0, 1.0),
            ("emb", None, 2.5, 1.0, 1.0),
            ("res", None, 1.0, 0.4, 1.0),
            ("logit", None, 1.0, 1.0, 8.0),
            ("all", Some(0.125), 3.0, 0.22, 4.0),
        ];
        for neox in [false, true] {
            for (name, a, e, r, l) in cases {
                let mut src = SynthModel::build(&spec);
                if let Some(a) = a {
                    src.set_meta("llama.attention.scale", M::Float(a));
                }
                src.set_meta("llama.embedding_scale", M::Float(e));
                src.set_meta("llama.residual_scale", M::Float(r));
                src.set_meta("llama.logit_scale", M::Float(l));
                if neox {
                    src.set_meta("cautreo.rope_layout", M::Str("neox".into()));
                }
                let want = naive_scaled(&src, &spec, neox, (a, e, r, l));
                let m = DecoderModel::load(src).unwrap();
                let got = m.forward(&PROMPT, m.new_state().as_mut()).unwrap();
                let err = rel_err(&got, &want);
                assert!(err <= 1e-4, "{name} neox={neox}: rel err {err}");
            }
        }
        // The scalars actually matter (guards against a reference that ignores them).
        let base = DecoderModel::load(SynthModel::build(&spec)).unwrap();
        let mut s2 = SynthModel::build(&spec);
        s2.set_meta("llama.attention.scale", M::Float(0.9));
        let scaled = DecoderModel::load(s2).unwrap();
        let a = base.forward(&PROMPT, base.new_state().as_mut()).unwrap();
        let b = scaled
            .forward(&PROMPT, scaled.new_state().as_mut())
            .unwrap();
        assert!(rel_err(&a, &b) > 1e-3);
    }

    #[test]
    fn rope_layout_override_and_bad_values() {
        use cautreo_formats::MetaValue as M;
        let spec = SynthSpec::tiny("llama");
        let mut m = SynthModel::build(&spec);
        m.set_meta("cautreo.rope_layout", M::Str("neox".into()));
        assert_eq!(load(&spec).shape.rope_style, crate::RopeStyle::Interleaved);
        assert_eq!(
            DecoderModel::load(m).unwrap().shape.rope_style,
            crate::RopeStyle::NeoX
        );
        let mut m = SynthModel::build(&spec);
        m.set_meta("cautreo.rope_layout", M::Str("zigzag".into()));
        assert!(DecoderModel::load(m).err().unwrap().contains("rope_layout"));
        let mut m = SynthModel::build(&spec);
        m.set_meta("llama.logit_scale", M::Float(0.0));
        assert!(DecoderModel::load(m).err().unwrap().contains("logit_scale"));
    }

    #[test]
    fn granite_arch_loads_like_llama() {
        let g = load(&SynthSpec::tiny("granite"));
        assert_eq!(g.config().arch, crate::Arch::Granite);
        assert_eq!(g.shape.rope_style, crate::RopeStyle::Interleaved);
        let l = load(&SynthSpec::tiny("llama"));
        let a = g.forward(&PROMPT, g.new_state().as_mut()).unwrap();
        let b = l.forward(&PROMPT, l.new_state().as_mut()).unwrap();
        assert!(rel_err(&a, &b) <= 1e-6);
    }

    #[test]
    fn forward_all_matches_incremental_and_batches() {
        let m = model("llama", |_| {});
        let mut inc = m.new_state();
        let want: Vec<Vec<f32>> = PROMPT
            .iter()
            .map(|t| m.forward(&[*t], inc.as_mut()).unwrap())
            .collect();
        for b in [1, 4, 64] {
            let m = DecoderModel::load(SynthModel::build(&SynthSpec::tiny("llama")))
                .unwrap()
                .with_prefill_batch(b);
            let mut st = m.new_state();
            let got = m.forward_all(&PROMPT, st.as_mut()).unwrap();
            assert_eq!(got.len(), PROMPT.len());
            for (g, w) in got.iter().zip(&want) {
                assert!(rel_err(g, w) <= 1e-5, "batch {b}");
            }
            assert_eq!(m.state_len(st.as_ref()), Some(PROMPT.len()));
        }
    }

    #[test]
    fn forward_all_with_hidden_logits_identical_and_hidden_is_head_input() {
        let m = model("llama", |s| s.tie_embeddings = false);
        let a = m.forward_all(&PROMPT, m.new_state().as_mut()).unwrap();
        let (l, h) = m
            .forward_all_with_hidden(&PROMPT, m.new_state().as_mut())
            .unwrap();
        assert_eq!(a, l);
        assert_eq!(h.len(), PROMPT.len());
        assert!(h.iter().all(|r| r.len() == m.config().d_model));
        // logits == head(hidden): recompute with the dequantised output matrix.
        let w = SynthModel::build(&SynthSpec::tiny("llama")).tensor_f32("output.weight");
        let (d, v) = (m.config().d_model, m.config().vocab);
        for (hr, lr) in h.iter().zip(&l) {
            let want: Vec<f32> = (0..v)
                .map(|j| (0..d).map(|i| w[j * d + i] * hr[i]).sum())
                .collect();
            assert!(rel_err(lr, &want) <= 1e-5);
        }
    }

    #[test]
    fn layer_plan_sources() {
        use cautreo_formats::MetaValue as M;
        let plan = |f: &dyn Fn(&mut SynthModel)| {
            let mut m = SynthModel::build(&SynthSpec::tiny("gemma3"));
            m.set_meta("gemma3.block_count", M::Int(6));
            f(&mut m);
            LayerPlan::from_source(&m, 6)
        };
        let slide = AttnKind::Sliding(4);
        let p = plan(&|m| m.set_meta("gemma3.attention.sliding_window", M::Int(4))).unwrap();
        assert_eq!(p.kinds, vec![slide; 6]);
        let p = plan(&|m| {
            m.set_meta("gemma3.attention.sliding_window", M::Int(4));
            m.set_meta("gemma3.attention.sliding_window_pattern", M::Int(3));
        })
        .unwrap();
        assert_eq!(
            p.kinds,
            [slide, slide, AttnKind::Full, slide, slide, AttnKind::Full]
        );
        let p = plan(&|m| {
            m.set_meta("gemma3.attention.sliding_window", M::Int(4));
            let v = [true, false, true, true, false, true].map(M::Bool);
            m.set_meta(
                "gemma3.attention.sliding_window_pattern",
                M::Array(v.to_vec()),
            );
        })
        .unwrap();
        assert_eq!(p.kinds[1], AttnKind::Full);
        assert_eq!(p.kinds[0], slide);
        // No ssm keys but linear requested -> explicit error.
        let e = plan(&|m| m.set_meta("gemma3.full_attention_interval", M::Int(4))).unwrap_err();
        assert!(e.contains("ssm"), "{e}");
        let p = plan(&|m| {
            m.set_meta("gemma3.full_attention_interval", M::Int(4));
            for (k, v) in [
                ("conv_kernel", 4),
                ("state_size", 8),
                ("group_count", 2),
                ("time_step_rank", 4),
                ("inner_size", 32),
            ] {
                m.set_meta(&format!("gemma3.ssm.{k}"), M::Int(v));
            }
        })
        .unwrap();
        assert_eq!(p.kinds.iter().filter(|k| **k == AttnKind::Full).count(), 1);
        assert_eq!(p.kinds[3], AttnKind::Full);
        assert_eq!(p.linear.unwrap().d_v, 8);
        let e = plan(&|m| {
            m.set_meta(
                "gemma3.attention.layer_types",
                M::Array(vec![M::Str("sliding_attention".into()); 6]),
            );
        })
        .unwrap_err();
        assert!(e.contains("sliding_window"), "{e}");
    }
}
