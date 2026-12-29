//! Generic pre-norm decoder (RMSNorm, RoPE, GQA, SwiGLU; optional qk-norm, qkv bias, tied
//! embeddings) driven by a `ModelSource`. All matmuls go through `&dyn Backend`.
//!
//! `State` (a contract trait with no methods) cannot be downcast, so the KV cache is not stored
//! in the state object itself. Each model owns a registry `address of state -> KvCache`; the
//! state handed out by `new_state` is a small handle whose heap address is the key (and whose
//! `Drop` frees the entry). `forward` recovers the key from the `&mut dyn State` data pointer.
//! No `unsafe`, no contract change. A foreign or forged state is rejected with an error.
use crate::attention::{attend, attend_par, rope_heads, AttnShape};
use crate::kv_store::{kv_keep_tail_tokens, KvBuf};
use crate::config::{
    arch_name, config_from_source, rope_style_from_source, scalars_from_source, Scalars,
};
use crate::layers::{
    attend_window, linear_prefill, linear_step_th, AttnKind, LayerPlan, LinearParams, LinearShape, LinearState,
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

/// 128 tokens per sweep where the AMX tile kernels run (each weight block is then reused by 8
/// token tiles; measured faster on the 4B model), 64 elsewhere (AVX-512 VNNI is a little faster
/// at 64).
fn default_prefill_batch() -> usize {
    #[cfg(target_arch = "x86_64")]
    if cautreo_kernels::amx::amx_ok() {
        return 2 * DEFAULT_PREFILL_BATCH;
    }
    DEFAULT_PREFILL_BATCH
}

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
        /// Tiered FFN (`cautreo.tier.<down>` = hot width): `down` holds the first `hot` neuron
        /// columns at their original precision, `down_cold` the rest (deeper quantisation).
        down_cold: Option<(TensorInfo, usize)>,
    },
    Moe(MoeLayer),
}

#[derive(Default, Clone)]
struct KvCache {
    /// IEEE f16 bits in RAM or unlinked sparse SSD mmap file (see `kv_store::KvBuf`).
    k: Vec<KvBuf>,
    v: Vec<KvBuf>,
    /// Recurrent state of linear-attention layers (`None` for KV layers).
    lin: Vec<Option<LinearState>>,
    len: usize,
}

type Registry = Mutex<HashMap<usize, KvCache>>;

fn cache_bytes(c: &KvCache) -> usize {
    let kv: usize = c.k.iter().chain(&c.v).map(|v| v.ram_bytes()).sum();
    kv + c.lin.iter().flatten().map(|l| l.bytes()).sum::<usize>()
}

/// A saved session state (see `DecoderModel::snapshot`).
#[derive(Clone)]
pub struct Snapshot {
    cache: KvCache,
}

impl Snapshot {
    /// Token position the snapshot was taken at.
    pub fn len(&self) -> usize {
        self.cache.len
    }
    pub fn is_empty(&self) -> bool {
        self.cache.len == 0
    }
    /// Bytes of RAM the snapshot holds.
    pub fn bytes(&self) -> usize {
        cache_bytes(&self.cache)
    }
}

/// Rollback point for speculative decoding (see `DecoderModel::mark`).
#[derive(Default)]
pub struct Mark {
    len: usize,
    lin: Vec<Option<LinearState>>,
}

impl Mark {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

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
        // `<a>.attention.output_gate`; llama.cpp qwen35/qwen3next GGUFs omit the key (the gate is
        // implied by the arch), so without it infer from a full layer's doubled `attn_q` rows.
        let out_gate = match s.meta(&format!("{}.attention.output_gate", arch_name(s)?)) {
            Some(cautreo_formats::MetaValue::Bool(b)) => *b,
            _ => s.tensors().iter().any(|t| {
                t.name.starts_with("blk.")
                    && t.name.ends_with(".attn_q.weight")
                    && t.shape.iter().product::<usize>() == 2 * q_dim * d
            }),
        };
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
                        sigmoid_gate: false,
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
                _ => {
                    let hot = match s.meta(&format!("cautreo.tier.{}", p("ffn_down.weight"))) {
                        Some(cautreo_formats::MetaValue::Int(h)) if *h > 0 && (*h as usize) < cfg.ffn_dim => Some(*h as usize),
                        Some(_) => return Err(format!("bad cautreo.tier for layer {l}")),
                        None => None,
                    };
                    Ffn::Dense {
                        gate: load_lin(s, &mut splits, &p("ffn_gate.weight"), cfg.ffn_dim, d)?,
                        up: load_lin(s, &mut splits, &p("ffn_up.weight"), cfg.ffn_dim, d)?,
                        down: load_lin(s, &mut splits, &p("ffn_down.weight"), d, hot.unwrap_or(cfg.ffn_dim))?,
                        down_cold: match hot {
                            Some(h) => Some((load_mat(s, &p("ffn_down_cold.weight"), d, cfg.ffn_dim - h)?, h)),
                            None => None,
                        },
                    }
                }
            };
            let mut attn_norm = load_vec(s, &p("attn_norm.weight"), d)?;
            add_offset(&mut attn_norm, norm_off);
            // llama.cpp qwen35/qwen3next name the pre-FFN norm `post_attention_norm`.
            let ffn_norm_name = if find(s, &p("ffn_norm.weight")).is_none()
                && find(s, &p("post_attention_norm.weight")).is_some()
            {
                p("post_attention_norm.weight")
            } else {
                p("ffn_norm.weight")
            };
            let mut ffn_norm = load_vec(s, &ffn_norm_name, d)?;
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
            prefill_batch: default_prefill_batch(),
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
    /// Copy of a session's whole state (attention KV and linear-attention recurrence) at its
    /// current position, to be restored later into any session of this model.
    pub fn snapshot(&self, state: &dyn State) -> Result<Snapshot, String> {
        let key = state as *const dyn State as *const () as usize;
        let m = self.reg.lock().map_err(|_| "state registry poisoned")?;
        let c = m.get(&key).ok_or("state does not belong to this model")?;
        Ok(Snapshot { cache: c.clone() })
    }

    /// Puts `snap` into `state` (replacing what it held). Generation then continues exactly as
    /// it would have from the moment the snapshot was taken.
    pub fn restore(&self, state: &mut dyn State, snap: &Snapshot) -> Result<(), String> {
        let key = state as *const dyn State as *const () as usize;
        let mut m = self.reg.lock().map_err(|_| "state registry poisoned")?;
        let c = m.get_mut(&key).ok_or("state does not belong to this model")?;
        if c.k.len() != snap.cache.k.len() || c.lin.len() != snap.cache.lin.len() {
            return Err("snapshot comes from another model".into());
        }
        c.clone_from(&snap.cache);
        Ok(())
    }

    /// Cheap rollback point for speculative decoding: records the position and copies only the
    /// linear-attention recurrence (attention KV is simply truncated on `rollback`). Reuses the
    /// buffers of `into` so a decode loop allocates nothing after the first call.
    pub fn mark(&self, state: &dyn State, into: &mut Mark) -> Result<(), String> {
        let key = state as *const dyn State as *const () as usize;
        let m = self.reg.lock().map_err(|_| "state registry poisoned")?;
        let c = m.get(&key).ok_or("state does not belong to this model")?;
        into.len = c.len;
        crate::layers::copy_states_par(&mut into.lin, &c.lin);
        Ok(())
    }

    /// Puts `state` back to the point `mark` recorded (it must not have been rolled back past it).
    pub fn rollback(&self, state: &mut dyn State, mk: &Mark) -> Result<(), String> {
        let key = state as *const dyn State as *const () as usize;
        let mut m = self.reg.lock().map_err(|_| "state registry poisoned")?;
        let c = m.get_mut(&key).ok_or("state does not belong to this model")?;
        if mk.len > c.len || mk.lin.len() != c.lin.len() {
            return Err("rollback: mark is not from this session's past".into());
        }
        if c.len > 0 {
            for v in c.k.iter_mut().chain(c.v.iter_mut()) {
                let w = v.len() / c.len;
                v.truncate(w * mk.len);
            }
        }
        c.len = mk.len;
        crate::layers::copy_states_par(&mut c.lin, &mk.lin);
        Ok(())
    }

    /// Bytes held by a session's state (what one live session costs beyond the shared weights).
    pub fn state_bytes(&self, state: &dyn State) -> usize {
        let key = state as *const dyn State as *const () as usize;
        self.reg.lock().ok().and_then(|m| m.get(&key).map(cache_bytes)).unwrap_or(0)
    }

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

    /// Several projections of one token in one backend dispatch (values equal one `mv` each).
    fn mv_many(&self, items: &mut [(&TensorInfo, &[f32], &mut [f32])]) -> Result<(), String> {
        if items.iter().any(|(t, _, _)| self.splits.contains_key(&t.name)) {
            for (t, x, y) in items.iter_mut() {
                self.mv(t, x, y)?;
            }
            return Ok(());
        }
        let mut jobs = Vec::with_capacity(items.len());
        for (t, x, y) in items.iter_mut() {
            let bytes = self.src.tensor_bytes(t).map_err(|e| format!("`{}`: {e}", t.name))?;
            let w = WeightView::new(t.dtype, t.shape[0], t.shape[1], bytes)
                .map_err(|e| format!("`{}`: {e}", t.name))?;
            assert_eq!(y.len(), w.rows);
            jobs.push(cautreo_kernels::MvJob { w, x, y: y.as_mut_ptr() });
        }
        // SAFETY: every output is a distinct `&mut` slice of exactly `rows` floats.
        unsafe { self.be.matvec_many(&jobs) };
        Ok(())
    }

    /// Batched projection (A2): `ys[t*rows + r] = (W xs_t)[r]` for `n` tokens; bit-identical to
    /// `n` calls of `mv`.
    fn mm(&self, t: &TensorInfo, xs: &[f32], n: usize, ys: &mut [f32]) -> Result<(), String> {
        let rows = t.shape[0];
        assert_eq!(ys.len(), n * rows);
        let parts: Vec<(std::ops::Range<usize>, &TensorInfo)> = match self.splits.get(&t.name) {
            Some(p) => p.iter().map(|(r, sub)| (r.clone(), sub)).collect(),
            None => vec![(0..rows, t)],
        };
        for (rr, sub) in parts {
            let bytes = self
                .src
                .tensor_bytes(sub)
                .map_err(|e| format!("`{}`: {e}", sub.name))?;
            let w = WeightView::new(sub.dtype, sub.shape[0], sub.shape[1], bytes)
                .map_err(|e| format!("`{}`: {e}", sub.name))?;
            assert!(rr.start + w.rows <= rows);
            // SAFETY: ys has n*rows elements; part rows [rr.start, rr.start+w.rows) of every
            // token are inside it and we hold the only (exclusive) borrow.
            unsafe {
                self.be
                    .matmul(&w, xs, n, ys.as_mut_ptr().add(rr.start), rows)
            };
        }
        Ok(())
    }

    /// True when every layer has a dense FFN (full attention, gated or not, or Gated DeltaNet),
    /// the shape the batched prefill handles; MoE models keep the per-token path.
    fn batchable(&self) -> bool {
        std::env::var("CAUTREO_BATCH_PREFILL").as_deref() != Ok("0")
            && self.layers.iter().all(|l| matches!(&l.ffn, Ffn::Dense { .. }))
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
            cautreo_kernels::packed::embed_row(&emb, *tok as usize, &mut x[t * d..(t + 1) * d]);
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
            v_tiled: false,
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
                        let _sp = crate::prof::span(7);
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
                        cache.k[li].push_f32(&k);
                        cache.v[li].push_f32(&v);
                        if cache.k[li].is_disk() && pos >= 64 && pos.is_multiple_of(64) {
                            cache.k[li].advise_seq();
                            cache.v[li].advise_seq();
                        }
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
                            _ => attend_par(
                                self.be.as_ref(),
                                &self.shape,
                                &q,
                                &cache.k[li],
                                &cache.v[li],
                                pos + 1,
                                &mut ctx[..q_dim],
                                self.be.threads(),
                            ),
                        }
                        if cache.k[li].is_disk() && pos % 64 == 63 {
                            let keep = kv_keep_tail_tokens() * k.len();
                            cache.k[li].evict_cold(keep);
                            cache.v[li].evict_cold(keep);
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
                        let sp = crate::prof::span(5);
                        self.mv_many(&mut [
                            (&la.qkv, &h, &mut lqkv),
                            (&la.gate, &h, &mut lz),
                            (&la.alpha, &h, &mut la_),
                            (&la.beta, &h, &mut lb),
                        ])?;
                        drop(sp);
                        let sp = crate::prof::span(6);
                        linear_step_th(
                            sh,
                            &la.params,
                            c.norm_eps,
                            st,
                            &lqkv,
                            &lz,
                            &la_,
                            &lb,
                            &mut ctx[..sh.value_dim()],
                            self.be.threads(),
                        );
                        drop(sp);
                        let _sp = crate::prof::span(5);
                        self.mv(&la.out, &ctx[..sh.value_dim()], &mut o)?;
                    }
                }
                xt.iter_mut().zip(&o).for_each(|(a, b)| *a += b * rs);

                self.be.rmsnorm(xt, &l.ffn_norm, c.norm_eps, &mut h);
                match &l.ffn {
                    Ffn::Dense { gate, up, down, down_cold } => {
                        self.mv(gate, &h, &mut g)?;
                        self.mv(up, &h, &mut u)?;
                        self.be.silu_mul(&mut g, &u);
                        match down_cold {
                            None => self.mv(down, &g, &mut f)?,
                            Some((dc, hot)) => {
                                self.mv(down, &g[..*hot], &mut f)?;
                                let mut t = vec![0f32; f.len()];
                                self.mv(dc, &g[*hot..], &mut t)?;
                                f.iter_mut().zip(&t).for_each(|(a, b)| *a += b);
                            }
                        }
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

    /// Prefill of several tokens with every projection batched over the chunk (A2). Same
    /// arithmetic as `run_chunk` (projections are bit-identical; attention still runs token by
    /// token in order), but each weight tile is read once per chunk instead of once per token.
    fn run_chunk_batched(&self, toks: &[u32], cache: &mut KvCache) -> Result<Vec<f32>, String> {
        self.run_segs(toks, &mut [cache], &[toks.len()])
    }

    /// Batched forward over several sequences at once: `toks` holds `lens[s]` consecutive tokens
    /// for each sequence `s`, continuing `caches[s]`. Every weight is read once for all rows
    /// (sessions share one model and one pass); attention and the linear recurrence still use
    /// each sequence's own state. Returns the final hidden row of every token.
    fn run_segs(
        &self,
        toks: &[u32],
        caches: &mut [&mut KvCache],
        lens: &[usize],
    ) -> Result<Vec<f32>, String> {
        let c = &self.cfg;
        let (d, n) = (c.d_model, toks.len());
        let (q_dim, kv_dim) = (self.shape.q_dim(), self.shape.kv_dim());
        assert_eq!(caches.len(), lens.len());
        assert_eq!(lens.iter().sum::<usize>(), n);
        let mut starts = Vec::with_capacity(lens.len() + 1);
        starts.push(0usize);
        let (mut rpos, mut rseg) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for (s, &ln) in lens.iter().enumerate() {
            let p0 = caches[s].len;
            for t in 0..ln {
                rpos.push(p0 + t);
                rseg.push(s);
            }
            starts.push(starts[s] + ln);
        }
        let (rpos, rseg) = (&rpos, &rseg);
        let emb_bytes = self
            .src
            .tensor_bytes(&self.embd)
            .map_err(|e| format!("token_embd.weight: {e}"))?;
        let emb = WeightView::new(self.embd.dtype, c.vocab, d, emb_bytes)
            .map_err(|e| format!("token_embd.weight: {e}"))?;
        let mut x = vec![0f32; n * d];
        for (t, tok) in toks.iter().enumerate() {
            cautreo_kernels::packed::embed_row(&emb, *tok as usize, &mut x[t * d..(t + 1) * d]);
        }
        if self.scalars.embedding_scale != 1.0 {
            x.iter_mut()
                .for_each(|v| *v *= self.scalars.embedding_scale);
        }
        let rs = self.scalars.residual_scale;
        let th = self.be.threads().min(n).max(1);
        let _p0 = std::time::Instant::now();
        let mut prof = [0f64; 2];
        let mut prof_lin = 0f64;
        let mut hs = vec![0f32; n * d];
        let (mut qs, mut ks, mut vs) = (
            vec![0f32; n * q_dim],
            vec![0f32; n * kv_dim],
            vec![0f32; n * kv_dim],
        );
        let lin_sh = self.plan.linear;
        let lvd = lin_sh.map_or(0, |s| s.value_dim());
        let mut ctxs = vec![0f32; n * q_dim.max(lvd)];
        let mut os = vec![0f32; n * d];
        let any_gate = self.layers.iter().any(|l| matches!(&l.attn, Attn::Full(fa) if fa.out_gate));
        let (mut qraw, mut gates) = if any_gate {
            (vec![0f32; n * 2 * q_dim], vec![0f32; n * q_dim])
        } else {
            (Vec::new(), Vec::new())
        };
        let (mut lqkv, mut lz, mut la_, mut lb) = match lin_sh {
            Some(sh) => (
                vec![0f32; n * sh.conv_dim()],
                vec![0f32; n * sh.value_dim()],
                vec![0f32; n * sh.n_v_heads],
                vec![0f32; n * sh.n_v_heads],
            ),
            None => (Vec::new(), Vec::new(), Vec::new(), Vec::new()),
        };
        let (mut gs, mut us) = (vec![0f32; n * c.ffn_dim], vec![0f32; n * c.ffn_dim]);
        for (li, l) in self.layers.iter().enumerate() {
            let (gate, up, down) = match &l.ffn {
                Ffn::Dense { gate, up, down, .. } => (gate, up, down),
                _ => return Err("batched prefill on unsupported layer".into()),
            };
            par_rows(th, &mut hs, d, &|t, h| {
                self.be.rmsnorm(&x[t * d..(t + 1) * d], &l.attn_norm, c.norm_eps, h)
            });
            let fa = match &l.attn {
                Attn::Full(fa) => fa,
                Attn::Linear(la) => {
                    // Gated DeltaNet: the four input projections and the output projection are
                    // batched; the recurrence itself runs token by token in order (same
                    // arithmetic as `run_chunk`).
                    let sh = lin_sh.as_ref().ok_or("missing linear shape")?;
                    let vd = sh.value_dim();
                    let _pt = std::time::Instant::now();
                    self.mm(&la.qkv, &hs, n, &mut lqkv)?;
                    self.mm(&la.gate, &hs, n, &mut lz)?;
                    self.mm(&la.alpha, &hs, n, &mut la_)?;
                    self.mm(&la.beta, &hs, n, &mut lb)?;
                    prof[0] += _pt.elapsed().as_secs_f64();
                    let _pa = std::time::Instant::now();
                    let _pl = std::time::Instant::now();
                    let (cd, nv) = (sh.conv_dim(), sh.n_v_heads);
                    for (s, cache) in caches.iter_mut().enumerate() {
                        let (a, b) = (starts[s], starts[s + 1]);
                        if a == b {
                            continue;
                        }
                        let st = cache.lin[li].as_mut().ok_or("missing linear state")?;
                        linear_prefill(
                            sh,
                            &la.params,
                            c.norm_eps,
                            st,
                            b - a,
                            &lqkv[a * cd..b * cd],
                            &lz[a * vd..b * vd],
                            &la_[a * nv..b * nv],
                            &lb[a * nv..b * nv],
                            &mut ctxs[a * vd..b * vd],
                            self.be.threads(),
                        );
                    }
                    prof_lin += _pl.elapsed().as_secs_f64();
                    prof[1] += _pa.elapsed().as_secs_f64();
                    let _pt = std::time::Instant::now();
                    self.mm(&la.out, &ctxs[..n * vd], n, &mut os)?;
                    prof[0] += _pt.elapsed().as_secs_f64();
                    x.iter_mut().zip(&os).for_each(|(a, b)| *a += b * rs);
                    self.ffn_batched(l, th, n, &mut x, &mut hs, &mut gs, &mut us, &mut os, &mut prof)?;
                    continue;
                }
            };
            let _pt = std::time::Instant::now();
            if fa.out_gate {
                // wq rows per head: [q (hd), gate (hd)]; the q bias belongs to the doubled
                // projection, as in `run_chunk`.
                self.mm(&fa.wq, &hs, n, &mut qraw)?;
                let hd = c.head_dim;
                let (qr, qd) = (&qraw, 2 * q_dim);
                par_rows(th, &mut qs, q_dim, &|t, q| {
                    let row = &qr[t * qd..(t + 1) * qd];
                    for hh in 0..c.n_heads {
                        q[hh * hd..(hh + 1) * hd].copy_from_slice(&row[2 * hh * hd..(2 * hh + 1) * hd]);
                    }
                    if let Some(b) = &fa.bq {
                        for hh in 0..c.n_heads {
                            let bb = &b[2 * hh * hd..(2 * hh + 1) * hd];
                            q[hh * hd..(hh + 1) * hd].iter_mut().zip(bb).for_each(|(a, b)| *a += b);
                        }
                    }
                });
                par_rows(th, &mut gates, q_dim, &|t, g| {
                    let row = &qr[t * qd..(t + 1) * qd];
                    for hh in 0..c.n_heads {
                        g[hh * hd..(hh + 1) * hd]
                            .copy_from_slice(&row[(2 * hh + 1) * hd..(2 * hh + 2) * hd]);
                    }
                    if let Some(b) = &fa.bq {
                        for hh in 0..c.n_heads {
                            let bb = &b[(2 * hh + 1) * hd..(2 * hh + 2) * hd];
                            g[hh * hd..(hh + 1) * hd].iter_mut().zip(bb).for_each(|(a, b)| *a += b);
                        }
                    }
                });
            } else {
                self.mm(&fa.wq, &hs, n, &mut qs)?;
            }
            prof[0] += _pt.elapsed().as_secs_f64();
            let _pt = std::time::Instant::now();
            self.mm(&fa.wk, &hs, n, &mut ks)?;
            prof[0] += _pt.elapsed().as_secs_f64();
            let _pt = std::time::Instant::now();
            self.mm(&fa.wv, &hs, n, &mut vs)?;
            prof[0] += _pt.elapsed().as_secs_f64();
            // Per-token bias, q/k norm and RoPE, as separate q / k / v passes over the tokens
            // (each token is independent, so this is bit-identical to one sequential loop).
            let plain = self.rope.is_plain(c.head_dim);
            let (st, rth, hd) = (self.shape.rope_style, self.shape.rope_theta, c.head_dim);
            par_rows(th, &mut qs, q_dim, &|t, q| {
                if let (Some(b), false) = (&fa.bq, fa.out_gate) {
                    q.iter_mut().zip(b).for_each(|(a, b)| *a += b);
                }
                if let (Some(qn), Some(_)) = (&fa.q_norm, &fa.k_norm) {
                    self.head_norm(q, qn);
                }
                if plain {
                    rope_heads(self.be.as_ref(), &self.shape, q, c.n_heads, rpos[t]);
                } else {
                    rope_heads_ext(self.be.as_ref(), st, rth, &self.rope, hd, q, rpos[t], true);
                }
            });
            par_rows(th, &mut ks, kv_dim, &|t, k| {
                if let Some(b) = &fa.bk {
                    k.iter_mut().zip(b).for_each(|(a, b)| *a += b);
                }
                if let (Some(_), Some(kn)) = (&fa.q_norm, &fa.k_norm) {
                    self.head_norm(k, kn);
                }
                if plain {
                    rope_heads(self.be.as_ref(), &self.shape, k, c.n_kv_heads, rpos[t]);
                } else {
                    rope_heads_ext(self.be.as_ref(), st, rth, &self.rope, hd, k, rpos[t], false);
                }
            });
            if let Some(b) = &fa.bv {
                par_rows(th, &mut vs, kv_dim, &|_, v| v.iter_mut().zip(b).for_each(|(a, b)| *a += b));
            }
            for (s, cache) in caches.iter_mut().enumerate() {
                let (a, b) = (starts[s], starts[s + 1]);
                cache.k[li].push_f32(&ks[a * kv_dim..b * kv_dim]);
                cache.v[li].push_f32(&vs[a * kv_dim..b * kv_dim]);
                if cache.k[li].is_disk() {
                    cache.k[li].advise_seq();
                    cache.v[li].advise_seq();
                }
            }
            // Attention of every prompt token, spread over the backend's threads. Each token
            // reads the finished cache prefix [0, pos] and writes only its own `ctxs` row, so
            // the result is bit-identical to the sequential loop.
            struct CtxPtr(*mut f32);
            // SAFETY: token t writes only ctxs[t*q_dim..(t+1)*q_dim]; tokens are split
            // disjointly between chunks and `ctxs` is borrowed exclusively for the call.
            unsafe impl Sync for CtxPtr {}
            let cp = CtxPtr(ctxs.as_mut_ptr());
            let kvs: Vec<(&[u16], &[u16])> =
                caches.iter().map(|c| (&c.k[li][..], &c.v[li][..])).collect();
            let (cp, kvs, qs_r) = (&cp, &kvs, &qs);
            let _pa = std::time::Instant::now();
            cautreo_kernels::parallel::run_chunks(th, &|ci| {
                for t in (ci..n).step_by(th) {
                    let pos = rpos[t];
                    let (kc, vc) = kvs[rseg[t]];
                    let q = &qs_r[t * q_dim..(t + 1) * q_dim];
                    // SAFETY: see CtxPtr.
                    let ctx = unsafe { std::slice::from_raw_parts_mut(cp.0.add(t * q_dim), q_dim) };
                    match l.kind {
                        AttnKind::Sliding(w) => attend_window(
                            self.be.as_ref(),
                            &self.shape,
                            q,
                            kc,
                            vc,
                            pos + 1,
                            w,
                            ctx,
                        ),
                        _ => attend(self.be.as_ref(), &self.shape, q, kc, vc, pos + 1, ctx),
                    }
                }
            });
            prof[1] += _pa.elapsed().as_secs_f64();
            for cache in caches.iter_mut() {
                if cache.k[li].is_disk() {
                    let keep = kv_keep_tail_tokens() * kv_dim;
                    cache.k[li].evict_cold(keep);
                    cache.v[li].evict_cold(keep);
                }
            }
            if fa.out_gate {
                let gr = &gates;
                par_rows(th, &mut ctxs[..n * q_dim], q_dim, &|t, cx| {
                    cx.iter_mut()
                        .zip(&gr[t * q_dim..(t + 1) * q_dim])
                        .for_each(|(a, g)| *a *= 1.0 / (1.0 + (-g).exp()));
                });
            }
            let _pt = std::time::Instant::now();
            self.mm(&fa.wo, &ctxs[..n * q_dim], n, &mut os)?;
            prof[0] += _pt.elapsed().as_secs_f64();
            x.iter_mut().zip(&os).for_each(|(a, b)| *a += b * rs);
            let _ = (gate, up, down);
            self.ffn_batched(l, th, n, &mut x, &mut hs, &mut gs, &mut us, &mut os, &mut prof)?;
        }
        if std::env::var("CAUTREO_PROF").as_deref() == Ok("1") {
            let tot = _p0.elapsed().as_secs_f64();
            let mp: Vec<f64> = cautreo_kernels::parallel::MMPROF.iter().map(|a| a.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6).collect();
            eprintln!("prof n={n} total={:.1}ms mm={:.1}ms attn={:.1}ms (linear {:.1}ms) other={:.1}ms q4k={:.1}ms q6k={:.1}ms mmother={:.1}ms conv={:.1}ms heads={:.1}ms", tot * 1e3, prof[0] * 1e3, prof[1] * 1e3, prof_lin * 1e3, (tot - prof[0] - prof[1]) * 1e3, mp[0], mp[1], mp[2], crate::layers::LINPROF[0].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6, crate::layers::LINPROF[1].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6);
        }
        for (s, cache) in caches.iter_mut().enumerate() {
            cache.len += lens[s];
        }
        Ok(x)
    }

    /// Batched dense FFN block of `run_chunk_batched`: norm, gate/up, SiLU-mul, down, residual.
    #[allow(clippy::too_many_arguments)]
    fn ffn_batched(
        &self,
        l: &Layer,
        th: usize,
        n: usize,
        x: &mut [f32],
        hs: &mut [f32],
        gs: &mut [f32],
        us: &mut [f32],
        os: &mut [f32],
        prof: &mut [f64; 2],
    ) -> Result<(), String> {
        let c = &self.cfg;
        let d = c.d_model;
        let Ffn::Dense { gate, up, down, down_cold } = &l.ffn else {
            return Err("batched prefill on unsupported layer".into());
        };
        let xr = &*x;
        par_rows(th, hs, d, &|t, h| {
            self.be.rmsnorm(&xr[t * d..(t + 1) * d], &l.ffn_norm, c.norm_eps, h)
        });
        if crate::ffn_probe::active() {
            crate::ffn_probe::xskip(n, d, &mut hs[..n * d]);
        }
        let _pt = std::time::Instant::now();
        self.mm(gate, hs, n, gs)?;
        self.mm(up, hs, n, us)?;
        let f = c.ffn_dim;
        let ur = &*us;
        par_rows(th, gs, f, &|t, g| self.be.silu_mul(g, &ur[t * f..(t + 1) * f]));
        if crate::ffn_probe::active() {
            let li = (l as *const Layer as usize - self.layers.as_ptr() as usize) / std::mem::size_of::<Layer>();
            crate::ffn_probe::probe(li, self.layers.len(), n, f, &mut gs[..n * f]);
        }
        match down_cold {
            None => self.mm(down, gs, n, os)?,
            Some((dc, hot)) => {
                let (h, cw) = (*hot, f - *hot);
                let mut gh = vec![0f32; n * h];
                let mut gc = vec![0f32; n * cw];
                for t in 0..n {
                    gh[t * h..(t + 1) * h].copy_from_slice(&gs[t * f..t * f + h]);
                    gc[t * cw..(t + 1) * cw].copy_from_slice(&gs[t * f + h..(t + 1) * f]);
                }
                self.mm(down, &gh, n, os)?;
                let mut tmp = vec![0f32; n * d];
                self.mm(dc, &gc, n, &mut tmp)?;
                os.iter_mut().zip(&tmp).for_each(|(a, b)| *a += b);
            }
        }
        prof[0] += _pt.elapsed().as_secs_f64();
        let rs = self.scalars.residual_scale;
        x.iter_mut().zip(&*os).for_each(|(a, b)| *a += b * rs);
        Ok(())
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
        let _sp = crate::prof::span(0);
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
            let x = if chunk.len() > 1 && self.batchable() {
                self.run_chunk_batched(chunk, cache)?
            } else {
                self.run_chunk(chunk, cache)?
            };
            if let Some(f) = each.as_mut() {
                // lm head in groups of 16 positions: the (large) head is read once per group,
                // values bit-identical to one `logits_hidden` per row
                let vocab = self.cfg.vocab;
                let rows: Vec<&[f32]> = x.chunks_exact(d).collect();
                let mut i0 = 0;
                while i0 < rows.len() {
                    let g = 16.min(rows.len() - i0);
                    if g == 1 {
                        let (l, h) = self.logits_hidden(rows[i0])?;
                        f(base + i0, &l, &h);
                        if base + i0 + 1 == tokens.len() {
                            last = l;
                        }
                    } else {
                        let mut hs = vec![0f32; g * d];
                        for (k, h) in hs.chunks_exact_mut(d).enumerate() {
                            self.be.rmsnorm(rows[i0 + k], &self.out_norm, self.cfg.norm_eps, h);
                        }
                        let mut ls = vec![0f32; g * vocab];
                        self.mm(self.output.as_ref().unwrap_or(&self.embd), &hs, g, &mut ls)?;
                        if self.scalars.logit_scale != 1.0 {
                            ls.iter_mut().for_each(|v| *v /= self.scalars.logit_scale);
                        }
                        for k in 0..g {
                            let l = &ls[k * vocab..(k + 1) * vocab];
                            f(base + i0 + k, l, &hs[k * d..(k + 1) * d]);
                            if base + i0 + k + 1 == tokens.len() {
                                last = l.to_vec();
                            }
                        }
                    }
                    i0 += g;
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
    fn fork_state(&self, state: &dyn State) -> Option<Box<dyn State>> {
        let snap = self.snapshot(state).ok()?;
        let mut st = self.new_state();
        self.restore(st.as_mut(), &snap).ok()?;
        Some(st)
    }
    fn state_bytes(&self, state: &dyn State) -> usize {
        DecoderModel::state_bytes(self, state)
    }

    fn new_state(&self) -> Box<dyn State> {
        let mut st = Box::new(DecoderState {
            key: 0,
            reg: self.reg.clone(),
        });
        st.key = &*st as *const DecoderState as usize;
        let cache = KvCache {
            k: (0..self.cfg.n_layers).map(|_| KvBuf::new()).collect(),
            v: (0..self.cfg.n_layers).map(|_| KvBuf::new()).collect(),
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
        let res = match self.check(&cache, tokens) {
            Err(e) => Err(e),
            Ok(()) => {
                let r = self.run(tokens, &mut cache, each);
                if r.is_err() {
                    self.reset_cache(&mut cache);
                }
                r.map_err(|e| format!("{e} (session state reset)"))
            }
        };
        if let Ok(mut m) = self.reg.lock() {
            m.insert(key, cache);
        }
        res
    }

    /// Input checks done before any state is touched, so a refused call leaves the state as it
    /// was without keeping a copy of it (the linear-attention state is ~50 MB per session on a
    /// 4B hybrid model; copying it on every call doubled the per-session RAM).
    fn check(&self, cache: &KvCache, tokens: &[u32]) -> Result<(), String> {
        if let Some(bad) = tokens.iter().find(|t| **t as usize >= self.cfg.vocab) {
            return Err(format!("token {bad} out of vocab {}", self.cfg.vocab));
        }
        if cache.len + tokens.len() > self.cfg.max_ctx {
            return Err(format!(
                "context overflow: {} cached + {} new > max {}",
                cache.len,
                tokens.len(),
                self.cfg.max_ctx
            ));
        }
        Ok(())
    }

    /// After a failure inside the forward pass (malformed model data), the state may be half
    /// updated; it is reset to empty rather than left inconsistent.
    fn reset_cache(&self, cache: &mut KvCache) {
        cache.len = 0;
        cache.k.iter_mut().chain(cache.v.iter_mut()).for_each(|v| v.clear());
        for (st, k) in cache.lin.iter_mut().zip(&self.plan.kinds) {
            if let (Some(st), AttnKind::Linear, Some(sh)) = (st.as_mut(), k, &self.plan.linear) {
                *st = LinearState::new(sh);
            }
        }
    }

    /// Advances several sessions by one call: item `i` feeds `toks[i]` to `states[i]`. All
    /// sessions go through ONE batched pass (each weight is read once for every session), so
    /// N sessions decoding together cost about one weight read instead of N. Returns the last
    /// position's logits of every session. Falls back to separate calls when the model has no
    /// batched path. On any input error nothing is changed.
    pub fn forward_multi(
        &self,
        toks: &[&[u32]],
        states: &mut [Box<dyn State>],
    ) -> Result<Vec<Vec<f32>>, String> {
        if toks.len() != states.len() || toks.iter().any(|t| t.is_empty()) {
            return Err("forward_multi: one non-empty token list per state".into());
        }
        if !self.batchable() || toks.len() == 1 {
            return toks.iter().zip(states.iter_mut()).map(|(t, s)| self.forward(t, s.as_mut())).collect();
        }
        let keys: Vec<usize> =
            states.iter().map(|s| s.as_ref() as *const dyn State as *const () as usize).collect();
        let mut caches = Vec::with_capacity(keys.len());
        {
            let mut m = self.reg.lock().map_err(|_| "state registry poisoned")?;
            for k in &keys {
                match m.remove(k) {
                    Some(c) => caches.push((*k, c)),
                    None => {
                        for (k, c) in caches.drain(..) {
                            m.insert(k, c);
                        }
                        return Err("state does not belong to this model (or is listed twice)".into());
                    }
                }
            }
        }
        let checked = caches.iter().zip(toks).try_for_each(|((_, c), t)| self.check(c, t));
        let res = checked.and_then(|_| {
            let all: Vec<u32> = toks.iter().flat_map(|t| t.iter().copied()).collect();
            let lens: Vec<usize> = toks.iter().map(|t| t.len()).collect();
            let mut refs: Vec<&mut KvCache> = caches.iter_mut().map(|(_, c)| c).collect();
            let r = self.run_segs(&all, &mut refs, &lens);
            if r.is_err() {
                refs.into_iter().for_each(|c| self.reset_cache(c));
            }
            let x = r?;
            let d = self.cfg.d_model;
            let mut end = 0;
            let lasts: Vec<f32> = lens
                .iter()
                .flat_map(|l| {
                    end += l;
                    x[(end - 1) * d..end * d].iter().copied()
                })
                .collect();
            self.logits_rows(&lasts, lens.len())
        });
        if let Ok(mut m) = self.reg.lock() {
            for (k, c) in caches {
                m.insert(k, c);
            }
        }
        res
    }

    /// Logits of `n` hidden rows with one pass over the lm head (identical per row to `logits`).
    fn logits_rows(&self, rows: &[f32], n: usize) -> Result<Vec<Vec<f32>>, String> {
        let (d, v) = (self.cfg.d_model, self.cfg.vocab);
        let mut h = vec![0f32; n * d];
        for (r, o) in rows.chunks_exact(d).zip(h.chunks_exact_mut(d)) {
            self.be.rmsnorm(r, &self.out_norm, self.cfg.norm_eps, o);
        }
        let mut out = vec![0f32; n * v];
        self.mm(self.output.as_ref().unwrap_or(&self.embd), &h, n, &mut out)?;
        let ls = self.scalars.logit_scale;
        Ok(out
            .chunks_exact(v)
            .map(|r| if ls != 1.0 { r.iter().map(|x| x / ls).collect() } else { r.to_vec() })
            .collect())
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
            // A1: Q8_0 multiplies with int8-quantised activations (as llama.cpp does), which
            // adds ~1e-2 relative error against the f32 twin; other dtypes stay exact.
            let tol = if dt == DType::Q8_0 && cautreo_kernels::q8_int8() { 5e-2 } else { 1e-5 };
            assert!(rel_err(&a, &b) <= tol, "{dt:?}");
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
    fn hybrid_gated_batched_prefill_is_bit_identical() {
        for (arch, bias) in [("qwen3next", false), ("qwen3next", true), ("qwen35", false)] {
            let mk = |b: usize| {
                let mut spec = spec_with(arch, &HYBRID, None);
                spec.output_gate = true;
                spec.qkv_bias = bias;
                spec.qk_norm = true;
                load(&spec).with_prefill_batch(b)
            };
            let one = mk(1);
            let want = one.forward_all(&PROMPT, one.new_state().as_mut()).unwrap();
            for b in [2, 5, 64] {
                let m = mk(b);
                assert!(m.batchable(), "{arch} must take the batched path");
                let got = m.forward_all(&PROMPT, m.new_state().as_mut()).unwrap();
                assert_eq!(got, want, "{arch} bias {bias} batch {b}");
                // split prefill, then the linear state and KV cache carry on identically
                let mut st = m.new_state();
                m.forward(&PROMPT[..3], st.as_mut()).unwrap();
                let split = m.forward(&PROMPT[3..], st.as_mut()).unwrap();
                assert_eq!(&split, want.last().unwrap(), "{arch} split batch {b}");
            }
        }
    }

    /// Several sessions advanced in one batched pass give the same logits as running each
    /// session on its own, through prefill and decode; a bad input changes no session.
    #[test]
    fn forward_multi_matches_separate_sessions() {
        for spec in [SynthSpec::tiny("llama"), SynthSpec::tiny("qwen3"), spec_with("qwen3next", &HYBRID, None)] {
            let m = load(&spec);
            let prompts: [&[u32]; 3] = [&PROMPT[..4], &PROMPT[2..9], &[7]];
            let mut want = Vec::new();
            let mut solo: Vec<_> = prompts.iter().map(|_| m.new_state()).collect();
            for (p, st) in prompts.iter().zip(solo.iter_mut()) {
                want.push(m.forward(p, st.as_mut()).unwrap());
            }
            let mut sts: Vec<_> = prompts.iter().map(|_| m.new_state()).collect();
            let mut got = m.forward_multi(&prompts, &mut sts).unwrap();
            for step in 0..4 {
                for i in 0..3 {
                    assert!(rel_err(&got[i], &want[i]) <= 1e-5, "{} step {step} seq {i}", spec.arch);
                    assert_eq!(argmax(&got[i]), argmax(&want[i]));
                }
                let next: Vec<u32> = want.iter().map(|w| argmax(w) as u32).collect();
                for i in 0..3 {
                    want[i] = m.forward(&[next[i]], solo[i].as_mut()).unwrap();
                }
                let toks: Vec<&[u32]> = next.iter().map(std::slice::from_ref).collect();
                got = m.forward_multi(&toks, &mut sts).unwrap();
            }
            // One bad token: refused, and no session moved.
            let lens: Vec<_> = sts.iter().map(|s| m.state_len(s.as_ref())).collect();
            let bad: [&[u32]; 3] = [&[1], &[u32::MAX], &[2]];
            assert!(m.forward_multi(&bad, &mut sts).is_err());
            let after: Vec<_> = sts.iter().map(|s| m.state_len(s.as_ref())).collect();
            assert_eq!(lens, after);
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
            v_tiled: false,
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
            sigmoid_gate: false,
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
            // the KV cache is f16 (11 significant bits), the reference is f32/f64
            assert!(err <= 1e-3, "{name}: rel err {err}");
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
                // the KV cache is f16 (11 significant bits), the reference is f32/f64
                assert!(err <= 1e-3, "{name} neox={neox}: rel err {err}");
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

/// Runs `f(t, row)` for every row `t` of `buf` (rows of `len` values), spread over `th`
/// chunks of the shared pool with tokens interleaved; each row is touched by one chunk only.
fn par_rows(th: usize, buf: &mut [f32], len: usize, f: &(dyn Fn(usize, &mut [f32]) + Sync)) {
    let n = buf.len() / len;
    let th = th.min(n).max(1);
    if th == 1 {
        for (t, r) in buf.chunks_exact_mut(len).enumerate() {
            f(t, r);
        }
        return;
    }
    struct P(*mut f32);
    // SAFETY: chunk ci owns rows t = ci, ci+th, ...; rows are disjoint and `buf` is borrowed
    // exclusively for the whole call.
    unsafe impl Sync for P {}
    let p = P(buf.as_mut_ptr());
    let p = &p;
    cautreo_kernels::parallel::run_chunks(th, &|ci| {
        for t in (ci..n).step_by(th) {
            // SAFETY: see P.
            let r = unsafe { std::slice::from_raw_parts_mut(p.0.add(t * len), len) };
            f(t, r);
        }
    });
}
