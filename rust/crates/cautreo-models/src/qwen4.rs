//! Qwen4 (GGUF arch `qwen4exp`): hyper-connections (4 residual streams mixed before every
//! block instead of a layer norm), Qwen3.5-style gated DeltaNet linear layers with a sigmoid
//! output gate, gated full attention, 256-expert MoE with a shared expert, and the PLE n-gram
//! hash embedding (a large table of 128-wide rows read in place from the memory-mapped file, so
//! only the rows a token hashes to are ever paged in).
//!
//! Ported from the llama.cpp `qwen4exp` graph (MIT). Token-by-token; the QSA sparse attention
//! selector is not run: with <= 2048 cached tokens it selects every cell, so plain causal
//! attention is exact there. Longer contexts are refused.
use crate::attention::{attend_par, AttnShape};
use crate::kv_store::{kv_dir, kv_keep_tail_tokens, kv_max_ctx_override, KvBuf};
use crate::config::RopeStyle;
use crate::decoder::{find, load_mat};
use crate::layers::{linear_prefill, linear_step_th, LinearParams, LinearShape, LinearState};
use crate::moe::{moe_ffn, moe_ffn_batch, ExpertStore, MoeLayer};
use crate::rope::{rope_heads_ext, RopeParams};
use crate::{Arch, Model, ModelConfig, MoeConfig, State};
use cautreo_formats::{MetaValue, ModelSource, TensorInfo};
use cautreo_kernels::{dequant_row, Backend};
use cautreo_tensor::WeightView;

struct SyncPtr(*mut f32);
// SAFETY: users write disjoint ranges only.
unsafe impl Sync for SyncPtr {}
impl SyncPtr {
    fn at(&self, i: usize) -> *mut f32 {
        self.0.wrapping_add(i)
    }
}
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// QSA selects every cell up to this many cached tokens (512 blocks of 4 + tail).
pub const Q4_MAX_EXACT_CTX: usize = 2048;

fn vec_f32(src: &dyn ModelSource, name: &str, n: usize) -> Result<Vec<f32>, String> {
    let t = find(src, name).ok_or_else(|| format!("missing tensor `{name}`"))?;
    if t.shape.iter().product::<usize>() != n {
        return Err(format!("tensor `{name}` has shape {:?}, want {n} elements", t.shape));
    }
    let bytes = src.tensor_bytes(t).map_err(|e| format!("`{name}`: {e}"))?;
    let mut out = vec![0f32; n];
    dequant_row(t.dtype, bytes, &mut out);
    Ok(out)
}

fn meta_int(src: &dyn ModelSource, k: &str) -> Result<i64, String> {
    match src.meta(k) {
        Some(MetaValue::Int(v)) => Ok(*v),
        o => Err(format!("metadata `{k}`: {o:?}")),
    }
}
fn meta_f(src: &dyn ModelSource, k: &str) -> Result<f64, String> {
    match src.meta(k) {
        Some(MetaValue::Float(v)) => Ok(*v),
        Some(MetaValue::Int(v)) => Ok(*v as f64),
        o => Err(format!("metadata `{k}`: {o:?}")),
    }
}
fn meta_ints(src: &dyn ModelSource, k: &str) -> Result<Vec<i64>, String> {
    match src.meta(k) {
        Some(MetaValue::Array(a)) => a
            .iter()
            .map(|v| match v {
                MetaValue::Int(i) => Ok(*i),
                MetaValue::Bool(b) => Ok(*b as i64),
                o => Err(format!("`{k}` element {o:?}")),
            })
            .collect(),
        Some(MetaValue::IntList { v, .. }) => Ok(v.clone()),
        o => Err(format!("metadata `{k}`: {o:?}")),
    }
}

fn q4dump_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CAUTREO_Q4_DUMP").is_ok())
}
fn q4dump(name: &str, pos: usize, x: &[f32]) {
    if !q4dump_on() { return; }
    let s: f64 = x.iter().map(|v| *v as f64).sum();
    let n = x.len();
    eprintln!("D {} {} {:.6} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4}", name, pos, s, x[0], x[1.min(n-1)], x[2.min(n-1)], x[n.saturating_sub(3)], x[n.saturating_sub(2)], x[n-1]);
}

fn sigm(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// One hyper-connection mixer.
struct HcMix {
    /// `[hc][d]` (gamma already folded to 1 + w by the converter)
    norm: Vec<f32>,
    /// `[lo + hc, hc*d]` (merged down|inject) or `[lo, hc*d]` without inject
    down: TensorInfo,
    inject: Option<TensorInfo>,
    /// `[hc*d, lo]`
    up: TensorInfo,
    lo: usize,
    merged: bool,
}

enum QAttn {
    Full {
        wq: TensorInfo,
        wk: TensorInfo,
        wv: TensorInfo,
        wo: TensorInfo,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
    },
    Linear {
        qkvz: TensorInfo,
        ba: TensorInfo,
        out: TensorInfo,
        params: LinearParams,
    },
}

/// QSA lightning indexer of one full-attention layer (llama.cpp `build_qsa_sel`).
struct QIdx {
    kp: TensorInfo,
    qp: TensorInfo,
    k_norm: Vec<f32>,
    q_norm: Vec<f32>,
}

const QSA_HD: usize = 128;
const QSA_NH: usize = 4;
const QSA_POOL: usize = 4;
/// indexer.top_k / compress ratio: blocks kept per query.
const QSA_TOP: usize = 2048 / QSA_POOL;

fn qsa_dense() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CAUTREO_Q4_DENSE").map_or(false, |v| v == "1"))
}

fn qsa_probe() -> Option<(usize, usize)> {
    static P: std::sync::OnceLock<Option<(usize, usize)>> = std::sync::OnceLock::new();
    *P.get_or_init(|| {
        let v = std::env::var("CAUTREO_Q4_QSA_PROBE").ok()?;
        let (a, b) = v.split_once(',')?;
        Some((a.parse().ok()?, b.parse().ok()?))
    })
}

struct QLayer {
    attn_mix: HcMix,
    ffn_mix: HcMix,
    attn: QAttn,
    idx: Option<QIdx>,
    moe: MoeLayer,
}

struct Ple {
    layer: usize,
    table: TensorInfo,
    bang: Option<cautreo_kernels::tra::BangMeta>,
    row: usize,
    mult: Vec<u64>,
    offs: Vec<u64>,
    vocab: Vec<u64>,
    eos: u32,
    ngram: usize,
    per_gram: usize,
    key: TensorInfo,
    value: TensorInfo,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    /// `[hc*d][kern]`
    conv: Vec<f32>,
    kern: usize,
}

#[derive(Clone, Default)]
struct Q4Cache {
    k: Vec<KvBuf>,
    v: Vec<KvBuf>,
    lin: Vec<Option<LinearState>>,
    /// every token of the sequence (PLE n-gram predecessors)
    toks: Vec<u32>,
    /// PLE conv input history, newest last: `hist` vectors of `hc*d`
    ple_hist: Vec<f32>,
    len: usize,
    /// QSA per layer: raw indexer keys (`QSA_HD` per token) and pooled block keys.
    ik: Vec<Vec<f32>>,
    pk: Vec<Vec<f32>>,
}

type Registry = Mutex<HashMap<usize, Q4Cache>>;

pub struct Q4State {
    key: usize,
    reg: Arc<Registry>,
}
impl State for Q4State {}
impl Drop for Q4State {
    fn drop(&mut self) {
        if let Ok(mut m) = self.reg.lock() {
            m.remove(&self.key);
        }
    }
}

pub struct Qwen4Model<S: ModelSource + Send + Sync> {
    src: S,
    cfg: ModelConfig,
    be: Box<dyn Backend>,
    hc: usize,
    embd: TensorInfo,
    output: TensorInfo,
    head: HcMix,
    layers: Vec<QLayer>,
    recur: Vec<bool>,
    ple: Option<Ple>,
    shape: AttnShape,
    rope: RopeParams,
    lin: LinearShape,
    moe: MoeConfig,
    experts: ExpertStore,
    reg: Arc<Registry>,
    /// BF16 hyper-connection matrices re-quantised to Q8_0 at load (owned copies), by name
    owned: HashMap<String, Vec<u8>>,
}

impl<S: ModelSource + Send + Sync> Qwen4Model<S> {
    pub fn load_with_backend(src: S, be: Box<dyn Backend>) -> Result<Self, String> {
        let s: &dyn ModelSource = &src;
        let a = "qwen4exp";
        let k = |x: &str| format!("{a}.{x}");
        let d = meta_int(s, &k("embedding_length"))? as usize;
        let n_block = meta_int(s, &k("block_count"))? as usize;
        let nextn = meta_int(s, &k("nextn_predict_layers")).unwrap_or(0) as usize;
        let n_layers = n_block - nextn;
        let n_heads = meta_int(s, &k("attention.head_count"))? as usize;
        let n_kv = meta_int(s, &k("attention.head_count_kv"))? as usize;
        let hd = meta_int(s, &k("attention.key_length"))? as usize;
        let eps = meta_f(s, &k("attention.layer_norm_rms_epsilon"))? as f32;
        let theta = meta_f(s, &k("rope.freq_base"))? as f32;
        let hc = meta_int(s, &k("hyper_connection.count"))? as usize;
        let lo = meta_int(s, &k("hyper_connection.low_rank"))? as usize;
        let n_exp = meta_int(s, &k("expert_count"))? as usize;
        let top_k = meta_int(s, &k("expert_used_count"))? as usize;
        let eff = meta_int(s, &k("expert_feed_forward_length"))? as usize;
        let recur: Vec<bool> = meta_ints(s, &k("attention.recurrent_layers"))?
            .into_iter()
            .map(|v| v != 0)
            .collect();
        let conv_k = meta_int(s, &k("ssm.conv_kernel"))? as usize;
        let d_state = meta_int(s, &k("ssm.state_size"))? as usize;
        let n_group = meta_int(s, &k("ssm.group_count"))? as usize;
        let dt_rank = meta_int(s, &k("ssm.time_step_rank"))? as usize;
        let inner = meta_int(s, &k("ssm.inner_size"))? as usize;
        let lin = LinearShape {
            n_k_heads: n_group,
            n_v_heads: dt_rank,
            d_k: d_state,
            d_v: inner / dt_rank,
            conv_kernel: conv_k,
            v_tiled: true,
        };
        let embd = find(s, "token_embd.weight").ok_or("missing token_embd.weight")?.clone();
        let vocab = embd.shape[0];
        let output = load_mat(s, "output.weight", vocab, d)?;
        let hcd = hc * d;
        let mix = |pre: &str, has_inject: bool| -> Result<HcMix, String> {
            let norm = vec_f32(s, &format!("{pre}_norm.weight"), hcd)?;
            let up = load_mat(s, &format!("{pre}_up.weight"), hcd, lo)?;
            let di = format!("{pre}_down_inject.weight");
            if has_inject && find(s, &di).is_some() {
                return Ok(HcMix { norm, down: load_mat(s, &di, lo + hc, hcd)?, inject: None, up, lo, merged: true });
            }
            let down = load_mat(s, &format!("{pre}_down.weight"), lo, hcd)?;
            let inject = if has_inject { Some(load_mat(s, &format!("{pre}_inject.weight"), hc, hcd)?) } else { None };
            Ok(HcMix { norm, down, inject, up, lo, merged: false })
        };
        let head = mix("output_hc", false)?;
        let moe = MoeConfig { n_experts: n_exp, top_k, expert_ffn_dim: eff, n_shared_experts: 0, norm_topk_prob: true };
        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let p = |x: &str| format!("blk.{l}.{x}");
            let attn = if recur[l] {
                let (cd, vd, nv) = (lin.conv_dim(), lin.value_dim(), lin.n_v_heads);
                QAttn::Linear {
                    qkvz: load_mat(s, &p("attn_qkv_gate.weight"), cd + vd, d)?,
                    ba: load_mat(s, &p("ssm_beta_alpha.weight"), 2 * nv, d)?,
                    out: load_mat(s, &p("ssm_out.weight"), d, vd)?,
                    params: LinearParams {
                        conv: vec_f32(s, &p("ssm_conv1d.weight"), cd * conv_k)?,
                        ssm_a: vec_f32(s, &p("ssm_a"), nv)?,
                        dt_bias: vec_f32(s, &p("ssm_dt.bias"), nv)?,
                        norm: vec_f32(s, &p("ssm_norm.weight"), lin.d_v)?,
                        sigmoid_gate: true,
                    },
                }
            } else {
                QAttn::Full {
                    wq: load_mat(s, &p("attn_q.weight"), 2 * n_heads * hd, d)?,
                    wk: load_mat(s, &p("attn_k.weight"), n_kv * hd, d)?,
                    wv: load_mat(s, &p("attn_v.weight"), n_kv * hd, d)?,
                    wo: load_mat(s, &p("attn_output.weight"), d, n_heads * hd)?,
                    q_norm: vec_f32(s, &p("attn_q_norm.weight"), hd)?,
                    k_norm: vec_f32(s, &p("attn_k_norm.weight"), hd)?,
                }
            };
            layers.push(QLayer {
                attn_mix: mix(&p("hc_attn"), true)?,
                ffn_mix: mix(&p("hc_ffn"), true)?,
                idx: if recur[l] {
                    None
                } else if let Ok(kp) = load_mat(s, &p("indexer.k_proj.weight"), QSA_HD, d) {
                    Some(QIdx {
                        kp,
                        qp: load_mat(s, &p("indexer.q_proj.weight"), QSA_NH * QSA_HD, d)?,
                        k_norm: vec_f32(s, &p("indexer.k_norm.weight"), QSA_HD)?,
                        q_norm: vec_f32(s, &p("indexer.q_norm.weight"), QSA_HD)?,
                    })
                } else {
                    None
                },
                attn,
                moe: MoeLayer::load(s, l, &moe, d)?,
            });
        }
        let ple = match meta_ints(s, &k("ple.layers")) {
            Ok(v) if !v.is_empty() => {
                let layer = v[0] as usize;
                let p = |x: &str| format!("blk.{layer}.{x}");
                let (table, bang, row) = if let Some(t) = find(s, "per_layer_token_embd.weight") {
                    (t.clone(), None, t.shape[1])
                } else if let Some(t) = find(s, "per_layer_token_embd.nen") {
                    let tb = s.tensor_bytes(t).map_err(|e| format!("per_layer_token_embd.nen: {e}"))?;
                    let bm = cautreo_kernels::tra::BangMeta::open(tb)
                        .map_err(|e| format!("per_layer_token_embd.nen: {e}"))?;
                    (t.clone(), Some(bm), 128usize)
                } else {
                    return Err("missing per_layer_token_embd.weight / .nen".into());
                };
                let ngram = meta_int(s, &k("ple.ngram_size"))? as usize;
                let per_gram = meta_int(s, &k("ple.heads_per_ngram"))? as usize;
                let n_h = (ngram - 1) * per_gram;
                let kern = meta_int(s, &k("ple.conv_kernel"))? as usize;
                let u = |v: Vec<i64>| v.into_iter().map(|x| x as u64).collect::<Vec<u64>>();
                let pl = Ple {
                    layer,
                    row,
                    bang,
                    mult: u(meta_ints(s, &k("ple.layer_multipliers"))?),
                    offs: u(meta_ints(s, &k("ple.head_offsets"))?),
                    vocab: u(meta_ints(s, &k("ple.head_vocab_sizes"))?),
                    eos: meta_int(s, &k("ple.eos_token_id"))? as u32,
                    ngram,
                    per_gram,
                    key: load_mat(s, &p("ple_key.weight"), hcd, n_h * row)?,
                    value: load_mat(s, &p("ple_value.weight"), d, n_h * row)?,
                    norm_key: vec_f32(s, &p("ple_norm_key.weight"), hcd)?,
                    norm_query: vec_f32(s, &p("ple_norm_query.weight"), hcd)?,
                    norm_conv: vec_f32(s, &p("ple_norm_conv.weight"), hcd)?,
                    conv: vec_f32(s, &p("ple_conv1d.weight"), hcd * kern)?,
                    kern,
                    table,
                };
                if pl.offs.len() != n_h || pl.vocab.len() != n_h || pl.mult.len() < ngram {
                    return Err("bad PLE hash tables".into());
                }
                if let Some(bm) = &pl.bang {
                    let need = (0..n_h).map(|h| (pl.offs[h] + pl.vocab[h]) as usize).max().unwrap_or(0);
                    if bm.n_rows < need {
                        return Err(format!("BANG table has {} rows, PLE needs {need}", bm.n_rows));
                    }
                }
                Some(pl)
            }
            _ => None,
        };
        let shape = AttnShape { n_heads, n_kv_heads: n_kv, head_dim: hd, rope_theta: theta, rope_style: RopeStyle::NeoX, scale: None };
        let rope = RopeParams::from_source(s, hd, theta)?;
        let cfg = ModelConfig {
            arch: Arch::Other("qwen4exp".into()),
            n_layers,
            d_model: d,
            n_heads,
            n_kv_heads: n_kv,
            head_dim: hd,
            ffn_dim: eff,
            vocab,
            max_ctx: Q4_MAX_EXACT_CTX,
            rope_theta: theta,
            norm_eps: eps,
            tie_embeddings: false,
            qk_norm: true,
            moe: Some(moe.clone()),
        };
        let mut cfg = cfg;
        if layers.iter().any(|l| l.idx.is_some()) || qsa_dense() {
            cfg.max_ctx = std::env::var("CAUTREO_Q4_MAX_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(32768);
        } else if let Some(mctx) = kv_max_ctx_override().or_else(|| {
            std::env::var("CAUTREO_Q4_MAX_CTX").ok().and_then(|v| v.parse().ok())
        }) {
            cfg.max_ctx = mctx;
        } else if kv_dir().is_some() {
            // Allow 16K context when SSD KV cache is enabled.
            cfg.max_ctx = cfg.max_ctx.max(16384);
        }
        let mut m = Self { src, cfg, be, hc, embd, output, head, layers, recur, ple, shape, rope, lin, moe, experts: ExpertStore::unbounded(), reg: Arc::new(Mutex::new(HashMap::new())), owned: HashMap::new() };
        if std::env::var("CAUTREO_Q4_HC8").map_or(true, |v| v != "0") {
            m.requant_hc()?;
        }
        if let Some(lim) = crate::residency::ram_limit() {
            m.apply_ram_limit(lim, n_block)?;
        }
        Ok(m)
    }

    /// RAM limit (user setting): every non-expert weight the model reads stays resident, the
    /// rest of the budget holds the most recently used experts. A miss prefetches the expert,
    /// an eviction pushes it out of the page cache; the PLE table (read a row at a time) gets no
    /// readahead; weights never read again (BF16 mixers replaced at load, the MTP block) are
    /// pushed out.
    fn apply_ram_limit(&mut self, limit: u64, n_block: usize) -> Result<(), String> {
        use crate::residency::{advise, Advice};
        let s: &dyn ModelSource = &self.src;
        let ne = self.moe.n_experts;
        let n_layers = self.cfg.n_layers;
        let mut units: Vec<[(usize, usize); 3]> = Vec::with_capacity(n_layers * ne);
        let mut exp_bytes = 0u64;
        for l in &self.layers {
            for e in 0..ne {
                let sl = l.moe.expert_slices(s, e)?;
                exp_bytes += sl.iter().map(|b| b.len() as u64).sum::<u64>();
                units.push([0, 1, 2].map(|i| (sl[i].as_ptr() as usize, sl[i].len())));
            }
        }
        let unit = exp_bytes / units.len().max(1) as u64;
        let ple_name = self.ple.as_ref().map(|p| p.table.name.clone());
        let mut fixed = 0u64;
        let mut dead: Vec<TensorInfo> = Vec::new();
        for t in s.tensors() {
            let blk = t.name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|v| v.parse::<usize>().ok());
            if t.name.contains("_exps.") || Some(&t.name) == ple_name.as_ref() {
                continue;
            }
            if blk.is_some_and(|b| b >= n_layers && b < n_block) || self.owned.contains_key(&t.name) {
                dead.push(t.clone());
                continue;
            }
            fixed += s.tensor_bytes(t).map(|b| b.len() as u64).unwrap_or(0);
        }
        fixed += self.owned.values().map(|v| v.len() as u64).sum::<u64>();
        // KV + recurrent states + work buffers + PLE rows in flight + allocator slack
        // ("0"/"none" = no reserve)
        let reserve: u64 = std::env::var("CAUTREO_RAM_RESERVE").ok().and_then(|v| crate::residency::parse_size(&v)).map(|v| if v == u64::MAX { 0 } else { v }).unwrap_or(640 << 20);
        let budget = limit.saturating_sub(fixed.saturating_add(reserve));
        let cap = ((budget / unit.max(1)) as usize).max(2 * self.moe.top_k).min(units.len());
        let policy: Box<dyn cautreo_pager::ResidencyPolicy + Send> = match std::env::var("CAUTREO_EXPERT_POLICY").ok().as_deref().and_then(|v| v.strip_prefix("ema:")).and_then(|w| w.parse().ok()) {
            Some(w) => Box::new(cautreo_pager::Ema::new(w)),
            None => Box::new(cautreo_pager::Lru::new()),
        };
        let mut store = ExpertStore::new(cap, policy);
        let units = Arc::new(units);
        store.set_advisor(Box::new(move |u, load| {
            if let Some(r) = units.get(u as usize) {
                for &(p, n) in r {
                    // SAFETY: (p, n) was taken from a slice of the model's mapping, which lives
                    // as long as the model that owns this store.
                    let b = unsafe { std::slice::from_raw_parts(p as *const u8, n) };
                    advise(b, if load { Advice::WillNeed } else { crate::residency::evict_advice() });
                }
            }
        }));
        self.experts = store;
        if let Some(p) = &self.ple {
            if let Ok(b) = s.tensor_bytes(&p.table) {
                advise(b, Advice::Random);
            }
        }
        for t in &dead {
            if let Ok(b) = s.tensor_bytes(t) {
                advise(b, Advice::PageOut);
            }
        }
        eprintln!(
            "{{\"ram_limit\":{limit},\"fixed_bytes\":{fixed},\"reserve\":{reserve},\"expert_bytes\":{exp_bytes},\"unit_bytes\":{unit},\"expert_capacity\":{cap},\"experts_total\":{},\"dead_tensors\":{}}}",
            n_layers * ne,
            dead.len()
        );
        Ok(())
    }

    /// Re-quantise the BF16 hyper-connection mixers (read in full every token) to Q8_0:
    /// about half the bytes per token, relative error ~0.4% per weight (BF16 itself keeps 8 bits).
    fn requant_hc(&mut self) -> Result<(), String> {
        let mut ts: Vec<TensorInfo> = Vec::new();
        let mut add = |m: &HcMix| {
            ts.push(m.down.clone());
            ts.push(m.up.clone());
            if let Some(t) = &m.inject {
                ts.push(t.clone());
            }
        };
        for l in &self.layers {
            add(&l.attn_mix);
            add(&l.ffn_mix);
        }
        add(&self.head);
        let mut owned = HashMap::new();
        for t in ts {
            let w = self.view(&t)?;
            if w.dtype != cautreo_tensor::DType::BF16 || w.cols % 32 != 0 {
                continue;
            }
            let (rows, cols) = (w.rows, w.cols);
            let rb = cols / 32 * 34;
            let mut out = vec![0u8; rows * rb];
            let nt = 4usize;
            let per = (rows + nt - 1) / nt;
            std::thread::scope(|sc| {
                for (ci, chunk) in out.chunks_mut(per * rb).enumerate() {
                    let w = &w;
                    sc.spawn(move || {
                        let mut f = vec![0f32; cols];
                        for (k, orow) in chunk.chunks_mut(rb).enumerate() {
                            dequant_row(w.dtype, w.row(ci * per + k), &mut f);
                            for (b, ob) in orow.chunks_mut(34).enumerate() {
                                let x = &f[b * 32..(b + 1) * 32];
                                let amax = x.iter().fold(0f32, |a, v| a.max(v.abs()));
                                let d = amax / 127.0;
                                let id = if d > 0.0 { 1.0 / d } else { 0.0 };
                                ob[..2].copy_from_slice(&cautreo_tensor::f32_to_f16(d).to_le_bytes());
                                for j in 0..32 {
                                    ob[2 + j] = ((x[j] * id).round().clamp(-127.0, 127.0) as i8) as u8;
                                }
                            }
                        }
                    });
                }
            });
            owned.insert(t.name.clone(), out);
        }
        self.owned = owned;
        Ok(())
    }

    pub fn source(&self) -> &S {
        &self.src
    }
    pub fn set_expert_store(&mut self, store: ExpertStore) {
        self.experts = store;
    }
    pub fn expert_store(&self) -> &ExpertStore {
        &self.experts
    }

    fn view<'a>(&'a self, t: &TensorInfo) -> Result<WeightView<'a>, String> {
        if let Some(b) = self.owned.get(&t.name) {
            return WeightView::new(cautreo_tensor::DType::Q8_0, t.shape[0], t.shape[1], b).map_err(|e| format!("`{}`: {e}", t.name));
        }
        let b = self.src.tensor_bytes(t).map_err(|e| format!("`{}`: {e}", t.name))?;
        WeightView::new(t.dtype, t.shape[0], t.shape[1], b).map_err(|e| format!("`{}`: {e}", t.name))
    }
    fn mv(&self, t: &TensorInfo, x: &[f32], y: &mut [f32]) -> Result<(), String> {
        let w = self.view(t)?;
        self.be.matvec(&w, x, y);
        Ok(())
    }
    fn mv_many(&self, items: &mut [(&TensorInfo, &[f32], &mut [f32])]) -> Result<(), String> {
        let mut jobs = Vec::with_capacity(items.len());
        for (t, x, y) in items.iter_mut() {
            let w = self.view(t)?;
            assert_eq!(y.len(), w.rows);
            jobs.push(cautreo_kernels::MvJob { w, x, y: y.as_mut_ptr() });
        }
        // SAFETY: every output is a distinct `&mut` slice of exactly `rows` floats.
        unsafe { self.be.matvec_many(&jobs) };
        Ok(())
    }

    /// Grouped RMSNorm over each of the `hc` streams of `x`, times `w` (`[hc][d]`).
    fn gnorm(&self, x: &[f32], w: &[f32], out: &mut [f32]) {
        let d = self.cfg.d_model;
        let eps = self.cfg.norm_eps;
        for s in 0..self.hc {
            let xs = &x[s * d..(s + 1) * d];
            let ms = xs.iter().map(|v| v * v).sum::<f32>() / d as f32;
            let r = 1.0 / (ms + eps).sqrt();
            for i in 0..d {
                out[s * d + i] = xs[i] * r * w[s * d + i];
            }
        }
    }

    /// Returns (mixed `[d]`, inject `[hc]`).
    fn hc_mix(&self, m: &HcMix, res: &[f32], mixed: &mut [f32], inject: &mut [f32]) -> Result<(), String> {
        let (d, hc) = (self.cfg.d_model, self.hc);
        let mut xn = vec![0f32; hc * d];
        self.gnorm(res, &m.norm, &mut xn);
        let inv = 1.0 / hc as f32;
        let mut lo = vec![0f32; m.lo];
        if m.merged {
            let mut li = vec![0f32; m.lo + hc];
            self.mv(&m.down, &xn, &mut li)?;
            lo.copy_from_slice(&li[..m.lo]);
            for (o, v) in inject.iter_mut().zip(&li[m.lo..]) {
                *o = v * inv;
            }
        } else {
            match &m.inject {
                Some(t) => self.mv_many(&mut [(&m.down, &xn, &mut lo), (t, &xn, &mut *inject)])?,
                None => self.mv(&m.down, &xn, &mut lo)?,
            }
            inject.iter_mut().for_each(|v| *v *= inv);
        }
        for v in lo.iter_mut() {
            let x = *v * inv;
            *v = x * sigm(x);
        }
        let mut gate = vec![0f32; hc * d];
        self.mv(&m.up, &lo, &mut gate)?;
        mixed.iter_mut().for_each(|v| *v = 0.0);
        for s in 0..hc {
            for i in 0..d {
                mixed[i] += xn[s * d + i] * sigm(gate[s * d + i]);
            }
        }
        mixed.iter_mut().for_each(|v| *v *= inv);
        Ok(())
    }

    fn hc_combine(&self, res: &mut [f32], out: &[f32], inject: &[f32]) {
        let d = self.cfg.d_model;
        for s in 0..self.hc {
            let w = 2.0 * sigm(inject[s]);
            for i in 0..d {
                res[s * d + i] += out[i] * w;
            }
        }
    }

    /// PLE n-gram rows of the token at `cache.toks[pos]`.
    fn ple_rows(&self, p: &Ple, toks: &[u32], pos: usize) -> Vec<usize> {
        let n_prev = p.ngram - 1;
        let mut ctx = vec![0u64; p.ngram];
        ctx[0] = toks[pos] as u64;
        let mut cut = false;
        for s in 1..p.ngram {
            let t = if cut || pos < s { None } else { Some(toks[pos - s]) };
            cut = cut || t.is_none() || t == Some(p.eos);
            ctx[s] = if cut { p.eos as u64 } else { t.unwrap() as u64 };
        }
        let _ = n_prev;
        let mut rows = vec![0usize; (p.ngram - 1) * p.per_gram];
        for n in 2..=p.ngram {
            let mut mixed = ctx[0].wrapping_mul(p.mult[0]);
            for j in 1..n {
                mixed ^= ctx[j].wrapping_mul(p.mult[j]);
            }
            let base = (n - 2) * p.per_gram;
            for g in 0..p.per_gram {
                let h = base + g;
                rows[h] = (mixed % p.vocab[h] + p.offs[h]) as usize;
            }
        }
        rows
    }

    fn ple(&self, p: &Ple, cache: &mut Q4Cache, pos: usize, res: &mut [f32]) -> Result<(), String> {
        let (d, hc) = (self.cfg.d_model, self.hc);
        let hcd = hc * d;
        let rows = self.ple_rows(p, &cache.toks, pos);
        let tb = self.src.tensor_bytes(&p.table).map_err(|e| format!("PLE table: {e}"))?;
        let mut emb = vec![0f32; rows.len() * p.row];
        let cold = crate::residency::ram_limit().is_some();
        if let Some(bm) = &p.bang {
            let slices: Vec<&[u8]> = rows.iter().map(|&r| bm.row_slice(tb, r).1).collect();
            crate::residency::prefetch_slices(&slices);
            for (h, r) in rows.iter().enumerate() {
                bm.decode_row(tb, *r, &mut emb[h * p.row..(h + 1) * p.row]);
            }
            if cold {
                for sl in &slices {
                    crate::residency::advise(sl, crate::residency::Advice::Cold);
                }
            }
        } else {
            let tw = WeightView::new(p.table.dtype, p.table.shape[0], p.row, tb).map_err(|e| e.to_string())?;
            for (h, r) in rows.iter().enumerate() {
                dequant_row(tw.dtype, tw.row(*r), &mut emb[h * p.row..(h + 1) * p.row]);
                if cold {
                    crate::residency::advise(tw.row(*r), crate::residency::Advice::Cold);
                }
            }
        }
        q4dump("ple_embd", pos, &emb);
        let (mut key, mut value) = (vec![0f32; hcd], vec![0f32; d]);
        self.mv_many(&mut [(&p.key, &emb, &mut key), (&p.value, &emb, &mut value)])?;
        self.ple_tail(p, cache, pos, &key, &value, res);
        Ok(())
    }

    /// PLE for `n` tokens at `pos0..`: row gathers and the key/value projections batched,
    /// the gate and the causal conv per token in order (same arithmetic as `ple`).
    fn ple_batch(&self, p: &Ple, cache: &mut Q4Cache, pos0: usize, n: usize, res: &mut [f32]) -> Result<(), String> {
        let (d, hc) = (self.cfg.d_model, self.hc);
        let hcd = hc * d;
        let tb = self.src.tensor_bytes(&p.table).map_err(|e| format!("PLE table: {e}"))?;
        let cold = crate::residency::ram_limit().is_some();
        let nr = (p.ngram - 1) * p.per_gram;
        let ew = nr * p.row;
        let mut emb = vec![0f32; n * ew];
        let rows: Vec<Vec<usize>> = (0..n).map(|t| self.ple_rows(p, &cache.toks, pos0 + t)).collect();
        // read every row of the chunk first (sorted, so the kernel sees forward reads)
        let mut order: Vec<(usize, usize, usize)> = rows.iter().enumerate().flat_map(|(t, rs)| rs.iter().enumerate().map(move |(h, r)| (*r, t, h))).collect();
        order.sort_unstable();
        if let Some(bm) = &p.bang {
            let slices: Vec<&[u8]> = order.iter().map(|&(r, _, _)| bm.row_slice(tb, r).1).collect();
            crate::residency::prefetch_slices(&slices);
            for &(r, t, h) in &order {
                bm.decode_row(tb, r, &mut emb[t * ew + h * p.row..t * ew + (h + 1) * p.row]);
            }
            if cold {
                for sl in &slices {
                    crate::residency::advise(sl, crate::residency::Advice::Cold);
                }
            }
        } else {
            let tw = WeightView::new(p.table.dtype, p.table.shape[0], p.row, tb).map_err(|e| e.to_string())?;
            for &(r, t, h) in &order {
                dequant_row(tw.dtype, tw.row(r), &mut emb[t * ew + h * p.row..t * ew + (h + 1) * p.row]);
            }
            if cold {
                for &(r, _, _) in &order {
                    crate::residency::advise(tw.row(r), crate::residency::Advice::Cold);
                }
            }
        }
        let (mut key, mut value) = (vec![0f32; n * hcd], vec![0f32; n * d]);
        self.mm(&p.key, &emb, n, &mut key)?;
        self.mm(&p.value, &emb, n, &mut value)?;
        for t in 0..n {
            self.ple_tail(p, cache, pos0 + t, &key[t * hcd..(t + 1) * hcd], &value[t * d..(t + 1) * d], &mut res[t * hcd..(t + 1) * hcd]);
        }
        Ok(())
    }

    fn ple_tail(&self, p: &Ple, cache: &mut Q4Cache, pos: usize, key: &[f32], value: &[f32], res: &mut [f32]) {
        let (d, hc) = (self.cfg.d_model, self.hc);
        let hcd = hc * d;
        let mut kn = vec![0f32; hcd];
        self.gnorm(&key, &p.norm_key, &mut kn);
        let mut qn = vec![0f32; hcd];
        self.gnorm(res, &p.norm_query, &mut qn);
        let mut gated = vec![0f32; hcd];
        for s in 0..hc {
            let sc: f32 = (0..d).map(|i| kn[s * d + i] * qn[s * d + i]).sum::<f32>() / (d as f32).sqrt();
            let mag = sc.abs().max(1e-6).sqrt();
            let sg = if sc > 0.0 { 1.0 } else if sc < 0.0 { -1.0 } else { 0.0 };
            let g = sigm(sg * mag);
            for i in 0..d {
                gated[s * d + i] = value[i] * g;
            }
        }
        q4dump("ple_gated_value-1", pos, &gated);
        let mut nx = vec![0f32; hcd];
        self.gnorm(&gated, &p.norm_conv, &mut nx);
        let dil = p.ngram;
        let hist = (p.kern - 1) * dil;
        if cache.ple_hist.len() != hist * hcd {
            cache.ple_hist = vec![0f32; hist * hcd];
        }
        let mut convd = vec![0f32; if q4dump_on() { hcd } else { 1 }];
        // taps: k = kern-1 is the current token, k reads t - (kern-1-k)*dil
        for c in 0..hcd {
            let mut acc = p.conv[c * p.kern + p.kern - 1] * nx[c];
            for kk in 0..p.kern - 1 {
                let back = (p.kern - 1 - kk) * dil; // 1..=hist steps back
                acc += p.conv[c * p.kern + kk] * cache.ple_hist[(hist - back) * hcd + c];
            }
            let co = acc * sigm(acc);
            if q4dump_on() { convd[c] = co; }
            res[c] += gated[c] + co;
        }
        q4dump("ple_conv_out-1", pos, &convd);
        cache.ple_hist.drain(..hcd);
        cache.ple_hist.extend_from_slice(&nx);
    }

    /// Store the raw indexer key of the token at `pos`; when it completes a block of
    /// `QSA_POOL`, pool it: mean, rmsnorm, rotate to the block's first position.
    fn qsa_push(&self, ix: &QIdx, ik: &mut Vec<f32>, pk: &mut Vec<f32>, kraw: &[f32], pos: usize) {
        ik.extend_from_slice(kraw);
        if (pos + 1) % QSA_POOL != 0 {
            return;
        }
        let b0 = pos + 1 - QSA_POOL;
        let mut m = vec![0f32; QSA_HD];
        for r in 0..QSA_POOL {
            let row = &ik[(b0 + r) * QSA_HD..(b0 + r + 1) * QSA_HD];
            m.iter_mut().zip(row).for_each(|(a, b)| *a += *b);
        }
        m.iter_mut().for_each(|a| *a /= QSA_POOL as f32);
        let mut out = vec![0f32; QSA_HD];
        self.be.rmsnorm(&m, &ix.k_norm, self.cfg.norm_eps, &mut out);
        rope_heads_ext(self.be.as_ref(), RopeStyle::NeoX, self.shape.rope_theta, &self.rope, QSA_HD, &mut out, b0, false);
        pk.extend_from_slice(&out);
    }

    /// Cells the token at `pos` attends to, or `None` when every cell is kept (dense).
    /// `qraw` is its raw indexer query (`QSA_NH * QSA_HD`).
    fn qsa_cells(&self, ix: &QIdx, pk: &[f32], qraw: &[f32], pos: usize) -> Option<Vec<usize>> {
        let n_vis = (pos + 1) / QSA_POOL;
        if qsa_dense() || n_vis <= QSA_TOP {
            return None;
        }
        let mut q = vec![0f32; QSA_NH * QSA_HD];
        for (src, dst) in qraw.chunks_exact(QSA_HD).zip(q.chunks_exact_mut(QSA_HD)) {
            self.be.rmsnorm(src, &ix.q_norm, self.cfg.norm_eps, dst);
        }
        rope_heads_ext(self.be.as_ref(), RopeStyle::NeoX, self.shape.rope_theta, &self.rope, QSA_HD, &mut q, pos, true);
        let sc = 1.0 / (QSA_HD as f32).sqrt();
        let mut score: Vec<(f32, u32)> = (0..n_vis)
            .map(|j| {
                let kj = &pk[j * QSA_HD..(j + 1) * QSA_HD];
                let mut s = 0f32;
                for qh in q.chunks_exact(QSA_HD) {
                    let d: f32 = qh.iter().zip(kj).map(|(a, b)| a * b).sum();
                    s += d.max(0.0);
                }
                (s * sc, j as u32)
            })
            .collect();
        score.select_nth_unstable_by(QSA_TOP - 1, |a, b| b.0.total_cmp(&a.0));
        let n_tail = (pos + 1) % QSA_POOL;
        let mut cells = Vec::with_capacity(QSA_TOP * QSA_POOL + n_tail);
        for &(_, j) in &score[..QSA_TOP] {
            let c0 = j as usize * QSA_POOL;
            cells.extend(c0..c0 + QSA_POOL);
        }
        cells.extend((0..n_tail).map(|k| pos - k));
        cells.sort_unstable();
        if let Some((lo, hi)) = qsa_probe() {
            let hit = cells.iter().filter(|c| **c >= lo && **c < hi).count();
            eprintln!("QSAP pos={pos} n_vis={n_vis} hit={hit}/{}", hi - lo);
        }
        Some(cells)
    }

    /// Attention over the picked cells only.
    fn attend_cells(&self, q: &[f32], k: &[u16], v: &[u16], cells: &[usize], out: &mut [f32]) {
        let row = self.shape.n_kv_heads * self.shape.head_dim;
        let (mut kb, mut vb) = (Vec::with_capacity(cells.len() * row), Vec::with_capacity(cells.len() * row));
        for &c in cells {
            kb.extend_from_slice(&k[c * row..(c + 1) * row]);
            vb.extend_from_slice(&v[c * row..(c + 1) * row]);
        }
        attend_par(self.be.as_ref(), &self.shape, q, &kb, &vb, cells.len(), out, self.be.threads());
    }

    fn step(&self, tok: u32, cache: &mut Q4Cache) -> Result<Vec<f32>, String> {
        let (d, hc) = (self.cfg.d_model, self.hc);
        let hcd = hc * d;
        let pos = cache.len;
        cache.toks.push(tok);
        let mut e = vec![0f32; d];
        {
            let _sp = crate::prof::span(8);
            let ew = self.view(&self.embd)?;
            dequant_row(ew.dtype, ew.row(tok as usize), &mut e);
        }
        let mut res = vec![0f32; hcd];
        for s in 0..hc {
            res[s * d..(s + 1) * d].copy_from_slice(&e);
        }
        let (mut h, mut inj, mut o) = (vec![0f32; d], vec![0f32; hc], vec![0f32; d]);
        let sh = &self.lin;
        let (mut qkvz, mut ba) = (vec![0f32; sh.conv_dim() + sh.value_dim()], vec![0f32; 2 * sh.n_v_heads]);
        let mut lout = vec![0f32; sh.value_dim()];
        let (nh, nkv, hd) = (self.shape.n_heads, self.shape.n_kv_heads, self.shape.head_dim);
        let (mut qf, mut q, mut gt) = (vec![0f32; 2 * nh * hd], vec![0f32; nh * hd], vec![0f32; nh * hd]);
        let (mut kk, mut vv, mut ctx) = (vec![0f32; nkv * hd], vec![0f32; nkv * hd], vec![0f32; nh * hd]);
        let mut tmp = vec![0f32; hd];
        for (li, l) in self.layers.iter().enumerate() {
            if let Some(p) = &self.ple {
                if p.layer == li {
                    let _sp = crate::prof::span(8);
                    self.ple(p, cache, pos, &mut res)?;
                }
            }
            {
                let _sp = crate::prof::span(9);
                self.hc_mix(&l.attn_mix, &res, &mut h, &mut inj)?;
            }
            if q4dump_on() { q4dump(&format!("hc_mixed-{li}"), pos, &h); }
            match &l.attn {
                QAttn::Full { wq, wk, wv, wo, q_norm, k_norm } => {
                    let _sp = crate::prof::span(7);
                    self.mv_many(&mut [(wq, &h, &mut qf), (wk, &h, &mut kk), (wv, &h, &mut vv)])?;
                    for hh in 0..nh {
                        q[hh * hd..(hh + 1) * hd].copy_from_slice(&qf[2 * hh * hd..(2 * hh + 1) * hd]);
                        gt[hh * hd..(hh + 1) * hd].copy_from_slice(&qf[(2 * hh + 1) * hd..(2 * hh + 2) * hd]);
                    }
                    for x in q.chunks_exact_mut(hd) {
                        self.be.rmsnorm(x, q_norm, self.cfg.norm_eps, &mut tmp);
                        x.copy_from_slice(&tmp);
                    }
                    for x in kk.chunks_exact_mut(hd) {
                        self.be.rmsnorm(x, k_norm, self.cfg.norm_eps, &mut tmp);
                        x.copy_from_slice(&tmp);
                    }
                    rope_heads_ext(self.be.as_ref(), RopeStyle::NeoX, self.shape.rope_theta, &self.rope, hd, &mut q, pos, true);
                    rope_heads_ext(self.be.as_ref(), RopeStyle::NeoX, self.shape.rope_theta, &self.rope, hd, &mut kk, pos, false);
                    cache.k[li].push_f32(&kk);
                    cache.v[li].push_f32(&vv);
                    let mut cells = None;
                    if let Some(ix) = &l.idx {
                        let mut kr = vec![0f32; QSA_HD];
                        self.mv(&ix.kp, &h, &mut kr)?;
                        self.qsa_push(ix, &mut cache.ik[li], &mut cache.pk[li], &kr, pos);
                        if !qsa_dense() && (pos + 1) / QSA_POOL > QSA_TOP {
                            let mut qr = vec![0f32; QSA_NH * QSA_HD];
                            self.mv(&ix.qp, &h, &mut qr)?;
                            cells = self.qsa_cells(ix, &cache.pk[li], &qr, pos);
                        }
                    }
                    match &cells {
                        Some(cs) => self.attend_cells(&q, &cache.k[li], &cache.v[li], cs, &mut ctx),
                        None => attend_par(self.be.as_ref(), &self.shape, &q, &cache.k[li], &cache.v[li], pos + 1, &mut ctx, self.be.threads()),
                    }
                    if cache.k[li].is_disk() && pos % 64 == 63 {
                        let keep = kv_keep_tail_tokens() * kk.len();
                        cache.k[li].evict_cold(keep);
                        cache.v[li].evict_cold(keep);
                    }
                    ctx.iter_mut().zip(&gt).for_each(|(a, g)| *a *= sigm(*g));
                    self.mv(wo, &ctx, &mut o)?;
                    if q4dump_on() { q4dump(&format!("attn_output-{li}"), pos, &o); }
                }
                QAttn::Linear { qkvz: wqkvz, ba: wba, out, params } => {
                    let st = cache.lin[li].as_mut().ok_or("missing linear state")?;
                    {
                        let _sp = crate::prof::span(5);
                        self.mv_many(&mut [(wqkvz, &h, &mut qkvz), (wba, &h, &mut ba)])?;
                    }
                    let cd = sh.conv_dim();
                    let nv = sh.n_v_heads;
                    {
                        let _sp = crate::prof::span(6);
                        linear_step_th(sh, params, self.cfg.norm_eps, st, &qkvz[..cd], &qkvz[cd..], &ba[nv..], &ba[..nv], &mut lout, self.be.threads());
                    }
                    let _sp = crate::prof::span(5);
                    self.mv(out, &lout, &mut o)?;
                    if q4dump_on() { q4dump(&format!("linear_attn_qkvz-{li}"), pos, &qkvz); }
                    if q4dump_on() { q4dump(&format!("linear_attn_out-{li}"), pos, &o); }
                }
            }
            self.hc_combine(&mut res, &o, &inj);
            if q4dump_on() { q4dump(&format!("hc_combine-{li}"), pos, &res); }
            {
                let _sp = crate::prof::span(9);
                self.hc_mix(&l.ffn_mix, &res, &mut h, &mut inj)?;
            }
            if q4dump_on() { q4dump(&format!("ffn_mix-{li}"), pos, &h); }
            if q4dump_on() {
                let mut lg = vec![0f32; 256];
                self.mv(&l.moe.router, &h, &mut lg)?;
                let mut ix: Vec<usize> = (0..lg.len()).collect();
                ix.sort_by(|a, b| lg[*b].partial_cmp(&lg[*a]).unwrap());
                let m = lg[ix[0]];
                let z: f32 = lg.iter().map(|v| (v - m).exp()).sum();
                let top: Vec<String> = ix[..10].iter().map(|i| format!("{}:{:.4}", i, (lg[*i] - m).exp() / z)).collect();
                eprintln!("R {} {} {}", li, pos, top.join(" "));
            }
            moe_ffn(self.be.as_ref(), &self.src, &self.experts, &self.moe, &l.moe, li, &h, &mut o)?;
            if q4dump_on() { q4dump(&format!("ffn_out-{li}"), pos, &o); }
            self.hc_combine(&mut res, &o, &inj);
            if q4dump_on() { q4dump(&format!("l_last-{li}"), pos, &res); }
        }
        cache.len += 1;
        let _sp = crate::prof::span(0);
        self.hc_mix(&self.head, &res, &mut h, &mut inj)?;
        q4dump("result_norm", pos, &h);
        let mut logits = vec![0f32; self.cfg.vocab];
        self.mv(&self.output, &h, &mut logits)?;
        q4dump("result_output", pos, &logits);
        Ok(logits)
    }

    fn mm(&self, t: &TensorInfo, xs: &[f32], n: usize, ys: &mut [f32]) -> Result<(), String> {
        let w = self.view(t)?;
        assert_eq!(ys.len(), n * w.rows);
        // SAFETY: ys holds n rows of w.rows floats and is borrowed exclusively.
        unsafe { self.be.matmul(&w, xs, n, ys.as_mut_ptr(), w.rows) };
        Ok(())
    }

    /// `hc_mix` for `n` tokens (rows of `res`, `mixed`, `inject`), projections batched.
    fn hc_mix_b(&self, m: &HcMix, n: usize, res: &[f32], mixed: &mut [f32], inject: &mut [f32]) -> Result<(), String> {
        let (d, hc) = (self.cfg.d_model, self.hc);
        let hcd = hc * d;
        let mut xn = vec![0f32; n * hcd];
        {
            let xp = SyncPtr(xn.as_mut_ptr());
            self.par_tokens(n, &|t| {
                // SAFETY: token t owns xn[t*hcd..(t+1)*hcd].
                let o = unsafe { std::slice::from_raw_parts_mut(xp.at(t * hcd), hcd) };
                self.gnorm(&res[t * hcd..(t + 1) * hcd], &m.norm, o);
            });
        }
        let inv = 1.0 / hc as f32;
        let mut lo = vec![0f32; n * m.lo];
        if m.merged {
            let r = m.lo + hc;
            let mut li = vec![0f32; n * r];
            self.mm(&m.down, &xn, n, &mut li)?;
            for t in 0..n {
                lo[t * m.lo..(t + 1) * m.lo].copy_from_slice(&li[t * r..t * r + m.lo]);
                for s in 0..hc {
                    inject[t * hc + s] = li[t * r + m.lo + s] * inv;
                }
            }
        } else {
            self.mm(&m.down, &xn, n, &mut lo)?;
            if let Some(t) = &m.inject {
                self.mm(t, &xn, n, inject)?;
            }
            inject.iter_mut().for_each(|v| *v *= inv);
        }
        for v in lo.iter_mut() {
            let x = *v * inv;
            *v = x * sigm(x);
        }
        let mut gate = vec![0f32; n * hcd];
        self.mm(&m.up, &lo, n, &mut gate)?;
        let mp = SyncPtr(mixed.as_mut_ptr());
        self.par_tokens(n, &|t| {
            // SAFETY: token t owns mixed[t*d..(t+1)*d].
            let mx = unsafe { std::slice::from_raw_parts_mut(mp.at(t * d), d) };
            mx.iter_mut().for_each(|v| *v = 0.0);
            for s in 0..hc {
                for i in 0..d {
                    mx[i] += xn[t * hcd + s * d + i] * sigm(gate[t * hcd + s * d + i]);
                }
            }
            mx.iter_mut().for_each(|v| *v *= inv);
        });
        Ok(())
    }

    /// Runs `f(t)` for every token `t < n`, split in contiguous ranges over the shared pool.
    fn par_tokens(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        let th = self.be.threads().max(1).min(n).max(1);
        cautreo_kernels::parallel::run_chunks(th, &|c| {
            for t in n * c / th..n * (c + 1) / th {
                f(t);
            }
        });
    }

    /// `hc_combine` for each of `n` tokens, in parallel (same per-token arithmetic).
    fn hc_combine_b(&self, n: usize, res: &mut [f32], out: &[f32], inject: &[f32]) {
        let (d, hc) = (self.cfg.d_model, self.hc);
        let hcd = hc * d;
        let rp = SyncPtr(res.as_mut_ptr());
        self.par_tokens(n, &|t| {
            // SAFETY: token t owns res[t*hcd..(t+1)*hcd].
            let r = unsafe { std::slice::from_raw_parts_mut(rp.at(t * hcd), hcd) };
            self.hc_combine(r, &out[t * d..(t + 1) * d], &inject[t * hc..(t + 1) * hc]);
        });
    }

    /// Batched prefill of `toks` (CAUTREO_Q4_BATCH tokens per chunk, default 128; 0 = token by
    /// token). Projections and experts run as one matmul over the chunk (equal to matvec per
    /// token); PLE, attention, the linear recurrence and routing stay in token order. Returns
    /// the logits of the last token.
    fn step_batch(&self, toks: &[u32], cache: &mut Q4Cache) -> Result<Vec<f32>, String> {
        let n = toks.len();
        let (d, hc) = (self.cfg.d_model, self.hc);
        let hcd = hc * d;
        let pos0 = cache.len;
        cache.toks.extend_from_slice(toks);
        let mut res = vec![0f32; n * hcd];
        {
            let _sp = crate::prof::span(8);
            let ew = self.view(&self.embd)?;
            let mut e = vec![0f32; d];
            for (t, &tok) in toks.iter().enumerate() {
                dequant_row(ew.dtype, ew.row(tok as usize), &mut e);
                for s in 0..hc {
                    res[t * hcd + s * d..t * hcd + (s + 1) * d].copy_from_slice(&e);
                }
            }
        }
        let (mut h, mut inj, mut o) = (vec![0f32; n * d], vec![0f32; n * hc], vec![0f32; n * d]);
        let sh = &self.lin;
        let (cd, vd, nv) = (sh.conv_dim(), sh.value_dim(), sh.n_v_heads);
        let (nh, nkv, hd) = (self.shape.n_heads, self.shape.n_kv_heads, self.shape.head_dim);
        let mut tmp = vec![0f32; hd];
        for (li, l) in self.layers.iter().enumerate() {
            if let Some(p) = &self.ple {
                if p.layer == li {
                    let _sp = crate::prof::span(8);
                    if std::env::var("CAUTREO_Q4_PLEB").as_deref() == Ok("0") {
                        for t in 0..n {
                            self.ple(p, cache, pos0 + t, &mut res[t * hcd..(t + 1) * hcd])?;
                        }
                    } else {
                        self.ple_batch(p, cache, pos0, n, &mut res[..n * hcd])?;
                    }
                }
            }
            {
                let _sp = crate::prof::span(9);
                self.hc_mix_b(&l.attn_mix, n, &res, &mut h, &mut inj)?;
            }
            match &l.attn {
                QAttn::Full { wq, wk, wv, wo, q_norm, k_norm } => {
                    let _sp = crate::prof::span(7);
                    let (mut qf, mut kk, mut vv) = (vec![0f32; n * 2 * nh * hd], vec![0f32; n * nkv * hd], vec![0f32; n * nkv * hd]);
                    self.mm(wq, &h, n, &mut qf)?;
                    self.mm(wk, &h, n, &mut kk)?;
                    self.mm(wv, &h, n, &mut vv)?;
                    let mut ctx = vec![0f32; n * nh * hd];
                    let (mut q, mut gt) = (vec![0f32; nh * hd], vec![0f32; nh * hd]);
                    let (mut kr, mut qr) = (Vec::new(), Vec::new());
                    if let Some(ix) = &l.idx {
                        kr = vec![0f32; n * QSA_HD];
                        self.mm(&ix.kp, &h, n, &mut kr)?;
                        if !qsa_dense() && (pos0 + n) / QSA_POOL > QSA_TOP {
                            qr = vec![0f32; n * QSA_NH * QSA_HD];
                            self.mm(&ix.qp, &h, n, &mut qr)?;
                        }
                    }
                    for t in 0..n {
                        let pos = pos0 + t;
                        let qft = &qf[t * 2 * nh * hd..(t + 1) * 2 * nh * hd];
                        for hh in 0..nh {
                            q[hh * hd..(hh + 1) * hd].copy_from_slice(&qft[2 * hh * hd..(2 * hh + 1) * hd]);
                            gt[hh * hd..(hh + 1) * hd].copy_from_slice(&qft[(2 * hh + 1) * hd..(2 * hh + 2) * hd]);
                        }
                        for x in q.chunks_exact_mut(hd) {
                            self.be.rmsnorm(x, q_norm, self.cfg.norm_eps, &mut tmp);
                            x.copy_from_slice(&tmp);
                        }
                        let kt = &mut kk[t * nkv * hd..(t + 1) * nkv * hd];
                        for x in kt.chunks_exact_mut(hd) {
                            self.be.rmsnorm(x, k_norm, self.cfg.norm_eps, &mut tmp);
                            x.copy_from_slice(&tmp);
                        }
                        rope_heads_ext(self.be.as_ref(), RopeStyle::NeoX, self.shape.rope_theta, &self.rope, hd, &mut q, pos, true);
                        rope_heads_ext(self.be.as_ref(), RopeStyle::NeoX, self.shape.rope_theta, &self.rope, hd, kt, pos, false);
                        cache.k[li].push_f32(kt);
                        cache.v[li].push_f32(&vv[t * nkv * hd..(t + 1) * nkv * hd]);
                        let cx = &mut ctx[t * nh * hd..(t + 1) * nh * hd];
                        let mut cells = None;
                        if let Some(ix) = &l.idx {
                            self.qsa_push(ix, &mut cache.ik[li], &mut cache.pk[li], &kr[t * QSA_HD..(t + 1) * QSA_HD], pos);
                            if !qr.is_empty() {
                                let qrt = &qr[t * QSA_NH * QSA_HD..(t + 1) * QSA_NH * QSA_HD];
                                cells = self.qsa_cells(ix, &cache.pk[li], qrt, pos);
                            }
                        }
                        match &cells {
                            Some(cs) => self.attend_cells(&q, &cache.k[li], &cache.v[li], cs, cx),
                            None => attend_par(self.be.as_ref(), &self.shape, &q, &cache.k[li], &cache.v[li], pos + 1, cx, self.be.threads()),
                        }
                        if cache.k[li].is_disk() && (t + 1 == n || pos % 64 == 63) {
                            let keep = kv_keep_tail_tokens() * nkv * hd;
                            cache.k[li].evict_cold(keep);
                            cache.v[li].evict_cold(keep);
                        }
                        cx.iter_mut().zip(&gt).for_each(|(a, g)| *a *= sigm(*g));
                    }
                    self.mm(wo, &ctx, n, &mut o)?;
                }
                QAttn::Linear { qkvz: wqkvz, ba: wba, out, params } => {
                    let st = cache.lin[li].as_mut().ok_or("missing linear state")?;
                    let (mut qkvz, mut ba) = (vec![0f32; n * (cd + vd)], vec![0f32; n * 2 * nv]);
                    {
                        let _sp = crate::prof::span(5);
                        self.mm(wqkvz, &h, n, &mut qkvz)?;
                        self.mm(wba, &h, n, &mut ba)?;
                    }
                    let (mut qkv, mut z, mut a, mut b) = (vec![0f32; n * cd], vec![0f32; n * vd], vec![0f32; n * nv], vec![0f32; n * nv]);
                    for t in 0..n {
                        qkv[t * cd..(t + 1) * cd].copy_from_slice(&qkvz[t * (cd + vd)..t * (cd + vd) + cd]);
                        z[t * vd..(t + 1) * vd].copy_from_slice(&qkvz[t * (cd + vd) + cd..(t + 1) * (cd + vd)]);
                        a[t * nv..(t + 1) * nv].copy_from_slice(&ba[t * 2 * nv + nv..(t + 1) * 2 * nv]);
                        b[t * nv..(t + 1) * nv].copy_from_slice(&ba[t * 2 * nv..t * 2 * nv + nv]);
                    }
                    let mut lout = vec![0f32; n * vd];
                    {
                        let _sp = crate::prof::span(6);
                        linear_prefill(sh, params, self.cfg.norm_eps, st, n, &qkv, &z, &a, &b, &mut lout, self.be.threads());
                    }
                    let _sp = crate::prof::span(5);
                    self.mm(out, &lout, n, &mut o)?;
                }
            }
            self.hc_combine_b(n, &mut res, &o, &inj);
            {
                let _sp = crate::prof::span(9);
                self.hc_mix_b(&l.ffn_mix, n, &res, &mut h, &mut inj)?;
            }
            moe_ffn_batch(self.be.as_ref(), &self.src, &self.experts, &self.moe, &l.moe, li, n, &h, &mut o)?;
            self.hc_combine_b(n, &mut res, &o, &inj);
        }
        cache.len += n;
        let _sp = crate::prof::span(0);
        let (mut hl, mut il) = (vec![0f32; d], inj[(n - 1) * hc..n * hc].to_vec());
        self.hc_mix(&self.head, &res[(n - 1) * hcd..n * hcd], &mut hl, &mut il)?;
        let mut logits = vec![0f32; self.cfg.vocab];
        self.mv(&self.output, &hl, &mut logits)?;
        Ok(logits)
    }

    fn batch_chunk() -> usize {
        static B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *B.get_or_init(|| std::env::var("CAUTREO_Q4_BATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(128))
    }

    fn with_cache<R>(&self, state: &mut dyn State, f: impl FnOnce(&mut Q4Cache) -> Result<R, String>) -> Result<R, String> {
        let key = state as *const dyn State as *const () as usize;
        let mut cache = {
            let mut m = self.reg.lock().map_err(|_| "state registry poisoned")?;
            m.remove(&key).ok_or("state does not belong to this model")?
        };
        let r = f(&mut cache);
        if let Ok(mut m) = self.reg.lock() {
            m.insert(key, cache);
        }
        r
    }

    /// Logits of every input position, streamed to `each(index, logits)`.
    pub fn forward_each(&self, tokens: &[u32], state: &mut dyn State, each: &mut dyn FnMut(usize, &[f32])) -> Result<(), String> {
        self.with_cache(state, |c| {
            if c.len + tokens.len() > self.cfg.max_ctx {
                return Err(format!("qwen4exp: context over {} tokens", self.cfg.max_ctx));
            }
            for (i, t) in tokens.iter().enumerate() {
                if *t as usize >= self.cfg.vocab {
                    return Err(format!("token {t} out of vocabulary"));
                }
                let lg = self.step(*t, c)?;
                each(i, &lg);
            }
            Ok(())
        })
    }
}

impl<S: ModelSource + Send + Sync> Model for Qwen4Model<S> {
    fn config(&self) -> &ModelConfig {
        &self.cfg
    }
    fn new_state(&self) -> Box<dyn State> {
        let mut st = Box::new(Q4State { key: 0, reg: self.reg.clone() });
        st.key = &*st as *const Q4State as usize;
        let n = self.cfg.n_layers;
        let cache = Q4Cache {
            k: (0..n).map(|_| KvBuf::new()).collect(),
            v: (0..n).map(|_| KvBuf::new()).collect(),
            lin: self.recur[..n].iter().map(|r| if *r { Some(LinearState::new(&self.lin)) } else { None }).collect(),
            toks: Vec::new(),
            ple_hist: Vec::new(),
            len: 0,
            ik: vec![Vec::new(); n],
            pk: vec![Vec::new(); n],
        };
        if let Ok(mut m) = self.reg.lock() {
            m.insert(st.key, cache);
        }
        st
    }
    fn fork_state(&self, state: &dyn State) -> Option<Box<dyn State>> {
        let key = state as *const dyn State as *const () as usize;
        let mut m = self.reg.lock().ok()?;
        let c = m.get(&key)?.clone();
        let mut st = Box::new(Q4State { key: 0, reg: self.reg.clone() });
        st.key = &*st as *const Q4State as usize;
        m.insert(st.key, c);
        Some(st)
    }
    fn state_bytes(&self, state: &dyn State) -> usize {
        let key = state as *const dyn State as *const () as usize;
        let Ok(m) = self.reg.lock() else { return 0 };
        let Some(c) = m.get(&key) else { return 0 };
        let f32s = |v: &Vec<Vec<f32>>| v.iter().map(|x| x.len() * 4).sum::<usize>();
        c.k.iter().chain(c.v.iter()).map(|x| x.ram_bytes()).sum::<usize>()
            + c.lin.iter().flatten().map(|l| l.bytes()).sum::<usize>()
            + f32s(&c.ik)
            + f32s(&c.pk)
            + (c.toks.len() + c.ple_hist.len()) * 4
    }
    fn forward(&self, tokens: &[u32], state: &mut dyn State) -> Result<Vec<f32>, String> {
        let bc = Self::batch_chunk();
        if bc > 1 && tokens.len() > 1 && !q4dump_on() {
            if tokens.iter().any(|t| *t as usize >= self.cfg.vocab) {
                return Err("token out of vocabulary".into());
            }
            return self.with_cache(state, |c| {
                if c.len + tokens.len() > self.cfg.max_ctx {
                    return Err(format!("qwen4exp: context over {} tokens", self.cfg.max_ctx));
                }
                let mut last = Vec::new();
                for ch in tokens.chunks(bc) {
                    last = self.step_batch(ch, c)?;
                }
                Ok(last)
            });
        }
        let mut last = Vec::new();
        let n = tokens.len();
        self.forward_each(tokens, state, &mut |i, l| {
            if i + 1 == n {
                last = l.to_vec();
            }
        })?;
        if last.is_empty() {
            return Err("forward called with no tokens".into());
        }
        Ok(last)
    }
}
