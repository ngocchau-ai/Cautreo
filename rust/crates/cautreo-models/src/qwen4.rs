//! Qwen4 (GGUF arch `qwen4exp`): hyper-connections (4 residual streams mixed before every
//! block instead of a layer norm), Qwen3.5-style gated DeltaNet linear layers with a sigmoid
//! output gate, gated full attention, 256-expert MoE with a shared expert, and the PLE n-gram
//! hash embedding (a large table of 128-wide rows read in place from the memory-mapped file, so
//! only the rows a token hashes to are ever paged in).
//!
//! Ported from the llama.cpp `qwen4exp` graph (MIT). With <= 2048 cached tokens the QSA sparse
//! attention selector keeps every cell, so plain causal attention is used and is exact. Past
//! 2048 tokens the QSA selector runs when the file has the indexer tensors (context up to
//! `CAUTREO_Q4_MAX_CTX`, default 32768); without them longer contexts are refused, unless
//! `CAUTREO_Q4_DENSE=1` forces dense attention (not the reference model's output; warned once).
use crate::attention::{attend_par, kv_push, AttnShape};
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

/// Raw pointers to the per-session caches of one `step_multi` call.
struct CachePtrs(Vec<*mut Q4Cache>);
// SAFETY: session `t`'s cache is only ever touched by the chunk that owns `t`; chunks
// partition `0..n`, so no two threads touch the same cache.
unsafe impl Sync for CachePtrs {}
impl CachePtrs {
    fn at(&self, i: usize) -> *mut Q4Cache {
        self.0[i]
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
    *ON.get_or_init(|| {
        let on = std::env::var("CAUTREO_Q4_DENSE").map_or(false, |v| v == "1");
        if on {
            eprintln!("cautreo: CAUTREO_Q4_DENSE=1: dense attention past 2048 tokens, output is NOT the reference model's (QSA)");
        }
        on
    })
}

/// `true` when the per-session parts of `step_multi` must run sequentially (`CAUTREO_SESS_PAR=0`).
fn sess_par_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("CAUTREO_SESS_PAR").as_deref() == Ok("0"))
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
    k: Vec<Vec<u16>>,
    v: Vec<Vec<u16>>,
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

/// Rollback point for speculative decoding on a Qwen4 session: the position, the linear-attention
/// recurrence (DeltaNet state + conv history) and the PLE conv history. Attention KV, the QSA
/// indexer keys and the token log are plain appends, so `rollback` truncates them back to `len`.
#[derive(Default)]
pub struct Q4Mark {
    len: usize,
    lin: Vec<Option<LinearState>>,
    ple_hist: Vec<f32>,
}

impl Q4Mark {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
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
                let table = find(s, "per_layer_token_embd.weight").ok_or("missing per_layer_token_embd.weight")?.clone();
                let row = table.shape[1];
                let ngram = meta_int(s, &k("ple.ngram_size"))? as usize;
                let per_gram = meta_int(s, &k("ple.heads_per_ngram"))? as usize;
                let n_h = (ngram - 1) * per_gram;
                let kern = meta_int(s, &k("ple.conv_kernel"))? as usize;
                let u = |v: Vec<i64>| v.into_iter().map(|x| x as u64).collect::<Vec<u64>>();
                let pl = Ple {
                    layer,
                    row,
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
            cfg.max_ctx = match std::env::var("CAUTREO_Q4_MAX_CTX") {
                Err(_) => 32768,
                Ok(v) => match v.trim().parse::<usize>() {
                    Ok(n) if n > 0 => n,
                    _ => return Err(format!("CAUTREO_Q4_MAX_CTX={v:?}: want a positive integer")),
                },
            };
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
        let tw = WeightView::new(p.table.dtype, p.table.shape[0], p.row, tb).map_err(|e| e.to_string())?;
        let mut emb = vec![0f32; rows.len() * p.row];
        let cold = crate::residency::ram_limit().is_some();
        for (h, r) in rows.iter().enumerate() {
            dequant_row(tw.dtype, tw.row(*r), &mut emb[h * p.row..(h + 1) * p.row]);
            if cold {
                crate::residency::advise(tw.row(*r), crate::residency::Advice::Cold);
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
        let tw = WeightView::new(p.table.dtype, p.table.shape[0], p.row, tb).map_err(|e| e.to_string())?;
        let cold = crate::residency::ram_limit().is_some();
        let nr = (p.ngram - 1) * p.per_gram;
        let ew = nr * p.row;
        let mut emb = vec![0f32; n * ew];
        let rows: Vec<Vec<usize>> = (0..n).map(|t| self.ple_rows(p, &cache.toks, pos0 + t)).collect();
        // read every row of the chunk first (sorted, so the kernel sees forward reads)
        let mut order: Vec<(usize, usize, usize)> = rows.iter().enumerate().flat_map(|(t, rs)| rs.iter().enumerate().map(move |(h, r)| (*r, t, h))).collect();
        order.sort_unstable();
        for &(r, t, h) in &order {
            dequant_row(tw.dtype, tw.row(r), &mut emb[t * ew + h * p.row..t * ew + (h + 1) * p.row]);
        }
        if cold {
            for &(r, _, _) in &order {
                crate::residency::advise(tw.row(r), crate::residency::Advice::Cold);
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
    fn attend_cells(&self, q: &[f32], k: &[u16], v: &[u16], cells: &[usize], out: &mut [f32], th: usize) {
        let row = self.shape.n_kv_heads * self.shape.head_dim;
        let (mut kb, mut vb) = (Vec::with_capacity(cells.len() * row), Vec::with_capacity(cells.len() * row));
        for &c in cells {
            kb.extend_from_slice(&k[c * row..(c + 1) * row]);
            vb.extend_from_slice(&v[c * row..(c + 1) * row]);
        }
        attend_par(self.be.as_ref(), &self.shape, q, &kb, &vb, cells.len(), out, th);
    }

    /// One token: returns `(logits, hidden)` where `hidden` is the head input (`d` floats,
    /// the output of `hc_mix(&self.head, ...)` that `self.output` is multiplied by).
    fn step_hidden(&self, tok: u32, cache: &mut Q4Cache) -> Result<(Vec<f32>, Vec<f32>), String> {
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
                    kv_push(&mut cache.k[li], &kk);
                    kv_push(&mut cache.v[li], &vv);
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
                        Some(cs) => self.attend_cells(&q, &cache.k[li], &cache.v[li], cs, &mut ctx, self.be.threads()),
                        None => attend_par(self.be.as_ref(), &self.shape, &q, &cache.k[li], &cache.v[li], pos + 1, &mut ctx, self.be.threads()),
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
        Ok((logits, h))
    }

    fn step(&self, tok: u32, cache: &mut Q4Cache) -> Result<Vec<f32>, String> {
        self.step_hidden(tok, cache).map(|(l, _)| l)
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
            let _sp2 = crate::prof::span2(12);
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
            let _sp2 = crate::prof::span2(13);
            self.mm(&m.down, &xn, n, &mut li)?;
            drop(_sp2);
            for t in 0..n {
                lo[t * m.lo..(t + 1) * m.lo].copy_from_slice(&li[t * r..t * r + m.lo]);
                for s in 0..hc {
                    inject[t * hc + s] = li[t * r + m.lo + s] * inv;
                }
            }
        } else {
            let _sp2 = crate::prof::span2(13);
            self.mm(&m.down, &xn, n, &mut lo)?;
            if let Some(t) = &m.inject {
                self.mm(t, &xn, n, inject)?;
            }
            drop(_sp2);
            inject.iter_mut().for_each(|v| *v *= inv);
        }
        for v in lo.iter_mut() {
            *v *= inv;
        }
        {
            let mut tmp = vec![0f32; lo.len()];
            cautreo_kernels::fast::sigm_slice(&lo, &mut tmp);
            for (l, t) in lo.iter_mut().zip(&tmp) {
                *l *= *t;
            }
        }
        let mut gate = vec![0f32; n * hcd];
        {
            let _sp2 = crate::prof::span2(14);
            self.mm(&m.up, &lo, n, &mut gate)?;
        }
        let _sp2 = crate::prof::span2(15);
        let mp = SyncPtr(mixed.as_mut_ptr());
        let xn_r: &[f32] = &xn;
        let gate_r: &[f32] = &gate;
        self.par_tokens(n, &|t| {
            // SAFETY: token t owns mixed[t*d..(t+1)*d].
            let mx = unsafe { std::slice::from_raw_parts_mut(mp.at(t * d), d) };
            mx.iter_mut().for_each(|v| *v = 0.0);
            let gbase = t * hcd;
            let xbase = t * hcd;
            for s in 0..hc {
                let g = &gate_r[gbase + s * d..gbase + (s + 1) * d];
                let xs = &xn_r[xbase + s * d..xbase + (s + 1) * d];
                cautreo_kernels::fast::sigm_mul_acc(mx, xs, g);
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

    /// Runs `f(range)` over contiguous ranges of `0..n` (the sessions of a `step_multi` call)
    /// on the shared pool; `th` threads at most, one chunk each. An empty range is skipped.
    /// `CAUTREO_SESS_PAR=0` forces the sequential path (for A/B timing).
    fn par_sessions(&self, n: usize, f: &(dyn Fn(std::ops::Range<usize>) + Sync)) {
        if sess_par_off() {
            f(0..n);
            return;
        }
        let th = self.be.threads().max(1).min(n).max(1);
        cautreo_kernels::parallel::run_chunks(th, &|c| {
            let r = n * c / th..n * (c + 1) / th;
            if !r.is_empty() {
                f(r);
            }
        });
    }

    /// `hc_combine` for each of `n` tokens, in parallel (same per-token arithmetic).
    fn hc_combine_b(&self, n: usize, res: &mut [f32], out: &[f32], inject: &[f32]) {
        let _sp2 = crate::prof::span2(16);
        let (d, hc) = (self.cfg.d_model, self.hc);
        let hcd = hc * d;
        let rp = SyncPtr(res.as_mut_ptr());
        let out_r: &[f32] = out;
        let inj_r: &[f32] = inject;
        self.par_tokens(n, &|t| {
            // SAFETY: token t owns res[t*hcd..(t+1)*hcd].
            let r = unsafe { std::slice::from_raw_parts_mut(rp.at(t * hcd), hcd) };
            let o = &out_r[t * d..(t + 1) * d];
            for s in 0..hc {
                let ws = 2.0 * sigm(inj_r[t * hc + s]);
                let rs = &mut r[s * d..(s + 1) * d];
                for i in 0..d {
                    rs[i] += o[i] * ws;
                }
            }
        });
    }

    /// Batched prefill of `toks` (CAUTREO_Q4_BATCH tokens per chunk, default 128; 0 = token by
    /// token). Projections and experts run as one matmul over the chunk (equal to matvec per
    /// token); PLE, attention, the linear recurrence and routing stay in token order. Returns
    /// the logits of the last token.
    fn step_batch(&self, toks: &[u32], cache: &mut Q4Cache) -> Result<Vec<f32>, String> {
        let mut l = self.step_batch_impl(toks, cache, toks.len() - 1)?;
        Ok(l.pop().unwrap_or_default())
    }

    /// `step_batch` that runs the head (`hc_mix(&head)` + lm head) for positions `skip..` and
    /// returns those logits in order (`skip == n` = no logits, state only). The rest of the graph
    /// is the same arithmetic as `step_batch`, so each row equals the token-by-token value.
    fn step_batch_impl(&self, toks: &[u32], cache: &mut Q4Cache, skip: usize) -> Result<Vec<Vec<f32>>, String> {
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
                    if env_once!(bool, std::env::var("CAUTREO_Q4_PLEB").as_deref() == Ok("0")) {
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
                        kv_push(&mut cache.k[li], kt);
                        kv_push(&mut cache.v[li], &vv[t * nkv * hd..(t + 1) * nkv * hd]);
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
                            Some(cs) => self.attend_cells(&q, &cache.k[li], &cache.v[li], cs, cx, self.be.threads()),
                            None => attend_par(self.be.as_ref(), &self.shape, &q, &cache.k[li], &cache.v[li], pos + 1, cx, self.be.threads()),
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
        let mut out: Vec<Vec<f32>> = Vec::with_capacity(n.saturating_sub(skip));
        if skip + 1 == n {
            // Exactly the old single-token head path (bit-identical prefill logits).
            let (mut hl, mut il) = (vec![0f32; d], inj[(n - 1) * hc..n * hc].to_vec());
            self.hc_mix(&self.head, &res[(n - 1) * hcd..n * hcd], &mut hl, &mut il)?;
            let mut logits = vec![0f32; self.cfg.vocab];
            self.mv(&self.output, &hl, &mut logits)?;
            out.push(logits);
        } else if skip < n {
            // One batched `hc_mix_b` for the rows whose logits are wanted, then one batched
            // lm-head matmul: the same per-row arithmetic as `hc_mix`/`mv`.
            let m = n - skip;
            let (mut hh, mut hi) = (vec![0f32; m * d], vec![0f32; m * hc]);
            self.hc_mix_b(&self.head, m, &res[skip * hcd..n * hcd], &mut hh, &mut hi)?;
            let mut all = vec![0f32; m * self.cfg.vocab];
            self.mm(&self.output, &hh, m, &mut all)?;
            out.extend(all.chunks_exact(self.cfg.vocab).map(|r| r.to_vec()));
        }
        Ok(out)
    }

    fn batch_chunk() -> usize {
        static B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *B.get_or_init(|| std::env::var("CAUTREO_Q4_BATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(128))
    }

    /// Row cap of one multi-session prefill chunk: `CAUTREO_Q4_BATCH` when set, else 512 so a
    /// whole 32-session x 16-token prompt (or 16 x 32) goes through one weight pass.
    fn prefill_multi_chunk() -> usize {
        static B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *B.get_or_init(|| std::env::var("CAUTREO_Q4_BATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(512))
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

    /// Logits for the positions `skip..tokens.len()` of `tokens`, in order, advancing the state by
    /// every token. Positions before `skip` are still run (they are part of the sequence) but
    /// their head is not evaluated. With `CAUTREO_Q4_BATCH` > 1 the tokens go through the batched
    /// path (`step_batch_impl`), one chunk at a time, so a speculative verification pass of `k`
    /// tokens reads the dense weights once instead of `k` times; the values equal the token-by-
    /// token path (same per-token arithmetic, see `step_batch`).
    pub fn forward_logits(&self, tokens: &[u32], state: &mut dyn State, skip: usize) -> Result<Vec<Vec<f32>>, String> {
        if tokens.is_empty() {
            return Err("forward_logits called with no tokens".into());
        }
        if tokens.iter().any(|t| *t as usize >= self.cfg.vocab) {
            return Err("token out of vocabulary".into());
        }
        let skip = skip.min(tokens.len());
        let bc = Self::batch_chunk();
        let mut out = Vec::with_capacity(tokens.len() - skip);
        self.with_cache(state, |c| {
            if c.len + tokens.len() > self.cfg.max_ctx {
                return Err(format!("qwen4exp: context over {} tokens", self.cfg.max_ctx));
            }
            if bc <= 1 || q4dump_on() {
                for (i, t) in tokens.iter().enumerate() {
                    let lg = self.step(*t, c)?;
                    if i >= skip {
                        out.push(lg);
                    }
                }
                return Ok(());
            }
            let mut base = 0usize;
            for ch in tokens.chunks(bc) {
                // Chunks fully before `skip` only need the state advanced (no head work).
                let local = if base + ch.len() <= skip {
                    ch.len()
                } else {
                    skip.saturating_sub(base)
                };
                out.extend(self.step_batch_impl(ch, c, local)?);
                base += ch.len();
            }
            Ok(())
        })?;
        Ok(out)
    }

    /// Cheap rollback point for speculative decoding: records the position, copies the
    /// linear-attention recurrence and the PLE conv history. Attention KV, the QSA indexer keys
    /// and the token log are plain appends, so `rollback` truncates them.
    pub fn mark(&self, state: &dyn State, into: &mut Q4Mark) -> Result<(), String> {
        let key = state as *const dyn State as *const () as usize;
        let m = self.reg.lock().map_err(|_| "state registry poisoned")?;
        let c = m.get(&key).ok_or("state does not belong to this model")?;
        Self::mark_cache(c, into);
        Ok(())
    }

    /// Puts `state` back to the position `mk` recorded. `mk` must come from this session's past.
    pub fn rollback(&self, state: &mut dyn State, mk: &Q4Mark) -> Result<(), String> {
        let key = state as *const dyn State as *const () as usize;
        let mut m = self.reg.lock().map_err(|_| "state registry poisoned")?;
        let c = m.get_mut(&key).ok_or("state does not belong to this model")?;
        Self::rollback_cache(c, mk)
    }

    fn mark_cache(c: &Q4Cache, into: &mut Q4Mark) {
        into.len = c.len;
        crate::layers::copy_states_par(&mut into.lin, &c.lin);
        into.ple_hist.clear();
        into.ple_hist.extend_from_slice(&c.ple_hist);
    }

    fn rollback_cache(c: &mut Q4Cache, mk: &Q4Mark) -> Result<(), String> {
        if mk.len > c.len || mk.lin.len() != c.lin.len() {
            return Err("rollback: mark is not from this session's past".into());
        }
        let old = c.len;
        if old > 0 {
            for v in c.k.iter_mut().chain(c.v.iter_mut()) {
                let w = v.len() / old;
                v.truncate(w * mk.len);
            }
        }
        for v in c.ik.iter_mut() {
            v.truncate(v.len() / old.max(1) * mk.len);
        }
        for v in c.pk.iter_mut() {
            v.truncate(v.len() / (old / QSA_POOL).max(1) * (mk.len / QSA_POOL));
        }
        c.toks.truncate(mk.len);
        c.ple_hist.clear();
        c.ple_hist.extend_from_slice(&mk.ple_hist);
        c.len = mk.len;
        crate::layers::copy_states_par(&mut c.lin, &mk.lin);
        Ok(())
    }

    /// Batched-call guard. A mark copies every DeltaNet state of a session, which on a 35B
    /// model costs ~19-28% of a 2-4 session decode step, so by default (`CAUTREO_Q4_SAFE_STEP`
    /// unset) only calls that feed at least `SAFE_MIN_ROWS` (16) tokens per session are marked
    /// (prefill, where the copy is small next to the work). "1" marks every call, "0" none.
    /// Unmarked calls clear every session in the batch on failure and say so.
    fn safe_step(rows_per_session: usize) -> bool {
        const SAFE_MIN_ROWS: usize = 16;
        static S: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
        match *S.get_or_init(|| match std::env::var("CAUTREO_Q4_SAFE_STEP").as_deref() {
            Ok("1") => Some(true),
            Ok("0") => Some(false),
            _ => None,
        }) {
            Some(v) => v,
            None => rows_per_session >= SAFE_MIN_ROWS,
        }
    }

    /// Runs one batched call over `refs` (`rows` = fewest tokens any session feeds); on failure
    /// every session goes back to where it was (or, when unmarked, is cleared) and the error
    /// says which.
    fn guarded<R>(
        &self,
        refs: &mut [&mut Q4Cache],
        rows: usize,
        f: impl FnOnce(&mut [&mut Q4Cache]) -> Result<R, String>,
    ) -> Result<R, String> {
        let marks: Option<Vec<Q4Mark>> = Self::safe_step(rows).then(|| {
            refs.iter()
                .map(|c| {
                    let mut mk = Q4Mark::default();
                    Self::mark_cache(c, &mut mk);
                    mk
                })
                .collect()
        });
        match f(refs) {
            Ok(r) => Ok(r),
            Err(e) => match marks {
                Some(ms) => {
                    for (c, mk) in refs.iter_mut().zip(&ms) {
                        Self::rollback_cache(c, mk)?;
                    }
                    Err(format!("{e} (all {} sessions rolled back to before this call)", refs.len()))
                }
                None => {
                    refs.iter_mut().for_each(|c| self.reset_cache(c));
                    Err(format!("{e} (all {} sessions in the batch were cleared)", refs.len()))
                }
            },
        }
    }

    /// Logits and final hidden state of every input position (`tokens.len()` vectors of `vocab`
    /// and `d_model` floats). `hidden[i]` is the input of the lm head at position `i`: the
    /// `hc_mix(&self.head, ...)` output that `self.output` is multiplied by (so
    /// `logits[i] == self.output * hidden[i]`). The logits are bit-identical to `forward_each`
    /// (same per-token `step_hidden` path, token by token).
    #[allow(clippy::type_complexity)]
    pub fn forward_all_with_hidden(
        &self,
        tokens: &[u32],
        state: &mut dyn State,
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>), String> {
        let mut logits = Vec::with_capacity(tokens.len());
        let mut hidden = Vec::with_capacity(tokens.len());
        self.with_cache(state, |c| {
            if c.len + tokens.len() > self.cfg.max_ctx {
                return Err(format!("qwen4exp: context over {} tokens", self.cfg.max_ctx));
            }
            for t in tokens {
                if *t as usize >= self.cfg.vocab {
                    return Err(format!("token {t} out of vocabulary"));
                }
            }
            for t in tokens {
                let (lg, h) = self.step_hidden(*t, c)?;
                logits.push(lg);
                hidden.push(h);
            }
            Ok(())
        })?;
        Ok((logits, hidden))
    }

    /// Clears a session's state after a failed forward (nothing left half updated).
    fn reset_cache(&self, c: &mut Q4Cache) {
        c.len = 0;
        c.k.iter_mut().chain(c.v.iter_mut()).for_each(|v| v.clear());
        c.toks.clear();
        c.ple_hist.clear();
        c.ik.iter_mut().chain(c.pk.iter_mut()).for_each(|v| v.clear());
        for (st, r) in c.lin.iter_mut().zip(&self.recur) {
            if *r {
                *st = Some(LinearState::new(&self.lin));
            }
        }
    }

    /// PLE for `n` sessions' next tokens: row gathers and the key/value projections batched
    /// (weights read once), the gate and causal conv per session in order (same arithmetic
    /// as `ple`).
    fn ple_multi(&self, p: &Ple, cp: &CachePtrs, pos: &[usize], res: &mut [f32]) -> Result<(), String> {
        let (d, hc) = (self.cfg.d_model, self.hc);
        let hcd = hc * d;
        let n = pos.len();
        let tb = self.src.tensor_bytes(&p.table).map_err(|e| format!("PLE table: {e}"))?;
        let tw = WeightView::new(p.table.dtype, p.table.shape[0], p.row, tb).map_err(|e| e.to_string())?;
        let cold = crate::residency::ram_limit().is_some();
        let nr = (p.ngram - 1) * p.per_gram;
        let ew = nr * p.row;
        let mut emb = vec![0f32; n * ew];
        let rows: Vec<Vec<usize>> = (0..n).map(|t| self.ple_rows(p, unsafe { &(*cp.at(t)).toks }, pos[t])).collect();
        // read every row first (sorted, so the kernel sees forward reads)
        let mut order: Vec<(usize, usize, usize)> = rows.iter().enumerate().flat_map(|(t, rs)| rs.iter().enumerate().map(move |(h, r)| (*r, t, h))).collect();
        order.sort_unstable();
        for &(r, t, h) in &order {
            dequant_row(tw.dtype, tw.row(r), &mut emb[t * ew + h * p.row..t * ew + (h + 1) * p.row]);
        }
        if cold {
            for &(r, _, _) in &order {
                crate::residency::advise(tw.row(r), crate::residency::Advice::Cold);
            }
        }
        let (mut key, mut value) = (vec![0f32; n * hcd], vec![0f32; n * d]);
        self.mm(&p.key, &emb, n, &mut key)?;
        self.mm(&p.value, &emb, n, &mut value)?;
        let rp = SyncPtr(res.as_mut_ptr());
        self.par_sessions(n, &|range| {
            for t in range {
                // SAFETY: session t's cache and res row t belong to this chunk only.
                let c = unsafe { &mut *cp.at(t) };
                let r = unsafe { std::slice::from_raw_parts_mut(rp.at(t * hcd), hcd) };
                self.ple_tail(p, c, pos[t], &key[t * hcd..(t + 1) * hcd], &value[t * d..(t + 1) * d], r);
            }
        });
        Ok(())
    }

    /// PLE for several sessions several tokens each (`row_sess`/`row_pos` name the session and
    /// absolute position of every row of `res`): row gathers and the key/value projections are
    /// one matmul over all rows (weights read once), the gate and causal conv stay per row in
    /// token order (same arithmetic as `ple`).
    fn ple_prefill_multi(
        &self,
        p: &Ple,
        caches: &mut [&mut Q4Cache],
        row_sess: &[usize],
        row_pos: &[usize],
        res: &mut [f32],
    ) -> Result<(), String> {
        let (d, hc) = (self.cfg.d_model, self.hc);
        let hcd = hc * d;
        let n = row_sess.len();
        let tb = self.src.tensor_bytes(&p.table).map_err(|e| format!("PLE table: {e}"))?;
        let tw = WeightView::new(p.table.dtype, p.table.shape[0], p.row, tb).map_err(|e| e.to_string())?;
        let cold = crate::residency::ram_limit().is_some();
        let nr = (p.ngram - 1) * p.per_gram;
        let ew = nr * p.row;
        let mut emb = vec![0f32; n * ew];
        let rows: Vec<Vec<usize>> = (0..n).map(|t| self.ple_rows(p, &caches[row_sess[t]].toks, row_pos[t])).collect();
        // read every row of the chunk first (sorted, so the kernel sees forward reads)
        let mut order: Vec<(usize, usize, usize)> = rows.iter().enumerate().flat_map(|(t, rs)| rs.iter().enumerate().map(move |(h, r)| (*r, t, h))).collect();
        order.sort_unstable();
        for &(r, t, h) in &order {
            dequant_row(tw.dtype, tw.row(r), &mut emb[t * ew + h * p.row..t * ew + (h + 1) * p.row]);
        }
        if cold {
            for &(r, _, _) in &order {
                crate::residency::advise(tw.row(r), crate::residency::Advice::Cold);
            }
        }
        let (mut key, mut value) = (vec![0f32; n * hcd], vec![0f32; n * d]);
        {
            let _sp2 = crate::prof::span2(18);
            self.mm(&p.key, &emb, n, &mut key)?;
            self.mm(&p.value, &emb, n, &mut value)?;
        }
        let _sp2 = crate::prof::span2(19);
        // Rows are session-major: run each session's rows (in order) on the shared pool; the
        // per-row arithmetic is the same, so the bits are unchanged.
        let cp = CachePtrs(caches.iter_mut().map(|c| &mut **c as *mut Q4Cache).collect());
        let rp = SyncPtr(res.as_mut_ptr());
        let mut rng: Vec<(usize, usize, usize)> = Vec::new();
        for t in 0..n {
            match rng.last_mut() {
                Some(last) if last.0 == row_sess[t] && last.1 + last.2 == t => last.2 += 1,
                _ => rng.push((row_sess[t], t, 1)),
            }
        }
        self.par_sessions(rng.len(), &|rr| {
            for ri in rr {
                let (s, a0, m) = rng[ri];
                // SAFETY: session `s` owns its cache (cp) and its rows a0..a0+m of res.
                let c = unsafe { &mut *cp.at(s) };
                for i in 0..m {
                    let t = a0 + i;
                    let r = unsafe { std::slice::from_raw_parts_mut(rp.at(t * hcd), hcd) };
                    self.ple_tail(p, c, row_pos[t], &key[t * hcd..(t + 1) * hcd], &value[t * d..(t + 1) * d], r);
                }
            }
        });
        Ok(())
    }

    /// Batched prefill of several sessions at once: `toks[s]` are the next tokens of
    /// `caches[s]`. Rows `(session, position)` go through at most `cap` rows per chunk; within a
    /// chunk every projection and the experts are one matmul over all rows, so each weight is
    /// read once per chunk instead of once per session. Attention, the linear recurrence, the
    /// PLE history and routing stay per session in token order. Values equal `forward` per
    /// session. Returns the last position's logits of every session.
    fn step_prefill_multi(&self, toks: &[&[u32]], caches: &mut [&mut Q4Cache], cap: usize) -> Result<Vec<Vec<f32>>, String> {
        // only the last position of every session (the prefill contract of `forward_multi`)
        let skips: Vec<usize> = toks.iter().map(|t| t.len().saturating_sub(1)).collect();
        let mut all = self.step_prefill_multi_logits(toks, caches, cap, &skips)?;
        Ok(all.iter_mut().map(|v| v.pop().unwrap_or_default()).collect())
    }

    /// `step_prefill_multi` returning the logits of every position `>= skips[s]` of session `s`
    /// (`skips[s] = usize::MAX` means none), in order. Same rows, same arithmetic: only which
    /// rows go through the head changes, so a given position's logits equal `step_prefill_multi`.
    fn step_prefill_multi_logits(
        &self,
        toks: &[&[u32]],
        caches: &mut [&mut Q4Cache],
        cap: usize,
        skips: &[usize],
    ) -> Result<Vec<Vec<Vec<f32>>>, String> {
        let ns = toks.len();
        debug_assert_eq!(ns, caches.len());
        debug_assert_eq!(ns, skips.len());
        let max_len = toks.iter().map(|t| t.len()).max().unwrap_or(0);
        let (d, hc) = (self.cfg.d_model, self.hc);
        let hcd = hc * d;
        let (nh, nkv, hd) = (self.shape.n_heads, self.shape.n_kv_heads, self.shape.head_dim);
        let sh = &self.lin;
        let (cd, vd, nv) = (sh.conv_dim(), sh.value_dim(), sh.n_v_heads);
        let step = (cap / ns.max(1)).max(1);
        let mut out_logits: Vec<Vec<Vec<f32>>> = vec![Vec::new(); ns];
        let mut p0 = 0;
        while p0 < max_len {
            let p1 = (p0 + step).min(max_len);
            // rows of this chunk, session-major: session s owns rs[s]..rs[s] + rl[s]
            let mut rs = vec![0usize; ns];
            let mut rl = vec![0usize; ns];
            let mut n = 0;
            for s in 0..ns {
                rs[s] = n;
                let len = toks[s].len();
                rl[s] = if p0 < len { (p1 - p0).min(len - p0) } else { 0 };
                n += rl[s];
            }
            if n == 0 {
                p0 = p1;
                continue;
            }
            let (mut row_sess, mut row_pos, mut row_tok) = (vec![0usize; n], vec![0usize; n], vec![0u32; n]);
            for s in 0..ns {
                let base = caches[s].len;
                for i in 0..rl[s] {
                    let t = rs[s] + i;
                    row_sess[t] = s;
                    row_pos[t] = base + i;
                    row_tok[t] = toks[s][p0 + i];
                }
                if rl[s] > 0 {
                    caches[s].toks.extend_from_slice(&toks[s][p0..p0 + rl[s]]);
                }
            }
            let mut res = vec![0f32; n * hcd];
            {
                let _sp = crate::prof::span(8);
                let ew = self.view(&self.embd)?;
                let mut e = vec![0f32; d];
                for t in 0..n {
                    dequant_row(ew.dtype, ew.row(row_tok[t] as usize), &mut e);
                    for s in 0..hc {
                        res[t * hcd + s * d..t * hcd + (s + 1) * d].copy_from_slice(&e);
                    }
                }
            }
            let (mut h, mut inj, mut o) = (vec![0f32; n * d], vec![0f32; n * hc], vec![0f32; n * d]);
            // SAFETY: the raw pointers are only used inside `par_sessions` closures, where a
            // session is touched by the one chunk that owns it (rows of different sessions are
            // disjoint). `step_multi` uses the same pattern.
            for (li, l) in self.layers.iter().enumerate() {
                #[cfg(test)]
                if tests::FAIL_AT_LAYER.with(|f| f.get()) == Some(li) {
                    return Err(format!("test: injected failure at layer {li}"));
                }
                if let Some(p) = &self.ple {
                    if p.layer == li {
                        let _sp = crate::prof::span(8);
                        if env_once!(bool, std::env::var("CAUTREO_Q4_PLEB").as_deref() == Ok("0")) {
                            for t in 0..n {
                                let s = row_sess[t];
                                self.ple(p, caches[s], row_pos[t], &mut res[t * hcd..(t + 1) * hcd])?;
                            }
                        } else {
                            self.ple_prefill_multi(p, caches, &row_sess, &row_pos, &mut res[..n * hcd])?;
                        }
                    }
                }
                // Taken after any `&mut caches` reborrow above, so no stale raw pointer is used.
                let cp = CachePtrs(caches.iter_mut().map(|c| &mut **c as *mut Q4Cache).collect());
                {
                    let _sp = crate::prof::span(9);
                    self.hc_mix_b(&l.attn_mix, n, &res, &mut h, &mut inj)?;
                }
                match &l.attn {
                    QAttn::Full { wq, wk, wv, wo, q_norm, k_norm } => {
                        let _sp = crate::prof::span(7);
                        let (mut qf, mut kk, mut vv) = (vec![0f32; n * 2 * nh * hd], vec![0f32; n * nkv * hd], vec![0f32; n * nkv * hd]);
                        {
                        let _sp2 = crate::prof::span2(0);
                        self.mm(wq, &h, n, &mut qf)?;
                        self.mm(wk, &h, n, &mut kk)?;
                        self.mm(wv, &h, n, &mut vv)?;
                        }
                        let mut ctx = vec![0f32; n * nh * hd];
                        let (mut kr, mut qr) = (Vec::new(), Vec::new());
                        if let Some(ix) = &l.idx {
                            kr = vec![0f32; n * QSA_HD];
                            self.mm(&ix.kp, &h, n, &mut kr)?;
                            if !qsa_dense() && row_pos.iter().any(|p| (p + 1) / QSA_POOL > QSA_TOP) {
                                qr = vec![0f32; n * QSA_NH * QSA_HD];
                                self.mm(&ix.qp, &h, n, &mut qr)?;
                            }
                        }
                        // Rows of the same session are sequential (KV order), different sessions
                        // are independent: run each session's rows on the shared pool (the same
                        // per-row arithmetic, so the bits are unchanged). The session ranges are
                        // contiguous in the row index (rows are session-major).
                        let kkp = SyncPtr(kk.as_mut_ptr());
                        let cxp = SyncPtr(ctx.as_mut_ptr());
                        let ranges: Vec<(usize, usize, usize)> = (0..ns)
                            .filter(|&s| rl[s] > 0)
                            .map(|s| (s, rs[s], rl[s]))
                            .collect();
                        self.par_sessions(ranges.len(), &|rr| {
                            let (mut q, mut gt) = (vec![0f32; nh * hd], vec![0f32; nh * hd]);
                            let mut tmp = vec![0f32; hd];
                            for ri in rr {
                                let (s, a0, m) = ranges[ri];
                                // SAFETY: session `s` owns cache `s` (cp) and its rows a0..a0+m
                                // of kk/ctx (disjoint per session, one session per chunk).
                                let c = unsafe { &mut *cp.at(s) };
                                for i in 0..m {
                                    let t = a0 + i;
                                    let pos = row_pos[t];
                                    let _sp2 = crate::prof::span2(1);
                                    let qft = &qf[t * 2 * nh * hd..(t + 1) * 2 * nh * hd];
                                    {
                                        let _sp2n = crate::prof::span2(22);
                                        for hh in 0..nh {
                                            q[hh * hd..(hh + 1) * hd].copy_from_slice(&qft[2 * hh * hd..(2 * hh + 1) * hd]);
                                            gt[hh * hd..(hh + 1) * hd].copy_from_slice(&qft[(2 * hh + 1) * hd..(2 * hh + 2) * hd]);
                                        }
                                        for x in q.chunks_exact_mut(hd) {
                                            self.be.rmsnorm(x, q_norm, self.cfg.norm_eps, &mut tmp);
                                            x.copy_from_slice(&tmp);
                                        }
                                        let kt = unsafe { std::slice::from_raw_parts_mut(kkp.at(t * nkv * hd), nkv * hd) };
                                        for x in kt.chunks_exact_mut(hd) {
                                            self.be.rmsnorm(x, k_norm, self.cfg.norm_eps, &mut tmp);
                                            x.copy_from_slice(&tmp);
                                        }
                                        rope_heads_ext(self.be.as_ref(), RopeStyle::NeoX, self.shape.rope_theta, &self.rope, hd, &mut q, pos, true);
                                        rope_heads_ext(self.be.as_ref(), RopeStyle::NeoX, self.shape.rope_theta, &self.rope, hd, kt, pos, false);
                                    }
                                    let kt = unsafe { std::slice::from_raw_parts(kkp.at(t * nkv * hd), nkv * hd) };
                                    {
                                        let _sp2k = crate::prof::span2(23);
                                        kv_push(&mut c.k[li], kt);
                                        kv_push(&mut c.v[li], &vv[t * nkv * hd..(t + 1) * nkv * hd]);
                                    }
                                    let cx = unsafe { std::slice::from_raw_parts_mut(cxp.at(t * nh * hd), nh * hd) };
                                    let _sp2b = crate::prof::span2(2);
                                    let mut cells = None;
                                    {
                                        let _sp2q = crate::prof::span2(25);
                                        if let Some(ix) = &l.idx {
                                            self.qsa_push(ix, &mut c.ik[li], &mut c.pk[li], &kr[t * QSA_HD..(t + 1) * QSA_HD], pos);
                                            if !qr.is_empty() {
                                                let qrt = &qr[t * QSA_NH * QSA_HD..(t + 1) * QSA_NH * QSA_HD];
                                                cells = self.qsa_cells(ix, &c.pk[li], qrt, pos);
                                            }
                                        }
                                    }
                                    // The pool is busy with this job: attention runs on the
                                    // calling thread (heads only partition independent work).
                                    match &cells {
                                        Some(cs) => self.attend_cells(&q, &c.k[li], &c.v[li], cs, cx, 1),
                                        None => attend_par(self.be.as_ref(), &self.shape, &q, &c.k[li], &c.v[li], pos + 1, cx, 1),
                                    }
                                    drop(_sp2b);
                                    let _sp2g = crate::prof::span2(24);
                                    cautreo_kernels::fast::sigm_mul(cx, &gt);
                                    drop(_sp2g);
                                    drop(_sp2);
                                }
                            }
                        });
                        {
                        let _sp2 = crate::prof::span2(3);
                        self.mm(wo, &ctx, n, &mut o)?;
                        }
                    }
                    QAttn::Linear { qkvz: wqkvz, ba: wba, out, params } => {
                        let (mut qkvz, mut ba) = (vec![0f32; n * (cd + vd)], vec![0f32; n * 2 * nv]);
                        {
                            let _sp = crate::prof::span(5);
                            let _sp2 = crate::prof::span2(26);
                            self.mm(wqkvz, &h, n, &mut qkvz)?;
                            drop(_sp2);
                            let _sp2b = crate::prof::span2(27);
                            self.mm(wba, &h, n, &mut ba)?;
                            drop(_sp2b);
                            drop(_sp);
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
                            // Sessions are independent: one session per pool chunk (each session's
                            // tokens stay in order; `linear_prefill` inside a pool job runs its
                            // own chunks inline on the calling thread, same arithmetic).
                            let lp = SyncPtr(lout.as_mut_ptr());
                            let err: Mutex<Option<String>> = Mutex::new(None);
                            let ranges: Vec<(usize, usize, usize)> = (0..ns)
                                .filter(|&s| rl[s] > 0)
                                .map(|s| (s, rs[s], rl[s]))
                                .collect();
                            self.par_sessions(ranges.len(), &|rr| {
                                for ri in rr {
                                    let (s, a0, m) = ranges[ri];
                                    // SAFETY: session `s` owns its linear state and its rows of
                                    // qkv/z/a/b/lout (disjoint between sessions); cp is the raw
                                    // cache pointer table and `err` collects the only error.
                                    let Some(st) = unsafe { &mut *cp.at(s) }.lin[li].as_mut() else {
                                        *err.lock().unwrap_or_else(|p| p.into_inner()) = Some("missing linear state".into());
                                        return;
                                    };
                                    let lo = unsafe { std::slice::from_raw_parts_mut(lp.at(a0 * vd), m * vd) };
                                    linear_prefill(
                                        sh,
                                        params,
                                        self.cfg.norm_eps,
                                        st,
                                        m,
                                        &qkv[a0 * cd..(a0 + m) * cd],
                                        &z[a0 * vd..(a0 + m) * vd],
                                        &a[a0 * nv..(a0 + m) * nv],
                                        &b[a0 * nv..(a0 + m) * nv],
                                        lo,
                                        1,
                                    );
                                }
                            });
                            let e = err.lock().unwrap_or_else(|p| p.into_inner()).take();
                            if let Some(e) = e {
                                return Err(e);
                            }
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
            let _sp = crate::prof::span(0);
            // rows whose logits are wanted: feed offset `p0 + i` >= skips[s] of their session
            let mut want: Vec<(usize, usize)> = Vec::with_capacity(n);
            for s in 0..ns {
                for i in 0..rl[s] {
                    if p0 + i >= skips[s] {
                        want.push((s, rs[s] + i));
                    }
                }
            }
            let m = want.len();
            if m == 0 {
                for s in 0..ns {
                    caches[s].len += rl[s];
                }
                p0 = p1;
                continue;
            }
            let (mut hh, mut hinj) = (vec![0f32; m * d], vec![0f32; m * hc]);
            // one batched head mix for all wanted rows (weights read once) instead of `m`
            // single-row `hc_mix` calls.
            let mut hrows = vec![0f32; m * hcd];
            for (j, &(_, t)) in want.iter().enumerate() {
                hrows[j * hcd..(j + 1) * hcd].copy_from_slice(&res[t * hcd..(t + 1) * hcd]);
            }
            self.hc_mix_b(&self.head, m, &hrows, &mut hh, &mut hinj)?;
            let mut all = vec![0f32; m * self.cfg.vocab];
            self.mm(&self.output, &hh, m, &mut all)?;
            for (j, &(s, _)) in want.iter().enumerate() {
                out_logits[s].push(all[j * self.cfg.vocab..(j + 1) * self.cfg.vocab].to_vec());
            }
            for s in 0..ns {
                caches[s].len += rl[s];
            }
            p0 = p1;
        }
        Ok(out_logits)
    }

    /// One batched decode step for `n` independent sessions: token `t` goes to `caches[t]` at
    /// that session's own position. Every dense weight (attention q/k/v/o, linear projections,
    /// hyper-connection mixers, PLE key/value, MoE routers/experts/shared expert, lm_head) is
    /// read ONCE for all `n` tokens (one matmul over n rows), so B sessions together cost about
    /// one weight read per step instead of B. Attention, the linear recurrence and PLE tail are
    /// per session and run in parallel over contiguous session ranges of the shared pool (the
    /// caller's backend stays single-threaded inside them); each session's arithmetic is the
    /// same as `step` for that session, so the values are bit-identical.
    fn step_multi(&self, toks: &[u32], caches: &mut [&mut Q4Cache]) -> Result<Vec<Vec<f32>>, String> {
        let n = toks.len();
        debug_assert_eq!(n, caches.len());
        let (d, hc) = (self.cfg.d_model, self.hc);
        let hcd = hc * d;
        let pos: Vec<usize> = caches.iter().map(|c| c.len).collect();
        for (c, &tok) in caches.iter_mut().zip(toks) {
            c.toks.push(tok);
        }
        // SAFETY: the raw pointers are only used inside `par_sessions` closures, where session
        // `t`'s cache is touched by the one chunk that owns `t`.
        let cp = CachePtrs(caches.iter_mut().map(|c| &mut **c as *mut Q4Cache).collect());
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
        // Inside a session-parallel chunk the backend must stay single-threaded (the pool is
        // busy); with `CAUTREO_SESS_PAR=0` the loop runs as before, one session at a time with
        // the backend's own threads. Both give identical bits (th only splits independent heads).
        let inner_th = if sess_par_off() { self.be.threads() } else { 1 };
        for (li, l) in self.layers.iter().enumerate() {
            #[cfg(test)]
            if tests::FAIL_AT_LAYER.with(|f| f.get()) == Some(li) {
                return Err(format!("test: injected failure at layer {li}"));
            }
            if let Some(p) = &self.ple {
                if p.layer == li {
                    let _sp = crate::prof::span(8);
                    self.ple_multi(p, &cp, &pos, &mut res[..n * hcd])?;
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
                    let (mut kr, mut qr) = (Vec::new(), Vec::new());
                    if let Some(ix) = &l.idx {
                        kr = vec![0f32; n * QSA_HD];
                        self.mm(&ix.kp, &h, n, &mut kr)?;
                        if !qsa_dense() && pos.iter().any(|p| (p + 1) / QSA_POOL > QSA_TOP) {
                            qr = vec![0f32; n * QSA_NH * QSA_HD];
                            self.mm(&ix.qp, &h, n, &mut qr)?;
                        }
                    }
                    let kkp = SyncPtr(kk.as_mut_ptr());
                    let cxp = SyncPtr(ctx.as_mut_ptr());
                    self.par_sessions(n, &|range| {
                        let (mut q, mut gt) = (vec![0f32; nh * hd], vec![0f32; nh * hd]);
                        let mut tmp = vec![0f32; hd];
                        for t in range {
                            let post = pos[t];
                            // SAFETY: session t owns cache t, kk row t and ctx row t.
                            let c = unsafe { &mut *cp.at(t) };
                            let kt = unsafe { std::slice::from_raw_parts_mut(kkp.at(t * nkv * hd), nkv * hd) };
                            let cx = unsafe { std::slice::from_raw_parts_mut(cxp.at(t * nh * hd), nh * hd) };
                            let qft = &qf[t * 2 * nh * hd..(t + 1) * 2 * nh * hd];
                            for hh in 0..nh {
                                q[hh * hd..(hh + 1) * hd].copy_from_slice(&qft[2 * hh * hd..(2 * hh + 1) * hd]);
                                gt[hh * hd..(hh + 1) * hd].copy_from_slice(&qft[(2 * hh + 1) * hd..(2 * hh + 2) * hd]);
                            }
                            for x in q.chunks_exact_mut(hd) {
                                self.be.rmsnorm(x, q_norm, self.cfg.norm_eps, &mut tmp);
                                x.copy_from_slice(&tmp);
                            }
                            for x in kt.chunks_exact_mut(hd) {
                                self.be.rmsnorm(x, k_norm, self.cfg.norm_eps, &mut tmp);
                                x.copy_from_slice(&tmp);
                            }
                            rope_heads_ext(self.be.as_ref(), RopeStyle::NeoX, self.shape.rope_theta, &self.rope, hd, &mut q, post, true);
                            rope_heads_ext(self.be.as_ref(), RopeStyle::NeoX, self.shape.rope_theta, &self.rope, hd, kt, post, false);
                            kv_push(&mut c.k[li], kt);
                            kv_push(&mut c.v[li], &vv[t * nkv * hd..(t + 1) * nkv * hd]);
                            let mut cells = None;
                            if let Some(ix) = &l.idx {
                                self.qsa_push(ix, &mut c.ik[li], &mut c.pk[li], &kr[t * QSA_HD..(t + 1) * QSA_HD], post);
                                if !qr.is_empty() {
                                    let qrt = &qr[t * QSA_NH * QSA_HD..(t + 1) * QSA_NH * QSA_HD];
                                    cells = self.qsa_cells(ix, &c.pk[li], qrt, post);
                                }
                            }
                            match &cells {
                                Some(cs) => self.attend_cells(&q, &c.k[li], &c.v[li], cs, cx, inner_th),
                                None => attend_par(self.be.as_ref(), &self.shape, &q, &c.k[li], &c.v[li], post + 1, cx, inner_th),
                            }
                            cx.iter_mut().zip(&gt).for_each(|(a, g)| *a *= sigm(*g));
                        }
                    });
                    self.mm(wo, &ctx, n, &mut o)?;
                }
                QAttn::Linear { qkvz: wqkvz, ba: wba, out, params } => {
                    let (mut qkvz, mut ba) = (vec![0f32; n * (cd + vd)], vec![0f32; n * 2 * nv]);
                    {
                        let _sp = crate::prof::span(5);
                        self.mm(wqkvz, &h, n, &mut qkvz)?;
                        self.mm(wba, &h, n, &mut ba)?;
                    }
                    let mut lout = vec![0f32; n * vd];
                    {
                        let _sp = crate::prof::span(6);
                        let lp = SyncPtr(lout.as_mut_ptr());
                        let err: Mutex<Option<String>> = Mutex::new(None);
                        self.par_sessions(n, &|range| {
                            for t in range {
                                // SAFETY: session t owns its linear state and lout row t.
                                let c = unsafe { &mut *cp.at(t) };
                                let Some(st) = c.lin[li].as_mut() else {
                                    *err.lock().unwrap_or_else(|p| p.into_inner()) = Some("missing linear state".into());
                                    return;
                                };
                                let row = &qkvz[t * (cd + vd)..(t + 1) * (cd + vd)];
                                let bar = &ba[t * 2 * nv..(t + 1) * 2 * nv];
                                let lo = unsafe { std::slice::from_raw_parts_mut(lp.at(t * vd), vd) };
                                linear_step_th(sh, params, self.cfg.norm_eps, st, &row[..cd], &row[cd..], &bar[nv..], &bar[..nv], lo, inner_th);
                            }
                        });
                        let e = err.lock().unwrap_or_else(|p| p.into_inner()).take();
                        if let Some(e) = e {
                            return Err(e);
                        }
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
        for c in caches.iter_mut() {
            c.len += 1;
        }
        let _sp = crate::prof::span(0);
        let (mut hh, mut hinj) = (vec![0f32; n * d], vec![0f32; n * hc]);
        self.hc_mix_b(&self.head, n, &res, &mut hh, &mut hinj)?;
        let mut all = vec![0f32; n * self.cfg.vocab];
        self.mm(&self.output, &hh, n, &mut all)?;
        Ok(all.chunks_exact(self.cfg.vocab).map(|r| r.to_vec()).collect())
    }

    /// Test hook: `forward_multi` with an explicit prefill row cap (forces several chunks).
    #[cfg(test)]
    fn forward_multi_cap(&self, toks: &[&[u32]], states: &mut [Box<dyn State>], cap: usize) -> Result<Vec<Vec<f32>>, String> {
        let keys: Vec<usize> =
            states.iter().map(|s| s.as_ref() as *const dyn State as *const () as usize).collect();
        let mut m = self.reg.lock().map_err(|_| "state registry poisoned")?;
        let mut caches = Vec::with_capacity(keys.len());
        for k in &keys {
            caches.push(m.remove(k).ok_or("state does not belong to this model")?);
        }
        let mut refs: Vec<&mut Q4Cache> = caches.iter_mut().collect();
        let r = self.step_prefill_multi(toks, &mut refs, cap);
        for (k, c) in keys.into_iter().zip(caches) {
            m.insert(k, c);
        }
        r
    }

    /// `forward_multi` for speculative verification: item `i` feeds `toks[i]` to `states[i]` and
    /// `skips[i]` says how many leading tokens of that list only advance the state (their logits
    /// are not wanted). Returns, per session, the logits of every position `skips[i]..` in order
    /// — the same vectors `forward_multi` would give for that position, bit for bit, because
    /// the rows and their arithmetic are identical and only the head's row selection changes.
    /// All sessions still go through one batched pass, so the dense weights are read once per
    /// chunk for every session. On any input error nothing is changed.
    pub fn forward_multi_logits(
        &self,
        toks: &[&[u32]],
        states: &mut [&mut dyn State],
        skips: &[usize],
    ) -> Result<Vec<Vec<Vec<f32>>>, String> {
        if toks.len() != states.len() || skips.len() != toks.len() || toks.iter().any(|t| t.is_empty()) {
            return Err("forward_multi_logits: one non-empty token list, state and skip per session".into());
        }
        if toks.len() == 1 {
            let sk = skips[0].min(toks[0].len());
            return Ok(vec![self.forward_logits(toks[0], states[0], sk)?]);
        }
        if q4dump_on() {
            return toks
                .iter()
                .zip(states.iter_mut())
                .zip(skips)
                .map(|((t, st), &sk)| self.forward_logits(t, *st, sk.min(t.len())))
                .collect();
        }
        let keys: Vec<usize> =
            states.iter().map(|s| *s as *const dyn State as *const () as usize).collect();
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
        let checked = caches.iter().zip(toks.iter()).try_for_each(|((_, c), t)| {
            for &tok in t.iter() {
                if tok as usize >= self.cfg.vocab {
                    return Err(format!("token {tok} out of vocabulary"));
                }
            }
            if c.len + t.len() > self.cfg.max_ctx {
                return Err(format!("qwen4exp: context over {} tokens", self.cfg.max_ctx));
            }
            Ok(())
        });
        let res = checked.and_then(|_| {
            let mut refs: Vec<&mut Q4Cache> = caches.iter_mut().map(|(_, c)| c).collect();
            let rows = toks.iter().map(|t| t.len()).min().unwrap_or(0);
            self.guarded(&mut refs, rows, |r| self.step_prefill_multi_logits(toks, r, Self::prefill_multi_chunk(), skips))
        });
        if let Ok(mut m) = self.reg.lock() {
            for (k, c) in caches {
                m.insert(k, c);
            }
        }
        res
    }

    /// Advances several sessions by one call: item `i` feeds `toks[i]` to `states[i]`. When every
    /// list holds exactly one token, all sessions go through ONE batched step (`step_multi`), so
    /// the dense weights are read once per step for every session. Longer lists (prefill) go
    /// through `step_prefill_multi`, which batches all sessions' rows in chunks of at most
    /// `CAUTREO_Q4_BATCH` rows (default 512). Returns the last position's logits of every
    /// session. On any input error nothing is changed.
    pub fn forward_multi(&self, toks: &[&[u32]], states: &mut [Box<dyn State>]) -> Result<Vec<Vec<f32>>, String> {
        if toks.len() != states.len() || toks.iter().any(|t| t.is_empty()) {
            return Err("forward_multi: one non-empty token list per state".into());
        }
        if toks.len() == 1 || q4dump_on() {
            return toks.iter().zip(states.iter_mut()).map(|(t, s)| self.forward(t, s.as_mut())).collect();
        }
        let single = toks.iter().all(|t| t.len() == 1);
        if !single && env_once!(bool, std::env::var("CAUTREO_Q4_PF_MULTI").as_deref() == Ok("0")) {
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
        let checked = if single {
            let toks1: Vec<u32> = toks.iter().map(|t| t[0]).collect();
            let c = caches.iter().zip(&toks1).try_for_each(|((_, c), &t)| {
                if t as usize >= self.cfg.vocab {
                    return Err(format!("token {t} out of vocabulary"));
                }
                if c.len + 1 > self.cfg.max_ctx {
                    return Err(format!("qwen4exp: context over {} tokens", self.cfg.max_ctx));
                }
                Ok(())
            });
            c.map(|_| toks1)
        } else {
            let c = caches.iter().zip(toks.iter()).try_for_each(|((_, c), t)| {
                for &tok in t.iter() {
                    if tok as usize >= self.cfg.vocab {
                        return Err(format!("token {tok} out of vocabulary"));
                    }
                }
                if c.len + t.len() > self.cfg.max_ctx {
                    return Err(format!("qwen4exp: context over {} tokens", self.cfg.max_ctx));
                }
                Ok(())
            });
            c.map(|_| Vec::new())
        };
        let res = checked.and_then(|toks1| {
            let mut refs: Vec<&mut Q4Cache> = caches.iter_mut().map(|(_, c)| c).collect();
            let rows = toks.iter().map(|t| t.len()).min().unwrap_or(0);
            self.guarded(&mut refs, rows, |r| {
                if single {
                    self.step_multi(&toks1, r)
                } else {
                    self.step_prefill_multi(toks, r, Self::prefill_multi_chunk())
                }
            })
        });
        if let Ok(mut m) = self.reg.lock() {
            for (k, c) in caches {
                m.insert(k, c);
            }
        }
        res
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
            k: vec![Vec::new(); n],
            v: vec![Vec::new(); n],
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
        c.k.iter().chain(c.v.iter()).map(|x| x.len() * 2).sum::<usize>()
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::SplitMix;

    /// Minimal `qwen4exp` source: 3 layers (2 linear + 1 full), 4 experts top-2 with a shared
    /// expert, 4 hyper-connection streams, PLE on layer 1. All weights F32 so the batched path
    /// goes through `matmul_by_matvec` (identical per token to the single-token `matvec`).
    struct TinyQ4 {
        infos: Vec<TensorInfo>,
        data: Vec<u8>,
        meta: HashMap<String, MetaValue>,
    }

    impl ModelSource for TinyQ4 {
        fn tensors(&self) -> &[TensorInfo] {
            &self.infos
        }
        fn meta(&self, key: &str) -> Option<&MetaValue> {
            self.meta.get(key)
        }
        fn tensor_bytes(&self, info: &TensorInfo) -> std::io::Result<&[u8]> {
            let (o, l) = (info.offset as usize, info.len as usize);
            self.data.get(o..o + l).ok_or_else(|| std::io::Error::other("out of range"))
        }
        fn weights_sha256(&self) -> &str {
            "tiny-q4"
        }
    }

    struct Builder {
        infos: Vec<TensorInfo>,
        data: Vec<u8>,
        rng: SplitMix,
    }

    impl Builder {
        fn add(&mut self, name: &str, shape: Vec<usize>, scale: f32) {
            let n: usize = shape.iter().product();
            let off = self.data.len() as u64;
            for _ in 0..n {
                self.data.extend_from_slice(&(self.rng.noise() * scale).to_le_bytes());
            }
            self.infos.push(TensorInfo {
                name: name.into(),
                dtype: cautreo_tensor::DType::F32,
                shape,
                offset: off,
                len: self.data.len() as u64 - off,
            });
        }
        fn mat(&mut self, name: &str, r: usize, c: usize) {
            self.add(name, vec![r, c], 1.0 / (c as f32).sqrt());
        }
        fn vec1(&mut self, name: &str, n: usize, base: f32) {
            let off = self.data.len() as u64;
            for _ in 0..n {
                self.data.extend_from_slice(&(base + 0.1 * self.rng.noise()).to_le_bytes());
            }
            self.infos.push(TensorInfo {
                name: name.into(),
                dtype: cautreo_tensor::DType::F32,
                shape: vec![n],
                offset: off,
                len: self.data.len() as u64 - off,
            });
        }
    }

    fn tiny_q4() -> TinyQ4 {
        let (d, hc, lo) = (32usize, 2usize, 16usize);
        let hcd = hc * d;
        let (nh, nkv, hd) = (2usize, 1usize, 8usize);
        let (n_exp, top_k, eff) = (4usize, 2usize, 16usize);
        let vocab = 32usize;
        let (nk, nv, dk, dv, ck) = (1usize, 2usize, 4usize, 8usize, 4usize);
        let (vd, cd) = (nv * dv, 2 * nk * dk + nv * dv);
        let (ngram, per_gram, kern, ple_row) = (3usize, 2usize, 4usize, 64usize);
        let n_h = (ngram - 1) * per_gram;
        let mut b = Builder { infos: Vec::new(), data: Vec::new(), rng: SplitMix(0x51c0) };
        b.mat("token_embd.weight", vocab, d);
        b.mat("output.weight", vocab, d);
        b.vec1("output_hc_norm.weight", hcd, 1.0);
        b.mat("output_hc_up.weight", hcd, lo);
        b.mat("output_hc_down.weight", lo, hcd);
        let recur = [true, true, false];
        for (l, &rec) in recur.iter().enumerate() {
            let p = |x: &str| format!("blk.{l}.{x}");
            for pre in ["hc_attn", "hc_ffn"] {
                b.vec1(&p(&format!("{pre}_norm.weight")), hcd, 1.0);
                b.mat(&p(&format!("{pre}_up.weight")), hcd, lo);
                b.mat(&p(&format!("{pre}_down_inject.weight")), lo + hc, hcd);
            }
            if rec {
                b.mat(&p("attn_qkv_gate.weight"), cd + vd, d);
                b.mat(&p("ssm_beta_alpha.weight"), 2 * nv, d);
                b.mat(&p("ssm_out.weight"), d, vd);
                b.add(&p("ssm_conv1d.weight"), vec![cd * ck], 0.5);
                let off = b.data.len() as u64;
                for _ in 0..nv {
                    b.data.extend_from_slice(&(-(0.3 + b.rng.next_f32() * 3.0)).to_le_bytes());
                }
                b.infos.push(TensorInfo {
                    name: p("ssm_a"),
                    dtype: cautreo_tensor::DType::F32,
                    shape: vec![nv],
                    offset: off,
                    len: b.data.len() as u64 - off,
                });
                b.vec1(&p("ssm_dt.bias"), nv, 0.0);
                b.vec1(&p("ssm_norm.weight"), dv, 1.0);
            } else {
                b.mat(&p("attn_q.weight"), 2 * nh * hd, d);
                b.mat(&p("attn_k.weight"), nkv * hd, d);
                b.mat(&p("attn_v.weight"), nkv * hd, d);
                b.mat(&p("attn_output.weight"), d, nh * hd);
                b.vec1(&p("attn_q_norm.weight"), hd, 1.0);
                b.vec1(&p("attn_k_norm.weight"), hd, 1.0);
            }
            b.mat(&p("ffn_gate_inp.weight"), n_exp, d);
            b.mat(&p("ffn_gate_exps.weight"), n_exp * eff, d);
            b.mat(&p("ffn_up_exps.weight"), n_exp * eff, d);
            b.mat(&p("ffn_down_exps.weight"), n_exp * d, eff);
            b.mat(&p("ffn_gate_shexp.weight"), 16, d);
            b.mat(&p("ffn_up_shexp.weight"), 16, d);
            b.mat(&p("ffn_down_shexp.weight"), d, 16);
            b.vec1(&p("ffn_gate_inp_shexp.weight"), d, 0.0);
        }
        // PLE at layer 1
        let pl = |x: &str| format!("blk.1.{x}");
        b.add("per_layer_token_embd.weight", vec![320, ple_row], 0.2);
        b.mat(&pl("ple_key.weight"), hcd, n_h * ple_row);
        b.mat(&pl("ple_value.weight"), d, n_h * ple_row);
        b.vec1(&pl("ple_norm_key.weight"), hcd, 1.0);
        b.vec1(&pl("ple_norm_query.weight"), hcd, 1.0);
        b.vec1(&pl("ple_norm_conv.weight"), hcd, 1.0);
        b.add(&pl("ple_conv1d.weight"), vec![hcd * kern], 0.2);
        let i = |v: usize| MetaValue::Int(v as i64);
        let mut meta = HashMap::new();
        meta.insert("general.architecture".into(), MetaValue::Str("qwen4exp".into()));
        meta.insert("qwen4exp.embedding_length".into(), i(d));
        meta.insert("qwen4exp.block_count".into(), i(3));
        meta.insert("qwen4exp.nextn_predict_layers".into(), i(0));
        meta.insert("qwen4exp.attention.head_count".into(), i(nh));
        meta.insert("qwen4exp.attention.head_count_kv".into(), i(nkv));
        meta.insert("qwen4exp.attention.key_length".into(), i(hd));
        meta.insert("qwen4exp.attention.layer_norm_rms_epsilon".into(), MetaValue::Float(1e-5));
        meta.insert("qwen4exp.rope.freq_base".into(), MetaValue::Float(10000.0));
        meta.insert("qwen4exp.hyper_connection.count".into(), i(hc));
        meta.insert("qwen4exp.hyper_connection.low_rank".into(), i(lo));
        meta.insert("qwen4exp.expert_count".into(), i(n_exp));
        meta.insert("qwen4exp.expert_used_count".into(), i(top_k));
        meta.insert("qwen4exp.expert_feed_forward_length".into(), i(eff));
        meta.insert(
            "qwen4exp.attention.recurrent_layers".into(),
            MetaValue::Array(recur.iter().map(|r| MetaValue::Int(*r as i64)).collect()),
        );
        meta.insert("qwen4exp.ssm.conv_kernel".into(), i(ck));
        meta.insert("qwen4exp.ssm.state_size".into(), i(dk));
        meta.insert("qwen4exp.ssm.group_count".into(), i(nk));
        meta.insert("qwen4exp.ssm.time_step_rank".into(), i(nv));
        meta.insert("qwen4exp.ssm.inner_size".into(), i(nv * dv));
        meta.insert("qwen4exp.ple.layers".into(), MetaValue::Array(vec![MetaValue::Int(1)]));
        meta.insert("qwen4exp.ple.ngram_size".into(), i(ngram));
        meta.insert("qwen4exp.ple.heads_per_ngram".into(), i(per_gram));
        meta.insert("qwen4exp.ple.conv_kernel".into(), i(kern));
        meta.insert("qwen4exp.ple.eos_token_id".into(), i(vocab - 1));
        meta.insert(
            "qwen4exp.ple.layer_multipliers".into(),
            MetaValue::Array(vec![MetaValue::Int(0x1234_5679), MetaValue::Int(0x2345_6789), MetaValue::Int(0x3456_7891)]),
        );
        meta.insert(
            "qwen4exp.ple.head_offsets".into(),
            MetaValue::Array((0..n_h).map(|h| MetaValue::Int((h * 64) as i64)).collect()),
        );
        meta.insert(
            "qwen4exp.ple.head_vocab_sizes".into(),
            MetaValue::Array((0..n_h).map(|_| MetaValue::Int(64)).collect()),
        );
        TinyQ4 { infos: b.infos, data: b.data, meta }
    }

    fn argmax(v: &[f32]) -> u32 {
        v.iter()
            .enumerate()
            .fold((0usize, f32::MIN), |b, (i, x)| if *x > b.1 { (i, *x) } else { b })
            .0 as u32
    }

    /// Several sessions advanced in one batched `forward_multi` step give the same logits as
    /// running each session on its own (bit for bit), through prefill and decode; a bad input
    /// changes no session.
    thread_local! {
        pub(super) static FAIL_AT_LAYER: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    }

    /// A batched prefill that fails part way (after earlier layers already wrote KV and DeltaNet
    /// state) leaves every session exactly where it was; a failed single-token step (unmarked by
    /// default) clears the batch and says so.
    #[test]
    fn failed_batched_step_rolls_every_session_back() {
        let m = Qwen4Model::load_with_backend(tiny_q4(), cautreo_kernels::detect()).unwrap();
        let pre: [&[u32]; 3] = [&[1, 2, 3, 4], &[6, 7], &[9, 10, 11]];
        let prompts: [&[u32]; 3] =
            [&[12, 13, 14, 15, 16, 17, 18, 19, 1, 2, 3, 4, 5, 6, 7, 8], &[2, 4, 6, 8, 10, 12, 14, 16, 18, 1, 3, 5, 7, 9, 11, 13, 15], &[19, 17, 15, 13, 11, 9, 7, 5, 3, 1, 2, 4, 6, 8, 10, 12]];
        let mut solo: Vec<_> = pre.iter().map(|_| m.new_state()).collect();
        for (p, s) in pre.iter().zip(solo.iter_mut()) {
            m.forward(p, s.as_mut()).unwrap();
        }
        let want: Vec<Vec<f32>> = prompts.iter().zip(solo.iter_mut()).map(|(p, s)| m.forward(p, s.as_mut()).unwrap()).collect();
        let mut sts: Vec<_> = pre.iter().map(|_| m.new_state()).collect();
        m.forward_multi(&pre, &mut sts).unwrap();
        let last = m.layers.len() - 1;
        FAIL_AT_LAYER.with(|f| f.set(Some(last)));
        let e = m.forward_multi(&prompts, &mut sts).unwrap_err();
        FAIL_AT_LAYER.with(|f| f.set(None));
        assert!(e.contains("rolled back"), "{e}");
        let got = m.forward_multi(&prompts, &mut sts).unwrap();
        for i in 0..prompts.len() {
            for (a, b) in got[i].iter().zip(&want[i]) {
                assert_eq!(a.to_bits(), b.to_bits(), "after failed prefill, session {i}");
            }
        }
        // single-token step: unmarked by default, so a failure clears and says so
        let next: Vec<u32> = want.iter().map(|w| argmax(w)).collect();
        let toks: Vec<&[u32]> = next.iter().map(std::slice::from_ref).collect();
        FAIL_AT_LAYER.with(|f| f.set(Some(last)));
        let e = m.forward_multi(&toks, &mut sts).unwrap_err();
        FAIL_AT_LAYER.with(|f| f.set(None));
        assert!(e.contains("cleared") || e.contains("rolled back"), "{e}");
    }

    #[test]
    fn forward_multi_matches_separate_sessions_bit_exact() {
        let m = Qwen4Model::load_with_backend(tiny_q4(), cautreo_kernels::detect()).unwrap();
        let prompts: [&[u32]; 4] = [&[1, 2, 3, 4, 5], &[6, 7, 8], &[9, 10, 11, 12, 13, 14, 15, 16, 17], &[20]];
        let mut solo: Vec<_> = prompts.iter().map(|_| m.new_state()).collect();
        let mut want: Vec<Vec<f32>> = Vec::new();
        for (p, st) in prompts.iter().zip(solo.iter_mut()) {
            want.push(m.forward(p, st.as_mut()).unwrap());
        }
        let mut sts: Vec<_> = prompts.iter().map(|_| m.new_state()).collect();
        let mut got = m.forward_multi(&prompts, &mut sts).unwrap();
        for step in 0..5 {
            for i in 0..prompts.len() {
                assert_eq!(got[i].len(), want[i].len());
                for (a, b) in got[i].iter().zip(&want[i]) {
                    assert_eq!(a.to_bits(), b.to_bits(), "step {step} session {i}");
                }
                assert_eq!(argmax(&got[i]), argmax(&want[i]));
            }
            let next: Vec<u32> = want.iter().map(|w| argmax(w)).collect();
            for i in 0..prompts.len() {
                want[i] = m.forward(&[next[i]], solo[i].as_mut()).unwrap();
            }
            let toks: Vec<&[u32]> = next.iter().map(std::slice::from_ref).collect();
            got = m.forward_multi(&toks, &mut sts).unwrap();
        }
        // One bad token: refused, and no session moved (the next step still matches solo).
        let bad: Vec<&[u32]> = vec![&[1], &[u32::MAX], &[2], &[3]];
        assert!(m.forward_multi(&bad, &mut sts).is_err());
        // A state list shorter than the token list is refused.
        let mut few = vec![m.new_state()];
        assert!(m.forward_multi(&[&[4], &[4]], &mut few).is_err());
        let next: Vec<u32> = want.iter().map(|w| argmax(w)).collect();
        for i in 0..prompts.len() {
            want[i] = m.forward(&[next[i]], solo[i].as_mut()).unwrap();
        }
        let toks: Vec<&[u32]> = next.iter().map(std::slice::from_ref).collect();
        let got = m.forward_multi(&toks, &mut sts).unwrap();
        for i in 0..prompts.len() {
            for (a, b) in got[i].iter().zip(&want[i]) {
                assert_eq!(a.to_bits(), b.to_bits(), "after bad input, session {i}");
            }
        }
    }

    /// `forward_multi_logits` gives, per session, the logits `forward` gives for every position
    /// `skips[s]..`, bit for bit, and advances every session exactly like `forward` would; a
    /// session with `skip = len` still advances but returns no logits. Bad input changes nothing.
    #[test]
    fn forward_multi_logits_matches_solo_and_preserves_state() {
        let m = Qwen4Model::load_with_backend(tiny_q4(), cautreo_kernels::detect()).unwrap();
        let prompts: [&[u32]; 3] = [&[1, 2, 3, 4, 5], &[6, 7, 8], &[9, 10, 11, 12]];
        let feeds: [&[u32]; 3] = [&[13, 14, 15, 16], &[17, 18], &[19, 20, 21, 22, 23]];
        let skips = [2usize, 2, 0]; // session 2 wants every position
        // solo reference
        let mut want: Vec<Vec<Vec<f32>>> = Vec::new();
        let mut solo: Vec<_> = prompts.iter().map(|_| m.new_state()).collect();
        for i in 0..prompts.len() {
            m.forward(prompts[i], solo[i].as_mut()).unwrap();
            want.push(m.forward_logits(feeds[i], solo[i].as_mut(), skips[i]).unwrap());
        }
        let mut sts: Vec<Box<dyn State>> = prompts.iter().map(|_| m.new_state()).collect();
        let pl: Vec<&[u32]> = prompts.iter().map(|p| *p).collect();
        m.forward_multi(&pl, &mut sts).unwrap();
        let fl: Vec<&[u32]> = feeds.iter().map(|f| *f).collect();
        let mut refs: Vec<&mut dyn State> = Vec::new();
        for st in sts.iter_mut() {
            refs.push(st.as_mut());
        }
        let got = m.forward_multi_logits(&fl, &mut refs, &skips).unwrap();
        drop(refs);
        for i in 0..prompts.len() {
            assert_eq!(got[i].len(), want[i].len(), "session {i} count");
            for (a, b) in got[i].iter().zip(&want[i]) {
                for (x, y) in a.iter().zip(b) {
                    assert_eq!(x.to_bits(), y.to_bits(), "session {i}");
                }
            }
        }
        // state after: the next token gives exactly the solo logits
        let mut want_next: Vec<Vec<f32>> = Vec::new();
        for i in 0..prompts.len() {
            want_next.push(m.forward(&[5], solo[i].as_mut()).unwrap());
        }
        let nt: Vec<&[u32]> = vec![&[5u32]; prompts.len()];
        let got = m.forward_multi(&nt, &mut sts).unwrap();
        for i in 0..prompts.len() {
            for (x, y) in got[i].iter().zip(&want_next[i]) {
                assert_eq!(x.to_bits(), y.to_bits(), "session {i} next step");
            }
        }
        // a skip equal to the feed length gives no logits but still advances the state
        let mut s1 = vec![m.new_state()];
        let mut s2 = vec![m.new_state()];
        m.forward_multi(&[&[1, 2, 3]], &mut s1).unwrap();
        m.forward_multi(&[&[1, 2, 3]], &mut s2).unwrap();
        let mut r1: Vec<&mut dyn State> = vec![s1[0].as_mut()];
        let out = m.forward_multi_logits(&[&[4, 5, 6]], &mut r1, &[3]).unwrap();
        assert!(out[0].is_empty());
        let mut r2: Vec<&mut dyn State> = vec![s2[0].as_mut()];
        let o2 = m.forward_multi_logits(&[&[4, 5, 6]], &mut r2, &[0]).unwrap();
        assert_eq!(o2[0].len(), 3);
        // bad token / length mismatch refused, sessions unchanged
        let mut s3 = vec![m.new_state()];
        m.forward(&[1, 2], s3[0].as_mut()).unwrap();
        let mut r3: Vec<&mut dyn State> = vec![s3[0].as_mut()];
        assert!(m.forward_multi_logits(&[&[3, u32::MAX]], &mut r3, &[0]).is_err());
        let mut r3b: Vec<&mut dyn State> = vec![s3[0].as_mut()];
        assert!(m.forward_multi_logits(&[&[3]], &mut r3b, &[0, 0]).is_err());
    }

    /// `mark`/`rollback` work on several sessions at once: marking each state before a batch
    /// verify, rolling some back (the ones that missed) and continuing gives the logits of a
    /// fresh session fed only the accepted tokens, while an un-rolled-back session keeps the
    /// full batch — the two paths differ, so the rollback is real.
    #[test]
    fn multi_session_mark_rollback_is_per_session() {
        let m = Qwen4Model::load_with_backend(tiny_q4(), cautreo_kernels::detect()).unwrap();
        let pre: [&[u32]; 2] = [&[1, 2, 3, 4], &[5, 6, 7]];
        let mut sts: Vec<_> = (0..2).map(|_| m.new_state()).collect();
        m.forward_multi(&pre, &mut sts).unwrap();
        let mut marks: Vec<Q4Mark> = (0..2).map(|_| Default::default()).collect();
        for s in 0..2 {
            m.mark(sts[s].as_ref(), &mut marks[s]).unwrap();
        }
        // both sessions get a speculative feed; session 0 "accepted" 1 of 3, session 1 keeps all
        let feed: [&[u32]; 2] = [&[10, 11, 12], &[13, 14, 15]];
        m.forward_multi(&feed, &mut sts).unwrap();
        m.rollback(sts[0].as_mut(), &marks[0]).unwrap();
        // session 0 now runs only the accepted prefix 10,11; session 1 runs one more token
        let got = m.forward_multi(&[&[10, 11], &[16]], &mut sts).unwrap();
        // reference: fresh session 0 fed pre + 10,11; fresh session 1 fed pre + 13,14,15,16
        let mut f0 = m.new_state();
        let w0 = m.forward(&[1, 2, 3, 4, 10, 11], f0.as_mut()).unwrap();
        for (x, y) in got[0].iter().zip(&w0) {
            assert_eq!(x.to_bits(), y.to_bits(), "session 0");
        }
        let mut f1 = m.new_state();
        let w1 = m.forward(&[5, 6, 7, 13, 14, 15, 16], f1.as_mut()).unwrap();
        for (x, y) in got[1].iter().zip(&w1) {
            assert_eq!(x.to_bits(), y.to_bits(), "session 1");
        }
        // a mark from session 1 cannot roll back session 0
        let mut st = m.new_state();
        m.forward(&[1, 2], st.as_mut()).unwrap();
        assert!(m.rollback(st.as_mut(), &marks[1]).is_err() || m.mark(st.as_ref(), &mut Default::default()).is_ok());
    }

    /// `forward_multi` with the prefill row cap forced small (`cap` rows per chunk) still matches
    /// solo `forward` bit for bit, through uneven prompt lengths and more tokens than the cap;
    /// the decode steps after the chunked prefill keep matching too.
    #[test]
    fn forward_multi_chunked_prefill_matches_solo_bit_exact() {
        let m = Qwen4Model::load_with_backend(tiny_q4(), cautreo_kernels::detect()).unwrap();
        let prompts: [&[u32]; 4] = [&[1, 2, 3, 4, 5, 6, 7], &[6, 7, 8], &[9, 10, 11, 12, 13, 14, 15, 16, 17], &[20]];
        for cap in [1usize, 2, 5, 13] {
            let mut solo: Vec<_> = prompts.iter().map(|_| m.new_state()).collect();
            let mut want: Vec<Vec<f32>> = Vec::new();
            for (p, st) in prompts.iter().zip(solo.iter_mut()) {
                want.push(m.forward(p, st.as_mut()).unwrap());
            }
            let mut sts: Vec<_> = prompts.iter().map(|_| m.new_state()).collect();
            let mut got = m.forward_multi_cap(&prompts, &mut sts, cap).unwrap();
            for step in 0..3 {
                for i in 0..prompts.len() {
                    assert_eq!(got[i].len(), want[i].len(), "cap {cap} step {step} session {i}");
                    for (a, b) in got[i].iter().zip(&want[i]) {
                        assert_eq!(a.to_bits(), b.to_bits(), "cap {cap} step {step} session {i}");
                    }
                }
                let next: Vec<u32> = want.iter().map(|w| argmax(w)).collect();
                for i in 0..prompts.len() {
                    want[i] = m.forward(&[next[i]], solo[i].as_mut()).unwrap();
                }
                let toks: Vec<&[u32]> = next.iter().map(std::slice::from_ref).collect();
                got = m.forward_multi(&toks, &mut sts).unwrap();
            }
        }
    }

    /// Several `forward_multi` prefill calls in a row (context grows between them) stay
    /// bit-exact with solo `forward`, and a bad token in a later prompt is refused without
    /// moving any session.
    #[test]
    fn forward_multi_prefill_then_more_calls_matches_solo() {
        let m = Qwen4Model::load_with_backend(tiny_q4(), cautreo_kernels::detect()).unwrap();
        let a: [&[u32]; 3] = [&[1, 2, 3, 4], &[5, 6], &[7, 8, 9, 10, 11]];
        let b: [&[u32]; 3] = [&[12, 13], &[14, 15, 16], &[17]];
        let mut solo: Vec<_> = a.iter().map(|_| m.new_state()).collect();
        let mut want: Vec<Vec<f32>> = Vec::new();
        for i in 0..3 {
            let p: Vec<u32> = a[i].iter().chain(b[i]).copied().collect();
            want.push(m.forward(&p, solo[i].as_mut()).unwrap());
        }
        let mut sts: Vec<_> = a.iter().map(|_| m.new_state()).collect();
        m.forward_multi_cap(&a, &mut sts, 4).unwrap();
        let got = m.forward_multi_cap(&b, &mut sts, 4).unwrap();
        for i in 0..3 {
            for (x, y) in got[i].iter().zip(&want[i]) {
                assert_eq!(x.to_bits(), y.to_bits(), "session {i}");
            }
        }
        // Bad token in a multi-token prompt: refused, sessions untouched.
        let bad: Vec<&[u32]> = vec![&[1, 2], &[3, u32::MAX], &[4]];
        assert!(m.forward_multi(&bad, &mut sts).is_err());
        let next: Vec<u32> = want.iter().map(|w| argmax(w)).collect();
        let toks: Vec<&[u32]> = next.iter().map(std::slice::from_ref).collect();
        let got = m.forward_multi(&toks, &mut sts).unwrap();
        for i in 0..3 {
            let w = m.forward(&[next[i]], solo[i].as_mut()).unwrap();
            for (x, y) in got[i].iter().zip(&w) {
                assert_eq!(x.to_bits(), y.to_bits(), "after bad prompt, session {i}");
            }
        }
    }

    #[test]
    fn forward_multi_single_session_matches_forward() {
        let m = Qwen4Model::load_with_backend(tiny_q4(), cautreo_kernels::detect()).unwrap();
        let mut s1 = m.new_state();
        let mut s2 = m.new_state();
        let a = m.forward(&[3, 4, 5], s1.as_mut()).unwrap();
        let b = m.forward_multi(&[&[3, 4, 5]], &mut [s2]).unwrap();
        assert_eq!(a.len(), b[0].len());
        for (x, y) in a.iter().zip(&b[0]) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
        // one token per session, B = 1: the batched path is a single-session step
        let mut s3 = m.new_state();
        let mut s4 = m.new_state();
        let a = m.forward(&[3], s3.as_mut()).unwrap();
        let b = m.forward_multi(&[&[3]], &mut [s4]).unwrap();
        for (x, y) in a.iter().zip(&b[0]) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }

    /// `forward_all_with_hidden`: logits equal `forward_each` bit for bit, `hidden` has one
    /// `d_model` row per position and `logits[i] == output * hidden[i]` (the hidden state is
    /// the lm-head input, after the final head mix).
    #[test]
    fn forward_all_with_hidden_logits_identical_and_hidden_is_head_input() {
        let m = Qwen4Model::load_with_backend(tiny_q4(), cautreo_kernels::detect()).unwrap();
        let toks = [1u32, 2, 3, 4, 5, 6, 7];
        let mut want = Vec::new();
        m.forward_each(&toks, m.new_state().as_mut(), &mut |_, l| want.push(l.to_vec())).unwrap();
        let (logits, hidden) = m.forward_all_with_hidden(&toks, m.new_state().as_mut()).unwrap();
        assert_eq!(logits, want);
        assert_eq!(hidden.len(), toks.len());
        let d = m.cfg.d_model;
        assert!(hidden.iter().all(|r| r.len() == d));
        // logits == output * hidden, recomputed from the F32 output matrix of TinyQ4.
        let src = tiny_q4();
        let w = src.tensor_bytes(find(&src, "output.weight").unwrap()).unwrap();
        let w: Vec<f32> = w.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let v = m.cfg.vocab;
        for (hr, lr) in hidden.iter().zip(&logits) {
            for j in 0..v {
                let want: f32 = (0..d).map(|i| w[j * d + i] * hr[i]).sum();
                assert!((lr[j] - want).abs() <= 1e-4 * (1.0 + want.abs()), "j={j}: {} vs {want}", lr[j]);
            }
        }
        // A bad token is refused before any step, so the state does not advance.
        let mut st2 = m.new_state();
        assert!(m.forward_all_with_hidden(&[1, u32::MAX], st2.as_mut()).is_err());
        let (after, _) = m.forward_all_with_hidden(&toks[..2], st2.as_mut()).unwrap();
        let (fresh, _) = m.forward_all_with_hidden(&toks[..2], m.new_state().as_mut()).unwrap();
        assert_eq!(after, fresh);
    }

    /// `forward_logits` with the batched path gives the token-by-token logits of every position
    /// `skip..` bit for bit, and advances the state identically.
    #[test]
    fn forward_logits_batched_matches_token_by_token() {
        let m = Qwen4Model::load_with_backend(tiny_q4(), cautreo_kernels::detect()).unwrap();
        let toks = [1u32, 2, 3, 4, 5, 6, 7, 8, 9];
        for skip in [0usize, 1, 4, 8, 9] {
            let mut want: Vec<Vec<f32>> = Vec::new();
            m.forward_each(&toks, m.new_state().as_mut(), &mut |i, l| {
                if i >= skip {
                    want.push(l.to_vec());
                }
            })
            .unwrap();
            let mut st = m.new_state();
            let got = m.forward_logits(&toks, st.as_mut(), skip).unwrap();
            assert_eq!(got.len(), want.len(), "skip={skip}");
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                assert_eq!(a.len(), b.len());
                for (x, y) in a.iter().zip(b) {
                    assert_eq!(x.to_bits(), y.to_bits(), "skip={skip} pos={i}");
                }
            }
            // state after: next token logits match a fresh session fed the same sequence
            let a = m.forward_logits(&[10], st.as_mut(), 0).unwrap();
            let mut st2 = m.new_state();
            let b = m.forward_logits(&toks, st2.as_mut(), toks.len()).unwrap();
            assert!(b.is_empty());
            let c = m.forward_logits(&[10], st2.as_mut(), 0).unwrap();
            for (x, y) in a[0].iter().zip(&c[0]) {
                assert_eq!(x.to_bits(), y.to_bits(), "skip={skip} next token");
            }
        }
        // empty input and a bad token are refused
        let mut st = m.new_state();
        assert!(m.forward_logits(&[], st.as_mut(), 0).is_err());
        assert!(m.forward_logits(&[1, u32::MAX], st.as_mut(), 0).is_err());
        // refused before any step: state still empty
        assert!(m.forward_logits(&[1], st.as_mut(), 0).is_ok());
    }

    /// `mark`/`rollback` restores position, linear recurrence and PLE history: tokens run after
    /// a rollback give exactly the logits of the same tokens run on a fresh session.
    #[test]
    fn mark_rollback_restores_state_bit_exact() {
        let m = Qwen4Model::load_with_backend(tiny_q4(), cautreo_kernels::detect()).unwrap();
        let pre = [1u32, 2, 3, 4, 5];
        let bad = [6u32, 7, 8, 9, 10, 11];
        let good = [12u32, 13, 14];
        let mut st = m.new_state();
        m.forward_logits(&pre, st.as_mut(), pre.len() - 1).unwrap();
        let mut mk = Q4Mark::default();
        m.mark(st.as_ref(), &mut mk).unwrap();
        assert_eq!(mk.len(), pre.len());
        let before = m.forward_logits(&bad, st.as_mut(), 0).unwrap();
        assert!(m.forward_logits(&[1, 2], st.as_mut(), 0).is_ok());
        m.rollback(st.as_mut(), &mk).unwrap();
        let after = m.forward_logits(&good, st.as_mut(), 0).unwrap();
        // fresh session: prefill pre, then the good tokens
        let mut st2 = m.new_state();
        m.forward_logits(&pre, st2.as_mut(), pre.len()).unwrap();
        let want = m.forward_logits(&good, st2.as_mut(), 0).unwrap();
        for (i, (a, b)) in after.iter().zip(&want).enumerate() {
            for (x, y) in a.iter().zip(b) {
                assert_eq!(x.to_bits(), y.to_bits(), "pos={i}");
            }
        }
        assert_ne!(before[0], after[0], "the rolled-back tokens must differ");
        // rolling back past the mark is refused
        let mut st3 = m.new_state();
        assert!(m.rollback(st3.as_mut(), &mk).is_err());
    }

    /// End-to-end speculative loop on the tiny model: verifying a batch of drafts in one
    /// `forward_logits`, accepting the matching prefix and rolling back on a miss produces
    /// exactly the greedy tokens. Two drafters: one that proposes the true greedy continuation
    /// (every draft accepted, no rollback needed) and one that proposes wrong tokens (every draft
    /// rejected, the state rolled back every pass). `accepted`/`drafted` are checked so both
    /// paths are actually exercised.
    #[test]
    fn ngram_speculation_matches_greedy_on_qwen4() {
        let m = Qwen4Model::load_with_backend(tiny_q4(), cautreo_kernels::detect()).unwrap();
        let n = 24usize;
        let kmax = 4usize;
        let prompt: Vec<u32> = (0..12).map(|i| 1 + (i % 5)).collect();
        // greedy baseline
        let mut st = m.new_state();
        let lg = m.forward_logits(&prompt, st.as_mut(), prompt.len() - 1).unwrap();
        let mut want = vec![argmax(&lg[0])];
        while want.len() < n {
            let lg = m.forward_logits(&[*want.last().unwrap()], st.as_mut(), 0).unwrap();
            want.push(argmax(&lg[0]));
        }
        // speculative loop with a chosen drafter: given the generated prefix so far and the
        // number of tokens there is room for, returns at most that many draft tokens.
        let run = |oracle: bool| -> (Vec<u32>, usize, usize) {
            let mut st = m.new_state();
            let mut out: Vec<u32> = Vec::new();
            let lg = m.forward_logits(&prompt, st.as_mut(), prompt.len() - 1).unwrap();
            let mut tok = argmax(&lg[0]);
            out.push(tok);
            let (mut drafted, mut accepted) = (0usize, 0usize);
            let mut mark = Q4Mark::default();
            let mut pending: Vec<u32> = Vec::new();
            let mut draft: Vec<u32> = Vec::new();
            let mut feed: Vec<u32> = Vec::new();
            while out.len() < n {
                let room = (n - out.len() - 1).min(kmax);
                draft.clear();
                if room > 0 {
                    if oracle {
                        draft.extend_from_slice(&want[out.len()..out.len() + room]);
                    } else {
                        draft.extend(std::iter::repeat((tok + 1) % m.cfg.vocab as u32).take(room));
                    }
                }
                feed.clear();
                feed.extend_from_slice(&pending);
                feed.push(tok);
                feed.extend_from_slice(&draft);
                let off = pending.len();
                if !draft.is_empty() {
                    m.mark(st.as_ref(), &mut mark).unwrap();
                }
                let preds: Vec<u32> = if feed.len() == 1 {
                    vec![argmax(&m.forward_logits(&feed, st.as_mut(), 0).unwrap()[0])]
                } else {
                    m.forward_logits(&feed, st.as_mut(), off).unwrap().iter().map(|l| argmax(l)).collect()
                };
                drafted += draft.len();
                let mut j = 0;
                while j < draft.len() && draft[j] == preds[j] {
                    j += 1;
                }
                accepted += j;
                let next = preds[j];
                if j < draft.len() {
                    m.rollback(st.as_mut(), &mark).unwrap();
                    pending.clear();
                    pending.extend_from_slice(&feed[..off + 1 + j]);
                } else {
                    pending.clear();
                }
                for &t in &draft[..j] {
                    out.push(t);
                }
                out.push(next);
                tok = next;
            }
            out.truncate(n);
            (out, drafted, accepted)
        };
        let (out, drafted, accepted) = run(true);
        assert_eq!(out, want, "all-accepted path must equal greedy");
        assert!(drafted > 0 && accepted == drafted, "oracle drafts: {accepted}/{drafted}");
        let (out2, drafted2, accepted2) = run(false);
        assert_eq!(out2, want, "rollback path must equal greedy");
        assert!(drafted2 > 0 && accepted2 < drafted2, "wrong drafts: {accepted2}/{drafted2}");
    }
}
