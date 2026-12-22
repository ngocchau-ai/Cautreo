//! Mixture-of-experts FFN block and expert residency.
//!
//! # Tensors (llama.cpp GGUF names, `N` = layer)
//! | role                         | tensor                          | shape (outermost first)        |
//! |------------------------------|---------------------------------|--------------------------------|
//! | router                       | `blk.N.ffn_gate_inp.weight`     | `[n_expert, d]`                |
//! | expert gate / up (stacked)   | `blk.N.ffn_{gate,up}_exps.weight` | `[n_expert, f, d]` or `[n_expert*f, d]` |
//! | expert down (stacked)        | `blk.N.ffn_down_exps.weight`    | `[n_expert, d, f]` or `[n_expert*d, f]` |
//! | shared expert(s), fused      | `blk.N.ffn_{gate,up}_shexp.weight` / `ffn_down_shexp.weight` | `[s, d]` / `[d, s]` |
//! | shared expert sigmoid gate   | `blk.N.ffn_gate_inp_shexp.weight` (optional) | `[1, d]` or `[d]` |
//!
//! Several shared experts are stored fused (hidden widths concatenated); that is mathematically the
//! sum of the individual SwiGLU FFNs, so the block treats them as one FFN of width `s`.
//!
//! # Math (per token, hidden `h` already RMS-normalised)
//! `p = softmax(router h)`; the `top_k` largest `p` are selected (ties: lower expert id); with
//! `norm_topk_prob` the selected weights are divided by their sum. The output is
//! `sum_i w_i * down_i(silu(gate_i h) * up_i h)` over the selected experts in rank order, plus
//! `sigmoid(shexp_gate . h) * shared(h)` (gate factor 1 when the gate tensor is absent).
//!
//! # Residency
//! [`ExpertStore`] owns copies of expert weight slices in a bounded resident set (capacity counted
//! in experts, unit id = `layer * n_expert + expert`). A miss loads synchronously from the
//! `ModelSource`; the [`ResidencyPolicy`] only decides WHAT is evicted, never the computation, so
//! logits are bit-identical for any capacity/policy. Each routing decision (one per token per MoE
//! layer) may be recorded in the replay text format of `cautreo-pager` (one line of unit ids).
use crate::decoder::{find, load_mat};
use crate::MoeConfig;
use cautreo_formats::{ModelSource, TensorInfo};
use cautreo_kernels::Backend;
use cautreo_pager::{ResidencyPolicy, UnitId};
use cautreo_tensor::{DType, WeightView};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// A stacked 3-D expert tensor viewed as `n_expert` row-blocks of `[rows, cols]`.
#[derive(Clone, Debug)]
pub struct Stacked {
    info: TensorInfo,
    bytes_per_expert: usize,
}

impl Stacked {
    fn resolve(
        src: &dyn ModelSource,
        name: &str,
        n_exp: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Self, String> {
        let t = find(src, name).ok_or_else(|| format!("missing tensor `{name}`"))?;
        let ok = t.shape == [n_exp, rows, cols] || t.shape == [n_exp * rows, cols];
        if !ok {
            return Err(format!(
                "tensor `{name}` has shape {:?}, want [{n_exp}, {rows}, {cols}]",
                t.shape
            ));
        }
        let row_bytes = t.dtype.bytes_for(cols).ok_or_else(|| {
            format!(
                "`{name}`: {cols} columns not block aligned for {:?}",
                t.dtype
            )
        })?;
        let bytes_per_expert = rows * row_bytes;
        let bytes = src.tensor_bytes(t).map_err(|e| format!("`{name}`: {e}"))?;
        if bytes.len() != n_exp * bytes_per_expert {
            return Err(format!("tensor `{name}` byte length mismatch"));
        }
        Ok(Self {
            info: t.clone(),
            bytes_per_expert,
        })
    }

    fn slice<'a>(&self, all: &'a [u8], e: usize) -> &'a [u8] {
        &all[e * self.bytes_per_expert..(e + 1) * self.bytes_per_expert]
    }
}

/// Always-resident shared expert(s) (fused) with optional sigmoid gate.
#[derive(Clone, Debug)]
struct Shared {
    gate: TensorInfo,
    up: TensorInfo,
    down: TensorInfo,
    inp: Option<TensorInfo>,
    dim: usize,
}

/// Weights of one MoE FFN layer (tensor handles only; bytes stay in the `ModelSource`).
#[derive(Clone, Debug)]
pub struct MoeLayer {
    pub(crate) router: TensorInfo,
    gate: Stacked,
    up: Stacked,
    down: Stacked,
    shared: Option<Shared>,
}

impl MoeLayer {
    /// The bytes of expert `e` (gate, up, down) in `src`.
    pub fn expert_slices<'a>(&self, src: &'a dyn ModelSource, e: usize) -> Result<[&'a [u8]; 3], String> {
        let tb = |s: &Stacked| src.tensor_bytes(&s.info).map_err(|er| format!("`{}`: {er}", s.info.name));
        Ok([self.gate.slice(tb(&self.gate)?, e), self.up.slice(tb(&self.up)?, e), self.down.slice(tb(&self.down)?, e)])
    }

    pub fn load(
        src: &dyn ModelSource,
        layer: usize,
        cfg: &MoeConfig,
        d: usize,
    ) -> Result<Self, String> {
        let p = |x: &str| format!("blk.{layer}.{x}");
        let (n, f) = (cfg.n_experts, cfg.expert_ffn_dim);
        let router = load_mat(src, &p("ffn_gate_inp.weight"), n, d)?;
        let gate = Stacked::resolve(src, &p("ffn_gate_exps.weight"), n, f, d)?;
        let up = Stacked::resolve(src, &p("ffn_up_exps.weight"), n, f, d)?;
        let down = Stacked::resolve(src, &p("ffn_down_exps.weight"), n, d, f)?;
        // Qwen3.5/3.6/4 MoE GGUFs carry the shared expert without `expert_shared_count`
        let shared = if cfg.n_shared_experts > 0 || find(src, &p("ffn_gate_shexp.weight")).is_some() {
            let g = find(src, &p("ffn_gate_shexp.weight"))
                .ok_or_else(|| format!("missing tensor `{}`", p("ffn_gate_shexp.weight")))?;
            let dim = *g.shape.first().ok_or("shared expert gate has no shape")?;
            let gate = load_mat(src, &p("ffn_gate_shexp.weight"), dim, d)?;
            let up = load_mat(src, &p("ffn_up_shexp.weight"), dim, d)?;
            let down = load_mat(src, &p("ffn_down_shexp.weight"), d, dim)?;
            let name = p("ffn_gate_inp_shexp.weight");
            let inp = match find(src, &name) {
                None => None,
                Some(t) if t.shape == [d] => {
                    let bytes = src.tensor_bytes(t).map_err(|e| format!("`{name}`: {e}"))?;
                    WeightView::new(t.dtype, 1, d, bytes).map_err(|e| format!("`{name}`: {e}"))?;
                    Some(t.clone())
                }
                Some(_) => Some(load_mat(src, &name, 1, d)?),
            };
            Some(Shared {
                gate,
                up,
                down,
                inp,
                dim,
            })
        } else {
            None
        };
        Ok(Self {
            router,
            gate,
            up,
            down,
            shared,
        })
    }
}

/// Weight bytes of one resident expert (owned copies of the three slices).
/// Residency marker: the weights stay in the (memory-mapped) source and are read in place, so
/// a resident expert costs no extra RAM (the page cache holds it); the store only tracks which
/// experts are hot.
pub struct Expert;

/// Counters of an [`ExpertStore`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StoreStats {
    pub accesses: u64,
    pub misses: u64,
    pub evictions: u64,
}

struct Inner {
    policy: Box<dyn ResidencyPolicy + Send>,
    resident: Vec<UnitId>,
    data: HashMap<UnitId, Arc<Expert>>,
    tick: u64,
    stats: StoreStats,
    trace: Option<String>,
}

/// Called on a miss (`true`: the expert is about to be read) and on an eviction (`false`).
pub type Advisor = Box<dyn Fn(UnitId, bool) + Send + Sync>;

/// Bounded resident set of experts shared by all MoE layers of a model.
pub struct ExpertStore {
    capacity: usize,
    inner: Mutex<Inner>,
    advisor: Option<Advisor>,
}

impl ExpertStore {
    /// `capacity` is counted in experts (over all layers). Must be >= the model's `top_k`
    /// (checked when installed in a decoder).
    pub fn new(capacity: usize, policy: Box<dyn ResidencyPolicy + Send>) -> Self {
        Self {
            capacity,
            inner: Mutex::new(Inner {
                policy,
                resident: Vec::new(),
                data: HashMap::new(),
                tick: 0,
                stats: StoreStats::default(),
                trace: None,
            }),
            advisor: None,
        }
    }

    /// Page-cache hook (RAM limit): prefetch on a miss, release on an eviction.
    pub fn set_advisor(&mut self, f: Advisor) {
        self.advisor = Some(f);
    }

    /// Everything stays resident once loaded (the "pager off" configuration).
    pub fn unbounded() -> Self {
        Self::new(usize::MAX, Box::new(cautreo_pager::Lru::new()))
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, Inner>, String> {
        self.inner
            .lock()
            .map_err(|_| "expert store poisoned".into())
    }

    /// Start (or stop) recording routing decisions; starting clears the previous trace.
    pub fn record_trace(&self, on: bool) {
        if let Ok(mut g) = self.inner.lock() {
            g.trace = on.then(String::new);
        }
    }

    /// Recorded routing so far in the replay text format (one line of unit ids per token per
    /// MoE layer, unit id = `layer * n_expert + expert`), or `None` when not recording.
    pub fn trace_text(&self) -> Option<String> {
        self.inner.lock().ok()?.trace.clone()
    }

    pub fn stats(&self) -> StoreStats {
        self.inner.lock().map(|g| g.stats).unwrap_or_default()
    }

    pub fn resident_count(&self) -> usize {
        self.inner.lock().map_or(0, |g| g.resident.len())
    }

    /// Returns the weights of `ids` (experts of `layer`), loading misses synchronously.
    /// Mirrors `cautreo_pager::replay::replay`: all `ids` of this call are protected from eviction.
    fn fetch(
        &self,
        src: &dyn ModelSource,
        layer: &MoeLayer,
        layer_idx: usize,
        n_experts: usize,
        ids: &[usize],
    ) -> Result<Vec<Arc<Expert>>, String> {
        let units = ids
            .iter()
            .map(|e| {
                UnitId::try_from(layer_idx * n_experts + e)
                    .map_err(|_| "expert unit id exceeds u32".to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut g = self.lock()?;
        let tick = g.tick;
        g.tick += 1;
        if let Some(t) = g.trace.as_mut() {
            let line: Vec<String> = units.iter().map(|u| u.to_string()).collect();
            t.push_str(&line.join(" "));
            t.push('\n');
        }
        let mut out = Vec::with_capacity(ids.len());
        for (&e, &u) in ids.iter().zip(&units) {
            g.stats.accesses += 1;
            if !g.data.contains_key(&u) {
                g.stats.misses += 1;
                if g.resident.len() >= self.capacity {
                    let v = g.policy.victims(&g.resident, 1, &units);
                    let v = *v
                        .first()
                        .ok_or("residency policy returned no victim (capacity too small)")?;
                    g.resident.retain(|r| *r != v);
                    g.data.remove(&v);
                    if let Some(a) = &self.advisor {
                        a(v, false);
                    }
                    g.stats.evictions += 1;
                }
                let _ = (src, layer, e);
                if let Some(a) = &self.advisor {
                    a(u, true);
                }
                g.data.insert(u, Arc::new(Expert));
                g.resident.push(u);
            }
            g.policy.on_access(u, tick);
            out.push(g.data[&u].clone());
        }
        Ok(out)
    }
}

/// Softmax over router logits, then the `k` largest probabilities (ties: lower id first),
/// optionally renormalised to sum to 1. Returns `(expert id, weight)` in rank order.
pub fn route(be: &dyn Backend, logits: &[f32], k: usize, norm_topk: bool) -> Vec<(usize, f32)> {
    let mut p = logits.to_vec();
    be.softmax(&mut p);
    let mut idx: Vec<usize> = (0..p.len()).collect();
    idx.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
    let mut top: Vec<(usize, f32)> = idx.into_iter().take(k).map(|i| (i, p[i])).collect();
    if norm_topk {
        let s: f32 = top.iter().map(|(_, w)| w).sum();
        if s > 0.0 {
            top.iter_mut().for_each(|(_, w)| *w /= s);
        }
    }
    top
}

fn mv(
    be: &dyn Backend,
    dtype: DType,
    rows: usize,
    cols: usize,
    bytes: &[u8],
    x: &[f32],
    y: &mut [f32],
) -> Result<(), String> {
    let w = WeightView::new(dtype, rows, cols, bytes).map_err(|e| e.to_string())?;
    be.matvec(&w, x, y);
    Ok(())
}

fn mv_info(
    be: &dyn Backend,
    src: &dyn ModelSource,
    t: &TensorInfo,
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), String> {
    let bytes = src
        .tensor_bytes(t)
        .map_err(|e| format!("`{}`: {e}", t.name))?;
    mv(be, t.dtype, rows, cols, bytes, x, y).map_err(|e| format!("`{}`: {e}", t.name))
}

/// Opt-in MoE sharing-dedup stats (`CAUTREO_MOE_STATS=1`): per call of `moe_ffn_batch`,
/// how many experts were used by m = 1, 2, 3..4, 5..8, >8 tokens, plus the time (ns) spent
/// in the per-expert parallel path, the pooled-matvec path, the big-mm path and shared.
pub mod stats {
    use std::sync::atomic::{AtomicU64, Ordering};
    pub const BINS: [&str; 5] = ["m1", "m2", "m34", "m58", "m9p"];
    pub static EXPS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
    pub static TOKS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
    pub static CALLS: AtomicU64 = AtomicU64::new(0);
    pub static TOKENS: AtomicU64 = AtomicU64::new(0);
    pub static T_PAR: AtomicU64 = AtomicU64::new(0);
    pub static T_SMALL: AtomicU64 = AtomicU64::new(0);
    pub static T_BIG: AtomicU64 = AtomicU64::new(0);
    pub static T_SHARED: AtomicU64 = AtomicU64::new(0);
    /// Thread-time (ns) spent inside the per-expert kernel call, by m-bin.
    pub static TBIN: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
    pub fn bin(m: usize) -> usize {
        match m {
            0 | 1 => 0,
            2 => 1,
            3 | 4 => 2,
            5..=8 => 3,
            _ => 4,
        }
    }
    pub fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("CAUTREO_MOE_STATS").as_deref() == Ok("1"))
    }
    pub fn report() -> String {
        let mut s = format!(
            "calls={} tokens={}",
            CALLS.load(Ordering::Relaxed),
            TOKENS.load(Ordering::Relaxed)
        );
        for (i, b) in BINS.iter().enumerate() {
            s += &format!(
                " {b}={}/{}",
                EXPS[i].load(Ordering::Relaxed),
                TOKS[i].load(Ordering::Relaxed)
            );
        }
        s += " tbin=";
        for (i, b) in BINS.iter().enumerate() {
            s += &format!("{}:{:.3} ", b, TBIN[i].load(Ordering::Relaxed) as f64 / 1e9);
        }
        s += &format!(
            " t_par={:.3} t_small={:.3} t_big={:.3} t_shared={:.3}",
            T_PAR.load(Ordering::Relaxed) as f64 / 1e9,
            T_SMALL.load(Ordering::Relaxed) as f64 / 1e9,
            T_BIG.load(Ordering::Relaxed) as f64 / 1e9,
            T_SHARED.load(Ordering::Relaxed) as f64 / 1e9
        );
        s
    }
}

/// MoE FFN for one token of one layer: `out = routed experts + shared expert` (overwritten).
#[allow(clippy::too_many_arguments)]
pub fn moe_ffn(
    be: &dyn Backend,
    src: &dyn ModelSource,
    store: &ExpertStore,
    cfg: &MoeConfig,
    layer: &MoeLayer,
    layer_idx: usize,
    h: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    let (d, f) = (h.len(), cfg.expert_ffn_dim);
    let mut logits = vec![0f32; cfg.n_experts];
    let sp = crate::prof::span(1);
    mv_info(be, src, &layer.router, cfg.n_experts, d, h, &mut logits)?;
    let sel = route(be, &logits, cfg.top_k, cfg.norm_topk_prob);
    drop(sp);
    let ids: Vec<usize> = sel.iter().map(|(e, _)| *e).collect();
    let sp = crate::prof::span(2);
    let experts = store.fetch(src, layer, layer_idx, cfg.n_experts, &ids)?;
    drop(sp);
    let sp = crate::prof::span(3);
    out.iter_mut().for_each(|v| *v = 0.0);
    drop(experts);
    let tb = |s: &Stacked| src.tensor_bytes(&s.info).map_err(|er| format!("`{}`: {er}", s.info.name));
    let (gb, ub, db) = (tb(&layer.gate)?, tb(&layer.up)?, tb(&layer.down)?);
    let view = |s: &Stacked, all, e, r, c| WeightView::new(s.info.dtype, r, c, s.slice(all, e)).map_err(|er| er.to_string());
    let k = sel.len();
    let sd = layer.shared.as_ref().map_or(0, |s| s.dim);
    // phase A: every projection of `h` (gate/up of the k experts, shared gate/up/inp), one dispatch
    let mut gu = vec![0f32; 2 * k * f + 2 * sd + 1];
    let ib = |t: &TensorInfo| src.tensor_bytes(t).map_err(|er| format!("`{}`: {er}", t.name));
    {
        let mut jobs = Vec::with_capacity(2 * k + 3);
        let p = gu.as_mut_ptr();
        for (i, (e, _)) in sel.iter().enumerate() {
            jobs.push(cautreo_kernels::MvJob { w: view(&layer.gate, gb, *e, f, d)?, x: h, y: unsafe { p.add(2 * i * f) } });
            jobs.push(cautreo_kernels::MvJob { w: view(&layer.up, ub, *e, f, d)?, x: h, y: unsafe { p.add((2 * i + 1) * f) } });
        }
        if let Some(sh) = &layer.shared {
            let o = 2 * k * f;
            jobs.push(cautreo_kernels::MvJob { w: WeightView::new(sh.gate.dtype, sd, d, ib(&sh.gate)?).map_err(|e| e.to_string())?, x: h, y: unsafe { p.add(o) } });
            jobs.push(cautreo_kernels::MvJob { w: WeightView::new(sh.up.dtype, sd, d, ib(&sh.up)?).map_err(|e| e.to_string())?, x: h, y: unsafe { p.add(o + sd) } });
            if let Some(t) = &sh.inp {
                jobs.push(cautreo_kernels::MvJob { w: WeightView::new(t.dtype, 1, d, ib(t)?).map_err(|e| e.to_string())?, x: h, y: unsafe { p.add(o + 2 * sd) } });
            }
        }
        // SAFETY: outputs are disjoint ranges of `gu`, which outlives the call.
        unsafe { be.matvec_many(&jobs) };
    }
    let mut acts: Vec<f32> = Vec::with_capacity(k * f + sd);
    for i in 0..k {
        let (gt, up) = gu[2 * i * f..(2 * i + 2) * f].split_at_mut(f);
        be.silu_mul(gt, up);
        crate::ffn_probe::hist_rows(layer_idx, 0, 1, f, gt);
        acts.extend_from_slice(gt);
    }
    if sd > 0 {
        let o = 2 * k * f;
        let (gt, up) = gu[o..o + 2 * sd].split_at_mut(sd);
        be.silu_mul(gt, up);
        crate::ffn_probe::hist_rows(layer_idx, 1, 1, sd, gt);
        acts.extend_from_slice(gt);
    }
    crate::ffn_probe::nskip_rows(k, f, &mut acts[..k * f]);
    if sd > 0 {
        crate::ffn_probe::nskip_rows(1, sd, &mut acts[k * f..k * f + sd]);
    }
    // phase B: the k downs and the shared down, one dispatch
    let mut ys = vec![0f32; (k + 1) * d];
    {
        let mut jobs = Vec::with_capacity(k + 1);
        let p = ys.as_mut_ptr();
        for (i, (e, _)) in sel.iter().enumerate() {
            jobs.push(cautreo_kernels::MvJob { w: view(&layer.down, db, *e, d, f)?, x: &acts[i * f..(i + 1) * f], y: unsafe { p.add(i * d) } });
        }
        if let Some(sh) = &layer.shared {
            jobs.push(cautreo_kernels::MvJob { w: WeightView::new(sh.down.dtype, d, sd, ib(&sh.down)?).map_err(|e| e.to_string())?, x: &acts[k * f..], y: unsafe { p.add(k * d) } });
        }
        // SAFETY: as above.
        unsafe { be.matvec_many(&jobs) };
    }
    out.iter_mut().for_each(|v| *v = 0.0);
    for (i, (_, w)) in sel.iter().enumerate() {
        out.iter_mut().zip(&ys[i * d..(i + 1) * d]).for_each(|(o, v)| *o += w * v);
    }
    drop(sp);
    if let Some(sh) = &layer.shared {
        let scale = if sh.inp.is_some() { 1.0 / (1.0 + (-gu[2 * k * f + 2 * sd]).exp()) } else { 1.0 };
        out.iter_mut().zip(&ys[k * d..]).for_each(|(o, v)| *o += scale * v);
    }
    Ok(())
}

/// `moe_ffn` for `n` tokens at once (prefill). `h` is `[n][d]`, `out` `[n][d]`. Routing is per
/// token; then the tokens that picked an expert go through it in one batched matmul, so each
/// expert's weights are read once per chunk. Same values as `n` calls of `moe_ffn` (the batched
/// kernels equal matvec per token; per-token sums run in the same order).
#[allow(clippy::too_many_arguments)]
pub fn moe_ffn_batch(
    be: &dyn Backend,
    src: &dyn ModelSource,
    store: &ExpertStore,
    cfg: &MoeConfig,
    layer: &MoeLayer,
    layer_idx: usize,
    n: usize,
    h: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    let d = h.len() / n.max(1);
    let (f, ne) = (cfg.expert_ffn_dim, cfg.n_experts);
    let mm = |w: &WeightView<'_>, xs: &[f32], m: usize, ys: &mut [f32]| {
        assert_eq!(ys.len(), m * w.rows);
        // SAFETY: ys holds m rows of w.rows floats and is borrowed exclusively.
        unsafe { be.matmul(w, xs, m, ys.as_mut_ptr(), w.rows) }
    };
    let sp = crate::prof::span(1);
    let rb = src.tensor_bytes(&layer.router).map_err(|e| format!("`{}`: {e}", layer.router.name))?;
    let rw = WeightView::new(layer.router.dtype, ne, d, rb).map_err(|e| e.to_string())?;
    let mut lg = vec![0f32; n * ne];
    mm(&rw, h, n, &mut lg);
    let sels: Vec<Vec<(usize, f32)>> = (0..n).map(|t| route(be, &lg[t * ne..(t + 1) * ne], cfg.top_k, cfg.norm_topk_prob)).collect();
    drop(sp);
    let sp = crate::prof::span(2);
    for sel in &sels {
        let ids: Vec<usize> = sel.iter().map(|(e, _)| *e).collect();
        drop(store.fetch(src, layer, layer_idx, ne, &ids)?);
    }
    drop(sp);
    let _sp = crate::prof::span(3);
    let k = cfg.top_k;
    let mut users: Vec<Vec<(usize, usize)>> = vec![Vec::new(); ne];
    for (t, sel) in sels.iter().enumerate() {
        for (i, (e, _)) in sel.iter().enumerate() {
            users[*e].push((t, i));
        }
    }
    let st_on = stats::on();
    if st_on {
        use std::sync::atomic::Ordering::Relaxed;
        stats::CALLS.fetch_add(1, Relaxed);
        stats::TOKENS.fetch_add(n as u64, Relaxed);
        for us in &users {
            if !us.is_empty() {
                let b = stats::bin(us.len());
                stats::EXPS[b].fetch_add(1, Relaxed);
                stats::TOKS[b].fetch_add(us.len() as u64, Relaxed);
            }
        }
    }
    let tb = |s: &Stacked| src.tensor_bytes(&s.info).map_err(|er| format!("`{}`: {er}", s.info.name));
    let (gb, ub, db) = (tb(&layer.gate)?, tb(&layer.up)?, tb(&layer.down)?);
    let view = |s: &Stacked, all, e, r, c| WeightView::new(s.info.dtype, r, c, s.slice(all, e)).map_err(|er| er.to_string());
    let mut ys = vec![0f32; n * k * d];
    let (mut xs, mut g, mut u, mut dn) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    // Experts used by few tokens of this chunk: one pooled matvec dispatch for all of them
    // (gate+up, then down) instead of three pooled matmuls each. Same values as the decode
    // path (`moe_ffn` uses `matvec_many` too), so the output stays bit-identical.
    // k-quant/IQ experts on the int8 path: one pool dispatch per layer, each worker takes whole
    // experts (largest first) and runs the single-thread kernel; values equal the row-split
    // pooled matmul (both quantise each token once and use the same per-row dot).
    let kq = cautreo_kernels::kquant::is_kquant;
    // A/B switch (`CAUTREO_MOE_GROUP=0`): skip the per-expert grouping and run the
    // ungrouped pooled-matvec path (one matvec per (token, expert) choice), for measuring
    // what the expert grouping buys. Output is the same bits either way.
    let group_on = env_once!(bool, std::env::var("CAUTREO_MOE_GROUP").as_deref() != Ok("0"));
    let _sp2e = crate::prof::span2(9);
    if group_on
        && be.kquant_mode() == Some(false)
        && kq(layer.gate.info.dtype)
        && kq(layer.up.info.dtype)
        && kq(layer.down.info.dtype)
        && env_once!(bool, std::env::var("CAUTREO_MOE_PAR").as_deref() != Ok("0"))
    {
        let mut order: Vec<usize> = (0..ne).filter(|&e| !users[e].is_empty()).collect();
        order.sort_by_key(|&e| std::cmp::Reverse(users[e].len()));
        let next = std::sync::atomic::AtomicUsize::new(0);
        struct Yp(*mut f32);
        // SAFETY: every (token, choice) slot of `ys` is written by exactly one expert job.
        unsafe impl Sync for Yp {}
        impl Yp {
            fn at(&self, i: usize) -> *mut f32 {
                self.0.wrapping_add(i)
            }
        }
        let yp = Yp(ys.as_mut_ptr());
        let err = std::sync::Mutex::new(None::<String>);
        let th = be.threads().max(1).min(order.len()).max(1);
        let tp = std::time::Instant::now();
        cautreo_kernels::parallel::run_chunks(th, &|_| {
            let (mut xs, mut g, mut u, mut dn) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            loop {
                let j = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(&e) = order.get(j) else { break };
                let us = &users[e];
                let m = us.len();
                xs.clear();
                for (t, _) in us {
                    xs.extend_from_slice(&h[t * d..(t + 1) * d]);
                }
                g.resize(m * f, 0.0);
                u.resize(m * f, 0.0);
                dn.resize(m * d, 0.0);
                let tk = if st_on { Some(std::time::Instant::now()) } else { None };
                let r = (|| -> Result<(), String> {
                    let (vg, vu, vd) = (view(&layer.gate, gb, e, f, d)?, view(&layer.up, ub, e, f, d)?, view(&layer.down, db, e, d, f)?);
                    // gate and up share the same activation rows: quantise them once and run both
                    // through `matmul_q` (same bits as two `matmul` calls, which quantise each).
                    // SAFETY: g/u/dn hold m rows of f/f/d floats, owned by this worker.
                    unsafe {
                        cautreo_kernels::kquant::matmul2_q(&vg, &vu, &xs, m, g.as_mut_ptr(), f, u.as_mut_ptr(), f);
                    }
                    for r in 0..m {
                        be.silu_mul(&mut g[r * f..(r + 1) * f], &u[r * f..(r + 1) * f]);
                    }
                    crate::ffn_probe::hist_rows(layer_idx, 0, m, f, &g);
                    crate::ffn_probe::nskip_rows(m, f, &mut g);
                    // SAFETY: as above.
                    unsafe { cautreo_kernels::kquant::matmul(&vd, &g, m, dn.as_mut_ptr(), d, false) };
                    Ok(())
                })();
                if let Some(tk) = tk {
                    stats::TBIN[stats::bin(m)].fetch_add(tk.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                }
                if let Err(e) = r {
                    *err.lock().unwrap_or_else(|p| p.into_inner()) = Some(e);
                    break;
                }
                for (r, (t, i)) in us.iter().enumerate() {
                    // SAFETY: slot (t, i) belongs to this expert only.
                    let dst = unsafe { std::slice::from_raw_parts_mut(yp.at((t * k + i) * d), d) };
                    dst.copy_from_slice(&dn[r * d..(r + 1) * d]);
                }
            }
        });
        stats::T_PAR.fetch_add(tp.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        if let Some(e) = err.into_inner().unwrap_or_else(|p| p.into_inner()) {
            return Err(e);
        }
    }
    let done_par = group_on
        && be.kquant_mode() == Some(false)
        && kq(layer.gate.info.dtype)
        && kq(layer.up.info.dtype)
        && kq(layer.down.info.dtype)
        && env_once!(bool, std::env::var("CAUTREO_MOE_PAR").as_deref() != Ok("0"));
    let mv_max: usize = if done_par || !group_on { usize::MAX } else { env_once!(usize, std::env::var("CAUTREO_MOE_MV").ok().and_then(|v| v.parse().ok()).unwrap_or(4)) };
    let small: Vec<(usize, usize, usize)> = users
        .iter()
        .enumerate()
        .filter(|(_, us)| !us.is_empty() && us.len() <= mv_max)
        .flat_map(|(e, us)| us.iter().map(move |(t, i)| (e, *t, *i)))
        .collect();
    let ts = std::time::Instant::now();
    if !small.is_empty() && !done_par {
        let ns = small.len();
        let mut gu = vec![0f32; ns * 2 * f];
        let p = gu.as_mut_ptr();
        let mut jobs = Vec::with_capacity(2 * ns);
        for (j, (e, t, _)) in small.iter().enumerate() {
            let x = &h[t * d..(t + 1) * d];
            // SAFETY: job j writes its own 2*f slots of `gu`.
            jobs.push(cautreo_kernels::MvJob { w: view(&layer.gate, gb, *e, f, d)?, x, y: unsafe { p.add(2 * j * f) } });
            jobs.push(cautreo_kernels::MvJob { w: view(&layer.up, ub, *e, f, d)?, x, y: unsafe { p.add((2 * j + 1) * f) } });
        }
        // SAFETY: outputs are disjoint slices of `gu`, untouched until the call returns.
        unsafe { be.matvec_many(&jobs) };
        drop(jobs);
        for j in 0..ns {
            let (a, b) = gu[2 * j * f..2 * j * f + 2 * f].split_at_mut(f);
            be.silu_mul(a, b);
        }
        for j in 0..ns {
            crate::ffn_probe::hist_rows(layer_idx, 0, 1, f, &gu[2 * j * f..(2 * j + 1) * f]);
            crate::ffn_probe::nskip_rows(1, f, &mut gu[2 * j * f..(2 * j + 1) * f]);
        }
        let yp = ys.as_mut_ptr();
        let mut jobs = Vec::with_capacity(ns);
        for (j, (e, t, i)) in small.iter().enumerate() {
            // SAFETY: slot (t, i) of `ys` belongs to this (token, choice) only.
            jobs.push(cautreo_kernels::MvJob { w: view(&layer.down, db, *e, d, f)?, x: &gu[2 * j * f..(2 * j + 1) * f], y: unsafe { yp.add((t * k + i) * d) } });
        }
        // SAFETY: as above.
        unsafe { be.matvec_many(&jobs) };
    }
    stats::T_SMALL.fetch_add(ts.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    let tb_t = std::time::Instant::now();
    for (e, us) in users.iter().enumerate() {
        if done_par || us.is_empty() || us.len() <= mv_max {
            continue;
        }
        let m = us.len();
        xs.clear();
        for (t, _) in us {
            xs.extend_from_slice(&h[t * d..(t + 1) * d]);
        }
        g.resize(m * f, 0.0);
        u.resize(m * f, 0.0);
        dn.resize(m * d, 0.0);
        mm(&view(&layer.gate, gb, e, f, d)?, &xs, m, &mut g);
        mm(&view(&layer.up, ub, e, f, d)?, &xs, m, &mut u);
        for r in 0..m {
            be.silu_mul(&mut g[r * f..(r + 1) * f], &u[r * f..(r + 1) * f]);
        }
        crate::ffn_probe::hist_rows(layer_idx, 0, m, f, &g);
        crate::ffn_probe::nskip_rows(m, f, &mut g);
        mm(&view(&layer.down, db, e, d, f)?, &g, m, &mut dn);
        for (r, (t, i)) in us.iter().enumerate() {
            ys[(t * k + i) * d..(t * k + i + 1) * d].copy_from_slice(&dn[r * d..(r + 1) * d]);
        }
    }
    stats::T_BIG.fetch_add(tb_t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    let ib = |t: &TensorInfo| src.tensor_bytes(t).map_err(|er| format!("`{}`: {er}", t.name));
    let tsh = std::time::Instant::now();
    let _sp2s = crate::prof::span2(11);
    let mut shy = Vec::new();
    let mut scale = vec![1f32; n];
    if let Some(sh) = &layer.shared {
        let sd = sh.dim;
        let (mut sg, mut su) = (vec![0f32; n * sd], vec![0f32; n * sd]);
        mm(&WeightView::new(sh.gate.dtype, sd, d, ib(&sh.gate)?).map_err(|e| e.to_string())?, h, n, &mut sg);
        mm(&WeightView::new(sh.up.dtype, sd, d, ib(&sh.up)?).map_err(|e| e.to_string())?, h, n, &mut su);
        if let Some(t) = &sh.inp {
            let mut gi = vec![0f32; n];
            mm(&WeightView::new(t.dtype, 1, d, ib(t)?).map_err(|e| e.to_string())?, h, n, &mut gi);
            for (s, v) in scale.iter_mut().zip(&gi) {
                *s = 1.0 / (1.0 + (-v).exp());
            }
        }
        for r in 0..n {
            be.silu_mul(&mut sg[r * sd..(r + 1) * sd], &su[r * sd..(r + 1) * sd]);
        }
        crate::ffn_probe::hist_rows(layer_idx, 1, n, sd, &sg);
        crate::ffn_probe::nskip_rows(n, sd, &mut sg);
        shy = vec![0f32; n * d];
        mm(&WeightView::new(sh.down.dtype, d, sd, ib(&sh.down)?).map_err(|e| e.to_string())?, &sg, n, &mut shy);
    }
    stats::T_SHARED.fetch_add(tsh.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    for t in 0..n {
        let o = &mut out[t * d..(t + 1) * d];
        o.iter_mut().for_each(|v| *v = 0.0);
        for (i, (_, w)) in sels[t].iter().enumerate() {
            o.iter_mut().zip(&ys[(t * k + i) * d..(t * k + i + 1) * d]).for_each(|(a, v)| *a += w * v);
        }
        if !shy.is_empty() {
            o.iter_mut().zip(&shy[t * d..(t + 1) * d]).for_each(|(a, v)| *a += scale[t] * v);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::config_from_source;
    use crate::decoder::DecoderModel;
    use crate::testutil::{SplitMix, SynthModel, SynthMoe, SynthSpec};
    use crate::{Model, State};
    use cautreo_pager::replay::{compare, parse_trace};
    use cautreo_pager::{Ema, Lru};

    fn spec() -> SynthSpec {
        SynthSpec::tiny("llama")
    }

    fn build(moe: &SynthMoe) -> SynthModel {
        SynthModel::build_moe(&spec(), moe)
    }

    #[test]
    fn config_reads_moe_metadata() {
        let m = SynthMoe::tiny();
        let c = config_from_source(&build(&m)).unwrap();
        let mc = c.moe.unwrap();
        assert_eq!(
            (
                mc.n_experts,
                mc.top_k,
                mc.expert_ffn_dim,
                mc.n_shared_experts
            ),
            (8, 2, 16, 1)
        );
        assert!(mc.norm_topk_prob);
        let mut src = build(&m);
        src.remove_meta("llama.expert_used_count");
        assert!(config_from_source(&src).unwrap_err().contains("MoE"));
        let mut src = build(&m);
        src.set_meta(
            "llama.expert_used_count",
            cautreo_formats::MetaValue::Int(9),
        );
        assert!(config_from_source(&src).unwrap_err().contains("MoE"));
    }

    #[test]
    fn route_ties_take_lower_id_and_renormalise() {
        let be = cautreo_kernels::scalar::Scalar;
        let r = route(&be, &[1.0, 1.0, 1.0, 1.0], 2, false);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), vec![0, 1]);
        assert!((r[0].1 - 0.25).abs() < 1e-6);
        let r = route(&be, &[1.0, 1.0, 1.0, 1.0], 2, true);
        assert!((r[0].1 - 0.5).abs() < 1e-6 && (r[1].1 - 0.5).abs() < 1e-6);
        let r = route(&be, &[0.0, 3.0, 1.0, 2.0], 3, true);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), vec![1, 3, 2]);
        assert!((r.iter().map(|x| x.1).sum::<f32>() - 1.0).abs() < 1e-6);
    }

    fn silu64(x: f64) -> f64 {
        x / (1.0 + (-x).exp())
    }

    /// `y = W x` with `W` row-major `[rows, cols]` starting at element `off` of `w`.
    fn mat64(w: &[f32], off: usize, rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
        (0..rows)
            .map(|r| {
                (0..cols)
                    .map(|c| w[off + r * cols + c] as f64 * x[c])
                    .sum::<f64>()
            })
            .collect()
    }

    /// Independent f64 reference: argmax-by-scan top-k, no shared code with the implementation.
    fn naive(src: &SynthModel, layer: usize, cfg: &MoeConfig, x: &[f32]) -> Vec<f64> {
        let t = |n: &str| src.tensor_f32(&format!("blk.{layer}.{n}"));
        let (d, f, ne) = (x.len(), cfg.expert_ffn_dim, cfg.n_experts);
        let x: Vec<f64> = x.iter().map(|v| *v as f64).collect();
        let logits = mat64(&t("ffn_gate_inp.weight"), 0, ne, d, &x);
        let mx = logits.iter().cloned().fold(f64::MIN, f64::max);
        let ex: Vec<f64> = logits.iter().map(|l| (l - mx).exp()).collect();
        let z: f64 = ex.iter().sum();
        let p: Vec<f64> = ex.iter().map(|v| v / z).collect();
        let mut taken = vec![false; ne];
        let mut chosen = Vec::new();
        for _ in 0..cfg.top_k {
            let mut best = usize::MAX;
            for i in 0..ne {
                if !taken[i] && (best == usize::MAX || p[i] > p[best]) {
                    best = i;
                }
            }
            taken[best] = true;
            chosen.push(best);
        }
        let denom: f64 = chosen.iter().map(|&i| p[i]).sum();
        let (wg, wu, wd) = (
            t("ffn_gate_exps.weight"),
            t("ffn_up_exps.weight"),
            t("ffn_down_exps.weight"),
        );
        let mut out = vec![0f64; d];
        for &e in &chosen {
            let w = if cfg.norm_topk_prob {
                p[e] / denom
            } else {
                p[e]
            };
            let g = mat64(&wg, e * f * d, f, d, &x);
            let u = mat64(&wu, e * f * d, f, d, &x);
            let a: Vec<f64> = g.iter().zip(&u).map(|(g, u)| silu64(*g) * u).collect();
            let y = mat64(&wd, e * d * f, d, f, &a);
            out.iter_mut().zip(&y).for_each(|(o, v)| *o += w * v);
        }
        if cfg.n_shared_experts > 0 {
            let gs = t("ffn_gate_shexp.weight");
            let s = gs.len() / d;
            let g = mat64(&gs, 0, s, d, &x);
            let u = mat64(&t("ffn_up_shexp.weight"), 0, s, d, &x);
            let a: Vec<f64> = g.iter().zip(&u).map(|(g, u)| silu64(*g) * u).collect();
            let y = mat64(&t("ffn_down_shexp.weight"), 0, d, s, &a);
            let scale = match src
                .tensors()
                .iter()
                .any(|i| i.name == format!("blk.{layer}.ffn_gate_inp_shexp.weight"))
            {
                true => {
                    let z = mat64(&t("ffn_gate_inp_shexp.weight"), 0, 1, d, &x)[0];
                    1.0 / (1.0 + (-z).exp())
                }
                false => 1.0,
            };
            out.iter_mut().zip(&y).for_each(|(o, v)| *o += scale * v);
        }
        out
    }

    #[test]
    fn block_matches_naive_reference() {
        let variants = [
            SynthMoe::tiny(),
            SynthMoe {
                norm_topk_prob: false,
                ..SynthMoe::tiny()
            },
            SynthMoe {
                shared_gate: false,
                ..SynthMoe::tiny()
            },
            SynthMoe {
                shared_dim: 0,
                top_k: 3,
                ..SynthMoe::tiny()
            },
            SynthMoe {
                top_k: 8,
                shared_dim: 32,
                ..SynthMoe::tiny()
            },
        ];
        let be = cautreo_kernels::scalar::Scalar;
        for (vi, mo) in variants.iter().enumerate() {
            let src = build(mo);
            let cfg = config_from_source(&src).unwrap().moe.unwrap();
            let d = 32;
            let layer = MoeLayer::load(&src, 1, &cfg, d).unwrap();
            let store = ExpertStore::unbounded();
            let mut rng = SplitMix(100 + vi as u64);
            for _ in 0..6 {
                let x: Vec<f32> = (0..d).map(|_| rng.noise()).collect();
                let mut out = vec![0f32; d];
                moe_ffn(&be, &src, &store, &cfg, &layer, 1, &x, &mut out).unwrap();
                let want = naive(&src, 1, &cfg, &x);
                let scale = want.iter().fold(1e-6f64, |m, v| m.max(v.abs()));
                for (a, b) in out.iter().zip(&want) {
                    assert!(
                        (*a as f64 - b).abs() / scale < 1e-4,
                        "variant {vi}: {a} vs {b}"
                    );
                }
            }
        }
    }

    #[test]
    fn two_d_stacked_layout_and_quantised_weights() {
        let mut sp = spec();
        sp.dtype = DType::Q8_0;
        let mo = SynthMoe {
            expert_ffn_dim: 32,
            shared_dim: 32,
            ..SynthMoe::tiny()
        };
        let src = SynthModel::build_moe(&sp, &mo);
        let twin = src.dequantized_f32();
        let a = DecoderModel::load(src).unwrap();
        let b = DecoderModel::load(twin).unwrap();
        let la = a.forward(&PROMPT, a.new_state().as_mut()).unwrap();
        let lb = b.forward(&PROMPT, b.new_state().as_mut()).unwrap();
        let scale = lb.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
        let e = la
            .iter()
            .zip(&lb)
            .fold(0f32, |m, (x, y)| m.max((x - y).abs()))
            / scale;
        // A1: int8 activations for Q8_0 add ~1e-2 relative error (llama.cpp does the same).
        let tol = if cautreo_kernels::q8_int8() { 5e-2 } else { 1e-4 };
        assert!(e < tol, "{e}");
    }

    const PROMPT: [u32; 9] = [3, 17, 5, 5, 40, 1, 22, 9, 30];

    fn moe_model() -> DecoderModel<SynthModel> {
        DecoderModel::load(build(&SynthMoe::tiny())).unwrap()
    }

    #[test]
    fn incremental_matches_recompute() {
        let m = moe_model();
        assert!(m.config().moe.is_some());
        let mut inc = m.new_state();
        for (i, t) in PROMPT.iter().enumerate() {
            let a = m.forward(&[*t], inc.as_mut()).unwrap();
            let mut fresh = m.new_state();
            let b = m.forward(&PROMPT[..=i], fresh.as_mut()).unwrap();
            let scale = b.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
            let e = a
                .iter()
                .zip(&b)
                .fold(0f32, |m, (x, y)| m.max((x - y).abs()))
                / scale;
            assert!(e <= 1e-5, "prefix {i}: {e}");
        }
    }

    fn argmax(v: &[f32]) -> u32 {
        let mut b = 0;
        for (i, x) in v.iter().enumerate() {
            if *x > v[b] {
                b = i;
            }
        }
        b as u32
    }

    /// Greedy generation: prefill the prompt, then 24 single-token steps. Returns every logits
    /// vector as raw bits.
    fn generate(m: &DecoderModel<SynthModel>) -> Vec<Vec<u32>> {
        let mut st: Box<dyn State> = m.new_state();
        let mut all = Vec::new();
        let mut l = m.forward(&PROMPT, st.as_mut()).unwrap();
        all.push(l.iter().map(|v| v.to_bits()).collect());
        for _ in 0..24 {
            l = m.forward(&[argmax(&l)], st.as_mut()).unwrap();
            all.push(l.iter().map(|v| v.to_bits()).collect());
        }
        all
    }

    /// GATE: pager on (small capacity, evictions forced) vs off (all resident) is bit-identical.
    #[test]
    fn pager_on_off_logits_bit_identical() {
        let off = moe_model();
        off.expert_store().record_trace(true);
        let want = generate(&off);
        let s_off = off.expert_store().stats();
        assert_eq!(s_off.evictions, 0);
        let trace_text = off.expert_store().trace_text().unwrap();
        let trace = parse_trace(&trace_text).unwrap();
        // 2 layers x (prompt 9 + 24 generated) routing events
        assert_eq!(trace.len(), 2 * (PROMPT.len() + 24));

        for cap in [2usize, 3, 5] {
            for policy in 0..2 {
                let mut m = moe_model();
                let pol: Box<dyn ResidencyPolicy + Send> = if policy == 0 {
                    Box::new(Lru::new())
                } else {
                    Box::new(Ema::new(64))
                };
                m.set_expert_store(ExpertStore::new(cap, pol)).unwrap();
                m.expert_store().record_trace(true);
                let got = generate(&m);
                assert_eq!(got, want, "cap {cap} policy {policy}");
                let s = m.expert_store().stats();
                assert!(s.evictions > 0, "cap {cap}: no evictions forced");
                assert!(m.expert_store().resident_count() <= cap);
                assert!(s.misses > s_off.misses);
                // identical routing regardless of residency
                assert_eq!(m.expert_store().trace_text().unwrap(), trace_text);
                // the store behaves exactly like the replay harness on its own trace
                let mut p: Box<dyn ResidencyPolicy> = if policy == 0 {
                    Box::new(Lru::new())
                } else {
                    Box::new(Ema::new(64))
                };
                let r = cautreo_pager::replay::replay(&trace, cap, p.as_mut());
                assert_eq!((r.accesses, r.misses), (s.accesses, s.misses));
            }
        }
        // report: misses of the recorded routing, EMA-64 vs LRU
        for cap in [2usize, 3, 5, 8] {
            let r = compare(&trace, cap);
            eprintln!(
                "cap {cap}: {} accesses, lru misses {}, ema64 misses {}",
                r[0].1.accesses, r[0].1.misses, r[1].1.misses
            );
        }
    }

    #[test]
    fn capacity_below_top_k_is_rejected() {
        let mut m = moe_model();
        assert!(m
            .set_expert_store(ExpertStore::new(1, Box::new(Lru::new())))
            .is_err());
    }
}
