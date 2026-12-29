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

/// Storage layout of a stacked 3-D expert tensor.
#[derive(Clone, Debug)]
enum StackedLayout {
    Dense { bytes_per_expert: usize },
    Ben(cautreo_kernels::tra::BenHeader),
}

/// A stacked 3-D expert tensor viewed as `n_expert` row-blocks of `[rows, cols]`.
#[derive(Clone, Debug)]
pub struct Stacked {
    info: TensorInfo,
    layout: StackedLayout,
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
        if matches!(t.dtype, DType::Ben(_)) {
            let bytes = src.tensor_bytes(t).map_err(|e| format!("`{name}`: {e}"))?;
            let hdr = cautreo_kernels::tra::BenHeader::parse(bytes, n_exp, rows, cols)
                .map_err(|e| format!("`{name}`: {e}"))?;
            return Ok(Self {
                info: t.clone(),
                layout: StackedLayout::Ben(hdr),
            });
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
            layout: StackedLayout::Dense { bytes_per_expert },
        })
    }

    fn slice<'a>(&self, all: &'a [u8], e: usize) -> &'a [u8] {
        match &self.layout {
            StackedLayout::Dense { bytes_per_expert } => {
                &all[e * bytes_per_expert..(e + 1) * bytes_per_expert]
            }
            StackedLayout::Ben(hdr) => hdr
                .expert_byte_range(all, e)
                .map_or(&[], |(a, b)| &all[a..b]),
        }
    }

    fn ben_header(&self) -> Option<&cautreo_kernels::tra::BenHeader> {
        match &self.layout {
            StackedLayout::Ben(hdr) => Some(hdr),
            StackedLayout::Dense { .. } => None,
        }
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
        self.fetch_inner(src, layer, layer_idx, n_experts, ids, true)
            .map(|(v, _)| v)
    }

    fn fetch_inner(
        &self,
        src: &dyn ModelSource,
        layer: &MoeLayer,
        layer_idx: usize,
        n_experts: usize,
        ids: &[usize],
        advise_miss: bool,
    ) -> Result<(Vec<Arc<Expert>>, Vec<usize>), String> {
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
        let mut missed = Vec::new();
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
                if advise_miss {
                    if let Some(a) = &self.advisor {
                        a(u, true);
                    }
                } else {
                    missed.push(e);
                }
                g.data.insert(u, Arc::new(Expert));
                g.resident.push(u);
            }
            g.policy.on_access(u, tick);
            out.push(g.data[&u].clone());
        }
        Ok((out, missed))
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
    let is_ben = layer.gate.ben_header().is_some()
        && layer.up.ben_header().is_some()
        && layer.down.ben_header().is_some();
    let sp = crate::prof::span(2);
    let (experts, missed) = store.fetch_inner(src, layer, layer_idx, cfg.n_experts, &ids, !is_ben)?;
    drop(sp);
    let sp = crate::prof::span(3);
    out.iter_mut().for_each(|v| *v = 0.0);
    drop(experts);
    let tb = |s: &Stacked| src.tensor_bytes(&s.info).map_err(|er| format!("`{}`: {er}", s.info.name));
    let (gb, ub, db) = (tb(&layer.gate)?, tb(&layer.up)?, tb(&layer.down)?);
    let ib = |t: &TensorInfo| src.tensor_bytes(t).map_err(|er| format!("`{}`: {er}", t.name));
    let k = sel.len();
    if let (Some(gh), Some(uh), Some(dh)) = (
        layer.gate.ben_header(),
        layer.up.ben_header(),
        layer.down.ben_header(),
    ) {
        use cautreo_kernels::tra::{
            ben_expert_down_with_buf, ben_expert_gate_up_group, BenGateUpLut,
        };
        let d_mask = gh.d_mask | uh.d_mask;
        // Phase A prefetch: overlap missed gate/up slices with LUT construction.
        let lut = if !missed.is_empty() {
            let mut pf_gu: Vec<&[u8]> = Vec::with_capacity(missed.len() * 2);
            for &e in &missed {
                pf_gu.push(layer.gate.slice(gb, e));
                pf_gu.push(layer.up.slice(ub, e));
            }
            let _pf_guard = crate::residency::prefetch_begin(&pf_gu);
            BenGateUpLut::build(h, d_mask)
        } else {
            BenGateUpLut::build(h, d_mask)
        };
        // Phase B prefetch: overlap missed down slices with big-core gate/up computation.
        let pf_dn: Vec<&[u8]> = missed.iter().map(|&e| layer.down.slice(db, e)).collect();
        let pf_down = if !pf_dn.is_empty() {
            Some(crate::residency::prefetch_begin(&pf_dn))
        } else {
            None
        };
        let mut gu = vec![0f32; 2 * k * f];
        let g_cnt = f / 32;
        let total_jobs = 2 * k * g_cnt;
        struct Fp(*mut f32);
        // SAFETY: each job writes its own disjoint 32-float group slice.
        unsafe impl Sync for Fp {}
        impl Fp {
            fn at(&self, i: usize) -> *mut f32 {
                self.0.wrapping_add(i)
            }
        }
        let gup = Fp(gu.as_mut_ptr());
        let next = std::sync::atomic::AtomicUsize::new(0);
        let th = be.threads().max(1).min(total_jobs).max(1);
        cautreo_kernels::parallel::run_chunks(th, &|_| loop {
            let j = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if j >= total_jobs {
                break;
            }
            let g = j % g_cnt;
            let slot = j / g_cnt;
            let is_up = slot & 1;
            let i = slot >> 1;
            let e = sel[i].0;
            // SAFETY: slot (i, is_up, g) is uniquely owned by job `j`.
            let dst = unsafe { std::slice::from_raw_parts_mut(gup.at((2 * i + is_up) * f + g * 32), 32) };
            if is_up == 0 {
                ben_expert_gate_up_group(gh, gb, e, g, &lut, dst);
            } else {
                ben_expert_gate_up_group(uh, ub, e, g, &lut, dst);
            }
        });
        drop(pf_down);
        let mut acts = vec![0f32; k * f];
        for i in 0..k {
            let (gt, up) = gu[2 * i * f..(2 * i + 2) * f].split_at_mut(f);
            be.silu_mul(gt, up);
            acts[i * f..(i + 1) * f].copy_from_slice(gt);
        }
        let mut ys = vec![0f32; k * d];
        let ysp = Fp(ys.as_mut_ptr());
        let next_d = std::sync::atomic::AtomicUsize::new(0);
        let th_d = be.threads().max(1).min(k).max(1);
        cautreo_kernels::parallel::run_chunks(th_d, &|_| {
            let mut lut_buf = vec![0u8; 64 + 256 * 32];
            loop {
                let i = next_d.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= k {
                    break;
                }
                let e = sel[i].0;
                // SAFETY: each expert index `i` writes its own disjoint d-float slice.
                let dst = unsafe { std::slice::from_raw_parts_mut(ysp.at(i * d), d) };
                ben_expert_down_with_buf(dh, db, e, &acts[i * f..(i + 1) * f], dst, &mut lut_buf);
            }
        });
        for (i, (_, w)) in sel.iter().enumerate() {
            out.iter_mut()
                .zip(&ys[i * d..(i + 1) * d])
                .for_each(|(o, v)| *o += w * v);
        }
        drop(sp);
        if let Some(sh) = &layer.shared {
            let sd = sh.dim;
            let mut sgu = vec![0f32; 2 * sd + 1];
            let p = sgu.as_mut_ptr();
            let mut jobs = Vec::with_capacity(3);
            jobs.push(cautreo_kernels::MvJob {
                w: WeightView::new(sh.gate.dtype, sd, d, ib(&sh.gate)?).map_err(|e| e.to_string())?,
                x: h,
                y: p,
            });
            jobs.push(cautreo_kernels::MvJob {
                w: WeightView::new(sh.up.dtype, sd, d, ib(&sh.up)?).map_err(|e| e.to_string())?,
                x: h,
                y: unsafe { p.add(sd) },
            });
            if let Some(t) = &sh.inp {
                jobs.push(cautreo_kernels::MvJob {
                    w: WeightView::new(t.dtype, 1, d, ib(t)?).map_err(|e| e.to_string())?,
                    x: h,
                    y: unsafe { p.add(2 * sd) },
                });
            }
            // SAFETY: disjoint slices of `sgu`.
            unsafe { be.matvec_many(&jobs) };
            let (gt, up) = sgu[..2 * sd].split_at_mut(sd);
            be.silu_mul(gt, up);
            let mut shy = vec![0f32; d];
            let wdown = WeightView::new(sh.down.dtype, d, sd, ib(&sh.down)?)
                .map_err(|e| e.to_string())?;
            be.matvec(&wdown, gt, &mut shy);
            let scale = if sh.inp.is_some() {
                1.0 / (1.0 + (-sgu[2 * sd]).exp())
            } else {
                1.0
            };
            out.iter_mut()
                .zip(&shy)
                .for_each(|(o, v)| *o += scale * v);
        }
        return Ok(());
    }
    let view = |s: &Stacked, all, e, r, c| WeightView::new(s.info.dtype, r, c, s.slice(all, e)).map_err(|er| er.to_string());
    let sd = layer.shared.as_ref().map_or(0, |s| s.dim);
    // phase A: every projection of `h` (gate/up of the k experts, shared gate/up/inp), one dispatch
    let mut gu = vec![0f32; 2 * k * f + 2 * sd + 1];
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
        acts.extend_from_slice(gt);
    }
    if sd > 0 {
        let o = 2 * k * f;
        let (gt, up) = gu[o..o + 2 * sd].split_at_mut(sd);
        be.silu_mul(gt, up);
        acts.extend_from_slice(gt);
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
    let is_ben = layer.gate.ben_header().is_some()
        && layer.up.ben_header().is_some()
        && layer.down.ben_header().is_some();
    let mut missed_all: Vec<usize> = Vec::new();
    for sel in &sels {
        let ids: Vec<usize> = sel.iter().map(|(e, _)| *e).collect();
        let (exp, missed) = store.fetch_inner(src, layer, layer_idx, ne, &ids, !is_ben)?;
        drop(exp);
        if is_ben {
            missed_all.extend(missed);
        }
    }
    if is_ben {
        missed_all.sort_unstable();
        missed_all.dedup();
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
    let mut done_par = false;
    if let (Some(gh), Some(uh), Some(dh)) = (
        layer.gate.ben_header(),
        layer.up.ben_header(),
        layer.down.ben_header(),
    ) {
        use cautreo_kernels::tra::{
            ben_expert_gate_up_group, BenGateUpLut,
        };
        let d_mask = gh.d_mask | uh.d_mask;
        let luts: Vec<BenGateUpLut> = if !missed_all.is_empty() {
            let mut pf_slices: Vec<&[u8]> = Vec::with_capacity(missed_all.len() * 3);
            for &e in &missed_all {
                pf_slices.push(layer.gate.slice(gb, e));
                pf_slices.push(layer.up.slice(ub, e));
                pf_slices.push(layer.down.slice(db, e));
            }
            let _pf_guard = crate::residency::prefetch_begin(&pf_slices);
            (0..n)
                .map(|t| BenGateUpLut::build(&h[t * d..(t + 1) * d], d_mask))
                .collect()
        } else {
            (0..n)
                .map(|t| BenGateUpLut::build(&h[t * d..(t + 1) * d], d_mask))
                .collect()
        };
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
        let th = be.threads().max(1).min(order.len()).max(1);
        let g_cnt = f / 32;
        cautreo_kernels::parallel::run_chunks(th, &|_| {
            let mut gt = vec![0f32; f];
            let mut up = vec![0f32; f];
            let mut dn = vec![0f32; d];
            let mut lut_buf = vec![0u8; 64 + 256 * 32];
            loop {
                let j = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(&e) = order.get(j) else { break };
                for &(t, i) in &users[e] {
                    let lut = &luts[t];
                    for grp in 0..g_cnt {
                        ben_expert_gate_up_group(gh, gb, e, grp, lut, &mut gt[grp * 32..(grp + 1) * 32]);
                        ben_expert_gate_up_group(uh, ub, e, grp, lut, &mut up[grp * 32..(grp + 1) * 32]);
                    }
                    be.silu_mul(&mut gt, &up);
                    cautreo_kernels::tra::ben_expert_down_with_buf(dh, db, e, &gt, &mut dn, &mut lut_buf);
                    // SAFETY: slot (t, i) belongs exclusively to expert `e`.
                    let dst = unsafe { std::slice::from_raw_parts_mut(yp.at((t * k + i) * d), d) };
                    dst.copy_from_slice(&dn);
                }
            }
        });
        done_par = true;
    } else if be.kquant_mode() == Some(false)
        && kq(layer.gate.info.dtype)
        && kq(layer.up.info.dtype)
        && kq(layer.down.info.dtype)
        && std::env::var("CAUTREO_MOE_PAR").as_deref() != Ok("0")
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
                let r = (|| -> Result<(), String> {
                    let (vg, vu, vd) = (view(&layer.gate, gb, e, f, d)?, view(&layer.up, ub, e, f, d)?, view(&layer.down, db, e, d, f)?);
                    // SAFETY: g/u/dn hold m rows of f/f/d floats, owned by this worker.
                    unsafe {
                        cautreo_kernels::kquant::matmul(&vg, &xs, m, g.as_mut_ptr(), f, false);
                        cautreo_kernels::kquant::matmul(&vu, &xs, m, u.as_mut_ptr(), f, false);
                    }
                    for r in 0..m {
                        be.silu_mul(&mut g[r * f..(r + 1) * f], &u[r * f..(r + 1) * f]);
                    }
                    // SAFETY: as above.
                    unsafe { cautreo_kernels::kquant::matmul(&vd, &g, m, dn.as_mut_ptr(), d, false) };
                    Ok(())
                })();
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
        if let Some(e) = err.into_inner().unwrap_or_else(|p| p.into_inner()) {
            return Err(e);
        }
        done_par = true;
    }
    let mv_max: usize = if done_par { usize::MAX } else { std::env::var("CAUTREO_MOE_MV").ok().and_then(|v| v.parse().ok()).unwrap_or(4) };
    let small: Vec<(usize, usize, usize)> = users
        .iter()
        .enumerate()
        .filter(|(_, us)| !us.is_empty() && us.len() <= mv_max)
        .flat_map(|(e, us)| us.iter().map(move |(t, i)| (e, *t, *i)))
        .collect();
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
            let (a, b) = gu[2 * j * f..(2 * j + 2) * f].split_at_mut(f);
            be.silu_mul(a, b);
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
        mm(&view(&layer.down, db, e, d, f)?, &g, m, &mut dn);
        for (r, (t, i)) in us.iter().enumerate() {
            ys[(t * k + i) * d..(t * k + i + 1) * d].copy_from_slice(&dn[r * d..(r + 1) * d]);
        }
    }
    let ib = |t: &TensorInfo| src.tensor_bytes(t).map_err(|er| format!("`{}`: {er}", t.name));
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
        shy = vec![0f32; n * d];
        mm(&WeightView::new(sh.down.dtype, d, sd, ib(&sh.down)?).map_err(|e| e.to_string())?, &sg, n, &mut shy);
    }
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
