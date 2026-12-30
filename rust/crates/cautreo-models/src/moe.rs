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
use cautreo_kernels::expk::Pack;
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
    /// Dtype of the bytes `all` returns (`info.dtype`, or the EX layout after `repack_ex`).
    dt: DType,
    ex: Option<Arc<HugeBuf>>,
    /// Index of a `BEN` tensor: its experts differ in size, so `bytes_per_expert` is 0.
    ben: Option<Arc<doc_nen::ben::Experts>>,
}

/// Zeroed heap buffer on a 2 MB boundary, with transparent huge pages asked for on Linux (the
/// experts are read at RAM speed: 4 KB pages would cost a TLB miss every 40 cache lines).
pub struct HugeBuf {
    p: std::ptr::NonNull<u8>,
    len: usize,
}
// SAFETY: plain owned bytes; shared access is read-only.
unsafe impl Send for HugeBuf {}
unsafe impl Sync for HugeBuf {}
impl HugeBuf {
    const ALIGN: usize = 2 << 20;
    fn layout(len: usize) -> std::alloc::Layout {
        std::alloc::Layout::from_size_align(len.max(1), Self::ALIGN).expect("layout")
    }
    fn new(len: usize) -> Result<Self, String> {
        // SAFETY: non-zero size.
        let p = unsafe { std::alloc::alloc_zeroed(Self::layout(len)) };
        let p = std::ptr::NonNull::new(p).ok_or_else(|| format!("no memory for {len} bytes of experts"))?;
        crate::residency::huge_pages(p.as_ptr(), len);
        Ok(Self { p, len })
    }
}
impl std::ops::Deref for HugeBuf {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        // SAFETY: `len` initialised (zeroed) bytes owned by self.
        unsafe { std::slice::from_raw_parts(self.p.as_ptr(), self.len) }
    }
}
impl Drop for HugeBuf {
    fn drop(&mut self) {
        // SAFETY: allocated in `new` with the same layout.
        unsafe { std::alloc::dealloc(self.p.as_ptr(), Self::layout(self.len)) }
    }
}
impl std::fmt::Debug for HugeBuf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HugeBuf({})", self.len)
    }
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
            let ix = doc_nen::ben::Experts::parse(bytes, n_exp, rows, cols).map_err(|e| format!("`{name}`: {e}"))?;
            return Ok(Self { info: t.clone(), bytes_per_expert: 0, dt: t.dtype, ex: None, ben: Some(Arc::new(ix)) });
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
            dt: t.dtype,
            ex: None,
            ben: None,
        })
    }

    /// All experts' bytes, in layout `self.dt`.
    fn all<'a>(&'a self, src: &'a dyn ModelSource) -> Result<&'a [u8], String> {
        match &self.ex {
            Some(b) => Ok(b),
            None => src.tensor_bytes(&self.info).map_err(|e| format!("`{}`: {e}", self.info.name)),
        }
    }

    /// Bytes this tensor needs in its EX layout (0: it has none).
    fn ex_bytes(&self, pk: Pack) -> usize {
        pk.target(self.info.dtype).map_or(0, |t| self.info.shape.iter().product::<usize>() / 256 * t.block_bytes())
    }

    /// Re-lays every expert into the EX layout (same weight values, see `cautreo_kernels::expk`)
    /// on `th` threads. `rows x cols` is one expert.
    fn repack_ex(&mut self, src: &dyn ModelSource, rows: usize, cols: usize, pk: Pack, th: usize, drop_src: bool) -> Result<(), String> {
        let Some(dt) = pk.target(self.info.dtype) else { return Ok(()) };
        let all = src.tensor_bytes(&self.info).map_err(|e| format!("`{}`: {e}", self.info.name))?;
        let ne = all.len() / self.bytes_per_expert;
        let one = dt.bytes_for(cols).ok_or("EX cols")? * rows;
        let buf = HugeBuf::new(ne * one)?;
        struct P(*mut u8);
        // SAFETY: every expert's byte range is written by one chunk only.
        unsafe impl Sync for P {}
        impl P {
            fn at(&self, i: usize) -> *mut u8 {
                self.0.wrapping_add(i)
            }
        }
        let p = P(buf.p.as_ptr());
        let next = std::sync::atomic::AtomicUsize::new(0);
        let err = Mutex::new(None::<String>);
        cautreo_kernels::parallel::run_chunks(th.max(1), &|_| loop {
            let e = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if e >= ne {
                break;
            }
            // SAFETY: expert e's range, inside the buffer, written once.
            let out = unsafe { std::slice::from_raw_parts_mut(p.at(e * one), one) };
            let r = WeightView::new(self.info.dtype, rows, cols, self.slice(all, e))
                .map_err(|e| e.to_string())
                .and_then(|v| cautreo_kernels::expk::repack(&v, dt, out));
            if let Err(m) = r {
                *err.lock().unwrap_or_else(|p| p.into_inner()) = Some(m);
                break;
            }
        });
        if let Some(e) = err.into_inner().unwrap_or_else(|p| p.into_inner()) {
            return Err(format!("`{}`: {e}", self.info.name));
        }
        // the file's copy is not read again: let the OS drop it first
        if drop_src {
            crate::residency::advise(all, crate::residency::Advice::PageOut);
        }
        self.dt = dt;
        self.bytes_per_expert = one;
        self.ex = Some(Arc::new(buf));
        Ok(())
    }

    fn slice<'a>(&self, all: &'a [u8], e: usize) -> &'a [u8] {
        match &self.ben {
            Some(ix) => ix.byte_range(e).map_or(&[], |r| &all[r]),
            None => &all[e * self.bytes_per_expert..(e + 1) * self.bytes_per_expert],
        }
    }

    fn ben<'a>(&'a self, bytes: &'a [u8]) -> Option<doc_nen::ben::Mat<'a>> {
        self.ben.as_deref().map(|index| doc_nen::ben::Mat { index, bytes })
    }
}

/// Always-resident shared expert(s) (fused) with optional sigmoid gate.
#[derive(Clone, Debug)]
struct Shared {
    /// gate, up, down in 8-row tiles (`tile_shared`)
    tiled: [Option<(DType, Arc<HugeBuf>)>; 3],
    gate: TensorInfo,
    up: TensorInfo,
    down: TensorInfo,
    inp: Option<TensorInfo>,
    dim: usize,
}

impl Shared {
    /// Views of gate, up and down: tiled when `tile_shared` ran, else as in the file.
    fn views<'a>(&'a self, src: &'a dyn ModelSource) -> Result<[WeightView<'a>; 3], String> {
        let v = |i: usize, t: &'a TensorInfo| {
            let (dt, b) = match &self.tiled[i] {
                Some((dt, b)) => (*dt, &b[..]),
                None => (t.dtype, src.tensor_bytes(t).map_err(|e| format!("`{}`: {e}", t.name))?),
            };
            WeightView::new(dt, t.shape[0], t.shape[1], b).map_err(|e| format!("`{}`: {e}", t.name))
        };
        Ok([v(0, &self.gate)?, v(1, &self.up)?, v(2, &self.down)?])
    }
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

/// One matrix re-laid as `to` (an EX / ED layout) on `th` threads.
pub(crate) fn repack_rows(b: &[u8], from: DType, to: DType, rows: usize, cols: usize, th: usize) -> Result<HugeBuf, String> {
    const BAND: usize = 64;
    let (sb, db) = (from.bytes_for(cols).ok_or("cols")?, to.bytes_for(cols).ok_or("cols")?);
    if b.len() != rows * sb {
        return Err("byte length".into());
    }
    let buf = HugeBuf::new(rows * db)?;
    let p = buf.p.as_ptr() as usize;
    let next = std::sync::atomic::AtomicUsize::new(0);
    let err = Mutex::new(None::<String>);
    cautreo_kernels::parallel::run_chunks(th.max(1), &|_| loop {
        let r = next.fetch_add(BAND, std::sync::atomic::Ordering::Relaxed);
        if r >= rows {
            break;
        }
        let e = (r + BAND).min(rows);
        // SAFETY: rows r..e of the buffer belong to this step only.
        let out = unsafe { std::slice::from_raw_parts_mut((p as *mut u8).add(r * db), (e - r) * db) };
        let v = WeightView { dtype: from, rows: e - r, cols, bytes: &b[r * sb..e * sb] };
        if let Err(m) = cautreo_kernels::expk::repack(&v, to, out) {
            *err.lock().unwrap_or_else(|p| p.into_inner()) = Some(m);
        }
    });
    match err.into_inner().unwrap_or_else(|p| p.into_inner()) {
        Some(e) => Err(e),
        None => Ok(buf),
    }
}

/// Times one native tensor in the layouts `a` and `b` (every expert once, all threads, one
/// token, best of 3) and returns the faster one.
fn faster_ex(s: &Stacked, src: &dyn ModelSource, rows: usize, cols: usize, a: Pack, b: Pack, th: usize) -> Result<DType, String> {
    let d = s.info.dtype;
    let (Some(da), Some(db)) = (a.target(d), b.target(d)) else { return Err("no EX layout".into()) };
    let xs: Vec<f32> = (0..cols).map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0).collect();
    let mut xq = cautreo_kernels::kquant::XQ8K::default();
    xq.quantize(&xs, 1);
    let mut packed = Vec::new();
    for p in [a, b] {
        let mut c = s.clone();
        c.repack_ex(src, rows, cols, p, th, false)?;
        packed.push(c);
    }
    let mut best = [f64::MAX; 2];
    for _ in 0..3 {
        for (k, c) in packed.iter().enumerate() {
            let all = c.all(src)?;
            let ne = all.len() / c.bytes_per_expert;
            let next = std::sync::atomic::AtomicUsize::new(0);
            let t0 = std::time::Instant::now();
            cautreo_kernels::parallel::run_chunks(th.max(1), &|_| {
                let mut y = vec![0f32; rows];
                loop {
                    let e = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if e >= ne {
                        break;
                    }
                    if let Ok(w) = WeightView::new(c.dt, rows, cols, c.slice(all, e)) {
                        // SAFETY: y holds one row of `rows` floats.
                        unsafe { cautreo_kernels::kquant::matmul_q(&w, &xq, 1, y.as_mut_ptr(), rows, false) };
                    }
                    std::hint::black_box(&y);
                }
            });
            best[k] = best[k].min(t0.elapsed().as_secs_f64());
        }
    }
    Ok(if best[0] <= best[1] { da } else { db })
}

/// Picks, per native type present in `layers`, the EX layout that is faster on this machine.
pub fn choose_ex(layers: &[&MoeLayer], src: &dyn ModelSource, f: usize, d: usize, th: usize) -> Result<Pack, String> {
    let mut pk = Pack::FAST;
    for dt in [DType::IQ1S, DType::IQ2XXS, DType::IQ2XS] {
        let hit = layers.iter().find_map(|l| {
            [(&l.gate, f, d), (&l.up, f, d), (&l.down, d, f)].into_iter().find(|(s, _, _)| s.info.dtype == dt)
        });
        if let Some((s, r, c)) = hit {
            pk.set(dt, faster_ex(s, src, r, c, Pack::FAST, Pack::SMALL, th)?);
        }
    }
    Ok(pk)
}

impl MoeLayer {
    /// Extra anonymous RAM `repack_ex` would use for this layer.
    pub fn ex_bytes(&self, pk: Pack) -> usize {
        self.gate.ex_bytes(pk) + self.up.ex_bytes(pk) + self.down.ex_bytes(pk)
    }

    /// Re-lays the Q4_K / Q5_K matrices of the shared expert in 8-row tiles (same bits out).
    pub fn tile_shared(&mut self, src: &dyn ModelSource, th: usize) -> Result<(), String> {
        let Some(sh) = &mut self.shared else { return Ok(()) };
        for (t, slot) in [&sh.gate, &sh.up, &sh.down].into_iter().zip(&mut sh.tiled) {
            let (rows, cols) = (t.shape[0], t.shape[1]);
            let Some(dt) = Pack::FAST.target(t.dtype) else { continue };
            if rows % cautreo_kernels::expk::TILE != 0 || cols % 256 != 0 {
                continue;
            }
            let b = src.tensor_bytes(t).map_err(|e| format!("`{}`: {e}", t.name))?;
            *slot = Some((dt, Arc::new(repack_rows(b, t.dtype, dt, rows, cols, th).map_err(|e| format!("`{}`: {e}", t.name))?)));
            crate::residency::advise(b, crate::residency::Advice::PageOut);
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn untile_shared(&mut self) {
        if let Some(sh) = &mut self.shared {
            sh.tiled = Default::default();
        }
    }

    /// Re-lays the layer's experts into the EX layouts (tensors without one stay as they are).
    pub fn repack_ex(&mut self, src: &dyn ModelSource, f: usize, d: usize, pk: Pack, th: usize) -> Result<(), String> {
        self.gate.repack_ex(src, f, d, pk, th, true)?;
        self.up.repack_ex(src, f, d, pk, th, true)?;
        self.down.repack_ex(src, d, f, pk, th, true)
    }

    /// The bytes of expert `e` (gate, up, down) in `src`.
    pub fn expert_slices<'a>(&'a self, src: &'a dyn ModelSource, e: usize) -> Result<[&'a [u8]; 3], String> {
        let tb = |s: &'a Stacked| s.all(src);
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
        if [&gate, &up, &down].iter().any(|s| s.ben.is_some()) && [&gate, &up, &down].iter().any(|s| s.ben.is_none()) {
            return Err(format!("layer {layer}: BEN experts mixed with other types"));
        }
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
                tiled: [None, None, None],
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
    /// Bytes of `resident` (byte budget only).
    used: u64,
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
    /// Byte budget and the bytes of every unit; replaces `capacity`.
    bytes: Option<(u64, Vec<u64>)>,
    inner: Mutex<Inner>,
    advisor: Option<Advisor>,
}

impl ExpertStore {
    /// `capacity` is counted in experts (over all layers). Must be >= the model's `top_k`
    /// (checked when installed in a decoder).
    pub fn new(capacity: usize, policy: Box<dyn ResidencyPolicy + Send>) -> Self {
        Self {
            capacity,
            bytes: None,
            inner: Mutex::new(Inner {
                policy,
                resident: Vec::new(),
                used: 0,
                data: HashMap::new(),
                tick: 0,
                stats: StoreStats::default(),
                trace: None,
            }),
            advisor: None,
        }
    }

    /// Bounded by bytes: `sizes[unit]` is what unit `unit` keeps in RAM. Experts differ a lot in
    /// size in the BEN files, so a count would not bound the bytes. Units without bytes are free.
    /// The experts of one token always fit, whatever the budget.
    pub fn with_budget(budget: u64, sizes: Vec<u64>, policy: Box<dyn ResidencyPolicy + Send>) -> Self {
        Self { bytes: Some((budget, sizes)), ..Self::new(usize::MAX, policy) }
    }

    /// Bytes of the resident experts (byte budget only).
    pub fn resident_bytes(&self) -> u64 {
        self.inner.lock().map_or(0, |g| g.used)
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
                let size = |u: UnitId| self.bytes.as_ref().map_or(0, |(_, s)| s.get(u as usize).copied().unwrap_or(0));
                if self.bytes.is_some() && size(u) == 0 {
                    out.push(Arc::new(Expert)); // nothing stored, nothing to keep
                    continue;
                }
                g.stats.misses += 1;
                while match &self.bytes {
                    Some((budget, _)) => g.used + size(u) > *budget,
                    None => g.resident.len() >= self.capacity,
                } {
                    let v = g.policy.victims(&g.resident, 1, &units);
                    let v = match v.first() {
                        Some(v) => *v,
                        None if self.bytes.is_some() => break,
                        None => return Err("residency policy returned no victim (capacity too small)".into()),
                    };
                    g.resident.retain(|r| *r != v);
                    g.used -= size(v);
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
                g.used += size(u);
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
    if layer.gate.ben.is_some() {
        return moe_ffn_batch(be, src, store, cfg, layer, layer_idx, 1, h, out);
    }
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
    let (gb, ub, db) = (layer.gate.all(src)?, layer.up.all(src)?, layer.down.all(src)?);
    let view = |s: &Stacked, all, e, r, c| WeightView::new(s.dt, r, c, s.slice(all, e)).map_err(|er| er.to_string());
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
            let [wg, wu, _] = sh.views(src)?;
            jobs.push(cautreo_kernels::MvJob { w: wg, x: h, y: unsafe { p.add(o) } });
            jobs.push(cautreo_kernels::MvJob { w: wu, x: h, y: unsafe { p.add(o + sd) } });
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
            jobs.push(cautreo_kernels::MvJob { w: sh.views(src)?[2], x: &acts[k * f..], y: unsafe { p.add(k * d) } });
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
    let (gb, ub, db) = (layer.gate.all(src)?, layer.up.all(src)?, layer.down.all(src)?);
    let view = |s: &Stacked, all, e, r, c| WeightView::new(s.dt, r, c, s.slice(all, e)).map_err(|er| er.to_string());
    let mut ys = vec![0f32; n * k * d];
    if let (Some(gate), Some(up), Some(down)) = (layer.gate.ben(gb), layer.up.ben(ub), layer.down.ben(db)) {
        let ex = doc_nen::ben::Exec {
            cpu: doc_nen::ben::Cpu::detect(),
            threads: be.threads().max(1),
            run: &|n, f| cautreo_kernels::parallel::run_chunks(n, f),
            act: &|g, u| be.silu_mul(g, u),
        };
        let picks: Vec<(usize, usize)> = sels.iter().enumerate().flat_map(|(t, s)| s.iter().map(move |(e, _)| (t, *e))).collect();
        doc_nen::ben::route(&ex, gate, up, down, &picks, h, &mut ys).map_err(|e| format!("layer {layer_idx}: {e}"))?;
        // `ys` is complete: nothing is left for the row kernels below
        users.iter_mut().for_each(Vec::clear);
    }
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
    // Fine banded work-stealing (`CAUTREO_MOE_FINE=0` restores the one-job-per-expert loop):
    // each expert's gate/up and down are split into row bands so the pool's tail is a band, not
    // a whole expert. Rows are independent in the kernel, so the values are bit-identical.
    // Only for decode-sized batches (`n <= CAUTREO_MOE_FINE_MAX`, default 8): prefill already
    // has long per-expert jobs, and banding there only adds per-band quantise/copy work.
    let fine_max = env_once!(usize, std::env::var("CAUTREO_MOE_FINE_MAX").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(8));
    let fine_on = env_once!(bool, std::env::var("CAUTREO_MOE_FINE").as_deref() != Ok("0")) && n <= fine_max && n > 0;
    let _sp2e = crate::prof::span2(9);
    if fine_on
        && group_on
        && be.kquant_mode() == Some(false)
        && kq(layer.gate.dt)
        && kq(layer.up.dt)
        && kq(layer.down.dt)
        && std::env::var("CAUTREO_MOE_PAR").as_deref() != Ok("0")
    {
        let mut order: Vec<usize> = (0..ne).filter(|&e| !users[e].is_empty()).collect();
        order.sort_by_key(|&e| std::cmp::Reverse(users[e].len()));
        struct Ej {
            e: usize,
            m: usize,
            xoff: usize,
            goff: usize,
            aoff: usize,
        }
        let mut ej: Vec<Ej> = Vec::with_capacity(order.len());
        let (mut xoff, mut goff, mut aoff) = (0usize, 0usize, 0usize);
        for &e in &order {
            let m = users[e].len();
            ej.push(Ej { e, m, xoff, goff, aoff });
            xoff += m * d;
            goff += 2 * m * f;
            aoff += m * f;
        }
        // x: the activation rows of every expert (also reused as the down output buffer after
        // phase A); gbu: gate+up rows; acts: silu(gate)*up rows.
        let mut xall = vec![0f32; xoff];
        for j in &ej {
            for (r, &(t, _)) in users[j.e].iter().enumerate() {
                xall[j.xoff + r * d..j.xoff + (r + 1) * d].copy_from_slice(&h[t * d..(t + 1) * d]);
            }
        }
        let mut gbu = vec![0f32; goff];
        let mut acts = vec![0f32; aoff];
        let band = |name: &str, def: usize| -> usize {
            std::env::var(name).ok().and_then(|v| v.parse::<usize>().ok()).filter(|&v| v > 0).unwrap_or(def)
        };
        let band_gu = band("CAUTREO_MOE_BAND_GU", 128);
        let band_dn = band("CAUTREO_MOE_BAND_DN", 512);
        let mut items_gu: Vec<(usize, usize, usize)> = Vec::new();
        for (i, _) in ej.iter().enumerate() {
            let mut lo = 0;
            while lo < f {
                let hi = (lo + band_gu).min(f);
                items_gu.push((i, lo, hi));
                lo = hi;
            }
        }
        let mut items_dn: Vec<(usize, usize, usize)> = Vec::new();
        for (i, _) in ej.iter().enumerate() {
            let mut lo = 0;
            while lo < d {
                let hi = (lo + band_dn).min(d);
                items_dn.push((i, lo, hi));
                lo = hi;
            }
        }
        struct Yp(*mut f32);
        // SAFETY: every (token, choice) slot of `ys` is written by exactly one expert item.
        unsafe impl Sync for Yp {}
        impl Yp {
            fn at(&self, i: usize) -> *mut f32 {
                self.0.wrapping_add(i)
            }
        }
        let yp = Yp(ys.as_mut_ptr());
        // Quantise every expert's activation rows once per phase (the same values each band
        // would compute on its own), then let the row bands read the shared buffer.
        let mut xq = cautreo_kernels::kquant::XQ8K::default();
        struct Ptrs {
            gbu: *mut f32,
            xall: *mut f32,
        }
        // SAFETY: each item writes a disjoint row band of its expert's buffers; the caller waits
        // for all items of a phase before the buffers are read again.
        unsafe impl Sync for Ptrs {}
        impl Ptrs {
            fn g(&self, i: usize) -> *mut f32 {
                self.gbu.wrapping_add(i)
            }
            fn x(&self, i: usize) -> *mut f32 {
                self.xall.wrapping_add(i)
            }
        }
        let ptrs = Ptrs { gbu: gbu.as_mut_ptr(), xall: xall.as_mut_ptr() };
        let err = std::sync::Mutex::new(None::<String>);
        let tp = std::time::Instant::now();
        let mp = cautreo_kernels::mprof::on();
        let mut busy_acc = 0u64;
        let th_all = be.threads().max(1);
        if mp {
            cautreo_kernels::mprof::PAR_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            cautreo_kernels::mprof::PAR_JOBS.fetch_add((items_gu.len() + items_dn.len()) as u64, std::sync::atomic::Ordering::Relaxed);
        }
        // ---- phase A: gate/up ----
        let xq_tokens = xoff / d;
        cautreo_kernels::kquant::quantize_par(&mut xq, &xall, xq_tokens, th_all);
        {
            let next = std::sync::atomic::AtomicUsize::new(0);
            let th = th_all.min(items_gu.len()).max(1);
            let ph_t0 = if mp { Some(std::time::Instant::now()) } else { None };
            if mp {
                cautreo_kernels::mprof::PAR_TH.fetch_add(th as u64, std::sync::atomic::Ordering::Relaxed);
                busy_acc = cautreo_kernels::mprof::CHUNK_BUSY_NS.load(std::sync::atomic::Ordering::Relaxed);
            }
            let xq = &xq;
            cautreo_kernels::parallel::run_chunks(th, &|_| {
                loop {
                    let wk = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&(i, lo, hi)) = items_gu.get(wk) else { break };
                    let j = &ej[i];
                    let (e, m) = (j.e, j.m);
                    let r = (|| -> Result<(), String> {
                        let vg = view(&layer.gate, gb, e, f, d)?;
                        let vu = view(&layer.up, ub, e, f, d)?;
                        // gate and up can have different dtypes, so different row sizes
                        let (rb, rbu) = (vg.row_bytes(), vu.row_bytes());
                        let sub_g = WeightView { dtype: vg.dtype, rows: hi - lo, cols: d, bytes: &vg.bytes[lo * rb..hi * rb] };
                        let sub_u = WeightView { dtype: vu.dtype, rows: hi - lo, cols: d, bytes: &vu.bytes[lo * rbu..hi * rbu] };
                        let t0 = if mp { Some(std::time::Instant::now()) } else { None };
                        // SAFETY: rows [lo, hi) of this expert's gate/up are written by this item
                        // only (items partition the row range); tokens [tok0, tok0+m) of `xq`
                        // hold this expert's activation rows.
                        let tok0 = j.xoff / d;
                        unsafe {
                            cautreo_kernels::kquant::matmul_q_at(&sub_g, xq, tok0, m, ptrs.g(j.goff + lo), f, false);
                            cautreo_kernels::kquant::matmul_q_at(&sub_u, xq, tok0, m, ptrs.g(j.goff + m * f + lo), f, false);
                        }
                        if let Some(t) = t0 {
                            let ns = t.elapsed().as_nanos() as u64;
                            cautreo_kernels::mprof::tl_gu_add(ns, 3);
                            cautreo_kernels::mprof::tl_dt_add(ns, cautreo_kernels::mprof::dt_tag(vg.dtype));
                        }
                        Ok(())
                    })();
                    if let Err(e) = r {
                        *err.lock().unwrap_or_else(|p| p.into_inner()) = Some(e);
                        break;
                    }
                }
            });
            if let Some(t0) = ph_t0 {
                // phase tail: threads * wall - busy, i.e. idle time at the end of this phase
                let wall = t0.elapsed().as_nanos() as u64;
                let busy = cautreo_kernels::mprof::CHUNK_BUSY_NS.load(std::sync::atomic::Ordering::Relaxed).saturating_sub(busy_acc);
                let cap = wall * th as u64;
                let tail = cap.saturating_sub(busy);
                cautreo_kernels::mprof::PHASE_TAIL_NS.fetch_add(tail, std::sync::atomic::Ordering::Relaxed);
                cautreo_kernels::mprof::PHASE_TAIL_A_NS.fetch_add(tail, std::sync::atomic::Ordering::Relaxed);
                cautreo_kernels::mprof::PHASE_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        if let Some(e) = err.lock().unwrap_or_else(|p| p.into_inner()).take() {
            return Err(e);
        }
        // silu(gate)*up per expert (cheap: k*m*f floats)
        for j in &ej {
            let m = j.m;
            let (g, u) = gbu[j.goff..j.goff + 2 * m * f].split_at_mut(m * f);
            for r in 0..m {
                be.silu_mul(&mut g[r * f..(r + 1) * f], &u[r * f..(r + 1) * f]);
            }
            crate::ffn_probe::hist_rows(layer_idx, 0, m, f, g);
            crate::ffn_probe::nskip_rows(m, f, g);
            acts[j.aoff..j.aoff + m * f].copy_from_slice(g);
        }
        // ---- phase B: down ----
        let aq_tokens = aoff / f;
        cautreo_kernels::kquant::quantize_par(&mut xq, &acts, aq_tokens, th_all);
        {
            let next = std::sync::atomic::AtomicUsize::new(0);
            let th = th_all.min(items_dn.len()).max(1);
            let ph_t0 = if mp { Some(std::time::Instant::now()) } else { None };
            let busy_b = if mp { cautreo_kernels::mprof::CHUNK_BUSY_NS.load(std::sync::atomic::Ordering::Relaxed) } else { 0 };
            if mp {
                cautreo_kernels::mprof::PAR_TH.fetch_add(th as u64, std::sync::atomic::Ordering::Relaxed);
            }
            let xq = &xq;
            cautreo_kernels::parallel::run_chunks(th, &|_| {
                loop {
                    let wk = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&(i, lo, hi)) = items_dn.get(wk) else { break };
                    let j = &ej[i];
                    let (e, m) = (j.e, j.m);
                    let r = (|| -> Result<(), String> {
                        let vd = view(&layer.down, db, e, d, f)?;
                        let rb = vd.row_bytes();
                        let sub = WeightView { dtype: vd.dtype, rows: hi - lo, cols: f, bytes: &vd.bytes[lo * rb..hi * rb] };
                        let t0 = if mp { Some(std::time::Instant::now()) } else { None };
                        // SAFETY: rows [lo, hi) of this expert's down output are written by this
                        // item only; tokens [tok0, tok0+m) of `xq` hold its silu(gate)*up rows.
                        let tok0 = j.aoff / f;
                        unsafe {
                            cautreo_kernels::kquant::matmul_q_at(&sub, xq, tok0, m, ptrs.x(j.xoff + lo), d, false);
                        }
                        if let Some(t) = t0 {
                            let ns = t.elapsed().as_nanos() as u64;
                            cautreo_kernels::mprof::tl_gu_add(ns, 1);
                            cautreo_kernels::mprof::tl_dt_add(ns, cautreo_kernels::mprof::dt_tag(vd.dtype));
                        }
                        // copy this band's rows into every (token, choice) slot of the expert
                        for (rr, &(t, ii)) in users[e].iter().enumerate() {
                            // SAFETY: slot (t, ii) belongs to this expert only, and rows
                            // [lo, hi) of it are written by this item only.
                            let dst = unsafe { std::slice::from_raw_parts_mut(yp.at((t * k + ii) * d + lo), hi - lo) };
                            dst.copy_from_slice(&xall[j.xoff + rr * d + lo..j.xoff + rr * d + hi]);
                        }
                        Ok(())
                    })();
                    if let Err(e) = r {
                        *err.lock().unwrap_or_else(|p| p.into_inner()) = Some(e);
                        break;
                    }
                }
            });
            if let Some(t0) = ph_t0 {
                let wall = t0.elapsed().as_nanos() as u64;
                let busy = cautreo_kernels::mprof::CHUNK_BUSY_NS.load(std::sync::atomic::Ordering::Relaxed).saturating_sub(busy_b);
                let tail = (wall * th as u64).saturating_sub(busy);
                cautreo_kernels::mprof::PHASE_TAIL_NS.fetch_add(tail, std::sync::atomic::Ordering::Relaxed);
                cautreo_kernels::mprof::PHASE_TAIL_B_NS.fetch_add(tail, std::sync::atomic::Ordering::Relaxed);
                cautreo_kernels::mprof::PHASE_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        stats::T_PAR.fetch_add(tp.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        if mp {
            let wall = tp.elapsed().as_nanos() as u64;
            let work = cautreo_kernels::mprof::CHUNK_BUSY_NS.load(std::sync::atomic::Ordering::Relaxed).saturating_sub(busy_acc);
            cautreo_kernels::mprof::PAR_WALL_NS.fetch_add(wall, std::sync::atomic::Ordering::Relaxed);
            cautreo_kernels::mprof::PAR_CAPACITY_NS.fetch_add(wall * th_all as u64, std::sync::atomic::Ordering::Relaxed);
            cautreo_kernels::mprof::PAR_WORK_NS.fetch_add(work, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(e) = err.into_inner().unwrap_or_else(|p| p.into_inner()) {
            return Err(e);
        }
        let _ = (&gbu, &acts, &xall);
    }
    if !fine_on
        && group_on
        && be.kquant_mode() == Some(false)
        && kq(layer.gate.dt)
        && kq(layer.up.dt)
        && kq(layer.down.dt)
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
        let mp = cautreo_kernels::mprof::on();
        if mp {
            cautreo_kernels::mprof::PAR_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            cautreo_kernels::mprof::PAR_JOBS.fetch_add(order.len() as u64, std::sync::atomic::Ordering::Relaxed);
            cautreo_kernels::mprof::PAR_TH.fetch_add(th as u64, std::sync::atomic::Ordering::Relaxed);
        }
        let par_experts = std::sync::atomic::AtomicU64::new(0);
        let busy_before = if mp { cautreo_kernels::mprof::CHUNK_BUSY_NS.load(std::sync::atomic::Ordering::Relaxed) } else { 0 };
        cautreo_kernels::parallel::run_chunks(th, &|ci| {
            if mp && ci < 64 {
                cautreo_kernels::mprof::PAR_CHUNK_JOBS[ci].fetch_add(0, std::sync::atomic::Ordering::Relaxed);
            }
            let (mut xs, mut g, mut u, mut dn) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            loop {
                let j = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(&e) = order.get(j) else { break };
                if mp {
                    par_experts.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if ci < 64 {
                        cautreo_kernels::mprof::PAR_CHUNK_JOBS[ci].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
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
                    let mp = cautreo_kernels::mprof::on();
                    let t0 = if mp { Some(std::time::Instant::now()) } else { None };
                    unsafe {
                        cautreo_kernels::kquant::matmul2_q(&vg, &vu, &xs, m, g.as_mut_ptr(), f, u.as_mut_ptr(), f);
                    }
                    if let Some(t) = t0 {
                        let ns = t.elapsed().as_nanos() as u64;
                        cautreo_kernels::mprof::tl_gu_add(ns, 3);
                        cautreo_kernels::mprof::tl_dt_add(ns, cautreo_kernels::mprof::dt_tag(vg.dtype));
                    }
                    for r in 0..m {
                        be.silu_mul(&mut g[r * f..(r + 1) * f], &u[r * f..(r + 1) * f]);
                    }
                    crate::ffn_probe::hist_rows(layer_idx, 0, m, f, &g);
                    crate::ffn_probe::nskip_rows(m, f, &mut g);
                    let t1 = if mp { Some(std::time::Instant::now()) } else { None };
                    // SAFETY: as above.
                    unsafe { cautreo_kernels::kquant::matmul(&vd, &g, m, dn.as_mut_ptr(), d, false) };
                    if let Some(t) = t1 {
                        let ns = t.elapsed().as_nanos() as u64;
                        cautreo_kernels::mprof::tl_gu_add(ns, 1);
                        cautreo_kernels::mprof::tl_dt_add(ns, cautreo_kernels::mprof::dt_tag(vd.dtype));
                    }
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
        if mp {
            let wall = tp.elapsed().as_nanos() as u64;
            let gsum = cautreo_kernels::mprof::CHUNK_BUSY_NS.load(std::sync::atomic::Ordering::Relaxed).saturating_sub(busy_before);
            cautreo_kernels::mprof::PAR_WALL_NS.fetch_add(wall, std::sync::atomic::Ordering::Relaxed);
            cautreo_kernels::mprof::PAR_CAPACITY_NS.fetch_add(wall * th as u64, std::sync::atomic::Ordering::Relaxed);
            cautreo_kernels::mprof::PAR_WORK_NS.fetch_add(gsum, std::sync::atomic::Ordering::Relaxed);
        }
        let _ = par_experts.load(std::sync::atomic::Ordering::Relaxed);
        if let Some(e) = err.into_inner().unwrap_or_else(|p| p.into_inner()) {
            return Err(e);
        }
    }
    let done_par = group_on
        && be.kquant_mode() == Some(false)
        && kq(layer.gate.dt)
        && kq(layer.up.dt)
        && kq(layer.down.dt)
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
        let [wg, wu, wd] = sh.views(src)?;
        mm(&wg, h, n, &mut sg);
        mm(&wu, h, n, &mut su);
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
        mm(&wd, &sg, n, &mut shy);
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

    /// A byte budget holds for experts of very different sizes, where a count sized by the mean
    /// does not; it changes no output, and empty experts take no room.
    #[test]
    fn a_byte_budget_bounds_the_resident_bytes() {
        let plain = moe_model();
        let want = generate(&plain);
        let n = plain.config().moe.clone().unwrap();
        let (k, units) = (n.top_k as u64, 2 * n.n_experts);
        let sizes: Vec<u64> = (0..units).map(|i| [0, 10, 100, 1000][i % 4]).collect();
        for budget in [0, 500, 1500, 2200] {
            let mut m = moe_model();
            let mut s = ExpertStore::with_budget(budget, sizes.clone(), Box::new(Lru::new()));
            let live = Arc::new(Mutex::new((0u64, 0u64)));
            let (l, z) = (live.clone(), sizes.clone());
            s.set_advisor(Box::new(move |u, load| {
                let mut g = l.lock().unwrap();
                g.0 = if load { g.0 + z[u as usize] } else { g.0 - z[u as usize] };
                g.1 = g.1.max(g.0);
                assert!(z[u as usize] > 0, "advice for an empty expert");
            }));
            m.set_expert_store(s).unwrap();
            assert_eq!(generate(&m), want, "budget {budget}");
            let (now, peak) = *live.lock().unwrap();
            assert_eq!(now, m.expert_store().resident_bytes());
            assert!(peak <= budget.max(k * 1000), "budget {budget}: peak {peak}");
        }
    }

    #[test]
    fn capacity_below_top_k_is_rejected() {
        let mut m = moe_model();
        assert!(m
            .set_expert_store(ExpertStore::new(1, Box::new(Lru::new())))
            .is_err());
    }

    /// Experts whose gate and up matrices have different k-quant types (as in the UD-IQ1_S
    /// files) give the same output for a small batch as token by token. The banded path used the
    /// gate's row size to slice `up`, which read the wrong rows.
    #[test]
    fn mixed_gate_up_dtypes_batch_matches_single() {
        struct Src(Vec<TensorInfo>, Vec<u8>);
        impl ModelSource for Src {
            fn tensors(&self) -> &[TensorInfo] {
                &self.0
            }
            fn meta(&self, _: &str) -> Option<&cautreo_formats::MetaValue> {
                None
            }
            fn tensor_bytes(&self, i: &TensorInfo) -> std::io::Result<&[u8]> {
                Ok(&self.1[i.offset as usize..(i.offset + i.len) as usize])
            }
            fn weights_sha256(&self) -> &str {
                "mixed-experts"
            }
        }
        let (d, f, ne) = (256usize, 256usize, 4usize);
        let be = cautreo_kernels::detect();
        for (gate, up, down) in [
            (DType::IQ1S, DType::IQ2XXS, DType::IQ2XXS),
            (DType::IQ2XXS, DType::IQ1S, DType::IQ2XS),
            (DType::IQ1S, DType::IQ1S, DType::IQ1S),
        ] {
            let mut rng = SplitMix(77);
            let mut src = Src(Vec::new(), Vec::new());
            let mut push = |name: &str, dt: DType, shape: Vec<usize>, bytes: Vec<u8>| {
                src.0.push(TensorInfo { name: format!("blk.0.{name}"), dtype: dt, shape, offset: src.1.len() as u64, len: bytes.len() as u64 });
                src.1.extend(bytes);
            };
            let router: Vec<u8> = (0..ne * d).flat_map(|_| (rng.noise() * 0.1).to_le_bytes()).collect();
            push("ffn_gate_inp.weight", DType::F32, vec![ne, d], router);
            for (name, dt) in [("ffn_gate_exps.weight", gate), ("ffn_up_exps.weight", up), ("ffn_down_exps.weight", down)] {
                // every super-block: a small f16 scale, then random codes
                let bytes: Vec<u8> = (0..ne * f)
                    .flat_map(|_| {
                        let mut b: Vec<u8> = (0..dt.block_bytes()).map(|_| (rng.next_f32() * 256.0) as u8).collect();
                        b[..2].copy_from_slice(&cautreo_tensor::f32_to_f16(0.002).to_le_bytes());
                        b
                    })
                    .collect();
                push(name, dt, vec![ne * f, d], bytes);
            }
            let cfg = MoeConfig { n_experts: ne, top_k: 2, expert_ffn_dim: f, n_shared_experts: 0, norm_topk_prob: true };
            let layer = MoeLayer::load(&src, 0, &cfg, d).unwrap();
            let store = ExpertStore::unbounded();
            for n in [2usize, 3, 5] {
                let h: Vec<f32> = (0..n * d).map(|_| rng.noise()).collect();
                let mut got = vec![0f32; n * d];
                moe_ffn_batch(be.as_ref(), &src, &store, &cfg, &layer, 0, n, &h, &mut got).unwrap();
                for t in 0..n {
                    let mut want = vec![0f32; d];
                    moe_ffn(be.as_ref(), &src, &store, &cfg, &layer, 0, &h[t * d..(t + 1) * d], &mut want).unwrap();
                    assert!(want.iter().any(|v| *v != 0.0));
                    assert!(got[t * d..(t + 1) * d] == want[..], "{gate:?}/{up:?}/{down:?} n={n} token {t}: batch and single differ");
                }
            }
        }
    }
}
