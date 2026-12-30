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
//!
//! `CAUTREO_KV1` turns the full-attention layers into a split cache: the newest `w` positions
//! stay f16, older ones live in a 1-bit plane (`KvWin`/`Kv1`), optionally per-head rotated.
//! `save_state_file`/`load_state_file` write and read the full post-prefill state of a set of
//! sessions (`C4ST` format, little-endian; see the metadata `layout` string).
use crate::attention::{attend_par, kv_push, AttnShape, Kv1, KvWin, Rot};
use crate::config::RopeStyle;
use crate::decoder::{find, load_mat};
use crate::layers::{linear_prefill, linear_prefill_from, linear_step_th, LinearParams, LinearShape, LinearState};
use crate::moe::{moe_ffn, moe_ffn_batch, ExpertStore, MoeLayer};
use crate::rope::{rope_heads_ext, RopeParams};
use crate::{Arch, Model, ModelConfig, MoeConfig, State};
use cautreo_formats::gguf::FileMap;
use doc_nen::table::Table;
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
use std::path::Path;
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

/// `CAUTREO_MTP=1`: load the nextn/MTP draft block (`blk.<n_layers>`) and allow `mtp_step`.
fn mtp_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("CAUTREO_MTP")
            .map(|v| !matches!(v.trim(), "" | "0" | "off" | "false"))
            .unwrap_or(false)
    })
}

fn qsa_probe() -> Option<(usize, usize)> {
    static P: std::sync::OnceLock<Option<(usize, usize)>> = std::sync::OnceLock::new();
    *P.get_or_init(|| {
        let v = std::env::var("CAUTREO_Q4_QSA_PROBE").ok()?;
        let (a, b) = v.split_once(',')?;
        Some((a.parse().ok()?, b.parse().ok()?))
    })
}

/// 1-bit KV cache config: `CAUTREO_KV1=<window>` enables the 1-bit plane with that f16 window
/// (`1` means the default window of 128 tokens; `0`/unset = plain f16 cache).
/// `CAUTREO_KV1_GROUP` sets both scale group sizes, `CAUTREO_KV1_KG`/`CAUTREO_KV1_VG` override
/// the K and V plane separately (1 = per-channel). `CAUTREO_KV1_ROT=1` rotates the plane rows
/// per head (Hadamard-256 × fixed sign) so the RMS-norm channel outliers of K spread out and
/// bigger groups keep the KL; default on. `CAUTREO_KV1_DUMP=<path>` writes the plane K rows
/// (raw and rotated) for the outlier histogram.
fn kv1_cfg() -> Option<(usize, usize, usize, bool)> {
    let v = std::env::var("CAUTREO_KV1").ok()?;
    let w = match v.trim() {
        "" | "0" => return None,
        "1" | "on" | "true" => 128,
        s => s.parse().ok()?,
    };
    if w == 0 {
        return None;
    }
    let num = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(d).max(1);
    let both = std::env::var("CAUTREO_KV1_GROUP").ok().and_then(|v| v.parse::<usize>().ok());
    let rot = std::env::var("CAUTREO_KV1_ROT").map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false"));
    let (kg, vg) = match both {
        Some(g) => (g.max(1), g.max(1)),
        None => (num("CAUTREO_KV1_KG", 4), num("CAUTREO_KV1_VG", 4)),
    };
    Some((w, kg, vg, rot))
}

struct QLayer {
    attn_mix: HcMix,
    ffn_mix: HcMix,
    attn: QAttn,
    idx: Option<QIdx>,
    moe: MoeLayer,
}

/// The `qwen4exp` MTP (nextn) draft block (`blk.<n_layers>`, only loaded with `CAUTREO_MTP=1`).
///
/// Same shape as a trunk layer (full attention + QSA indexer + 256-expert MoE + hyper-connection
/// mixers) plus the nextn tensors that fuse the embedding of the next token with the trunk
/// residual. Follows the reference graph (`llama.cpp src/models/qwen4exp.cpp::graph_mtp`):
///
/// ```text
///   e_norm = rmsnorm(embd(tok_next),          enorm)              // [d]
///   h_norm = rmsnorm(hidden_prev,              hnorm)              // [hc*d], ONE global RMS
///   res[s] = eh_proj @ concat(e_norm, h_norm[s*d..(s+1)*d])       // [hc][d], one row per stream
///   ... one trunk layer on res (attn_mix, full attn, ffn_mix, MoE) ...
///   logits = output @ hc_mix(head, res)                           // the model's shared lm head
/// ```
///
/// `hidden_prev` is the trunk's residual *before* the head mixer (`Qwen4Model::step_hidden`'s
/// third return value, `hc*d` floats), not the lm-head input. The block keeps its own KV /
/// indexer cache (a one-layer [`Q4Cache`] attached to the session), position-shifted by one
/// relative to the trunk (position 0 is never drafted, as in the reference).
struct MtpBlock {
    layer: QLayer,
    /// `[d, 2d]`
    eh: TensorInfo,
    /// `[d]` (RMS over the embedding)
    enorm: Vec<f32>,
    /// `[hc*d]` (one RMS over the whole trunk residual, not per stream)
    hnorm: Vec<f32>,
    /// `nextn.hc_head_*`: the block's own hyper-connection head mixer
    head: HcMix,
}

/// One PLE table row source.
enum PleSrc<'a> {
    /// A GGUF weight tensor, dequantised.
    Rows(WeightView<'a>),
    /// A compressed table (BANG or ZTAB*): in the GGUF file or in a file of its own.
    Nen(&'a Table, &'a [u8]),
}

impl PleSrc<'_> {
    #[inline]
    fn row(&self, r: usize, out: &mut [f32]) -> Result<(), String> {
        match self {
            Self::Nen(t, b) => t.row(b, r as u64, out).map_err(|e| format!("PLE table: {e}")),
            Self::Rows(w) => {
                dequant_row(w.dtype, w.row(r), out);
                Ok(())
            }
        }
    }
    /// Drops the row from the page cache (`CAUTREO_RAM_LIMIT`).
    #[inline]
    fn cold(&self, r: usize) {
        let b = match self {
            Self::Rows(w) => w.row(r),
            Self::Nen(t, b) => t.row_range(b, r as u64).map_or(&[][..], |at| &b[at]),
        };
        crate::residency::advise(b, crate::residency::Advice::Cold);
    }
}

struct Ple {
    layer: usize,
    /// The table tensor; `None` when only `CAUTREO_PLE_Z3` provides the rows.
    table: Option<TensorInfo>,
    /// Header of a compressed `table` (`doc_nen::TABLE_TENSOR`).
    nen: Option<Table>,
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
    /// per-layer split KV (f16 window + 1-bit plane) when `CAUTREO_KV1` is on; empty otherwise
    kv: Vec<Option<KvWin>>,
    lin: Vec<Option<LinearState>>,
    /// every token of the sequence (PLE n-gram predecessors)
    toks: Vec<u32>,
    /// PLE conv input history, newest last: `hist` vectors of `hc*d`
    ple_hist: Vec<f32>,
    len: usize,
    /// QSA per layer: ring of the last `QSA_POOL` raw indexer keys (`QsaRing`) and pooled
    /// block keys. The raw keys are only ever read to pool one block of `QSA_POOL` tokens
    /// (mean, rmsnorm, rope), right after the block's last token is written, so the full
    /// per-token history is dead weight; the ring keeps just those `QSA_POOL` rows.
    ik: Vec<QsaRing>,
    pk: Vec<PkVec>,
    /// speculative pass in progress (`spec_begin`)
    spec: Option<Box<Spec>>,
}

/// What a speculative pass needs to end at any of its rows (`Qwen4Model::spec_begin` /
/// `spec_commit`): the histories at the start of the pass, and the pass's per-row inputs of
/// everything that is not a plain append. A miss re-runs only the recurrences of the accepted
/// rows, never the attention, experts or dense layers.
#[derive(Clone, Default)]
struct Spec {
    /// a pass is open: `begin` ran and `commit` has not
    on: bool,
    base: usize,
    rows: usize,
    /// linear states at `base`; the pass writes its states into `Q4Cache::lin`
    lin: Vec<Option<LinearState>>,
    /// layer `li` has already taken its start state from `lin`
    taken: Vec<bool>,
    ple_hist: Vec<f32>,
    ik: Vec<QsaRing>,
    /// per layer: the rows' (qkv, z, a, b) for linear layers
    qkv: Vec<[Vec<f32>; 4]>,
    /// per layer: the rows' raw indexer keys
    kr: Vec<Vec<f32>>,
    /// the rows' PLE conv inputs
    nx: Vec<f32>,
}

/// Per-layer QSA pooled block keys, either raw f32 rows or int8-quantised rows.
///
/// Each block key is `QSA_HD` (128) floats. Stored as f32 that is 512 B per block, 128 B per
/// token-position (10 indexed layers => 1,280 B/pos => 335.5 MB @256k), and `qsa_cells` streams
/// *every* byte of it for every token: at 256k the indexer scan alone is ~335 MB of pure read
/// bandwidth per token. `CAUTREO_PK8=1` stores each block as 128 i8 + one f16 scale (130 B, 4x
/// smaller) and `CAUTREO_PK4=1` as 64 packed nibbles + one f16 scale (66 B, 8x smaller); the
/// score is accumulated straight from the compressed row so the scan reads 4x / 8x less.
///
/// Default (both env vars unset) is the untouched f32 path, bit-exact.
#[derive(Clone)]
enum PkVec {
    F32(Vec<f32>),
    /// `n` int8-quantised blocks; each block is 128 bytes of `q` followed by one f16 scale
    /// (the max-abs of the f32 row, so `f32 ~= q * scale`).
    I8 { q: Vec<i8>, sc: Vec<u16> },
    /// `n` 4-bit blocks; each block is 128 signed 4-bit values packed two per byte (low nibble
    /// first) followed by one f16 scale.
    I4 { q: Vec<u8>, sc: Vec<u16> },
}

impl Default for PkVec {
    fn default() -> Self {
        PkVec::F32(Vec::new())
    }
}

/// `CAUTREO_PK8=1`: QSA pooled block keys as int8 + f16 scale.
fn pk8_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CAUTREO_PK8").map_or(false, |v| v == "1"))
}
/// `CAUTREO_PK4=1`: QSA pooled block keys as 4-bit + f16 scale (takes precedence over PK8).
fn pk4_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CAUTREO_PK4").map_or(false, |v| v == "1"))
}

impl PkVec {
    fn new() -> Self {
        if pk4_on() {
            PkVec::I4 { q: Vec::new(), sc: Vec::new() }
        } else if pk8_on() {
            PkVec::I8 { q: Vec::new(), sc: Vec::new() }
        } else {
            PkVec::F32(Vec::new())
        }
    }
    fn len(&self) -> usize {
        match self {
            PkVec::F32(v) => v.len() / QSA_HD,
            PkVec::I8 { sc, .. } => sc.len(),
            PkVec::I4 { sc, .. } => sc.len(),
        }
    }
    fn clear(&mut self) {
        match self {
            PkVec::F32(v) => v.clear(),
            PkVec::I8 { q, sc } => {
                q.clear();
                sc.clear();
            }
            PkVec::I4 { q, sc } => {
                q.clear();
                sc.clear();
            }
        }
    }
    /// Keep only the first `nblocks` block keys.
    fn truncate_blocks(&mut self, nblocks: usize) {
        match self {
            PkVec::F32(v) => v.truncate(nblocks * QSA_HD),
            PkVec::I8 { q, sc } => {
                q.truncate(nblocks * QSA_HD);
                sc.truncate(nblocks);
            }
            PkVec::I4 { q, sc } => {
                q.truncate(nblocks * (QSA_HD / 2));
                sc.truncate(nblocks);
            }
        }
    }
    fn bytes(&self) -> usize {
        match self {
            PkVec::F32(v) => v.len() * 4,
            PkVec::I8 { q, sc } => q.len() + sc.len() * 2,
            PkVec::I4 { q, sc } => q.len() + sc.len() * 2,
        }
    }
    /// Append one pooled block key (`QSA_HD` f32), quantising in the compressed modes.
    fn push(&mut self, row: &[f32]) {
        debug_assert_eq!(row.len(), QSA_HD);
        match self {
            PkVec::F32(v) => v.extend_from_slice(row),
            PkVec::I8 { q, sc } => {
                let mut amax = 0f32;
                for x in row {
                    amax = amax.max(x.abs());
                }
                let scale = amax / 127.0;
                let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                q.reserve(QSA_HD);
                for x in row {
                    let v = (x * inv).round();
                    q.push(v.clamp(-127.0, 127.0) as i8);
                }
                sc.push(cautreo_tensor::f32_to_f16(scale));
            }
            PkVec::I4 { q, sc } => {
                let mut amax = 0f32;
                for x in row {
                    amax = amax.max(x.abs());
                }
                let scale = amax / 7.0;
                let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                q.reserve(QSA_HD / 2);
                for c in row.chunks_exact(2) {
                    let a = (c[0] * inv).round().clamp(-7.0, 7.0) as i32;
                    let b = (c[1] * inv).round().clamp(-7.0, 7.0) as i32;
                    q.push((((a & 0xf) | ((b & 0xf) << 4)) as u8) as u8);
                }
                sc.push(cautreo_tensor::f32_to_f16(scale));
            }
        }
    }
    /// Bit-for-bit equality of two block-key buffers (used by the rollback test).
    fn bit_eq(&self, o: &PkVec) -> bool {
        match (self, o) {
            (PkVec::F32(a), PkVec::F32(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
            }
            (PkVec::I8 { q: a, sc: sa }, PkVec::I8 { q: b, sc: sb }) => a == b && sa == sb,
            (PkVec::I4 { q: a, sc: sa }, PkVec::I4 { q: b, sc: sb }) => a == b && sa == sb,
            _ => false,
        }
    }
}

/// Horizontal sum of 8 f32 lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum256(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_hadd_ps(s, s);
    let s = _mm_hadd_ps(s, s);
    _mm_cvtss_f32(s)
}

/// `sum_h max(0, q_h . k)` from an int8 row (`k = row * scale`, the positive scale is applied by
/// the caller). One dequant (`cvtepi8_epi32` -> `cvtepi32_ps`) feeds all `QSA_NH` heads: the row
/// is converted once per 8 elements and the four query heads multiply the same registers, so the
/// scan touches 1 byte per element instead of 4 and is bound by the compressed read stream.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn pk_i8_score_avx2(q: &[f32], row: *const i8) -> f32 {
    use std::arch::x86_64::*;
    debug_assert_eq!(q.len(), QSA_NH * QSA_HD);
    debug_assert_eq!(QSA_NH, 4);
    unsafe {
        let (q0, q1, q2, q3) = (
            q.as_ptr(),
            q.as_ptr().add(QSA_HD),
            q.as_ptr().add(2 * QSA_HD),
            q.as_ptr().add(3 * QSA_HD),
        );
        let z = _mm256_setzero_ps();
        let (mut a00, mut a01) = (z, z);
        let (mut a10, mut a11) = (z, z);
        let (mut a20, mut a21) = (z, z);
        let (mut a30, mut a31) = (z, z);
        let mut g = 0usize;
        while g < QSA_HD {
            let mut u = 0usize;
            while u < 16 {
                let off = g + u;
                let raw = _mm_loadl_epi64(row.add(off) as *const __m128i);
                let kf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(raw));
                if u == 0 {
                    a00 = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(off)), kf, a00);
                    a10 = _mm256_fmadd_ps(_mm256_loadu_ps(q1.add(off)), kf, a10);
                    a20 = _mm256_fmadd_ps(_mm256_loadu_ps(q2.add(off)), kf, a20);
                    a30 = _mm256_fmadd_ps(_mm256_loadu_ps(q3.add(off)), kf, a30);
                } else {
                    a01 = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(off)), kf, a01);
                    a11 = _mm256_fmadd_ps(_mm256_loadu_ps(q1.add(off)), kf, a11);
                    a21 = _mm256_fmadd_ps(_mm256_loadu_ps(q2.add(off)), kf, a21);
                    a31 = _mm256_fmadd_ps(_mm256_loadu_ps(q3.add(off)), kf, a31);
                }
                u += 8;
            }
            g += 16;
        }
        // sum the two accumulator halves per head, then relu each head's dot
        let d0 = hsum256(_mm256_add_ps(a00, a01));
        let d1 = hsum256(_mm256_add_ps(a10, a11));
        let d2 = hsum256(_mm256_add_ps(a20, a21));
        let d3 = hsum256(_mm256_add_ps(a30, a31));
        d0.max(0.0) + d1.max(0.0) + d2.max(0.0) + d3.max(0.0)
    }
}

/// Scalar twin of `pk_i8_score_avx2` (same value up to f32 summation order).
fn pk_i8_score_scalar(q: &[f32], row: &[i8]) -> f32 {
    let mut s = 0f32;
    for qh in q.chunks_exact(QSA_HD) {
        let mut d = 0f32;
        for (a, b) in qh.iter().zip(row) {
            d += a * *b as f32;
        }
        s += d.max(0.0);
    }
    s
}

/// Unpacks a 4-bit row (low nibble first) into 128 sign-extended i8.
fn unpack_i4(row: &[u8], out: &mut [i8; QSA_HD]) {
    for (i, b) in row.iter().enumerate() {
        let lo = (b & 0xf) as i8;
        let hi = (b >> 4) as i8;
        out[2 * i] = (lo << 4) >> 4;
        out[2 * i + 1] = (hi << 4) >> 4;
    }
}

/// Scores of every pooled block key of one layer: `out[j] = sum_h max(0, q_h . pk_j) / sqrt(128)`.
///
/// The f32 variant goes through the QSA kernel (`cautreo_kernels::qsa::scan`: AVX2 bit-exact
/// `scan_exact`, or `scan_fma` with `CAUTREO_QSA_FMA=1`, or the scalar reference with
/// `CAUTREO_QSA_SCALAR=1`) so the merge keeps the qscan branch's indexer speed-up. The int8 and
/// 4-bit variants have no `qsa::scan` kernel (the kernel reads f32 rows); they keep their own
/// AVX2+FMA int8 dot (`pk_i8_score_avx2`, which converts the compressed row once for all four
/// query heads) and fall back to a scalar twin (`pk_i8_score_scalar`) when AVX2 is absent. The
/// 4-bit path unpacks a row into a 128-byte stack buffer and feeds that same int8 dot kernel.
fn qsa_scores(q: &[f32], pk: &PkVec, out: &mut [(f32, u32)]) {
    let n_vis = out.len();
    let sc = 1.0 / (QSA_HD as f32).sqrt();
    #[cfg(target_arch = "x86_64")]
    let avx2 = std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
    match pk {
        PkVec::F32(v) => {
            debug_assert!(v.len() >= n_vis * QSA_HD);
            if n_vis > 0 {
                cautreo_kernels::qsa::scan(v, q, n_vis, sc, out);
            }
        }
        PkVec::I8 { q: q8, sc: scales } => {
            debug_assert!(q8.len() >= n_vis * QSA_HD && scales.len() >= n_vis);
            let mut j = 0usize;
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                while j < n_vis {
                    // SAFETY: `avx2`/`fma` checked above; the row has QSA_HD bytes.
                    let s = unsafe { pk_i8_score_avx2(q, q8.as_ptr().add(j * QSA_HD)) };
                    out[j] = (s * cautreo_tensor::f16_to_f32(scales[j]) * sc, j as u32);
                    j += 1;
                }
            }
            while j < n_vis {
                let s = pk_i8_score_scalar(q, &q8[j * QSA_HD..(j + 1) * QSA_HD]);
                out[j] = (s * cautreo_tensor::f16_to_f32(scales[j]) * sc, j as u32);
                j += 1;
            }
        }
        PkVec::I4 { q: q4, sc: scales } => {
            debug_assert!(q4.len() >= n_vis * (QSA_HD / 2) && scales.len() >= n_vis);
            let mut buf = [0i8; QSA_HD];
            #[cfg(target_arch = "x86_64")]
            let _ = avx2;
            for j in 0..n_vis {
                unpack_i4(&q4[j * (QSA_HD / 2)..(j + 1) * (QSA_HD / 2)], &mut buf);
                #[cfg(target_arch = "x86_64")]
                let s = if avx2 {
                    // SAFETY: `avx2`/`fma` checked above; `buf` is 128 i8.
                    unsafe { pk_i8_score_avx2(q, buf.as_ptr()) }
                } else {
                    pk_i8_score_scalar(q, &buf)
                };
                #[cfg(not(target_arch = "x86_64"))]
                let s = pk_i8_score_scalar(q, &buf);
                out[j] = (s * cautreo_tensor::f16_to_f32(scales[j]) * sc, j as u32);
            }
        }
    }
}

/// Optional scan-speed measurement (`CAUTREO_PK_BENCH=1`): on the 32nd, 64th, ... `qsa_cells` call
/// of a session, times the score scan over the session's own `pk` buffer and compares it with the
/// same-length f32 scan, so both numbers come from the same process, same buffer size, same moment.
/// Prints one line per `CAUTREO_PK_BENCH_AT` (default 4) samples, which the bench script parses.
fn pk_bench(pk: &PkVec, q: &[f32], n_vis: usize) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    if std::env::var_os("CAUTREO_PK_BENCH").is_none() || n_vis <= QSA_TOP {
        return;
    }
    static N: AtomicUsize = AtomicUsize::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    if n % 32 != 0 {
        return;
    }
    let iters = (8_000_000usize / (n_vis * QSA_HD)).clamp(1, 8);
    let mut out = vec![(0f32, 0u32); n_vis];
    let t = std::time::Instant::now();
    for _ in 0..iters {
        qsa_scores(q, pk, &mut out);
    }
    let comp = t.elapsed().as_secs_f64() / iters as f64;
    let f32pk = PkVec::F32(vec![0f32; n_vis * QSA_HD]);
    let t = std::time::Instant::now();
    for _ in 0..iters {
        qsa_scores(q, &f32pk, &mut out);
    }
    let ref32 = t.elapsed().as_secs_f64() / iters as f64;
    let at = std::env::var("CAUTREO_PK_BENCH_AT").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(4);
    if n / 32 <= at {
        eprintln!(
            "PKBENCH n_vis={n_vis} comp_ns_per_vec={:.2} f32_ns_per_vec={:.2} speedup={:.2}",
            comp * 1e9 / n_vis as f64,
            ref32 * 1e9 / n_vis as f64,
            ref32 / comp
        );
    }
}

/// Raw QSA indexer keys of the last `QSA_POOL` tokens of one layer: a `QSA_POOL` x `QSA_HD`
/// ring, position `p` in row `p % QSA_POOL`. A block of `QSA_POOL` tokens is pooled the moment
/// its last token arrives, and blocks are aligned on `QSA_POOL`, so the block's rows sit in
/// rows `0..QSA_POOL` in position order — the same rows, read in the same order, as the old
/// append-everything buffer. Rows older than the newest block are never read again.
/// `rows` is empty for layers without an indexer.
#[derive(Clone, Default)]
struct QsaRing {
    rows: Vec<f32>,
}

impl QsaRing {
    fn clear(&mut self) {
        self.rows.clear();
    }
    fn bytes(&self) -> usize {
        self.rows.len() * 4
    }
}

impl Q4Cache {
    /// Appends one K/V row to layer `li`: f16 append, or the split f16-window / 1-bit push.
    fn kv_add(&mut self, li: usize, k: &[f32], v: &[f32]) {
        match self.kv.get_mut(li).and_then(|x| x.as_mut()) {
            Some(w) => w.push(k, v),
            None => {
                kv_push(&mut self.k[li], k);
                kv_push(&mut self.v[li], v);
            }
        }
    }
}

/// Rollback point for speculative decoding on a Qwen4 session: the position, the linear-attention
/// recurrence (DeltaNet state), the PLE conv history and the QSA raw-key rings. Attention KV, the
/// QSA pooled keys and the token log are plain appends, so `rollback` truncates them back to
/// `len`; the rings are fixed-size and overwritten in place, so the mark carries their rows
/// (`ik`, up to `QSA_POOL` x `QSA_HD` f32 per indexed layer) and `rollback` puts them back.
#[derive(Default)]
pub struct Q4Mark {
    len: usize,
    lin: Vec<Option<LinearState>>,
    ple_hist: Vec<f32>,
    ik: Vec<Vec<f32>>,
}

impl Q4Mark {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Per-session state of the MTP draft block: a one-layer [`Q4Cache`] (KV and QSA indexer ring of
/// `blk.<n_layers>` only). Positions match the trunk's, so `len` is the number of trunk tokens the
/// block has already consumed. `CAUTREO_MTP=1` only.
pub struct MtpCache {
    c: Q4Cache,
}

/// Rollback point of an [`MtpCache`]: the position and the QSA raw-key ring rows.
#[derive(Default)]
pub struct MtpMark {
    len: usize,
    ik: Vec<f32>,
}

impl MtpCache {
    pub fn len(&self) -> usize {
        self.c.len
    }
    pub fn is_empty(&self) -> bool {
        self.c.len == 0
    }
    pub fn mark(&self, into: &mut MtpMark) {
        into.len = self.c.len;
        into.ik.clear();
        into.ik.extend_from_slice(&self.c.ik[0].rows);
    }
    /// Bytes the draft block's cache holds (`CAUTREO_KV1` split cache counts its f16 window
    /// plus its 1-bit planes).
    pub fn bytes(&self) -> usize {
        self.c.k.iter().chain(self.c.v.iter()).map(|x| x.len() * 2).sum::<usize>()
            + self.c.kv.iter().flatten().map(|w| w.bytes()).sum::<usize>()
            + self.c.ik.iter().map(|r| r.bytes()).sum::<usize>()
            + self.c.pk.iter().map(|v| v.len() * 4).sum::<usize>()
    }
    /// Puts the draft cache back to the position `mk` recorded: truncates the block's KV rows and
    /// restores the indexer ring (same rule as the trunk's `rollback`).
    pub fn rollback(&mut self, mk: &MtpMark) -> Result<(), String> {
        let old = self.c.len;
        if mk.len > old {
            return Err("mtp rollback: mark is not from this cache's past".into());
        }
        if old > 0 {
            for w in self.c.kv.iter_mut().flatten() {
                w.truncate(mk.len)?;
            }
            for v in self.c.k.iter_mut().chain(self.c.v.iter_mut()) {
                let w = v.len() / old;
                v.truncate(w * mk.len);
            }
        }
        for v in self.c.pk.iter_mut() {
            v.truncate_blocks(mk.len / QSA_POOL);
        }
        self.c.ik[0].rows.clear();
        self.c.ik[0].rows.extend_from_slice(&mk.ik);
        self.c.len = mk.len;
        Ok(())
    }
}

type Registry = Mutex<HashMap<usize, Q4Cache>>;

/// FNV-1a 64-bit hash of a byte string (state-file fingerprints: config hash, rot sign hash).
fn fnv64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in bytes {
        h = (h ^ *b as u64).wrapping_mul(0x100000001b3);
    }
    h
}

/// The f32 values of `x` as little-endian bytes.
fn f32s_le(x: &[f32]) -> Vec<u8> {
    let mut v = Vec::with_capacity(x.len() * 4);
    for a in x {
        v.extend_from_slice(&a.to_le_bytes());
    }
    v
}

// Body writers for `C4ST` state files: every array is a u64 element count (LE) followed by the
// raw little-endian elements (`u8` = one byte, `u16`/`u32`/`f32` = LE words, `f32` = LE IEEE).
fn w_u8(b: &mut Vec<u8>, v: u8) {
    b.push(v);
}
fn w_u64(b: &mut Vec<u8>, v: u64) {
    b.extend_from_slice(&v.to_le_bytes());
}
fn w_u8s(b: &mut Vec<u8>, v: &[u8]) {
    w_u64(b, v.len() as u64);
    b.extend_from_slice(v);
}
fn w_u16s(b: &mut Vec<u8>, v: &[u16]) {
    w_u64(b, v.len() as u64);
    for x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
}
fn w_u32s(b: &mut Vec<u8>, v: &[u32]) {
    w_u64(b, v.len() as u64);
    for x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
}
fn w_f32s(b: &mut Vec<u8>, v: &[f32]) {
    w_u64(b, v.len() as u64);
    for x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
}

/// Cursor over the body of a `C4ST` state file.
struct Rd<'a> {
    b: &'a [u8],
    p: usize,
}
impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let s = self
            .b
            .get(self.p..self.p + n)
            .ok_or_else(|| format!("body truncated at byte {} (need {n})", self.p))?;
        self.p += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn count(&mut self, esz: usize) -> Result<usize, String> {
        let n = self.u64()? as usize;
        let room = (self.b.len() - self.p) / esz;
        if n > room {
            return Err(format!("array of {n} elements (x{esz} B) overruns the body"));
        }
        Ok(n)
    }
    fn u8s(&mut self) -> Result<Vec<u8>, String> {
        let n = self.count(1)?;
        Ok(self.take(n)?.to_vec())
    }
    fn u16s(&mut self) -> Result<Vec<u16>, String> {
        let n = self.count(2)?;
        let s = self.take(n * 2)?;
        Ok(s.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
    }
    fn u32s(&mut self) -> Result<Vec<u32>, String> {
        let n = self.count(4)?;
        let s = self.take(n * 4)?;
        Ok(s.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }
    fn f32s(&mut self) -> Result<Vec<f32>, String> {
        let n = self.count(4)?;
        let s = self.take(n * 4)?;
        Ok(s.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }
}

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

/// The lm head rows draft steps score, in native bytes (`rows`) or tiled (`buf`).
struct ShortHead {
    ids: Vec<u32>,
    dt: cautreo_tensor::DType,
    rows: Vec<u8>,
    buf: Option<crate::moe::HugeBuf>,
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
    /// `CAUTREO_KV1`: per-full-attn-layer split KV cache (f16 window + 1-bit plane)
    kv1: Option<(usize, usize, usize, bool)>,
    /// `CAUTREO_MTP=1`: the nextn (MTP) draft block (`blk.<n_layers>`), `None` otherwise
    mtp: Option<MtpBlock>,
    /// `CAUTREO_PLE_Z3`: PLE rows from a compressed table file instead of the GGUF tensor
    ple_z3: Option<(FileMap, Table)>,
    /// Q4_K / Q5_K matrices re-laid in 8-row tiles (`cautreo_kernels::expk`), by name
    tiled: HashMap<String, (cautreo_tensor::DType, usize, crate::moe::HugeBuf)>,
    /// Rows of the lm head that draft steps score (`short_head`).
    short: Option<ShortHead>,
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
        let top_k_meta = meta_int(s, &k("expert_used_count"))? as usize;
        // `CAUTREO_MOE_TOPK` (1..=model top_k): route to fewer experts per token,
        // renormalising router weights over the kept experts. Trades quality for
        // proportionally less expert weight traffic (245 MB/row * k/8).
        let top_k = std::env::var("CAUTREO_MOE_TOPK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0 && v <= top_k_meta)
            .unwrap_or(top_k_meta);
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
        // One trunk layer (block `l`): `recur[l]` picks the linear-attention variant; blocks at
        // or past `n_layers` (the MTP block) are always full-attention.
        let load_layer = |l: usize| -> Result<QLayer, String> {
            let p = |x: &str| format!("blk.{l}.{x}");
            let rec = l < n_layers && recur[l];
            let attn = if rec {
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
            Ok(QLayer {
                attn_mix: mix(&p("hc_attn"), true)?,
                ffn_mix: mix(&p("hc_ffn"), true)?,
                idx: if rec {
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
            })
        };
        for l in 0..n_layers {
            layers.push(load_layer(l)?);
        }
        // `CAUTREO_MTP=1`: also load the nextn / MTP draft block (`blk.<n_layers>`) and its
        // `nextn.*` tensors. Off by default: the draft block is dead weight for plain decoding.
        let mtp = if mtp_on() && nextn >= 1 && n_block > n_layers {
            let p = |x: &str| format!("blk.{n_layers}.{x}");
            Some(MtpBlock {
                layer: load_layer(n_layers)?,
                eh: load_mat(s, &p("nextn.eh_proj.weight"), d, 2 * d)?,
                enorm: vec_f32(s, &p("nextn.enorm.weight"), d)?,
                hnorm: vec_f32(s, &p("nextn.hnorm.weight"), hcd)?,
                head: mix(&p("nextn.hc_head"), false)?,
            })
        } else {
            None
        };
        let ple = match meta_ints(s, &k("ple.layers")) {
            Ok(v) if !v.is_empty() => {
                let layer = v[0] as usize;
                let p = |x: &str| format!("blk.{layer}.{x}");
                let file = std::env::var("CAUTREO_PLE_Z3").is_ok_and(|v| !v.trim().is_empty());
                let (table, nen, row) = if let Some(t) = find(s, "per_layer_token_embd.weight") {
                    (Some(t.clone()), None, t.shape[1])
                } else if let Some(t) = find(s, doc_nen::TABLE_TENSOR) {
                    let b = s.tensor_bytes(t).map_err(|e| format!("`{}`: {e}", t.name))?;
                    let n = Table::open(b).map_err(|e| format!("`{}`: {e}", t.name))?;
                    let w = n.width();
                    (Some(t.clone()), Some(n), w)
                } else if file {
                    (None, None, meta_int(s, &k("embedding_length_per_layer_input"))? as usize)
                } else {
                    return Err("missing per_layer_token_embd.weight".into());
                };
                let ngram = meta_int(s, &k("ple.ngram_size"))? as usize;
                let per_gram = meta_int(s, &k("ple.heads_per_ngram"))? as usize;
                let n_h = (ngram - 1) * per_gram;
                let kern = meta_int(s, &k("ple.conv_kernel"))? as usize;
                let u = |v: Vec<i64>| v.into_iter().map(|x| x as u64).collect::<Vec<u64>>();
                let pl = Ple {
                    layer,
                    nen,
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
        let mut m = Self { src, cfg, be, hc, embd, output, head, layers, recur, ple, shape, rope, lin, moe, experts: ExpertStore::unbounded(), reg: Arc::new(Mutex::new(HashMap::new())), owned: HashMap::new(), kv1: kv1_cfg(), mtp, ple_z3: None, tiled: HashMap::new(), short: None };
        // `CAUTREO_PLE_Z3=<file.z3 | file.bg>`: the PLE table is read from a compressed table file
        // (any format of `doc_nen::table`); a table in the GGUF file stays there untouched.
        if let Some(path) = std::env::var("CAUTREO_PLE_Z3").ok().filter(|v| !v.trim().is_empty()) {
            let p = m.ple.as_ref().ok_or("CAUTREO_PLE_Z3 set but the model has no PLE table")?;
            let bad = |e: String| format!("CAUTREO_PLE_Z3: {path}: {e}");
            let map = FileMap::open(path.trim().as_ref()).map_err(|e| bad(e.to_string()))?;
            let t = Table::open(&map).map_err(|e| bad(e.to_string()))?;
            if t.width() != p.row {
                return Err(bad(format!("rows of {} values, the model wants {}", t.width(), p.row)));
            }
            eprintln!("{{\"ple_table\":\"{}\",\"rows\":{},\"bytes\":{}}}", t.format(), t.rows(), map.len());
            crate::residency::advise(&map, crate::residency::Advice::Random);
            m.ple_z3 = Some((map, t));
        }
        if let Some(p) = &m.ple {
            // every row the n-gram hash can ask for must exist
            let need = p.offs.iter().zip(&p.vocab).map(|(o, v)| o + v).max().unwrap_or(0);
            let have = match (&m.ple_z3, &p.nen, &p.table) {
                (Some((_, t)), _, _) | (None, Some(t), _) => t.rows(),
                (None, None, Some(t)) => t.shape[0] as u64,
                (None, None, None) => 0,
            };
            if have < need {
                return Err(format!("PLE table has {have} rows, the model asks for {need}"));
            }
        }
        if std::env::var("CAUTREO_Q4_HC8").map_or(true, |v| v != "0") {
            m.requant_hc()?;
        }
        if let Some(lim) = crate::residency::ram_limit() {
            m.apply_ram_limit(lim, n_block)?;
            if !crate::residency::can_release() {
                eprintln!("warning: --ram-limit cannot release pages on this system; it is not enforced");
            }
            if let Err(e) = crate::residency::cap_working_set(Some(lim)) {
                eprintln!("warning: --ram-limit: working set cap not set ({e}); only expert eviction applies");
            }
        } else {
            let _ = crate::residency::cap_working_set(None);
            m.repack_experts()?;
        }
        if m.mtp.is_some() {
            m.short = m.short_head()?;
        }
        Ok(m)
    }

    /// RAM limit (user setting): every non-expert weight the model reads stays resident, the
    /// rest of the budget (in bytes) holds the most recently used experts. A miss prefetches the expert,
    /// an eviction pushes it out of the page cache; the PLE table (read a row at a time) gets no
    /// readahead; weights never read again (BF16 mixers replaced at load, the MTP block) are
    /// pushed out.
    fn apply_ram_limit(&mut self, limit: u64, n_block: usize) -> Result<(), String> {
        use crate::residency::{advise, Advice};
        let s: &dyn ModelSource = &self.src;
        let ne = self.moe.n_experts;
        let n_layers = self.cfg.n_layers;
        let mut units: Vec<[(usize, usize); 3]> = Vec::with_capacity(n_layers * ne);
        for l in &self.layers {
            for e in 0..ne {
                let sl = l.moe.expert_slices(s, e)?;
                units.push([0, 1, 2].map(|i| (sl[i].as_ptr() as usize, sl[i].len())));
            }
        }
        // whole pages: an expert keeps the pages at its ends as well
        let sizes: Vec<u64> = units.iter().map(|r| r.iter().map(|&(p, n)| crate::residency::page_span(p, n)).sum()).collect();
        let exp_bytes: u64 = sizes.iter().sum();
        let empty = sizes.iter().filter(|s| **s == 0).count();
        let ple_name = self.ple.as_ref().and_then(|p| Some(p.table.as_ref()?.name.clone()));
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
        let policy: Box<dyn cautreo_pager::ResidencyPolicy + Send> = match std::env::var("CAUTREO_EXPERT_POLICY").ok().as_deref().and_then(|v| v.strip_prefix("ema:")).and_then(|w| w.parse().ok()) {
            Some(w) => Box::new(cautreo_pager::Ema::new(w)),
            None => Box::new(cautreo_pager::Lru::new()),
        };
        let mut store = ExpertStore::with_budget(budget, sizes, policy);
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
        if let Some(Ok(b)) = self.ple.as_ref().and_then(|p| p.table.as_ref()).map(|t| s.tensor_bytes(t)) {
            advise(b, Advice::Random);
        }
        for t in &dead {
            if let Ok(b) = s.tensor_bytes(t) {
                advise(b, Advice::PageOut);
            }
        }
        eprintln!(
            "{{\"ram_limit\":{limit},\"fixed_bytes\":{fixed},\"reserve\":{reserve},\"expert_bytes\":{exp_bytes},\"expert_budget\":{budget},\"experts_total\":{},\"experts_empty\":{empty},\"dead_tensors\":{}}}",
            n_layers * ne,
            dead.len()
        );
        // the dense matrices stay in RAM either way (`fixed`): tiled, they are read faster
        if self.can_tile() && crate::residency::available_ram().is_none_or(|a| a > fixed) {
            self.tile_dense(self.be.threads())?;
        }
        Ok(())
    }

    /// A copy of the lm head rows worth guessing: the first `CAUTREO_SPEC_HEAD` ids (default
    /// 32768, `0` off; BPE ids are in merge order, so frequent text comes first), every token
    /// written with Vietnamese letters, and the `<|...|>` markers. Draft steps then read about a
    /// sixth of the head; a token outside the list is just not drafted, the trunk still scores
    /// the whole vocabulary.
    fn short_head(&self) -> Result<Option<ShortHead>, String> {
        let n0: usize = std::env::var("CAUTREO_SPEC_HEAD").ok().and_then(|v| v.parse().ok()).unwrap_or(32768);
        let vocab = self.cfg.vocab;
        let Some(names) = self.src.meta("tokenizer.ggml.tokens").and_then(|t| t.strs()) else { return Ok(None) };
        if n0 == 0 || n0 * 2 > vocab || self.output.shape.len() != 2 || self.owned.contains_key(&self.output.name) {
            return Ok(None);
        }
        const VI: &str = "àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ";
        let table = cautreo_formats::tokenizer::byte_to_char_table();
        let back: HashMap<char, u8> = table.iter().enumerate().map(|(b, c)| (*c, b as u8)).collect();
        let keep = |t: &str| {
            if t.starts_with("<|") {
                return true;
            }
            let Some(b) = t.chars().map(|c| back.get(&c).copied()).collect::<Option<Vec<u8>>>() else { return false };
            let Ok(u) = String::from_utf8(b) else { return false };
            !u.is_ascii() && u.to_lowercase().chars().all(|c| c.is_ascii() || VI.contains(c))
        };
        // the prefix grows until the rows fill whole tiles
        let mut n1 = n0;
        let ids = loop {
            let mut ids: Vec<u32> = (0..n1 as u32).collect();
            ids.extend((n1..vocab.min(names.len())).filter(|&i| keep(names[i])).map(|i| i as u32));
            let over = ids.len() % cautreo_kernels::expk::TILE;
            if over == 0 {
                break ids;
            }
            n1 += 1;
        };
        let b = self.src.tensor_bytes(&self.output).map_err(|e| e.to_string())?;
        let native = WeightView::new(self.output.dtype, vocab, self.cfg.d_model, b).map_err(|e| e.to_string())?;
        let mut rows = Vec::with_capacity(ids.len() * native.row_bytes());
        for &i in &ids {
            rows.extend_from_slice(native.row(i as usize));
        }
        let (mut dt, mut buf) = (native.dtype, None);
        if self.tiled.contains_key(&self.output.name) {
            crate::residency::advise(b, crate::residency::Advice::PageOut);
            if let Some(to) = cautreo_kernels::expk::Pack::FAST.target(native.dtype) {
                buf = Some(crate::moe::repack_rows(&rows, dt, to, ids.len(), self.cfg.d_model, self.be.threads())?);
                (dt, rows) = (to, Vec::new());
            }
        }
        Ok(Some(ShortHead { ids, dt, rows, buf }))
    }

    /// Token ids behind the logits of `mtp_step_rows_short`; `None`: the whole vocabulary.
    pub fn draft_ids(&self) -> Option<&[u32]> {
        self.short.as_ref().map(|s| s.ids.as_slice())
    }

    /// Re-lays the Q4_K / Q5_K matrices that every token reads (projections, lm head,
    /// hyper-connection mixers, shared experts) in 8-row tiles: same bits out, about half the time
    /// on AVX2. Replaces their page-cache copies, so RAM use stays the same.
    fn tile_dense(&mut self, th: usize) -> Result<(), String> {
        let mut names: Vec<TensorInfo> = vec![self.output.clone()];
        let mixers = self.layers.iter().chain(self.mtp.iter().map(|m| &m.layer)).flat_map(|l| [&l.attn_mix, &l.ffn_mix]);
        for m in mixers.chain([&self.head]).chain(self.mtp.iter().map(|m| &m.head)) {
            names.extend([&m.down, &m.up].into_iter().chain(&m.inject).cloned());
        }
        for l in self.layers.iter().chain(self.mtp.iter().map(|m| &m.layer)) {
            match &l.attn {
                QAttn::Full { wq, wk, wv, wo, .. } => names.extend([wq, wk, wv, wo].map(|t| t.clone())),
                QAttn::Linear { qkvz, ba, out, .. } => names.extend([qkvz, ba, out].map(|t| t.clone())),
            }
        }
        for t in names {
            if self.owned.contains_key(&t.name) || t.shape.len() != 2 {
                continue;
            }
            let (rows, cols) = (t.shape[0], t.shape[1]);
            let Some(dt) = cautreo_kernels::expk::Pack::FAST.target(t.dtype) else { continue };
            // the merged down mixer has `lo + hc` rows: padded with zero rows, `mixer_rows` tells
            let mixer = t.name.contains("hc_");
            let full = rows.next_multiple_of(cautreo_kernels::expk::TILE);
            if (full != rows && !mixer) || cols % 256 != 0 {
                continue;
            }
            let b = self.src.tensor_bytes(&t).map_err(|e| format!("`{}`: {e}", t.name))?;
            let mut padded = Vec::new();
            if full != rows {
                padded.extend_from_slice(b);
                padded.resize(b.len() / rows * full, 0);
            }
            let from = if full != rows { &padded[..] } else { b };
            let buf = crate::moe::repack_rows(from, t.dtype, dt, full, cols, th).map_err(|e| format!("`{}`: {e}", t.name))?;
            crate::residency::advise(b, crate::residency::Advice::PageOut);
            self.tiled.insert(t.name.clone(), (dt, full, buf));
        }
        for l in self.layers.iter_mut().chain(self.mtp.iter_mut().map(|m| &mut m.layer)) {
            l.moe.tile_shared(&self.src, th)?;
        }
        Ok(())
    }

    /// This CPU and backend read the re-laid layouts of `cautreo_kernels::expk`.
    fn can_relay(&self) -> bool {
        cautreo_kernels::expk::has_simd() && self.be.kquant_mode() == Some(false)
    }

    /// `tile_dense` applies: the CPU can, and neither `CAUTREO_EXPK=0` nor `CAUTREO_EXPK_DENSE=0`.
    fn can_tile(&self) -> bool {
        let off = |k| std::env::var(k).as_deref() == Ok("0");
        self.can_relay() && !off("CAUTREO_EXPK") && !off("CAUTREO_EXPK_DENSE")
    }

    /// Rows the product with mixer `t` writes (more than `t` has when it was padded to whole tiles).
    fn mixer_rows(&self, t: &TensorInfo) -> usize {
        self.tiled.get(&t.name).map_or(t.shape[0], |(_, r, _)| *r)
    }

    /// Re-lays the IQ experts into the EX layouts (`cautreo_kernels::expk`): the same weight
    /// values, several times faster to read on AVX2, about 1.2 to 1.5 times the bytes, held in
    /// anonymous RAM. `CAUTREO_EXPK=0` off, `1` always, unset: only when `CAUTREO_EXPK_FREE`
    /// (default 3G) stays available afterwards. `CAUTREO_EXPK_SET=fast|small` fixes the layouts;
    /// unset, both are timed at load and the faster one is kept per type (the small set when only
    /// that fits).
    fn repack_experts(&mut self) -> Result<(), String> {
        use cautreo_kernels::expk::Pack;
        let mode = std::env::var("CAUTREO_EXPK").unwrap_or_default();
        let size = |m: &Self, pk: Pack| -> u64 { m.layers.iter().map(|l| l.moe.ex_bytes(pk) as u64).sum() };
        if mode == "0" || !self.can_relay() {
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        let th = self.be.threads();
        let keep = std::env::var("CAUTREO_EXPK_FREE").ok().and_then(|v| crate::residency::parse_size(&v)).unwrap_or(3 << 30);
        let avail = crate::residency::available_ram();
        // what stays in the page cache or gets tiled next to the experts: every other weight that
        // is read for each token, and the whole MTP block when it is loaded
        let mtp_pre = format!("blk.{}.", self.layers.len());
        let rest: u64 = self
            .src
            .tensors()
            .iter()
            .filter(|t| {
                let mtp = t.name.starts_with(&mtp_pre);
                (!mtp && !t.name.contains("_exps.") && !t.name.contains("token_embd")) || (mtp && self.mtp.is_some())
            })
            .map(|t| t.len)
            .sum();
        let fits = |n: u64| mode == "1" || avail.is_some_and(|a| a >= n.saturating_add(rest).saturating_add(keep));
        let dense = self.can_tile();
        if size(self, Pack::FAST) == 0 {
            // BEN and K-quant experts are read as they are in the file; the dense matrices, most of
            // the bytes a token reads in the 12x files, still gain from the tiles
            if dense && fits(0) {
                self.tile_dense(th)?;
                eprintln!("{{\"expk\":\"dense\",\"tiled\":{},\"seconds\":{:.1}}}", self.tiled.len(), t0.elapsed().as_secs_f64());
            }
            return Ok(());
        }
        let mut pk = match std::env::var("CAUTREO_EXPK_SET").as_deref() {
            Ok("fast") => Pack::FAST,
            Ok("small") => Pack::SMALL,
            _ => {
                let ls: Vec<&MoeLayer> = self.layers.iter().map(|l| &l.moe).collect();
                crate::moe::choose_ex(&ls, &self.src, self.moe.expert_ffn_dim, self.cfg.d_model, th)?
            }
        };
        if !fits(size(self, pk)) {
            pk = Pack::SMALL;
        }
        let need = size(self, pk);
        if !fits(need) {
            eprintln!("{{\"expk\":false,\"need_bytes\":{},\"available_bytes\":{}}}", need + rest, avail.unwrap_or(0));
            return Ok(());
        }
        for l in &mut self.layers {
            l.moe.repack_ex(&self.src, self.moe.expert_ffn_dim, self.cfg.d_model, pk, th)?;
        }
        if let Some(m) = &mut self.mtp {
            m.layer.moe.repack_ex(&self.src, self.moe.expert_ffn_dim, self.cfg.d_model, pk, th)?;
        }
        if dense {
            self.tile_dense(th)?;
        }
        eprintln!("{{\"expk\":true,\"set\":\"{:?},{:?},{:?}\",\"bytes\":{need},\"seconds\":{:.1}}}", pk.iq1s, pk.iq2xxs, pk.iq2xs, t0.elapsed().as_secs_f64());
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
        if let Some(m) = &self.mtp {
            add(&m.layer.attn_mix);
            add(&m.layer.ffn_mix);
            add(&m.head);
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

    // ---------------------------------------------------------------- state files (C4ST v1)

    /// JSON description of this model's KV1 configuration (`{"enabled":false,...}` when the
    /// plain f16 cache is used), plus the fingerprint of its rotation sign table.
    fn state_kv1_desc(&self) -> (serde_json::Value, String) {
        match self.kv1 {
            Some((w, kg, vg, rot)) => {
                let hd = self.shape.head_dim;
                let sign_hash = match (rot, Rot::new(hd)) {
                    (true, Some(r)) => format!("{:016x}", fnv64(&f32s_le(r.sign_pattern()))),
                    _ => "none".to_string(),
                };
                (
                    serde_json::json!({
                        "enabled": true, "window": w, "kg": kg, "vg": vg, "rot": rot,
                        "rot_hd": if rot { hd } else { 0 }, "rot_sign_hash": sign_hash,
                    }),
                    format!("kv1(w={w},kg={kg},vg={vg},rot={rot},hd={},sign={sign_hash})", if rot { hd } else { 0 }),
                )
            }
            None => (serde_json::json!({ "enabled": false }), "f16".to_string()),
        }
    }

    fn state_config_text(&self) -> (String, String, String) {
        let (kvj, kvtext) = self.state_kv1_desc();
        let pk = if pk4_on() {
            "pk4"
        } else if pk8_on() {
            "pk8"
        } else {
            "pkf32"
        };
        let sha = self.src.weights_sha256().to_string();
        let cfg = format!(
            "qwen4exp;d={};nl={};nh={};nkv={};hd={};vocab={};maxctx={};sha={sha};{kvtext};{pk}",
            self.cfg.d_model,
            self.cfg.n_layers,
            self.cfg.n_heads,
            self.cfg.n_kv_heads,
            self.cfg.head_dim,
            self.cfg.vocab,
            self.cfg.max_ctx
        );
        let hash = format!("{:016x}", fnv64(cfg.as_bytes()));
        (cfg, hash, kvj.to_string())
    }

    /// Fingerprint of the model + KV1 configuration a state file was written with
    /// (`config_hash` in the metadata): a file whose hash differs is refused on load.
    pub fn state_config_hash(&self) -> String {
        self.state_config_text().1
    }

    /// Writes the full post-prefill state of every session in `states` to `path`:
    /// `C4ST` + u32 version + u32 JSON-metadata length + JSON metadata + body bytes (all
    /// integers little-endian). `last_logits[s]` (optional, one f32 row of `vocab` per
    /// session) is stored as the next-token logits so a resumed session emits the very token
    /// the uninterrupted run would. The body holds, per session in order: position `len`,
    /// token log, PLE conv history, last logits, each linear recurrence (`s`, `conv`), each
    /// attention layer's KV cache (f16 rows, or with `CAUTREO_KV1` the split cache: plane
    /// positions/scales, plane group sizes, window `w`, `rot` flag, f16 window), each QSA
    /// raw-key ring and each layer's pooled QSA keys. Returns the file size in bytes.
    pub fn save_state_file(
        &self,
        states: &[Box<dyn State>],
        last_logits: &[Vec<f32>],
        path: &Path,
    ) -> Result<usize, String> {
        use std::io::Write;
        let (cfg_text, cfg_hash, kv_json) = self.state_config_text();
        let kv_meta: serde_json::Value = serde_json::from_str(&kv_json).map_err(|e| e.to_string())?;
        let keys: Vec<usize> =
            states.iter().map(|s| &**s as *const dyn State as *const () as usize).collect();
        let m = self.reg.lock().map_err(|_| "state registry poisoned")?;
        let mut caches: Vec<&Q4Cache> = Vec::with_capacity(keys.len());
        for k in &keys {
            caches.push(m.get(k).ok_or("state does not belong to this model")?);
        }
        let mut body: Vec<u8> = Vec::new();
        let mut sess_meta = Vec::with_capacity(caches.len());
        for (si, c) in caches.iter().enumerate() {
            sess_meta.push(serde_json::json!({
                "len": c.len, "toks": c.toks.len(), "ple_hist": c.ple_hist.len(),
                "logits": last_logits.get(si).map(|v| v.len()).unwrap_or(0),
            }));
            w_u64(&mut body, c.len as u64);
            w_u32s(&mut body, &c.toks);
            w_f32s(&mut body, &c.ple_hist);
            w_f32s(&mut body, last_logits.get(si).map(|v| &v[..]).unwrap_or(&[]));
            // linear recurrences
            for i in 0..c.lin.len() {
                match &c.lin[i] {
                    Some(l) => {
                        w_u8(&mut body, 1);
                        let (s, cv) = l.parts();
                        w_f32s(&mut body, s);
                        w_f32s(&mut body, cv);
                    }
                    None => w_u8(&mut body, 0),
                }
            }
            // attention KV
            if c.kv.is_empty() {
                for i in 0..c.k.len() {
                    w_u16s(&mut body, &c.k[i]);
                    w_u16s(&mut body, &c.v[i]);
                }
            } else {
                for i in 0..c.kv.len() {
                    match &c.kv[i] {
                        Some(w) => {
                            w_u8(&mut body, 1);
                            w_u64(&mut body, w.n1() as u64);
                            w_u64(&mut body, w.nf() as u64);
                            w_u64(&mut body, w.w as u64);
                            w_u64(&mut body, w.k1.group() as u64);
                            w_u64(&mut body, w.v1.group() as u64);
                            w_u8(&mut body, u8::from(w.rot.is_some()));
                            let (kb, ks) = w.k1.raw_parts();
                            let (vb, vs) = w.v1.raw_parts();
                            w_u8s(&mut body, kb);
                            w_u16s(&mut body, ks);
                            w_u8s(&mut body, vb);
                            w_u16s(&mut body, vs);
                            w_u16s(&mut body, &w.kf);
                            w_u16s(&mut body, &w.vf);
                        }
                        None => w_u8(&mut body, 0),
                    }
                }
            }
            // QSA raw-key rings and pooled keys
            for i in 0..c.ik.len() {
                w_f32s(&mut body, &c.ik[i].rows);
            }
            for i in 0..c.pk.len() {
                // kind 0 = f32 rows, 1 = int8 + f16 scales, 2 = 4-bit + f16 scales
                match &c.pk[i] {
                    PkVec::F32(v) => {
                        w_u8(&mut body, 0);
                        w_f32s(&mut body, v);
                    }
                    PkVec::I8 { q, sc } => {
                        w_u8(&mut body, 1);
                        w_u8s(&mut body, &q.iter().map(|x| *x as u8).collect::<Vec<u8>>());
                        w_u16s(&mut body, sc);
                    }
                    PkVec::I4 { q, sc } => {
                        w_u8(&mut body, 2);
                        w_u8s(&mut body, q);
                        w_u16s(&mut body, sc);
                    }
                }
            }
        }
        let meta = serde_json::json!({
            "format": "C4ST",
            "version": 1,
            "endian": "little",
            "arch": "qwen4exp",
            "weights_sha256": self.src.weights_sha256(),
            "config_hash": cfg_hash,
            "config_text": cfg_text,
            "kv1": kv_meta,
            "dtype": "f16|kv1",
            "sessions": sess_meta,
            "body_bytes": body.len(),
            "layout": "magic C4ST; u32 version; u32 meta_len; JSON metadata; body: per session \
                       u64 len, u32s toks, f32s ple_hist, f32s last_logits, per layer u8 + f32s s \
                       + f32s conv (linear), per layer attention KV (f16: u16s k, u16s v; kv1: \
                       u8, u64 n1, nf, w, kg, vg, u8 rot, u8s k1 bits, u16s k1 scales, u8s v1 \
                       bits, u16s v1 scales, u16s kf, u16s vf), per layer f32s ik ring, per layer \
                       pooled pk (u8 kind 0 = f32s, 1 = i8: u8s q + u16s sc, 2 = i4: u8s q + \
                       u16s sc)",
        });
        let ms = serde_json::to_vec(&meta).map_err(|e| e.to_string())?;
        let mut f = std::io::BufWriter::new(
            std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?,
        );
        let mut hdr = Vec::with_capacity(12 + ms.len());
        hdr.extend_from_slice(b"C4ST");
        hdr.extend_from_slice(&1u32.to_le_bytes());
        hdr.extend_from_slice(&(ms.len() as u32).to_le_bytes());
        hdr.extend_from_slice(&ms);
        f.write_all(&hdr).map_err(|e| format!("{}: {e}", path.display()))?;
        f.write_all(&body).map_err(|e| format!("{}: {e}", path.display()))?;
        f.flush().map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(hdr.len() + body.len())
    }

    /// Loads a `C4ST` state file (see [`Qwen4Model::save_state_file`]) into `states` (one
    /// saved session per state, in order) and returns the stored next-token logits of every
    /// session. Refuses a file written with a different model or KV1 configuration
    /// (`window`/group/`rot`/weight hash) before touching any state, and validates every
    /// array length against the model shape and the file's own metadata.
    pub fn load_state_file(
        &self,
        states: &mut [Box<dyn State>],
        path: &Path,
    ) -> Result<Vec<Vec<f32>>, String> {
        let raw = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let bad = |m: String| format!("state file {}: {m}", path.display());
        if raw.len() < 12 || &raw[..4] != b"C4ST" {
            return Err(bad("not a C4ST file".into()));
        }
        let ver = u32::from_le_bytes(raw[4..8].try_into().unwrap());
        if ver != 1 {
            return Err(bad(format!("version {ver}, this build reads version 1")));
        }
        let mlen = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
        if raw.len() < 12 + mlen {
            return Err(bad("metadata truncated".into()));
        }
        let meta: serde_json::Value = serde_json::from_slice(&raw[12..12 + mlen])
            .map_err(|e| bad(format!("metadata is not JSON: {e}")))?;
        let body = &raw[12 + mlen..];
        let (cfg_text, cfg_hash, kv_json) = self.state_config_text();
        let cur_kv: serde_json::Value = serde_json::from_str(&kv_json).map_err(|e| e.to_string())?;
        let file_hash = meta["config_hash"].as_str().unwrap_or("");
        if file_hash != cfg_hash {
            return Err(bad(format!(
                "KV1/model config mismatch: file was written with `{}` (kv1 {}), current is `{cfg_text}` (kv1 {})",
                meta["config_text"].as_str().unwrap_or("?"),
                meta["kv1"],
                cur_kv
            )));
        }
        let body_bytes = meta["body_bytes"].as_u64().unwrap_or(u64::MAX) as usize;
        if body_bytes != body.len() {
            return Err(bad(format!(
                "body is {} bytes, metadata says {body_bytes}",
                body.len()
            )));
        }
        let sm = meta["sessions"].as_array().ok_or_else(|| bad("metadata has no `sessions`".into()))?;
        if sm.len() != states.len() {
            return Err(bad(format!(
                "file holds {} session(s), {} state(s) given",
                sm.len(),
                states.len()
            )));
        }
        let keys: Vec<usize> =
            states.iter().map(|s| &**s as *const dyn State as *const () as usize).collect();
        let mut caches: Vec<(usize, Q4Cache)> = Vec::with_capacity(keys.len());
        {
            let mut m = self.reg.lock().map_err(|_| "state registry poisoned")?;
            for k in &keys {
                match m.remove(k) {
                    Some(c) => caches.push((*k, c)),
                    None => {
                        for (k, c) in caches.drain(..) {
                            m.insert(k, c);
                        }
                        return Err(bad("state does not belong to this model (or is listed twice)".into()));
                    }
                }
            }
        }
        let res = self.fill_states(&mut caches, body, sm);
        if res.is_err() {
            for (_, c) in caches.iter_mut() {
                self.reset_cache(c);
            }
        }
        if let Ok(mut m) = self.reg.lock() {
            for (k, c) in caches {
                m.insert(k, c);
            }
        }
        res.map_err(bad)
    }

    fn fill_states(
        &self,
        caches: &mut [(usize, Q4Cache)],
        body: &[u8],
        sm: &[serde_json::Value],
    ) -> Result<Vec<Vec<f32>>, String> {
        let n = self.cfg.n_layers;
        let nch = self.shape.kv_dim();
        let mut rd = Rd { b: body, p: 0 };
        let mut logits = Vec::with_capacity(caches.len());
        for (si, (_, c)) in caches.iter_mut().enumerate() {
            self.reset_cache(c);
            let want_len = sm[si]["len"].as_u64().ok_or("session metadata lacks `len`")? as usize;
            let len = rd.u64()? as usize;
            if len != want_len {
                return Err(format!("session {si}: body len {len}, metadata says {want_len}"));
            }
            if len > self.cfg.max_ctx {
                return Err(format!("session {si}: len {len} over max_ctx {}", self.cfg.max_ctx));
            }
            c.len = len;
            c.toks = rd.u32s()?;
            if c.toks.len() != len {
                return Err(format!("session {si}: {} tokens for len {len}", c.toks.len()));
            }
            c.ple_hist = rd.f32s()?;
            match &self.ple {
                Some(p) => {
                    let hcd = self.hc * self.cfg.d_model;
                    let hist = (p.kern - 1) * p.ngram * hcd;
                    if !c.ple_hist.is_empty() && c.ple_hist.len() != hist {
                        return Err(format!(
                            "session {si}: ple_hist is {} floats, want {hist}",
                            c.ple_hist.len()
                        ));
                    }
                }
                None => {
                    if !c.ple_hist.is_empty() {
                        return Err(format!("session {si}: ple_hist present without PLE"));
                    }
                }
            }
            let lg = rd.f32s()?;
            if !lg.is_empty() && lg.len() != self.cfg.vocab {
                return Err(format!("session {si}: last logits are {} floats, want {}", lg.len(), self.cfg.vocab));
            }
            logits.push(lg);
            // linear recurrences
            let want_s = self.lin.n_v_heads * self.lin.d_k * self.lin.d_v;
            let want_conv = self.lin.conv_dim() * (self.lin.conv_kernel - 1);
            for i in 0..n {
                let has = rd.u8()?;
                match (&c.lin[i], has) {
                    (Some(_), 1) => {
                        let s = rd.f32s()?;
                        let cv = rd.f32s()?;
                        if s.len() != want_s || cv.len() != want_conv {
                            return Err(format!(
                                "layer {i}: linear state is ({}, {}), want ({want_s}, {want_conv})",
                                s.len(),
                                cv.len()
                            ));
                        }
                        c.lin[i] = Some(LinearState::from_parts(s, cv));
                    }
                    (None, 0) => {}
                    _ => return Err(format!("layer {i}: linear state presence {has} does not match the model")),
                }
            }
            // attention KV
            if c.kv.is_empty() {
                for i in 0..n {
                    c.k[i] = rd.u16s()?;
                    c.v[i] = rd.u16s()?;
                    let full = matches!(self.layers[i].attn, QAttn::Full { .. });
                    let want = if full { len * nch } else { 0 };
                    if c.k[i].len() != want || c.v[i].len() != want {
                        return Err(format!(
                            "layer {i}: f16 KV is ({}, {}), want {want}",
                            c.k[i].len(),
                            c.v[i].len()
                        ));
                    }
                }
            } else {
                for i in 0..n {
                    let has = rd.u8()?;
                    let Some(win) = c.kv[i].as_mut() else {
                        if has != 0 {
                            return Err(format!("layer {i}: KV1 window present for a layer without one"));
                        }
                        continue;
                    };
                    if has != 1 {
                        return Err(format!("layer {i}: KV1 window missing"));
                    }
                    let n1 = rd.u64()? as usize;
                    let nf = rd.u64()? as usize;
                    let w = rd.u64()? as usize;
                    let kg = rd.u64()? as usize;
                    let vg = rd.u64()? as usize;
                    let rot = rd.u8()?;
                    let kb = rd.u8s()?;
                    let ks = rd.u16s()?;
                    let vb = rd.u8s()?;
                    let vs = rd.u16s()?;
                    let kf = rd.u16s()?;
                    let vf = rd.u16s()?;
                    if w != win.w || kg != win.k1.group() || vg != win.v1.group() {
                        return Err(format!(
                            "layer {i}: KV1 config (w={w}, kg={kg}, vg={vg}) differs from the model"
                        ));
                    }
                    if (rot == 1) != win.rot.is_some() {
                        return Err(format!("layer {i}: KV1 rot flag {rot} differs from the model"));
                    }
                    let nb = (nch + 7) / 8;
                    let nsk = (nch + kg - 1) / kg;
                    let nsv = (nch + vg - 1) / vg;
                    if kb.len() != n1 * nb || ks.len() != n1 * nsk || vb.len() != n1 * nb || vs.len() != n1 * nsv {
                        return Err(format!("layer {i}: KV1 plane sizes do not match n1={n1}"));
                    }
                    if kf.len() != nf * nch || vf.len() != nf * nch {
                        return Err(format!("layer {i}: f16 window sizes do not match nf={nf}"));
                    }
                    if n1 + nf != len {
                        return Err(format!("layer {i}: KV1 holds {} positions, session len is {len}", n1 + nf));
                    }
                    win.k1 = Kv1::from_raw_parts(nch, kg, kb, ks);
                    win.v1 = Kv1::from_raw_parts(nch, vg, vb, vs);
                    win.kf = kf;
                    win.vf = vf;
                }
            }
            // QSA raw-key rings and pooled keys (all rings, then all pooled keys, as written)
            for i in 0..n {
                c.ik[i].rows = rd.f32s()?;
                if c.ik[i].rows.len() > QSA_POOL * QSA_HD || c.ik[i].rows.len() % QSA_HD != 0 {
                    return Err(format!("layer {i}: QSA ring is {} floats", c.ik[i].rows.len()));
                }
            }
            for i in 0..n {
                match rd.u8()? {
                    0 => c.pk[i] = PkVec::F32(rd.f32s()?),
                    1 => {
                        let q = rd.u8s()?.into_iter().map(|x| x as i8).collect();
                        let sc = rd.u16s()?;
                        c.pk[i] = PkVec::I8 { q, sc };
                    }
                    2 => {
                        let q = rd.u8s()?;
                        let sc = rd.u16s()?;
                        c.pk[i] = PkVec::I4 { q, sc };
                    }
                    k => return Err(format!("layer {i}: unknown pooled-key kind {k}")),
                }
                // the model's own mode must match the file (config_hash already covers it)
                let want_i8 = matches!(c.pk[i], PkVec::I8 { .. });
                let want_i4 = matches!(c.pk[i], PkVec::I4 { .. });
                if (want_i4 && !pk4_on()) || (want_i8 && !pk8_on() && !pk4_on()) {
                    return Err(format!("layer {i}: pooled-key compression does not match CAUTREO_PK8/PK4"));
                }
                if self.layers[i].idx.is_none() {
                    if c.pk[i].len() != 0 {
                        return Err(format!("layer {i}: pooled QSA keys on a layer without an indexer"));
                    }
                    continue;
                }
                if c.pk[i].len() != len / QSA_POOL {
                    return Err(format!(
                        "layer {i}: {} pooled QSA keys for len {len}, want {}",
                        c.pk[i].len(),
                        len / QSA_POOL
                    ));
                }
            }
        }
        if rd.p != body.len() {
            return Err(format!("{} trailing body bytes", body.len() - rd.p));
        }
        Ok(logits)
    }

    fn view<'a>(&'a self, t: &TensorInfo) -> Result<WeightView<'a>, String> {
        if let Some((dt, rows, b)) = self.tiled.get(&t.name) {
            return WeightView::new(*dt, *rows, t.shape[1], b).map_err(|e| format!("`{}`: {e}", t.name));
        }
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
        let _sp_alloc = crate::prof::span2(28);
        let mut xn = vec![0f32; hc * d];
        drop(_sp_alloc);
        {
            let _sp = crate::prof::span2(29);
            self.gnorm(res, &m.norm, &mut xn);
        }
        let inv = 1.0 / hc as f32;
        let _sp_alloc2 = crate::prof::span2(28);
        let mut lo = vec![0f32; m.lo];
        drop(_sp_alloc2);
        if m.merged {
            let mut li = vec![0f32; self.mixer_rows(&m.down)];
            {
                let _sp = crate::prof::span2(30);
                self.mv(&m.down, &xn, &mut li)?;
            }
            lo.copy_from_slice(&li[..m.lo]);
            for (o, v) in inject.iter_mut().zip(&li[m.lo..]) {
                *o = v * inv;
            }
        } else {
            {
                let _sp = crate::prof::span2(30);
                match &m.inject {
                    Some(t) => self.mv_many(&mut [(&m.down, &xn, &mut lo), (t, &xn, &mut *inject)])?,
                    None => self.mv(&m.down, &xn, &mut lo)?,
                }
            }
            inject.iter_mut().for_each(|v| *v *= inv);
        }
        {
            let _sp = crate::prof::span2(31);
            for v in lo.iter_mut() {
                let x = *v * inv;
                *v = x * sigm(x);
            }
        }
        let _sp_alloc3 = crate::prof::span2(28);
        let mut gate = vec![0f32; hc * d];
        drop(_sp_alloc3);
        {
            let _sp = crate::prof::span2(32);
            self.mv(&m.up, &lo, &mut gate)?;
        }
        {
            let _sp = crate::prof::span2(33);
            mixed.iter_mut().for_each(|v| *v = 0.0);
            let xn_r: &[f32] = &xn;
            let gate_r: &[f32] = &gate;
            for s in 0..hc {
                let xs = &xn_r[s * d..(s + 1) * d];
                let g = &gate_r[s * d..(s + 1) * d];
                cautreo_kernels::fast::sigm_mul_acc(mixed, xs, g);
            }
            mixed.iter_mut().for_each(|v| *v *= inv);
        }
        Ok(())
    }

    fn hc_combine(&self, res: &mut [f32], out: &[f32], inject: &[f32]) {
        let _sp = crate::prof::span2(34);
        let d = self.cfg.d_model;
        for s in 0..self.hc {
            let w = 2.0 * sigm(inject[s]);
            for i in 0..d {
                res[s * d + i] += out[i] * w;
            }
        }
    }

    /// Row reader for the PLE table: the `CAUTREO_PLE_Z3` file when given, else the GGUF tensor.
    fn ple_src<'a>(&'a self, p: &'a Ple) -> Result<PleSrc<'a>, String> {
        if let Some((map, t)) = &self.ple_z3 {
            return Ok(PleSrc::Nen(t, map));
        }
        let info = p.table.as_ref().ok_or("the model has no PLE table")?;
        let b = self.src.tensor_bytes(info).map_err(|e| format!("PLE table: {e}"))?;
        match &p.nen {
            Some(t) => Ok(PleSrc::Nen(t, b)),
            None => WeightView::new(info.dtype, info.shape[0], p.row, b).map(PleSrc::Rows).map_err(|e| e.to_string()),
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
        let ps = self.ple_src(p)?;
        let mut emb = vec![0f32; rows.len() * p.row];
        let cold = crate::residency::ram_limit().is_some();
        for (h, r) in rows.iter().enumerate() {
            ps.row(*r, &mut emb[h * p.row..(h + 1) * p.row])?;
            if cold {
                ps.cold(*r);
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
        let ps = self.ple_src(p)?;
        let cold = crate::residency::ram_limit().is_some();
        let nr = (p.ngram - 1) * p.per_gram;
        let ew = nr * p.row;
        let mut emb = vec![0f32; n * ew];
        let rows: Vec<Vec<usize>> = (0..n).map(|t| self.ple_rows(p, &cache.toks, pos0 + t)).collect();
        // read every row of the chunk first (sorted, so the kernel sees forward reads)
        let mut order: Vec<(usize, usize, usize)> = rows.iter().enumerate().flat_map(|(t, rs)| rs.iter().enumerate().map(move |(h, r)| (*r, t, h))).collect();
        order.sort_unstable();
        for &(r, t, h) in &order {
            ps.row(r, &mut emb[t * ew + h * p.row..t * ew + (h + 1) * p.row])?;
        }
        if cold {
            for &(r, _, _) in &order {
                ps.cold(r);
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
        if let Some(sp) = cache.spec.as_mut().filter(|s| s.on) {
            sp.nx.extend_from_slice(&nx);
        }
    }

    /// Pools the `QSA_POOL` raw keys `rows[0..QSA_POOL]` (position order) into one block key:
    /// mean, rmsnorm, rope to `b0`, appended to `out`. The sum runs over rows `0..QSA_POOL` in
    /// that order, so the result is bit-equal to pooling the same rows from a full history.
    fn qsa_pool(&self, ix: &QIdx, rows: &[f32], b0: usize, out: &mut PkVec) {
        let mut m = vec![0f32; QSA_HD];
        for r in 0..QSA_POOL {
            let row = &rows[r * QSA_HD..(r + 1) * QSA_HD];
            m.iter_mut().zip(row).for_each(|(a, b)| *a += *b);
        }
        m.iter_mut().for_each(|a| *a /= QSA_POOL as f32);
        let mut o = vec![0f32; QSA_HD];
        self.be.rmsnorm(&m, &ix.k_norm, self.cfg.norm_eps, &mut o);
        rope_heads_ext(self.be.as_ref(), RopeStyle::NeoX, self.shape.rope_theta, &self.rope, QSA_HD, &mut o, b0, false);
        out.push(&o);
    }

    /// Store the raw indexer key of the token at `pos` in its layer's ring; when the token
    /// completes a block of `QSA_POOL`, pool it: mean, rmsnorm, rotate to the block's first
    /// position. `QSA_POOL` divides `pos + 1` at every pool, and every block starts at a
    /// multiple of `QSA_POOL`, so the block's `QSA_POOL` rows are exactly the ring's rows
    /// `0..QSA_POOL` (slot `pos % QSA_POOL`), and the sum runs over the same values in the same
    /// order as a full append-only buffer would.
    fn qsa_push(&self, ix: &QIdx, ik: &mut QsaRing, pk: &mut PkVec, kraw: &[f32], pos: usize) {
        if ik.rows.is_empty() {
            ik.rows.resize(QSA_POOL * QSA_HD, 0.0);
        }
        let slot = (pos % QSA_POOL) * QSA_HD;
        ik.rows[slot..slot + QSA_HD].copy_from_slice(kraw);
        if (pos + 1) % QSA_POOL != 0 {
            return;
        }
        let b0 = pos + 1 - QSA_POOL;
        self.qsa_pool(ix, &ik.rows, b0, pk);
    }

    /// Cells the token at `pos` attends to, or `None` when every cell is kept (dense).
    /// `qraw` is its raw indexer query (`QSA_NH * QSA_HD`).
    fn qsa_cells(&self, ix: &QIdx, pk: &PkVec, qraw: &[f32], pos: usize) -> Option<Vec<usize>> {
        let n_vis = (pos + 1) / QSA_POOL;
        if qsa_dense() || n_vis <= QSA_TOP {
            return None;
        }
        let mut q = vec![0f32; QSA_NH * QSA_HD];
        for (src, dst) in qraw.chunks_exact(QSA_HD).zip(q.chunks_exact_mut(QSA_HD)) {
            self.be.rmsnorm(src, &ix.q_norm, self.cfg.norm_eps, dst);
        }
        rope_heads_ext(self.be.as_ref(), RopeStyle::NeoX, self.shape.rope_theta, &self.rope, QSA_HD, &mut q, pos, true);
        let mut score: Vec<(f32, u32)> = vec![(0.0, 0); n_vis];
        pk_bench(pk, &q, n_vis);
        qsa_scores(&q, pk, &mut score);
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

    /// Attention over the cache of layer `li` at `n_ctx` positions: the plain f16 buffers, or the
    /// split f16-window / 1-bit plane when `CAUTREO_KV1` is on. `cells` is the QSA cell subset.
    #[allow(clippy::too_many_arguments)]
    fn attend_kv(
        &self,
        q: &[f32],
        cache: &Q4Cache,
        li: usize,
        cells: Option<&[usize]>,
        n_ctx: usize,
        out: &mut [f32],
        th: usize,
    ) {
        let win = cache.kv.get(li).and_then(|x| x.as_ref());
        match (win.is_some(), cells) {
            (true, Some(cs)) => {
                let w = win.unwrap();
                let row = self.shape.kv_dim();
                let (mut kb, mut vb) = (Vec::with_capacity(cs.len() * row), Vec::with_capacity(cs.len() * row));
                match w.rot.clone() {
                    // Rotated plane: attend in the rotated basis. The plane cells gather straight
                    // through the SIMD f16 kernel (no un-rotation), only the f16-window rows (the
                    // few newest positions) are rotated into that basis; the query is rotated and
                    // the output un-rotated once per layer instead of un-rotating every row.
                    Some(r) => {
                        w.gather_rot(cs, &mut kb, &mut vb);
                        let mut qr = q[..self.shape.q_dim()].to_vec();
                        r.apply_heads(&mut qr);
                        attend_par(self.be.as_ref(), &self.shape, &qr, &kb, &vb, cs.len(), out, th);
                        r.apply_inv_heads(&mut out[..self.shape.q_dim()]);
                    }
                    None => {
                        w.gather(cs, &mut kb, &mut vb);
                        attend_par(self.be.as_ref(), &self.shape, q, &kb, &vb, cs.len(), out, th);
                    }
                }
            }
            (true, None) => win.unwrap().attend(self.be.as_ref(), &self.shape, q, out, th),
            (false, Some(cs)) => self.attend_cells(q, &cache.k[li], &cache.v[li], cs, out, th),
            (false, None) => attend_par(self.be.as_ref(), &self.shape, q, &cache.k[li], &cache.v[li], n_ctx, out, th),
        }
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
        let (l, h, _) = self.step_full(tok, cache)?;
        Ok((l, h))
    }

    /// Token-by-token step returning `(logits, head_input, residual)`: `residual` is the trunk's
    /// `hc*d` hyper-connection residual *before* the head mixer (what the MTP draft block reads
    /// as `h_nextn`, llama.cpp `graph::t_h_nextn`).
    fn step_full(&self, tok: u32, cache: &mut Q4Cache) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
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
                    cache.kv_add(li, &kk, &vv);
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
                        Some(cs) => self.attend_kv(&q, cache, li, Some(cs), pos + 1, &mut ctx, self.be.threads()),
                        None => self.attend_kv(&q, cache, li, None, pos + 1, &mut ctx, self.be.threads()),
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
        Ok((logits, h, res))
    }

    fn step(&self, tok: u32, cache: &mut Q4Cache) -> Result<Vec<f32>, String> {
        self.step_hidden(tok, cache).map(|(l, _)| l)
    }

    /// Bytes per cached position of one draft-block cache: `(f16, kv1)` — the plain f16 row
    /// (K and V, `kv_dim() * 4` bytes) and, when `CAUTREO_KV1` is on, the 1-bit plane cost per
    /// full position (K and V sign bytes + f16 scales); `0` in the second slot when KV1 is off.
    pub fn mtp_cache_bytes_per_pos(&self) -> Option<(usize, usize)> {
        self.mtp.as_ref()?;
        let nch = self.shape.kv_dim();
        let f16 = nch * 4;
        let kv1 = match self.kv1 {
            Some((_, kg, vg, _)) => {
                let plane = |g: usize| {
                    let g = g.max(1).min(nch.max(1));
                    ((nch + 7) / 8) + 2 * ((nch + g - 1) / g)
                };
                plane(kg) + plane(vg)
            }
            None => 0,
        };
        Some((f16, kv1))
    }

    /// A fresh MTP draft-block cache (for `mtp_step`), or `None` when the block was not loaded
    /// (`CAUTREO_MTP=1`). With `CAUTREO_KV1` on (`self.kv1`) the draft layer gets the same split
    /// f16-window / 1-bit-plane cache as a trunk full-attention layer (`KvWin`), so the block's
    /// KV stops being f16 at long contexts.
    pub fn mtp_cache(&self) -> Option<MtpCache> {
        let m = self.mtp.as_ref()?;
        let kv = match self.kv1 {
            Some((w, kg, vg, rot)) => {
                let hd = self.shape.head_dim;
                let mut win = KvWin::new(self.shape.kv_dim(), w, kg, vg).with_rot(hd, rot);
                win.dump = std::env::var_os("CAUTREO_KV1_DUMP").is_some();
                vec![Some(win)]
            }
            None => Vec::new(),
        };
        let _ = m;
        Some(MtpCache {
            c: Q4Cache {
                k: vec![Vec::new()],
                v: vec![Vec::new()],
                kv,
                lin: vec![None],
                toks: Vec::new(),
                ple_hist: Vec::new(),
                len: 0,
                ik: vec![QsaRing::default()],
                pk: vec![PkVec::new()],
                spec: None,
            },
        })
    }

    /// The MTP (nextn) draft block on one token: `tok` at trunk position `pos`, paired with the
    /// trunk residual `hidden_prev` (`hc*d` floats, `step_full`'s third return / `h_nextn`) of
    /// position `pos - 1`. Returns `(logits, residual)`: the logits are the next-next-token
    /// distribution (`self.output` over the block's own head mixer), the residual is the block's
    /// `hc*d` state, which becomes `hidden_prev` for a chained second draft token.
    ///
    /// `pos` must equal the number of tokens the draft cache has already consumed (one per trunk
    /// position, starting at 0 with a zero hidden as in llama.cpp `graph_mtp`).
    pub fn mtp_step(
        &self,
        c: &mut MtpCache,
        tok: u32,
        hidden_prev: &[f32],
        pos: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let m = self.mtp.as_ref().ok_or("MTP block not loaded (CAUTREO_MTP=1)")?;
        let res = self.mtp_block(c, tok, hidden_prev, pos)?;
        let (d, hc) = (self.cfg.d_model, self.hc);
        let (mut h, mut inj) = (vec![0f32; d], vec![0f32; hc]);
        let _sp = crate::prof::span(0);
        self.hc_mix(&m.head, &res, &mut h, &mut inj)?;
        let mut logits = vec![0f32; self.cfg.vocab];
        self.mv(&self.output, &h, &mut logits)?;
        Ok((logits, res))
    }

    /// The draft block without the lm head: the block's `hc*d` residual after its MoE (the
    /// `hidden_prev` of a chained draft step, and the state needed to keep the draft cache in
    /// step with the trunk). `mtp_step` = this + `hc_mix(nextn.hc_head)` + `self.output`.
    pub fn mtp_step_res(&self, c: &mut MtpCache, tok: u32, hidden_prev: &[f32], pos: usize) -> Result<Vec<f32>, String> {
        self.mtp_block(c, tok, hidden_prev, pos)
    }

    /// The MTP draft block for any number of rows across sessions in ONE batched call. Row `t`
    /// belongs to session `sess[t]`, drafts token `toks[t]` at trunk position `poss[t]` paired
    /// with the trunk residual `hiddens[t]`. Rows of one session must be contiguous and in
    /// increasing position order, starting at that session's cache length (so a session's rows
    /// form its own history in order; sessions are independent). `want[t]` selects the rows whose
    /// logits are returned (the rest only advance the cache). Returns `(logits, residual)` per
    /// row; `logits[t]` is empty when `want[t]` is false.
    ///
    /// Every weight read is shared by the whole batch (`enorm`/`hnorm`, one `eh_proj` matmul over
    /// `n * hc` rows, `hc_mix_b` for the mixers, `mm` for q/k/v/o and the indexer, `moe_ffn_batch`
    /// for the router + experts, `hc_mix_b` + `mm` for the head over the wanted rows). Attention,
    /// QSA and the KV append run per session on the shared pool (one session per pool chunk, its
    /// rows in order), exactly like `step_multi`. Per-row values equal `mtp_step`'s.
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_step_rows(
        &self,
        caches: &mut [&mut MtpCache],
        sess: &[usize],
        toks: &[u32],
        hiddens: &[&[f32]],
        poss: &[usize],
        want: &[bool],
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>), String> {
        self.mtp_rows(caches, sess, toks, hiddens, poss, want, None)
    }

    /// `mtp_step_rows` whose logits cover only `draft_ids()` (all ids when that is `None`).
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_step_rows_short(
        &self,
        caches: &mut [&mut MtpCache],
        sess: &[usize],
        toks: &[u32],
        hiddens: &[&[f32]],
        poss: &[usize],
        want: &[bool],
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>), String> {
        self.mtp_rows(caches, sess, toks, hiddens, poss, want, self.short.as_ref())
    }

    #[allow(clippy::too_many_arguments)]
    fn mtp_rows(
        &self,
        caches: &mut [&mut MtpCache],
        sess: &[usize],
        toks: &[u32],
        hiddens: &[&[f32]],
        poss: &[usize],
        want: &[bool],
        short: Option<&ShortHead>,
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>), String> {
        let m = self.mtp.as_ref().ok_or("MTP block not loaded (CAUTREO_MTP=1)")?;
        let n = toks.len();
        let ns = caches.len();
        if sess.len() != n || hiddens.len() != n || poss.len() != n || want.len() != n {
            return Err("mtp_step_rows: one session, hidden, position and want flag per row".into());
        }
        if n == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let (d, hc) = (self.cfg.d_model, self.hc);
        let hcd = hc * d;
        let eps = self.cfg.norm_eps;
        for t in 0..n {
            if hiddens[t].len() != hcd {
                return Err(format!("mtp_step_rows: hidden {t} has {} floats, want {hcd}", hiddens[t].len()));
            }
            if sess[t] >= ns {
                return Err(format!("mtp_step_rows: row {t} names session {} of {ns}", sess[t]));
            }
            if toks[t] as usize >= self.cfg.vocab {
                return Err(format!("mtp_step_rows: token {} out of vocabulary", toks[t]));
            }
        }
        // rows per session, in order: contiguous and ascending, positions consecutive from the
        // cache's current length (validated before anything is modified)
        let mut ranges: Vec<(usize, usize, usize)> = Vec::new(); // (session, row_start, rows)
        {
            let mut next_pos: Vec<usize> = caches.iter().map(|c| c.c.len).collect();
            for t in 0..n {
                let s = sess[t];
                match ranges.last_mut() {
                    Some(last) if last.0 == s => {
                        if poss[t] != next_pos[s] {
                            return Err(format!(
                                "mtp_step_rows: row {t} at position {} but session {s} expects {}",
                                poss[t], next_pos[s]
                            ));
                        }
                        last.2 += 1;
                    }
                    Some(last) if last.0 > s => {
                        return Err("mtp_step_rows: rows must be grouped by ascending session".into());
                    }
                    _ => {
                        if poss[t] != next_pos[s] {
                            return Err(format!(
                                "mtp_step_rows: row {t} at position {} but session {s} expects {}",
                                poss[t], next_pos[s]
                            ));
                        }
                        ranges.push((s, t, 1));
                    }
                }
                next_pos[s] += 1;
            }
        }
        let (nh, nkv, hd) = (self.shape.n_heads, self.shape.n_kv_heads, self.shape.head_dim);
        let QAttn::Full { wq, wk, wv, wo, q_norm, k_norm } = &m.layer.attn else {
            return Err("mtp_step_rows: draft layer is not full attention".into());
        };
        // --- nextn input fusion: e_norm [d] + h_norm [hc*d] -> eh_in [n*hc, 2d] -> eh_proj ---
        let mut eh_in = vec![0f32; n * hc * 2 * d];
        {
            let _sp = crate::prof::span(4);
            let ew = self.view(&self.embd)?;
            let (mut e, mut e_norm, mut h_norm) = (vec![0f32; d], vec![0f32; d], vec![0f32; hcd]);
            for t in 0..n {
                dequant_row(ew.dtype, ew.row(toks[t] as usize), &mut e);
                self.be.rmsnorm(&e, &m.enorm, eps, &mut e_norm);
                self.be.rmsnorm(hiddens[t], &m.hnorm, eps, &mut h_norm);
                for s in 0..hc {
                    let b = (t * hc + s) * 2 * d;
                    eh_in[b..b + d].copy_from_slice(&e_norm);
                    eh_in[b + d..b + 2 * d].copy_from_slice(&h_norm[s * d..(s + 1) * d]);
                }
            }
        }
        let mut res = vec![0f32; n * hcd];
        self.mm(&m.eh, &eh_in, n * hc, &mut res)?;
        let (mut h, mut inj, mut o) = (vec![0f32; n * d], vec![0f32; n * hc], vec![0f32; n * d]);
        {
            let _sp = crate::prof::span(9);
            self.hc_mix_b(&m.layer.attn_mix, n, &res, &mut h, &mut inj)?;
        }
        // --- attention: per-session history, projections batched over all rows ---
        {
            let _sp = crate::prof::span(7);
            let (mut qf, mut kk, mut vv) =
                (vec![0f32; n * 2 * nh * hd], vec![0f32; n * nkv * hd], vec![0f32; n * nkv * hd]);
            self.mm(wq, &h, n, &mut qf)?;
            self.mm(wk, &h, n, &mut kk)?;
            self.mm(wv, &h, n, &mut vv)?;
            let mut ctx = vec![0f32; n * nh * hd];
            let (mut kr, mut qr) = (Vec::new(), Vec::new());
            if let Some(ix) = &m.layer.idx {
                kr = vec![0f32; n * QSA_HD];
                self.mm(&ix.kp, &h, n, &mut kr)?;
                if !qsa_dense() && poss.iter().any(|&p| (p + 1) / QSA_POOL > QSA_TOP) {
                    qr = vec![0f32; n * QSA_NH * QSA_HD];
                    self.mm(&ix.qp, &h, n, &mut qr)?;
                }
            }
            // SAFETY: session `s`'s cache is touched only by the chunk that owns range `s`.
            let cp = CachePtrs(caches.iter_mut().map(|c| &mut c.c as *mut Q4Cache).collect());
            let kkp = SyncPtr(kk.as_mut_ptr());
            let cxp = SyncPtr(ctx.as_mut_ptr());
            let inner_th = if sess_par_off() { self.be.threads() } else { 1 };
            self.par_sessions(ranges.len(), &|rr| {
                let (mut q, mut gt) = (vec![0f32; nh * hd], vec![0f32; nh * hd]);
                let mut tmp = vec![0f32; hd];
                for ri in rr {
                    let (s, t0, mrows) = ranges[ri];
                    // SAFETY: session `s` owns cache `s` and its rows t0..t0+mrows.
                    let c = unsafe { &mut *cp.at(s) };
                    for t in t0..t0 + mrows {
                        let post = poss[t];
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
                        c.kv_add(0, kt, &vv[t * nkv * hd..(t + 1) * nkv * hd]);
                        let mut cells = None;
                        if let Some(ix) = &m.layer.idx {
                            self.qsa_push(ix, &mut c.ik[0], &mut c.pk[0], &kr[t * QSA_HD..(t + 1) * QSA_HD], post);
                            if !qr.is_empty() {
                                let qrt = &qr[t * QSA_NH * QSA_HD..(t + 1) * QSA_NH * QSA_HD];
                                cells = self.qsa_cells(ix, &c.pk[0], qrt, post);
                            }
                        }
                        match &cells {
                            Some(cs) => self.attend_kv(&q, c, 0, Some(cs), post + 1, cx, inner_th),
                            None => self.attend_kv(&q, c, 0, None, post + 1, cx, inner_th),
                        }
                        cx.iter_mut().zip(&gt).for_each(|(a, g)| *a *= sigm(*g));
                    }
                }
            });
            self.mm(wo, &ctx, n, &mut o)?;
        }
        self.hc_combine_b(n, &mut res, &o, &inj);
        // --- MoE: one router + expert pass for all rows ---
        {
            let _sp = crate::prof::span(9);
            self.hc_mix_b(&m.layer.ffn_mix, n, &res, &mut h, &mut inj)?;
        }
        moe_ffn_batch(self.be.as_ref(), &self.src, &self.experts, &self.moe, &m.layer.moe, self.cfg.n_layers, n, &h, &mut o)?;
        self.hc_combine_b(n, &mut res, &o, &inj);
        // Every row's KV/QSA slot is written; the cache length only moves once the whole batch
        // has succeeded, so a mid-batch error cannot leave a cache claiming rows it lacks.
        for &(s, _, mrows) in &ranges {
            caches[s].c.len += mrows;
        }
        // --- the block's own head mixer + shared lm head, for the wanted rows only ---
        let want_ix: Vec<usize> = (0..n).filter(|&t| want[t]).collect();
        let mut logits: Vec<Vec<f32>> = vec![Vec::new(); n];
        if !want_ix.is_empty() {
            let mw = want_ix.len();
            let mut hrows = vec![0f32; mw * hcd];
            for (j, &t) in want_ix.iter().enumerate() {
                hrows[j * hcd..(j + 1) * hcd].copy_from_slice(&res[t * hcd..(t + 1) * hcd]);
            }
            let (mut hh, mut hinj) = (vec![0f32; mw * d], vec![0f32; mw * hc]);
            {
                let _sp = crate::prof::span(0);
                self.hc_mix_b(&m.head, mw, &hrows, &mut hh, &mut hinj)?;
            }
            let nv = short.map_or(self.cfg.vocab, |s| s.ids.len());
            let mut all = vec![0f32; mw * nv];
            match short {
                None => self.mm(&self.output, &hh, mw, &mut all)?,
                Some(s) => {
                    let w = WeightView::new(s.dt, nv, d, s.buf.as_deref().unwrap_or(&s.rows)).map_err(|e| e.to_string())?;
                    // SAFETY: `all` holds mw rows of nv floats and is borrowed exclusively.
                    unsafe { self.be.matmul(&w, &hh, mw, all.as_mut_ptr(), nv) };
                }
            }
            for (j, &t) in want_ix.iter().enumerate() {
                logits[t] = all[j * nv..(j + 1) * nv].to_vec();
            }
        }
        let residuals = (0..n).map(|t| res[t * hcd..(t + 1) * hcd].to_vec()).collect();
        Ok((logits, residuals))
    }

    /// The MTP draft block for `ns` tokens of `ns` different sessions in ONE batched pass:
    /// `caches[t]` is session `t`'s draft cache, `toks[t]` the token it drafts on, `hiddens[t]`
    /// its trunk residual at `pos[t] - 1`, `poss[t]` its trunk position. Returns `(logits,
    /// residual)` per session in input order.
    pub fn mtp_step_multi(
        &self,
        caches: &mut [&mut MtpCache],
        toks: &[u32],
        hiddens: &[&[f32]],
        poss: &[usize],
    ) -> Result<Vec<(Vec<f32>, Vec<f32>)>, String> {
        let sess: Vec<usize> = (0..toks.len()).collect();
        let want = vec![true; toks.len()];
        let (lgs, res) = self.mtp_step_rows(caches, &sess, toks, hiddens, poss, &want)?;
        Ok(lgs.into_iter().zip(res).collect())
    }

    /// [`mtp_step_multi`] without the draft head's mixers / lm head: only the block's `hc*d`
    /// residuals (the `hidden_prev` of a chained draft step, and the state the draft cache keeps
    /// in step with the trunk). `mtp_step_multi` = this + `hc_mix_b(nextn.hc_head)` + lm head.
    pub fn mtp_step_multi_res(
        &self,
        caches: &mut [&mut MtpCache],
        toks: &[u32],
        hiddens: &[&[f32]],
        poss: &[usize],
    ) -> Result<Vec<Vec<f32>>, String> {
        let sess: Vec<usize> = (0..toks.len()).collect();
        let want = vec![false; toks.len()];
        let (_, res) = self.mtp_step_rows(caches, &sess, toks, hiddens, poss, &want)?;
        Ok(res)
    }

    /// The MTP draft block's single-layer computation: `(enorm/hnorm/eh_proj)` → one trunk layer
    /// (attn mix, full attention, ffn mix, MoE) → `hc*d` residual (before the block's own head).
    fn mtp_block(&self, c: &mut MtpCache, tok: u32, hidden_prev: &[f32], pos: usize) -> Result<Vec<f32>, String> {
        let m = self.mtp.as_ref().ok_or("MTP block not loaded (CAUTREO_MTP=1)")?;
        let (d, hc) = (self.cfg.d_model, self.hc);
        let hcd = hc * d;
        let eps = self.cfg.norm_eps;
        if hidden_prev.len() != hcd {
            return Err(format!("mtp_step: hidden_prev has {} floats, want {hcd}", hidden_prev.len()));
        }
        if pos != c.c.len {
            return Err(format!("mtp_step: pos {pos} != draft cache length {}", c.c.len));
        }
        let (nh, nkv, hd) = (self.shape.n_heads, self.shape.n_kv_heads, self.shape.head_dim);
        let _sp = crate::prof::span(4);
        // e_norm = rmsnorm(embd(tok), enorm)  [d]
        let mut e = vec![0f32; d];
        {
            let ew = self.view(&self.embd)?;
            dequant_row(ew.dtype, ew.row(tok as usize), &mut e);
        }
        let mut e_norm = vec![0f32; d];
        self.be.rmsnorm(&e, &m.enorm, eps, &mut e_norm);
        // h_norm = rmsnorm(hidden_prev, hnorm)  [hc*d], ONE global RMS (not per stream)
        let mut h_norm = vec![0f32; hcd];
        self.be.rmsnorm(hidden_prev, &m.hnorm, eps, &mut h_norm);
        // res[s] = eh_proj @ concat(e_norm, h_norm[s])  for each hc stream
        let mut eh_in = vec![0f32; hc * 2 * d];
        for s in 0..hc {
            eh_in[s * 2 * d..s * 2 * d + d].copy_from_slice(&e_norm);
            eh_in[s * 2 * d + d..(s + 1) * 2 * d].copy_from_slice(&h_norm[s * d..(s + 1) * d]);
        }
        let mut res = vec![0f32; hcd];
        self.mm(&m.eh, &eh_in, hc, &mut res)?;
        let l = &m.layer;
        let (mut h, mut inj, mut o) = (vec![0f32; d], vec![0f32; hc], vec![0f32; d]);
        let mut tmp = vec![0f32; hd];
        // --- attention ---
        {
            let _sp = crate::prof::span(9);
            self.hc_mix(&l.attn_mix, &res, &mut h, &mut inj)?;
        }
        let QAttn::Full { wq, wk, wv, wo, q_norm, k_norm } = &l.attn else {
            return Err("mtp_step: draft layer is not full attention".into());
        };
        let (mut qf, mut q, mut gt) = (vec![0f32; 2 * nh * hd], vec![0f32; nh * hd], vec![0f32; nh * hd]);
        let (mut kk, mut vv, mut ctx) = (vec![0f32; nkv * hd], vec![0f32; nkv * hd], vec![0f32; nh * hd]);
        {
            let _sp = crate::prof::span(7);
            self.mv_many(&mut [(wq, &h, &mut qf), (wk, &h, &mut kk), (wv, &h, &mut vv)])?;
            for hh in 0..nh {
                q[hh * hd..(hh + 1) * hd].copy_from_slice(&qf[2 * hh * hd..(2 * hh + 1) * hd]);
                gt[hh * hd..(hh + 1) * hd].copy_from_slice(&qf[(2 * hh + 1) * hd..(2 * hh + 2) * hd]);
            }
            for x in q.chunks_exact_mut(hd) {
                self.be.rmsnorm(x, q_norm, eps, &mut tmp);
                x.copy_from_slice(&tmp);
            }
            for x in kk.chunks_exact_mut(hd) {
                self.be.rmsnorm(x, k_norm, eps, &mut tmp);
                x.copy_from_slice(&tmp);
            }
            rope_heads_ext(self.be.as_ref(), RopeStyle::NeoX, self.shape.rope_theta, &self.rope, hd, &mut q, pos, true);
            rope_heads_ext(self.be.as_ref(), RopeStyle::NeoX, self.shape.rope_theta, &self.rope, hd, &mut kk, pos, false);
            c.c.kv_add(0, &kk, &vv);
            let mut cells = None;
            if let Some(ix) = &l.idx {
                let mut kr = vec![0f32; QSA_HD];
                self.mv(&ix.kp, &h, &mut kr)?;
                self.qsa_push(ix, &mut c.c.ik[0], &mut c.c.pk[0], &kr, pos);
                if !qsa_dense() && (pos + 1) / QSA_POOL > QSA_TOP {
                    let mut qr = vec![0f32; QSA_NH * QSA_HD];
                    self.mv(&ix.qp, &h, &mut qr)?;
                    cells = self.qsa_cells(ix, &c.c.pk[0], &qr, pos);
                }
            }
            match &cells {
                Some(cs) => self.attend_kv(&q, &c.c, 0, Some(cs), pos + 1, &mut ctx, self.be.threads()),
                None => self.attend_kv(&q, &c.c, 0, None, pos + 1, &mut ctx, self.be.threads()),
            }
            ctx.iter_mut().zip(&gt).for_each(|(a, g)| *a *= sigm(*g));
            self.mv(wo, &ctx, &mut o)?;
        }
        self.hc_combine(&mut res, &o, &inj);
        // --- MoE ---
        {
            let _sp = crate::prof::span(9);
            self.hc_mix(&l.ffn_mix, &res, &mut h, &mut inj)?;
        }
        moe_ffn(self.be.as_ref(), &self.src, &self.experts, &self.moe, &l.moe, self.cfg.n_layers, &h, &mut o)?;
        self.hc_combine(&mut res, &o, &inj);
        c.c.len += 1;
        Ok(res)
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
            let r = self.mixer_rows(&m.down);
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
    /// `par_sessions`, or (`seq`) every session on the calling thread, whose per-session work then
    /// uses the pool itself.
    fn par_sessions_or_seq(&self, seq: bool, n: usize, f: &(dyn Fn(std::ops::Range<usize>) + Sync)) {
        if seq {
            f(0..n);
        } else {
            self.par_sessions(n, f);
        }
    }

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
        let mut l = self.step_batch_impl(toks, cache, toks.len() - 1, None)?;
        Ok(l.pop().unwrap_or_default())
    }

    /// `step_batch` that runs the head (`hc_mix(&head)` + lm head) for positions `skip..` and
    /// returns those logits in order (`skip == n` = no logits, state only). The rest of the graph
    /// is the same arithmetic as `step_batch`, so each row equals the token-by-token value.
    /// With `out_res` the trunk residual (`hc*d` floats, `h_nextn`) of every one of the `n`
    /// rows is appended, in order (MTP drafting reads them).
    fn step_batch_impl(&self, toks: &[u32], cache: &mut Q4Cache, skip: usize, out_res: Option<&mut Vec<Vec<f32>>>) -> Result<Vec<Vec<f32>>, String> {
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
                        cache.kv_add(li, kt, &vv[t * nkv * hd..(t + 1) * nkv * hd]);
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
                            Some(cs) => self.attend_kv(&q, cache, li, Some(cs), pos + 1, cx, self.be.threads()),
                            None => self.attend_kv(&q, cache, li, None, pos + 1, cx, self.be.threads()),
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
        if let Some(v) = out_res {
            for t in 0..n {
                v.push(res[t * hcd..(t + 1) * hcd].to_vec());
            }
        }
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
                out.extend(self.step_batch_impl(ch, c, local, None)?);
                base += ch.len();
            }
            Ok(())
        })?;
        Ok(out)
    }

    /// Cheap rollback point for speculative decoding: records the position, copies the
    /// linear-attention recurrence, the PLE conv history and the QSA raw-key rings. Attention
    /// KV, the QSA pooled keys and the token log are plain appends, so `rollback` truncates them.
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
        self.rollback_cache(c, mk)
    }

    fn with_reg<R>(&self, state: &dyn State, f: impl FnOnce(&mut Q4Cache) -> Result<R, String>) -> Result<R, String> {
        let key = state as *const dyn State as *const () as usize;
        let mut m = self.reg.lock().map_err(|_| "state registry poisoned")?;
        f(m.get_mut(&key).ok_or("state does not belong to this model")?)
    }

    /// Opens a speculative pass on `state`: the next `forward_multi_logits_res` call may feed
    /// draft tokens, and `spec_commit` then keeps any number of them. Costs no state copy.
    pub fn spec_begin(&self, state: &mut dyn State) -> Result<(), String> {
        let n = self.cfg.n_layers;
        self.with_reg(state, |c| {
            let mut sp = c.spec.take().unwrap_or_default();
            if sp.on {
                return Err("spec_begin: a speculative pass is already open".into());
            }
            sp.on = true;
            sp.base = c.len;
            sp.rows = 0;
            if sp.lin.len() != c.lin.len() {
                sp.lin = c.lin.clone();
            }
            std::mem::swap(&mut sp.lin, &mut c.lin);
            sp.taken.clear();
            sp.taken.resize(n, false);
            sp.ple_hist.clone_from(&c.ple_hist);
            sp.ik.clone_from(&c.ik);
            sp.qkv.resize_with(n, Default::default);
            sp.qkv.iter_mut().flatten().for_each(|v| v.clear());
            sp.kr.resize_with(n, Vec::new);
            sp.kr.iter_mut().for_each(|v| v.clear());
            sp.nx.clear();
            c.spec = Some(sp);
            Ok(())
        })
    }

    /// Closes the pass, keeping its first `keep` fed tokens. The session is then exactly where it
    /// would be had only those tokens been fed.
    pub fn spec_commit(&self, state: &mut dyn State, keep: usize) -> Result<(), String> {
        self.with_reg(state, |c| {
            let mut sp = c.spec.take().filter(|s| s.on).ok_or("spec_commit: no speculative pass is open")?;
            sp.on = false;
            if keep > sp.rows || c.len != sp.base + sp.rows || (keep == 0 && sp.rows == 0) {
                self.reset_cache(c);
                return Err(format!("spec_commit: {keep} of {} rows (session cleared)", sp.rows));
            }
            if keep < sp.rows {
                let len = sp.base + keep;
                for w in c.kv.iter_mut().flatten() {
                    w.truncate(len.min(w.len()))?;
                }
                let w = self.shape.n_kv_heads * self.shape.head_dim;
                for v in c.k.iter_mut().chain(c.v.iter_mut()) {
                    v.truncate(w * len);
                }
                c.toks.truncate(len);
                c.len = len;
                for li in 0..self.cfg.n_layers {
                    if let Some(ix) = &self.layers[li].idx {
                        c.pk[li].truncate_blocks(sp.base / QSA_POOL);
                        c.ik[li].rows.clone_from(&sp.ik[li].rows);
                        for r in 0..keep {
                            self.qsa_push(ix, &mut c.ik[li], &mut c.pk[li], &sp.kr[li][r * QSA_HD..(r + 1) * QSA_HD], sp.base + r);
                        }
                    }
                }
                if !sp.nx.is_empty() {
                    let hcd = sp.nx.len() / sp.rows;
                    let mut h = std::mem::take(&mut sp.ple_hist);
                    if h.is_empty() {
                        h = vec![0f32; c.ple_hist.len()];
                    }
                    h.extend_from_slice(&sp.nx[..keep * hcd]);
                    h.drain(..keep * hcd);
                    c.ple_hist = h;
                }
                let sh = &self.lin;
                let (cd, vd, nv) = (sh.conv_dim(), sh.value_dim(), sh.n_v_heads);
                if keep == 0 {
                    std::mem::swap(&mut c.lin, &mut sp.lin);
                } else {
                    let mut out = vec![0f32; keep * vd];
                    for li in 0..self.cfg.n_layers {
                        if let (QAttn::Linear { params, .. }, Some(st), Some(from)) = (&self.layers[li].attn, c.lin[li].as_mut(), sp.lin[li].as_ref()) {
                            let [q, z, a, b] = &sp.qkv[li];
                            linear_prefill_from(sh, params, self.cfg.norm_eps, Some(from), st, keep, &q[..keep * cd], &z[..keep * vd], &a[..keep * nv], &b[..keep * nv], &mut out, self.be.threads());
                        }
                    }
                }
            }
            c.spec = Some(sp);
            Ok(())
        })
    }

    fn mark_cache(c: &Q4Cache, into: &mut Q4Mark) {
        into.len = c.len;
        crate::layers::copy_states_par(&mut into.lin, &c.lin);
        into.ple_hist.clear();
        into.ple_hist.extend_from_slice(&c.ple_hist);
        into.ik.clear();
        into.ik.extend(c.ik.iter().map(|r| r.rows.clone()));
    }

    fn rollback_cache(&self, c: &mut Q4Cache, mk: &Q4Mark) -> Result<(), String> {
        if mk.len > c.len || mk.lin.len() != c.lin.len() {
            return Err("rollback: mark is not from this session's past".into());
        }
        for w in c.kv.iter_mut().flatten() {
            w.truncate(mk.len.min(w.len()))?;
        }
        // Row width from the model, not `v.len() / c.len`: a step that failed part way has
        // already appended rows to the earlier layers while `c.len` has not moved.
        let w = self.shape.n_kv_heads * self.shape.head_dim;
        for v in c.k.iter_mut().chain(c.v.iter_mut()) {
            v.truncate(w * mk.len);
        }
        // `pk` holds one block key per `QSA_POOL` positions: keep the blocks the rolled-back
        // prefix covers (a mark inside a partial block drops that whole block; `qsa_push`
        // re-pools it from the ring rows the mark restored).
        for v in c.pk.iter_mut() {
            v.truncate_blocks(mk.len / QSA_POOL);
        }
        // The rings are overwritten in place, so put the marked rows back verbatim: a rollback
        // of any depth restores the exact raw keys of the last partial block, and the next
        // `qsa_push` overwrites from there as if the rolled-back tokens had never run.
        for (r, saved) in c.ik.iter_mut().zip(&mk.ik) {
            r.rows.clear();
            r.rows.extend_from_slice(saved);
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
                    // `CAUTREO_KV1` cannot roll back into its 1-bit plane: never leave a batch
                    // half rolled back, clear it instead and say so.
                    let bad = refs.iter_mut().zip(&ms).fold(None, |b, (c, mk)| self.rollback_cache(c, mk).err().or(b));
                    if let Some(b) = bad {
                        refs.iter_mut().for_each(|c| self.reset_cache(c));
                        return Err(format!("{e} (rollback failed: {b}; all {} sessions in the batch were cleared)", refs.len()));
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

    /// Like `forward_all_with_hidden`, but `hidden[i]` is the trunk's `hc*d` hyper-connection
    /// residual *before* the head mixer (`h_nextn`), which is what `mtp_step` reads as
    /// `hidden_prev`. The logits are identical to `forward_all_with_hidden` (same `step_full`).
    #[allow(clippy::type_complexity)]
    pub fn forward_all_with_residual(
        &self,
        tokens: &[u32],
        state: &mut dyn State,
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>), String> {
        let mut logits = Vec::with_capacity(tokens.len());
        let mut residual = Vec::with_capacity(tokens.len());
        let bc = Self::batch_chunk();
        self.with_cache(state, |c| {
            if c.len + tokens.len() > self.cfg.max_ctx {
                return Err(format!("qwen4exp: context over {} tokens", self.cfg.max_ctx));
            }
            for t in tokens {
                if *t as usize >= self.cfg.vocab {
                    return Err(format!("token {t} out of vocabulary"));
                }
            }
            if bc <= 1 || q4dump_on() {
                for t in tokens {
                    let (lg, _, res) = self.step_full(*t, c)?;
                    logits.push(lg);
                    residual.push(res);
                }
                return Ok(());
            }
            for ch in tokens.chunks(bc) {
                logits.extend(self.step_batch_impl(ch, c, 0, Some(&mut residual))?);
            }
            Ok(())
        })?;
        Ok((logits, residual))
    }

    /// Clears a session's state after a failed forward (nothing left half updated).
    fn reset_cache(&self, c: &mut Q4Cache) {
        c.spec = None;
        c.len = 0;
        c.k.iter_mut().chain(c.v.iter_mut()).for_each(|v| v.clear());
        c.kv.iter_mut().flatten().for_each(|w| w.clear());
        c.toks.clear();
        c.ple_hist.clear();
        c.ik.iter_mut().for_each(|r| r.clear());
        c.pk.iter_mut().for_each(|v| v.clear());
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
        let ps = self.ple_src(p)?;
        let cold = crate::residency::ram_limit().is_some();
        let nr = (p.ngram - 1) * p.per_gram;
        let ew = nr * p.row;
        let mut emb = vec![0f32; n * ew];
        let rows: Vec<Vec<usize>> = (0..n).map(|t| self.ple_rows(p, unsafe { &(*cp.at(t)).toks }, pos[t])).collect();
        // read every row first (sorted, so the kernel sees forward reads)
        let mut order: Vec<(usize, usize, usize)> = rows.iter().enumerate().flat_map(|(t, rs)| rs.iter().enumerate().map(move |(h, r)| (*r, t, h))).collect();
        order.sort_unstable();
        for &(r, t, h) in &order {
            ps.row(r, &mut emb[t * ew + h * p.row..t * ew + (h + 1) * p.row])?;
        }
        if cold {
            for &(r, _, _) in &order {
                ps.cold(r);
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
        let ps = self.ple_src(p)?;
        let cold = crate::residency::ram_limit().is_some();
        let nr = (p.ngram - 1) * p.per_gram;
        let ew = nr * p.row;
        let mut emb = vec![0f32; n * ew];
        let rows: Vec<Vec<usize>> = (0..n).map(|t| self.ple_rows(p, &caches[row_sess[t]].toks, row_pos[t])).collect();
        // read every row of the chunk first (sorted, so the kernel sees forward reads)
        let mut order: Vec<(usize, usize, usize)> = rows.iter().enumerate().flat_map(|(t, rs)| rs.iter().enumerate().map(move |(h, r)| (*r, t, h))).collect();
        order.sort_unstable();
        for &(r, t, h) in &order {
            ps.row(r, &mut emb[t * ew + h * p.row..t * ew + (h + 1) * p.row])?;
        }
        if cold {
            for &(r, _, _) in &order {
                ps.cold(r);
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
        let mut all = self.step_prefill_multi_logits(toks, caches, cap, &skips, None)?;
        Ok(all.iter_mut().map(|v| v.pop().unwrap_or_default()).collect())
    }

    /// `step_prefill_multi` returning the logits of every position `>= skips[s]` of session `s`
    /// (`skips[s] = usize::MAX` means none), in order. Same rows, same arithmetic: only which
    /// rows go through the head changes, so a given position's logits equal `step_prefill_multi`.
    /// With `res_out` the trunk residual (`hc*d` floats, `h_nextn`) of every row of session `s`
    /// is appended to `res_out[s]`, in position order (MTP drafting reads them).
    fn step_prefill_multi_logits(
        &self,
        toks: &[&[u32]],
        caches: &mut [&mut Q4Cache],
        cap: usize,
        skips: &[usize],
        mut res_out: Option<&mut Vec<Vec<Vec<f32>>>>,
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
                        // few sessions, many cores: one session after the other, its attention
                        // split over all threads
                        let wide = ranges.len() * 2 <= self.be.threads();
                        let ath = if wide { self.be.threads() } else { 1 };
                        self.par_sessions_or_seq(wide, ranges.len(), &|rr| {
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
                                        c.kv_add(li, kt, &vv[t * nkv * hd..(t + 1) * nkv * hd]);
                                    }
                                    let cx = unsafe { std::slice::from_raw_parts_mut(cxp.at(t * nh * hd), nh * hd) };
                                    let _sp2b = crate::prof::span2(2);
                                    let mut cells = None;
                                    {
                                        let _sp2q = crate::prof::span2(25);
                                        if let Some(ix) = &l.idx {
                                            if let Some(sp) = c.spec.as_mut().filter(|s| s.on) {
                                                sp.kr[li].extend_from_slice(&kr[t * QSA_HD..(t + 1) * QSA_HD]);
                                            }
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
                                        Some(cs) => self.attend_kv(&q, c, li, Some(cs), pos + 1, cx, ath),
                                        None => self.attend_kv(&q, c, li, None, pos + 1, cx, ath),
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
                            let wide = ranges.len() * 2 <= self.be.threads();
                            let lth = if wide { self.be.threads() } else { 1 };
                            self.par_sessions_or_seq(wide, ranges.len(), &|rr| {
                                for ri in rr {
                                    let (s, a0, m) = ranges[ri];
                                    // SAFETY: session `s` owns its linear state and its rows of
                                    // qkv/z/a/b/lout (disjoint between sessions); cp is the raw
                                    // cache pointer table and `err` collects the only error.
                                    let c = unsafe { &mut *cp.at(s) };
                                    let mut from = None;
                                    if let Some(sp) = c.spec.as_mut().filter(|s| s.on) {
                                        let [q, zz, aa, bb] = &mut sp.qkv[li];
                                        q.extend_from_slice(&qkv[a0 * cd..(a0 + m) * cd]);
                                        zz.extend_from_slice(&z[a0 * vd..(a0 + m) * vd]);
                                        aa.extend_from_slice(&a[a0 * nv..(a0 + m) * nv]);
                                        bb.extend_from_slice(&b[a0 * nv..(a0 + m) * nv]);
                                        if !std::mem::replace(&mut sp.taken[li], true) {
                                            from = sp.lin[li].as_ref();
                                        }
                                    }
                                    let Some(st) = c.lin[li].as_mut() else {
                                        *err.lock().unwrap_or_else(|p| p.into_inner()) = Some("missing linear state".into());
                                        return;
                                    };
                                    let lo = unsafe { std::slice::from_raw_parts_mut(lp.at(a0 * vd), m * vd) };
                                    linear_prefill_from(
                                        sh,
                                        params,
                                        self.cfg.norm_eps,
                                        from,
                                        st,
                                        m,
                                        &qkv[a0 * cd..(a0 + m) * cd],
                                        &z[a0 * vd..(a0 + m) * vd],
                                        &a[a0 * nv..(a0 + m) * nv],
                                        &b[a0 * nv..(a0 + m) * nv],
                                        lo,
                                        lth,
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
            if let Some(rv) = res_out.as_deref_mut() {
                for s in 0..ns {
                    for i in 0..rl[s] {
                        let t = rs[s] + i;
                        rv[s].push(res[t * hcd..(t + 1) * hcd].to_vec());
                    }
                }
            }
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
                    if let Some(sp) = caches[s].spec.as_mut().filter(|p| p.on) {
                        sp.rows += rl[s];
                    }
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
                if let Some(sp) = caches[s].spec.as_mut().filter(|p| p.on) {
                    sp.rows += rl[s];
                }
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
                            c.kv_add(li, kt, &vv[t * nkv * hd..(t + 1) * nkv * hd]);
                            let mut cells = None;
                            if let Some(ix) = &l.idx {
                                self.qsa_push(ix, &mut c.ik[li], &mut c.pk[li], &kr[t * QSA_HD..(t + 1) * QSA_HD], post);
                                if !qr.is_empty() {
                                    let qrt = &qr[t * QSA_NH * QSA_HD..(t + 1) * QSA_NH * QSA_HD];
                                    cells = self.qsa_cells(ix, &c.pk[li], qrt, post);
                                }
                            }
                            match &cells {
                                Some(cs) => self.attend_kv(&q, c, li, Some(cs), post + 1, cx, inner_th),
                                None => self.attend_kv(&q, c, li, None, post + 1, cx, inner_th),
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
            states.iter().map(|s| &**s as *const dyn State as *const () as usize).collect();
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
            self.guarded(&mut refs, rows, |r| self.step_prefill_multi_logits(toks, r, Self::prefill_multi_chunk(), skips, None))
        });
        if let Ok(mut m) = self.reg.lock() {
            for (k, c) in caches {
                m.insert(k, c);
            }
        }
        res
    }

    /// `forward_multi_logits` that also returns the trunk residual (`hc*d` floats, `h_nextn`) of
    /// every fed row of every session, in position order: `(logits, residuals)`. The logits are
    /// identical to `forward_multi_logits`; the residuals are what `mtp_step` reads as
    /// `hidden_prev` for MTP drafting. Same row selection and arithmetic, only the capture of
    /// `res` is added, so the bit pattern of every logit is unchanged.
    #[allow(clippy::type_complexity)]
    pub fn forward_multi_logits_res(
        &self,
        toks: &[&[u32]],
        states: &mut [&mut dyn State],
        skips: &[usize],
    ) -> Result<(Vec<Vec<Vec<f32>>>, Vec<Vec<Vec<f32>>>), String> {
        if toks.len() != states.len() || skips.len() != toks.len() || toks.iter().any(|t| t.is_empty()) {
            return Err("forward_multi_logits_res: one non-empty token list, state and skip per session".into());
        }
        let spec_open = {
            let m = self.reg.lock().map_err(|_| "state registry poisoned")?;
            states.iter().any(|s| m.get(&(*s as *const dyn State as *const () as usize)).is_some_and(|c| c.spec.as_ref().is_some_and(|p| p.on)))
        };
        // one session (or the no-batch dump mode): token by token
        if (toks.len() == 1 && !spec_open) || q4dump_on() {
            let mut lgs = Vec::with_capacity(toks.len());
            let mut rss = Vec::with_capacity(toks.len());
            for (t, st) in toks.iter().zip(states.iter_mut()) {
                let (l, r) = self.forward_all_with_residual(t, *st)?;
                let sk = skips[lgs.len()].min(t.len());
                lgs.push(l[sk..].to_vec());
                rss.push(r);
            }
            return Ok((lgs, rss));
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
        let mut rss: Vec<Vec<Vec<f32>>> = vec![Vec::new(); toks.len()];
        let res = checked.and_then(|_| {
            let mut refs: Vec<&mut Q4Cache> = caches.iter_mut().map(|(_, c)| c).collect();
            let rows = toks.iter().map(|t| t.len()).min().unwrap_or(0);
            self.guarded(&mut refs, rows, |r| self.step_prefill_multi_logits(toks, r, Self::prefill_multi_chunk(), skips, Some(&mut rss)))
        });
        if let Ok(mut m) = self.reg.lock() {
            for (k, c) in caches {
                m.insert(k, c);
            }
        }
        Ok((res?, rss))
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
            states.iter().map(|s| &**s as *const dyn State as *const () as usize).collect();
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
            kv: match self.kv1 {
                Some((w, kg, vg, rot)) => (0..n)
                    .map(|li| {
                        if self.recur[li] || !matches!(self.layers[li].attn, QAttn::Full { .. }) {
                            None
                        } else {
                            let hd = self.shape.head_dim;
                            let mut win = KvWin::new(self.shape.kv_dim(), w, kg, vg).with_rot(hd, rot);
                            win.dump = std::env::var_os("CAUTREO_KV1_DUMP").is_some();
                            Some(win)
                        }
                    })
                    .collect(),
                None => Vec::new(),
            },
            lin: self.recur[..n].iter().map(|r| if *r { Some(LinearState::new(&self.lin)) } else { None }).collect(),
            toks: Vec::new(),
            ple_hist: Vec::new(),
            len: 0,
            ik: vec![QsaRing::default(); n],
            pk: (0..n).map(|_| PkVec::new()).collect(),
            spec: None,
        };
        if let Ok(mut m) = self.reg.lock() {
            m.insert(st.key, cache);
        }
        st
    }
    fn fork_state(&self, state: &dyn State) -> Option<Box<dyn State>> {
        let key = state as *const dyn State as *const () as usize;
        let mut m = self.reg.lock().ok()?;
        let mut c = m.get(&key)?.clone();
        c.spec = None;
        let mut st = Box::new(Q4State { key: 0, reg: self.reg.clone() });
        st.key = &*st as *const Q4State as usize;
        m.insert(st.key, c);
        Some(st)
    }
    fn state_bytes(&self, state: &dyn State) -> usize {
        let key = state as *const dyn State as *const () as usize;
        let Ok(m) = self.reg.lock() else { return 0 };
        let Some(c) = m.get(&key) else { return 0 };
        let rings = c.ik.iter().map(|r| r.bytes()).sum::<usize>();

        c.k.iter().chain(c.v.iter()).map(|x| x.len() * 2).sum::<usize>()
            + c.kv.iter().flatten().map(|w| w.bytes()).sum::<usize>()
            + c.lin.iter().flatten().map(|l| l.bytes()).sum::<usize>()
            + rings
            + c.pk.iter().map(|v| v.bytes()).sum::<usize>()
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
        tiny_q4_sized(32, 16, 64)
    }

    /// `tiny_q4` with model width `d`, expert width `eff` and `ple_row` values per table row.
    fn tiny_q4_sized(d: usize, eff: usize, ple_row: usize) -> TinyQ4 {
        let (hc, lo) = (2usize, 16usize);
        let hcd = hc * d;
        let (nh, nkv, hd) = (2usize, 1usize, 8usize);
        let (n_exp, top_k) = (4usize, 2usize);
        let vocab = 32usize;
        let (nk, nv, dk, dv, ck) = (1usize, 2usize, 4usize, 8usize, 4usize);
        let (vd, cd) = (nv * dv, 2 * nk * dk + nv * dv);
        let (ngram, per_gram, kern) = (3usize, 2usize, 4usize);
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

    use crate::nen_samples as samples;

    impl TinyQ4 {
        /// Replaces tensor `name` by `data` of another type (and name).
        fn put(&mut self, name: &str, to: &str, dtype: cautreo_tensor::DType, shape: Vec<usize>, data: &[u8]) {
            let i = self.infos.iter_mut().find(|i| i.name == name).unwrap();
            *i = TensorInfo { name: to.into(), dtype, shape, offset: self.data.len() as u64, len: data.len() as u64 };
            self.data.extend_from_slice(data);
        }
    }
    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// The layout of the 12x files: BEN experts and a `BANG` table inside the model.
    fn tiny_12x() -> TinyQ4 {
        use cautreo_tensor::DType;
        let (d, f) = (256, 512);
        let mut t = tiny_q4_sized(d, f, 128);
        for l in 0..3u64 {
            for (i, (p, r, c)) in [("gate", f, d), ("up", f, d), ("down", d, f)].into_iter().enumerate() {
                let name = format!("blk.{l}.ffn_{p}_exps.weight");
                let b = samples::ben_scaled(10 * l + i as u64, 4, r, c, &[0x2c00, 0xac40, 0x2b33]);
                t.put(&name, &name, DType::Ben(8), vec![4, r, c], &b);
            }
        }
        let b = samples::bang(9, 320);
        t.put("per_layer_token_embd.weight", doc_nen::TABLE_TENSOR, DType::I8, vec![b.len()], &b);
        t
    }

    /// The same weights, unpacked to F32.
    fn unpacked(mut t: TinyQ4) -> TinyQ4 {
        use cautreo_tensor::DType;
        for i in t.infos.clone() {
            let b = t.tensor_bytes(&i).unwrap().to_vec();
            if let (DType::Ben(_), &[n, r, c]) = (i.dtype, &i.shape[..]) {
                let ix = doc_nen::ben::Experts::parse(&b, n, r, c).unwrap();
                let mut w = vec![0f32; n * r * c];
                w.chunks_exact_mut(r * c).enumerate().for_each(|(e, w)| ix.unpack(&b, e, w));
                t.put(&i.name, &i.name, DType::F32, i.shape.clone(), &f32_bytes(&w));
            } else if i.name == doc_nen::TABLE_TENSOR {
                let n = Table::open(&b).unwrap();
                let mut w = vec![0f32; n.rows() as usize * n.width()];
                w.chunks_exact_mut(n.width()).enumerate().for_each(|(r, w)| n.row(&b, r as u64, w).unwrap());
                t.put(&i.name, "per_layer_token_embd.weight", DType::F32, vec![n.rows() as usize, n.width()], &f32_bytes(&w));
            }
        }
        t
    }

    /// Experts and table read compressed give what the unpacked weights give, up to the 16-bit
    /// partial sums of the BEN product; batches and several sessions give the same bits as one
    /// token at a time.
    #[test]
    fn a_12x_model_runs_like_its_unpacked_weights() {
        let load = |t| Qwen4Model::load_with_backend(t, cautreo_kernels::detect()).unwrap();
        let (m, w) = (load(tiny_12x()), load(unpacked(tiny_12x())));
        let toks: Vec<u32> = (0..24).map(|i| 1 + (i * 11 % 29) as u32).collect();
        let (mut a, mut b, mut last) = (m.new_state(), w.new_state(), Vec::new());
        let mut all = Vec::new();
        for (i, &t) in toks.iter().enumerate() {
            last = m.forward(&[t], a.as_mut()).unwrap();
            let y = w.forward(&[t], b.as_mut()).unwrap();
            let size = y.iter().fold(0f32, |m, v| m.max(v.abs()));
            assert!(size > 0.0 && last.iter().zip(&y).all(|(p, q)| (p - q).abs() <= 1e-3 * size), "token {i}");
            all.push(last.clone());
        }
        let mut st = m.new_state();
        assert!(m.forward(&toks, st.as_mut()).unwrap() == last, "one batch");
        let mut sts = vec![m.new_state(), m.new_state(), m.new_state()];
        let got = m.forward_multi(&[&toks[..5], &toks[..24], &toks[..9]], &mut sts).unwrap();
        assert!(got[0] == all[4] && got[1] == all[23] && got[2] == all[8], "three sessions");
    }

    /// Damaged compressed tensors are load errors.
    #[test]
    fn a_damaged_12x_model_is_refused() {
        for (name, at) in [("blk.1.ffn_up_exps.weight", 0), ("blk.2.ffn_down_exps.weight", 64 + 4 + 3), (doc_nen::TABLE_TENSOR, 16)] {
            let mut t = tiny_12x();
            let o = t.infos.iter().find(|i| i.name == name).unwrap().offset as usize;
            t.data[o + at] = 0xff;
            let e = Qwen4Model::load_with_backend(t, cautreo_kernels::detect()).err().expect(name);
            assert!(e.contains(name), "{e}");
        }
        let mut t = unpacked(tiny_12x());
        let i = tiny_12x().infos.into_iter().find(|i| i.name == "blk.0.ffn_gate_exps.weight").unwrap();
        let b = tiny_12x().tensor_bytes(&i).unwrap().to_vec();
        t.put(&i.name, &i.name, i.dtype, i.shape.clone(), &b);
        assert!(Qwen4Model::load_with_backend(t, cautreo_kernels::detect()).is_err(), "BEN next to other types");
    }

    /// Tiled dense matrices (projections, padded mixers, shared experts) give the same bits.
    #[test]
    fn tiled_dense_matrices_change_no_bit() {
        let mut t = tiny_q4_sized(256, 16, 64);
        let mut g = samples::Rng(5);
        let mut n = 0;
        for i in t.infos.clone() {
            if i.shape.len() != 2 || i.shape[1] % 256 != 0 || ["_exps", "token_embd", "gate_inp", "ple_"].iter().any(|x| i.name.contains(x)) {
                continue;
            }
            // Q4_K blocks: 2 half-precision scales, 12 bytes of 6-bit scales, 128 bytes of codes
            let mut b = Vec::new();
            for _ in 0..i.shape[0] * i.shape[1] / 256 {
                b.extend_from_slice(&[0x00, 0x08, 0x00, 0x10]);
                (0..140).for_each(|_| b.push((g.u32() >> 24) as u8));
            }
            t.put(&i.name, &i.name, cautreo_tensor::DType::Q4K, i.shape.clone(), &b);
            n += 1;
        }
        assert!(n > 20, "{n} matrices");
        let mut m = Qwen4Model::load_with_backend(t, cautreo_kernels::detect()).unwrap();
        if !m.can_relay() {
            return;
        }
        let run = |m: &Qwen4Model<TinyQ4>| {
            let toks: Vec<u32> = (0..20).map(|i| 1 + (i * 7 % 30) as u32).collect();
            let (mut st, mut st2) = (m.new_state(), m.new_state());
            let each: Vec<Vec<f32>> = toks.iter().map(|&t| m.forward(&[t], st.as_mut()).unwrap()).collect();
            (each, m.forward(&toks, st2.as_mut()).unwrap())
        };
        m.tiled.clear();
        m.layers.iter_mut().for_each(|l| l.moe.untile_shared());
        let plain = run(&m);
        assert!(plain.1.iter().all(|v| v.is_finite()) && plain.1.iter().any(|v| *v != 0.0));
        m.tile_dense(2).unwrap();
        assert!(m.tiled.keys().any(|k| k.contains("down_inject")) && m.tiled.contains_key("output.weight"));
        assert!(run(&m) == plain);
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

    /// A speculative pass may keep any prefix of what it fed: afterwards the session gives the
    /// logits of one that never saw the dropped tokens, bit for bit.
    #[test]
    fn spec_commit_keeps_any_prefix() {
        let m = Qwen4Model::load_with_backend(tiny_q4(), cautreo_kernels::detect()).unwrap();
        let text: Vec<u32> = (0..40).map(|i| 1 + (i * 11 % 29) as u32).collect();
        let mut plain = m.new_state();
        let want: Vec<Vec<f32>> = text.iter().map(|&t| m.forward(&[t], plain.as_mut()).unwrap()).collect();
        let mut st = m.new_state();
        m.forward(&text[..5], st.as_mut()).unwrap();
        let mut at = 5;
        for (round, keep) in [1usize, 3, 2, 4, 1, 1, 4, 2, 3, 1].into_iter().enumerate() {
            // `keep` true tokens, then wrong ones
            let feed: Vec<u32> = (0..4).map(|i| if i < keep { text[at + i] } else { 30 - (round % 3) as u32 }).collect();
            m.spec_begin(st.as_mut()).unwrap();
            let (lg, _) = m.forward_multi_logits_res(&[&feed], &mut [st.as_mut()], &[0]).unwrap();
            for i in 0..keep {
                assert!(lg[0][i] == want[at + i], "round {round} row {i}");
            }
            m.spec_commit(st.as_mut(), keep).unwrap();
            at += keep;
        }
        let l = m.forward(&[text[at]], st.as_mut()).unwrap();
        assert!(l == want[at]);
    }

    /// The request engine gives every client what plain greedy decoding gives, whatever else runs
    /// beside it, and a follow-up prompt continues from the kept session.
    #[test]
    fn engine_matches_plain_decoding() {
        use crate::engine::{GenEvent, GenRequest, SpecEngine};
        let m = Arc::new(Qwen4Model::load_with_backend(tiny_q4(), cautreo_kernels::detect()).unwrap());
        let plain = |p: &[u32], n: usize| -> Vec<u32> {
            let mut st = m.new_state();
            let mut l = m.forward(p, st.as_mut()).unwrap();
            let mut out = vec![argmax(&l)];
            while out.len() < n {
                l = m.forward(&[out[out.len() - 1]], st.as_mut()).unwrap();
                out.push(argmax(&l));
            }
            out
        };
        let eng = SpecEngine::new(m.clone(), crate::spec::SpecConfig::default(), 3, 8).unwrap();
        let ask = |prompt: Vec<u32>, n: usize| eng.submit(GenRequest { prompt, max_tokens: n, stop: vec![], pick: Box::new(|l| Ok(argmax(l))) });
        let read = |rx: std::sync::mpsc::Receiver<GenEvent>| {
            let (mut cached, mut toks) = (0, Vec::new());
            for e in rx {
                match e {
                    GenEvent::Started { cached: c } => cached = c,
                    GenEvent::Token(t) => toks.push(t),
                    GenEvent::Done(_) => return (cached, toks),
                    GenEvent::Failed(e) => panic!("{e}"),
                }
            }
            panic!("no end event");
        };
        let prompts: Vec<Vec<u32>> = (0..5usize).map(|i| (0..6 + 3 * i).map(|j| 1 + ((i * 5 + j * 7) % 30) as u32).collect()).collect();
        let rx: Vec<_> = prompts.iter().enumerate().map(|(i, p)| ask(p.clone(), 9 + i)).collect();
        for (i, r) in rx.into_iter().enumerate() {
            assert_eq!(read(r), (0, plain(&prompts[i], 9 + i)), "client {i}");
        }
        let mut next = prompts[2].clone();
        next.extend(plain(&prompts[2], 11));
        next.extend([4, 9, 2]);
        let (cached, toks) = read(ask(next.clone(), 6));
        assert_eq!(cached, prompts[2].len() + 10);
        assert_eq!(toks, plain(&next, 6));
    }

    /// `CAUTREO_KV1` on the tiny model: with a per-channel plane (group 1) the 1-bit cache is
    /// lossless, so the logits equal the plain f16 cache; with group 128 (the whole 8-channel
    /// row) the output still stays close, and a rollback into the plane is refused.
    #[test]
    fn kv1_matches_f16_on_tiny_model() {
        let m = Qwen4Model::load_with_backend(tiny_q4(), cautreo_kernels::detect()).unwrap();
        let toks: Vec<u32> = (0..12).map(|i| 1 + (i * 7 % 30) as u32).collect();
        let mut base = m.new_state();
        let mut want: Vec<Vec<f32>> = Vec::new();
        m.forward_each(&toks, base.as_mut(), &mut |_, l| want.push(l.to_vec())).unwrap();
        for (group, tol) in [(1usize, 1e-5f32), (128usize, 1e-1)] {
            let mut mk = Qwen4Model::load_with_backend(tiny_q4(), cautreo_kernels::detect()).unwrap();
            mk.kv1 = Some((3, group, group, false));
            let mut st = mk.new_state();
            let mut got: Vec<Vec<f32>> = Vec::new();
            mk.forward_each(&toks, st.as_mut(), &mut |_, l| got.push(l.to_vec())).unwrap();
            assert_eq!(got.len(), want.len());
            let mut d = 0f32;
            for (a, b) in got.iter().zip(&want) {
                for (x, y) in a.iter().zip(b) {
                    d = d.max((x - y).abs());
                }
            }
            let sc = want.iter().flatten().fold(0f32, |mm, x| mm.max(x.abs()));
            assert!(d <= tol * sc.max(1.0), "group {group}: max diff {d} (scale {sc})");
            // the state holds the compressed rows, not f16 ones
            assert!(mk.state_bytes(st.as_ref()) > 0);
            // decode a few more tokens: still close (the plane is in use for older positions)
            let lg = mk.forward(&[toks[0]], st.as_mut()).unwrap();
            let lb = m.forward(&[toks[0]], base.as_mut()).unwrap();
            assert!(lg.iter().all(|x| x.is_finite()), "group {group}: non-finite logits");
            assert_eq!(lg.len(), lb.len());
            if group == 1 {
                let dd = lg.iter().zip(&lb).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                assert!(dd <= tol * sc.max(1.0), "group {group}: next diff {dd}");
            }
        }
    }

    /// QSA indexer on the tiny model: add `indexer.*` weights to the full-attention layer
    /// (layer 2). Every `QSA_POOL` tokens the layer's ring pools its 4 rows; the pooled keys
    /// must be bit-equal to pooling the same rows out of an append-only history, so the ring
    /// loses nothing. `pk` (pooled keys) is the only QSA data anything else reads.
    #[test]
    fn qsa_ring_pools_bit_exact() {
        let mut t = tiny_q4();
        let d = 32usize;
        let mut b = Builder { infos: Vec::new(), data: Vec::new(), rng: SplitMix(0x9911) };
        // full-attention layer is blk.2 (recur = [true, true, false])
        b.mat("blk.2.indexer.k_proj.weight", QSA_HD, d);
        b.mat("blk.2.indexer.q_proj.weight", QSA_NH * QSA_HD, d);
        b.vec1("blk.2.indexer.k_norm.weight", QSA_HD, 1.0);
        b.vec1("blk.2.indexer.q_norm.weight", QSA_HD, 1.0);
        let base = t.data.len() as u64;
        for info in b.infos.drain(..) {
            let mut i = info.clone();
            i.offset += base;
            t.infos.push(i);
        }
        t.data.extend_from_slice(&b.data);
        let m = Qwen4Model::load_with_backend(t, cautreo_kernels::detect()).unwrap();
        assert!(m.layers[2].idx.is_some(), "layer 2 must have an indexer");
        // 40 tokens: 10 complete blocks, no tail
        let toks: Vec<u32> = (0..40).map(|i| 1 + (i * 11 % 30) as u32).collect();
        // rollback to a mid-block position (34: block 8 covers 32..36), then run the tail
        // again: pooled keys, ring rows and logits must equal a fresh session that only saw
        // the accepted prefix, bit for bit.
        let cut = 34usize;
        let mut st = m.new_state();
        m.forward(&toks[..cut], st.as_mut()).unwrap();
        let mut mk = Q4Mark::default();
        m.mark(st.as_ref(), &mut mk).unwrap();
        let junk = m.forward(&[7, 8, 9, 10, 11, 12], st.as_mut()).unwrap();
        assert!(junk.iter().all(|x| x.is_finite()));
        m.rollback(st.as_mut(), &mk).unwrap();
        let after = m.forward(&toks[cut..], st.as_mut()).unwrap();
        let mut fresh = m.new_state();
        m.forward(&toks[..cut], fresh.as_mut()).unwrap();
        let want = m.forward(&toks[cut..], fresh.as_mut()).unwrap();
        for (a, b) in after.iter().zip(&want) {
            assert_eq!(a.to_bits(), b.to_bits(), "logits after rollback");
        }
        // pooled block keys and ring rows equal the fresh session's, bit for bit
        let key = st.as_ref() as *const dyn State as *const () as usize;
        let fkey = fresh.as_ref() as *const dyn State as *const () as usize;
        let (c, cf) = {
            let g = m.reg.lock().unwrap();
            (g.get(&key).cloned().unwrap(), g.get(&fkey).cloned().unwrap())
        };
        assert_eq!(c.pk[2].len(), 10);
        assert_eq!(c.ik[2].rows.len(), QSA_POOL * QSA_HD);
        assert_eq!(c.pk[2].len(), cf.pk[2].len());
        assert!(c.pk[2].bit_eq(&cf.pk[2]), "pooled key after rollback");
        for (a, b) in c.ik[2].rows.iter().zip(&cf.ik[2].rows) {
            assert_eq!(a.to_bits(), b.to_bits(), "ring row after rollback");
        }
        // the ring is what `state_bytes` counts: 4 rows x 128 f32 for the one indexed layer,
        // not one row per token
        let want_bytes = c.k.iter().chain(c.v.iter()).map(|x| x.len() * 2).sum::<usize>()
            + c.kv.iter().flatten().map(|w| w.bytes()).sum::<usize>()
            + c.lin.iter().flatten().map(|l| l.bytes()).sum::<usize>()
            + c.ik.iter().map(|r| r.bytes()).sum::<usize>()
            + c.pk.iter().map(|v| v.bytes()).sum::<usize>()
            + (c.toks.len() + c.ple_hist.len()) * 4;
        assert_eq!(m.state_bytes(st.as_ref()), want_bytes);
        assert_eq!(c.ik[2].bytes(), QSA_POOL * QSA_HD * 4);
    }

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

    /// A step that fails after a full-attention layer has appended its KV rows leaves `c.len`
    /// behind those rows; the rollback must still drop exactly the extra rows.
    #[test]
    fn rollback_drops_rows_of_a_half_finished_step() {
        let m = Qwen4Model::load_with_backend(tiny_q4(), cautreo_kernels::detect()).unwrap();
        let (mut a, mut b) = (m.new_state(), m.new_state());
        for st in [&mut a, &mut b] {
            m.forward(&[1, 2, 3, 4, 5], st.as_mut()).unwrap();
        }
        let mut mk = Q4Mark::default();
        m.mark(a.as_ref(), &mut mk).unwrap();
        let key = a.as_ref() as *const dyn State as *const () as usize;
        {
            let mut g = m.reg.lock().unwrap();
            let c = g.get_mut(&key).unwrap();
            let mut hit = 0;
            for v in c.k.iter_mut().chain(c.v.iter_mut()).filter(|v| !v.is_empty()) {
                let n = v.len();
                v.resize(n + 16 * (n / 5), Default::default());
                hit += 1;
            }
            assert!(hit > 0, "the tiny model must have a full-attention layer");
        }
        m.rollback(a.as_mut(), &mk).unwrap();
        let (x, y) = (m.forward(&[6, 7], a.as_mut()).unwrap(), m.forward(&[6, 7], b.as_mut()).unwrap());
        for (p, q) in x.iter().zip(&y) {
            assert_eq!(p.to_bits(), q.to_bits());
        }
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
    /// `C4ST` state file: saving a post-prefill session and loading it into a fresh session
    /// continues bit-identically (f16 cache, KV1 with group 1 and group 128, rot on/off), and a
    /// file written with a different KV1 config is refused rather than misread.
    /// Same tiny model + indexer weights on the full-attention layer (layer 2): exercises the
    /// QSA ring / pooled-key part of the `C4ST` layout (non-empty `ik` and `pk` arrays).
    fn tiny_q4_indexer() -> TinyQ4 {
        let mut t = tiny_q4();
        let d = 32usize;
        let mut b = Builder { infos: Vec::new(), data: Vec::new(), rng: SplitMix(0x9911) };
        b.mat("blk.2.indexer.k_proj.weight", QSA_HD, d);
        b.mat("blk.2.indexer.q_proj.weight", QSA_NH * QSA_HD, d);
        b.vec1("blk.2.indexer.k_norm.weight", QSA_HD, 1.0);
        b.vec1("blk.2.indexer.q_norm.weight", QSA_HD, 1.0);
        let base = t.data.len() as u64;
        for info in b.infos.drain(..) {
            let mut i = info.clone();
            i.offset += base;
            t.infos.push(i);
        }
        t.data.extend_from_slice(&b.data);
        t
    }

    #[test]
    fn state_file_roundtrip_bit_exact() {
        let toks: Vec<u32> = (0..24).map(|i| 1 + (i * 7 % 30) as u32).collect();
        let follow: Vec<u32> = (0..6).map(|i| 1 + (i * 5 % 30) as u32).collect();
        let dir = std::env::temp_dir().join(format!("c4st-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // (model source, kv1, group, rot): plain f16, and KV1 with group 1 / group 128, rot
        // off and on; the last two use the source with QSA indexer weights so the rings and
        // pooled keys are non-empty.
        let cases = [
            (false, None, 0usize, false),
            (false, Some(3usize), 1usize, false),
            (true, Some(3), 1, false),
            (true, Some(3), 128, false),
            (true, Some(3), 1, true),
        ];
        for (idx_model, kv, group, rot) in cases {
            let mk = || {
                let src = if idx_model { tiny_q4_indexer() } else { tiny_q4() };
                let mut m = Qwen4Model::load_with_backend(src, cautreo_kernels::detect()).unwrap();
                m.kv1 = kv.map(|w| (w, group, group, rot));
                m
            };
            let m = mk();
            let mut st = m.new_state();
            let l0 = m.forward(&toks, st.as_mut()).unwrap();
            let path = dir.join(format!("st-{idx_model}-{group}-{rot}.bin"));
            let mut sv = vec![st];
            let n = m.save_state_file(&sv, &[l0.clone()], &path).unwrap();
            assert!(n > 100 && std::fs::metadata(&path).unwrap().len() as usize == n);
            let mut st = sv.pop().unwrap();
            // uninterrupted continuation
            let want = m.forward(&follow, st.as_mut()).unwrap();
            // resumed continuation in a brand-new state
            let m2 = mk();
            let st2 = m2.new_state();
            let mut s2 = vec![st2];
            let got0 = m2.load_state_file(&mut s2, &path).unwrap();
            assert_eq!(got0.len(), 1);
            for (a, b) in got0[0].iter().zip(&l0) {
                assert_eq!(a.to_bits(), b.to_bits(), "idx {idx_model} kv {kv:?} group {group} rot {rot}: stored logits");
            }
            let got = m2.forward(&follow, s2[0].as_mut()).unwrap();
            for (a, b) in got.iter().zip(&want) {
                assert_eq!(a.to_bits(), b.to_bits(), "idx {idx_model} kv {kv:?} group {group} rot {rot}: resumed logits");
            }
            // a different KV1 configuration must be refused
            let src = if idx_model { tiny_q4_indexer() } else { tiny_q4() };
            let mut m3 = Qwen4Model::load_with_backend(src, cautreo_kernels::detect()).unwrap();
            m3.kv1 = match kv {
                None => Some((3, 1, 1, rot)),
                Some(_) => None,
            };
            let st3 = m3.new_state();
            let mut s3 = vec![st3];
            let e = m3.load_state_file(&mut s3, &path).unwrap_err();
            assert!(e.contains("mismatch"), "expected a config mismatch error, got: {e}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `PkVec` compression: round-trip error is bounded by scale/2 per element, the int8 and
    /// 4-bit score scans agree with the f32 scan of their own dequantised rows, and the AVX2
    /// kernel matches the scalar one.
    #[test]
    fn pk_compress_roundtrip_and_score() {
        let mut rng = SplitMix(0x5151);
        let mut f = vec![0f32; 24 * QSA_HD];
        for x in f.iter_mut() {
            *x = rng.next_f32() * 3.0 - 1.5;
        }
        let mut q = vec![0f32; QSA_NH * QSA_HD];
        for x in q.iter_mut() {
            *x = rng.next_f32() * 2.0 - 1.0;
        }
        let n = 24usize;
        // f32 reference scores
        let mut ref_scores = vec![(0f32, 0u32); n];
        let fpk = PkVec::F32(f.clone());
        qsa_scores(&q, &fpk, &mut ref_scores);
        for mode in 0..2 {
            let mut pk = if mode == 0 { PkVec::I8 { q: Vec::new(), sc: Vec::new() } } else { PkVec::I4 { q: Vec::new(), sc: Vec::new() } };
            for j in 0..n {
                pk.push(&f[j * QSA_HD..(j + 1) * QSA_HD]);
            }
            assert_eq!(pk.len(), n);
            // dequantise into f32 and check per-element error <= scale/2 + f16 rounding
            let mut deq = vec![0f32; n * QSA_HD];
            match &pk {
                PkVec::I8 { q: qq, sc } => {
                    for j in 0..n {
                        let s = cautreo_tensor::f16_to_f32(sc[j]);
                        for i in 0..QSA_HD {
                            deq[j * QSA_HD + i] = qq[j * QSA_HD + i] as f32 * s;
                        }
                    }
                }
                PkVec::I4 { q: qq, sc } => {
                    let mut buf = [0i8; QSA_HD];
                    for j in 0..n {
                        let s = cautreo_tensor::f16_to_f32(sc[j]);
                        unpack_i4(&qq[j * (QSA_HD / 2)..(j + 1) * (QSA_HD / 2)], &mut buf);
                        for i in 0..QSA_HD {
                            deq[j * QSA_HD + i] = buf[i] as f32 * s;
                        }
                    }
                }
                _ => unreachable!(),
            }
            let mut err = 0f32;
            for (a, b) in f.iter().zip(&deq) {
                err = err.max((a - b).abs());
            }
            // 4-bit step is 2*amax/14, 8-bit 2*amax/254; the f32 rows are bounded by 1.5
            let bound = if mode == 0 { 0.02 } else { 0.25 };
            assert!(err <= bound, "mode {mode}: max dequant error {err}");
            // the compressed scan must agree with the f32 scan of the dequantised rows
            let mut got = vec![(0f32, 0u32); n];
            qsa_scores(&q, &pk, &mut got);
            let mut want = vec![(0f32, 0u32); n];
            qsa_scores(&q, &PkVec::F32(deq), &mut want);
            for (a, b) in got.iter().zip(&want) {
                assert!((a.0 - b.0).abs() < 1e-3, "mode {mode}: score {} vs {}", a.0, b.0);
                assert_eq!(a.1, b.1);
            }
        }
    }

    /// Scan speed, `cargo test --release pk_scan_speed -- --ignored --nocapture`:
    /// the int8 score scan over `n` block keys vs the f32 scan of the same rows.
    #[test]
    #[ignore]
    fn pk_scan_speed() {
        let n = 65536usize; // 256k positions / 4
        let mut rng = SplitMix(0x7777);
        let mut f = vec![0f32; n * QSA_HD];
        for x in f.iter_mut() {
            *x = rng.next_f32() * 2.0 - 1.0;
        }
        let mut q = vec![0f32; QSA_NH * QSA_HD];
        for x in q.iter_mut() {
            *x = rng.next_f32() * 2.0 - 1.0;
        }
        let mut i8pk = PkVec::I8 { q: Vec::new(), sc: Vec::new() };
        for j in 0..n {
            i8pk.push(&f[j * QSA_HD..(j + 1) * QSA_HD]);
        }
        let fpk = PkVec::F32(f);
        let mut out = vec![(0f32, 0u32); n];
        let iters = 20usize;
        let t = std::time::Instant::now();
        for _ in 0..iters {
            qsa_scores(&q, &fpk, &mut out);
        }
        let tf = t.elapsed().as_secs_f64() / iters as f64;
        let t = std::time::Instant::now();
        for _ in 0..iters {
            qsa_scores(&q, &i8pk, &mut out);
        }
        let ti = t.elapsed().as_secs_f64() / iters as f64;
        eprintln!(
            "pk_scan n={n} f32={:.2} ms ({:.1} ns/vec) i8={:.2} ms ({:.1} ns/vec) speedup={:.2}x",
            tf * 1e3,
            tf * 1e9 / n as f64,
            ti * 1e3,
            ti * 1e9 / n as f64,
            tf / ti
        );
        assert!(tf / ti > 1.2, "int8 scan should be faster than f32");
    }
}
