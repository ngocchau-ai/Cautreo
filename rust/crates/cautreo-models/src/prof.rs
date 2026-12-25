//! Opt-in wall-clock profiler (`CAUTREO_PROF=1`): named buckets of nanoseconds.
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

pub const NAMES: [&str; 10] = [
    "lm_head", "router", "fetch", "experts", "shared", "lin_proj", "lin_step", "attn", "embed", "other",
];
static T: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// Fine-grained buckets (seconds, printed as `prof2 ...`), for prefill investigations.
pub const NAMES2: [&str; 35] = [
    "p2_attn_mm",        // 0 full-attn q/k/v qsa projections
    "p2_attn_row",       // 1 full-attn per-row loop (rmsnorm/rope/kv_push)
    "p2_attn_attend",    // 2 full-attn attend per row
    "p2_attn_wo",        // 3 full-attn output projection
    "p2_lin_conv",       // 4 linear_prefill conv
    "p2_lin_head",       // 5 linear_prefill head recurrence
    "p2_lin_out",        // 6 linear out projection
    "p2_moe_router",     // 7 router mm + route
    "p2_moe_group",      // 8 users/group build
    "p2_moe_gateup",     // 9 expert gate+up (+ shared)
    "p2_moe_down",       // 10 expert down
    "p2_moe_shared",     // 11 shared expert
    "p2_hc_gnorm",       // 12 hc_mix gnorm
    "p2_hc_down",        // 13 hc_mix down mm
    "p2_hc_up",          // 14 hc_mix up mm
    "p2_hc_sig",         // 15 hc_mix sigmoid loop
    "p2_hc_comb",        // 16 hc_combine
    "p2_ple_rows",       // 17 PLE row gather/dequant
    "p2_ple_mm",         // 18 PLE key/value mm
    "p2_ple_tail",       // 19 PLE tail loop
    "p2_emb",            // 20 embedding dequant
    "p2_moe_other",      // 21 moe misc (fetch/alloc/silu)
    "p2_attn_normrope",  // 22 attention row: q/k rmsnorm + rope
    "p2_attn_kv",        // 23 attention row: kv_push
    "p2_attn_gate",      // 24 attention row: output gate sigmoid
    "p2_attn_qsa",       // 25 attention row: qsa push/cells
    "p2_lin_qkvz",       // 26 linear qkvz projection
    "p2_lin_ba",         // 27 linear beta/alpha projection
    "p3_hc1_alloc",      // 28 hc_mix (single token): scratch vec allocations
    "p3_hc1_gnorm",      // 29 hc_mix (single token): gnorm
    "p3_hc1_down",       // 30 hc_mix (single token): down matvec
    "p3_hc1_sig",        // 31 hc_mix (single token): silu/sigmoid on lo
    "p3_hc1_up",         // 32 hc_mix (single token): up matvec
    "p3_hc1_mul",        // 33 hc_mix (single token): AVX2 sigm_mul_acc combine loop
    "p3_hc_combine",     // 34 hc_combine
];
static T2: [AtomicU64; 35] = [const { AtomicU64::new(0) }; 35];

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("CAUTREO_PROF").is_ok())
}

/// Fine buckets are opt-in separately (`CAUTREO_PROF2=1`) so the coarse profile stays cheap.
pub fn on2() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("CAUTREO_PROF2").is_ok())
}

pub struct Span(usize, Option<Instant>);
impl Drop for Span {
    fn drop(&mut self) {
        if let Some(t) = self.1 {
            T[self.0].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
}
#[inline]
pub fn span(i: usize) -> Span {
    Span(i, if on() { Some(Instant::now()) } else { None })
}
/// Fine-grained span (index into `NAMES2`), only timed when `CAUTREO_PROF2` is set.
#[inline]
pub fn span2(i: usize) -> Span2 {
    Span2(i, if on2() { Some(Instant::now()) } else { None })
}
pub struct Span2(usize, Option<Instant>);
impl Drop for Span2 {
    fn drop(&mut self) {
        if let Some(t) = self.1 {
            T2[self.0].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
}
pub fn report() -> String {
    NAMES.iter().zip(T.iter()).map(|(n, t)| format!("{n}={:.3}", t.load(Ordering::Relaxed) as f64 / 1e9)).collect::<Vec<_>>().join(" ")
}
/// Zeroes the coarse buckets (used by `multi` to split prefill from decode time).
pub fn reset() {
    for t in T.iter() {
        t.store(0, Ordering::Relaxed);
    }
}
/// Zeroes the fine buckets.
pub fn reset2() {
    for t in T2.iter() {
        t.store(0, Ordering::Relaxed);
    }
}
/// Fine buckets; each printed as `name=seconds` separated by spaces.
pub fn report2() -> String {
    NAMES2.iter().zip(T2.iter()).map(|(n, t)| format!("{n}={:.3}", t.load(Ordering::Relaxed) as f64 / 1e9)).collect::<Vec<_>>().join(" ")
}
