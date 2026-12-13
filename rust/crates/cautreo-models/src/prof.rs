//! Opt-in wall-clock profiler (`CAUTREO_PROF=1`): named buckets of nanoseconds.
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

pub const NAMES: [&str; 10] = [
    "lm_head", "router", "fetch", "experts", "shared", "lin_proj", "lin_step", "attn", "embed", "other",
];
static T: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("CAUTREO_PROF").is_ok())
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
pub fn report() -> String {
    NAMES.iter().zip(T.iter()).map(|(n, t)| format!("{n}={:.3}", t.load(Ordering::Relaxed) as f64 / 1e9)).collect::<Vec<_>>().join(" ")
}
