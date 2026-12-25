//! Opt-in MoE-path profiler (`CAUTREO_MOE_PROF=1`): activation-quantise time, kernel time,
//! dispatch wall time and per-chunk busy time (imbalance), as nanoseconds.
//! All counters are only touched when the env var is set, so the normal path is unchanged.
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

/// Thread-time spent quantising the activation inside `kquant::matvec` (summed over threads).
pub static QUANT_NS: AtomicU64 = AtomicU64::new(0);
pub static QUANT_N: AtomicU64 = AtomicU64::new(0);
/// Thread-time spent in the weight kernel inside `kquant::matvec` (summed over threads).
pub static KERNEL_NS: AtomicU64 = AtomicU64::new(0);
pub static KERNEL_N: AtomicU64 = AtomicU64::new(0);
/// Wall time of the whole `matvec_many_parallel` call (dispatch + wait).
pub static DISPATCH_NS: AtomicU64 = AtomicU64::new(0);
pub static DISPATCH_N: AtomicU64 = AtomicU64::new(0);
pub static JOBS: AtomicU64 = AtomicU64::new(0);
/// Sum over chunks of `chunks` and of the per-chunk busy nanoseconds.
pub static RUN_CHUNKS: AtomicU64 = AtomicU64::new(0);
pub static CHUNK_BUSY_NS: AtomicU64 = AtomicU64::new(0);
/// Grouped-expert kernel time (gate/up = 3 weights counted, down = 1) from `moe_ffn_batch`.
pub static GU_NS: AtomicU64 = AtomicU64::new(0);
pub static GU_N: AtomicU64 = AtomicU64::new(0);
/// Wall time of the grouped-expert `run_chunks` dispatch and how many experts/threads it used.
pub static PAR_WALL_NS: AtomicU64 = AtomicU64::new(0);
pub static PAR_N: AtomicU64 = AtomicU64::new(0);
pub static PAR_JOBS: AtomicU64 = AtomicU64::new(0);
pub static PAR_TH: AtomicU64 = AtomicU64::new(0);
/// Per-dispatch imbalance: for each grouped MoE dispatch, the wall time and the slowest chunk's
/// busy time, so tail waste is visible (`PAR_IMB_NS` = sum over dispatches of (max_chunk_busy*th -
/// sum_chunk_busy)).
pub static PAR_TAIL_NS: AtomicU64 = AtomicU64::new(0);
pub static PAR_WORK_NS: AtomicU64 = AtomicU64::new(0);
/// Sum over grouped dispatches of (thread-busy time) and (wall time × threads used).
pub static PAR_BUSY_NS: AtomicU64 = AtomicU64::new(0);
pub static PAR_CAPACITY_NS: AtomicU64 = AtomicU64::new(0);
/// Phase-barrier tail of the two-phase grouped decode (gate/up, then down): per phase,
/// `max_chunk_busy * threads - sum_chunk_busy`, summed. This is the time threads sit idle at
/// the end of a phase, which a single merged queue could in principle fill.
pub static PHASE_TAIL_NS: AtomicU64 = AtomicU64::new(0);
pub static PHASE_N: AtomicU64 = AtomicU64::new(0);
/// Same, split by phase (0 = gate/up, 1 = down).
pub static PHASE_TAIL_A_NS: AtomicU64 = AtomicU64::new(0);
pub static PHASE_TAIL_B_NS: AtomicU64 = AtomicU64::new(0);
/// Per-thread-id expert counts (to see the work split between the pool's chunks).
pub static PAR_CHUNK_JOBS: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];
/// Expert kernel time by weight dtype tag (0 IQ1S, 1 IQ1M, 2 IQ2XXS, 3 IQ2XS, 4 Q4K, 5 other).
pub static DT_NS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
pub static DT_N: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
/// Expert kernel time by (m tokens, clamped to 0..=3) x dtype tag, as nanoseconds and calls.
pub static M_NS: [[AtomicU64; 6]; 4] = [const { [const { AtomicU64::new(0) }; 6] }; 4];
pub static M_N: [[AtomicU64; 6]; 4] = [const { [const { AtomicU64::new(0) }; 6] }; 4];

/// Dtype tag used for the [`DT_NS`] buckets.
pub fn dt_tag(d: cautreo_tensor::DType) -> usize {
    use cautreo_tensor::DType::*;
    match d {
        IQ1S => 0,
        IQ1M => 1,
        IQ2XXS => 2,
        IQ2XS => 3,
        Q4K => 4,
        _ => 5,
    }
}
/// Per-chunk-id busy time (accumulated over calls), up to 64 chunks.
pub static CHUNK_NS: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];
pub static CHUNK_N: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("CAUTREO_MOE_PROF").as_deref() == Ok("1"))
}

thread_local! {
    static TL_QUANT_NS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static TL_QUANT_N: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static TL_KERNEL_NS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static TL_KERNEL_N: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static TL_GU_NS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static TL_GU_N: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static TL_DT: std::cell::Cell<[u64; 8]> = const { std::cell::Cell::new([0u64; 8]) };
}

/// Adds to this thread's quantise bucket (no-op unless `on()`).
#[inline]
pub fn tl_quant_add(ns: u64) {
    TL_QUANT_NS.with(|c| c.set(c.get() + ns));
    TL_QUANT_N.with(|c| c.set(c.get() + 1));
}

/// Adds to this thread's kernel bucket (no-op unless `on()`).
#[inline]
pub fn tl_kernel_add(ns: u64) {
    TL_KERNEL_NS.with(|c| c.set(c.get() + ns));
    TL_KERNEL_N.with(|c| c.set(c.get() + 1));
}

/// Adds `ns` to this thread's "grouped gate/up (n weights)" bucket (`kind`: 1 = down, 3 = gu).
#[inline]
pub fn tl_gu_add(ns: u64, kind: u64) {
    TL_GU_NS.with(|c| c.set(c.get() + ns));
    TL_GU_N.with(|c| c.set(c.get() + kind));
}

/// Adds `ns` to this thread's per-dtype bucket `tag` (see [`dt_tag`]).
#[inline]
pub fn tl_dt_add(ns: u64, tag: usize) {
    TL_DT.with(|c| {
        let mut a = c.get();
        a[tag] += ns;
        c.set(a);
    });
}

/// Moves this thread's buckets into the globals (called at the end of every chunk).
pub fn flush_thread() {
    TL_DT.with(|c| {
        let a = c.replace([0u64; 8]);
        for (i, v) in a.iter().enumerate() {
            if *v > 0 {
                DT_NS[i].fetch_add(*v, Ordering::Relaxed);
                DT_N[i].fetch_add(1, Ordering::Relaxed);
            }
        }
    });
    TL_GU_NS.with(|c| {
        let v = c.replace(0);
        if v > 0 {
            GU_NS.fetch_add(v, Ordering::Relaxed);
        }
    });
    TL_GU_N.with(|c| {
        let v = c.replace(0);
        if v > 0 {
            GU_N.fetch_add(v, Ordering::Relaxed);
        }
    });
    TL_QUANT_NS.with(|c| {
        let v = c.replace(0);
        if v > 0 {
            QUANT_NS.fetch_add(v, Ordering::Relaxed);
        }
    });
    TL_QUANT_N.with(|c| {
        let v = c.replace(0);
        if v > 0 {
            QUANT_N.fetch_add(v, Ordering::Relaxed);
        }
    });
    TL_KERNEL_NS.with(|c| {
        let v = c.replace(0);
        if v > 0 {
            KERNEL_NS.fetch_add(v, Ordering::Relaxed);
        }
    });
    TL_KERNEL_N.with(|c| {
        let v = c.replace(0);
        if v > 0 {
            KERNEL_N.fetch_add(v, Ordering::Relaxed);
        }
    });
}

pub fn reset() {
    for a in [&QUANT_NS, &QUANT_N, &KERNEL_NS, &KERNEL_N, &DISPATCH_NS, &DISPATCH_N, &JOBS, &RUN_CHUNKS, &CHUNK_BUSY_NS, &GU_NS, &GU_N, &PAR_WALL_NS, &PAR_N, &PAR_JOBS, &PAR_TH, &PAR_CAPACITY_NS, &PAR_WORK_NS, &PAR_TAIL_NS, &PHASE_TAIL_NS, &PHASE_N, &PHASE_TAIL_A_NS, &PHASE_TAIL_B_NS] {
        a.store(0, Ordering::Relaxed);
    }
    for i in 0..64 {
        CHUNK_NS[i].store(0, Ordering::Relaxed);
        CHUNK_N[i].store(0, Ordering::Relaxed);
        PAR_CHUNK_JOBS[i].store(0, Ordering::Relaxed);
    }
    for i in 0..8 {
        DT_NS[i].store(0, Ordering::Relaxed);
        DT_N[i].store(0, Ordering::Relaxed);
    }
}

/// `mprof` line: quantise / kernel thread-time, dispatch wall time, chunk busy spread.
pub fn report() -> String {
    let s = |a: &AtomicU64| a.load(Ordering::Relaxed) as f64 / 1e9;
    let dn = DISPATCH_N.load(Ordering::Relaxed).max(1);
    let mut out = format!(
        "mprof dispatch_n={} jobs={} jobs_per_dispatch={:.1} dispatch_s={:.3} quant_s={:.3} (n={}, {:.1} us/job) kernel_s={:.3} (n={}, {:.1} us/job) chunks={} chunk_busy_s={:.3}",
        DISPATCH_N.load(Ordering::Relaxed),
        JOBS.load(Ordering::Relaxed),
        JOBS.load(Ordering::Relaxed) as f64 / dn as f64,
        s(&DISPATCH_NS),
        s(&QUANT_NS),
        QUANT_N.load(Ordering::Relaxed),
        1e6 * s(&QUANT_NS) / QUANT_N.load(Ordering::Relaxed).max(1) as f64,
        s(&KERNEL_NS),
        KERNEL_N.load(Ordering::Relaxed),
        1e6 * s(&KERNEL_NS) / KERNEL_N.load(Ordering::Relaxed).max(1) as f64,
        RUN_CHUNKS.load(Ordering::Relaxed),
        s(&CHUNK_BUSY_NS),
    );
    let mut mx = 0f64;
    let mut mn = f64::MAX;
    let mut n = 0;
    for i in 0..64 {
        let c = CHUNK_N[i].load(Ordering::Relaxed);
        if c > 0 {
            let v = CHUNK_NS[i].load(Ordering::Relaxed) as f64 / 1e3 / c as f64;
            mx = mx.max(v);
            mn = mn.min(v);
            n += 1;
        }
    }
    if n > 0 {
        out += &format!(" chunk_min_us={mn:.1} chunk_max_us={mx:.1} (per-chunk avg busy, min/max over chunk ids)");
    }
    out += &format!(
        " gu_s={:.3} gu_n={}",
        s(&GU_NS),
        GU_N.load(Ordering::Relaxed)
    );
    let pn = PAR_N.load(Ordering::Relaxed).max(1);
    let cap = PAR_CAPACITY_NS.load(Ordering::Relaxed).max(1) as f64;
    out += &format!(
        " moe_par_n={} moe_par_wall_s={:.3} moe_par_jobs={} moe_par_th_sum={} (avg {:.2} th) util={:.1}% (thread-busy/wall*th) phase_tail_s={:.3} gu_tail_s={:.3} dn_tail_s={:.3} phase_n={} average_jobs_per_chunk_id:",
        PAR_N.load(Ordering::Relaxed),
        s(&PAR_WALL_NS),
        PAR_JOBS.load(Ordering::Relaxed),
        PAR_TH.load(Ordering::Relaxed),
        PAR_TH.load(Ordering::Relaxed) as f64 / pn as f64,
        100.0 * PAR_WORK_NS.load(Ordering::Relaxed) as f64 / cap,
        s(&PHASE_TAIL_NS),
        s(&PHASE_TAIL_A_NS),
        s(&PHASE_TAIL_B_NS),
        PHASE_N.load(Ordering::Relaxed),
    );
    for i in 0..16 {
        let v = PAR_CHUNK_JOBS[i].load(Ordering::Relaxed);
        if v > 0 {
            out += &format!(" c{i}={:.0}", v as f64 / pn as f64);
        }
    }
    const DN: [&str; 6] = ["IQ1S", "IQ1M", "IQ2XXS", "IQ2XS", "Q4K", "other"];
    out += " dt:";
    for i in 0..6 {
        let v = DT_NS[i].load(Ordering::Relaxed);
        if v > 0 {
            out += &format!(" {}={:.3}s/{}", DN[i], v as f64 / 1e9, DT_N[i].load(Ordering::Relaxed));
        }
    }
    out
}
