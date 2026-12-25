//! Row-parallel matvec on a persistent worker pool (std only, no dependencies).
//!
//! Rows are split into contiguous chunks and each chunk is computed by the backend's own
//! single-threaded `matvec` on a sub-view. Each output row depends only on its own weight row
//! and `x` (and per-row arithmetic does not depend on the row's position in a chunk), so the
//! result is bit-identical to the single-thread call for any thread count.
//!
//! Workers are spawned once and reused: a `std::thread::scope` per matvec costs tens of
//! microseconds per thread, a large fraction of a decode-rate matvec. Idle workers spin briefly
//! (calls arrive back to back during decode) and then park on a condvar.
use crate::Backend;
use cautreo_tensor::WeightView;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::thread::JoinHandle;

/// Spin iterations before a worker (or the caller) parks on a condvar.
///
/// Measured on i5-12450H: one `spin_loop` is ~23 ns, so 20k spins = ~460 µs of busy-waiting
/// between matvec calls — shorter than the inter-call gap of a decode step, so workers parked
/// on nearly every barrier and the condvar wake-up cost ~40% of decode (7.14 vs 9.42 tok/s at
/// s1 n=64, quiet machine). 200k spins (~4.6 ms) keeps workers hot across every gap inside a
/// decode step while still parking quickly between requests, so an idle process does not spin
/// forever (`u32::MAX` never parks: same 9.45 tok/s, but busy-waits until shutdown).
const SPIN: u32 = 200_000;

/// Spin limit actually used (`CAUTREO_SPIN=<n>`, default [`SPIN`]).
///
/// `0` parks immediately, `u32::MAX` never parks (workers stay hot; they still exit on drop
/// because the spin loop checks the shutdown flag). Read once per process so the value is
/// stable for the whole run.
pub fn spin_limit() -> u64 {
    static LIM: OnceLock<u64> = OnceLock::new();
    *LIM.get_or_init(|| match std::env::var("CAUTREO_SPIN") {
        Ok(v) => match v.trim().parse::<u32>() {
            Ok(n) => n as u64,
            Err(_) => SPIN as u64,
        },
        Err(_) => SPIN as u64,
    })
}

/// Spin limit for the *caller* waiting for `remaining == 0` (`CAUTREO_SPIN_CALLER`, default
/// [`spin_limit`]). The caller waiting on workers should park early when the machine is shared:
/// a spinning caller holds a core a lagging worker may need, which turns a slow worker into a
/// convoy.
pub fn caller_spin_limit() -> u64 {
    static LIM: OnceLock<u64> = OnceLock::new();
    *LIM.get_or_init(|| match std::env::var("CAUTREO_SPIN_CALLER") {
        Ok(v) => match v.trim().parse::<u32>() {
            Ok(n) => n as u64,
            Err(_) => spin_limit(),
        },
        Err(_) => spin_limit(),
    })
}

/// Spin budget for a pool with `workers + 1` runnable threads on this CPU.
///
/// Busy-waiting only pays when every thread has a core of its own. A pool larger than the CPU
/// (e.g. `threads = 64` on 12 logical CPUs, which the bit-identity tests do) would have dozens
/// of threads spinning at once, each stealing the core a worker needs to finish: the kernels
/// suite went from 0.6 s to 78 s with an unconditional 200k spin. Oversubscribed pools park
/// immediately.
fn pool_spin_limit(workers: usize) -> u64 {
    // `available_parallelism` is not affinity-aware on Windows, so prefer the pinned P-core mask
    // when the pool has one.
    let cpus = match affinity::mask() {
        Some(m) if m != 0 => m.count_ones() as usize,
        _ => std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
    };
    if workers + 1 > cpus {
        0
    } else {
        spin_limit()
    }
}

/// Pool counters (always cheap: relaxed atomics on a handful of cache lines).
#[derive(Clone, Copy, Debug, Default)]
pub struct PoolStats {
    /// `ThreadPool::run` calls that dispatched to workers (`nchunks > 1`).
    pub runs: u64,
    /// Total wall nanoseconds spent inside those `run` calls.
    pub run_ns: u64,
    /// Worker park events (worker spun out its budget and went to sleep on the condvar).
    pub parks: u64,
    /// Caller park events (caller spun out its budget waiting for `remaining == 0`).
    pub caller_parks: u64,
}

static STATS_RUNS: AtomicU64 = AtomicU64::new(0);
static STATS_RUN_NS: AtomicU64 = AtomicU64::new(0);
static STATS_PARKS: AtomicU64 = AtomicU64::new(0);
static STATS_CALLER_PARKS: AtomicU64 = AtomicU64::new(0);

/// Snapshot of the pool counters since process start (or the last [`reset_pool_stats`]).
pub fn pool_stats() -> PoolStats {
    PoolStats {
        runs: STATS_RUNS.load(Ordering::Relaxed),
        run_ns: STATS_RUN_NS.load(Ordering::Relaxed),
        parks: STATS_PARKS.load(Ordering::Relaxed),
        caller_parks: STATS_CALLER_PARKS.load(Ordering::Relaxed),
    }
}

/// Zeroes the pool counters.
pub fn reset_pool_stats() {
    STATS_RUNS.store(0, Ordering::Relaxed);
    STATS_RUN_NS.store(0, Ordering::Relaxed);
    STATS_PARKS.store(0, Ordering::Relaxed);
    STATS_CALLER_PARKS.store(0, Ordering::Relaxed);
}

fn stats_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("CAUTREO_POOL_STATS").map(|v| v.trim() == "1").unwrap_or(false);
        if on {
            register_exit_hook();
        }
        on
    })
}

/// Prints `pool_stats ...` on stderr at process exit when `CAUTREO_POOL_STATS=1`.
fn register_exit_hook() {
    extern "C" {
        fn atexit(f: extern "C" fn()) -> i32;
    }
    extern "C" fn dump() {
        let s = pool_stats();
        let us = if s.runs > 0 { s.run_ns as f64 / s.runs as f64 / 1000.0 } else { 0.0 };
        eprintln!(
            "pool_stats runs={} run_ns={} us_per_run={:.2} parks={} caller_parks={} spin={}",
            s.runs,
            s.run_ns,
            us,
            s.parks,
            s.caller_parks,
            spin_limit()
        );
    }
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| unsafe {
        atexit(dump);
    });
}

/// Hybrid-CPU affinity (Intel P-cores / E-cores, ARM big.LITTLE).
///
/// On a hybrid CPU the E-cores are far slower per thread than the P-cores; a pool that spreads
/// its workers over both classes runs at the speed of its slowest member for every barrier
/// (measured: 3x slower decode at B>=16). When the CPU reports more than one core class we keep
/// the whole process on the highest class (P-cores) by default. `CAUTREO_PIN=0` disables it.
/// A CPU with a single core class is left alone (no-op).
mod affinity {
    #[cfg(windows)]
    mod imp {
        use std::ffi::c_void;
        use std::sync::OnceLock;

        const RELATION_PROCESSOR_CORE: u32 = 0;
        const ERROR_INSUFFICIENT_BUFFER: u32 = 122;

        #[link(name = "kernel32")]
        extern "system" {
            fn GetLogicalProcessorInformationEx(relation: u32, buf: *mut c_void, len: *mut u32) -> i32;
            fn GetCurrentProcess() -> *mut c_void;
            fn GetCurrentThread() -> *mut c_void;
            fn SetProcessAffinityMask(h: *mut c_void, mask: usize) -> i32;
            fn SetThreadAffinityMask(h: *mut c_void, mask: usize) -> usize;
            fn GetProcessAffinityMask(h: *mut c_void, proc_mask: *mut usize, sys_mask: *mut usize) -> i32;
            fn GetLastError() -> u32;
        }

        fn rd16(b: &[u8], o: usize) -> u16 {
            u16::from_le_bytes([b[o], b[o + 1]])
        }
        fn rd32(b: &[u8], o: usize) -> u32 {
            u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
        }
        fn rdptr(b: &[u8], o: usize) -> usize {
            let mut v = 0usize;
            for i in 0..std::mem::size_of::<usize>() {
                v |= (b[o + i] as usize) << (8 * i);
            }
            v
        }

        /// Mask of the cores in the highest `EfficiencyClass` of processor group 0, or `None`
        /// when the CPU has only one core class / the topology cannot be read.
        fn detect() -> Option<usize> {
            unsafe {
                let mut len: u32 = 0;
                if GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, std::ptr::null_mut(), &mut len) != 0 {
                    return None;
                }
                if len == 0 || GetLastError() != ERROR_INSUFFICIENT_BUFFER {
                    return None;
                }
                let mut buf = vec![0u8; len as usize];
                if GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, buf.as_mut_ptr() as *mut c_void, &mut len) == 0 {
                    return None;
                }
                let mut cores: Vec<(u8, usize)> = Vec::new();
                let mut off = 0usize;
                while off + 48 <= len as usize {
                    let rel = rd32(&buf, off);
                    let size = rd32(&buf, off + 4) as usize;
                    if size < 48 || off + size > len as usize {
                        break;
                    }
                    if rel == RELATION_PROCESSOR_CORE {
                        // PROCESSOR_RELATIONSHIP: Flags(1), EfficiencyClass(1), RelativePerformance(2),
                        // RelativeEfficiency(2), Reserved(16), GroupCount(2), GroupMask[GroupCount].
                        let eff = buf[off + 9];
                        let groups = rd16(&buf, off + 30);
                        if groups >= 1 {
                            let mask = rdptr(&buf, off + 32);
                            let grp = rd16(&buf, off + 40);
                            if grp == 0 && mask != 0 {
                                cores.push((eff, mask));
                            }
                        }
                    }
                    off += size;
                }
                if cores.is_empty() {
                    return None;
                }
                let max = cores.iter().map(|c| c.0).max().unwrap_or(0);
                let min = cores.iter().map(|c| c.0).min().unwrap_or(0);
                if max == min {
                    return None; // single core class: nothing to pin
                }
                let mut mask = 0usize;
                for (eff, m) in &cores {
                    if *eff == max {
                        mask |= *m;
                    }
                }
                // Only keep CPUs the process is actually allowed to use.
                let (mut p, mut s) = (0usize, 0usize);
                if GetProcessAffinityMask(GetCurrentProcess(), &mut p, &mut s) != 0 {
                    mask &= p;
                }
                if mask == 0 { None } else { Some(mask) }
            }
        }

        fn cached() -> &'static Option<usize> {
            static MASK: OnceLock<Option<usize>> = OnceLock::new();
            MASK.get_or_init(|| {
                if std::env::var("CAUTREO_PIN").map(|v| v.trim() == "0").unwrap_or(false) {
                    return None;
                }
                detect()
            })
        }

        /// Pins every thread of the process (existing and future) to the P-core mask once.
        pub fn pin_process() -> Option<usize> {
            let m = (*cached())?;
            static DONE: OnceLock<()> = OnceLock::new();
            DONE.get_or_init(|| {
                if unsafe { SetProcessAffinityMask(GetCurrentProcess(), m) } != 0 {
                    eprintln!("cautreo: hybrid CPU detected, pinned to performance cores (mask {m:#x})");
                }
            });
            Some(m)
        }

        /// Pins the calling thread (belt and braces for workers spawned after the process mask).
        pub fn pin_thread() {
            if let Some(m) = *cached() {
                unsafe {
                    SetThreadAffinityMask(GetCurrentThread(), m);
                }
            }
        }

        pub fn mask() -> Option<usize> {
            *cached()
        }
    }

    #[cfg(not(windows))]
    mod imp {
        pub fn pin_process() -> Option<usize> {
            None
        }
        pub fn pin_thread() {}
        pub fn mask() -> Option<usize> {
            None
        }
    }

    pub use imp::{mask, pin_process, pin_thread};
}

/// Pins the process to the performance cores of a hybrid CPU (no-op on a single-class CPU or
/// when `CAUTREO_PIN=0`). Returns the applied affinity mask, if any. Called automatically by
/// `ThreadPool::new`; safe to call early from `main` so threads spawned before the pool inherit
/// the mask.
pub fn pin_to_performance_cores() -> Option<usize> {
    affinity::pin_process()
}

/// The P-core mask chosen for this process, if hybrid pinning is active.
pub fn pinned_mask() -> Option<usize> {
    affinity::mask()
}

/// Row-tile granularity of the kernels; chunk boundaries are rounded to it when rows allow.
const TILE_ROWS: usize = 4;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Lifetime-erased pointer to the job closure of the call currently in flight.
#[derive(Clone, Copy)]
struct JobPtr(*const (dyn Fn(usize) + Sync + 'static));
// SAFETY: the pointee is `Sync` and `ThreadPool::run` does not return until every worker is
// finished with it, so the pointer cannot outlive the closure.
unsafe impl Send for JobPtr {}

struct Slot {
    epoch: u64,
    job: Option<JobPtr>,
    nchunks: usize,
    shutdown: bool,
}

struct Shared {
    slot: Mutex<Slot>,
    wake: Condvar,
    /// Mirrors `slot.epoch` so idle workers can spin without taking the lock.
    epoch: AtomicU64,
    remaining: AtomicUsize,
    done_lock: Mutex<()>,
    done: Condvar,
    panicked: AtomicBool,
    /// Set on drop so a worker in an unbounded spin (`CAUTREO_SPIN=u32::MAX`) leaves promptly.
    shutting_down: AtomicBool,
    /// Spin budget for this pool (0 when it is oversubscribed; see [`pool_spin_limit`]).
    spin_lim: u64,
}

/// A persistent pool of `workers` threads plus the calling thread.
pub struct ThreadPool {
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
}

fn worker(sh: Arc<Shared>, idx: usize) {
    affinity::pin_thread();
    let lim = sh.spin_lim;
    let mut seen = 0u64;
    loop {
        let mut spins = 0u64;
        while sh.epoch.load(Ordering::Acquire) == seen && spins < lim {
            // The shutdown flag is only polled every 256 spins so an unbounded spin stays hot
            // yet still exits within microseconds when the pool is dropped.
            if spins & 255 == 0 && sh.shutting_down.load(Ordering::Relaxed) {
                return;
            }
            std::hint::spin_loop();
            spins += 1;
        }
        let (job, n) = {
            let mut g = lock(&sh.slot);
            if g.epoch == seen && !g.shutdown {
                // Worker exhausted its spin budget and has to sleep.
                STATS_PARKS.fetch_add(1, Ordering::Relaxed);
            }
            while g.epoch == seen && !g.shutdown {
                g = sh.wake.wait(g).unwrap_or_else(|e| e.into_inner());
            }
            if g.shutdown {
                return;
            }
            seen = g.epoch;
            (g.job, g.nchunks)
        };
        if idx < n {
            if let Some(job) = job {
                let _g = JobGuard::enter();
                // SAFETY: `run` keeps the closure alive until `remaining` reaches 0, which only
                // happens after this call returns (decrement below).
                let r = catch_unwind(AssertUnwindSafe(|| unsafe { (*job.0)(idx) }));
                if r.is_err() {
                    sh.panicked.store(true, Ordering::Release);
                }
            }
            if sh.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                let _g = lock(&sh.done_lock);
                sh.done.notify_one();
            }
        }
    }
}

/// Nanoseconds spent in pooled matmuls by weight type (Q4_K, Q6_K, other), for profiling.
pub static MMPROF: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

impl ThreadPool {
    /// Pool able to run up to `workers + 1` chunks concurrently (caller included).
    pub fn new(workers: usize) -> Self {
        // Hybrid CPU: keep the whole process (caller + workers) on the performance cores.
        affinity::pin_process();
        affinity::pin_thread();
        let _ = stats_on();
        let spin_lim = pool_spin_limit(workers);
        let shared = Arc::new(Shared {
            slot: Mutex::new(Slot {
                epoch: 0,
                job: None,
                nchunks: 0,
                shutdown: false,
            }),
            wake: Condvar::new(),
            epoch: AtomicU64::new(0),
            remaining: AtomicUsize::new(0),
            done_lock: Mutex::new(()),
            done: Condvar::new(),
            panicked: AtomicBool::new(false),
            shutting_down: AtomicBool::new(false),
            spin_lim,
        });
        let handles = (1..=workers)
            .map(|idx| {
                let sh = Arc::clone(&shared);
                std::thread::Builder::new()
                    .name(format!("cautreo-w{idx}"))
                    .spawn(move || worker(sh, idx))
                    .expect("spawn worker")
            })
            .collect();
        Self { shared, handles }
    }

    /// Number of background workers (the caller thread comes on top).
    pub fn workers(&self) -> usize {
        self.handles.len()
    }

    /// Runs `f(0..nchunks)` concurrently and returns when all are done. Chunk 0 runs on the
    /// caller; `nchunks` must not exceed `workers + 1`. One call at a time per pool.
    pub fn run(&self, nchunks: usize, f: &(dyn Fn(usize) + Sync)) {
        assert!(
            nchunks <= self.handles.len() + 1,
            "more chunks than threads"
        );
        if nchunks <= 1 {
            f(0);
            return;
        }
        let t0 = std::time::Instant::now();
        let sh = &*self.shared;
        // SAFETY: only erases the lifetime; we wait for all workers below before returning
        // (also when chunk 0 panics), so the pointer is never used after `f` is gone.
        let jp = JobPtr(unsafe {
            std::mem::transmute::<
                *const (dyn Fn(usize) + Sync + '_),
                *const (dyn Fn(usize) + Sync + 'static),
            >(f as *const _)
        });
        sh.panicked.store(false, Ordering::Release);
        sh.remaining.store(nchunks - 1, Ordering::Release);
        {
            let mut g = lock(&sh.slot);
            g.job = Some(jp);
            g.nchunks = nchunks;
            g.epoch += 1;
            sh.epoch.store(g.epoch, Ordering::Release);
        }
        sh.wake.notify_all();
        let own = {
            let _g = JobGuard::enter();
            catch_unwind(AssertUnwindSafe(|| f(0)))
        };
        let lim = caller_spin_limit().min(sh.spin_lim);
        let mut spins = 0u64;
        while sh.remaining.load(Ordering::Acquire) != 0 && spins < lim {
            std::hint::spin_loop();
            spins += 1;
        }
        if sh.remaining.load(Ordering::Acquire) != 0 {
            STATS_CALLER_PARKS.fetch_add(1, Ordering::Relaxed);
            let mut g = lock(&sh.done_lock);
            while sh.remaining.load(Ordering::Acquire) != 0 {
                g = sh.done.wait(g).unwrap_or_else(|e| e.into_inner());
            }
        }
        lock(&sh.slot).job = None;
        STATS_RUNS.fetch_add(1, Ordering::Relaxed);
        STATS_RUN_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if let Err(p) = own {
            resume_unwind(p);
        }
        assert!(
            !sh.panicked.load(Ordering::Acquire),
            "a pool worker panicked"
        );
    }

    /// `y = W x` on this pool, using up to `threads` chunks (`0`/`1` run on the caller).
    pub fn matvec(
        &self,
        backend: &dyn Backend,
        w: &WeightView<'_>,
        x: &[f32],
        y: &mut [f32],
        threads: usize,
    ) {
        assert_eq!(x.len(), w.cols);
        assert_eq!(y.len(), w.rows);
        let t = threads.max(1).min(self.workers() + 1).min(w.rows).max(1);
        if t == 1 {
            backend.matvec(w, x, y);
            return;
        }
        let rb = w.row_bytes();
        let mut chunk_rows = w.rows.div_ceil(t);
        if chunk_rows >= 2 * TILE_ROWS || w.rows.is_multiple_of(TILE_ROWS) {
            chunk_rows = chunk_rows.div_ceil(TILE_ROWS) * TILE_ROWS;
        }
        let chunks = w.rows.div_ceil(chunk_rows);
        struct YPtr(*mut f32);
        // SAFETY: each chunk writes a disjoint range of `y`; see the closure below.
        unsafe impl Sync for YPtr {}
        let yp = YPtr(y.as_mut_ptr());
        let yp = &yp;
        let rows = w.rows;
        self.run(chunks, &move |ci| {
            let r0 = ci * chunk_rows;
            let len = chunk_rows.min(rows - r0);
            // SAFETY: [r0, r0+len) lies inside `y` (y.len() == rows) and chunks never overlap;
            // the caller's exclusive borrow of `y` is held for the whole `run`.
            let yc = unsafe { std::slice::from_raw_parts_mut(yp.0.add(r0), len) };
            let sub = WeightView {
                dtype: w.dtype,
                rows: len,
                cols: w.cols,
                bytes: &w.bytes[r0 * rb..(r0 + len) * rb],
            };
            backend.matvec(&sub, x, yc);
        });
    }
}

impl ThreadPool {
    /// Batched `Backend::matmul` split by rows over this pool (bit-identical to one thread).
    ///
    /// # Safety
    /// As for `Backend::matmul`.
    pub unsafe fn matmul(
        &self,
        backend: &dyn Backend,
        w: &WeightView<'_>,
        xs: &[f32],
        n: usize,
        ys: *mut f32,
        ld: usize,
        threads: usize,
    ) {
        let _t0 = std::time::Instant::now();
        // SAFETY: forwarded contract.
        unsafe { self.matmul_inner(backend, w, xs, n, ys, ld, threads) };
        let k = match w.dtype { cautreo_tensor::DType::Q4K => 0, cautreo_tensor::DType::Q6K => 1, _ => 2 };
        MMPROF[k].fetch_add(_t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn matmul_inner(
        &self,
        backend: &dyn Backend,
        w: &WeightView<'_>,
        xs: &[f32],
        n: usize,
        ys: *mut f32,
        ld: usize,
        threads: usize,
    ) {
        let t = threads.max(1).min(self.workers() + 1).min(w.rows).max(1);
        if t == 1 {
            // SAFETY: forwarded contract.
            unsafe { backend.matmul(w, xs, n, ys, ld) };
            return;
        }
        // Wide, short Q8_0 matrices (e.g. 8192 -> 260): split the tokens instead of the rows, so
        // each token is quantised once instead of once per thread. Chunks start at multiples of
        // 4 tokens, so the kernel groups the same tokens together (same values).
        if w.dtype == cautreo_tensor::DType::Q8_0 && w.cols >= 4 * w.rows && n >= 8 && std::env::var("CAUTREO_TOKSPLIT").as_deref() != Ok("0") {
            let tc = t.min(n / 4).max(1);
            let per = n.div_ceil(4).div_ceil(tc) * 4;
            let chunks = n.div_ceil(per);
            struct TPtr(*mut f32);
            // SAFETY: chunks write disjoint token rows of the output.
            unsafe impl Sync for TPtr {}
            impl TPtr {
                fn at(&self, i: usize) -> *mut f32 {
                    self.0.wrapping_add(i)
                }
            }
            let yp = TPtr(ys);
            let cols = w.cols;
            self.run(chunks, &|ci| {
                let (a, b) = (ci * per, ((ci + 1) * per).min(n));
                if a < b {
                    // SAFETY: tokens [a, b) of ys belong to this chunk only.
                    unsafe { backend.matmul(w, &xs[a * cols..b * cols], b - a, yp.at(a * ld), ld) };
                }
            });
            return;
        }
        let rb = w.row_bytes();
        let mut chunk_rows = w.rows.div_ceil(t);
        if chunk_rows >= 2 * TILE_ROWS || w.rows.is_multiple_of(TILE_ROWS) {
            chunk_rows = chunk_rows.div_ceil(TILE_ROWS) * TILE_ROWS;
        }
        let chunks = w.rows.div_ceil(chunk_rows);
        struct YPtr(*mut f32);
        // SAFETY: chunks write disjoint row ranges of every token's output.
        unsafe impl Sync for YPtr {}
        let yp = YPtr(ys);
        let yp = &yp;
        let rows = w.rows;
        if let (true, Some(fr)) = (crate::kquant::is_kquant(w.dtype), backend.kquant_mode()) {
            // Quantise the activations once, split by blocks over the pool, then let every row
            // chunk read the shared copy (same values as each chunk quantising its own).
            thread_local! {
                static XS: std::cell::RefCell<crate::kquant::XQ8K> = std::cell::RefCell::new(Default::default());
            }
            XS.with(|c| {
                let mut xq = c.borrow_mut();
                xq.prepare(xs, n);
                let nb = xs.len() / crate::kquant::QK;
                let raw = xq.raw();
                let qc = chunks.min(nb).max(1);
                self.run(qc, &|ci| {
                    // SAFETY: block ranges are disjoint between chunks and inside the buffers.
                    unsafe { raw.quant_blocks(xs, nb * ci / qc..nb * (ci + 1) / qc) };
                });
                let xq = &*xq;
                self.run(chunks, &move |ci| {
                    let r0 = ci * chunk_rows;
                    let len = chunk_rows.min(rows - r0);
                    let sub = WeightView {
                        dtype: w.dtype,
                        rows: len,
                        cols: w.cols,
                        bytes: &w.bytes[r0 * rb..(r0 + len) * rb],
                    };
                    // SAFETY: rows [r0, r0+len) of each token are owned by this chunk only.
                    unsafe { crate::kquant::matmul_q(&sub, xq, n, yp.0.add(r0), ld, fr) };
                });
            });
            return;
        }
        self.run(chunks, &move |ci| {
            let r0 = ci * chunk_rows;
            let len = chunk_rows.min(rows - r0);
            let sub = WeightView {
                dtype: w.dtype,
                rows: len,
                cols: w.cols,
                bytes: &w.bytes[r0 * rb..(r0 + len) * rb],
            };
            // SAFETY: rows [r0, r0+len) of each token are owned by this chunk only.
            unsafe { backend.matmul(&sub, xs, n, yp.0.add(r0), ld) };
        });
    }
}

/// `Backend::matmul` on the process-wide pool (see [`matvec_parallel`]).
///
/// # Safety
/// As for `Backend::matmul`.
pub unsafe fn matmul_parallel(
    backend: &dyn Backend,
    w: &WeightView<'_>,
    xs: &[f32],
    n: usize,
    ys: *mut f32,
    ld: usize,
    threads: usize,
) {
    let t = threads.max(1).min(w.rows).max(1);
    if t == 1 {
        // SAFETY: forwarded contract.
        unsafe { backend.matmul(w, xs, n, ys, ld) };
        return;
    }
    let mut g = lock(GLOBAL.get_or_init(|| Mutex::new(None)));
    if g.as_ref().is_none_or(|p| p.workers() < t - 1) {
        *g = Some(ThreadPool::new(t - 1));
    }
    if let Some(p) = g.as_ref() {
        // SAFETY: forwarded contract.
        unsafe { p.matmul(backend, w, xs, n, ys, ld, t) };
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.shared.shutting_down.store(true, Ordering::Release);
        lock(&self.shared.slot).shutdown = true;
        self.shared.wake.notify_all();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

static GLOBAL: OnceLock<Mutex<Option<ThreadPool>>> = OnceLock::new();

/// `y = W x` using up to `threads` threads from a process-wide persistent pool (`0` or `1` runs
/// on the caller thread). The pool grows on demand and is reused across calls.
pub fn matvec_parallel(
    backend: &dyn Backend,
    w: &WeightView<'_>,
    x: &[f32],
    y: &mut [f32],
    threads: usize,
) {
    let t = threads.max(1).min(w.rows).max(1);
    if t == 1 {
        assert_eq!(x.len(), w.cols);
        assert_eq!(y.len(), w.rows);
        backend.matvec(w, x, y);
        return;
    }
    let mut g = lock(GLOBAL.get_or_init(|| Mutex::new(None)));
    if g.as_ref().is_none_or(|p| p.workers() < t - 1) {
        *g = Some(ThreadPool::new(t - 1));
    }
    if let Some(p) = g.as_ref() {
        p.matvec(backend, w, x, y, t);
    }
}

/// [`Backend::matvec_many`] with the union of all jobs' rows split over `threads` chunks of the
/// shared pool (one dispatch). Bit-identical to one `matvec` per job.
///
/// # Safety
/// As for `Backend::matvec_many`.
pub unsafe fn matvec_many_parallel(backend: &dyn Backend, jobs: &[crate::MvJob<'_>], threads: usize) {
    let total: usize = jobs.iter().map(|j| j.w.rows).sum();
    let prof = crate::mprof::on();
    let t0 = if prof {
        crate::mprof::JOBS.fetch_add(jobs.len() as u64, Ordering::Relaxed);
        crate::mprof::DISPATCH_N.fetch_add(1, Ordering::Relaxed);
        Some(std::time::Instant::now())
    } else {
        None
    };
    let t = threads.max(1).min(total.div_ceil(TILE_ROWS)).max(1);
    if t == 1 {
        // SAFETY: forwarded contract.
        unsafe { backend.matvec_many(jobs) };
        if let Some(t) = t0 {
            crate::mprof::DISPATCH_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        return;
    }
    let per = total.div_ceil(t).div_ceil(TILE_ROWS) * TILE_ROWS;
    let chunks = total.div_ceil(per);
    run_chunks(chunks, &|ci| {
        let (a, b) = (ci * per, ((ci + 1) * per).min(total));
        let mut base = 0;
        for j in jobs {
            let (s, e) = (base, base + j.w.rows);
            base = e;
            let (lo, hi) = (a.max(s), b.min(e));
            if lo >= hi {
                continue;
            }
            let (r0, r1) = (lo - s, hi - s);
            let rb = j.w.row_bytes();
            let sub = WeightView {
                dtype: j.w.dtype,
                rows: r1 - r0,
                cols: j.w.cols,
                bytes: &j.w.bytes[r0 * rb..r1 * rb],
            };
            // SAFETY: rows [r0, r1) of job j belong to this chunk only (chunks partition the
            // union of rows); the caller guarantees `y` is valid and exclusive.
            let y = unsafe { std::slice::from_raw_parts_mut(j.y.add(r0), r1 - r0) };
            backend.matvec(&sub, j.x, y);
        }
    });
    if let Some(t) = t0 {
        crate::mprof::DISPATCH_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

// Depth of pool jobs running on this thread (a worker inside `ThreadPool::run`, or the caller
// thread while it runs its own chunk). `run_chunks` called at depth > 0 runs its chunks inline:
// the outer call already holds the pool lock and its workers are busy.
thread_local! {
    static IN_JOB: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

struct JobGuard;
impl JobGuard {
    fn enter() -> Self {
        IN_JOB.with(|d| d.set(d.get() + 1));
        JobGuard
    }
}
impl Drop for JobGuard {
    fn drop(&mut self) {
        IN_JOB.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

/// Runs `f(0..chunks)` on the shared pool (chunk 0 on the caller); `chunks <= 1` runs inline.
/// A call made from inside a pool job (e.g. a session-parallel loop calling `attend_par` or
/// `linear_prefill`) cannot take the pool lock the outer call holds; its chunks then run back
/// to back on the calling thread, which keeps the arithmetic unchanged.
pub fn run_chunks(chunks: usize, f: &(dyn Fn(usize) + Sync)) {
    if chunks <= 1 {
        f(0);
        return;
    }
    if IN_JOB.with(|d| d.get() > 0) {
        for ci in 0..chunks {
            f(ci);
        }
        return;
    }
    let mut g = lock(GLOBAL.get_or_init(|| Mutex::new(None)));
    if g.as_ref().is_none_or(|p| p.workers() < chunks - 1) {
        *g = Some(ThreadPool::new(chunks - 1));
    }
    if let Some(p) = g.as_ref() {
        if !crate::mprof::on() {
            p.run(chunks, f);
            return;
        }
        let t0 = std::time::Instant::now();
        let timed = |ci: usize| {
            let tc = std::time::Instant::now();
            f(ci);
            let d = tc.elapsed().as_nanos() as u64;
            crate::mprof::CHUNK_BUSY_NS.fetch_add(d, Ordering::Relaxed);
            if ci < 64 {
                crate::mprof::CHUNK_NS[ci].fetch_add(d, Ordering::Relaxed);
                crate::mprof::CHUNK_N[ci].fetch_add(1, Ordering::Relaxed);
            }
            crate::mprof::flush_thread();
        };
        p.run(chunks, &timed);
        crate::mprof::RUN_CHUNKS.fetch_add(chunks as u64, Ordering::Relaxed);
        let _ = t0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::Scalar;
    use crate::testkit::{all_dtypes, is_float, random_weights, Rng};

    fn identical_for(backend: &dyn Backend, seed: u64) {
        let mut rng = Rng::new(seed);
        for dtype in all_dtypes() {
            for rows in [1usize, 2, 3, 7, 16, 33, 100] {
                let cols = if is_float(dtype) {
                    rng.int(1, 150)
                } else {
                    dtype.block_elems() * rng.int(1, 4)
                };
                let bytes = random_weights(&mut rng, dtype, rows, cols);
                let w = WeightView::new(dtype, rows, cols, &bytes).unwrap();
                let x: Vec<f32> = (0..cols).map(|_| rng.range(-1.0, 1.0)).collect();
                let mut single = vec![0f32; rows];
                backend.matvec(&w, &x, &mut single);
                for threads in [0usize, 1, 2, 3, 4, 8, 64] {
                    let mut par = vec![f32::NAN; rows];
                    matvec_parallel(backend, &w, &x, &mut par, threads);
                    let same = single
                        .iter()
                        .zip(&par)
                        .all(|(a, b)| a.to_bits() == b.to_bits());
                    assert!(
                        same,
                        "{} {dtype:?} rows={rows} threads={threads} differs",
                        backend.name()
                    );
                }
            }
        }
    }

    #[test]
    fn parallel_is_bit_identical_scalar() {
        identical_for(&Scalar, 31);
    }

    #[test]
    fn parallel_is_bit_identical_detected() {
        let be = crate::detect();
        identical_for(be.as_ref(), 32);
    }

    #[test]
    fn empty_rows_ok() {
        let w = WeightView::new(cautreo_tensor::DType::F32, 0, 4, &[]).unwrap();
        matvec_parallel(&Scalar, &w, &[0.0; 4], &mut [], 4);
    }

    #[test]
    fn pool_reuse_and_panic_propagation() {
        let pool = ThreadPool::new(3);
        for _ in 0..200 {
            let hits = AtomicUsize::new(0);
            pool.run(4, &|_| {
                hits.fetch_add(1, Ordering::SeqCst);
            });
            assert_eq!(hits.load(Ordering::SeqCst), 4);
        }
        let r = catch_unwind(AssertUnwindSafe(|| {
            pool.run(4, &|i| assert!(i != 2, "boom"));
        }));
        assert!(r.is_err());
        // the pool survives a panicking job
        let hits = AtomicUsize::new(0);
        pool.run(4, &|_| {
            hits.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(hits.load(Ordering::SeqCst), 4);
    }

    /// On a hybrid CPU the pool must pin itself to the performance cores even when the caller
    /// did not: after a pool exists the process mask is the P-core mask and workers see it.
    #[test]
    fn pool_pins_itself_to_performance_cores() {
        if let Some(m) = pin_to_performance_cores() {
            assert!(m != 0);
            assert_eq!(pinned_mask(), Some(m));
            let pool = ThreadPool::new(3);
            let seen = AtomicUsize::new(0);
            pool.run(4, &|_| {
                seen.fetch_or(process_mask().unwrap_or(0), Ordering::SeqCst);
            });
            assert_eq!(seen.load(Ordering::SeqCst) & !m, 0, "a worker ran outside the P-core mask");
            #[cfg(windows)]
            assert_eq!(process_mask(), Some(m));
        }
    }

    #[cfg(windows)]
    fn process_mask() -> Option<usize> {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn GetProcessAffinityMask(h: *mut std::ffi::c_void, p: *mut usize, s: *mut usize) -> i32;
        }
        unsafe {
            let (mut p, mut s) = (0usize, 0usize);
            if GetProcessAffinityMask(GetCurrentProcess(), &mut p, &mut s) == 0 {
                return None;
            }
            Some(p)
        }
    }

    #[cfg(not(windows))]
    fn process_mask() -> Option<usize> {
        None
    }
}
