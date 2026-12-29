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
const SPIN: u32 = 20_000;

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
fn big_cores() -> &'static [usize] {
    static CORES: OnceLock<Vec<usize>> = OnceLock::new();
    CORES.get_or_init(|| {
        if std::env::var("CAUTREO_PIN_BIG").as_deref() == Ok("0") {
            return Vec::new();
        }
        let mut list = Vec::new();
        for cpu in 0..32usize {
            let max_p = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq");
            if let Ok(s) = std::fs::read_to_string(&max_p) {
                if let Ok(freq) = s.trim().parse::<u64>() {
                    list.push((freq, cpu));
                }
            }
        }
        if list.len() < 2 {
            return Vec::new();
        }
        let f_min = list.iter().map(|&(f, _)| f).min().unwrap_or(0);
        let f_max = list.iter().map(|&(f, _)| f).max().unwrap_or(0);
        if f_min == f_max {
            return Vec::new();
        }
        // Descending by max frequency so slot 0 gets the Prime core (e.g. cpu7 on SD855),
        // slots 1..3 get Gold cores (cpu4..6), and remaining slots get Silver cores.
        list.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        list.into_iter().map(|(_, cpu)| cpu).collect()
    })
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
fn pin_thread(slot_idx: usize) {
    extern "C" {
        fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const usize) -> i32;
    }
    let cores = big_cores();
    let Some(&cpu) = cores.get(slot_idx) else {
        return;
    };
    let bits = usize::BITS as usize;
    let word = cpu / bits;
    let mut mask = [0usize; 16]; // 128 bytes on 64-bit Linux (1024 CPUs)
    if word >= mask.len() {
        return;
    }
    mask[word] = 1usize << (cpu % bits);
    // SAFETY: valid stack buffer with exact byte size for sched_setaffinity.
    unsafe {
        let _ = sched_setaffinity(0, std::mem::size_of_val(&mask), mask.as_ptr());
    }
}

#[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
#[inline]
fn pin_thread(_slot_idx: usize) {}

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
}

/// A persistent pool of `workers` threads plus the calling thread.
pub struct ThreadPool {
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
}

fn worker(sh: Arc<Shared>, idx: usize) {
    pin_thread(idx);
    let mut seen = 0u64;
    loop {
        let mut spins = 0;
        while sh.epoch.load(Ordering::Acquire) == seen && spins < SPIN {
            std::hint::spin_loop();
            spins += 1;
        }
        let (job, n) = {
            let mut g = lock(&sh.slot);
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
        thread_local! {
            static PINNED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }
        PINNED.with(|p| {
            if !p.get() {
                pin_thread(0);
                p.set(true);
            }
        });
        assert!(
            nchunks <= self.handles.len() + 1,
            "more chunks than threads"
        );
        if nchunks <= 1 {
            f(0);
            return;
        }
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
        let own = catch_unwind(AssertUnwindSafe(|| f(0)));
        let mut spins = 0;
        while sh.remaining.load(Ordering::Acquire) != 0 && spins < SPIN {
            std::hint::spin_loop();
            spins += 1;
        }
        if sh.remaining.load(Ordering::Acquire) != 0 {
            let mut g = lock(&sh.done_lock);
            while sh.remaining.load(Ordering::Acquire) != 0 {
                g = sh.done.wait(g).unwrap_or_else(|e| e.into_inner());
            }
        }
        lock(&sh.slot).job = None;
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
    let t = threads.max(1).min(total.div_ceil(TILE_ROWS)).max(1);
    if t == 1 {
        // SAFETY: forwarded contract.
        unsafe { backend.matvec_many(jobs) };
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
}

/// Runs `f(0..chunks)` on the shared pool (chunk 0 on the caller); `chunks <= 1` runs inline.
pub fn run_chunks(chunks: usize, f: &(dyn Fn(usize) + Sync)) {
    if chunks <= 1 {
        f(0);
        return;
    }
    let mut g = lock(GLOBAL.get_or_init(|| Mutex::new(None)));
    if g.as_ref().is_none_or(|p| p.workers() < chunks - 1) {
        *g = Some(ThreadPool::new(chunks - 1));
    }
    if let Some(p) = g.as_ref() {
        p.run(chunks, f);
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
}
