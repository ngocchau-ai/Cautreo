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
        if chunk_rows >= 2 * TILE_ROWS {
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
