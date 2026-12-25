//! Cost of one `run_chunks` dispatch (empty work) vs a real decode-layer dispatch, so the
//! per-layer cost of the two-phase (gate/up then down) dispatch can be read in µs.
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

fn main() {
    let th = 8usize;
    let hits = AtomicUsize::new(0);
    // warm the pool thoroughly
    for _ in 0..200 {
        cautreo_kernels::parallel::run_chunks(th, &|_| {});
    }
    for n in [2000usize, 20000] {
        let t0 = Instant::now();
        for _ in 0..n {
            cautreo_kernels::parallel::run_chunks(th, &|_| {});
        }
        println!("empty  run_chunks(th={th}) n={n}: {:.2} us/dispatch", t0.elapsed().as_secs_f64() * 1e6 / n as f64);
        let t0 = Instant::now();
        for _ in 0..n {
            cautreo_kernels::parallel::run_chunks(th, &|_| {
                hits.fetch_add(1, Ordering::Relaxed);
            });
        }
        println!("atomic run_chunks(th={th}) n={n}: {:.2} us/dispatch", t0.elapsed().as_secs_f64() * 1e6 / n as f64);
    }
    println!("hits={}", hits.load(Ordering::Relaxed));
}
