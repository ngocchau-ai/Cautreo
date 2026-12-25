//! Microbench + parity check for the QSA indexer score scan (`cautreo_kernels::qsa`).
//!
//! `n_vis = 65536` pooled blocks (256k context: n_vis = (pos+1)/4), 4 heads x 128 f32:
//! 33.5 MB of `pk` read per call (one layer, one token). Prints ms/scan and GB/s for the
//! scalar reference, the exact AVX2 kernel and the FMA reduction kernel, with the bit
//! equality / max|diff| of each against the reference.
//!
//! Run: `cargo run --release -p cautreo-kernels --example qsa_bench [n_vis] [iters]`

use cautreo_kernels::qsa::{scan_exact, scan_fma, scan_scalar, HD, NH};
use std::time::Instant;

fn fill(v: &mut [f32], mut s: u64) {
    for x in v.iter_mut() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = |s: u64| (s >> 11) as f32 / (1u64 << 53) as f32;
        *x = (u(s) - 0.5) + (u(s.rotate_left(29)) - 0.5) + (u(s.rotate_left(47)) - 0.5);
    }
}

fn time<F: FnMut()>(iters: usize, mut f: F) -> f64 {
    // one warm-up, then `iters` timed; returns the best (least noisy) per-iteration time
    f();
    let mut best = f64::INFINITY;
    for _ in 0..iters {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64());
    }
    best
}

fn report(name: &str, secs: f64, bytes: f64) {
    println!(
        "{name:<14} {:>8.2} ms/scan  {:>7.2} GB/s",
        secs * 1e3,
        bytes / secs / 1e9
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n_vis: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(65536);
    let iters: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(30);
    let mut pk = vec![0f32; n_vis * HD];
    let mut q = vec![0f32; NH * HD];
    fill(&mut pk, 0x1234_5678_9abc_def0);
    fill(&mut q, 0x0fed_cba9_8765_4321);
    let sc = 1.0 / (HD as f32).sqrt();
    let bytes = (n_vis * HD * 4) as f64; // pk read once per scan
    println!("n_vis={n_vis} pk={:.1} MB  iters={iters} (best-of)", bytes / 1e6);

    let mut r = vec![(0f32, 0u32); n_vis];
    let mut e = vec![(0f32, 0u32); n_vis];
    let mut f = vec![(0f32, 0u32); n_vis];

    let t_s = time(iters, || scan_scalar(&pk, &q, n_vis, sc, &mut r));
    report("scalar", t_s, bytes);

    let (mut have_x, mut have_f) = (false, false);
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected; buffers sized for n_vis.
            let t_e = time(iters, || unsafe { scan_exact(&pk, &q, n_vis, sc, &mut e) });
            report("avx2_exact", t_e, bytes);
            have_x = true;
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: AVX2+FMA detected; buffers sized for n_vis.
            let t_f = time(iters, || unsafe { scan_fma(&pk, &q, n_vis, sc, &mut f) });
            report("avx2_fma", t_f, bytes);
            have_f = true;
        }
    }

    // Parity vs the reference (computed above into `r`).
    let mut all_bits = true;
    let mut n_diff = 0usize;
    if have_x {
        for j in 0..n_vis {
            if r[j].0.to_bits() != e[j].0.to_bits() || r[j].1 != e[j].1 {
                all_bits = false;
                n_diff += 1;
            }
        }
        println!("exact_vs_scalar: bit_identical={all_bits} diff_entries={n_diff}");
    }
    if have_f {
        let mut m = 0f32;
        let mut nd = 0usize;
        for j in 0..n_vis {
            let d = (r[j].0 - f[j].0).abs();
            if d > 0.0 || r[j].0.to_bits() != f[j].0.to_bits() {
                nd += 1;
            }
            m = m.max(d);
        }
        println!(
            "fma_vs_scalar: max_abs_diff={m:.3e} diff_entries={nd}/{n_vis} bit_identical={}",
            nd == 0
        );
    }
    // index order is the same in all three
    assert!(r.iter().enumerate().all(|(j, x)| x.1 == j as u32));
}
