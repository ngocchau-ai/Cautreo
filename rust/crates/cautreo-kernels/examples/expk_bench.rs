//! Native IQ expert kernels against the EX layouts (`expk`), streaming from RAM: `MB` megabytes of
//! random native weights per dtype as 512x2048 matrices, read once per pass.
//! cargo run --release -p cautreo-kernels --example expk_bench -- [threads] [MB]
use cautreo_kernels::{expk, kquant, parallel};
use cautreo_tensor::{DType, WeightView};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

fn main() {
    let a: Vec<usize> = std::env::args().skip(1).filter_map(|v| v.parse().ok()).collect();
    let (th, mb) = (a.first().copied().unwrap_or(4), a.get(1).copied().unwrap_or(400));
    let (rows, cols) = (512usize, 2048usize);
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    println!("dtype    tok |  native us/mat   GB/s |      ex us/mat   GB/s | speedup   ({th} threads, {mb} MB)");
    for dt in [DType::IQ1S, DType::IQ1M, DType::IQ2XXS, DType::IQ2XS, DType::Q4K, DType::Q5K] {
        let one = dt.bytes_for(cols).unwrap() * rows;
        let nm = mb * 1_000_000 / one;
        let mut w: Vec<u8> = Vec::with_capacity(nm * one + 8);
        while w.len() < nm * one {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            w.extend_from_slice(&s.to_le_bytes());
        }
        w.truncate(nm * one);
        for blk in w.chunks_exact_mut(dt.block_bytes()) {
            if dt == DType::IQ1M {
                for (i, n) in [5u8, 5, 5, 1].iter().enumerate() {
                    blk[49 + 2 * i] = (blk[49 + 2 * i] & 0x0f) | n << 4;
                }
            } else {
                blk[..2].copy_from_slice(&0x1555u16.to_le_bytes());
                if matches!(dt, DType::Q4K | DType::Q5K) {
                    blk[2..4].copy_from_slice(&0x1655u16.to_le_bytes());
                }
            }
        }
        for pk in [expk::Pack::FAST, expk::Pack::SMALL] {
        let et = pk.target(dt).unwrap();
        if pk == expk::Pack::SMALL && et == expk::Pack::FAST.target(dt).unwrap() {
            continue;
        }
        let eone = et.bytes_for(cols).unwrap() * rows;
        let mut e = vec![0u8; nm * eone];
        for m in 0..nm {
            expk::repack(&WeightView::new(dt, rows, cols, &w[m * one..(m + 1) * one]).unwrap(), et, &mut e[m * eone..(m + 1) * eone]).unwrap();
        }
        for n in [1usize, 2, 4, 32] {
            let xs: Vec<f32> = (0..n * cols).map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0).collect();
            let mut xq = kquant::XQ8K::default();
            xq.quantize(&xs, n);
            let mut run = |dt: DType, buf: &[u8], one: usize| {
                let mut best = f64::MAX;
                for _ in 0..4 {
                    let next = AtomicUsize::new(0);
                    let t0 = Instant::now();
                    parallel::run_chunks(th, &|_| {
                        let mut y = vec![0f32; n * rows];
                        loop {
                            let m = next.fetch_add(1, Ordering::Relaxed);
                            if m >= nm {
                                break;
                            }
                            let v = WeightView::new(dt, rows, cols, &buf[m * one..(m + 1) * one]).unwrap();
                            // SAFETY: y holds n * rows floats.
                            unsafe { kquant::matmul_q(&v, &xq, n, y.as_mut_ptr(), rows, false) };
                            std::hint::black_box(&y);
                        }
                    });
                    best = best.min(t0.elapsed().as_secs_f64());
                }
                (best * 1e6 / nm as f64, (nm * one) as f64 / 1e9 / best)
            };
            let (a, ag) = run(dt, &w, one);
            let (b, bg) = run(et, &e, eone);
            println!("{:8} {n:3} | {a:13.1} {ag:7.2} | {b:14.1} {bg:7.2} | {:.2}x", format!("{et:?}"), a / b);
        }
        }
    }
}
