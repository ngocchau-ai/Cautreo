//! Streaming bandwidth of the expert-shaped IQ1_S matmul: `NL` layers x `NE` experts x 3 matrices
//! (gate/up/down 512x2048) = ~197 MB, so the working set does not fit in L3. Reports wall time and
//! GB/s of weight bytes read for serial and for a per-layer pooled dispatch (distinct outputs,
//! like `moe_ffn_batch`), plus the L3-hot single-matrix reference.
//! cargo run --release -p cautreo-kernels --example iq_stream_bench
use cautreo_kernels::kquant;
use cautreo_tensor::{DType, WeightView};
use std::time::Instant;

fn main() {
    cautreo_kernels::parallel::pin_to_performance_cores();
    let (nl, ne) = (40usize, 8usize);
    let (rows, cols) = (512usize, 2048usize);
    let dt = DType::IQ1S;
    let bb = dt.block_bytes();
    let one = dt.bytes_for(cols).unwrap() * rows; // 204 800 B
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut wb: Vec<u8> = (0..nl * ne * 3 * one).map(|_| next() as u8).collect();
    for blk in wb.chunks_exact_mut(bb) {
        blk[0..2].copy_from_slice(&0x1400u16.to_le_bytes());
    }
    let x: Vec<f32> = (0..cols)
        .map(|i| (((i * 7919) % 1000) as f32 / 500.0 - 1.0) * (1.0 + (i % 13) as f32))
        .collect();
    let mut y = vec![0f32; ne * 3 * rows];
    let yp = y.as_mut_ptr() as usize;
    let total = wb.len() as f64;
    let be = cautreo_kernels::detect();
    let rep = |label: &str, f: &dyn Fn()| {
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t0 = Instant::now();
            f();
            best = best.min(t0.elapsed().as_secs_f64());
        }
        println!(
            "{label:14}: {:7.1} ms  {:.2} GB/s  ({:.1} us per 205 KB matrix, {} matrices)",
            best * 1e3,
            total / 1e9 / best,
            best * 1e6 / (nl * ne * 3) as f64,
            nl * ne * 3
        );
    };
    // serial: every (layer, expert, matrix) once
    rep("serial 1th", &|| {
        for li in 0..nl {
            for e in 0..ne {
                for m in 0..3 {
                    let off = ((li * ne + e) * 3 + m) * one;
                    let w = WeightView::new(dt, rows, cols, &wb[off..off + one]).unwrap();
                    // SAFETY: y holds ne*3*rows floats.
                    let o = unsafe { std::slice::from_raw_parts_mut(yp as *mut f32, rows) };
                    kquant::matvec(&w, &x, o, false);
                }
            }
        }
        std::hint::black_box(unsafe { *(yp as *const f32) });
    });
    // per-layer pooled dispatch: 24 jobs (8 experts x 3 matrices), distinct outputs
    for &th in &[4usize, 8] {
        println!("  threads={th}");
        rep("pool x8 1tok", &|| {
            for li in 0..nl {
                let mut jobs = Vec::with_capacity(ne * 3);
                for e in 0..ne {
                    for m in 0..3 {
                        let off = ((li * ne + e) * 3 + m) * one;
                        let w = WeightView::new(dt, rows, cols, &wb[off..off + one]).unwrap();
                        jobs.push(cautreo_kernels::MvJob { w, x: &x, y: (yp as *mut f32).wrapping_add((e * 3 + m) * rows) });
                    }
                }
                // SAFETY: each job writes its own `rows` slots of `y`. The closure runs while
                // `y` is alive and no other reference to it exists.
                unsafe { cautreo_kernels::parallel::matvec_many_parallel(be.as_ref(), &jobs, th) };
            }
            std::hint::black_box(unsafe { *(yp as *const f32) });
        });
    }
    // raw DRAM read bandwidth reference: sum 197 MB with 1..8 threads (5 reps each)
    for &th in &[1usize, 2, 4, 8] {
        let mut all = Vec::new();
        for _ in 0..5 {
            let t0 = Instant::now();
            let n = wb.len();
            let per = n.div_ceil(th);
            let s: u64 = std::thread::scope(|sc| {
                let mut hs = Vec::new();
                for t in 0..th {
                    let a = t * per;
                    let b = ((t + 1) * per).min(n);
                    if a >= b {
                        continue;
                    }
                    let sl = &wb[a..b];
                    hs.push(sc.spawn(move || sl.iter().fold(0u64, |acc, &v| acc.wrapping_add(v as u64))));
                }
                hs.into_iter().map(|h| h.join().unwrap()).sum()
            });
            std::hint::black_box(s);
            all.push(t0.elapsed().as_secs_f64());
        }
        all.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "{:14}: median {:7.1} ms  {:.2} GB/s  (raw byte-sum read of {:.1} MB, {} threads; best {:.2} GB/s)",
            "raw read",
            all[2] * 1e3,
            total / 1e9 / all[2],
            total / 1e6,
            th,
            total / 1e9 / all[0]
        );
    }
    // L3-hot reference: one matrix repeated 960 times
    let w0 = WeightView::new(dt, rows, cols, &wb[0..one]).unwrap();
    let mut best = f64::MAX;
    for _ in 0..5 {
        let t0 = Instant::now();
        for _ in 0..nl * ne * 3 {
            let o = unsafe { std::slice::from_raw_parts_mut(yp as *mut f32, rows) };
            kquant::matvec(&w0, &x, o, false);
        }
        std::hint::black_box(unsafe { *(yp as *const f32) });
        best = best.min(t0.elapsed().as_secs_f64());
    }
    println!(
        "{:14}: {:7.1} ms  {:.2} GB/s  ({:.1} us per 205 KB matrix, L3-hot)",
        "hot 1th",
        best * 1e3,
        total / 1e9 / best,
        best * 1e6 / (nl * ne * 3) as f64
    );
}
