//! pf3_shapes: exact qwen4 prefill GEMM shapes at n=256/512, 8 threads, min-of-N, GF/s.
//! cargo run --release -p cautreo-kernels --example pf3_shapes
use cautreo_kernels::{kquant, parallel};
use cautreo_tensor::{DType, WeightView};
use std::time::Instant;

fn fill(dt: DType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let bb = dt.block_bytes();
    let mut s = seed;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut wb: Vec<u8> = (0..dt.bytes_for(cols).unwrap() * rows).map(|_| next() as u8).collect();
    for blk in wb.chunks_exact_mut(bb) {
        blk[0..2].copy_from_slice(&0x2C00u16.to_le_bytes());
        if matches!(dt, DType::Q4K | DType::Q5K) {
            blk[2..4].copy_from_slice(&0x3000u16.to_le_bytes());
        }
    }
    wb
}

fn main() {
    let be = cautreo_kernels::detect();
    let cases: Vec<(&str, DType, usize, usize, usize)> = vec![
        // name: rows (out features), cols (in features), n tokens
        ("lin qkvz Q4_K 12288x2048", DType::Q4K, 12288, 2048, 512),
        ("lin out Q4_K 4096x2048", DType::Q4K, 4096, 2048, 512),
        ("attn q Q5_K 8192x2048", DType::Q5K, 8192, 2048, 512),
        ("hc down Q8_0 260x8192", DType::Q8_0, 260, 8192, 512),
        ("hc up Q4_K 8192x256", DType::Q4K, 8192, 256, 512),
        ("shemp gate Q5_K 512x2048", DType::Q5K, 512, 2048, 512),
        ("router F32 256x2048", DType::F32, 256, 2048, 512),
        ("lm_head Q4_K 248320x2048", DType::Q4K, 248320, 2048, 32),
    ];
    for (name, dt, rows, cols, n) in cases {
        let wb = fill(dt, rows, cols, 0x9E37);
        let w = WeightView::new(dt, rows, cols, &wb).unwrap();
        let x: Vec<f32> = (0..cols * n).map(|i| (((i * 7919) % 1000) as f32 / 500.0 - 1.0) * 0.3).collect();
        let mut y = vec![0f32; rows * n];
        let reps = if rows * cols > 100_000_000 { 2 } else { 4 };
        let mut best = f64::MAX;
        let mut times = Vec::new();
        for _ in 0..7 {
            let t = Instant::now();
            for _ in 0..reps {
                // SAFETY: y holds n*rows floats.
                unsafe { parallel::matmul_parallel(be.as_ref(), &w, &x, n, y.as_mut_ptr(), rows, 8) };
            }
            let e = t.elapsed().as_secs_f64() / reps as f64;
            times.push(e);
            best = best.min(e);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let fl = 2.0 * rows as f64 * cols as f64 * n as f64;
        println!(
            "{name:28} n={n:3}  best {:8.2} ms ({:6.1} GF/s)  median {:8.2} ms ({:6.1} GF/s)  flops {:6.0} GF",
            best * 1e3, fl / 1e9 / best, times[3] * 1e3, fl / 1e9 / times[3], fl / 1e9
        );
    }
}
