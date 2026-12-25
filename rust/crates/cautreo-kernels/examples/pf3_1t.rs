//! pf3_1t: single-thread Q4_K/Q5_K GEMM ns/token/tile, min of many reps (noise-resistant).
//! cargo run --release -p cautreo-kernels --example pf3_1t
use cautreo_kernels::kquant;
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
    for (name, dt, rows, cols) in [
        ("Q4_K 4096x2048", DType::Q4K, 4096usize, 2048usize),
        ("Q5_K 2048x2048", DType::Q5K, 2048, 2048),
        ("Q4_K 256x8192", DType::Q4K, 256, 8192),
    ] {
        let wb = fill(dt, rows, cols, 0x9E37);
        let w = WeightView::new(dt, rows, cols, &wb).unwrap();
        let tiles = rows as f64 / 8.0;
        for m in [4usize, 8, 16, 32] {
            let x: Vec<f32> = (0..cols * m).map(|i| (((i * 7919) % 1000) as f32 / 500.0 - 1.0) * 0.3).collect();
            let mut y = vec![0f32; rows * m];
            let mut best = f64::MAX;
            for _ in 0..60 {
                let t = Instant::now();
                // SAFETY: y holds m*rows floats.
                unsafe { kquant::matmul(&w, &x, m, y.as_mut_ptr(), rows, false) };
                best = best.min(t.elapsed().as_secs_f64());
            }
            let fl = 2.0 * rows as f64 * cols as f64 * m as f64;
            println!(
                "{name:16} m={m:2}: best {:7.2} ms  {:5.1} ns/tok/tile  {:5.0} GF/s",
                best * 1e3,
                best * 1e9 / (tiles * m as f64),
                fl / 1e9 / best
            );
        }
    }
}
