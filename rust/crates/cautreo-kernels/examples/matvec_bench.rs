//! Weight-streaming matvec benchmark:
//! `cargo run --release -p cautreo-kernels --example matvec_bench -- [threads...]`.
//! Prints GB/s of weight bytes per dtype with the backend picked by `detect()`
//! (`CAUTREO_BACKEND` honoured). Best of 15 x 10 calls, 4096 x 4096.
use cautreo_kernels::{detect, parallel::matvec_parallel};
use cautreo_tensor::{f32_to_f16, DType, WeightView};
use std::time::Instant;

fn main() {
    let threads: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    let threads = if threads.is_empty() {
        vec![1, 12]
    } else {
        threads
    };
    let be = detect();
    println!("backend={}", be.name());
    let (rows, cols) = (4096usize, 4096usize);
    let mut seed = 0x1234_5678_9ABC_DEF1u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let x: Vec<f32> = (0..cols).map(|i| (i % 17) as f32 * 0.1 - 0.8).collect();
    let one = f32_to_f16(0.05).to_le_bytes();
    for (name, dt) in [
        ("F16", DType::F16),
        ("Q8_0", DType::Q8_0),
        ("QG4", DType::QG { bits: 4, group: 32 }),
        ("QG3", DType::QG { bits: 3, group: 32 }),
        ("QG2", DType::QG { bits: 2, group: 32 }),
    ] {
        let n = dt.bytes_for(cols).unwrap() * rows;
        let mut bytes = vec![0u8; n];
        if dt == DType::F16 {
            for c in bytes.as_chunks_mut::<2>().0 {
                let v = ((next() >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
                c.copy_from_slice(&f32_to_f16(v).to_le_bytes());
            }
        } else {
            for blk in bytes.chunks_exact_mut(dt.block_bytes()) {
                for b in blk.iter_mut() {
                    *b = next() as u8;
                }
                blk[..2].copy_from_slice(&one);
                if matches!(dt, DType::QG { .. }) {
                    blk[2..4].copy_from_slice(&one);
                }
            }
        }
        let w = WeightView::new(dt, rows, cols, &bytes).unwrap();
        let mut y = vec![0f32; rows];
        let mut line = format!("{name:5}");
        for &t in &threads {
            let mut best = f64::MAX;
            for _ in 0..15 {
                let s = Instant::now();
                for _ in 0..10 {
                    matvec_parallel(be.as_ref(), &w, &x, &mut y, t);
                }
                best = best.min(s.elapsed().as_secs_f64() / 10.0);
            }
            line += &format!("  {t}t {:6.1} GB/s", n as f64 / best / 1e9);
        }
        println!("{line}  (y0={:.3})", y[0]);
    }
}
