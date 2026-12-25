//! cargo run --release -p cautreo-kernels --example iq_expert_bench : per-token cost of the
//! expert-shaped IQ matmuls at m = 1..16 (gate 512x2048, down 2048x512). Pins to P-cores like
//! the CLI does, and reports the minimum over many repetitions.
use cautreo_kernels::kquant;
use cautreo_tensor::{DType, WeightView};
use std::time::Instant;

fn main() {
    cautreo_kernels::parallel::pin_to_performance_cores();
    let shapes = [
        (DType::IQ1S, 512usize, 2048usize),
        (DType::IQ1S, 2048, 512),
        (DType::IQ2XXS, 512, 2048),
        (DType::IQ2XXS, 2048, 512),
        (DType::IQ2XS, 512, 2048),
        (DType::IQ2XS, 2048, 512),
        (DType::IQ3S, 512, 2048),
        (DType::IQ1M, 512, 2048),
    ];
    let ms = [1usize, 2, 3, 4, 6, 8, 12, 16];
    for (dt, rows, cols) in shapes {
        let bb = dt.block_bytes();
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut wb: Vec<u8> = (0..dt.bytes_for(cols).unwrap() * rows).map(|_| next() as u8).collect();
        for blk in wb.chunks_exact_mut(bb) {
            let off = if dt == DType::IQ1M { 48 } else { 0 };
            blk[off..off + 2].copy_from_slice(&0x1400u16.to_le_bytes());
        }
        let w = WeightView::new(dt, rows, cols, &wb).unwrap();
        let x: Vec<f32> = (0..cols * 16)
            .map(|i| (((i * 7919) % 1000) as f32 / 500.0 - 1.0) * (1.0 + (i % 13) as f32))
            .collect();
        let mut line = format!("{dt:?} {rows}x{cols}:");
        for &m in &ms {
            let xs = &x[..m * cols];
            let mut y = vec![0f32; rows * m];
            // SAFETY: y holds m*rows floats.
            unsafe { kquant::matmul(&w, xs, m, y.as_mut_ptr(), rows, false) };
            let reps = if m <= 4 { 150 } else { 60 };
            let mut best = f64::MAX;
            for _ in 0..6 {
                let t0 = Instant::now();
                for _ in 0..reps {
                    // SAFETY: as above.
                    unsafe { kquant::matmul(&w, xs, m, y.as_mut_ptr(), rows, false) };
                }
                best = best.min(t0.elapsed().as_secs_f64() / reps as f64);
            }
            line += &format!(" m{m}={:.1}us({:.1}/tok)", best * 1e6, best * 1e6 / m as f64);
        }
        println!("{line}");
    }
}
