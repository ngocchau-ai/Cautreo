//! cargo run --release -p cautreo-kernels --example vnni_bench : A/B AVX2 vs AVX-VNNI kernels.
use cautreo_kernels::kquant;
use cautreo_tensor::{DType, WeightView};
use std::time::Instant;

fn main() {
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let shapes = [
        (DType::IQ1S, 512usize, 2048usize),
        (DType::IQ1S, 2048, 512),
        (DType::IQ1M, 512, 2048),
        (DType::IQ2XXS, 512, 2048),
        (DType::IQ2XS, 2048, 512),
        (DType::Q4K, 512, 2048),
        (DType::Q5K, 512, 2048),
        (DType::Q6K, 512, 2048),
        (DType::Q4K, 2560, 2048),
    ];
    let nts = [1usize, 2, 4, 8];
    for (dt, rows, cols) in shapes {
        let bb = dt.block_bytes();
        let mut wb: Vec<u8> = (0..dt.bytes_for(cols).unwrap() * rows).map(|_| next() as u8).collect();
        for blk in wb.chunks_exact_mut(bb) {
            // keep the f16 scales finite (same trick as kq_bench / iq_check)
            let off = match dt {
                DType::Q6K => 208,
                DType::Q4K | DType::Q5K => 0,
                DType::IQ1M => 48,
                _ => 0,
            };
            blk[off..off + 2].copy_from_slice(&0x1400u16.to_le_bytes());
            if matches!(dt, DType::Q4K | DType::Q5K) {
                blk[2..4].copy_from_slice(&0x1000u16.to_le_bytes());
            }
        }
        let w = WeightView::new(dt, rows, cols, &wb).unwrap();
        let x: Vec<f32> = (0..cols * 8).map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0).collect();
        let mut y = vec![0f32; rows * 8];
        let mb = wb.len() as f64 / 1e6;
        let mut line = format!("{dt:?} {rows}x{cols}:");
        for nt in nts {
            let reps = if nt == 1 { 200 } else { 40 };
            let mut best = f64::MAX;
            for _ in 0..3 {
                let t0 = Instant::now();
                for _ in 0..reps {
                    if nt == 1 {
                        kquant::matvec(&w, &x[..cols], &mut y[..rows], false);
                    } else {
                        // SAFETY: y holds nt*rows floats.
                        unsafe { kquant::matmul(&w, &x[..nt * cols], nt, y.as_mut_ptr(), rows, false) };
                    }
                }
                best = best.min(t0.elapsed().as_secs_f64() / reps as f64);
            }
            let gbs = mb / best / 1e3;
            line.push_str(&format!("  n={nt}: {:.1}us {:.2}GB/s", best * 1e6, gbs));
        }
        println!("{line}");
    }
}
