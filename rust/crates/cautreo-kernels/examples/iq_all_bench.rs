//! cargo run --release -p cautreo-kernels --example iq_all_bench : per-type m=1 matvec speed + hash.
use cautreo_kernels::kquant;
use cautreo_tensor::{DType, WeightView};
use std::time::Instant;

fn main() {
    let shapes = [
        (DType::IQ3S, 2048usize, 512usize),
        (DType::IQ2XXS, 2048, 512),
        (DType::IQ1M, 2048, 512),
        (DType::IQ2XS, 2048, 512),
        (DType::IQ2XXS, 512, 2048),
        (DType::IQ2XS, 512, 2048),
        (DType::IQ3S, 2048, 2048),
    ];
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
            let off = match dt {
                DType::IQ1M => 48,
                DType::IQ3S => 0,
                _ => 0,
            };
            blk[off..off + 2].copy_from_slice(&0x1400u16.to_le_bytes());
        }
        let w = WeightView::new(dt, rows, cols, &wb).unwrap();
        let x: Vec<f32> = (0..cols)
            .map(|i| (((i * 7919) % 1000) as f32 / 500.0 - 1.0) * (1.0 + (i % 13) as f32))
            .collect();
        let mut y = vec![0f32; rows];
        kquant::matvec(&w, &x, &mut y, false);
        let h: u64 = y.iter().fold(0xcbf29ce484222325u64, |h, v| {
            (h ^ v.to_bits() as u64).wrapping_mul(0x100000001b3)
        });
        let reps = 100usize;
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t0 = Instant::now();
            for _ in 0..reps {
                kquant::matvec(&w, &x, &mut y, false);
            }
            best = best.min(t0.elapsed().as_secs_f64() / reps as f64);
        }
        let mb = wb.len() as f64 / 1e6;
        println!(
            "{dt:?} {rows}x{cols} (m=1): {:.1} us/matvec  {:.2} GB/s  hash {h:016x}",
            best * 1e6,
            mb / best / 1e3
        );
    }
}
