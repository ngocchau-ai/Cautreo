//! cargo run --release -p cautreo-kernels --example iq_multi_bench : batched (m = 8) IQ speeds.
use cautreo_kernels::kquant;
use cautreo_tensor::{DType, WeightView};
use std::time::Instant;

fn hash(y: &[f32]) -> u64 {
    y.iter().fold(0xcbf29ce484222325u64, |h, v| {
        (h ^ v.to_bits() as u64).wrapping_mul(0x100000001b3)
    })
}

fn main() {
    let shapes = [
        (DType::IQ2XXS, 2048usize, 512usize),
        (DType::IQ2XXS, 512, 2048),
        (DType::IQ2XS, 2048, 512),
        (DType::IQ1M, 2048, 512),
        (DType::IQ3S, 2048, 512),
        (DType::IQ3S, 2048, 2048),
    ];
    let m = 8usize;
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
        let x: Vec<f32> = (0..cols * m)
            .map(|i| (((i * 7919) % 1000) as f32 / 500.0 - 1.0) * (1.0 + (i % 13) as f32))
            .collect();
        let mut y = vec![0f32; rows * m];
        let mut y1 = vec![0f32; rows * m];
        // SAFETY: y holds m*rows floats.
        unsafe { kquant::matmul(&w, &x, m, y.as_mut_ptr(), rows, false) };
        // per-token reference to check equality with m=1 paths
        for t in 0..m {
            kquant::matvec(&w, &x[t * cols..(t + 1) * cols], &mut y1[t * rows..(t + 1) * rows], false);
        }
        let same = y == y1;
        let reps = 40usize;
        let mut best = f64::MAX;
        for _ in 0..4 {
            let t0 = Instant::now();
            for _ in 0..reps {
                // SAFETY: as above.
                unsafe { kquant::matmul(&w, &x, m, y.as_mut_ptr(), rows, false) };
            }
            best = best.min(t0.elapsed().as_secs_f64() / reps as f64);
        }
        let mb = wb.len() as f64 / 1e6;
        println!(
            "{dt:?} {rows}x{cols} m={m}: {:.1} us  {:.2} GB/s  {:.1} us/token  batch==single {}  hash {:016x}",
            best * 1e6,
            mb / best / 1e3,
            best * 1e6 / m as f64,
            same,
            hash(&y)
        );
    }
}
