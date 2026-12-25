//! cargo run --release -p cautreo-kernels --example iq1s_bench : IQ1_S one-token dot speed.
//!
//! Times `kquant::matvec` (the m = 1 path used by MoE experts) on an IQ1_S weight of 512 rows x
//! 2048 cols (256 blocks per row, 5.12 MB). Run with `CAUTREO_IQ1S_FAST=0` for the AVX-VNNI
//! baseline kernel and default (`1`) for the fast one-token kernel; values must be identical.
use cautreo_kernels::kquant;
use cautreo_tensor::{DType, WeightView};
use std::time::Instant;

fn main() {
    let (rows, cols) = (512usize, 2048usize);
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let bb = DType::IQ1S.block_bytes();
    let mut wb: Vec<u8> = (0..DType::IQ1S.bytes_for(cols).unwrap() * rows)
        .map(|_| next() as u8)
        .collect();
    for blk in wb.chunks_exact_mut(bb) {
        // finite f16 scale, as in iq_check / vnni_bench
        blk[0..2].copy_from_slice(&0x1400u16.to_le_bytes());
    }
    let w = WeightView::new(DType::IQ1S, rows, cols, &wb).unwrap();
    let x: Vec<f32> = (0..cols)
        .map(|i| (((i * 7919) % 1000) as f32 / 500.0 - 1.0) * (1.0 + (i % 13) as f32))
        .collect();
    let mut y = vec![0f32; rows];
    kquant::matvec(&w, &x, &mut y, false);
    let h: u64 = y.iter().fold(0xcbf29ce484222325u64, |h, v| {
        (h ^ v.to_bits() as u64).wrapping_mul(0x100000001b3)
    });
    let reps = 200usize;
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
        "IQ1_S {rows}x{cols} (m=1): {:.1} us/matvec  {:.2} GB/s  hash {h:016x}",
        best * 1e6,
        mb / best / 1e3
    );
}
