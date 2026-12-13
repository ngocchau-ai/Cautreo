//! cargo run --release --example kq_bench : K-quant matvec/matmul throughput, one thread.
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
    for (dt, rows, cols) in [(DType::Q4K, 9728, 2560), (DType::Q4K, 2560, 9728), (DType::Q6K, 2560, 9728), (DType::Q4K, 1024, 2560)] {
        let mut wb: Vec<u8> = (0..dt.bytes_for(cols).unwrap() * rows).map(|_| next() as u8).collect();
        let bb = dt.block_bytes();
        for blk in wb.chunks_exact_mut(bb) {
            let off = if dt == DType::Q4K { 0 } else { 208 };
            blk[off..off + 2].copy_from_slice(&0x1400u16.to_le_bytes());
            if dt == DType::Q4K {
                blk[2..4].copy_from_slice(&0x1000u16.to_le_bytes());
            }
        }
        // 16 copies (> L3) cycled so the weights stream from DRAM like a real model
        let one = wb.len();
        let big: Vec<u8> = wb.iter().copied().cycle().take(one * 16).collect();
        let w = WeightView::new(dt, rows, cols, &wb).unwrap();
        let x: Vec<f32> = (0..cols * 64).map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0).collect();
        let mut y = vec![0f32; rows * 64];
        let mb = wb.len() as f64 / 1e6;
        let mut best = f64::MAX;
        for _ in 0..3 {
            let t = Instant::now();
            for c in 0..16 {
                let wc = WeightView::new(dt, rows, cols, &big[c * one..(c + 1) * one]).unwrap();
                kquant::matvec(&wc, &x[..cols], &mut y[..rows], false);
            }
            best = best.min(t.elapsed().as_secs_f64() / 16.0);
        }
        let mut bm = f64::MAX;
        for _ in 0..3 {
            let t = Instant::now();
            // SAFETY: y holds 64*rows.
            unsafe { kquant::matmul(&w, &x, 64, y.as_mut_ptr(), rows, false) };
            bm = bm.min(t.elapsed().as_secs_f64());
        }
        println!(
            "{dt:?} {rows}x{cols}: matvec {:.3} ms = {:.1} GB/s ; matmul64 {:.1} ms = {:.2} ms/tok",
            best * 1e3,
            mb / 1e3 / best,
            bm * 1e3,
            bm * 1e3 / 64.0
        );
    }
}
