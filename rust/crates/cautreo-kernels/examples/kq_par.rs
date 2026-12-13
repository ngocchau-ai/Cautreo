//! cargo run --release --example kq_par : K-quant matmul (n tokens) scaling over threads.
use cautreo_kernels::parallel::matmul_parallel;
use cautreo_tensor::{DType, WeightView};
use std::time::Instant;

fn main() {
    let n: usize = std::env::args().nth(1).and_then(|v| v.parse().ok()).unwrap_or(64);
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let be = cautreo_kernels::detect();
    for (dt, rows, cols) in [(DType::Q4K, 9216, 2560), (DType::Q6K, 2560, 9216)] {
        let mut wb: Vec<u8> = (0..dt.bytes_for(cols).unwrap() * rows).map(|_| next() as u8).collect();
        for blk in wb.chunks_exact_mut(dt.block_bytes()) {
            let off = if dt == DType::Q4K { 0 } else { 208 };
            blk[off..off + 2].copy_from_slice(&0x1400u16.to_le_bytes());
            if dt == DType::Q4K {
                blk[2..4].copy_from_slice(&0x1000u16.to_le_bytes());
            }
        }
        let w = WeightView::new(dt, rows, cols, &wb).unwrap();
        let x: Vec<f32> = (0..cols * n).map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0).collect();
        let mut y = vec![0f32; rows * n];
        for th in [1usize, 2, 4] {
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t = Instant::now();
                // SAFETY: y holds n*rows.
                unsafe { matmul_parallel(be.as_ref(), &w, &x, n, y.as_mut_ptr(), rows, th) };
                best = best.min(t.elapsed().as_secs_f64());
            }
            let gmac = (rows * cols * n) as f64 / best / 1e9;
            println!("{dt:?} {rows}x{cols} n={n} th={th}: {:.2} ms, {gmac:.0} GMAC/s", best * 1e3);
        }
    }
}
