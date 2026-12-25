//! DRAM-resident pooled matvec: same 960 matrices (512x2048), varying weight dtype.
//! Answers: which dense dtype is fastest *per matrix* from DRAM (not per byte).
//! cargo run --release -p cautreo-kernels --example dense_stream_bench
use cautreo_kernels::kquant;
use cautreo_tensor::{DType, WeightView};
use std::time::Instant;

fn main() {
    cautreo_kernels::parallel::pin_to_performance_cores();
    let (nl, ne) = (40usize, 8usize);
    let (rows, cols) = (512usize, 2048usize);
    let nm = nl * ne * 3;
    let x: Vec<f32> = (0..cols)
        .map(|i| (((i * 7919) % 1000) as f32 / 500.0 - 1.0) * (1.0 + (i % 13) as f32))
        .collect();
    let mut y = vec![0f32; ne * 3 * rows];
    let yp = y.as_mut_ptr() as usize;
    let be = cautreo_kernels::detect();
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };

    for dt in [DType::IQ1S, DType::Q2K, DType::Q4K, DType::Q5K, DType::Q6K, DType::Q4_0, DType::Q8_0] {
        let bb = dt.block_bytes();
        let one = match dt.bytes_for(cols) { Some(v) => v * rows, None => continue };
        let mut wb: Vec<u8> = (0..nm * one).map(|_| next() as u8).collect();
        if dt == DType::IQ1S {
            for blk in wb.chunks_exact_mut(bb) { blk[0..2].copy_from_slice(&0x1400u16.to_le_bytes()); }
        }
        let total = wb.len() as f64;
        let mut best = f64::MAX;
        for _ in 0..4 {
            let t0 = Instant::now();
            for li in 0..nl {
                let mut jobs = Vec::with_capacity(ne * 3);
                for e in 0..ne {
                    for m in 0..3 {
                        let off = ((li * ne + e) * 3 + m) * one;
                        let w = WeightView::new(dt, rows, cols, &wb[off..off + one]).unwrap();
                        jobs.push(cautreo_kernels::MvJob { w, x: &x, y: (yp as *mut f32).wrapping_add((e * 3 + m) * rows) });
                    }
                }
                unsafe { cautreo_kernels::parallel::matvec_many_parallel(be.as_ref(), &jobs, 8) };
            }
            best = best.min(t0.elapsed().as_secs_f64());
            std::hint::black_box(unsafe { *(yp as *const f32) });
        }
        println!("{dt:?} bpw={:5.2} bytes={:6.1}MB  pass={:7.1}ms  {:.2} GB/s  us/matrix={:6.1}",
            total * 8.0 / (nm * rows * cols) as f64, total / 1e6, best * 1e3,
            total / 1e9 / best, best * 1e6 / nm as f64);
    }
}
