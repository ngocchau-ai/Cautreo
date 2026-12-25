// Compare expert-matvec kernels via the real Backend (same path the model uses).
use cautreo_kernels::detect;
use cautreo_tensor::{DType, WeightView};
use std::time::Instant;

fn bench(be: &dyn cautreo_kernels::Backend, dt: DType, rows: usize, cols: usize, ms: &[usize]) {
    let bb = dt.block_bytes();
    let be_ = dt.block_elems();
    let nb = (cols / be_) * rows * bb;
    let mut wb: Vec<u8> = (0..nb).map(|i| (i as u8).wrapping_mul(37).wrapping_add(11)).collect();
    if matches!(dt, DType::QG { .. }) {
        for blk in wb.chunks_exact_mut(bb) {
            for b in &mut blk[..4] { *b = 0; }
        }
    }
    let w = match WeightView::new(dt, rows, cols, &wb) {
        Ok(w) => w,
        Err(e) => { println!("{dt:?} {rows}x{cols}: {e}"); return; }
    };
    let x: Vec<f32> = (0..cols * 16).map(|i| (((i * 7919) % 1000) as f32 / 500.0 - 1.0)).collect();
    let mut line = format!("{dt:?} {rows}x{cols}:");
    for &m in ms {
        let mut y = vec![0f32; rows * m];
        let mut xs = vec![0f32; m * cols];
        xs.copy_from_slice(&x[..m * cols]);
        unsafe { be.matmul(&w, &xs, m, y.as_mut_ptr(), rows) };
        let reps = if m <= 4 { 100 } else { 50 };
        let mut best = f64::MAX;
        for _ in 0..4 {
            let t0 = Instant::now();
            for _ in 0..reps { unsafe { be.matmul(&w, &xs, m, y.as_mut_ptr(), rows) } }
            best = best.min(t0.elapsed().as_secs_f64() / reps as f64);
        }
        let gbs = nb as f64 / best / 1e9;
        line += &format!(" m{m}={:.1}us({:.1}/tok,{:.2}GB/s)", best * 1e6, best * 1e6 / m as f64, gbs);
    }
    println!("{line}");
}

fn main() {
    let be = detect();
    println!("backend {}", be.name());
    for &(r, c) in &[(512usize, 2048usize), (2048, 512)] {
        bench(be.as_ref(), DType::IQ1S, r, c, &[1, 2, 4, 8]);
        bench(be.as_ref(), DType::QG { bits: 2, group: 128 }, r, c, &[1, 2, 4, 8]);
        bench(be.as_ref(), DType::QG { bits: 3, group: 128 }, r, c, &[1, 2, 4, 8]);
        bench(be.as_ref(), DType::QG { bits: 4, group: 64 }, r, c, &[1, 2, 4, 8]);
        bench(be.as_ref(), DType::Q4K, r, c, &[1, 2, 4, 8]);
        bench(be.as_ref(), DType::Q8_0, r, c, &[1, 2, 4, 8]);
        println!();
    }
}
