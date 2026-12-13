//! cargo run --release --example iq_check : IQ/Q2_K int8 path vs f32 dequant, and timing.
use cautreo_kernels::{dequant_row, kquant};
use cautreo_tensor::{DType, WeightView};
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() > 1 && a[1] == "dump" {
        // dump <IQ1S|IQ2XXS|Q2K|Q4_0> <raw file> <cols> <out f32 file>
        let dt = match a[2].as_str() { "IQ1S" => DType::IQ1S, "IQ2XXS" => DType::IQ2XXS, "Q2K" => DType::Q2K, _ => DType::Q4_0 };
        let raw = std::fs::read(&a[3]).unwrap();
        let cols: usize = a[4].parse().unwrap();
        let rb = dt.bytes_for(cols).unwrap();
        let mut out = Vec::new();
        let mut row = vec![0f32; cols];
        for r in raw.chunks_exact(rb) {
            dequant_row(dt, r, &mut row);
            out.extend(row.iter().flat_map(|v| v.to_le_bytes()));
        }
        std::fs::write(&a[5], out).unwrap();
        return;
    }
    if a.len() > 1 && a[1] == "par" {
        par(a.get(2).map(|v| v.parse().unwrap()).unwrap_or(4));
        return;
    }
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    for (dt, rows, cols) in [(DType::IQ1S, 512, 2048), (DType::IQ1S, 2048, 512), (DType::Q4K, 1024, 2048), (DType::IQ2XXS, 2048, 512), (DType::Q2K, 2048, 4096), (DType::IQ1S, 2048, 4096)] {
        let bb = dt.block_bytes();
        let mut wb: Vec<u8> = (0..dt.bytes_for(cols).unwrap() * rows).map(|_| next() as u8).collect();
        for blk in wb.chunks_exact_mut(bb) {
            let off = if dt == DType::Q2K { 80 } else { 0 };
            blk[off..off + 2].copy_from_slice(&0x1400u16.to_le_bytes());
            if dt == DType::Q2K {
                blk[82..84].copy_from_slice(&0x1000u16.to_le_bytes());
            }
        }
        let w = WeightView::new(dt, rows, cols, &wb).unwrap();
        let x: Vec<f32> = (0..cols * 4).map(|i| (((i * 7919) % 1000) as f32 / 500.0 - 1.0) * (1.0 + (i % 13) as f32)).collect();
        let mut y = vec![0f32; rows];
        kquant::matvec(&w, &x[..cols], &mut y, false);
        let mut row = vec![0f32; cols];
        let (mut emax, mut ymax) = (0f32, 0f32);
        for r in 0..rows {
            dequant_row(dt, &wb[r * w.row_bytes()..(r + 1) * w.row_bytes()], &mut row);
            let rf: f32 = row.iter().zip(&x[..cols]).map(|(a, b)| a * b).sum();
            emax = emax.max((rf - y[r]).abs());
            ymax = ymax.max(rf.abs());
        }
        // batched = per-token
        let mut yb = vec![0f32; rows * 4];
        unsafe { kquant::matmul(&w, &x, 4, yb.as_mut_ptr(), rows, false) };
        let mut y3 = vec![0f32; rows];
        kquant::matvec(&w, &x[3 * cols..], &mut y3, false);
        let same = y3 == yb[3 * rows..];
        let t = Instant::now();
        let it = 50;
        for _ in 0..it {
            kquant::matvec(&w, &x[..cols], &mut y, false);
        }
        let dt_s = t.elapsed().as_secs_f64() / it as f64;
        println!("{dt:?} {rows}x{cols}: max err {emax:.4e} / max |y| {ymax:.3e} (rel {:.2e}); batch==single {same}; {:.1} us, {:.2} GB/s",
            emax / ymax, dt_s * 1e6, wb.len() as f64 / dt_s / 1e9);
    }
}

fn par(th: usize) {
    use cautreo_kernels::{parallel, MvJob};
    let be = cautreo_kernels::detect();
    let dt = DType::IQ1S;
    let cols = 2048;
    let rb = dt.bytes_for(cols).unwrap();
    let shapes = [8192usize, 4096, 32, 32];
    let layers: usize = std::env::var("LAYERS").ok().and_then(|v| v.parse().ok()).unwrap_or(30);
    let mut st = 0x1234_5678u64;
    let mut ws: Vec<Vec<Vec<u8>>> = Vec::new();
    for _ in 0..layers {
        ws.push(shapes.iter().map(|&r| {
            let mut v: Vec<u8> = (0..r * rb).map(|_| { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st as u8 }).collect();
            for b in v.chunks_exact_mut(50) { b[0..2].copy_from_slice(&0x1400u16.to_le_bytes()); }
            v
        }).collect());
    }
    let x: Vec<f32> = (0..cols).map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0).collect();
    let mut ys: Vec<Vec<f32>> = shapes.iter().map(|&r| vec![0f32; r]).collect();
    for rep in 0..3 {
        let t = Instant::now();
        for l in 0..layers {
            for (i, &r) in shapes.iter().enumerate() {
                let w = WeightView::new(dt, r, cols, &ws[l][i]).unwrap();
                parallel::matvec_parallel(be.as_ref(), &w, &x, &mut ys[i], th);
            }
        }
        let sep = t.elapsed().as_secs_f64();
        let t = Instant::now();
        for l in 0..layers {
            let jobs: Vec<MvJob> = shapes.iter().enumerate().map(|(i, &r)| MvJob { w: WeightView::new(dt, r, cols, &ws[l][i]).unwrap(), x: &x, y: ys[i].as_mut_ptr() }).collect();
            unsafe { parallel::matvec_many_parallel(be.as_ref(), &jobs, th) };
        }
        let many = t.elapsed().as_secs_f64();
        let mb = layers as f64 * shapes.iter().sum::<usize>() as f64 * rb as f64 / 1e6;
        println!("rep {rep}: separate {:.2} ms ({:.1} GB/s)  many {:.2} ms ({:.1} GB/s)", sep * 1e3, mb / sep / 1e3, many * 1e3, mb / many / 1e3);
    }
}
