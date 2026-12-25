//! Pool barrier microbenchmark: `matvec_parallel` called back to back on a 2048x8192 Q8_0
//! matrix, 200 calls after warm-up. Reports µs per call plus the pool counters (runs, worker
//! parks, caller parks) so the SPIN budget can be compared (`CAUTREO_SPIN=<n>`).
//!
//! `cargo run --release -p cautreo-kernels --example pool_bench -- [threads...] [--calls N]`
use cautreo_kernels::parallel::{matvec_parallel, pool_stats, reset_pool_stats, spin_limit};
use cautreo_kernels::detect;
use cautreo_tensor::{f32_to_f16, DType, WeightView};
use std::time::Instant;

/// Pure barrier latency: `run_chunks` with an empty closure measures the wake-up/join cost
/// without any kernel work. One call per sample, 1000 samples, reported as a median/mean µs.
fn barrier_bench(threads: &[usize]) {
    let threads = if threads.is_empty() { vec![4, 8] } else { threads.to_vec() };
    for &t in &threads {
        // warm-up
        for _ in 0..50 {
            cautreo_kernels::parallel::run_chunks(t, &|_| {});
        }
        let mut samples: Vec<f64> = Vec::with_capacity(1000);
        for _ in 0..1000 {
            let s = Instant::now();
            cautreo_kernels::parallel::run_chunks(t, &|_| {});
            samples.push(s.elapsed().as_secs_f64() * 1e6);
        }
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = samples[samples.len() / 2];
        let p10 = samples[samples.len() / 10];
        let p90 = samples[samples.len() * 9 / 10];
        let mean = samples.iter().sum::<f64>() / samples.len() as f64;
        let st = pool_stats();
        let runs = st.runs as f64;
        println!(
            "{{\"barrier\":true,\"threads\":{t},\"median_us\":{med:.3},\"p10_us\":{p10:.3},\"p90_us\":{p90:.3},\"mean_us\":{mean:.3},\"run_us_avg\":{:.3},\"parks\":{},\"caller_parks\":{},\"spin\":{}}}",
            st.run_ns as f64 / runs.max(1.0) / 1000.0,
            st.parks,
            st.caller_parks,
            spin_limit()
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut threads: Vec<usize> = Vec::new();
    let mut calls = 200usize;
    let mut barrier_only = false;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--calls" {
            calls = args.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or(200);
            i += 2;
            continue;
        }
        if args[i] == "--barrier" {
            barrier_only = true;
            i += 1;
            continue;
        }
        if let Ok(t) = args[i].parse::<usize>() {
            threads.push(t);
        }
        i += 1;
    }
    if barrier_only {
        barrier_bench(&threads);
        return;
    }
    if threads.is_empty() {
        threads = vec![4, 8];
    }
    let be = detect();
    let (rows, cols) = (2048usize, 8192usize);
    let dt = DType::Q8_0;
    let n = dt.bytes_for(cols).unwrap() * rows;
    let mut seed = 0x1234_5678_9ABC_DEF1u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let x: Vec<f32> = (0..cols).map(|i| (i % 17) as f32 * 0.1 - 0.8).collect();
    let one = f32_to_f16(0.05).to_le_bytes();
    let mut bytes = vec![0u8; n];
    for blk in bytes.chunks_exact_mut(dt.block_bytes()) {
        for b in blk.iter_mut() {
            *b = next() as u8;
        }
        blk[..2].copy_from_slice(&one);
    }
    let w = WeightView::new(dt, rows, cols, &bytes).unwrap();
    let mut y = vec![0f32; rows];
    println!(
        "{{\"backend\":\"{}\",\"rows\":{rows},\"cols\":{cols},\"dtype\":\"Q8_0\",\"calls\":{calls},\"spin\":{}}}",
        be.name(),
        spin_limit()
    );
    for &t in &threads {
        // warm-up: builds the pool and touches all workers
        for _ in 0..10 {
            matvec_parallel(be.as_ref(), &w, &x, &mut y, t);
        }
        reset_pool_stats();
        let s = Instant::now();
        for _ in 0..calls {
            matvec_parallel(be.as_ref(), &w, &x, &mut y, t);
        }
        let el = s.elapsed().as_secs_f64();
        let st = pool_stats();
        let us_per_call = el * 1e6 / calls as f64;
        let run_us = st.run_ns as f64 / st.runs.max(1) as f64 / 1000.0;
        let gbs = (n as f64 * calls as f64) / el / 1e9;
        println!(
            "{{\"threads\":{t},\"us_per_call\":{us_per_call:.3},\"gb_s\":{gbs:.2},\"runs\":{},\"run_us_avg\":{run_us:.3},\"parks\":{},\"caller_parks\":{},\"parks_per_call\":{:.3},\"y0\":{:.4}}}",
            st.runs, st.parks, st.caller_parks, st.parks as f64 / calls as f64, y[0]
        );
    }
}
