//! Micro-bench for the 1-bit KV plane kernels: 512 channels x 1024 positions, group 2.
//!
//! Measures (a) the scalar reference path the model used before the SIMD kernels
//! (`dequant_into` + `fk::dot` / `fk::axpy`, forced with `kv1k::set_force_scalar(true)`), and
//! (b) the AVX2 + F16C fused kernels (`simd_dot` / `simd_axpy_multi`), plus `dequant_f16` as
//! used by `KvWin::gather`. Prints µs and GB/s of plane bytes read (576 B/pos = 64 B signs +
//! 256 x 2 B scales, plus the 1024 B f32 dequantised row the scalar path writes and re-reads).
//!
//! Usage: `cargo run --release -p cautreo-models --example kv1_bench [reps]`.

use cautreo_models::attention::{attend_kv1, AttnShape, Kv1};
use cautreo_models::kv1k;
use cautreo_kernels::scalar::Scalar;

const NCH: usize = 512;
const N: usize = 1024;
const HD: usize = 256;
const G: usize = 2;

fn rnd(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

fn main() {
    let reps: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(200);
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut plane = Kv1::new(NCH, G);
    for _ in 0..N {
        let row: Vec<f32> = (0..NCH).map(|_| rnd(&mut seed) * 3.0).collect();
        plane.push(&row);
    }
    let q: Vec<f32> = (0..HD).map(|_| rnd(&mut seed)).collect();
    let out0: Vec<f32> = (0..HD).map(|_| rnd(&mut seed) * 0.1).collect();
    let plane_bytes = plane.bytes();
    println!("plane: {NCH} ch x {N} pos, group {G} = {plane_bytes} B ({:.0} B/pos)", plane_bytes as f64 / N as f64);
    println!("simd available: {}  (CAUTREO_KV1_SCALAR=1 forces the scalar path)", kv1k::avail());

    // ---------------- (a) scalar: dequantise the 256-channel slice, then dot / axpy --------
    // `fk` is crate-private: the scalar reference is the same arithmetic as `attention::fk::dot`
    // (16-lane, 4-accumulator `mul_add`) and `attention::fk::axpy` (`y += w * x`), applied to
    // `dequant_into` output. `attend_kv1` below checks the two paths agree bit for bit.
    let mut row = vec![0f32; HD];
    let mut out = out0.clone();
    let dot_lanes = |a: &[f32], b: &[f32]| -> f32 {
        let mut acc = [[0f32; 16]; 4];
        let mut i = 0;
        while i + 64 <= a.len() {
            for (u, ac) in acc.iter_mut().enumerate() {
                for (l, x) in ac.iter_mut().enumerate() {
                    let j = i + u * 16 + l;
                    *x = a[j].mul_add(b[j], *x);
                }
            }
            i += 64;
        }
        while i + 16 <= a.len() {
            for l in 0..16 {
                acc[0][l] = a[i + l].mul_add(b[i + l], acc[0][l]);
            }
            i += 16;
        }
        let mut s = [0f32; 16];
        for l in 0..16 {
            s[l] = (acc[0][l] + acc[1][l]) + (acc[2][l] + acc[3][l]);
        }
        let mut r: f32 = s.iter().sum();
        for j in i..a.len() {
            r += a[j] * b[j];
        }
        r
    };

    let mut best_s = f64::MAX;
    let mut sink = 0f32;
    for _ in 0..3 {
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            let mut acc = 0f32;
            out.copy_from_slice(&out0);
            for t in 0..N {
                plane.dequant_into(t, 0, &mut row);
                acc += dot_lanes(&q, &row);
                for (o, x) in out.iter_mut().zip(&row) {
                    *o += 0.5f32 * *x;
                }
            }
            sink = acc;
        }
        best_s = best_s.min(t0.elapsed().as_secs_f64());
    }
    let scalar_us = best_s / reps as f64 * 1e6;
    let gb_s = |us: f64| plane_bytes as f64 / (us * 1e-6) / 1e9;

    // ---------------- (b) AVX2 fused dot + axpy_multi --------------------------------------
    if !kv1k::avail() {
        println!("AVX2 path unavailable; scalar only: {scalar_us:.1} us");
        return;
    }
    let w = [0.5f32; 1];
    let mut best_v = f64::MAX;
    let mut out_v = out0.clone();
    for _ in 0..3 {
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            let mut acc = 0f32;
            out_v.copy_from_slice(&out0);
            for t in 0..N {
                acc += plane.simd_dot(t, 0, &q).unwrap();
                assert!(plane.simd_axpy_multi(t, 0, &w, HD, &mut out_v));
            }
            sink = acc;
        }
        best_v = best_v.min(t0.elapsed().as_secs_f64());
    }
    let avx2_us = best_v / reps as f64 * 1e6;

    // ---------------- gather path: plane -> f16 -------------------------------------------
    let mut hbuf = vec![0u16; NCH];
    let t0 = std::time::Instant::now();
    for _ in 0..reps {
        for t in 0..N {
            assert!(plane.simd_dequant_f16(t, &mut hbuf));
        }
    }
    let deq16_us = t0.elapsed().as_secs_f64() / reps as f64 * 1e6;

    // ---------------- full attend_kv1 (window empty), inline path --------------------------
    let shape = AttnShape {
        n_heads: 16,
        n_kv_heads: 2,
        head_dim: HD,
        rope_theta: 10000.0,
        rope_style: cautreo_models::RopeStyle::NeoX,
        scale: None,
    };
    let qq: Vec<f32> = (0..shape.q_dim()).map(|_| rnd(&mut seed)).collect();
    let mut o1 = vec![0f32; shape.q_dim()];
    let mut o2 = vec![0f32; shape.q_dim()];
    let mut best_a = f64::MAX;
    for _ in 0..3 {
        let t0 = std::time::Instant::now();
        for _ in 0..reps.max(1) {
            attend_kv1(&Scalar, &shape, &qq, &plane, &plane, &[], &[], &mut o1, 1);
        }
        best_a = best_a.min(t0.elapsed().as_secs_f64());
    }
    let attend_simd_us = best_a / reps.max(1) as f64 * 1e6;
    let prev = kv1k::set_force_scalar(true);
    let mut best_b = f64::MAX;
    for _ in 0..3 {
        let t0 = std::time::Instant::now();
        for _ in 0..reps.max(1) {
            attend_kv1(&Scalar, &shape, &qq, &plane, &plane, &[], &[], &mut o2, 1);
        }
        best_b = best_b.min(t0.elapsed().as_secs_f64());
    }
    kv1k::set_force_scalar(prev);
    let attend_scalar_us = best_b / reps.max(1) as f64 * 1e6;
    let max_diff = o1.iter().zip(&o2).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let bits_eq = o1.iter().zip(&o2).all(|(a, b)| a.to_bits() == b.to_bits());

    println!("scalar  (dequant + dot + axpy) : {scalar_us:8.1} us   {:6.2} GB/s (plane bytes)", gb_s(scalar_us));
    println!("avx2    (fused dot + axpy)     : {avx2_us:8.1} us   {:6.2} GB/s (plane bytes)", gb_s(avx2_us));
    println!("gather  (avx2 dequant -> f16)  : {deq16_us:8.1} us   {:6.2} GB/s", gb_s(deq16_us));
    println!("attend_kv1 avx2                : {attend_simd_us:8.1} us");
    println!("attend_kv1 scalar              : {attend_scalar_us:8.1} us");
    println!("speedup dot+axpy: {:.2}x   attend: {:.2}x", scalar_us / avx2_us, attend_scalar_us / attend_simd_us);
    println!("attend_kv1 max |diff| avx2 vs scalar: {max_diff:e}  bit-identical: {bits_eq}");
    println!("sink {sink}");
}
