use cautreo_models::layers::{linear_prefill, LinearParams, LinearShape, LinearState};
fn main() {
    let sh = LinearShape { v_tiled: true, n_k_heads: 16, n_v_heads: 32, d_k: 128, d_v: 128, conv_kernel: 4 };
    let (cd, vd, nv) = (sh.conv_dim(), sh.value_dim(), sh.n_v_heads);
    let th: usize = std::env::args().nth(1).map(|s| s.parse().unwrap()).unwrap_or(4);
    let mut r = 1u64;
    let mut rnd = || { r = r.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((r >> 40) as f32 / (1u64 << 24) as f32) - 0.5 };
    let p = LinearParams { conv: (0..cd * 4).map(|_| rnd()).collect(), ssm_a: (0..nv).map(|_| -0.5).collect(), dt_bias: vec![0.1; nv], norm: vec![1.0; 128], sigmoid_gate: false };
    let total = 576;
    let qkv: Vec<f32> = (0..total * cd).map(|_| rnd()).collect();
    let z: Vec<f32> = (0..total * vd).map(|_| rnd()).collect();
    let a: Vec<f32> = (0..total * nv).map(|_| rnd()).collect();
    let b: Vec<f32> = (0..total * nv).map(|_| rnd()).collect();
    let mut out = vec![0f32; total * vd];
    for &bs in &[32usize, 64, 128, 64, 128, 192, 288] {
        let mut st = LinearState::new(&sh);
        let t0 = std::time::Instant::now();
        let mut s = 0;
        while s < total {
            let n = bs.min(total - s);
            linear_prefill(&sh, &p, 1e-6, &mut st, n, &qkv[s * cd..], &z[s * vd..], &a[s * nv..], &b[s * nv..], &mut out[s * vd..], th);
            s += n;
        }
        println!("batch {bs:4}: {:.2} ms per 576 tokens (one layer)", t0.elapsed().as_secs_f64() * 1e3);
    }
}
