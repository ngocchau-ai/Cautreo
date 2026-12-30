//! Kernels. `scalar` is the reference: every SIMD backend is tested against it.
//! CONTRACT (WS0): the `Backend` trait is shared; WS2 owns the implementations.

use cautreo_tensor::{f16_to_f32, DType, WeightView};

pub mod kquant;
pub mod iq;
#[cfg(target_arch = "x86_64")]
mod iq_avx2;
/// Bit-exact AVX2 replicas of the per-row scalar loops (dot/axpy/exp/sigmoid/silu).
pub mod expk;
pub mod fast;
#[cfg(target_arch = "x86_64")]
mod kquant_avx2;
#[cfg(target_arch = "x86_64")]
pub(crate) mod vnni;
/// Hardware-FMA IQ chain (`CAUTREO_IQ_FMA=1`) and the IQ1_S code-expansion mode
/// (`CAUTREO_IQ1S_SHUF`), from cautreo-iqm2.
#[cfg(target_arch = "x86_64")]
pub use vnni::{iq1s_bench_codes, iq1s_set_mode, iq1s_shuf, iq_fma_set};
mod iq_tables;
#[cfg(target_arch = "x86_64")]
pub mod amx;
pub mod packed;
pub mod parallel;
/// Opt-in MoE-path profiler counters (`CAUTREO_MOE_PROF=1`).
pub mod mprof;
/// QSA indexer score scan (bit-exact AVX2 + FMA reduction variants).
pub mod qsa;
pub mod scalar;

#[cfg(target_arch = "x86_64")]
pub mod avx2;
#[cfg(target_arch = "x86_64")]
pub mod avx512;

#[cfg(test)]
mod testkit;

/// One compute backend. All functions are single-threaded; threading is the caller's job.
pub trait Backend: Send + Sync {
    fn name(&self) -> &'static str;
    /// Threads this backend may use for caller-side parallel loops (`parallel::run_chunks`).
    fn threads(&self) -> usize {
        1
    }
    /// `Some(force_ref)` when this backend's `matmul` on K-quant weights is exactly
    /// `kquant::matmul(.., force_ref)`, so a row-split caller may quantise the activations once
    /// and call `kquant::matmul_q` per part. `None`: no such guarantee.
    fn kquant_mode(&self) -> Option<bool> {
        None
    }
    /// y[r] = dot(W[r, :], x). `x.len() == w.cols`, `y.len() == w.rows`.
    fn matvec(&self, w: &WeightView<'_>, x: &[f32], y: &mut [f32]);
    /// out = x / rms(x) * weight
    fn rmsnorm(&self, x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]);
    /// In-place numerically stable softmax.
    fn softmax(&self, x: &mut [f32]);
    /// gate[i] = silu(gate[i]) * up[i]
    fn silu_mul(&self, gate: &mut [f32], up: &[f32]);
    /// Rotary embedding on one head (NeoX/half-split layout), in place.
    fn rope(&self, head: &mut [f32], pos: usize, theta: f32);
    /// Batched `y_t = W x_t` for `t < n` (A2, prefill): `xs.len() == n * w.cols`; row `r` of
    /// token `t` is written to `ys[t * ld + r]`. Must give exactly the same values as `matvec`
    /// on each token. Default: one `matvec` per token.
    ///
    /// # Safety
    /// `ys` must be valid for writes at every `t * ld + r` (`t < n`, `r < w.rows`) and no
    /// other code may access those elements during the call.
    unsafe fn matmul(&self, w: &WeightView<'_>, xs: &[f32], n: usize, ys: *mut f32, ld: usize) {
        // SAFETY: forwarded caller contract.
        unsafe { matmul_by_matvec(self, w, xs, n, ys, ld) }
    }
    /// Several independent `y_j = W_j x_j` in one call (a threaded backend splits the union of
    /// all rows over its threads, one dispatch). Values equal one `matvec` per job.
    ///
    /// # Safety
    /// Each `jobs[j].y` must be valid for `jobs[j].w.rows` writes, disjoint from every other
    /// job's output and not accessed by other code during the call.
    unsafe fn matvec_many(&self, jobs: &[MvJob<'_>]) {
        for j in jobs {
            // SAFETY: caller contract.
            let y = unsafe { std::slice::from_raw_parts_mut(j.y, j.w.rows) };
            self.matvec(&j.w, j.x, y);
        }
    }
}

/// One job of [`Backend::matvec_many`].
pub struct MvJob<'a> {
    pub w: WeightView<'a>,
    pub x: &'a [f32],
    pub y: *mut f32,
}
// SAFETY: `y` is only written through the `matvec_many` contract (disjoint outputs).
unsafe impl Sync for MvJob<'_> {}

/// `Backend::matmul` as `n` matvecs (the default and the fallback for unhandled dtypes).
///
/// # Safety
/// As for [`Backend::matmul`].
pub unsafe fn matmul_by_matvec<B: Backend + ?Sized>(
    be: &B,
    w: &WeightView<'_>,
    xs: &[f32],
    n: usize,
    ys: *mut f32,
    ld: usize,
) {
    assert_eq!(xs.len(), n * w.cols);
    let mut tmp = vec![0f32; w.rows];
    for t in 0..n {
        be.matvec(w, &xs[t * w.cols..(t + 1) * w.cols], &mut tmp);
        for (r, v) in tmp.iter().enumerate() {
            // SAFETY: caller guarantees ys is writable at t*ld + r.
            unsafe { *ys.add(t * ld + r) = *v };
        }
    }
}

/// A1: Q8_0 weights are multiplied with the activation quantised to int8 blocks of 32 (like
/// llama.cpp's `vec_dot_type`). On by default for every backend, scalar reference included, so
/// all backends compute the same function; `CAUTREO_Q8_INT8=0` restores f32 activations.
pub fn q8_int8() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CAUTREO_Q8_INT8").as_deref() != Ok("0"))
}

/// Reference int8 block quantisation of `x` (len multiple of 32): per block d = f16(amax/127),
/// q = round_half_even(x * (127/amax)). Matches the SIMD quantiser bit for bit.
pub fn quantize_q8_ref(x: &[f32]) -> (Vec<i8>, Vec<f32>) {
    assert!(x.len().is_multiple_of(32));
    let mut q = vec![0i8; x.len()];
    let mut d = vec![0f32; x.len() / 32];
    for (b, blk) in x.chunks_exact(32).enumerate() {
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        d[b] = f16_to_f32(cautreo_tensor::f32_to_f16(amax / 127.0));
        let id = if amax != 0.0 { 127.0 / amax } else { 0.0 };
        for (i, v) in blk.iter().enumerate() {
            q[b * 32 + i] = (v * id).round_ties_even() as i8;
        }
    }
    (q, d)
}

/// Picks this CPU's default backend; the choice depends only on the CPU's features, so the same
/// machine always gives the same text.
///
/// `CAUTREO_BACKEND=scalar|avx2|avx512` forces a backend when the CPU supports it (otherwise the
/// default is used). It covers the dense f32-sum kernels only: the K-quant kernels choose their
/// own instruction set and round the same way in each.
pub fn detect() -> Box<dyn Backend> {
    #[cfg(target_arch = "x86_64")]
    {
        match std::env::var("CAUTREO_BACKEND").as_deref() {
            Ok("scalar") => return Box::new(scalar::Scalar),
            Ok("avx2") => {
                if let Some(b) = avx2::Avx2::new() {
                    return Box::new(b);
                }
            }
            Ok("avx512") => {
                if let Some(b) = avx512::Avx512::new() {
                    return Box::new(b);
                }
            }
            _ => {}
        }
        // AVX2 first, also where AVX-512 exists: the two sum in a different order and so round
        // differently, and picking by a timing at start-up gave a different text from run to run.
        if let Some(b) = avx2::Avx2::new() {
            return Box::new(b);
        }
        if let Some(b) = avx512::Avx512::new() {
            return Box::new(b);
        }
    }
    Box::new(scalar::Scalar)
}

/// Dequantise one row to f32 (reference path, used by tests and the scalar backend).
pub fn dequant_row(dtype: DType, row: &[u8], out: &mut [f32]) {
    match dtype {
        DType::F32 => {
            for (o, c) in out.iter_mut().zip(row.as_chunks::<4>().0) {
                *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        DType::F16 => {
            for (o, c) in out.iter_mut().zip(row.as_chunks::<2>().0) {
                *o = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        DType::BF16 => {
            for (o, c) in out.iter_mut().zip(row.as_chunks::<2>().0) {
                *o = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16);
            }
        }
        DType::Q8_0 => {
            for (blk, o) in row
                .as_chunks::<34>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<32>().0)
            {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for (v, q) in o.iter_mut().zip(&blk[2..]) {
                    *v = d * (*q as i8) as f32;
                }
            }
        }
        DType::QG { bits, group } => {
            let bb = dtype.block_bytes();
            for (blk, o) in row
                .chunks_exact(bb)
                .zip(out.chunks_exact_mut(group as usize))
            {
                let s = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let z = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let codes = &blk[4..];
                let mask = (1u32 << bits) - 1;
                for (i, v) in o.iter_mut().enumerate() {
                    let bit = i * bits as usize;
                    let lo =
                        codes[bit / 8] as u32 | (*codes.get(bit / 8 + 1).unwrap_or(&0) as u32) << 8;
                    let q = (lo >> (bit % 8)) & mask;
                    *v = s * q as f32 + z;
                }
            }
        }
        DType::Q4K => {
            for (blk, o) in row.chunks_exact(144).zip(out.chunks_exact_mut(256)) {
                cautreo_tensor::kquant::dequant_q4k_block(blk, o);
            }
        }
        DType::Q5K => {
            for (blk, o) in row.chunks_exact(176).zip(out.chunks_exact_mut(256)) {
                cautreo_tensor::kquant::dequant_q5k_block(blk, o);
            }
        }
        DType::Q6K => {
            for (blk, o) in row.chunks_exact(210).zip(out.chunks_exact_mut(256)) {
                cautreo_tensor::kquant::dequant_q6k_block(blk, o);
            }
        }
        DType::Q4_0 | DType::Q5_0 | DType::Q2K | DType::IQ1S | DType::IQ2XXS | DType::IQ4NL | DType::Q1_0 => {
            crate::iq::dequant_row(dtype, row, out)
        }
        // IQ types without a fused kernel: ggml's reference dequantiser (also drives `iq::unpack`
        // for the fast int8 kernels)
        DType::IQ1M | DType::IQ2XS | DType::IQ3S | DType::IQ4XS => {
            cautreo_tensor::iq::dequant_row(dtype, row, out)
        }
        // rows of a tile are interleaved: there is no row to dequantise
        DType::EX2 | DType::EX3A | DType::EX3B | DType::EX3C | DType::ET3 | DType::EG8 | DType::EG9 | DType::ED4 | DType::ED5 => panic!("EX layouts have no row access"),
        DType::I8 | DType::Ben(_) => panic!("{dtype:?} has no row access"),
    }
}

/// Max absolute and relative error between two outputs; used by every parity gate.
pub fn max_err(a: &[f32], b: &[f32]) -> (f32, f32) {
    let mut abs = 0f32;
    let mut rel = 0f32;
    for (x, y) in a.iter().zip(b) {
        let d = (x - y).abs();
        abs = abs.max(d);
        rel = rel.max(d / y.abs().max(1e-6));
    }
    (abs, rel)
}

#[cfg(test)]
mod detect_tests {
    use super::*;

    #[test]
    fn detect_picks_a_working_backend_and_is_stable() {
        let a = detect();
        let b = detect();
        assert!(["scalar", "avx2", "avx512"].contains(&a.name()));
        assert_eq!(a.name(), b.name());
        // Never chosen by timing: AVX2 and AVX-512 round differently.
        #[cfg(target_arch = "x86_64")]
        if std::env::var_os("CAUTREO_BACKEND").is_none() && avx2::Avx2::new().is_some() {
            assert_eq!(a.name(), "avx2");
        }
        testkit::check_matvec(a.as_ref(), 41, 20).unwrap();
    }
}
