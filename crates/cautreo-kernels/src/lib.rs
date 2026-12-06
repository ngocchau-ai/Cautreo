//! Kernels. `scalar` is the reference: every SIMD backend is tested against it.
//! CONTRACT (WS0): the `Backend` trait is shared; WS2 owns the implementations.

use cautreo_tensor::{f16_to_f32, DType, WeightView};

pub mod parallel;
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
}

/// Picks the fastest backend this CPU supports (runtime feature detection).
///
/// `CAUTREO_BACKEND=scalar|avx2|avx512` forces a backend when the CPU supports it (otherwise the
/// automatic choice is used). On CPUs that execute 512-bit ops as two 256-bit halves the AVX2
/// backend can be faster, so this lets users A/B them.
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
        if let Some(b) = avx512::Avx512::new() {
            return Box::new(b);
        }
        if let Some(b) = avx2::Avx2::new() {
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
