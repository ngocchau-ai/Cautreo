//! ARM64 NEON (+ optional `dotprod`/`sdot`) backend for `cautreo-kernels`.
//!
//! Uses `std::arch::aarch64` directly with zero extra dependencies. Every operation matches
//! `Scalar` within `testkit` tolerances; K-quants (`Q4_K`/`Q5_K`/`Q6_K`) are bit-identical when
//! `dotprod` is present via `kquant::arm64`.
use crate::scalar::Scalar;
use crate::{kquant, q8_int8, quantize_q8_ref, Backend};
use cautreo_tensor::{f16_to_f32, DType, WeightView};
use std::arch::aarch64::*;
use std::sync::OnceLock;

/// Cached 65536-entry f16 -> f32 lookup table (256 KiB), avoiding unstable `float16x4_t`.
pub(crate) fn f16_lut() -> &'static [f32; 65536] {
    static LUT: OnceLock<Box<[f32; 65536]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = vec![0f32; 65536].into_boxed_slice();
        for (i, slot) in t.iter_mut().enumerate() {
            *slot = f16_to_f32(i as u16);
        }
        t.try_into().expect("65536 f16 entries")
    })
}

pub struct Neon {
    dotprod: bool,
}

impl Neon {
    pub fn new() -> Option<Self> {
        Some(Self {
            dotprod: std::arch::is_aarch64_feature_detected!("dotprod"),
        })
    }
}

impl Backend for Neon {
    fn name(&self) -> &'static str {
        if self.dotprod {
            "neon-dotprod"
        } else {
            "neon"
        }
    }

    fn kquant_mode(&self) -> Option<bool> {
        Some(!self.dotprod)
    }

    fn matvec(&self, w: &WeightView<'_>, x: &[f32], y: &mut [f32]) {
        assert_eq!(x.len(), w.cols);
        assert_eq!(y.len(), w.rows);
        if kquant::is_kquant(w.dtype) && q8_int8() {
            kquant::matvec(w, x, y, !self.dotprod);
            return;
        }
        match w.dtype {
            DType::Q8_0 if q8_int8() && w.cols.is_multiple_of(32) => {
                let (xq, xd) = quantize_q8_ref(x);
                if self.dotprod {
                    // SAFETY: dotprod runtime-detected; slices match w.rows and w.cols.
                    unsafe { matvec_q8_sdot(w, &xq, &xd, y) };
                } else {
                    // SAFETY: NEON is mandatory on aarch64.
                    unsafe { matvec_q8_neon(w, &xq, &xd, y) };
                }
            }
            DType::F32 => {
                // SAFETY: NEON is mandatory on aarch64.
                unsafe { matvec_f32_neon(w, x, y) };
            }
            DType::F16 => {
                // SAFETY: NEON is mandatory on aarch64.
                unsafe { matvec_f16_neon(w, x, y) };
            }
            DType::BF16 => {
                // SAFETY: NEON is mandatory on aarch64.
                unsafe { matvec_bf16_neon(w, x, y) };
            }
            _ => Scalar.matvec(w, x, y),
        }
    }

    fn rmsnorm(&self, x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
        assert_eq!(x.len(), weight.len());
        assert_eq!(x.len(), out.len());
        // SAFETY: NEON is mandatory on aarch64; slice lengths verified.
        unsafe { rmsnorm_neon(x, weight, eps, out) };
    }

    fn softmax(&self, x: &mut [f32]) {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe { softmax_neon(x) };
    }

    fn silu_mul(&self, gate: &mut [f32], up: &[f32]) {
        assert_eq!(gate.len(), up.len());
        // SAFETY: NEON is mandatory on aarch64; slice lengths verified.
        unsafe { silu_mul_neon(gate, up) };
    }

    fn rope(&self, head: &mut [f32], pos: usize, theta: f32) {
        Scalar.rope(head, pos, theta);
    }

    unsafe fn matmul(&self, w: &WeightView<'_>, xs: &[f32], n: usize, ys: *mut f32, ld: usize) {
        if kquant::is_kquant(w.dtype) && q8_int8() {
            // SAFETY: forwarded caller contract.
            unsafe { kquant::matmul(w, xs, n, ys, ld, !self.dotprod) };
        } else {
            // SAFETY: forwarded caller contract.
            unsafe { crate::matmul_by_matvec(self, w, xs, n, ys, ld) };
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn softmax_neon(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let n = x.len();
    let p = x.as_mut_ptr();
    unsafe {
        let mut mx = vdupq_n_f32(f32::NEG_INFINITY);
        let mut i = 0usize;
        while i + 4 <= n {
            mx = vmaxq_f32(mx, vld1q_f32(p.add(i)));
            i += 4;
        }
        let mut m = vmaxvq_f32(mx);
        while i < n {
            m = m.max(*p.add(i));
            i += 1;
        }
        let mut sum = 0f64;
        for j in 0..n {
            let e = (*p.add(j) - m).exp();
            *p.add(j) = e;
            sum += e as f64;
        }
        let inv = vdupq_n_f32((1.0 / sum) as f32);
        let mut k = 0usize;
        while k + 4 <= n {
            vst1q_f32(p.add(k), vmulq_f32(vld1q_f32(p.add(k)), inv));
            k += 4;
        }
        let inv_s = (1.0 / sum) as f32;
        while k < n {
            *p.add(k) *= inv_s;
            k += 1;
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn silu_mul_neon(gate: &mut [f32], up: &[f32]) {
    let n = gate.len();
    let gp = gate.as_mut_ptr();
    let up_p = up.as_ptr();
    let mut i = 0usize;
    unsafe {
        while i + 4 <= n {
            let g0 = *gp.add(i);
            let g1 = *gp.add(i + 1);
            let g2 = *gp.add(i + 2);
            let g3 = *gp.add(i + 3);
            let s = [
                g0 / (1.0 + (-g0).exp()),
                g1 / (1.0 + (-g1).exp()),
                g2 / (1.0 + (-g2).exp()),
                g3 / (1.0 + (-g3).exp()),
            ];
            let sv = vld1q_f32(s.as_ptr());
            let uv = vld1q_f32(up_p.add(i));
            vst1q_f32(gp.add(i), vmulq_f32(sv, uv));
            i += 4;
        }
        while i < n {
            let g = *gp.add(i);
            *gp.add(i) = (g / (1.0 + (-g).exp())) * *up_p.add(i);
            i += 1;
        }
    }
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn matvec_q8_sdot(w: &WeightView<'_>, xq: &[i8], xd: &[f32], y: &mut [f32]) {
    let nb = w.cols / 32;
    let lut = f16_lut();
    let mut r = 0usize;
    unsafe {
        while r + 4 <= w.rows {
            let r0 = w.row(r);
            let r1 = w.row(r + 1);
            let r2 = w.row(r + 2);
            let r3 = w.row(r + 3);
            let mut acc01 = vdupq_n_f64(0.0);
            let mut acc23 = vdupq_n_f64(0.0);
            for b in 0..nb {
                let bo = b * 34;
                let dx = *xd.get_unchecked(b);
                let x0 = vld1q_s8(xq.as_ptr().add(b * 32));
                let x1 = vld1q_s8(xq.as_ptr().add(b * 32 + 16));
                let p0 = r0.as_ptr().add(bo);
                let p1 = r1.as_ptr().add(bo);
                let p2 = r2.as_ptr().add(bo);
                let p3 = r3.as_ptr().add(bo);
                let dw0 = lut[u16::from_le_bytes([*p0, *p0.add(1)]) as usize];
                let dw1 = lut[u16::from_le_bytes([*p1, *p1.add(1)]) as usize];
                let dw2 = lut[u16::from_le_bytes([*p2, *p2.add(1)]) as usize];
                let dw3 = lut[u16::from_le_bytes([*p3, *p3.add(1)]) as usize];
                let s0 = vdotq_s32(
                    vdotq_s32(vdupq_n_s32(0), vld1q_s8(p0.add(2) as *const i8), x0),
                    vld1q_s8(p0.add(18) as *const i8),
                    x1,
                );
                let s1 = vdotq_s32(
                    vdotq_s32(vdupq_n_s32(0), vld1q_s8(p1.add(2) as *const i8), x0),
                    vld1q_s8(p1.add(18) as *const i8),
                    x1,
                );
                let s2 = vdotq_s32(
                    vdotq_s32(vdupq_n_s32(0), vld1q_s8(p2.add(2) as *const i8), x0),
                    vld1q_s8(p2.add(18) as *const i8),
                    x1,
                );
                let s3 = vdotq_s32(
                    vdotq_s32(vdupq_n_s32(0), vld1q_s8(p3.add(2) as *const i8), x0),
                    vld1q_s8(p3.add(18) as *const i8),
                    x1,
                );
                let p01 = vpaddq_s32(s0, s1);
                let p23 = vpaddq_s32(s2, s3);
                let sums = vpaddq_s32(p01, p23);
                let v01 = vcvtq_f64_s64(vmovl_s32(vget_low_s32(sums)));
                let v23 = vcvtq_f64_s64(vmovl_high_s32(sums));
                let s01 = vmulq_f64(vcombine_f64(vdup_n_f64(dw0 as f64), vdup_n_f64(dw1 as f64)), vdupq_n_f64(dx as f64));
                let s23 = vmulq_f64(vcombine_f64(vdup_n_f64(dw2 as f64), vdup_n_f64(dw3 as f64)), vdupq_n_f64(dx as f64));
                acc01 = vfmaq_f64(acc01, v01, s01);
                acc23 = vfmaq_f64(acc23, v23, s23);
            }
            y[r] = vgetq_lane_f64::<0>(acc01) as f32;
            y[r + 1] = vgetq_lane_f64::<1>(acc01) as f32;
            y[r + 2] = vgetq_lane_f64::<0>(acc23) as f32;
            y[r + 3] = vgetq_lane_f64::<1>(acc23) as f32;
            r += 4;
        }
        while r < w.rows {
            let row = w.row(r);
            let mut acc = 0.0f64;
            for b in 0..nb {
                let rp = row.as_ptr().add(b * 34);
                let dw = lut[u16::from_le_bytes([*rp, *rp.add(1)]) as usize];
                let w0 = vld1q_s8(rp.add(2) as *const i8);
                let w1 = vld1q_s8(rp.add(18) as *const i8);
                let x0 = vld1q_s8(xq.as_ptr().add(b * 32));
                let x1 = vld1q_s8(xq.as_ptr().add(b * 32 + 16));
                let mut s = vdupq_n_s32(0);
                s = vdotq_s32(s, w0, x0);
                s = vdotq_s32(s, w1, x1);
                acc += (dw * *xd.get_unchecked(b)) as f64 * vaddvq_s32(s) as f64;
            }
            y[r] = acc as f32;
            r += 1;
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn matvec_q8_neon(w: &WeightView<'_>, xq: &[i8], xd: &[f32], y: &mut [f32]) {
    let nb = w.cols / 32;
    let lut = f16_lut();
    unsafe {
        for (r, out) in y.iter_mut().enumerate() {
            let row = w.row(r);
            let mut acc = 0.0f64;
            for b in 0..nb {
                let rp = row.as_ptr().add(b * 34);
                let dw = lut[u16::from_le_bytes([*rp, *rp.add(1)]) as usize];
                let w0 = vld1q_s8(rp.add(2) as *const i8);
                let w1 = vld1q_s8(rp.add(18) as *const i8);
                let x0 = vld1q_s8(xq.as_ptr().add(b * 32));
                let x1 = vld1q_s8(xq.as_ptr().add(b * 32 + 16));
                let mut s = vdupq_n_s32(0);
                s = vpadalq_s16(s, vmull_s8(vget_low_s8(w0), vget_low_s8(x0)));
                s = vpadalq_s16(s, vmull_high_s8(w0, x0));
                s = vpadalq_s16(s, vmull_s8(vget_low_s8(w1), vget_low_s8(x1)));
                s = vpadalq_s16(s, vmull_high_s8(w1, x1));
                acc += (dw * *xd.get_unchecked(b)) as f64 * vaddvq_s32(s) as f64;
            }
            *out = acc as f32;
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn matvec_f32_neon(w: &WeightView<'_>, x: &[f32], y: &mut [f32]) {
    let cols = w.cols;
    unsafe {
        for (r, out) in y.iter_mut().enumerate() {
            let row = w.row(r);
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i + 8 <= cols {
                let w0 = vld1q_f32(row.as_ptr().add(i * 4) as *const f32);
                let w1 = vld1q_f32(row.as_ptr().add((i + 4) * 4) as *const f32);
                let x0 = vld1q_f32(x.as_ptr().add(i));
                let x1 = vld1q_f32(x.as_ptr().add(i + 4));
                acc0 = vfmaq_f32(acc0, w0, x0);
                acc1 = vfmaq_f32(acc1, w1, x1);
                i += 8;
            }
            let mut s = vaddvq_f32(vaddq_f32(acc0, acc1));
            while i < cols {
                let c = &row[i * 4..i * 4 + 4];
                s += f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * x[i];
                i += 1;
            }
            *out = s;
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn matvec_f16_neon(w: &WeightView<'_>, x: &[f32], y: &mut [f32]) {
    let cols = w.cols;
    let lut = f16_lut();
    let mut tmp = [0f32; 8];
    unsafe {
        for (r, out) in y.iter_mut().enumerate() {
            let row = w.row(r);
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i + 8 <= cols {
                for (k, slot) in tmp.iter_mut().enumerate() {
                    let o = (i + k) * 2;
                    *slot = lut[u16::from_le_bytes([*row.get_unchecked(o), *row.get_unchecked(o + 1)]) as usize];
                }
                acc0 = vfmaq_f32(acc0, vld1q_f32(tmp.as_ptr()), vld1q_f32(x.as_ptr().add(i)));
                acc1 = vfmaq_f32(acc1, vld1q_f32(tmp.as_ptr().add(4)), vld1q_f32(x.as_ptr().add(i + 4)));
                i += 8;
            }
            let mut s = vaddvq_f32(vaddq_f32(acc0, acc1));
            while i < cols {
                let o = i * 2;
                s += lut[u16::from_le_bytes([row[o], row[o + 1]]) as usize] * x[i];
                i += 1;
            }
            *out = s;
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn matvec_bf16_neon(w: &WeightView<'_>, x: &[f32], y: &mut [f32]) {
    let cols = w.cols;
    unsafe {
        for (r, out) in y.iter_mut().enumerate() {
            let row = w.row(r);
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i + 8 <= cols {
                let u = vld1q_u16(row.as_ptr().add(i * 2) as *const u16);
                let w0 = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vget_low_u16(u))));
                let w1 = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_high_u16(u)));
                acc0 = vfmaq_f32(acc0, w0, vld1q_f32(x.as_ptr().add(i)));
                acc1 = vfmaq_f32(acc1, w1, vld1q_f32(x.as_ptr().add(i + 4)));
                i += 8;
            }
            let mut s = vaddvq_f32(vaddq_f32(acc0, acc1));
            while i < cols {
                let o = i * 2;
                let v = f32::from_bits((u16::from_le_bytes([row[o], row[o + 1]]) as u32) << 16);
                s += v * x[i];
                i += 1;
            }
            *out = s;
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn rmsnorm_neon(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    unsafe {
        let mut s0 = vdupq_n_f32(0.0);
        let mut s1 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 8 <= n {
            let v0 = vld1q_f32(x.as_ptr().add(i));
            let v1 = vld1q_f32(x.as_ptr().add(i + 4));
            s0 = vfmaq_f32(s0, v0, v0);
            s1 = vfmaq_f32(s1, v1, v1);
            i += 8;
        }
        let mut sum = vaddvq_f32(vaddq_f32(s0, s1)) as f64;
        while i < n {
            let v = x[i] as f64;
            sum += v * v;
            i += 1;
        }
        let inv = (1.0 / (sum / n as f64 + eps as f64).sqrt()) as f32;
        let inv_v = vdupq_n_f32(inv);
        i = 0;
        while i + 4 <= n {
            let v = vld1q_f32(x.as_ptr().add(i));
            let g = vld1q_f32(weight.as_ptr().add(i));
            vst1q_f32(out.as_mut_ptr().add(i), vmulq_f32(vmulq_f32(v, inv_v), g));
            i += 4;
        }
        while i < n {
            out[i] = x[i] * inv * weight[i];
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit;

    #[test]
    fn neon_matches_scalar_all_dtypes_and_ops() {
        let be = Neon::new().unwrap();
        testkit::check_matvec(&be, 0xA1B2_C3D4, 24).unwrap();
        testkit::check_elementwise(&be, 0x1122_3344, 50).unwrap();
    }
}
