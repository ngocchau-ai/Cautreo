//! The two inner loops: building a table and multiplying a tile. Scalar code is the definition;
//! the SIMD versions do the same float operations in the same order and exact integer sums.
use crate::codebook;

/// Instruction set for the products. A value other than `scalar` exists only on a CPU that has it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cpu(Level);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Level {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "aarch64")]
    Neon,
}

impl Cpu {
    /// Portable code; slow, for checks.
    pub const fn scalar() -> Self {
        Self(Level::Scalar)
    }
    /// The fastest path this machine has.
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
        {
            return Self(Level::Avx2);
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            return Self(Level::Neon);
        }
        Self::scalar()
    }
    pub fn name(self) -> &'static str {
        match self.0 {
            Level::Scalar => "scalar",
            #[cfg(target_arch = "x86_64")]
            Level::Avx2 => "avx2",
            #[cfg(target_arch = "aarch64")]
            Level::Neon => "neon",
        }
    }
}

/// Table of one input block: a scale, then per pair of segments 64 bytes: the low bytes of both
/// segments' 16 sums, then their high bytes plus 128. Sums are 16-bit, scaled so that the largest
/// magnitude is 32000. `x` must be finite.
#[inline]
pub(super) fn table(cpu: Cpu, x: &[f32; 256], d: usize, segs: usize, out: &mut [u8]) {
    assert!(
        (1..=6).contains(&d)
            && segs <= 256
            && segs.is_multiple_of(2)
            && out.len() == 64 + segs * 32
    );
    match cpu.0 {
        Level::Scalar => table_scalar(x, d, segs, out),
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the level proves AVX2, FMA, F16C; sizes are asserted above.
        Level::Avx2 => unsafe { x86::table(x, d, segs, out) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: the level proves NEON; sizes are asserted above.
        Level::Neon => unsafe { neon::table(x, d, segs, out) },
    }
}

/// `y += tile * x` for one tile of `segs` segments and the table of its input block.
#[inline]
pub(super) fn tile(cpu: Cpu, w: &[u8], segs: usize, lut: &[u8], y: &mut [f32; 32]) {
    assert!(
        segs <= 256
            && segs.is_multiple_of(2)
            && w.len() == 64 + segs * 16
            && lut.len() == 64 + segs * 32
    );
    match cpu.0 {
        Level::Scalar => tile_scalar(w, segs, lut, y),
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the level proves AVX2, FMA, F16C; sizes are asserted above.
        Level::Avx2 => unsafe { x86::tile(w, segs, lut, y) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: the level proves NEON; sizes are asserted above.
        Level::Neon => unsafe { neon::tile(w, segs, lut, y) },
    }
}

/// Scale and its inverse for the largest magnitude `m`.
fn scales(m: f32) -> (f32, f32) {
    let m = m.max(1e-30);
    (m / 32000.0, 32000.0 / m)
}

fn table_scalar(x: &[f32; 256], d: usize, segs: usize, out: &mut [u8]) {
    let cb = codebook(d);
    let mut sums = [[0f32; 16]; 256];
    let mut m = 0f32;
    for (s, t) in sums[..segs].iter_mut().enumerate() {
        // positions past column 255 count as zero
        for (k, v) in x.iter().skip(s * d).take(d).enumerate() {
            for (t, c) in t.iter_mut().zip(&cb[16 * k..]) {
                *t = v.mul_add(*c, *t);
            }
        }
        m = t.iter().fold(m, |m, v| m.max(v.abs()));
    }
    let (scale, inv) = scales(m);
    let (head, body) = out.split_at_mut(64);
    head.fill(0);
    head[..4].copy_from_slice(&scale.to_le_bytes());
    for (o, t) in body
        .as_chunks_mut::<64>()
        .0
        .iter_mut()
        .zip(sums[..segs].as_chunks::<2>().0)
    {
        for j in 0..32 {
            let v = (t[j / 16][j % 16] * inv).round_ties_even() as i16 as u16;
            o[j] = v as u8;
            o[32 + j] = (v >> 8) as u8 ^ 0x80;
        }
    }
}

fn tile_scalar(w: &[u8], segs: usize, lut: &[u8], y: &mut [f32; 32]) {
    let scale = crate::num::f32_at(lut, 0);
    let mut sum = [0i32; 32];
    for (c, l) in w[64..]
        .as_chunks::<32>()
        .0
        .iter()
        .zip(lut[64..].as_chunks::<64>().0)
    {
        for (s, c) in sum.iter_mut().zip(c) {
            let (a, b) = ((c & 15) as usize, 16 + (c >> 4) as usize);
            *s += l[a] as i32 + l[b] as i32 + ((l[32 + a] as i32 + l[32 + b] as i32) << 8);
        }
    }
    for (r, y) in y.iter_mut().enumerate() {
        let t = sum[r] - ((segs as i32 * 128) << 8);
        *y = (scale * t as f32).mul_add(crate::f16_to_f32(crate::num::u16_at(w, 2 * r)), *y);
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use crate::codebook;
    use std::arch::x86_64::*;

    /// # Safety
    /// AVX2 and FMA; `1 <= d <= 6`, `segs` even and at most 256, `out.len() == 64 + 32 * segs`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn table(x: &[f32; 256], d: usize, segs: usize, out: &mut [u8]) {
        let cb = codebook(d).as_ptr();
        let mut sums = [[0f32; 16]; 256];
        // SAFETY: `cb` has 16 * d floats; `sums` 16 per segment; `out` 64 bytes per segment pair
        // after its first 64.
        unsafe {
            let sign = _mm256_set1_ps(-0.0);
            let mut m = _mm256_setzero_ps();
            for s in 0..segs {
                let (mut a, mut b) = (_mm256_setzero_ps(), _mm256_setzero_ps());
                for k in 0..d.min(256usize.saturating_sub(s * d)) {
                    let v = _mm256_set1_ps(*x.get_unchecked(s * d + k));
                    a = _mm256_fmadd_ps(v, _mm256_loadu_ps(cb.add(16 * k)), a);
                    b = _mm256_fmadd_ps(v, _mm256_loadu_ps(cb.add(16 * k + 8)), b);
                }
                let t = sums.as_mut_ptr().add(s).cast::<f32>();
                _mm256_storeu_ps(t, a);
                _mm256_storeu_ps(t.add(8), b);
                m = _mm256_max_ps(
                    m,
                    _mm256_max_ps(_mm256_andnot_ps(sign, a), _mm256_andnot_ps(sign, b)),
                );
            }
            let mut m8 = [0f32; 8];
            _mm256_storeu_ps(m8.as_mut_ptr(), m);
            let (scale, inv) = super::scales(m8.into_iter().fold(0.0, f32::max));
            out[..64].fill(0);
            out[..4].copy_from_slice(&scale.to_le_bytes());

            let inv = _mm256_set1_ps(inv);
            // 16 sums of one segment as i16, in order
            let words = |s: usize| {
                let t = sums.as_ptr().add(s).cast::<f32>();
                let q = |i| _mm256_cvtps_epi32(_mm256_mul_ps(inv, _mm256_loadu_ps(t.add(i))));
                _mm256_permute4x64_epi64::<0xd8>(_mm256_packs_epi32(q(0), q(8)))
            };
            let (low, flip) = (_mm256_set1_epi16(255), _mm256_set1_epi8(-128));
            for s in (0..segs).step_by(2) {
                let (a, b) = (words(s), words(s + 1));
                let lo = _mm256_packus_epi16(_mm256_and_si256(a, low), _mm256_and_si256(b, low));
                let hi = _mm256_packs_epi16(_mm256_srai_epi16::<8>(a), _mm256_srai_epi16::<8>(b));
                let o = out.as_mut_ptr().add(64 + 32 * s).cast::<__m256i>();
                _mm256_storeu_si256(o, _mm256_permute4x64_epi64::<0xd8>(lo));
                _mm256_storeu_si256(
                    o.add(1),
                    _mm256_xor_si256(_mm256_permute4x64_epi64::<0xd8>(hi), flip),
                );
            }
        }
    }

    /// # Safety
    /// AVX2, FMA, F16C; `segs` even and at most 256, `w.len() == 64 + 16 * segs`,
    /// `lut.len() == 64 + 32 * segs`.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn tile(w: &[u8], segs: usize, lut: &[u8], y: &mut [f32; 32]) {
        // SAFETY: `segs / 2` steps of 32 code bytes and 64 table bytes after the first 64 of each.
        unsafe {
            let nib = _mm256_set1_epi8(15);
            // Byte sums of 32 rows, kept as two u16 vectors: `all` adds the bytes as u16 pairs
            // (even + 256 * odd, wrapping), `odd` the odd bytes. A row adds at most 256 bytes, so
            // each byte sum fits in 16 bits and even = all - 256 * odd is exact.
            let mut lo = (_mm256_setzero_si256(), _mm256_setzero_si256());
            let mut hi = lo;
            let add = |acc: &mut (__m256i, __m256i), a: __m256i, b: __m256i| {
                acc.0 = _mm256_add_epi16(acc.0, _mm256_add_epi16(a, b));
                acc.1 = _mm256_add_epi16(
                    acc.1,
                    _mm256_add_epi16(_mm256_srli_epi16::<8>(a), _mm256_srli_epi16::<8>(b)),
                );
            };
            let (mut c, mut l) = (w.as_ptr().add(64), lut.as_ptr().add(64));
            let end = w.as_ptr().add(64 + 16 * segs);
            while c < end {
                _mm_prefetch::<_MM_HINT_T0>(c.wrapping_add(1024).cast());
                let v = _mm256_loadu_si256(c.cast());
                let (i, j) = (
                    _mm256_and_si256(v, nib),
                    _mm256_and_si256(_mm256_srli_epi16::<4>(v), nib),
                );
                let t = |o: usize| _mm256_broadcastsi128_si256(_mm_loadu_si128(l.add(o).cast()));
                add(
                    &mut lo,
                    _mm256_shuffle_epi8(t(0), i),
                    _mm256_shuffle_epi8(t(16), j),
                );
                add(
                    &mut hi,
                    _mm256_shuffle_epi8(t(32), i),
                    _mm256_shuffle_epi8(t(48), j),
                );
                (c, l) = (c.add(32), l.add(64));
            }
            // rows 0..8 | 16..24 and 8..16 | 24..32, as u16
            let split = |s: (__m256i, __m256i)| {
                let even = _mm256_sub_epi16(s.0, _mm256_slli_epi16::<8>(s.1));
                [
                    _mm256_unpacklo_epi16(even, s.1),
                    _mm256_unpackhi_epi16(even, s.1),
                ]
            };
            let (lo, hi) = (split(lo), split(hi));
            let (bias, scale) = (
                _mm256_set1_epi32(segs as i32 * 128),
                _mm256_set1_ps(crate::num::f32_at(lut, 0)),
            );
            for k in 0..4 {
                let half = |v: __m256i| {
                    _mm256_cvtepu16_epi32(if k < 2 {
                        _mm256_castsi256_si128(v)
                    } else {
                        _mm256_extracti128_si256::<1>(v)
                    })
                };
                let t = _mm256_add_epi32(
                    _mm256_slli_epi32::<8>(_mm256_sub_epi32(half(hi[k & 1]), bias)),
                    half(lo[k & 1]),
                );
                let row = _mm256_cvtph_ps(_mm_loadu_si128(w.as_ptr().add(16 * k).cast()));
                let y = y.as_mut_ptr().add(8 * k);
                _mm256_storeu_ps(
                    y,
                    _mm256_fmadd_ps(
                        _mm256_mul_ps(scale, _mm256_cvtepi32_ps(t)),
                        row,
                        _mm256_loadu_ps(y),
                    ),
                );
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use crate::codebook;
    use std::arch::aarch64::*;

    /// # Safety
    /// NEON; `1 <= d <= 6`, `segs` even and at most 256, `out.len() == 64 + 32 * segs`.
    #[target_feature(enable = "neon")]
    pub unsafe fn table(x: &[f32; 256], d: usize, segs: usize, out: &mut [u8]) {
        let cb = codebook(d).as_ptr();
        let mut sums = [[0f32; 16]; 256];
        // SAFETY: `cb` has 16 * d floats; `sums` 16 per segment; `out` 64 bytes per segment pair
        // after its first 64.
        unsafe {
            let mut m = vdupq_n_f32(0.0);
            for (s, sum) in sums.iter_mut().enumerate().take(segs) {
                let mut a = [vdupq_n_f32(0.0); 4];
                for k in 0..d.min(256usize.saturating_sub(s * d)) {
                    let v = *x.get_unchecked(s * d + k);
                    for (i, a) in a.iter_mut().enumerate() {
                        *a = vfmaq_n_f32(*a, vld1q_f32(cb.add(16 * k + 4 * i)), v);
                    }
                }
                for (i, a) in a.iter().enumerate() {
                    vst1q_f32(sum.as_mut_ptr().add(4 * i), *a);
                    m = vmaxq_f32(m, vabsq_f32(*a));
                }
            }
            let (scale, inv) = super::scales(vmaxvq_f32(m));
            out[..64].fill(0);
            out[..4].copy_from_slice(&scale.to_le_bytes());
            for s in (0..segs).step_by(2) {
                for z in 0..2 {
                    let t = sums[s + z].as_ptr();
                    let q = |i: usize| {
                        vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(t.add(i)), inv)))
                    };
                    let v = uint8x16x2_t(
                        vreinterpretq_u8_s16(vcombine_s16(q(0), q(4))),
                        vreinterpretq_u8_s16(vcombine_s16(q(8), q(12))),
                    );
                    let o = out.as_mut_ptr().add(64 + 32 * s + 16 * z);
                    vst1q_u8(o, vuzp1q_u8(v.0, v.1));
                    vst1q_u8(o.add(32), veorq_u8(vuzp2q_u8(v.0, v.1), vdupq_n_u8(0x80)));
                }
            }
        }
    }

    /// # Safety
    /// NEON; `segs` even and at most 256, `w.len() == 64 + 16 * segs`, `lut.len() == 64 + 32 * segs`.
    #[target_feature(enable = "neon")]
    pub unsafe fn tile(w: &[u8], segs: usize, lut: &[u8], y: &mut [f32; 32]) {
        // SAFETY: `segs / 2` steps of 32 code bytes and 64 table bytes after the first 64 of each.
        unsafe {
            // u16 byte sums of rows 0..8, 8..16, 16..24, 24..32 for the low and high bytes
            let (mut lo, mut hi) = ([vdupq_n_u16(0); 4], [vdupq_n_u16(0); 4]);
            for p in 0..segs / 2 {
                let c = w.as_ptr().add(64 + 32 * p);
                let t = vld1q_u8_x4(lut.as_ptr().add(64 + 64 * p));
                for z in 0..2 {
                    let v = vld1q_u8(c.add(16 * z));
                    let (i, j) = (vandq_u8(v, vdupq_n_u8(15)), vshrq_n_u8::<4>(v));
                    let (a, b) = (vqtbl1q_u8(t.0, i), vqtbl1q_u8(t.1, j));
                    lo[2 * z] = vaddq_u16(lo[2 * z], vaddl_u8(vget_low_u8(a), vget_low_u8(b)));
                    lo[2 * z + 1] = vaddq_u16(lo[2 * z + 1], vaddl_high_u8(a, b));
                    let (a, b) = (vqtbl1q_u8(t.2, i), vqtbl1q_u8(t.3, j));
                    hi[2 * z] = vaddq_u16(hi[2 * z], vaddl_u8(vget_low_u8(a), vget_low_u8(b)));
                    hi[2 * z + 1] = vaddq_u16(hi[2 * z + 1], vaddl_high_u8(a, b));
                }
            }
            let (bias, scale) = (vdupq_n_s32(segs as i32 * 128), crate::num::f32_at(lut, 0));
            for k in 0..8 {
                let half = |v: uint16x8_t| {
                    vreinterpretq_s32_u32(if k % 2 == 0 {
                        vmovl_u16(vget_low_u16(v))
                    } else {
                        vmovl_high_u16(v)
                    })
                };
                let t = vaddq_s32(
                    vshlq_n_s32::<8>(vsubq_s32(half(hi[k / 2]), bias)),
                    half(lo[k / 2]),
                );
                let row: [f32; 4] = std::array::from_fn(|i| {
                    crate::f16_to_f32(crate::num::u16_at(w, 2 * (4 * k + i)))
                });
                let y = y.as_mut_ptr().add(4 * k);
                vst1q_f32(
                    y,
                    vfmaq_f32(
                        vld1q_f32(y),
                        vmulq_n_f32(vcvtq_f32_s32(t), scale),
                        vld1q_f32(row.as_ptr()),
                    ),
                );
            }
        }
    }
}
