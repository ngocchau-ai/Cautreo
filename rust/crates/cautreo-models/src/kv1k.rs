//! AVX2 + F16C kernels for the 1-bit KV plane ([`crate::attention::Kv1`]).
//!
//! The plane stores one sign byte per 8 channels (bit `c & 7` of byte `c >> 3`, 1 = `+d`) and one
//! f16 scale per `group` channels. A plane value is therefore exactly `±f16_to_f32(scale)`: the
//! scalar reference dequantises one channel at a time (with a branch and a `ch / group` division
//! per group) and then calls the f32 `dot` / `axpy` loops.
//!
//! Every kernel here reproduces that reference **bit for bit**:
//! - a sign byte becomes 8 lane masks (`0` / `0x8000_0000`) from a 256-entry table, XORed onto the
//!   scale lanes (a sign flip is exact, so no rounding is involved);
//! - the f16 scales are widened with F16C (`cvtph2ps`), duplicated per group lane (1 / 2 / 4 /
//!   `>= 8` broadcast) with a lane permute;
//! - `dot` keeps the 16-lane, 4-accumulator summation order of `attention::fk::dot_lanes` and its
//!   fused multiply-add (`fma_exact` below equals the platform's `f32::mul_add`, as
//!   `cautreo_kernels::fast`'s `fmaf_sw`);
//! - `axpy` uses the same fused multiply-add, as `attention::fk::axpy`.
//!
//! `CAUTREO_KV1_SCALAR=1` (or a CPU without AVX2/F16C) keeps the scalar loops.

use cautreo_tensor::f16_to_f32;

/// True when the vector kernels may run (AVX2 + F16C, and not forced to scalar).
pub fn avail() -> bool {
    base_avail() && !force_scalar()
}

fn base_avail() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| {
        if std::env::var_os("CAUTREO_KV1_SCALAR").as_deref() == Some(std::ffi::OsStr::new("1")) {
            return false;
        }
        // `fast::avail()` also proves the software FMA used by `dot` matches `f32::mul_add` bit
        // for bit, which is what keeps the SIMD dot identical to the scalar one.
        if !cautreo_kernels::fast::avail() {
            return false;
        }
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("f16c")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

thread_local! {
    /// Per-thread switch used by the tests and the micro-bench to compare with the scalar loop.
    static FORCE_SCALAR: std::cell::Cell<bool> = std::cell::Cell::new(false);
}

/// Forces (or releases) the scalar path on this thread; returns the previous state.
pub fn set_force_scalar(on: bool) -> bool {
    FORCE_SCALAR.with(|f| f.replace(on))
}

pub fn force_scalar() -> bool {
    FORCE_SCALAR.with(|f| f.get())
}

/// Shape gate shared by the kernels: 8-channel blocks, group 1/2/4, or a multiple of 8 (then a
/// block and every scale read stay inside one group because the block is 8-aligned too).
#[inline]
pub fn shape_ok(n: usize, ch0: usize, group: usize) -> bool {
    if n % 8 != 0 || ch0 % 8 != 0 || group == 0 {
        return false;
    }
    match group {
        1 | 2 | 4 => true,
        g => g >= 8 && g % 8 == 0,
    }
}

/// Dequantises `out.len()` channels starting at `ch0` of one plane row into f32.
/// Returns `false` when the shape is unsupported (caller uses the scalar loop).
pub fn dequant_f32(
    row_bits: &[u8],
    row_scales: &[u16],
    ch0: usize,
    group: usize,
    out: &mut [f32],
) -> bool {
    let n = out.len();
    if !avail() || !shape_ok(n, ch0, group) {
        return false;
    }
    if row_bits.len() * 8 < ch0 + n || row_scales.len() * group < ch0 + n {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: `avail()` checked AVX2+F16C; every 8-channel block is inside the row (bounds
        // checked above) and `shape_ok` guarantees the scale reads stay inside `row_scales`.
        unsafe {
            x86::dequant_f32(
                row_bits.as_ptr(),
                row_scales.as_ptr(),
                ch0,
                group,
                out.as_mut_ptr(),
                n,
            )
        };
        return true;
    }
    #[allow(unreachable_code)]
    false
}

/// Dequantises `out.len()` channels of one plane row straight into f16 bits (the values are `±`
/// an f16 scale, so widening and rounding back is the identity; NaN payloads are not preserved,
/// which the scalar `f32_to_f16` round-trip does not guarantee either).
pub fn dequant_f16(
    row_bits: &[u8],
    row_scales: &[u16],
    ch0: usize,
    group: usize,
    out: &mut [u16],
) -> bool {
    let n = out.len();
    if !avail() || !shape_ok(n, ch0, group) {
        return false;
    }
    if row_bits.len() * 8 < ch0 + n || row_scales.len() * group < ch0 + n {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: as in `dequant_f32`.
        unsafe {
            x86::dequant_f16(
                row_bits.as_ptr(),
                row_scales.as_ptr(),
                ch0,
                group,
                out.as_mut_ptr(),
                n,
            )
        };
        return true;
    }
    #[allow(unreachable_code)]
    false
}

/// `q . dequant(row[ch0..ch0+q.len()])`, bit-identical to the scalar dequantise-then-`fk::dot`.
/// Returns `None` when the shape is unsupported.
pub fn dot(
    row_bits: &[u8],
    row_scales: &[u16],
    ch0: usize,
    group: usize,
    q: &[f32],
) -> Option<f32> {
    let n = q.len();
    if !avail() || n % 16 != 0 || !shape_ok(n, ch0, group) {
        return None;
    }
    if row_bits.len() * 8 < ch0 + n || row_scales.len() * group < ch0 + n {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: as in `dequant_f32`; `n % 16 == 0` so the 16-channel loop covers every channel.
        return Some(unsafe {
            x86::dot(
                row_bits.as_ptr(),
                row_scales.as_ptr(),
                ch0,
                group,
                q.as_ptr(),
                n,
            )
        });
    }
    #[allow(unreachable_code)]
    None
}

/// `out += w * dequant(row[ch0..ch0+out.len()])`, bit-identical to the scalar dequantise-then-
/// `fk::axpy` (fused multiply-add).
pub fn axpy(
    out: &mut [f32],
    w: f32,
    row_bits: &[u8],
    row_scales: &[u16],
    ch0: usize,
    group: usize,
) -> bool {
    let n = out.len();
    if !avail() || !shape_ok(n, ch0, group) {
        return false;
    }
    if row_bits.len() * 8 < ch0 + n || row_scales.len() * group < ch0 + n {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: as in `dequant_f32`.
        unsafe {
            x86::axpy(
                out.as_mut_ptr(),
                w,
                row_bits.as_ptr(),
                row_scales.as_ptr(),
                ch0,
                group,
                n,
            )
        };
        return true;
    }
    #[allow(unreachable_code)]
    false
}

/// `out[h*hd .. (h+1)*hd] += w[h] * dequant(row[ch0 .. ch0+hd])` for every head `h`: the row is
/// dequantised once per 8-channel block and reused for all `nh` heads (bit-identical to one
/// `axpy` per head).
pub fn axpy_multi(
    out: &mut [f32],
    w: &[f32],
    hd: usize,
    row_bits: &[u8],
    row_scales: &[u16],
    ch0: usize,
    group: usize,
) -> bool {
    let nh = w.len();
    if !avail() || out.len() < nh * hd || !shape_ok(hd, ch0, group) {
        return false;
    }
    if row_bits.len() * 8 < ch0 + hd || row_scales.len() * group < ch0 + hd {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: as in `dequant_f32`; `out.len() >= nh*hd` and `w.len() == nh` checked above.
        unsafe {
            x86::axpy_multi(
                out.as_mut_ptr(),
                w.as_ptr(),
                nh,
                hd,
                row_bits.as_ptr(),
                row_scales.as_ptr(),
                ch0,
                group,
            )
        };
        return true;
    }
    #[allow(unreachable_code)]
    false
}

/// `CAUTREO_KV1_FUSED=1` makes `attend_kv1` use the fused dequant+dot per query head instead of
/// dequantising the 256-channel slice once and running `fk::dot` per head. With more than one
/// query head per KV head the fused form repeats the dequant for every head, so it is off by
/// default; it exists to A/B the two paths (both are bit-identical).
pub fn fused_dot() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var_os("CAUTREO_KV1_FUSED").as_deref() == Some(std::ffi::OsStr::new("1")))
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    /// 32-byte aligned wrapper so the sign masks can use aligned loads.
    #[repr(align(32))]
    pub(super) struct A32<T>(pub(super) T);

    /// `SIGN32[b]`: 8 lane masks for sign byte `b`; bit set = `+` (mask 0), clear = `-`.
    pub(super) static SIGN32: A32<[[u32; 8]; 256]> = A32(build32());
    /// `SIGN16[b]`: the same masks as f16 sign bits (for [`dequant_f16`]).
    pub(super) static SIGN16: A32<[[u16; 8]; 256]> = A32(build16());

    const fn build32() -> [[u32; 8]; 256] {
        let mut t = [[0u32; 8]; 256];
        let mut b = 0usize;
        while b < 256 {
            let mut i = 0usize;
            while i < 8 {
                t[b][i] = if (b >> i) & 1 != 0 { 0 } else { 0x8000_0000 };
                i += 1;
            }
            b += 1;
        }
        t
    }

    const fn build16() -> [[u16; 8]; 256] {
        let mut t = [[0u16; 8]; 256];
        let mut b = 0usize;
        while b < 256 {
            let mut i = 0usize;
            while i < 8 {
                t[b][i] = if (b >> i) & 1 != 0 { 0 } else { 0x8000 };
                i += 1;
            }
            b += 1;
        }
        t
    }

    /// 8 f32 scales (each duplicated over its group lanes) for channels `ch..ch+8`
    /// (`ch % 8 == 0`, `shape_ok` already validated the group).
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn scales8(sp: *const u16, ch: usize, g: usize) -> __m256 {
        match g {
            1 => _mm256_cvtph_ps(_mm_loadu_si128(sp.add(ch) as *const __m128i)),
            2 => {
                let s = _mm_cvtph_ps(_mm_loadl_epi64(sp.add(ch / 2) as *const __m128i));
                _mm256_permutevar8x32_ps(
                    _mm256_castps128_ps256(s),
                    _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3),
                )
            }
            4 => {
                let s = _mm_cvtph_ps(_mm_cvtsi32_si128(
                    (sp.add(ch / 4) as *const i32).read_unaligned(),
                ));
                _mm256_permutevar8x32_ps(
                    _mm256_castps128_ps256(s),
                    _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1),
                )
            }
            _ => _mm256_set1_ps(f16_to_f32(*sp.add(ch / g))),
        }
    }

    /// 8 dequantised channels `ch..ch+8` as f32 (`±` the group scale).
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dequant8(bits: *const u8, sp: *const u16, ch: usize, g: usize) -> __m256 {
        let b = *bits.add(ch >> 3) as usize;
        let m = _mm256_load_si256(SIGN32.0[b].as_ptr() as *const __m256i);
        _mm256_xor_ps(scales8(sp, ch, g), _mm256_castsi256_ps(m))
    }

    /// 8 f16 scales (duplicated per group lane) for channels `ch..ch+8`.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn scales8_h(sp: *const u16, ch: usize, g: usize) -> __m128i {
        match g {
            1 => _mm_loadu_si128(sp.add(ch) as *const __m128i),
            2 => {
                let v = _mm_loadl_epi64(sp.add(ch / 2) as *const __m128i);
                _mm_unpacklo_epi16(v, v)
            }
            4 => {
                let v = _mm_cvtsi32_si128((sp.add(ch / 4) as *const i32).read_unaligned());
                let sh = _mm_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3);
                _mm_shuffle_epi8(v, sh)
            }
            _ => _mm_set1_epi16(*sp.add(ch / g) as i16),
        }
    }

    /// The scalar reference's `f32::mul_add`, 8 lanes: hardware FMA where `mul_add` is fused
    /// (as `fmaf_sw` in `cautreo_kernels::iq_avx2`).
    #[cfg(not(all(windows, target_env = "gnu")))]
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn fma_exact(x: __m256, y: __m256, z: __m256) -> __m256 {
        _mm256_fmadd_ps(x, y, z)
    }

    /// mingw-w64: `f32::mul_add` is the library's software `fmaf`; replay its instruction
    /// sequence so the bits match the scalar reference exactly.
    #[cfg(all(windows, target_env = "gnu"))]
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn fma_exact(x: __m256, y: __m256, z: __m256) -> __m256 {
        let r = _mm256_add_ps(_mm256_mul_ps(x, y), z);
        let hi_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0xFFFF_E000u32 as i32));
        let xh = _mm256_and_ps(x, hi_mask);
        let xl = _mm256_sub_ps(x, xh);
        let yh = _mm256_and_ps(y, hi_mask);
        let yl = _mm256_sub_ps(y, yh);
        let p0 = _mm256_add_ps(_mm256_mul_ps(yh, xh), z);
        let p1 = _mm256_mul_ps(yl, xh);
        let p2 = _mm256_mul_ps(yh, xl);
        let t = _mm256_add_ps(_mm256_add_ps(p1, p2), p0);
        let res = _mm256_add_ps(t, _mm256_mul_ps(xl, yl));
        let absr = _mm256_andnot_ps(_mm256_set1_ps(-0.0), r);
        let nle = _mm256_cmp_ps::<_CMP_NLE_UQ>(absr, _mm256_set1_ps(f32::MAX));
        _mm256_blendv_ps(res, r, nle)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn dequant_f32(
        bits: *const u8,
        sp: *const u16,
        ch0: usize,
        g: usize,
        out: *mut f32,
        n: usize,
    ) {
        let mut i = 0;
        // SAFETY: `n % 8 == 0` and the 8-channel blocks are inside the row (caller checks).
        while i < n {
            let x = dequant8(bits, sp, ch0 + i, g);
            _mm256_storeu_ps(out.add(i), x);
            i += 8;
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn dequant_f16(
        bits: *const u8,
        sp: *const u16,
        ch0: usize,
        g: usize,
        out: *mut u16,
        n: usize,
    ) {
        let mut i = 0;
        // SAFETY: as above; 8 f16 lanes per store.
        while i < n {
            let ch = ch0 + i;
            let b = *bits.add(ch >> 3) as usize;
            let m = _mm_load_si128(SIGN16.0[b].as_ptr() as *const __m128i);
            let v = _mm_xor_si128(scales8_h(sp, ch, g), m);
            _mm_storeu_si128(out.add(i) as *mut __m128i, v);
            i += 8;
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn dot(
        bits: *const u8,
        sp: *const u16,
        ch0: usize,
        g: usize,
        q: *const f32,
        n: usize,
    ) -> f32 {
        // Same accumulation layout as `attention::fk::dot_lanes` / `fast::dot`: 4 accumulators of
        // 16 lanes, lane l of block u = channel i + 16*u + l; then (a0+a1)+(a2+a3) per lane and a
        // sequential sum over the 16 lanes.
        let mut acc = [[_mm256_setzero_ps(); 2]; 4];
        let mut i = 0;
        // SAFETY: `n % 16 == 0`, `q` has `n` floats, `bits`/`sp` are inside the row (caller).
        while i + 64 <= n {
            for (u, ac) in acc.iter_mut().enumerate() {
                let c = ch0 + i + 16 * u;
                let x0 = dequant8(bits, sp, c, g);
                let x1 = dequant8(bits, sp, c + 8, g);
                ac[0] = fma_exact(_mm256_loadu_ps(q.add(i + 16 * u)), x0, ac[0]);
                ac[1] = fma_exact(_mm256_loadu_ps(q.add(i + 16 * u + 8)), x1, ac[1]);
            }
            i += 64;
        }
        while i + 16 <= n {
            let c = ch0 + i;
            acc[0][0] = fma_exact(
                _mm256_loadu_ps(q.add(i)),
                dequant8(bits, sp, c, g),
                acc[0][0],
            );
            acc[0][1] = fma_exact(
                _mm256_loadu_ps(q.add(i + 8)),
                dequant8(bits, sp, c + 8, g),
                acc[0][1],
            );
            i += 16;
        }
        let mut w = [[0f32; 8]; 8];
        for u in 0..4 {
            _mm256_storeu_ps(w[2 * u].as_mut_ptr(), acc[u][0]);
            _mm256_storeu_ps(w[2 * u + 1].as_mut_ptr(), acc[u][1]);
        }
        let mut s = [0f32; 16];
        for l in 0..8 {
            s[l] = (w[0][l] + w[2][l]) + (w[4][l] + w[6][l]);
            s[8 + l] = (w[1][l] + w[3][l]) + (w[5][l] + w[7][l]);
        }
        let mut r = 0f32;
        for v in s {
            r += v;
        }
        r
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn axpy(
        y: *mut f32,
        w: f32,
        bits: *const u8,
        sp: *const u16,
        ch0: usize,
        g: usize,
        n: usize,
    ) {
        let wv = _mm256_set1_ps(w);
        let mut i = 0;
        // SAFETY: `n % 8 == 0`, `y` has `n` floats, row reads inside the row (caller).
        while i < n {
            let x = dequant8(bits, sp, ch0 + i, g);
            let yv = _mm256_loadu_ps(y.add(i));
            _mm256_storeu_ps(y.add(i), fma_exact(wv, x, yv));
            i += 8;
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn axpy_multi(
        out: *mut f32,
        w: *const f32,
        nh: usize,
        hd: usize,
        bits: *const u8,
        sp: *const u16,
        ch0: usize,
        g: usize,
    ) {
        let mut i = 0;
        // SAFETY: `hd % 8 == 0`; `out` has `nh*hd` floats and `w` `nh` floats (caller checks).
        while i < hd {
            let x = dequant8(bits, sp, ch0 + i, g);
            for h in 0..nh {
                let y = out.add(h * hd + i);
                let yv = _mm256_loadu_ps(y);
                let wv = _mm256_set1_ps(*w.add(h));
                _mm256_storeu_ps(y, fma_exact(wv, x, yv));
            }
            i += 8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sign_tables_match_bits() {
        for b in 0..256usize {
            for i in 0..8 {
                let want = if (b >> i) & 1 != 0 { 0 } else { 0x8000_0000 };
                assert_eq!(x86::SIGN32.0[b][i], want, "b {b} i {i}");
                let w16 = if (b >> i) & 1 != 0 { 0 } else { 0x8000 };
                assert_eq!(x86::SIGN16.0[b][i], w16, "b {b} i {i}");
            }
        }
    }

    #[test]
    fn f16_widening_matches_scalar() {
        use std::arch::x86_64::*;
        // every f16 bit pattern that is not NaN widens identically with cvtph2ps
        for h in 0..=u16::MAX {
            if (h >> 10) & 0x1f == 0x1f && h & 0x3ff != 0 {
                continue;
            }
            let a = f16_to_f32(h);
            let b = unsafe {
                let v = _mm_cvtph_ps(_mm_cvtsi32_si128(h as i32));
                std::mem::transmute::<__m128, [f32; 4]>(v)[0]
            };
            assert_eq!(a.to_bits(), b.to_bits(), "h {h:#06x}");
        }
    }
}
