//! Bit-exact AVX2 replicas of the per-row scalar loops of the model layer.
//!
//! The model's reference arithmetic is the scalar path: `a.mul_add(b, c)` (the platform's
//! software `fmaf`, which [`crate::iq_avx2::fmaf_sw`] reproduces bit for bit), plain
//! multiply/add for `y += w * x`, and `1.0 / (1.0 + (-x).exp())` for the gate sigmoids.
//! On a CPU without AVX-512 those loops run one element at a time, which makes prefill
//! cost per token instead of per weight read. Every function here computes exactly the
//! scalar bits (the fast paths are checked against the scalar code by the tests), so the
//! model output is unchanged.
use cautreo_tensor::f16_to_f32;

/// True when the vector replicas below may run (AVX2 + F16C, and `fmaf_sw` matches the
/// platform's `f32::mul_add` bit for bit).
pub fn avail() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| {
        if std::env::var_os("CAUTREO_FAST").as_deref() == Some(std::ffi::OsStr::new("0")) {
            return false;
        }
        #[cfg(target_arch = "x86_64")]
        {
            is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("fma")
                && is_x86_feature_detected!("f16c")
                // SAFETY: avx2 detected just above.
                && unsafe { crate::iq_avx2::sw_check() }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

// ------------------------------------------------------------------ dot / axpy

/// `a . b` with the same 16-lane, 4-accumulator summation order as the scalar
/// `attention::fk::dot_lanes` (which is what `attend` uses without AVX-512).
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if avail() {
        // SAFETY: avx2+f16c checked by `avail()`; slices have equal length.
        return unsafe { dot_avx2(a, b) };
    }
    dot_scalar(a, b)
}

/// Portable exact reference (same arithmetic as `attention::fk::dot_lanes`).
pub fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = [[0f32; 16]; 4];
    let mut i = 0;
    while i + 64 <= n {
        for (u, ac) in acc.iter_mut().enumerate() {
            for (l, x) in ac.iter_mut().enumerate() {
                let j = i + u * 16 + l;
                *x = a[j].mul_add(b[j], *x);
            }
        }
        i += 64;
    }
    while i + 16 <= n {
        for l in 0..16 {
            acc[0][l] = a[i + l].mul_add(b[i + l], acc[0][l]);
        }
        i += 16;
    }
    let mut s = [0f32; 16];
    for l in 0..16 {
        s[l] = (acc[0][l] + acc[1][l]) + (acc[2][l] + acc[3][l]);
    }
    let mut r = 0f32;
    for v in s {
        r += v;
    }
    for j in i..n {
        r += a[j] * b[j];
    }
    r
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let mut acc = [[_mm256_setzero_ps(); 2]; 4];
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let mut i = 0;
    // SAFETY: every load stays below `n` (loop conditions) in both slices.
    unsafe {
        while i + 64 <= n {
            for (u, ac) in acc.iter_mut().enumerate() {
                let p = pa.add(i + 16 * u);
                let q = pb.add(i + 16 * u);
                ac[0] = crate::iq_avx2::fmaf_sw(_mm256_loadu_ps(p), _mm256_loadu_ps(q), ac[0]);
                ac[1] = crate::iq_avx2::fmaf_sw(
                    _mm256_loadu_ps(p.add(8)),
                    _mm256_loadu_ps(q.add(8)),
                    ac[1],
                );
            }
            i += 64;
        }
        while i + 16 <= n {
            let p = pa.add(i);
            let q = pb.add(i);
            acc[0][0] = crate::iq_avx2::fmaf_sw(_mm256_loadu_ps(p), _mm256_loadu_ps(q), acc[0][0]);
            acc[0][1] = crate::iq_avx2::fmaf_sw(
                _mm256_loadu_ps(p.add(8)),
                _mm256_loadu_ps(q.add(8)),
                acc[0][1],
            );
            i += 16;
        }
    }
    let mut w = [[0f32; 8]; 8];
    // SAFETY: 8 writable floats at each target.
    unsafe {
        for u in 0..4 {
            _mm256_storeu_ps(w[2 * u].as_mut_ptr(), acc[u][0]);
            _mm256_storeu_ps(w[2 * u + 1].as_mut_ptr(), acc[u][1]);
        }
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
    for j in i..n {
        r += a[j] * b[j];
    }
    r
}

/// `a . widen(b)` where `b` is the f16 KV cache: same values as widening every element to
/// f32 and calling [`dot`] (f16->f32 is exact), without the temporary `Vec` per call.
pub fn dot_h(a: &[f32], b: &[u16]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if avail() {
        // SAFETY: avx2+f16c checked by `avail()`.
        return unsafe { dot_h_avx2(a, b) };
    }
    let w: Vec<f32> = b.iter().map(|h| f16_to_f32(*h)).collect();
    dot(a, &w)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_h_avx2(a: &[f32], b: &[u16]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let mut acc = [[_mm256_setzero_ps(); 2]; 4];
    let (pa, pbh) = (a.as_ptr(), b.as_ptr());
    // SAFETY: `_mm256_cvtph_ps` reads 8 u16 (16 bytes) at the pointer; every access below
    // stays below `n` elements of both slices by the loop conditions.
    unsafe {
        let mut i = 0;
        while i + 64 <= n {
            for (u, ac) in acc.iter_mut().enumerate() {
                let p = pa.add(i + 16 * u);
                let q = pbh.add(i + 16 * u);
                ac[0] = crate::iq_avx2::fmaf_sw(
                    _mm256_loadu_ps(p),
                    _mm256_cvtph_ps(_mm_loadu_si128(q as *const __m128i)),
                    ac[0],
                );
                ac[1] = crate::iq_avx2::fmaf_sw(
                    _mm256_loadu_ps(p.add(8)),
                    _mm256_cvtph_ps(_mm_loadu_si128(q.add(8) as *const __m128i)),
                    ac[1],
                );
            }
            i += 64;
        }
        while i + 16 <= n {
            let p = pa.add(i);
            let q = pbh.add(i);
            acc[0][0] = crate::iq_avx2::fmaf_sw(
                _mm256_loadu_ps(p),
                _mm256_cvtph_ps(_mm_loadu_si128(q as *const __m128i)),
                acc[0][0],
            );
            acc[0][1] = crate::iq_avx2::fmaf_sw(
                _mm256_loadu_ps(p.add(8)),
                _mm256_cvtph_ps(_mm_loadu_si128(q.add(8) as *const __m128i)),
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
        for j in i..n {
            r += a[j] * f16_to_f32(b[j]);
        }
        r
    }
}

/// `y += w * x` (plain multiply then add, as the scalar loop does).
pub fn axpy(y: &mut [f32], w: f32, x: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if avail() {
        // SAFETY: avx2 checked by `avail()`.
        unsafe { axpy_avx2(y, w, x) };
        return;
    }
    y.iter_mut().zip(x).for_each(|(y, x)| *y += w * x);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_avx2(y: &mut [f32], w: f32, x: &[f32]) {
    use std::arch::x86_64::*;
    let n = y.len().min(x.len());
    let (py, px) = (y.as_mut_ptr(), x.as_ptr());
    let wv = _mm256_set1_ps(w);
    let mut i = 0;
    // SAFETY: indexes below `n` in both slices.
    unsafe {
        while i + 8 <= n {
            let v = _mm256_mul_ps(wv, _mm256_loadu_ps(px.add(i)));
            _mm256_storeu_ps(py.add(i), _mm256_add_ps(_mm256_loadu_ps(py.add(i)), v));
            i += 8;
        }
    }
    while i < n {
        y[i] += w * x[i];
        i += 1;
    }
}

/// `y = w.mul_add(widen(x), y)` per element (the f16 KV path uses a fused multiply-add).
pub fn axpy_h(y: &mut [f32], w: f32, x: &[u16]) {
    #[cfg(target_arch = "x86_64")]
    if avail() {
        // SAFETY: avx2+f16c checked by `avail()`.
        unsafe { axpy_h_avx2(y, w, x) };
        return;
    }
    y.iter_mut()
        .zip(x)
        .for_each(|(y, x)| *y = w.mul_add(f16_to_f32(*x), *y));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn axpy_h_avx2(y: &mut [f32], w: f32, x: &[u16]) {
    use std::arch::x86_64::*;
    let n = y.len().min(x.len());
    let (py, px) = (y.as_mut_ptr(), x.as_ptr());
    let wv = _mm256_set1_ps(w);
    let mut i = 0;
    // SAFETY: indexes below `n`; `_mm256_cvtph_ps` reads 16 bytes at `px + i` (8 u16).
    unsafe {
        while i + 8 <= n {
            let xv = _mm256_cvtph_ps(_mm_loadu_si128(px.add(i) as *const __m128i));
            let acc = crate::iq_avx2::fmaf_sw(wv, xv, _mm256_loadu_ps(py.add(i)));
            _mm256_storeu_ps(py.add(i), acc);
            i += 8;
        }
    }
    while i < n {
        y[i] = w.mul_add(f16_to_f32(x[i]), y[i]);
        i += 1;
    }
}

// ------------------------------------------------------------------ exp (exact expf)

/// `exp(x)` for 8 lanes as `(value, safe_mask)`: `value` is the correctly rounded f32 of a
/// double-precision `exp(x)`; bit `i` of `safe_mask` is set when the double result is far
/// enough from an f32 rounding boundary that the rounding cannot differ from the exact value
/// (the platform's `expf` is the correctly rounded f32 of the true exp, tested below).
/// Lanes without the bit must be recomputed with the scalar `expf`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn exp_f32x8(x: std::arch::x86_64::__m256) -> (std::arch::x86_64::__m256, u32) {
    use std::arch::x86_64::*;
    // SAFETY: only value operations on registers (no memory access).
    unsafe {
        let xc = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0)), _mm256_set1_ps(88.0));
        let d0 = exp4_d(_mm256_cvtps_pd(_mm256_castps256_ps128(xc)));
        let d1 = exp4_d(_mm256_cvtps_pd(_mm256_extractf128_ps::<1>(xc)));
        let e = _mm256_insertf128_ps::<1>(
            _mm256_castps128_ps256(_mm256_cvtpd_ps(d0)),
            _mm256_cvtpd_ps(d1),
        );
        // Rounding safety, in double: |dv - (double)e| + |dv|*2^-31 <= half_gap(e),
        // where half_gap(e) = ulp(e)/2 = 2^(E-24) with E the f32 exponent of e.
        let eb = _mm256_castps_si256(e);
        let expo = _mm256_and_si256(_mm256_srli_epi32::<23>(eb), _mm256_set1_epi32(0xff));
        // Half-ulp as an f32 bit pattern; only meaningful when e is a normal f32 above 2^-100
        // (the certified range x in (-60, 60) keeps e in [2^-87, 2^87]).
        let half_bits = _mm256_slli_epi32::<23>(_mm256_sub_epi32(expo, _mm256_set1_epi32(24)));
        let half_f = _mm256_castsi256_ps(half_bits);
        let safe = |d: __m256d, ef: __m128, hf: __m128| -> i32 {
            let ev = _mm256_cvtps_pd(ef);
            let hv = _mm256_cvtps_pd(hf);
            let diff = _mm256_andnot_pd(_mm256_set1_pd(-0.0), _mm256_sub_pd(d, ev));
            let err = _mm256_mul_pd(
                _mm256_andnot_pd(_mm256_set1_pd(-0.0), d),
                // 2^-31 ~ 0.004 ulp of f32: covers the double exp's error AND a platform
                // `expf` that is not correctly rounded (glibc: <= 0.502 ulp).
                _mm256_set1_pd(4.656612873077393e-10), // 2^-31
            );
            let tot = _mm256_add_pd(diff, err);
            let ok = _mm256_cmp_pd::<_CMP_LE_OQ>(tot, hv);
            _mm256_movemask_pd(ok) as i32
        };
        let lo = _mm256_castps256_ps128(e);
        let hi = _mm256_extractf128_ps::<1>(e);
        let m = (safe(d0, lo, _mm256_castps256_ps128(half_f)) as u32)
            | ((safe(d1, hi, _mm256_extractf128_ps::<1>(half_f)) as u32) << 4);
        // Only lanes strictly inside the certified range can be trusted (outside it exp
        // overflows/underflows f32 and the scalar expf must decide).
        let inr = _mm256_and_ps(
            _mm256_cmp_ps::<_CMP_GT_OQ>(x, _mm256_set1_ps(-60.0)),
            _mm256_cmp_ps::<_CMP_LT_OQ>(x, _mm256_set1_ps(60.0)),
        );
        let mm = (_mm256_movemask_ps(inr) as u32) & 0xff;
        (e, m & mm)
    }
}

/// Double-precision `exp` of 4 lanes: `n = round(x/ln2)`, `r = x - n*ln2`, degree-13 Taylor
/// on |r| <= 0.347 (truncation ~1e-18), scaled by `2^n` through the exponent bits.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp4_d(x: std::arch::x86_64::__m256d) -> std::arch::x86_64::__m256d {
    use std::arch::x86_64::*;
    let xc = _mm256_min_pd(_mm256_max_pd(x, _mm256_set1_pd(-80.0)), _mm256_set1_pd(80.0));
    let n = _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_pd(
        xc,
        _mm256_set1_pd(std::f64::consts::LOG2_E),
    ));
    let mut r = _mm256_fnmadd_pd(n, _mm256_set1_pd(6.931_471_803_691_238e-1), xc);
    r = _mm256_fnmadd_pd(n, _mm256_set1_pd(1.908_214_929_270_587_7e-10), r);
    // 1/k! for k = 0..13
    const C: [f64; 14] = [
        1.0,
        1.0,
        1.0 / 2.0,
        1.0 / 6.0,
        1.0 / 24.0,
        1.0 / 120.0,
        1.0 / 720.0,
        1.0 / 5040.0,
        1.0 / 40320.0,
        1.0 / 362880.0,
        1.0 / 3628800.0,
        1.0 / 39916800.0,
        1.0 / 479001600.0,
        1.0 / 6227020800.0,
    ];
    let mut p = _mm256_set1_pd(C[13]);
    let mut k = 12i32;
    while k >= 0 {
        p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(C[k as usize]));
        k -= 1;
    }
    // 2^n: (n + 1023) << 52; n fits in i32 and the shifted value in i64 for n in [-80, 80].
    let ni = _mm256_cvtpd_epi32(n); // __m128i (4 x i32)
    let e = _mm_add_epi32(ni, _mm_set1_epi32(1023));
    let e64 = _mm256_cvtepi32_epi64(e); // __m256i (4 x i64)
    let bits = _mm256_sll_epi64(e64, _mm_cvtsi32_si128(52));
    _mm256_mul_pd(p, _mm256_castsi256_pd(bits))
}

fn sigm_scalar(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `out[i] = sigm(x[i])`, or `out[i] += x[i] * sigm(x[i])` when `acc` is true (same as the
/// AVX2 path), with `sigm(x) = 1.0 / (1.0 + (-x).exp())`.
fn sigm_impl(x: &[f32], out: &mut [f32], acc: bool) {
    let n = x.len().min(out.len());
    #[cfg(target_arch = "x86_64")]
    if avail() {
        // SAFETY: avx2+f16c checked; `n` bounds both slices.
        unsafe {
            sigm_avx2(x, out, n, acc);
        }
        return;
    }
    for i in 0..n {
        if acc {
            out[i] += x[i] * sigm_scalar(x[i]);
        } else {
            out[i] = sigm_scalar(x[i]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn sigm_avx2(x: &[f32], out: &mut [f32], n: usize, acc: bool) {
    use std::arch::x86_64::*;
    let (px, po) = (x.as_ptr(), out.as_mut_ptr());
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    let mut i = 0;
    // SAFETY: every access stays below `n` in both slices.
    unsafe {
        while i + 8 <= n {
            let xv = _mm256_loadu_ps(px.add(i));
            let neg = _mm256_sub_ps(zero, xv);
            let (e, mask) = exp_f32x8(neg);
            if mask == 0xff {
                let s = _mm256_div_ps(one, _mm256_add_ps(one, e));
                let r = if acc {
                    _mm256_add_ps(_mm256_loadu_ps(po.add(i)), _mm256_mul_ps(_mm256_loadu_ps(px.add(i)), s))
                } else {
                    s
                };
                _mm256_storeu_ps(po.add(i), r);
            } else {
                for j in 0..8 {
                    let v = sigm_scalar(x[i + j]);
                    out[i + j] = if acc { out[i + j] + x[i + j] * v } else { v };
                }
            }
            i += 8;
        }
    }
    for j in i..n {
        let v = sigm_scalar(x[j]);
        out[j] = if acc { out[j] + x[j] * v } else { v };
    }
}

/// `out[i] = 1.0 / (1.0 + (-x[i]).exp())`.
pub fn sigm_slice(x: &[f32], out: &mut [f32]) {
    sigm_impl(x, out, false);
}

/// `dst[i] += src[i] * 1.0 / (1.0 + (-gate[i]).exp())`.
pub fn sigm_mul_acc(dst: &mut [f32], src: &[f32], gate: &[f32]) {
    let n = dst.len().min(src.len()).min(gate.len());
    #[cfg(target_arch = "x86_64")]
    if avail() {
        // SAFETY: avx2+f16c checked; `n` bounds all three slices.
        unsafe {
            sigm_mul_acc_avx2(dst, src, gate, n);
        }
        return;
    }
    for i in 0..n {
        dst[i] += src[i] * sigm_scalar(gate[i]);
    }
}

/// `dst[i] *= 1.0 / (1.0 + (-gate[i]).exp())`.
pub fn sigm_mul(dst: &mut [f32], gate: &[f32]) {
    let n = dst.len().min(gate.len());
    #[cfg(target_arch = "x86_64")]
    if avail() {
        // SAFETY: avx2+f16c checked; `n` bounds both slices.
        unsafe {
            let (pd, pg) = (dst.as_mut_ptr(), gate.as_ptr());
            let one = std::arch::x86_64::_mm256_set1_ps(1.0);
            let zero = std::arch::x86_64::_mm256_setzero_ps();
            let mut i = 0;
            while i + 8 <= n {
                let neg = std::arch::x86_64::_mm256_sub_ps(zero, std::arch::x86_64::_mm256_loadu_ps(pg.add(i)));
                let (e, mask) = exp_f32x8(neg);
                if mask == 0xff {
                    let s = std::arch::x86_64::_mm256_div_ps(one, std::arch::x86_64::_mm256_add_ps(one, e));
                    let r = std::arch::x86_64::_mm256_mul_ps(std::arch::x86_64::_mm256_loadu_ps(pd.add(i)), s);
                    std::arch::x86_64::_mm256_storeu_ps(pd.add(i), r);
                } else {
                    for j in 0..8 {
                        dst[i + j] *= sigm_scalar(gate[i + j]);
                    }
                }
                i += 8;
            }
            for j in i..n {
                dst[j] *= sigm_scalar(gate[j]);
            }
        }
        return;
    }
    for i in 0..n {
        dst[i] *= sigm_scalar(gate[i]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn sigm_mul_acc_avx2(dst: &mut [f32], src: &[f32], gate: &[f32], n: usize) {
    use std::arch::x86_64::*;
    let (pd, ps, pg) = (dst.as_mut_ptr(), src.as_ptr(), gate.as_ptr());
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    let mut i = 0;
    // SAFETY: every access stays below `n` in the three slices.
    unsafe {
        while i + 8 <= n {
            let neg = _mm256_sub_ps(zero, _mm256_loadu_ps(pg.add(i)));
            let (e, mask) = exp_f32x8(neg);
            if mask == 0xff {
                let s = _mm256_div_ps(one, _mm256_add_ps(one, e));
                let r = _mm256_add_ps(
                    _mm256_loadu_ps(pd.add(i)),
                    _mm256_mul_ps(_mm256_loadu_ps(ps.add(i)), s),
                );
                _mm256_storeu_ps(pd.add(i), r);
            } else {
                for j in 0..8 {
                    dst[i + j] += src[i + j] * sigm_scalar(gate[i + j]);
                }
            }
            i += 8;
        }
    }
    for j in i..n {
        dst[j] += src[j] * sigm_scalar(gate[j]);
    }
}

/// `x[i] = x[i] / (1.0 + (-x[i]).exp())`.
pub fn silu_slice(x: &mut [f32]) {
    let n = x.len();
    #[cfg(target_arch = "x86_64")]
    if avail() {
        // SAFETY: avx2+f16c checked; `n` is the slice length.
        unsafe { silu_avx2(x, n) };
        return;
    }
    for v in x.iter_mut() {
        *v = *v / (1.0 + (-*v).exp());
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn silu_avx2(x: &mut [f32], n: usize) {
    use std::arch::x86_64::*;
    let p = x.as_mut_ptr();
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    let mut i = 0;
    // SAFETY: every access stays below `n`.
    unsafe {
        while i + 8 <= n {
            let xv = _mm256_loadu_ps(p.add(i));
            let neg = _mm256_sub_ps(zero, xv);
            let (e, mask) = exp_f32x8(neg);
            if mask == 0xff {
                _mm256_storeu_ps(p.add(i), _mm256_div_ps(xv, _mm256_add_ps(one, e)));
            } else {
                for j in 0..8 {
                    let v = x[i + j];
                    x[i + j] = v / (1.0 + (-v).exp());
                }
            }
            i += 8;
        }
    }
    let mut j = i;
    while j < n {
        let v = x[j];
        x[j] = v / (1.0 + (-v).exp());
        j += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(seed: u64) -> impl FnMut() -> u64 {
        let mut s = seed;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        }
    }

    #[test]
    fn dot_axpy_match_scalar_bits() {
        if !avail() {
            return;
        }
        let mut r = rng(0x1234_5678);
        let mut u = move || (r() >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
        for len in [16usize, 32, 48, 64, 80, 128, 256, 300] {
            let a: Vec<f32> = (0..len).map(|_| u() * 4.0).collect();
            let b: Vec<f32> = (0..len).map(|_| u() * 4.0).collect();
            let hb: Vec<u16> = b.iter().map(|v| cautreo_tensor::f32_to_f16(*v)).collect();
            assert_eq!(dot(&a, &b).to_bits(), dot_scalar(&a, &b).to_bits(), "dot len {len}");
            // dot_h must equal dot over the widened f16 values
            let w: Vec<f32> = hb.iter().map(|h| f16_to_f32(*h)).collect();
            assert_eq!(dot_h(&a, &hb).to_bits(), dot_scalar(&a, &w).to_bits(), "dot_h len {len}");
            // axpy: plain mul+add
            let mut y1 = a.clone();
            let mut y2 = a.clone();
            axpy(&mut y1, 0.375, &b);
            y2.iter_mut().zip(&b).for_each(|(y, x)| *y += 0.375 * x);
            for i in 0..len {
                assert_eq!(y1[i].to_bits(), y2[i].to_bits(), "axpy len {len} i {i}");
            }
            // axpy_h: fused multiply-add on the widened values
            let mut y1 = a.clone();
            let mut y2 = a.clone();
            axpy_h(&mut y1, 0.375, &hb);
            y2.iter_mut().zip(&w).for_each(|(y, x)| *y = 0.375f32.mul_add(*x, *y));
            for i in 0..len {
                assert_eq!(y1[i].to_bits(), y2[i].to_bits(), "axpy_h len {len} i {i}");
            }
        }
    }

    #[test]
    fn exp_f32x8_accuracy_probe() {
        if !avail() {
            return;
        }
        let mut r = rng(0x51ee7);
        let mut worst_rel = 0f64;
        for _ in 0..50_000 {
            let v = (r() >> 40) as f32 / (1u64 << 24) as f32;
            let x = -12.0 + v * 24.0;
            let mut xv = [0f32; 8];
            xv.fill(x);
            // SAFETY: avx2+fma detected.
            let (e, m) = unsafe {
                use std::arch::x86_64::*;
                exp_f32x8(_mm256_loadu_ps(xv.as_ptr()))
            };
            let mut eo = [0f32; 8];
            // SAFETY: 8 writable floats.
            unsafe { std::arch::x86_64::_mm256_storeu_ps(eo.as_mut_ptr(), e) };
            let want = x.exp();
            // only lanes the mask certifies must equal the platform expf; the rest are
            // recomputed with the scalar expf by every caller
            if m & 1 != 0 {
                assert_eq!(eo[0].to_bits(), want.to_bits(), "x={x}");
            }
            let rel = ((eo[0] as f64) - (x as f64).exp()).abs() / (x as f64).exp();
            if rel > worst_rel {
                worst_rel = rel;
            }
        }
        eprintln!("worst rel err vs f64 exp: {worst_rel:.3e}");
    }

    #[test]
    fn exp_mask_hit_rate_is_high() {
        if !avail() {
            return;
        }
        let mut r = rng(0xabcdef);
        let mut all_safe = 0usize;
        let mut lanes_safe = 0usize;
        let mut total = 0usize;
        let mut worst: Vec<f32> = vec![0.0; 8];
        for _ in 0..20_000 {
            for j in 0..8 {
                let v = (r() >> 40) as f32 / (1u64 << 24) as f32;
                worst[j] = -12.0 + v * 24.0;
            }
            // SAFETY: avx2+fma detected by avail().
            let (e, m) = unsafe {
                use std::arch::x86_64::*;
                exp_f32x8(_mm256_loadu_ps(worst.as_ptr()))
            };
            let mut eo = [0f32; 8];
            // SAFETY: 8 writable floats.
            unsafe { std::arch::x86_64::_mm256_storeu_ps(eo.as_mut_ptr(), e) };
            for j in 0..8 {
                let want = worst[j].exp();
                if m & (1 << j) != 0 {
                    // certified lanes must equal the platform expf; others go to scalar expf
                    assert_eq!(eo[j].to_bits(), want.to_bits(), "lane {j} x={}", worst[j]);
                    lanes_safe += 1;
                }
            }
            if m == 0xff {
                all_safe += 1;
            }
            total += 1;
        }
        eprintln!("all_safe {all_safe}/{total}  lane_safe {lanes_safe}/{}", total * 8);
        assert!(all_safe * 10 > total * 9, "mask too conservative: {all_safe}/{total}");
    }

    #[test]
    fn exp_and_sigmoid_match_libm_bits() {
        if !avail() {
            return;
        }
        let mut r = rng(0xfeed_face);
        // wide sweep + the model's gate range
        let mut xs: Vec<f32> = Vec::new();
        for _ in 0..200_000 {
            let v = (r() >> 40) as f32 / (1u64 << 24) as f32;
            xs.push(-12.0 + v * 24.0);
        }
        for _ in 0..50_000 {
            let v = (r() >> 40) as f32 / (1u64 << 24) as f32;
            xs.push(-2.0 + v * 4.0);
        }
        let mut out = vec![0f32; xs.len()];
        sigm_slice(&xs, &mut out);
        for i in 0..xs.len() {
            let want = 1.0 / (1.0 + (-xs[i]).exp());
            assert_eq!(out[i].to_bits(), want.to_bits(), "sigm x={} ", xs[i]);
        }
        let mut s2: Vec<f32> = xs.iter().map(|v| v * 2.0).collect();
        let want2: Vec<f32> = s2.iter().map(|v| v / (1.0 + (-*v).exp())).collect();
        silu_slice(&mut s2);
        for i in 0..s2.len() {
            assert_eq!(s2[i].to_bits(), want2[i].to_bits(), "silu");
        }
        let mut dst = vec![0.25f32; xs.len()];
        let mut src = vec![0.5f32; xs.len()];
        let mut want3 = dst.clone();
        sigm_mul_acc(&mut dst, &src, &xs);
        for i in 0..xs.len() {
            want3[i] += 0.5 * (1.0 / (1.0 + (-xs[i]).exp()));
            assert_eq!(dst[i].to_bits(), want3[i].to_bits(), "sigm_mul_acc");
        }
        src[0] = 1.0;
        let _ = src;
    }
}
