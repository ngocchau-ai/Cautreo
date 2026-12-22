//! AVX2 kernels for Q4_K / Q5_K / Q6_K weights against int8 (Q8_K style) activations.
//!
//! Bit-identical to the scalar references in [`crate::kquant`] (`dot_q4k_ref`,
//! `dot_q5k_ref`, `dot_q6k_ref`), which are also what the AVX-512 kernels reproduce lane by
//! lane:
//!
//! * 8 rows per tile, one f32 lane per row (rows are independent lanes).
//! * Every 4-byte weight group of a tile is transposed across the 8 rows so that one
//!   `vpmaddubsw` + `vpmaddwd` against a broadcast activation dword gives the exact i32 sum of
//!   4 weights times 4 activations for all 8 rows at once (codes are unsigned in 0..=63 and
//!   activations signed in -127..=127, so a pair sum never saturates i16).
//! * Q4_K/Q5_K: the exact i32 sub-block dots `S_j` are scaled by the exact i32 sub-block scale
//!   `sc_j` and accumulated in i32 (`A`), the mins term `M = sum_j m_j * B_j` likewise; then
//!   `fb = fma(A, d, fma(-M, dmin, 0))`, `F = fma(fb, dx, F)` per super-block.
//! * Q6_K: per 16-value sub-block `V_s = sum(code*q) - 32*B_s` (exact i32), then
//!   `fb = fma(V_s, d*sc_s, fb)` for s = 0..16, `F = fma(fb, dx, F)` per super-block.
//! * Every f32 `mul_add` is the platform's software `fmaf` replica [`fmaf_sw`], because that is
//!   what the scalar reference's `f32::mul_add` compiles to on this target; [`avail`] checks
//!   the platform really matches it (see `iq_avx2`), so the bits are always the scalar path's.
use crate::iq_avx2::fmaf_sw;
use crate::kquant::{XTok, QK};
use cautreo_tensor::{f16_to_f32, DType};
use std::arch::x86_64::*;

/// Rows per tile (one f32 lane per row).
pub const TILE: usize = 8;

/// True when these kernels may run: AVX2 + FMA detected, not disabled by env, and the
/// platform's scalar `f32::mul_add` matches the software FMA this module replays.
pub fn avail() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| {
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && std::env::var_os("CAUTREO_KQ_AVX2").as_deref() != Some(std::ffi::OsStr::new("0"))
            // SAFETY: avx2 detected just above.
            && unsafe { crate::iq_avx2::sw_check() }
    })
}

#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn h16(p: *const u8) -> f32 {
    // SAFETY: caller guarantees two readable bytes at `p`.
    f16_to_f32(unsafe { (p as *const u16).read_unaligned() })
}

#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn ld256(p: *const u8) -> __m256i {
    // SAFETY: caller guarantees 32 readable bytes at `p`.
    unsafe { _mm256_loadu_si256(p as *const __m256i) }
}

/// 8x8 i32 transpose: out[j] lane i = in[i] dword j.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn transpose8_i32(r: [__m256i; 8]) -> [__m256i; 8] {
    let t0 = _mm256_unpacklo_epi32(r[0], r[1]);
    let t1 = _mm256_unpackhi_epi32(r[0], r[1]);
    let t2 = _mm256_unpacklo_epi32(r[2], r[3]);
    let t3 = _mm256_unpackhi_epi32(r[2], r[3]);
    let t4 = _mm256_unpacklo_epi32(r[4], r[5]);
    let t5 = _mm256_unpackhi_epi32(r[4], r[5]);
    let t6 = _mm256_unpacklo_epi32(r[6], r[7]);
    let t7 = _mm256_unpackhi_epi32(r[6], r[7]);
    let s0 = _mm256_unpacklo_epi64(t0, t2);
    let s1 = _mm256_unpackhi_epi64(t0, t2);
    let s2 = _mm256_unpacklo_epi64(t1, t3);
    let s3 = _mm256_unpackhi_epi64(t1, t3);
    let s4 = _mm256_unpacklo_epi64(t4, t6);
    let s5 = _mm256_unpackhi_epi64(t4, t6);
    let s6 = _mm256_unpacklo_epi64(t5, t7);
    let s7 = _mm256_unpackhi_epi64(t5, t7);
    [
        _mm256_permute2x128_si256::<0x20>(s0, s4),
        _mm256_permute2x128_si256::<0x20>(s1, s5),
        _mm256_permute2x128_si256::<0x20>(s2, s6),
        _mm256_permute2x128_si256::<0x20>(s3, s7),
        _mm256_permute2x128_si256::<0x31>(s0, s4),
        _mm256_permute2x128_si256::<0x31>(s1, s5),
        _mm256_permute2x128_si256::<0x31>(s2, s6),
        _mm256_permute2x128_si256::<0x31>(s3, s7),
    ]
}

/// The 8 sub-block scales and 8 sub-block mins of a Q4_K/Q5_K block's 12 scale bytes (at
/// `p` = block bytes 4..16), one byte per sub-block, exactly as `scale_min_k4` computes them.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn scales_k4(p: *const u8) -> (u64, u64) {
    // SAFETY: 12 readable bytes at `p` (the caller passes block offset 4 of a 144/176-byte block).
    unsafe {
        let a = (p as *const u32).read_unaligned() as u64;
        let b = (p.add(4) as *const u32).read_unaligned() as u64;
        let c = (p.add(8) as *const u32).read_unaligned() as u64;
        // j < 4: sc_j = q[j] & 63, m_j = q[j+4] & 63
        let sc_lo = a & 0x3f3f_3f3f;
        let m_lo = b & 0x3f3f_3f3f;
        // j >= 4: sc = (q[j+4] & 0xf) | ((q[j-4] >> 6) << 4), m = (q[j+4] >> 4) | ((q[j] >> 6) << 4)
        let sc_hi = (c & 0x0f0f_0f0f) | (((a >> 6) & 0x0303_0303) << 4);
        let m_hi = ((c >> 4) & 0x0f0f_0f0f) | (((b >> 6) & 0x0303_0303) << 4);
        (sc_lo | (sc_hi << 32), m_lo | (m_hi << 32))
    }
}

/// The original one-token Q4_K/Q5_K kernel, kept for single-token batches (exactly the
/// pre-GEMM code path).
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::needless_range_loop)]
unsafe fn dot_q45k_1<const FIVE: bool>(rows: &[*const u8; TILE], nb: usize, x: &XTok<'_>) -> __m256 {
    let bb: usize = if FIVE { 176 } else { 144 };
    let qo: usize = if FIVE { 48 } else { 16 };
    let m4 = _mm256_set1_epi32(0x0f0f_0f0f);
    let one = _mm256_set1_epi32(0x0101_0101);
    let ones = _mm256_set1_epi16(1);
    let mut f = _mm256_setzero_ps();
    // SAFETY: the caller guarantees `nb` blocks of `bb` bytes at each row pointer, and that a
    // token holds `nb` blocks of 256 activations, `nb` scales, `nb*8` 32-value sums and
    // `nb*16` 16-value sums; prefetches never fault.
    unsafe {
        for b in 0..nb {
            for i in 0..TILE {
                let p = rows[i].wrapping_add((b + 2) * bb);
                _mm_prefetch(p as *const i8, _MM_HINT_T0);
                _mm_prefetch(p.wrapping_add(64) as *const i8, _MM_HINT_T0);
                _mm_prefetch(p.wrapping_add(128) as *const i8, _MM_HINT_T0);
                if FIVE {
                    _mm_prefetch(p.wrapping_add(160) as *const i8, _MM_HINT_T0);
                }
            }
            let mut dv = [0f32; TILE];
            let mut dmv = [0f32; TILE];
            let mut scv = [_mm256_setzero_si256(); TILE];
            let mut mv = [_mm256_setzero_si256(); TILE];
            let mut qhv = [_mm256_setzero_si256(); TILE];
            for i in 0..TILE {
                let p = rows[i].add(b * bb);
                dv[i] = h16(p);
                dmv[i] = h16(p.add(2));
                let (sc, mm) = scales_k4(p.add(4));
                scv[i] = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(sc as i64));
                mv[i] = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(mm as i64));
                if FIVE {
                    qhv[i] = ld256(p.add(16));
                }
            }
            let sc_t = transpose8_i32(scv);
            let m_t = transpose8_i32(mv);
            let qh_t = transpose8_i32(qhv);
            let mut acc = _mm256_setzero_si256();
            for chunk in 0..4 {
                let mut v = [_mm256_setzero_si256(); TILE];
                for i in 0..TILE {
                    v[i] = ld256(rows[i].add(b * bb + qo + 32 * chunk));
                }
                let w = transpose8_i32(v);
                for nib in 0..2 {
                    let j = 2 * chunk + nib;
                    let xp = x.q.as_ptr().add(b * QK + 32 * j) as *const i32;
                    let mut s = _mm256_setzero_si256();
                    for g in 0..8 {
                        let mut codes = if nib == 0 {
                            _mm256_and_si256(w[g], m4)
                        } else {
                            _mm256_and_si256(_mm256_srli_epi32::<4>(w[g]), m4)
                        };
                        if FIVE {
                            // fifth (high) bit of sub-block j: bit j of qh[l]
                            let hb = _mm256_and_si256(
                                _mm256_srl_epi32(qh_t[g], _mm_cvtsi32_si128(j as i32)),
                                one,
                            );
                            codes = _mm256_or_si256(codes, _mm256_slli_epi32::<4>(hb));
                        }
                        let xd = _mm256_set1_epi32(xp.add(g).read_unaligned());
                        s = _mm256_add_epi32(
                            s,
                            _mm256_madd_epi16(_mm256_maddubs_epi16(codes, xd), ones),
                        );
                    }
                    acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(s, sc_t[j]));
                }
            }
            // mins term: M = sum_j m_j * B_j (exact i32)
            let bs = x.bs32.as_ptr().add(b * 8);
            let mut msum = _mm256_setzero_si256();
            for j in 0..8 {
                msum = _mm256_add_epi32(
                    msum,
                    _mm256_mullo_epi32(m_t[j], _mm256_set1_epi32(*bs.add(j) as i32)),
                );
            }
            let d = _mm256_loadu_ps(dv.as_ptr());
            let dmin = _mm256_loadu_ps(dmv.as_ptr());
            let neg_m = _mm256_castsi256_ps(_mm256_xor_si256(
                _mm256_castps_si256(_mm256_cvtepi32_ps(msum)),
                _mm256_set1_epi32(i32::MIN),
            ));
            let fm = fmaf_sw(neg_m, dmin, _mm256_setzero_ps());
            let fb = fmaf_sw(_mm256_cvtepi32_ps(acc), d, fm);
            f = fmaf_sw(fb, _mm256_set1_ps(*x.d.get_unchecked(b)), f);
        }
    }
    f
}

/// The original one-token Q6_K kernel, kept for single-token batches.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::needless_range_loop)]
unsafe fn dot_q6k_1(rows: &[*const u8; TILE], nb: usize, x: &XTok<'_>) -> __m256 {
    const BB: usize = 210;
    let m4 = _mm256_set1_epi32(0x0f0f_0f0f);
    let m3 = _mm256_set1_epi32(0x0303_0303);
    let ones = _mm256_set1_epi16(1);
    let mut f = _mm256_setzero_ps();
    // SAFETY: the caller guarantees `nb` blocks of 210 bytes at each row pointer, and that a
    // token holds `nb` blocks of 256 activations, `nb` scales and `nb*16` 16-value sums;
    // prefetches never fault.
    unsafe {
        for b in 0..nb {
            for i in 0..TILE {
                let p = rows[i].wrapping_add((b + 2) * BB);
                for c in 0..4 {
                    _mm_prefetch(p.wrapping_add(64 * c) as *const i8, _MM_HINT_T0);
                }
            }
            let mut dv = [0f32; TILE];
            let mut sc0 = [_mm256_setzero_si256(); TILE];
            let mut sc1 = [_mm256_setzero_si256(); TILE];
            for i in 0..TILE {
                let p = rows[i].add(b * BB);
                dv[i] = h16(p.add(208));
                let s = _mm_loadu_si128(p.add(192) as *const __m128i);
                sc0[i] = _mm256_cvtepi8_epi32(s);
                sc1[i] = _mm256_cvtepi8_epi32(_mm_srli_si128::<8>(s));
            }
            let sca = transpose8_i32(sc0);
            let scb = transpose8_i32(sc1);
            let d = _mm256_loadu_ps(dv.as_ptr());
            let mut fb = _mm256_setzero_ps();
            for half in 0..2 {
                let mut qa = [_mm256_setzero_si256(); TILE];
                let mut qb = [_mm256_setzero_si256(); TILE];
                let mut qh = [_mm256_setzero_si256(); TILE];
                for i in 0..TILE {
                    let p = rows[i].add(b * BB);
                    qa[i] = ld256(p.add(64 * half));
                    qb[i] = ld256(p.add(64 * half + 32));
                    qh[i] = ld256(p.add(128 + 32 * half));
                }
                let qa = transpose8_i32(qa);
                let qb = transpose8_i32(qb);
                let qh = transpose8_i32(qh);
                for c in 0..4 {
                    let src = if c % 2 == 0 { &qa } else { &qb };
                    let s0 = 8 * half + 2 * c;
                    let mut sums = [_mm256_setzero_si256(); 2];
                    for g in 0..8 {
                        let w = src[g];
                        let lo = if c < 2 {
                            _mm256_and_si256(w, m4)
                        } else {
                            _mm256_and_si256(_mm256_srli_epi32::<4>(w), m4)
                        };
                        let hb = _mm256_and_si256(
                            _mm256_srl_epi32(qh[g], _mm_cvtsi32_si128(2 * c as i32)),
                            m3,
                        );
                        let codes = _mm256_or_si256(lo, _mm256_slli_epi32::<4>(hb));
                        let sb = g / 4;
                        let gi = g % 4;
                        let xp = x.q.as_ptr().add(b * QK + 16 * (s0 + sb) + 4 * gi) as *const i32;
                        let xd = _mm256_set1_epi32(xp.read_unaligned());
                        sums[sb] = _mm256_add_epi32(
                            sums[sb],
                            _mm256_madd_epi16(_mm256_maddubs_epi16(codes, xd), ones),
                        );
                    }
                    for sb in 0..2 {
                        let s = s0 + sb;
                        let bs = *x.bs16.get_unchecked(b * 16 + s) as i32;
                        let v = _mm256_sub_epi32(sums[sb], _mm256_set1_epi32(32 * bs));
                        let sc = if s < 8 { sca[s] } else { scb[s - 8] };
                        let dsc = _mm256_mul_ps(d, _mm256_cvtepi32_ps(sc));
                        fb = fmaf_sw(_mm256_cvtepi32_ps(v), dsc, fb);
                    }
                }
            }
            f = fmaf_sw(fb, _mm256_set1_ps(*x.d.get_unchecked(b)), f);
        }
    }
    f
}


/// Q4_K (`FIVE` = false) or Q5_K (`FIVE` = true): one tile of 8 rows against `G` tokens at
/// once. The block's scales, its transposed weight dwords and its nibble codes are computed
/// once and reused by every token; each token dots its own activations against them and keeps
/// its own exact i32 / f32 chains, so every value is bit-identical to the scalar reference (and
/// to the `G = 1` kernel).
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::needless_range_loop)]
unsafe fn dot_q45k_g<const FIVE: bool, const G: usize>(
    rows: &[*const u8; TILE],
    nb: usize,
    xs: &[XTok<'_>; G],
) -> [__m256; G] {
    let bb: usize = if FIVE { 176 } else { 144 };
    let qo: usize = if FIVE { 48 } else { 16 };
    let m4 = _mm256_set1_epi32(0x0f0f_0f0f);
    let one = _mm256_set1_epi32(0x0101_0101);
    let ones = _mm256_set1_epi16(1);
    let mut f = [_mm256_setzero_ps(); G];
    // SAFETY: the caller guarantees `nb` blocks of `bb` bytes at each row pointer, and that a
    // token holds `nb` blocks of 256 activations, `nb` scales, `nb*8` 32-value sums and
    // `nb*16` 16-value sums; prefetches never fault.
    unsafe {
        for b in 0..nb {
            for i in 0..TILE {
                let p = rows[i].wrapping_add((b + 2) * bb);
                _mm_prefetch(p as *const i8, _MM_HINT_T0);
                _mm_prefetch(p.wrapping_add(64) as *const i8, _MM_HINT_T0);
                _mm_prefetch(p.wrapping_add(128) as *const i8, _MM_HINT_T0);
                if FIVE {
                    _mm_prefetch(p.wrapping_add(160) as *const i8, _MM_HINT_T0);
                }
            }
            let mut dv = [0f32; TILE];
            let mut dmv = [0f32; TILE];
            let mut scv = [_mm256_setzero_si256(); TILE];
            let mut mv = [_mm256_setzero_si256(); TILE];
            let mut qhv = [_mm256_setzero_si256(); TILE];
            for i in 0..TILE {
                let p = rows[i].add(b * bb);
                dv[i] = h16(p);
                dmv[i] = h16(p.add(2));
                let (sc, mm) = scales_k4(p.add(4));
                scv[i] = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(sc as i64));
                mv[i] = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(mm as i64));
                if FIVE {
                    qhv[i] = ld256(p.add(16));
                }
            }
            let sc_t = transpose8_i32(scv);
            let m_t = transpose8_i32(mv);
            let qh_t = transpose8_i32(qhv);
            let mut acc = [_mm256_setzero_si256(); G];
            for chunk in 0..4 {
                let mut v = [_mm256_setzero_si256(); TILE];
                for i in 0..TILE {
                    v[i] = ld256(rows[i].add(b * bb + qo + 32 * chunk));
                }
                let w = transpose8_i32(v);
                for nib in 0..2 {
                    let j = 2 * chunk + nib;
                    // the weight codes of sub-block j, shared by every token
                    let mut codes = [_mm256_setzero_si256(); TILE];
                    for g in 0..TILE {
                        let mut c = if nib == 0 {
                            _mm256_and_si256(w[g], m4)
                        } else {
                            _mm256_and_si256(_mm256_srli_epi32::<4>(w[g]), m4)
                        };
                        if FIVE {
                            // fifth (high) bit of sub-block j: bit j of qh[l]
                            let hb = _mm256_and_si256(
                                _mm256_srl_epi32(qh_t[g], _mm_cvtsi32_si128(j as i32)),
                                one,
                            );
                            c = _mm256_or_si256(c, _mm256_slli_epi32::<4>(hb));
                        }
                        codes[g] = c;
                    }
                    let scj = sc_t[j];
                    let mut sums = [_mm256_setzero_si256(); G];
                    for g in 0..TILE {
                        for t in 0..G {
                            let xp = xs[t].q.as_ptr().add(b * QK + 32 * j) as *const i32;
                            let xd = _mm256_set1_epi32(xp.add(g).read_unaligned());
                            sums[t] = _mm256_add_epi32(
                                sums[t],
                                _mm256_madd_epi16(_mm256_maddubs_epi16(codes[g], xd), ones),
                            );
                        }
                    }
                    for t in 0..G {
                        acc[t] = _mm256_add_epi32(acc[t], _mm256_mullo_epi32(sums[t], scj));
                    }
                }
            }
            let d = _mm256_loadu_ps(dv.as_ptr());
            let dmin = _mm256_loadu_ps(dmv.as_ptr());
            for t in 0..G {
                // mins term: M = sum_j m_j * B_j (exact i32)
                let bs = xs[t].bs32.as_ptr().add(b * 8);
                let mut msum = _mm256_setzero_si256();
                for j in 0..8 {
                    msum = _mm256_add_epi32(
                        msum,
                        _mm256_mullo_epi32(m_t[j], _mm256_set1_epi32(*bs.add(j) as i32)),
                    );
                }
                let neg_m = _mm256_castsi256_ps(_mm256_xor_si256(
                    _mm256_castps_si256(_mm256_cvtepi32_ps(msum)),
                    _mm256_set1_epi32(i32::MIN),
                ));
                let fm = fmaf_sw(neg_m, dmin, _mm256_setzero_ps());
                let fb = fmaf_sw(_mm256_cvtepi32_ps(acc[t]), d, fm);
                f[t] = fmaf_sw(fb, _mm256_set1_ps(*xs[t].d.get_unchecked(b)), f[t]);
            }
        }
    }
    f
}

/// Q6_K: one tile of 8 rows against `G` tokens at once, sharing the transposed weight dwords,
/// the -32 offset codes and each scale-times-d across the tokens (bit-identical per token to
/// `dot_q6k_g::<1>` and the scalar reference).
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::needless_range_loop)]
unsafe fn dot_q6k_g<const G: usize>(
    rows: &[*const u8; TILE],
    nb: usize,
    xs: &[XTok<'_>; G],
) -> [__m256; G] {
    const BB: usize = 210;
    let m4 = _mm256_set1_epi32(0x0f0f_0f0f);
    let m3 = _mm256_set1_epi32(0x0303_0303);
    let ones = _mm256_set1_epi16(1);
    let mut f = [_mm256_setzero_ps(); G];
    // SAFETY: the caller guarantees `nb` blocks of 210 bytes at each row pointer, and that a
    // token holds `nb` blocks of 256 activations, `nb` scales and `nb*16` 16-value sums;
    // prefetches never fault.
    unsafe {
        for b in 0..nb {
            for i in 0..TILE {
                let p = rows[i].wrapping_add((b + 2) * BB);
                for c in 0..4 {
                    _mm_prefetch(p.wrapping_add(64 * c) as *const i8, _MM_HINT_T0);
                }
            }
            let mut dv = [0f32; TILE];
            let mut sc0 = [_mm256_setzero_si256(); TILE];
            let mut sc1 = [_mm256_setzero_si256(); TILE];
            for i in 0..TILE {
                let p = rows[i].add(b * BB);
                dv[i] = h16(p.add(208));
                let s = _mm_loadu_si128(p.add(192) as *const __m128i);
                sc0[i] = _mm256_cvtepi8_epi32(s);
                sc1[i] = _mm256_cvtepi8_epi32(_mm_srli_si128::<8>(s));
            }
            let sca = transpose8_i32(sc0);
            let scb = transpose8_i32(sc1);
            let d = _mm256_loadu_ps(dv.as_ptr());
            let mut fb = [_mm256_setzero_ps(); G];
            for half in 0..2 {
                let mut qa = [_mm256_setzero_si256(); TILE];
                let mut qb = [_mm256_setzero_si256(); TILE];
                let mut qh = [_mm256_setzero_si256(); TILE];
                for i in 0..TILE {
                    let p = rows[i].add(b * BB);
                    qa[i] = ld256(p.add(64 * half));
                    qb[i] = ld256(p.add(64 * half + 32));
                    qh[i] = ld256(p.add(128 + 32 * half));
                }
                let qa = transpose8_i32(qa);
                let qb = transpose8_i32(qb);
                let qh = transpose8_i32(qh);
                for c in 0..4 {
                    let src = if c % 2 == 0 { &qa } else { &qb };
                    let s0 = 8 * half + 2 * c;
                    // the 4-bit codes (plus the 2 high bits) of the 8 groups, shared by
                    // every token
                    let mut codes = [_mm256_setzero_si256(); TILE];
                    for g in 0..TILE {
                        let w = src[g];
                        let lo = if c < 2 {
                            _mm256_and_si256(w, m4)
                        } else {
                            _mm256_and_si256(_mm256_srli_epi32::<4>(w), m4)
                        };
                        let hb = _mm256_and_si256(
                            _mm256_srl_epi32(qh[g], _mm_cvtsi32_si128(2 * c as i32)),
                            m3,
                        );
                        codes[g] = _mm256_or_si256(lo, _mm256_slli_epi32::<4>(hb));
                    }
                    let mut sums = [[_mm256_setzero_si256(); 2]; G];
                    for g in 0..TILE {
                        let sb = g / 4;
                        let gi = g % 4;
                        for t in 0..G {
                            let xp = xs[t].q.as_ptr()
                                .add(b * QK + 16 * (s0 + sb) + 4 * gi) as *const i32;
                            let xd = _mm256_set1_epi32(xp.read_unaligned());
                            sums[t][sb] = _mm256_add_epi32(
                                sums[t][sb],
                                _mm256_madd_epi16(_mm256_maddubs_epi16(codes[g], xd), ones),
                            );
                        }
                    }
                    for sb in 0..2 {
                        let s = s0 + sb;
                        let sc = if s < 8 { sca[s] } else { scb[s - 8] };
                        let dsc = _mm256_mul_ps(d, _mm256_cvtepi32_ps(sc));
                        for t in 0..G {
                            let bs = *xs[t].bs16.get_unchecked(b * 16 + s) as i32;
                            let v = _mm256_sub_epi32(sums[t][sb], _mm256_set1_epi32(32 * bs));
                            fb[t] = fmaf_sw(_mm256_cvtepi32_ps(v), dsc, fb[t]);
                        }
                    }
                }
            }
            for t in 0..G {
                f[t] = fmaf_sw(fb[t], _mm256_set1_ps(*xs[t].d.get_unchecked(b)), f[t]);
            }
        }
    }
    f
}

/// Runs the `G`-token kernel for `dt` on one tile and reports its `R` kept rows for each token
/// (token `t0 + t`, where `t0` is the group's first token in the caller's batch).
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
unsafe fn emit_tile<const G: usize>(
    dt: DType,
    rows: &[*const u8; TILE],
    nb: usize,
    xs: &[XTok<'_>; G],
    r: usize,
    t0: usize,
    out: &mut dyn FnMut(usize, usize, f32),
) {
    // SAFETY: caller guarantees `nb` blocks of `dt` at each row pointer and `nb` activation
    // blocks per token.
    let fs = unsafe {
        if G == 1 {
            let x = &xs[0];
            // SAFETY: as above; the original single-token kernels.
            let mut a = [_mm256_setzero_ps(); G];
            a[0] = match dt {
                DType::Q4K => dot_q45k_1::<false>(rows, nb, x),
                DType::Q5K => dot_q45k_1::<true>(rows, nb, x),
                _ => dot_q6k_1(rows, nb, x),
            };
            a
        } else {
            match dt {
                DType::Q4K => dot_q45k_g::<false, G>(rows, nb, xs),
                DType::Q5K => dot_q45k_g::<true, G>(rows, nb, xs),
                _ => dot_q6k_g::<G>(rows, nb, xs),
            }
        }
    };
    for t in 0..G {
        let mut v = [0f32; TILE];
        // SAFETY: 8 writable floats.
        unsafe { _mm256_storeu_ps(v.as_mut_ptr(), fs[t]) };
        for (i, &val) in v.iter().enumerate().take(r) {
            out(t0 + t, i, val);
        }
    }
}

/// Largest token group the K-quant tile kernels may use (`CAUTREO_KQ_GMAX`: 8 (default), 16, 4,
/// 3, 2 or 1). A/B switch only: every group size gives the same bits. 8 is the default because
/// 16 spills the 16 i32/f32 accumulator chains on AVX2 and measured no faster (see REPORT.md).
#[inline]
pub(crate) fn gmax() -> usize {
    static G: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *G.get_or_init(|| {
        std::env::var("CAUTREO_KQ_GMAX")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|g| g.clamp(1, 16))
            .unwrap_or(8)
    })
}

/// `out(t, i, y)` for a tile of `R` rows (`1..=TILE`) of `dt` (Q4_K / Q5_K / Q6_K) against the
/// tokens `xs`; rows beyond `R` repeat the last row and are not reported. Tokens are handled in
/// groups of 16, 8, 4, 3, 2 or 1 (capped by `CAUTREO_KQ_GMAX`) so each tile's weights are
/// unpacked and translated into codes once for the whole group (the per-token arithmetic is
/// independent of the group size, so every group size gives the same bits).
#[target_feature(enable = "avx2,fma")]
pub unsafe fn tile_rows<const R: usize>(
    dt: DType,
    rows: [*const u8; R],
    nb: usize,
    xs: &[XTok<'_>],
    out: &mut dyn FnMut(usize, usize, f32),
) {
    assert!(R >= 1 && R <= TILE);
    let mut r8 = [rows[R - 1]; TILE];
    r8[..R].copy_from_slice(&rows);
    let gmax = gmax();
    let mut t = 0;
    while t < xs.len() {
        let left = xs.len() - t;
        if left >= 16 && gmax >= 16 {
            let g: [XTok<'_>; 16] = std::array::from_fn(|i| xs[t + i]);
            // SAFETY: AVX2 checked by the caller (`avail`); rows hold nb blocks of dt and each
            // token holds nb blocks of activations.
            unsafe { emit_tile::<16>(dt, &r8, nb, &g, R, t, out) };
            t += 16;
        } else if left >= 8 && gmax >= 8 {
            let g: [XTok<'_>; 8] = std::array::from_fn(|i| xs[t + i]);
            // SAFETY: as above.
            unsafe { emit_tile::<8>(dt, &r8, nb, &g, R, t, out) };
            t += 8;
        } else if left >= 4 && gmax >= 4 {
            let g: [XTok<'_>; 4] = [xs[t], xs[t + 1], xs[t + 2], xs[t + 3]];
            // SAFETY: AVX2 checked by the caller (`avail`); rows hold nb blocks of dt and each
            // token holds nb blocks of activations.
            unsafe { emit_tile::<4>(dt, &r8, nb, &g, R, t, out) };
            t += 4;
        } else if left >= 3 {
            let g: [XTok<'_>; 3] = [xs[t], xs[t + 1], xs[t + 2]];
            // SAFETY: as above.
            unsafe { emit_tile::<3>(dt, &r8, nb, &g, R, t, out) };
            t += 3;
        } else if left >= 2 {
            let g: [XTok<'_>; 2] = [xs[t], xs[t + 1]];
            // SAFETY: as above.
            unsafe { emit_tile::<2>(dt, &r8, nb, &g, R, t, out) };
            t += 2;
        } else {
            let g: [XTok<'_>; 1] = [xs[t]];
            // SAFETY: as above.
            unsafe { emit_tile::<1>(dt, &r8, nb, &g, R, t, out) };
            t += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::{random_weights, Rng};

    #[test]
    fn transpose8_is_a_transpose() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            return;
        }
        let mut m = [unsafe { _mm256_setzero_si256() }; 8];
        for i in 0..8 {
            let d: [i32; 8] = std::array::from_fn(|g| (i * 100 + g) as i32);
            m[i] = unsafe { _mm256_loadu_si256(d.as_ptr() as *const __m256i) };
        }
        let t = unsafe { transpose8_i32(m) };
        let mut o = [[0i32; 8]; 8];
        for g in 0..8 {
            unsafe { _mm256_storeu_si256(o[g].as_mut_ptr() as *mut __m256i, t[g]) };
        }
        for g in 0..8 {
            for i in 0..8 {
                assert_eq!(o[g][i], (i * 100 + g) as i32, "g{g} i{i}");
            }
        }
    }

    #[test]
    fn scales_k4_matches_ref() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            return;
        }
        let mut rng = Rng::new(0x5ca1e5);
        for _ in 0..64 {
            let mut s = [0u8; 12];
            for v in s.iter_mut() {
                *v = rng.int(0, 255) as u8;
            }
            let (sc, mm) = unsafe { scales_k4(s.as_ptr()) };
            for j in 0..8 {
                let (a, b) = cautreo_tensor::kquant::scale_min_k4(j, &s);
                assert_eq!(((sc >> (8 * j)) & 0xff) as u8, a, "j{j} sc");
                assert_eq!(((mm >> (8 * j)) & 0xff) as u8, b, "j{j} min");
            }
        }
    }

    /// Every row and token of a tile equals the scalar reference bit for bit, for full and
    /// partial tiles and every block count.
    #[test]
    fn tile_rows_matches_scalar_bits() {
        if !avail() {
            eprintln!("AVX2 K-quant kernel not available: skipping");
            return;
        }
        let mut rng = Rng::new(0x7a11e);
        for dt in [DType::Q4K, DType::Q5K, DType::Q6K] {
            for &(rows, nb) in &[(1usize, 1usize), (3, 2), (8, 3), (13, 1), (19, 2)] {
                let bytes = random_weights(&mut rng, dt, rows, nb * 256);
                let bb = dt.block_bytes();
                for _ in 0..2 {
                    let xv: Vec<f32> = (0..nb * 256).map(|_| ((rng.int(0, 1000) as f32) / 500.0) - 1.0).collect();
                    let mut xq = crate::kquant::XQ8K::default();
                    xq.quantize(&xv, 1);
                    let toks = [crate::kquant::tok0_for_test(&xq)];
                    let mut got = vec![f32::NAN; rows];
                    let mut r = 0;
                    while r < rows {
                        let k = (rows - r).min(TILE);
                        let p: [*const u8; TILE] = std::array::from_fn(|i| {
                            bytes[(r + i.min(k - 1)) * nb * bb..].as_ptr()
                        });
                        // SAFETY: avx2 checked; TILE row pointers each with nb blocks.
                        unsafe {
                            tile_rows::<TILE>(dt, p, nb, &toks, &mut |_t, i, v| {
                                if i < k {
                                    got[r + i] = v;
                                }
                            })
                        };
                        r += k;
                    }
                    for (row, g) in got.iter().enumerate() {
                        let want = crate::kquant::dot_ref_for_test(dt, &bytes[row * nb * bb..(row + 1) * nb * bb], &xq);
                        assert_eq!(g.to_bits(), want.to_bits(), "{dt:?} rows={rows} nb={nb} row {row}");
                    }
                }
            }
        }
    }

    /// `emit_tile::<16>` and `emit_tile::<8>` equal `emit_tile::<4>` bit for bit on the same
    /// tokens (the group size must not change any value), for every dtype.
    #[test]
    fn emit_tile_g16_g8_equal_g4_bits() {
        if !avail() {
            eprintln!("AVX2 K-quant kernel not available: skipping");
            return;
        }
        let mut rng = Rng::new(0x7a13b);
        for dt in [DType::Q4K, DType::Q5K, DType::Q6K] {
            let (rows, nb, nt) = (8usize, 2usize, 16usize);
            let bytes = random_weights(&mut rng, dt, rows, nb * 256);
            let bb = dt.block_bytes();
            let xv: Vec<f32> = (0..nt * nb * 256)
                .map(|_| ((rng.int(0, 1000) as f32) / 500.0) - 1.0)
                .collect();
            let mut xq = crate::kquant::XQ8K::default();
            xq.quantize(&xv, nt);
            let toks: Vec<_> = (0..nt).map(|t| crate::kquant::tok_for_test(&xq, t)).collect();
            let p: [*const u8; TILE] = std::array::from_fn(|i| bytes[i * nb * bb..].as_ptr());
            let run = |g: usize| -> Vec<Vec<f32>> {
                let mut got = vec![vec![f32::NAN; rows]; nt];
                // SAFETY: avx2 checked; TILE row pointers each with nb blocks, nt tokens.
                unsafe {
                    let mut emit = |t: usize, i: usize, v: f32| got[t][i] = v;
                    if g == 16 {
                        let gg: [XTok<'_>; 16] = std::array::from_fn(|i| toks[i]);
                        emit_tile::<16>(dt, &p, nb, &gg, rows, 0, &mut emit);
                    } else if g == 8 {
                        for h in 0..2 {
                            let gg: [XTok<'_>; 8] = std::array::from_fn(|i| toks[8 * h + i]);
                            emit_tile::<8>(dt, &p, nb, &gg, rows, 8 * h, &mut emit);
                        }
                    } else {
                        for h in 0..4 {
                            let gg: [XTok<'_>; 4] = std::array::from_fn(|i| toks[4 * h + i]);
                            emit_tile::<4>(dt, &p, nb, &gg, rows, 4 * h, &mut emit);
                        }
                    }
                }
                got
            };
            let a = run(4);
            assert_eq!(run(8), a, "{dt:?} G=8 vs G=4");
            assert_eq!(run(16), a, "{dt:?} G=16 vs G=4");
        }
    }

    /// `tile_rows` against a batch of tokens (every group size 4/2/1 and a remainder) equals
    /// the scalar reference bit for bit for every row and token.
    #[test]
    fn tile_rows_batch_matches_scalar_bits() {
        if !avail() {
            eprintln!("AVX2 K-quant kernel not available: skipping");
            return;
        }
        let mut rng = Rng::new(0x7a12f);
        for dt in [DType::Q4K, DType::Q5K, DType::Q6K] {
            for &(rows, nb, nt) in &[(8usize, 2usize, 2usize), (5, 3, 3), (8, 2, 4), (13, 1, 5), (8, 2, 8), (19, 2, 7), (8, 2, 16), (8, 2, 17), (13, 1, 31), (5, 2, 32)] {
                let bytes = random_weights(&mut rng, dt, rows, nb * 256);
                let bb = dt.block_bytes();
                let xv: Vec<f32> = (0..nt * nb * 256)
                    .map(|_| ((rng.int(0, 1000) as f32) / 500.0) - 1.0)
                    .collect();
                let mut xq = crate::kquant::XQ8K::default();
                xq.quantize(&xv, nt);
                let toks: Vec<_> = (0..nt).map(|t| crate::kquant::tok_for_test(&xq, t)).collect();
                let mut got = vec![vec![f32::NAN; rows]; nt];
                let mut r = 0;
                while r < rows {
                    let k = (rows - r).min(TILE);
                    let p: [*const u8; TILE] = std::array::from_fn(|i| {
                        bytes[(r + i.min(k - 1)) * nb * bb..].as_ptr()
                    });
                    // SAFETY: avx2 checked; TILE row pointers each with nb blocks.
                    unsafe {
                        tile_rows::<TILE>(dt, p, nb, &toks, &mut |t, i, v| {
                            if i < k {
                                got[t][r + i] = v;
                            }
                        })
                    };
                    r += k;
                }
                for t in 0..nt {
                    for row in 0..rows {
                        let want = crate::kquant::dot_ref_tok_for_test(
                            dt,
                            &bytes[row * nb * bb..(row + 1) * nb * bb],
                            &xq,
                            t,
                        );
                        assert_eq!(
                            got[t][row].to_bits(),
                            want.to_bits(),
                            "{dt:?} rows={rows} nb={nb} nt={nt} token {t} row {row}"
                        );
                    }
                }
            }
        }
    }

    /// Time per token of `tile_rows` for 1..8 tokens in one call (not a correctness test).
    #[test]
    #[ignore]
    fn bench_tile_rows_tokens() {
        if !avail() {
            return;
        }
        let mut rng = Rng::new(0xb3c4);
        for dt in [DType::Q4K, DType::Q6K] {
            let (rows, nb) = (TILE, 16usize);
            let bytes = random_weights(&mut rng, dt, rows, nb * 256);
            let bb = dt.block_bytes();
            let p: [*const u8; TILE] = std::array::from_fn(|i| bytes[i * nb * bb..].as_ptr());
            let xv: Vec<f32> = (0..16 * nb * 256).map(|_| rng.int(0, 1000) as f32 / 500.0 - 1.0).collect();
            let mut xq = crate::kquant::XQ8K::default();
            xq.quantize(&xv, 16);
            let all: Vec<_> = (0..16).map(|t| crate::kquant::tok_for_test(&xq, t)).collect();
            for nt in [1usize, 2, 4, 8, 16] {
                let toks = &all[..nt];
                let mut sink = 0f32;
                let reps = 2000;
                let mut best = f64::MAX;
                for _ in 0..3 {
                    let t0 = std::time::Instant::now();
                    for _ in 0..reps {
                        // SAFETY: avx2 checked; TILE rows x nb blocks, nt tokens.
                        unsafe {
                            tile_rows::<TILE>(dt, p, nb, toks, &mut |_t, i, v| {
                                if i == 0 {
                                    sink += v;
                                }
                            })
                        };
                    }
                    best = best.min(t0.elapsed().as_secs_f64());
                }
                println!(
                    "{dt:?} nt={nt}: {:.2} ns/token (sink {sink:.3})",
                    best / (reps * nt) as f64 * 1e9
                );
            }
        }
    }
}
