//! AVX2 kernels for the IQ weight types (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS) and IQ4_NL rows.
//!
//! Bit-identical to the scalar reference in [`crate::iq`] / `cautreo_tensor::iq`:
//!
//! * The per-block scales `a`, `b` are computed with the same f32 operations in the same order
//!   as `iq::unpack`.
//! * The codes are never materialised: each 8-value grid lookup feeds `vpmaddubsw` + `vpmaddwd`
//!   directly against the token's activations (`q` in [-127, 127] is signed, codes are unsigned).
//!   `vpmaddubsw` adds two `c * q` products in i16, so it is exact only while `2 * c * 127 < 32768`,
//!   i.e. codes <= 128: true for the IQ1/IQ2 codes built here (IQ1_S codes are 0..=18). IQ4_NL/IQ4_XS
//!   values (up to 127 in magnitude, 241 after offset) must never reach these kernels
//!   (`block_bytes` is `unreachable!` for IQ4_XS). The i32 partial sums `sum(c . q)` over each
//!   16-value group then equal the reference's.
//! * The f32 chain is replayed in the reference's order: `f = fma(s, a[g], f)`,
//!   `f = fma(B, b[g], f)` for g = 0..16, then `acc += f * d[b]` per block, blocks in order.
//!
//! The chain uses [`fmaf_sw`], a vector replica of the scalar reference's `f32::mul_add`: the
//! hardware `vfmadd` where `mul_add` is a correctly rounded FMA (glibc, MSVC, `+fma` builds), and
//! on windows-gnu the C runtime's software `fmaf` (Dekker split into 13-bit halves), because that
//! is what the scalar reference's `f32::mul_add`
//! compiles to on this target (mingw-w64's `fmaf` is not correctly rounded and differs from a
//! hardware FMA on ~23% of inputs). `avail()` checks that the platform's `f32::mul_add` really
//! matches this emulation on fixed inputs; where it does not, these kernels are not used and
//! the scalar path runs instead (so results are always the scalar path's bits).
use crate::iq_tables::{IQ1S_GRID_U, IQ2XXS_GRID, KSIGNS_IQ2XS};
use cautreo_tensor::f16_to_f32;
use cautreo_tensor::iq::{IQ2XS_GRID, IQ3S_GRID, KVALUES_IQ4NL};
use cautreo_tensor::DType;
use std::arch::x86_64::*;

/// Rows per tile (one f32 lane per row).
pub const TILE: usize = 8;

/// Per-block scales of one tile in row-vector layout: `a[b][g][i]`, `b[b][g][i]`.
/// `ah`/`al` and `bh`/`bl` hold the IQ1_S fast-path splits of `a` and `b` (top 10 mantissa
/// bits / remainder), in layout `[b][ib][i]` with one vector covering both groups of `ib`.
pub struct Scratch {
    pub(crate) a: Vec<f32>,
    pub(crate) b: Vec<f32>,
    pub(crate) ah: Vec<f32>,
    pub(crate) al: Vec<f32>,
    pub(crate) bh: Vec<f32>,
    pub(crate) bl: Vec<f32>,
}

impl Scratch {
    fn new(nb: usize) -> Self {
        let n = nb * 16 * TILE;
        Self {
            a: vec![0f32; n],
            b: vec![0f32; n],
            ah: vec![0f32; n],
            al: vec![0f32; n],
            bh: vec![0f32; n],
            bl: vec![0f32; n],
        }
    }

    fn ensure(&mut self, nb: usize) {
        let n = nb * 16 * TILE;
        if self.a.len() < n {
            self.a.resize(n, 0.0);
            self.b.resize(n, 0.0);
            self.ah.resize(n, 0.0);
            self.al.resize(n, 0.0);
            self.bh.resize(n, 0.0);
            self.bl.resize(n, 0.0);
        }
    }
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Option<Scratch>> = const { std::cell::RefCell::new(None) };
}

/// Runs `f` with a thread-local scratch buffer sized for `nb` blocks per row.
pub fn with_scratch<R>(nb: usize, f: impl FnOnce(&mut Scratch) -> R) -> R {
    SCRATCH.with(|c| {
        let mut g = c.borrow_mut();
        let sc = g.get_or_insert_with(|| Scratch::new(nb));
        sc.ensure(nb);
        f(sc)
    })
}

/// True when these kernels may run: AVX2 detected, not disabled by env, and the platform's
/// scalar `f32::mul_add` matches the software FMA this module replays (Dekker split, as
/// mingw-w64's libm `fmaf` does). Where the platform's `mul_add` is a correctly rounded
/// hardware FMA instead, these kernels are not used and the scalar path runs, so the numbers
/// are always the scalar path's bits.
pub fn avail() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| {
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && std::env::var_os("CAUTREO_IQ_AVX2").as_deref() != Some(std::ffi::OsStr::new("0"))
            // SAFETY: avx2 detected just above.
            && unsafe { sw_check() }
    })
}

/// Per-type block bytes.
pub(crate) fn block_bytes(dt: DType) -> usize {
    match dt {
        DType::IQ1S => 50,
        DType::IQ1M => 56,
        DType::IQ2XXS => 66,
        DType::IQ2XS => 74,
        DType::IQ3S => 110,
        _ => unreachable!("not an AVX2 IQ type"),
    }
}

/// Byte masks for the 8 sign bits of a `ksigns_iq2xs` entry (0xFF where the sign bit is set).
const fn sign_masks() -> [u64; 256] {
    let mut t = [0u64; 256];
    let mut i = 0;
    while i < 256 {
        let mut m = 0u64;
        let mut j = 0;
        while j < 8 {
            if i & (1 << j) != 0 {
                m |= 0xFFu64 << (8 * j);
            }
            j += 1;
        }
        t[i] = m;
        i += 1;
    }
    t
}
static SIGN_MASK: [u64; 256] = sign_masks();

/// `SIGN_MASK[KSIGNS_IQ2XS[i]]`: the 8 sign bytes of sign code `i` as one u64, so a sign
/// lookup is a single load instead of two dependent ones.
const fn sign64() -> [u64; 128] {
    let mut t = [0u64; 128];
    let mut i = 0;
    while i < 128 {
        let m = sign_masks()[KSIGNS_IQ2XS[i] as usize];
        t[i] = m;
        i += 1;
    }
    t
}
static SIGN64: [u64; 128] = sign64();

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn f16_at(p: *const u8) -> f32 {
    // SAFETY: caller guarantees two readable bytes at `p`.
    f16_to_f32(u16::from_le_bytes(unsafe { [*p, *p.add(1)] }))
}

/// 8x8 f32 transpose: row i of the result is column i of the input.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn transpose8(m: [__m256; 8]) -> [__m256; 8] {
    let t0 = _mm256_unpacklo_ps(m[0], m[1]);
    let t1 = _mm256_unpackhi_ps(m[0], m[1]);
    let t2 = _mm256_unpacklo_ps(m[2], m[3]);
    let t3 = _mm256_unpackhi_ps(m[2], m[3]);
    let t4 = _mm256_unpacklo_ps(m[4], m[5]);
    let t5 = _mm256_unpackhi_ps(m[4], m[5]);
    let t6 = _mm256_unpacklo_ps(m[6], m[7]);
    let t7 = _mm256_unpackhi_ps(m[6], m[7]);
    let s0 = _mm256_shuffle_ps::<0x44>(t0, t2);
    let s1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
    let s2 = _mm256_shuffle_ps::<0x44>(t1, t3);
    let s3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
    let s4 = _mm256_shuffle_ps::<0x44>(t4, t6);
    let s5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
    let s6 = _mm256_shuffle_ps::<0x44>(t5, t7);
    let s7 = _mm256_shuffle_ps::<0xEE>(t5, t7);
    [
        _mm256_permute2f128_ps::<0x20>(s0, s4),
        _mm256_permute2f128_ps::<0x20>(s1, s5),
        _mm256_permute2f128_ps::<0x20>(s2, s6),
        _mm256_permute2f128_ps::<0x20>(s3, s7),
        _mm256_permute2f128_ps::<0x31>(s0, s4),
        _mm256_permute2f128_ps::<0x31>(s1, s5),
        _mm256_permute2f128_ps::<0x31>(s2, s6),
        _mm256_permute2f128_ps::<0x31>(s3, s7),
    ]
}

/// Vector replica of the platform's scalar `f32::mul_add`. Where that is a correctly rounded FMA
/// (glibc, MSVC UCRT, any build with the `fma` target feature) it is the hardware `vfmadd`.
#[cfg(not(all(windows, target_env = "gnu")))]
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn fmaf_sw(x: __m256, y: __m256, z: __m256) -> __m256 {
    _mm256_fmadd_ps(x, y, z)
}

/// mingw-w64: `f32::mul_add` is the library's software `fmaf`. Split `x` and `y` into a high
/// part (top 10 mantissa bits) and a low part, then sum the pieces in the library's order; every
/// step is a separate rounded f32 operation (Rust never contracts mul+add on its own).
#[cfg(all(windows, target_env = "gnu"))]
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn fmaf_sw(x: __m256, y: __m256, z: __m256) -> __m256 {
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
    // Inf/NaN: the library returns the plainly rounded result.
    let absr = _mm256_andnot_ps(_mm256_set1_ps(-0.0), r);
    let nle = _mm256_cmp_ps::<_CMP_NLE_UQ>(absr, _mm256_set1_ps(f32::MAX));
    _mm256_blendv_ps(res, r, nle)
}

/// `#[inline(never)]` so it is compiled without an `fma` target feature, as `iq::dot_ref` is.
#[inline(never)]
fn mul_add_platform(x: f32, y: f32, z: f32) -> f32 {
    x.mul_add(y, z)
}

/// Compares [`fmaf_sw`] against the platform's `f32::mul_add` bit for bit on fixed inputs.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn sw_check() -> bool {
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    for _ in 0..16 {
        let mut xs = [0f32; 8];
        let mut ys = [0f32; 8];
        let mut zs = [0f32; 8];
        for i in 0..8 {
            let u = |v: u64| (v >> 40) as f32 / (1u64 << 24) as f32;
            xs[i] = u(next()) * 20.0 - 10.0;
            ys[i] = u(next()) * 0.5 - 0.25;
            zs[i] = u(next()) * 100.0 - 50.0;
        }
        // SAFETY: 8 readable floats in each array.
        let v = unsafe {
            fmaf_sw(
                _mm256_loadu_ps(xs.as_ptr()),
                _mm256_loadu_ps(ys.as_ptr()),
                _mm256_loadu_ps(zs.as_ptr()),
            )
        };
        let mut got = [0f32; 8];
        // SAFETY: 8 writable floats.
        unsafe { _mm256_storeu_ps(got.as_mut_ptr(), v) };
        for i in 0..8 {
            if got[i].to_bits() != mul_add_platform(xs[i], ys[i], zs[i]).to_bits() {
                return false;
            }
        }
    }
    true
}

// ------------------------------------------------------------------ scales (a, b)

#[target_feature(enable = "avx2,fma")]
unsafe fn ab_iq1s(blk: *const u8, a: &mut [f32; 16], b: &mut [f32; 16]) {
    // SAFETY: 50-byte block.
    unsafe {
        let d = f16_at(blk);
        for ib in 0..8 {
            let qh = u16::from_le_bytes([*blk.add(34 + 2 * ib), *blk.add(35 + 2 * ib)]) as usize;
            let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
            let delta = if qh & 0x8000 != 0 { -0.125f32 } else { 0.125 };
            a[2 * ib] = dl;
            a[2 * ib + 1] = dl;
            b[2 * ib] = dl * (delta - 1.0);
            b[2 * ib + 1] = dl * (delta - 1.0);
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn ab_iq1m(blk: *const u8, a: &mut [f32; 16], b: &mut [f32; 16]) {
    // SAFETY: 56-byte block; the f16 scale lives in the top nibbles of the four scale u16s.
    unsafe {
        let sc = blk.add(48);
        let w16 = |i: usize| u16::from_le_bytes([*sc.add(2 * i), *sc.add(2 * i + 1)]);
        let s16 =
            (w16(0) >> 12) | ((w16(1) >> 8) & 0x00f0) | ((w16(2) >> 4) & 0x0f00) | (w16(3) & 0xf000);
        let d = f16_to_f32(s16);
        for ib in 0..8 {
            let w = w16(ib / 2);
            let dl1 = d * (2 * ((w >> (6 * (ib % 2))) & 7) as i32 + 1) as f32;
            let dl2 = d * (2 * ((w >> (6 * (ib % 2) + 3)) & 7) as i32 + 1) as f32;
            a[2 * ib] = dl1 / 8.0;
            a[2 * ib + 1] = dl2 / 8.0;
            b[2 * ib] = -9.0 * dl1 / 8.0;
            b[2 * ib + 1] = -9.0 * dl2 / 8.0;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn ab_iq2xxs(blk: *const u8, a: &mut [f32; 16], b: &mut [f32; 16]) {
    // SAFETY: 66-byte block.
    unsafe {
        let d = f16_at(blk);
        for ib in 0..8 {
            let o = blk.add(2 + 8 * ib);
            let a1 = (o.add(4) as *const u32).read_unaligned();
            let db = d * (0.5 + (a1 >> 28) as f32) * 0.25;
            a[2 * ib] = db;
            a[2 * ib + 1] = db;
            b[2 * ib] = -64.0 * db;
            b[2 * ib + 1] = -64.0 * db;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn ab_iq2xs(blk: *const u8, a: &mut [f32; 16], b: &mut [f32; 16]) {
    // SAFETY: 74-byte block.
    unsafe {
        let d = f16_at(blk);
        let sc = blk.add(66);
        for ib in 0..8 {
            let s = *sc.add(ib);
            let db0 = d * (0.5 + (s & 0xf) as f32) * 0.25;
            let db1 = d * (0.5 + (s >> 4) as f32) * 0.25;
            a[2 * ib] = db0;
            a[2 * ib + 1] = db1;
            b[2 * ib] = -64.0 * db0;
            b[2 * ib + 1] = -64.0 * db1;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn ab_iq3s(blk: *const u8, a: &mut [f32; 16], b: &mut [f32; 16]) {
    // SAFETY: 110-byte block: f16 d, 64 grid bytes, 8 high-bit bytes, 32 sign bytes, 4 scale
    // bytes. Groups are 16 values: group 4*pair + 2*half + j shares db of (pair, half).
    unsafe {
        let d = f16_at(blk);
        let sc = blk.add(106);
        for pair in 0..4 {
            let s = *sc.add(pair);
            for half in 0..2 {
                let nib = if half == 0 { s & 0xf } else { s >> 4 };
                let db = d * (1 + 2 * nib as i32) as f32;
                a[4 * pair + 2 * half] = db;
                a[4 * pair + 2 * half + 1] = db;
                b[4 * pair + 2 * half] = -64.0 * db;
                b[4 * pair + 2 * half + 1] = -64.0 * db;
            }
        }
    }
}

/// Unpacks the per-block scales of `nb` blocks of a tile of 8 rows into `sc` (transposed so each
/// 8-lane vector holds one group of the 8 rows).
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn unpack_scales(dt: DType, rows: [*const u8; TILE], nb: usize, sc: &mut Scratch) {
    let bb = block_bytes(dt);
    // SAFETY: the caller guarantees `nb` blocks of `dt` at every row pointer; the scratch holds
    // `nb * 16 * TILE` scales.
    unsafe {
        let ap = sc.a.as_mut_ptr();
        let bp = sc.b.as_mut_ptr();
        for b in 0..nb {
            let mut ar = [[0f32; 16]; TILE];
            let mut br = [[0f32; 16]; TILE];
            for i in 0..TILE {
                let blk = rows[i].add(bb * b);
                match dt {
                    DType::IQ1S => ab_iq1s(blk, &mut ar[i], &mut br[i]),
                    DType::IQ1M => ab_iq1m(blk, &mut ar[i], &mut br[i]),
                    DType::IQ2XXS => ab_iq2xxs(blk, &mut ar[i], &mut br[i]),
                    DType::IQ3S => ab_iq3s(blk, &mut ar[i], &mut br[i]),
                    _ => ab_iq2xs(blk, &mut ar[i], &mut br[i]),
                }
            }
            for half in 0..2 {
                let mut ma = [_mm256_setzero_ps(); TILE];
                let mut mb = [_mm256_setzero_ps(); TILE];
                for i in 0..TILE {
                    ma[i] = _mm256_loadu_ps(ar[i].as_ptr().add(8 * half));
                    mb[i] = _mm256_loadu_ps(br[i].as_ptr().add(8 * half));
                }
                let ta = transpose8(ma);
                let tb = transpose8(mb);
                for g in 0..TILE {
                    let o = (b * 16 + 8 * half + g) * TILE;
                    _mm256_storeu_ps(ap.add(o), ta[g]);
                    _mm256_storeu_ps(bp.add(o), tb[g]);
                }
            }
        }
    }
}

// ------------------------------------------------------------------ codes -> group sums
// The per-token kernels below are kept as the reference the pre-decode paths are tested
// against; production code calls `tile_rows_pre` / `iq_tile_rows_pre` only.

/// Reduces the 32 codes `c` (unsigned) against 32 activations `x` (signed) to the two 16-value
/// group sums written at `out[0]` and `out[1]`.
#[allow(dead_code)]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn sum32(c: __m256i, x: __m256i, out: *mut i32) {
    // SAFETY: `out` has 2 writable i32 (the caller passes a 16-entry array indexed by 2*ib).
    unsafe {
        let m = _mm256_madd_epi16(_mm256_maddubs_epi16(c, x), _mm256_set1_epi16(1));
        let lo = _mm256_castsi256_si128(m);
        let hi = _mm256_extracti128_si256::<1>(m);
        let h = _mm_hadd_epi32(_mm_hadd_epi32(lo, hi), _mm_setzero_si128());
        _mm_storel_epi64(out as *mut __m128i, h);
    }
}

/// IQ1_S: 16 group sums of one row's block against that block's activations `qb`.
#[allow(dead_code)]
#[target_feature(enable = "avx2,fma")]
unsafe fn sums_iq1s(blk: *const u8, qb: *const i8, out: *mut i32) {
    // SAFETY: 50-byte block, 256 readable activations, 16 writable i32.
    unsafe {
        let qs = blk.add(2);
        let qh = blk.add(34);
        for ib in 0..8 {
            let qhi = u16::from_le_bytes([*qh.add(2 * ib), *qh.add(2 * ib + 1)]) as i32;
            let q4 = (qs.add(4 * ib) as *const u32).read_unaligned();
            let lo = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(q4 as i32));
            let sh = _mm_srlv_epi32(_mm_set1_epi32(qhi), _mm_setr_epi32(0, 3, 6, 9));
            let hi = _mm_slli_epi32::<8>(_mm_and_si128(sh, _mm_set1_epi32(7)));
            let ix = _mm_or_si128(lo, hi);
            let g = crate::vnni::iq1s_codes_from_index(ix);
            sum32(g, _mm256_loadu_si256(qb.add(32 * ib) as *const __m256i), out.add(2 * ib));
        }
    }
}

/// IQ1_M: codes are `8 * grid + 1 + sgn` (grid bytes are offset by +1 in the table).
#[allow(dead_code)]
#[target_feature(enable = "avx2,fma")]
unsafe fn sums_iq1m(blk: *const u8, qb: *const i8, out: *mut i32) {
    let grid = IQ1S_GRID_U.as_ptr() as *const i64;
    let two = 0x0202_0202_0202_0202i64;
    // SAFETY: 56-byte block, 256 readable activations, 16 writable i32.
    unsafe {
        let qs = blk;
        let qh = blk.add(32);
        for ib in 0..8 {
            let q0 = *qh.add(2 * ib) as i32;
            let q1 = *qh.add(2 * ib + 1) as i32;
            let q4 = (qs.add(4 * ib) as *const u32).read_unaligned();
            let lo = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(q4 as i32));
            let qq = _mm_setr_epi32(q0, q0, q1, q1);
            let hi = _mm_and_si128(
                _mm_sllv_epi32(qq, _mm_setr_epi32(8, 4, 8, 4)),
                _mm_set1_epi32(0x700),
            );
            let ix = _mm_or_si128(lo, hi);
            let g = _mm256_i32gather_epi64::<8>(grid, ix);
            let off = _mm256_set_epi64x(
                if q1 & 0x80 != 0 { 0 } else { two },
                if q1 & 0x08 != 0 { 0 } else { two },
                if q0 & 0x80 != 0 { 0 } else { two },
                if q0 & 0x08 != 0 { 0 } else { two },
            );
            let c = _mm256_add_epi8(_mm256_slli_epi16::<3>(g), off);
            sum32(c, _mm256_loadu_si256(qb.add(32 * ib) as *const __m256i), out.add(2 * ib));
        }
    }
}

/// IQ2_XXS: grid magnitudes as `64 + v`, per-weight signs applied to the codes.
#[allow(dead_code)]
#[target_feature(enable = "avx2,fma")]
unsafe fn sums_iq2xxs(blk: *const u8, qb: *const i8, out: *mut i32) {
    let grid = IQ2XXS_GRID.as_ptr() as *const i64;
    let c64 = _mm256_set1_epi8(64);
    // SAFETY: 66-byte block, 256 readable activations, 16 writable i32.
    unsafe {
        for ib in 0..8 {
            let o = blk.add(2 + 8 * ib);
            let a0 = (o as *const u32).read_unaligned();
            let a1 = (o.add(4) as *const u32).read_unaligned();
            let ix = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(a0 as i32));
            let g = _mm256_i32gather_epi64::<8>(grid, ix);
            let sm = _mm256_set_epi64x(
                SIGN64[((a1 >> 21) & 127) as usize] as i64,
                SIGN64[((a1 >> 14) & 127) as usize] as i64,
                SIGN64[((a1 >> 7) & 127) as usize] as i64,
                SIGN64[(a1 & 127) as usize] as i64,
            );
            let no_sign = _mm256_cmpeq_epi8(_mm256_and_si256(g, sm), _mm256_setzero_si256());
            let c = _mm256_blendv_epi8(_mm256_sub_epi8(c64, g), _mm256_add_epi8(c64, g), no_sign);
            sum32(c, _mm256_loadu_si256(qb.add(32 * ib) as *const __m256i), out.add(2 * ib));
        }
    }
}

/// IQ2_XS: 9-bit grid index + 7-bit sign code per 8 values.
#[allow(dead_code)]
#[target_feature(enable = "avx2,fma")]
unsafe fn sums_iq2xs(blk: *const u8, qb: *const i8, out: *mut i32) {
    let grid = IQ2XS_GRID.as_ptr() as *const i64;
    let c64 = _mm256_set1_epi8(64);
    // SAFETY: 74-byte block, 256 readable activations, 16 writable i32.
    unsafe {
        let qs = blk.add(2);
        for ib in 0..8 {
            let q4 = _mm_loadl_epi64(qs.add(8 * ib) as *const __m128i);
            let q16 = _mm_cvtepu16_epi32(q4);
            let ix = _mm_and_si128(q16, _mm_set1_epi32(511));
            let g = _mm256_i32gather_epi64::<8>(grid, ix);
            let sgn = _mm_srli_epi32::<9>(q16);
            let mut sa = [0i32; 4];
            _mm_storeu_si128(sa.as_mut_ptr() as *mut __m128i, sgn);
            let sm = _mm256_set_epi64x(
                SIGN64[sa[3] as usize] as i64,
                SIGN64[sa[2] as usize] as i64,
                SIGN64[sa[1] as usize] as i64,
                SIGN64[sa[0] as usize] as i64,
            );
            let no_sign = _mm256_cmpeq_epi8(_mm256_and_si256(g, sm), _mm256_setzero_si256());
            let c = _mm256_blendv_epi8(_mm256_sub_epi8(c64, g), _mm256_add_epi8(c64, g), no_sign);
            sum32(c, _mm256_loadu_si256(qb.add(32 * ib) as *const __m256i), out.add(2 * ib));
        }
    }
}

/// IQ3_S: 9-bit grid index per 8 values, 4 sign bytes per 32 values.
#[allow(dead_code)]
#[target_feature(enable = "avx2,fma")]
unsafe fn sums_iq3s(blk: *const u8, qb: *const i8, out: *mut i32) {
    let grid = IQ3S_GRID.as_ptr() as *const i32;
    let c64 = _mm256_set1_epi8(64);
    let bitv = _mm_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128);
    // SAFETY: 110-byte block, 256 readable activations, 16 writable i32.
    unsafe {
        for ib in 0..8 {
            let qb8 = _mm_loadl_epi64(blk.add(2 + 8 * ib) as *const __m128i);
            let q16 = _mm_cvtepu8_epi16(qb8);
            let hb = _mm_set1_epi16(*blk.add(66 + ib) as i16);
            let hi = _mm_and_si128(_mm_cmpeq_epi16(_mm_and_si128(hb, bitv), bitv), _mm_set1_epi16(256));
            let ix = _mm256_cvtepu16_epi32(_mm_or_si128(q16, hi));
            let g = _mm256_i32gather_epi32::<4>(grid, ix);
            let sb = (blk.add(74 + 4 * ib) as *const u32).read_unaligned();
            let sm = _mm256_set_epi64x(
                SIGN_MASK[(sb >> 24) as usize] as i64,
                SIGN_MASK[((sb >> 16) & 255) as usize] as i64,
                SIGN_MASK[((sb >> 8) & 255) as usize] as i64,
                SIGN_MASK[(sb & 255) as usize] as i64,
            );
            let no_sign = _mm256_cmpeq_epi8(_mm256_and_si256(g, sm), _mm256_setzero_si256());
            let c = _mm256_blendv_epi8(_mm256_sub_epi8(c64, g), _mm256_add_epi8(c64, g), no_sign);
            sum32(c, _mm256_loadu_si256(qb.add(32 * ib) as *const __m256i), out.add(2 * ib));
        }
    }
}

/// The 16 group sums of block `b` of the tile against one token, as 16 row vectors.
#[allow(dead_code)]
#[target_feature(enable = "avx2,fma")]
unsafe fn block_group_sums(
    dt: DType,
    rows: [*const u8; TILE],
    b: usize,
    qb: *const i8,
    out: *mut __m256,
) {
    let bb = block_bytes(dt);
    // SAFETY: each row pointer has `b` blocks; `qb` is 256 activations; `out` has 16 slots.
    unsafe {
        let mut sv = [[0i32; 16]; TILE];
        for i in 0..TILE {
            let blk = rows[i].add(bb * b);
            match dt {
                DType::IQ1S => sums_iq1s(blk, qb, sv[i].as_mut_ptr()),
                DType::IQ1M => sums_iq1m(blk, qb, sv[i].as_mut_ptr()),
                DType::IQ2XXS => sums_iq2xxs(blk, qb, sv[i].as_mut_ptr()),
                DType::IQ3S => sums_iq3s(blk, qb, sv[i].as_mut_ptr()),
                _ => sums_iq2xs(blk, qb, sv[i].as_mut_ptr()),
            }
        }
        for half in 0..2 {
            let mut m = [_mm256_setzero_ps(); TILE];
            for i in 0..TILE {
                m[i] = _mm256_castsi256_ps(_mm256_loadu_si256(
                    sv[i].as_ptr().add(8 * half) as *const __m256i,
                ));
            }
            let t = transpose8(m);
            for g in 0..TILE {
                *out.add(8 * half + g) = _mm256_cvtepi32_ps(_mm256_castps_si256(t[g]));
            }
        }
    }
}

// ------------------------------------------------------------------ dot

/// The 32 unsigned codes for values `32*ib .. 32*ib+32` of one row's block `blk`, one byte
/// per value, four values per 32-bit lane (the same bytes the scalar `unpack` writes into
/// `Unp::c`).
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn codes32(dt: DType, blk: *const u8, ib: usize) -> __m256i {
    match dt {
        DType::IQ1S => {
            // SAFETY: 50-byte block, `ib` < 8.
            unsafe {
                let qs = blk.add(2);
                let qh = blk.add(34);
                let qhi = u16::from_le_bytes([*qh.add(2 * ib), *qh.add(2 * ib + 1)]) as i32;
                let q4 = (qs.add(4 * ib) as *const u32).read_unaligned();
                let lo = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(q4 as i32));
                let sh = _mm_srlv_epi32(_mm_set1_epi32(qhi), _mm_setr_epi32(0, 3, 6, 9));
                let hi = _mm_slli_epi32::<8>(_mm_and_si128(sh, _mm_set1_epi32(7)));
                let ix = _mm_or_si128(lo, hi);
                crate::vnni::iq1s_codes_from_index(ix)
            }
        }
        DType::IQ1M => {
            let grid = IQ1S_GRID_U.as_ptr() as *const i64;
            let two = 0x0202_0202_0202_0202i64;
            // SAFETY: 56-byte block, `ib` < 8.
            unsafe {
                let qs = blk;
                let qh = blk.add(32);
                let q0 = *qh.add(2 * ib) as i32;
                let q1 = *qh.add(2 * ib + 1) as i32;
                let q4 = (qs.add(4 * ib) as *const u32).read_unaligned();
                let lo = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(q4 as i32));
                let qq = _mm_setr_epi32(q0, q0, q1, q1);
                let hi = _mm_and_si128(
                    _mm_sllv_epi32(qq, _mm_setr_epi32(8, 4, 8, 4)),
                    _mm_set1_epi32(0x700),
                );
                let ix = _mm_or_si128(lo, hi);
                let g = _mm256_i32gather_epi64::<8>(grid, ix);
                let off = _mm256_set_epi64x(
                    if q1 & 0x80 != 0 { 0 } else { two },
                    if q1 & 0x08 != 0 { 0 } else { two },
                    if q0 & 0x80 != 0 { 0 } else { two },
                    if q0 & 0x08 != 0 { 0 } else { two },
                );
                _mm256_add_epi8(_mm256_slli_epi16::<3>(g), off)
            }
        }
        DType::IQ2XXS => {
            let c64 = _mm256_set1_epi8(64);
            // SAFETY: 66-byte block, `ib` < 8.
            unsafe {
                let o = blk.add(2 + 8 * ib);
                let a0 = (o as *const u32).read_unaligned();
                let a1 = (o.add(4) as *const u32).read_unaligned();
                // 4 direct table loads: faster than a gather on this CPU (the grid is 2 KB, L1-hot)
                let b0 = a0 as u64;
                let g = _mm256_set_epi64x(
                    IQ2XXS_GRID[((b0 >> 24) & 255) as usize] as i64,
                    IQ2XXS_GRID[((b0 >> 16) & 255) as usize] as i64,
                    IQ2XXS_GRID[((b0 >> 8) & 255) as usize] as i64,
                    IQ2XXS_GRID[(b0 & 255) as usize] as i64,
                );
                let sm = _mm256_set_epi64x(
                    SIGN64[((a1 >> 21) & 127) as usize] as i64,
                    SIGN64[((a1 >> 14) & 127) as usize] as i64,
                    SIGN64[((a1 >> 7) & 127) as usize] as i64,
                    SIGN64[(a1 & 127) as usize] as i64,
                );
                let no_sign = _mm256_cmpeq_epi8(_mm256_and_si256(g, sm), _mm256_setzero_si256());
                _mm256_blendv_epi8(_mm256_sub_epi8(c64, g), _mm256_add_epi8(c64, g), no_sign)
            }
        }
        DType::IQ3S => {
            let c64 = _mm256_set1_epi8(64);
            // SAFETY: 110-byte block, `ib` < 8; qb has 8 index bytes, qh 1 high-bit byte per ib,
            // signs 4 bytes per ib.
            unsafe {
                let qb = _mm_loadl_epi64(blk.add(2 + 8 * ib) as *const __m128i);
                let q16 = _mm_cvtepu8_epi16(qb);
                let hb = _mm_set1_epi16(*blk.add(66 + ib) as i16);
                let bitv = _mm_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128);
                let hi = _mm_and_si128(_mm_cmpeq_epi16(_mm_and_si128(hb, bitv), bitv), _mm_set1_epi16(256));
                let ix = _mm256_cvtepu16_epi32(_mm_or_si128(q16, hi));
                let grid = IQ3S_GRID.as_ptr() as *const i32;
                let g = _mm256_i32gather_epi32::<4>(grid, ix);
                let sb = (blk.add(74 + 4 * ib) as *const u32).read_unaligned();
                let sm = _mm256_set_epi64x(
                    SIGN_MASK[(sb >> 24) as usize] as i64,
                    SIGN_MASK[((sb >> 16) & 255) as usize] as i64,
                    SIGN_MASK[((sb >> 8) & 255) as usize] as i64,
                    SIGN_MASK[(sb & 255) as usize] as i64,
                );
                let no_sign = _mm256_cmpeq_epi8(_mm256_and_si256(g, sm), _mm256_setzero_si256());
                _mm256_blendv_epi8(_mm256_sub_epi8(c64, g), _mm256_add_epi8(c64, g), no_sign)
            }
        }
        _ => {
            let grid = IQ2XS_GRID.as_ptr() as *const i64;
            let c64 = _mm256_set1_epi8(64);
            // SAFETY: 74-byte block, `ib` < 8.
            unsafe {
                let qs = blk.add(2);
                let q4 = _mm_loadl_epi64(qs.add(8 * ib) as *const __m128i);
                let q16 = _mm_cvtepu16_epi32(q4);
                let ix = _mm_and_si128(q16, _mm_set1_epi32(511));
                let g = _mm256_i32gather_epi64::<8>(grid, ix);
                let sgn = _mm_srli_epi32::<9>(q16);
                let mut sa = [0i32; 4];
                _mm_storeu_si128(sa.as_mut_ptr() as *mut __m128i, sgn);
                let sm = _mm256_set_epi64x(
                    SIGN64[sa[3] as usize] as i64,
                    SIGN64[sa[2] as usize] as i64,
                    SIGN64[sa[1] as usize] as i64,
                    SIGN64[sa[0] as usize] as i64,
                );
                let no_sign = _mm256_cmpeq_epi8(_mm256_and_si256(g, sm), _mm256_setzero_si256());
                _mm256_blendv_epi8(_mm256_sub_epi8(c64, g), _mm256_add_epi8(c64, g), no_sign)
            }
        }
    }
}

/// Dot of one token against the tile in `sc`; lane i = row i (8 lanes).
///
/// Blocks are processed in groups of 4: each block keeps its own fully sequential
/// `fma(s, a, f); fma(B, b, f)` chain (x16), and the 4 blocks' chains interleave so the software
/// FMA's latency is hidden; the per-block results are then added to the accumulator in ascending
/// block order, exactly as the scalar reference does.
#[allow(dead_code)]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_tile(
    dt: DType,
    rows: [*const u8; TILE],
    nb: usize,
    sc: &Scratch,
    q: *const i8,
    d: *const f32,
    bs16: *const i16,
) -> __m256 {
    const CH: usize = 4;
    let mut acc = _mm256_setzero_ps();
    // SAFETY: the caller guarantees `nb` blocks per row, `q` nb*256 activations, `d` nb scales
    // and `bs16` nb*16 sums; `sc` holds the matching `nb` blocks of scales.
    unsafe {
        let mut b = 0;
        while b < nb {
            let m = CH.min(nb - b);
            let mut gs = [[_mm256_setzero_ps(); 16]; CH];
            for k in 0..m {
                block_group_sums(dt, rows, b + k, q.add(256 * (b + k)), gs[k].as_mut_ptr());
            }
            let mut f = [_mm256_setzero_ps(); CH];
            for g in 0..16 {
                for k in 0..m {
                    let o = ((b + k) * 16 + g) * TILE;
                    let av = _mm256_loadu_ps(sc.a.as_ptr().add(o));
                    let bv = _mm256_loadu_ps(sc.b.as_ptr().add(o));
                    let bsv = _mm256_set1_ps(*bs16.add(16 * (b + k) + g) as f32);
                    f[k] = fmaf_sw(gs[k][g], av, f[k]);
                    f[k] = fmaf_sw(bsv, bv, f[k]);
                }
            }
            for k in 0..m {
                acc = _mm256_add_ps(acc, _mm256_mul_ps(f[k], _mm256_set1_ps(*d.add(b + k))));
            }
            b += m;
        }
    }
    acc
}

/// `G` tokens against the tile in `sc`; `acc[t]` lane i = row i.
///
/// For each block the tile's codes are gathered from the grid once, then transposed so each
/// 8-lane vector holds one 4-value group of all 8 rows (`out[g]` lane i = row i, bytes 4g..4g+3);
/// every token dots its own activations against those shared vectors (`vpmaddubsw` + `vpmaddwd`
/// gives the exact i32 sum of 4 weights times 4 activations for all 8 rows, so four vectors sum
/// to a 16-value group). Each token keeps its own chain
/// `f = fma(s_g, a_g, f); f = fma(B_g, b_g, f)` for g = 0..16 and `acc += f * d[b]` per block in
/// block order — bit-identical to the scalar reference and to the one-token kernel.
#[allow(dead_code)]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::needless_range_loop)]
unsafe fn dot_tile_g<const G: usize>(
    dt: DType,
    rows: [*const u8; TILE],
    nb: usize,
    sc: &Scratch,
    qs: [*const i8; G],
    ds: [*const f32; G],
    bss: [*const i16; G],
) -> [__m256; G] {
    let bb = block_bytes(dt);
    let ones = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_ps(); G];
    // SAFETY: the caller guarantees `nb` blocks per row, `q` nb*256 activations, `d` nb scales
    // and `bs16` nb*16 sums; `sc` holds the matching `nb` blocks of scales.
    unsafe {
        for b in 0..nb {
            for i in 0..TILE {
                let p = rows[i].wrapping_add((b + 2) * bb);
                _mm_prefetch(p as *const i8, _MM_HINT_T0);
            }
            let mut f = [_mm256_setzero_ps(); G];
            for ib in 0..8 {
                // shared: gather the codes of the 8 rows for this 32-value chunk and transpose
                // into 4-byte groups of all 8 rows
                let mut cv = [_mm256_setzero_si256(); TILE];
                for i in 0..TILE {
                    cv[i] = codes32(dt, rows[i].add(bb * b), ib);
                }
                let td = crate::kquant_avx2::transpose8_i32(cv);
                for sb in 0..2 {
                    let g = 2 * ib + sb;
                    let o = (b * 16 + g) * TILE;
                    let av = _mm256_loadu_ps(sc.a.as_ptr().add(o));
                    let bv = _mm256_loadu_ps(sc.b.as_ptr().add(o));
                    for t in 0..G {
                        let xq = qs[t].add(256 * b + 32 * ib + 16 * sb) as *const i32;
                        let mut s = [_mm256_setzero_si256(); 4];
                        for j in 0..4 {
                            let xd = _mm256_set1_epi32(xq.add(j).read_unaligned());
                            s[j] = _mm256_madd_epi16(
                                _mm256_maddubs_epi16(td[4 * sb + j], xd),
                                ones,
                            );
                        }
                        let sum = _mm256_add_epi32(
                            _mm256_add_epi32(s[0], s[1]),
                            _mm256_add_epi32(s[2], s[3]),
                        );
                        let bsv = _mm256_set1_ps(*bss[t].add(16 * b + g) as f32);
                        f[t] = fmaf_sw(_mm256_cvtepi32_ps(sum), av, f[t]);
                        f[t] = fmaf_sw(bsv, bv, f[t]);
                    }
                }
            }
            for t in 0..G {
                acc[t] = _mm256_add_ps(acc[t], _mm256_mul_ps(f[t], _mm256_set1_ps(*ds[t].add(b))));
            }
        }
    }
    acc
}

/// `out(t, i, y)` for a tile of `R` rows (`1..=TILE`) of an IQ type against `toks`, decoding
/// the tile's grid codes ONCE and reusing them for every token (the AVX2 path otherwise
/// re-decodes each 4-token group). Same arithmetic per token as [`tile_rows`]: each token
/// keeps its own `fma(s, a, f); fma(B, b, f)` chain and `acc += f * d[b]` per block, so the
/// values are bit-identical to the one-token path.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn tile_rows_pre<const R: usize>(
    dt: DType,
    rows: [*const u8; R],
    nb: usize,
    toks: &[(*const i8, *const f32, *const i16)],
    out: &mut dyn FnMut(usize, usize, f32),
    sc: &mut Scratch,
) {
    use std::arch::x86_64::*;
    assert!(R >= 1 && R <= TILE);
    let mut r8 = [rows[R - 1]; TILE];
    for i in 0..R {
        r8[i] = rows[i];
    }
    // SAFETY: caller guarantees `nb` blocks of `dt` at each row pointer.
    unsafe { unpack_scales(dt, r8, nb, sc) };
    let bb = block_bytes(dt);
    // Pre-decoded codes: `code[(b * 64 + g4) * TILE + r]` = the 4 code bytes of values
    // `4 * g4 .. 4 * g4 + 4` of row `r` in block `b` (the same bytes `codes32` returns,
    // transposed so one i32 lane is one row).
    let mut code: Vec<u32> = vec![0; nb * 64 * TILE];
    // SAFETY: every pointer is inside `r8[i]`'s `nb` blocks; `code` is sized for all blocks.
    unsafe {
        for b in 0..nb {
            for ib in 0..8 {
                let mut cv = [_mm256_setzero_si256(); TILE];
                for i in 0..TILE {
                    cv[i] = codes32(dt, r8[i].add(bb * b), ib);
                }
                let td = crate::kquant_avx2::transpose8_i32(cv);
                for sb in 0..2 {
                    let g4_base = (b * 64 + 4 * (2 * ib + sb)) * TILE;
                    for j in 0..4 {
                        _mm256_storeu_si256(
                            code.as_mut_ptr().add(g4_base + j * TILE) as *mut __m256i,
                            td[4 * sb + j],
                        );
                    }
                }
            }
        }
    }
    let ones = _mm256_set1_epi16(1);
    let cp = code.as_ptr();
    // SAFETY: every access stays inside `nb` blocks of `dt` at `r8[i]`, `nb` blocks of the
    // token's activations and scales, and `sc`'s `nb * 16 * TILE` entries.
    unsafe {
        for (t, (qt, dt_, bst)) in toks.iter().enumerate() {
            let mut acc = _mm256_setzero_ps();
            let (q, d, bs16) = (*qt, *dt_, *bst);
            for b in 0..nb {
                let mut f = _mm256_setzero_ps();
                for g in 0..16 {
                    let xq = q.add(256 * b + 16 * g) as *const i32;
                    let mut s = [_mm256_setzero_si256(); 4];
                    for j in 0..4 {
                        let xd = _mm256_set1_epi32(xq.add(j).read_unaligned());
                        let cv = _mm256_loadu_si256(cp.add((b * 64 + 4 * g + j) * TILE) as *const __m256i);
                        s[j] = _mm256_madd_epi16(_mm256_maddubs_epi16(cv, xd), ones);
                    }
                    let sum = _mm256_add_epi32(
                        _mm256_add_epi32(s[0], s[1]),
                        _mm256_add_epi32(s[2], s[3]),
                    );
                    let o = (b * 16 + g) * TILE;
                    let av = _mm256_loadu_ps(sc.a.as_ptr().add(o));
                    let bv = _mm256_loadu_ps(sc.b.as_ptr().add(o));
                    let bsv = _mm256_set1_ps(*bs16.add(16 * b + g) as f32);
                    f = fmaf_sw(_mm256_cvtepi32_ps(sum), av, f);
                    f = fmaf_sw(bsv, bv, f);
                }
                acc = _mm256_add_ps(acc, _mm256_mul_ps(f, _mm256_set1_ps(*d.add(b))));
            }
            let mut v = [0f32; TILE];
            _mm256_storeu_ps(v.as_mut_ptr(), acc);
            for (i, &val) in v.iter().enumerate().take(R) {
                out(t, i, val);
            }
        }
    }
}

/// `out(t, i, y)` for a tile of `R` rows (`1..=TILE`) against the tokens `toks`
/// (`(q, d, bs16)` per token); rows beyond `R` repeat the last row and are not reported.
/// Tokens go 4 (then 3 or 2, then 1) at a time so one tile's grid gathers and scale unpacking
/// serve the whole group; every token's values are exactly those of the one-token path.
#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn tile_rows<const R: usize>(
    dt: DType,
    rows: [*const u8; R],
    nb: usize,
    toks: &[(*const i8, *const f32, *const i16)],
    out: &mut dyn FnMut(usize, usize, f32),
    sc: &mut Scratch,
) {
    assert!(R >= 1 && R <= TILE);
    let mut r8 = [rows[R - 1]; TILE];
    for i in 0..R {
        r8[i] = rows[i];
    }
    // SAFETY: caller guarantees `nb` blocks of `dt` at each row pointer.
    unsafe { unpack_scales(dt, r8, nb, sc) };
    let mut t0 = 0;
    while t0 < toks.len() {
        let left = toks.len() - t0;
        let mut emit = |t0: usize, g: usize, accs: &[__m256; 4]| {
            for k in 0..g {
                let mut v = [0f32; TILE];
                // SAFETY: 8 writable floats.
                unsafe { _mm256_storeu_ps(v.as_mut_ptr(), accs[k]) };
                for (i, &val) in v.iter().enumerate().take(R) {
                    out(t0 + k, i, val);
                }
            }
        };
        let (g, accs) = match left {
            n if n >= 4 => {
                let sel = &toks[t0..t0 + 4];
                let qs = [sel[0].0, sel[1].0, sel[2].0, sel[3].0];
                let ds = [sel[0].1, sel[1].1, sel[2].1, sel[3].1];
                let bs = [sel[0].2, sel[1].2, sel[2].2, sel[3].2];
                // SAFETY: every token holds nb blocks of 256 i8, nb scales and nb*16 sums.
                let r = unsafe { dot_tile_g::<4>(dt, r8, nb, sc, qs, ds, bs) };
                let mut a = [_mm256_setzero_ps(); 4];
                for k in 0..4 {
                    a[k] = r[k];
                }
                (4, a)
            }
            n if n >= 3 => {
                let sel = &toks[t0..t0 + 3];
                let qs = [sel[0].0, sel[1].0, sel[2].0];
                let ds = [sel[0].1, sel[1].1, sel[2].1];
                let bs = [sel[0].2, sel[1].2, sel[2].2];
                // SAFETY: as above.
                let r = unsafe { dot_tile_g::<3>(dt, r8, nb, sc, qs, ds, bs) };
                let mut a = [_mm256_setzero_ps(); 4];
                for k in 0..3 {
                    a[k] = r[k];
                }
                (3, a)
            }
            n if n >= 2 => {
                let sel = &toks[t0..t0 + 2];
                let qs = [sel[0].0, sel[1].0];
                let ds = [sel[0].1, sel[1].1];
                let bs = [sel[0].2, sel[1].2];
                // SAFETY: as above.
                let r = unsafe { dot_tile_g::<2>(dt, r8, nb, sc, qs, ds, bs) };
                let mut a = [_mm256_setzero_ps(); 4];
                for k in 0..2 {
                    a[k] = r[k];
                }
                (2, a)
            }
            _ => {
                let sel = &toks[t0..t0 + 1];
                let qs = [sel[0].0];
                let ds = [sel[0].1];
                let bs = [sel[0].2];
                // SAFETY: as above.
                let r = unsafe { dot_tile(dt, r8, nb, sc, qs[0], ds[0], bs[0]) };
                let mut a = [_mm256_setzero_ps(); 4];
                a[0] = r;
                (1, a)
            }
        };
        emit(t0, g, &accs);
        t0 += g;
    }
}

// ------------------------------------------------------------------ IQ4_NL

/// Dequantises `nblk` IQ4_NL blocks (18 bytes each) to `nblk * 32` f32, bit-identical to
/// `cautreo_tensor::iq::dequant_iq4nl`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dequant_iq4nl(row: *const u8, out: *mut f32, nblk: usize) {
    // SAFETY: caller provides `nblk * 18` readable bytes at `row` and `nblk * 32` writable
    // floats at `out`.
    unsafe {
        let tv = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let mask = _mm_set1_epi8(0x0f);
        for i in 0..nblk {
            let blk = row.add(18 * i);
            let d = f16_at(blk);
            let q = _mm_loadu_si128(blk.add(2) as *const __m128i);
            let lo = _mm_shuffle_epi8(tv, _mm_and_si128(q, mask));
            let hi = _mm_shuffle_epi8(tv, _mm_and_si128(_mm_srli_epi16(q, 4), mask));
            let dv = _mm256_set1_ps(d);
            let o = out.add(32 * i);
            let l0 = _mm256_cvtepi8_epi32(lo);
            let l1 = _mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo));
            let h0 = _mm256_cvtepi8_epi32(hi);
            let h1 = _mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi));
            _mm256_storeu_ps(o, _mm256_mul_ps(_mm256_cvtepi32_ps(l0), dv));
            _mm256_storeu_ps(o.add(8), _mm256_mul_ps(_mm256_cvtepi32_ps(l1), dv));
            _mm256_storeu_ps(o.add(16), _mm256_mul_ps(_mm256_cvtepi32_ps(h0), dv));
            _mm256_storeu_ps(o.add(24), _mm256_mul_ps(_mm256_cvtepi32_ps(h1), dv));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iq::{dot_ref as ref_dot, unpack as ref_unpack, Unp};
    use crate::testkit::{random_weights, Rng};

    const TYPES: [DType; 5] = [DType::IQ1S, DType::IQ1M, DType::IQ2XXS, DType::IQ2XS, DType::IQ3S];

    fn q8_token(rng: &mut Rng, nb: usize) -> (Vec<i8>, Vec<f32>, Vec<i16>) {
        let q: Vec<i8> = (0..nb * 256).map(|_| rng.int(0, 254) as i8 - 127).collect();
        let d: Vec<f32> = (0..nb).map(|_| rng.range(0.0005, 0.01)).collect();
        let mut bs16 = vec![0i16; nb * 16];
        for b in 0..nb {
            for g in 0..16 {
                bs16[16 * b + g] = q[256 * b + 16 * g..256 * b + 16 * g + 16]
                    .iter()
                    .map(|&v| v as i16)
                    .sum();
            }
        }
        (q, d, bs16)
    }

    #[test]
    fn transpose8_is_a_transpose() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            return;
        }
        let a: Vec<f32> = (0..64).map(|i| i as f32).collect();
        let mut m = [unsafe { _mm256_setzero_ps() }; 8];
        for i in 0..8 {
            m[i] = unsafe { _mm256_loadu_ps(a.as_ptr().add(8 * i)) };
        }
        let t = unsafe { transpose8(m) };
        let mut o = [0f32; 64];
        for i in 0..8 {
            unsafe { _mm256_storeu_ps(o.as_mut_ptr().add(8 * i), t[i]) };
        }
        for i in 0..8 {
            for j in 0..8 {
                assert_eq!(o[8 * i + j], a[8 * j + i], "t[{i}][{j}]");
            }
        }
    }

    #[test]
    fn fmaf_sw_matches_platform_mul_add() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            return;
        }
        // SAFETY: avx2 detected.
        assert!(unsafe { sw_check() }, "fmaf_sw differs from f32::mul_add");
    }

    /// The scales of every block/group equal the scalar `unpack`'s `a` and `b` bit for bit.
    #[test]
    fn scales_match_scalar() {
        if !avail() {
            return;
        }
        let mut rng = Rng::new(0x5eed);
        for dt in TYPES {
            for nb in [1usize, 2, 8, 17] {
                let bytes = random_weights(&mut rng, dt, TILE, nb * 256);
                let bb = dt.block_bytes();
                let rows: [*const u8; TILE] = std::array::from_fn(|k| bytes[k * nb * bb..].as_ptr());
                with_scratch(nb, |sc| {
                    // SAFETY: avx2 checked; TILE rows of nb blocks.
                    unsafe { unpack_scales(dt, rows, nb, sc) };
                    let mut want = Unp::default();
                    for b in 0..nb {
                        for i in 0..TILE {
                            ref_unpack(dt, &bytes[(i * nb + b) * bb..(i * nb + b + 1) * bb], &mut want);
                            for g in 0..16 {
                                let o = (b * 16 + g) * TILE + i;
                                assert_eq!(
                                    sc.a[o].to_bits(),
                                    want.a[g].to_bits(),
                                    "{dt:?} nb={nb} block {b} row {i} a[{g}]"
                                );
                                assert_eq!(
                                    sc.b[o].to_bits(),
                                    want.b[g].to_bits(),
                                    "{dt:?} nb={nb} block {b} row {i} b[{g}]"
                                );
                            }
                        }
                    }
                });
            }
        }
    }

    /// The fused code lookups produce the reference's exact i32 group sums for every row, block
    /// and 16-value group (i.e. the same `c` codes as `unpack`, dotted with `q`).
    #[test]
    fn group_sums_match_scalar() {
        if !avail() {
            return;
        }
        let mut rng = Rng::new(0x9a1);
        for dt in TYPES {
            for nb in [1usize, 2, 5] {
                let bytes = random_weights(&mut rng, dt, TILE, nb * 256);
                let bb = dt.block_bytes();
                let rows: [*const u8; TILE] = std::array::from_fn(|k| bytes[k * nb * bb..].as_ptr());
                let (q, _, _) = q8_token(&mut rng, nb);
                let mut want = Unp::default();
                for b in 0..nb {
                    let mut got = [unsafe { _mm256_setzero_ps() }; 16];
                    // SAFETY: avx2 checked; nb blocks per row, 16 output slots.
                    unsafe {
                        block_group_sums(dt, rows, b, q.as_ptr().add(256 * b), got.as_mut_ptr())
                    };
                    let mut vals = [[0f32; TILE]; 16];
                    for g in 0..16 {
                        let mut v = [0f32; TILE];
                        unsafe { _mm256_storeu_ps(v.as_mut_ptr(), got[g]) };
                        vals[g] = v;
                    }
                    for i in 0..TILE {
                        ref_unpack(dt, &bytes[(i * nb + b) * bb..(i * nb + b + 1) * bb], &mut want);
                        for g in 0..16 {
                            let s: i32 = (0..16)
                                .map(|e| {
                                    want.c[16 * g + e] as i32
                                        * q[256 * b + 16 * g + e] as i32
                                })
                                .sum();
                            assert_eq!(
                                vals[g][i] as i32, s,
                                "{dt:?} nb={nb} block {b} row {i} group {g}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// `tile_rows_pre` (production) equals `tile_rows` bit for bit, for every token count.
    #[test]
    fn tile_rows_pre_equals_per_token_kernel() {
        if !avail() {
            return;
        }
        let mut rng = Rng::new(0x7a11);
        for dt in TYPES {
            for nb in [1usize, 2, 5] {
                let rows = 2 * TILE;
                let bytes = random_weights(&mut rng, dt, rows, nb * 256);
                let bb = dt.block_bytes();
                for nt in [1usize, 2, 3, 4, 5, 8, 11] {
                    let toks: Vec<_> = (0..nt).map(|_| q8_token(&mut rng, nb)).collect();
                    let ptrs: Vec<(*const i8, *const f32, *const i16)> = toks
                        .iter()
                        .map(|(q, d, b)| (q.as_ptr(), d.as_ptr(), b.as_ptr()))
                        .collect();
                    let mut a = vec![vec![f32::NAN; rows]; nt];
                    let mut b = vec![vec![f32::NAN; rows]; nt];
                    crate::iq_avx2::with_scratch(nb, |sc| {
                        let mut r = 0;
                        while r < rows {
                            let k = (rows - r).min(TILE);
                            let p: [*const u8; TILE] = std::array::from_fn(|i| {
                                bytes[(r + i.min(k - 1)) * nb * bb..].as_ptr()
                            });
                            // SAFETY: both kernels require nb blocks at each row pointer.
                            unsafe {
                                tile_rows::<TILE>(dt, p, nb, &ptrs, &mut |t, i, v| {
                                    if i < k {
                                        a[t][r + i] = v;
                                    }
                                }, sc);
                                tile_rows_pre::<TILE>(dt, p, nb, &ptrs, &mut |t, i, v| {
                                    if i < k {
                                        b[t][r + i] = v;
                                    }
                                }, sc);
                            }
                            r += k;
                        }
                    });
                    for t in 0..nt {
                        for r in 0..rows {
                            assert_eq!(
                                a[t][r].to_bits(),
                                b[t][r].to_bits(),
                                "{dt:?} nb={nb} nt={nt} token {t} row {r}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// `tile_rows` equals the scalar reference (per-block `dot_ref`, summed in block order) bit
    /// for bit, for every row and token, including partial tiles and every token group size.
    #[test]
    fn tile_rows_matches_scalar_bits() {
        if !avail() {
            return;
        }
        let mut rng = Rng::new(0x711e);
        for dt in TYPES {
            for nb in [1usize, 2, 5] {
                let rows = 3 * TILE; // full tiles plus a partial one
                let bytes = random_weights(&mut rng, dt, rows, nb * 256);
                let bb = dt.block_bytes();
                for nt in [1usize, 2, 3, 4, 5, 8] {
                    let toks: Vec<_> = (0..nt).map(|_| q8_token(&mut rng, nb)).collect();
                    let ptrs: Vec<(*const i8, *const f32, *const i16)> = toks
                        .iter()
                        .map(|(q, d, b)| (q.as_ptr(), d.as_ptr(), b.as_ptr()))
                        .collect();
                    let mut got = vec![vec![f32::NAN; rows]; toks.len()];
                    with_scratch(nb, |sc| {
                        let mut r = 0;
                        while r < rows {
                            let k = (rows - r).min(TILE);
                            let p: [*const u8; TILE] = std::array::from_fn(|i| {
                                bytes[(r + i.min(k - 1)) * nb * bb..].as_ptr()
                            });
                            // SAFETY: avx2 checked; TILE row pointers each with nb blocks.
                            unsafe {
                                tile_rows::<TILE>(
                                    dt,
                                    p,
                                    nb,
                                    &ptrs,
                                    &mut |t, i, v| {
                                        if i < k {
                                            got[t][r + i] = v;
                                        }
                                    },
                                    sc,
                                )
                            };
                            r += k;
                        }
                    });
                    let mut want = Unp::default();
                    for t in 0..toks.len() {
                        let (q, d, bs16) = &toks[t];
                        for r in 0..rows {
                            let mut f = 0f32;
                            for b in 0..nb {
                                ref_unpack(
                                    dt,
                                    &bytes[(r * nb + b) * bb..(r * nb + b + 1) * bb],
                                    &mut want,
                                );
                                f += ref_dot(
                                    &want,
                                    &q[256 * b..256 * b + 256],
                                    &bs16[16 * b..16 * b + 16],
                                    d[b],
                                );
                            }
                            assert_eq!(
                                got[t][r].to_bits(),
                                f.to_bits(),
                                "{dt:?} nb={nb} nt={nt} token {t} row {r}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn dequant_iq4nl_matches_tensor_ref() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            return;
        }
        let mut rng = Rng::new(0x1a4);
        let nblk = 64usize;
        let bytes = random_weights(&mut rng, DType::IQ4NL, 1, nblk * 32);
        let mut want = vec![0f32; nblk * 32];
        cautreo_tensor::iq::dequant_row(DType::IQ4NL, &bytes, &mut want);
        let mut got = vec![0f32; nblk * 32];
        // SAFETY: avx2 detected; nblk blocks of 18 bytes -> nblk*32 floats.
        unsafe { dequant_iq4nl(bytes.as_ptr(), got.as_mut_ptr(), nblk) };
        for i in 0..got.len() {
            assert_eq!(got[i].to_bits(), want[i].to_bits(), "element {i}");
        }
    }

    /// Time per token of `tile_rows` for 1..8 tokens in one call (not a correctness test).
    #[test]
    #[ignore]
    fn bench_tile_rows_tokens() {
        if !avail() {
            return;
        }
        let mut rng = Rng::new(0xb3c5);
        for dt in TYPES {
            let (nb, rows) = (16usize, TILE);
            let bytes = random_weights(&mut rng, dt, rows, nb * 256);
            let bb = dt.block_bytes();
            let p: [*const u8; TILE] = std::array::from_fn(|i| bytes[i * nb * bb..].as_ptr());
            let toks: Vec<_> = (0..8).map(|_| q8_token(&mut rng, nb)).collect();
            let ptrs: Vec<(*const i8, *const f32, *const i16)> = toks
                .iter()
                .map(|(q, d, b)| (q.as_ptr(), d.as_ptr(), b.as_ptr()))
                .collect();
            for nt in [1usize, 2, 4, 8] {
                let sel = &ptrs[..nt];
                let mut sink = 0f32;
                let reps = 2000;
                let mut best = f64::MAX;
                with_scratch(nb, |sc| {
                    for _ in 0..3 {
                        let t0 = std::time::Instant::now();
                        for _ in 0..reps {
                            // SAFETY: avx2 checked; TILE rows x nb blocks, nt tokens.
                            unsafe {
                                tile_rows::<TILE>(dt, p, nb, sel, &mut |_t, i, v| {
                                    if i == 0 {
                                        sink += v;
                                    }
                                }, sc)
                            };
                        }
                        best = best.min(t0.elapsed().as_secs_f64());
                    }
                });
                println!(
                    "{dt:?} nt={nt}: {:.2} ns/token (sink {sink:.3})",
                    best / (reps * nt) as f64 * 1e9
                );
            }
        }
    }
}
