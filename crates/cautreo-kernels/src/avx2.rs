//! AVX2 + FMA backend (x86_64). Every kernel is an `unsafe fn` with `#[target_feature]`; they are
//! only reachable through [`Avx2`], which can only be built after `is_x86_feature_detected!`.
//! Accumulation uses f32 FMA lanes; parity with the f64 scalar reference is enforced by the
//! property tests in `testkit` (rel err <= 1e-5 float, <= 1e-4 quantised).
//! Dtypes without a SIMD kernel yet fall back to the scalar reference.
use crate::scalar::Scalar;
use crate::Backend;
use cautreo_tensor::{f16_to_f32, DType, WeightView};
use core::arch::x86_64::*;

/// AVX2+FMA backend. Construct with [`Avx2::new`], which checks the CPU.
pub struct Avx2 {
    f16c: bool,
    /// Use the byte-wise QG4/QG2 tiles (`CAUTREO_QG_BYTEWISE=0` disables them to A/B against
    /// the per-u32 kernels).
    bytewise: bool,
}

impl Avx2 {
    /// `Some` only when the CPU supports AVX2 and FMA (F16C is used when also present).
    pub fn new() -> Option<Self> {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            Some(Self {
                f16c: is_x86_feature_detected!("f16c"),
                bytewise: std::env::var("CAUTREO_QG_BYTEWISE").as_deref() != Ok("0"),
            })
        } else {
            None
        }
    }
}

// ---------------------------------------------------------------- helpers

/// Horizontal sum of 8 lanes.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn hsum(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps::<1>(s, s));
    _mm_cvtss_f32(s)
}

/// Vector exp, rel err ~1e-7 on [-87, 88]; inputs are clamped to [-88, 88] (results below
/// 2^-126 flush to 0).
#[inline]
#[target_feature(enable = "avx2,fma")]
fn exp256(x: __m256) -> __m256 {
    let x = _mm256_min_ps(
        _mm256_max_ps(x, _mm256_set1_ps(-88.0)),
        _mm256_set1_ps(88.0),
    );
    let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
        x,
        _mm256_set1_ps(std::f32::consts::LOG2_E),
    ));
    // Cody-Waite: r = x - n*ln2 with a two-part ln2
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693_359_4), x);
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.121_944_4e-4), r);
    // Taylor to degree 7 on |r| <= 0.347 (truncation error ~5e-9)
    let mut p = _mm256_set1_ps(1.0 / 5040.0);
    for c in [
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        0.5,
        1.0,
        1.0,
    ] {
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
    }
    let pow2 = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
        _mm256_cvtps_epi32(n),
        _mm256_set1_epi32(127),
    )));
    _mm256_mul_ps(p, pow2)
}

// ------------------------------------------------- 8-lane loaders (row bytes -> f32)

/// SAFETY (all loaders): caller guarantees 8 elements are readable at `p` (unaligned is fine).
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn load8_f32(p: *const u8) -> __m256 {
    // SAFETY: see loader contract; loadu has no alignment requirement.
    unsafe { _mm256_loadu_ps(p as *const f32) }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn load8_f16c(p: *const u8) -> __m256 {
    // SAFETY: see loader contract (16 bytes); F16C enabled on this function.
    unsafe { _mm256_cvtph_ps(_mm_loadu_si128(p as *const __m128i)) }
}

/// F16 without F16C: convert in software, then load.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn load8_f16_soft(p: *const u8) -> __m256 {
    let mut t = [0f32; 8];
    for (i, v) in t.iter_mut().enumerate() {
        // SAFETY: see loader contract (8 u16 readable); read_unaligned has no alignment need.
        *v = f16_to_f32(unsafe { (p as *const u16).add(i).read_unaligned() });
    }
    // SAFETY: `t` is 8 f32 on the stack.
    unsafe { _mm256_loadu_ps(t.as_ptr()) }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn load8_bf16(p: *const u8) -> __m256 {
    // SAFETY: see loader contract (16 bytes); bf16 is the top half of an f32.
    unsafe {
        _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(
            _mm_loadu_si128(p as *const __m128i),
        )))
    }
}

/// Defines `fn $name(row: &[u8], x: &[f32]) -> f32`: dot of an encoded float row with `x`.
macro_rules! float_dot {
    ($name:ident, $feat:literal, $esz:expr, $load:ident, $tail:expr) => {
        #[target_feature(enable = $feat)]
        unsafe fn $name(row: &[u8], x: &[f32]) -> f32 {
            let n = x.len();
            assert!(row.len() >= n * $esz, "row shorter than x");
            let rp = row.as_ptr();
            let xp = x.as_ptr();
            let mut acc = [_mm256_setzero_ps(); 4];
            let mut i = 0;
            // SAFETY: `row.len() >= n*esz` (asserted) and `x.len() == n`; every load below reads
            // 8 elements at index < n; the CPU features are enabled by the attribute.
            unsafe {
                while i + 32 <= n {
                    for (k, a) in acc.iter_mut().enumerate() {
                        let w = $load(rp.add((i + 8 * k) * $esz));
                        *a = _mm256_fmadd_ps(w, _mm256_loadu_ps(xp.add(i + 8 * k)), *a);
                    }
                    i += 32;
                }
                while i + 8 <= n {
                    let w = $load(rp.add(i * $esz));
                    acc[0] = _mm256_fmadd_ps(w, _mm256_loadu_ps(xp.add(i)), acc[0]);
                    i += 8;
                }
            }
            let v = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
            let mut s = hsum(v);
            while i < n {
                s += $tail(&row[i * $esz..]) * x[i];
                i += 1;
            }
            s
        }
    };
}

fn tail_f32(b: &[u8]) -> f32 {
    f32::from_le_bytes([b[0], b[1], b[2], b[3]])
}
fn tail_f16(b: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[0], b[1]]))
}
fn tail_bf16(b: &[u8]) -> f32 {
    f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)
}

float_dot!(dot_f16_soft, "avx2,fma", 2, load8_f16_soft, tail_f16);

// ------------------------------------------------------------ quantised kernels

/// Q8_0 row dot: blocks of f16 scale + 32 i8. `x.len()` must be a multiple of 32.
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_0(row: &[u8], x: &[f32]) -> f32 {
    let n = x.len();
    assert!(
        n.is_multiple_of(32) && row.len() >= n / 32 * 34,
        "bad Q8_0 row"
    );
    let (rp, xp) = (row.as_ptr(), x.as_ptr());
    let mut acc = _mm256_setzero_ps();
    // SAFETY: block b spans bytes [34b, 34b+34) < row.len() and x[32b..32b+32) < n (asserted);
    // x86 is little-endian so the unaligned u16 read is the f16 scale.
    unsafe {
        for b in 0..n / 32 {
            let blk = rp.add(b * 34);
            let d = f16_to_f32((blk as *const u16).read_unaligned());
            let (q, xb) = (blk.add(2), xp.add(b * 32));
            let mut s = [_mm256_setzero_ps(); 2];
            for k in 0..4 {
                let v = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                    q.add(8 * k) as *const __m128i
                )));
                s[k & 1] = _mm256_fmadd_ps(v, _mm256_loadu_ps(xb.add(8 * k)), s[k & 1]);
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_add_ps(s[0], s[1]), acc);
        }
    }
    hsum(acc)
}

/// Reads the BITS bytes (8 packed codes) at `p` as a little-endian u32.
///
/// # Safety
/// `p` must be valid for reading BITS bytes (BITS in {2,3,4}).
#[inline(always)]
pub(crate) unsafe fn read_codes<const BITS: usize>(p: *const u8) -> u32 {
    // SAFETY: caller guarantees BITS readable bytes; unaligned reads; x86 is little-endian.
    unsafe {
        match BITS {
            4 => (p as *const u32).read_unaligned(),
            2 => (p as *const u16).read_unaligned() as u32,
            _ => (p as *const u16).read_unaligned() as u32 | (*p.add(2) as u32) << 16,
        }
    }
}

/// QG row dot for `BITS` in {2,3,4}: blocks of `group` weights = f16 scale, f16 zero, then
/// little-endian bit-packed codes (code i at bit i*BITS). w = s*q + z, so
/// dot = s * sum(q*x) + z * sum(x) per block. `group` is a multiple of 32.
///
/// 8 codes occupy exactly BITS bytes: broadcast them as one u32, variable-shift each lane to its
/// code and mask.
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_qg<const BITS: usize>(row: &[u8], x: &[f32], group: usize) -> f32 {
    let n = x.len();
    let bb = 4 + group * BITS / 8;
    assert!(
        group.is_multiple_of(32) && n.is_multiple_of(group) && row.len() >= n / group * bb,
        "bad QG row"
    );
    let b = BITS as i32;
    let shifts = _mm256_setr_epi32(0, b, 2 * b, 3 * b, 4 * b, 5 * b, 6 * b, 7 * b);
    let mask = _mm256_set1_epi32((1 << BITS) - 1);
    let (rp, xp) = (row.as_ptr(), x.as_ptr());
    let (mut acc_q, mut acc_z) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    // SAFETY: block k spans [bb*k, bb*k+bb) <= row.len() (asserted). Code reads touch bytes
    // [4 + BITS*j, 4 + BITS*(j+1)) with j < group/8, i.e. inside the block; x reads touch
    // [k*group, (k+1)*group) <= n. x86 is little-endian.
    unsafe {
        for k in 0..n / group {
            let blk = rp.add(k * bb);
            let s = f16_to_f32((blk as *const u16).read_unaligned());
            let z = f16_to_f32((blk.add(2) as *const u16).read_unaligned());
            let (codes, xb) = (blk.add(4), xp.add(k * group));
            let mut qa = [_mm256_setzero_ps(); 4];
            let mut xa = [_mm256_setzero_ps(); 4];
            for j in 0..group / 8 {
                let word = read_codes::<BITS>(codes.add(BITS * j));
                let q = _mm256_and_si256(
                    _mm256_srlv_epi32(_mm256_set1_epi32(word as i32), shifts),
                    mask,
                );
                let xv = _mm256_loadu_ps(xb.add(8 * j));
                qa[j & 3] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q), xv, qa[j & 3]);
                xa[j & 3] = _mm256_add_ps(xa[j & 3], xv);
            }
            let qs = _mm256_add_ps(_mm256_add_ps(qa[0], qa[1]), _mm256_add_ps(qa[2], qa[3]));
            let xs = _mm256_add_ps(_mm256_add_ps(xa[0], xa[1]), _mm256_add_ps(xa[2], xa[3]));
            acc_q = _mm256_fmadd_ps(_mm256_set1_ps(s), qs, acc_q);
            acc_z = _mm256_fmadd_ps(_mm256_set1_ps(z), xs, acc_z);
        }
    }
    hsum(acc_q) + hsum(acc_z)
}

// ------------------------------------------------------------ 4-row tile kernels
//
// Tiles of 4 rows (1 for the remainder) share every `x` load; QG shares `sum(x)` per block too.
// Scale/zero use hardware F16C conversion. The per-row arithmetic does not depend on the tile
// size, so results are bit-identical however rows are grouped (and for any thread partition).
// The legacy per-row kernels above remain for CPUs without F16C.

/// Runs `k4` on groups of 4 rows and `k1` on the remaining rows, writing `y`. Each kernel gets
/// pointers to rows that each have `w.row_bytes()` readable bytes.
pub(crate) fn drive_tiles(
    w: &WeightView<'_>,
    y: &mut [f32],
    k4: impl Fn([*const u8; 4]) -> [f32; 4],
    k1: impl Fn([*const u8; 1]) -> [f32; 1],
) {
    let rb = w.row_bytes();
    assert_eq!(y.len(), w.rows);
    assert!(w.bytes.len() >= w.rows * rb);
    let base = w.bytes.as_ptr();
    let mut r = 0;
    while r + 4 <= w.rows {
        // SAFETY: r+3 < rows and bytes.len() >= rows*rb, so each pointer is inside `w.bytes`
        // with rb bytes following it.
        let p = unsafe { [0, 1, 2, 3].map(|i| base.add((r + i) * rb)) };
        y[r..r + 4].copy_from_slice(&k4(p));
        r += 4;
    }
    while r < w.rows {
        // SAFETY: as above.
        let p = unsafe { [base.add(r * rb)] };
        y[r] = k1(p)[0];
        r += 1;
    }
}

/// Defines `unsafe fn $name<R>(rows, rb, x) -> [f32; R]` for an encoded float row type.
macro_rules! float_tile {
    ($name:ident, $feat:literal, $esz:expr, $load:ident, $tail:expr) => {
        #[target_feature(enable = $feat)]
        #[allow(clippy::needless_range_loop)]
        unsafe fn $name<const R: usize>(rows: [*const u8; R], rb: usize, x: &[f32]) -> [f32; R] {
            let n = x.len();
            assert!(rb >= n * $esz, "row shorter than x");
            let xp = x.as_ptr();
            let mut acc = [[_mm256_setzero_ps(); 2]; R];
            let mut i = 0;
            // SAFETY: every row has `rb >= n*esz` readable bytes (asserted) and `x.len() == n`;
            // each load reads 8 elements at index < n; features enabled by the attribute.
            unsafe {
                while i + 16 <= n {
                    let x0 = _mm256_loadu_ps(xp.add(i));
                    let x1 = _mm256_loadu_ps(xp.add(i + 8));
                    for r in 0..R {
                        acc[r][0] = _mm256_fmadd_ps($load(rows[r].add(i * $esz)), x0, acc[r][0]);
                        acc[r][1] =
                            _mm256_fmadd_ps($load(rows[r].add((i + 8) * $esz)), x1, acc[r][1]);
                    }
                    i += 16;
                }
                while i + 8 <= n {
                    let x0 = _mm256_loadu_ps(xp.add(i));
                    for r in 0..R {
                        acc[r][0] = _mm256_fmadd_ps($load(rows[r].add(i * $esz)), x0, acc[r][0]);
                    }
                    i += 8;
                }
            }
            let mut out = [0f32; R];
            for r in 0..R {
                let mut s = hsum(_mm256_add_ps(acc[r][0], acc[r][1]));
                // SAFETY: row r has `rb` readable bytes.
                let row = unsafe { std::slice::from_raw_parts(rows[r], rb) };
                for j in i..n {
                    s += $tail(&row[j * $esz..]) * x[j];
                }
                out[r] = s;
            }
            out
        }
    };
}

float_tile!(tile_f32, "avx2,fma", 4, load8_f32, tail_f32);
float_tile!(tile_f16c, "avx2,fma,f16c", 2, load8_f16c, tail_f16);
float_tile!(tile_bf16, "avx2,fma", 2, load8_bf16, tail_bf16);

/// Broadcasts the f16 at `p` (2 readable bytes) as f32 to all 8 lanes.
#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn bcast_f16(p: *const u8) -> __m256 {
    // SAFETY: caller guarantees 2 readable bytes; unaligned read; x86 is little-endian.
    let v = unsafe { (p as *const u16).read_unaligned() };
    _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(v as i32)))
}

/// Q8_0 tile (f16 scale + 32 i8 per block); `x.len()` must be a multiple of 32.
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::needless_range_loop)]
unsafe fn tile_q8_0<const R: usize>(rows: [*const u8; R], rb: usize, x: &[f32]) -> [f32; R] {
    let n = x.len();
    assert!(n.is_multiple_of(32) && rb >= n / 32 * 34, "bad Q8_0 row");
    let xp = x.as_ptr();
    let mut acc = [_mm256_setzero_ps(); R];
    // SAFETY: block b of each row spans bytes [34b, 34b+34) <= rb (asserted) and reads
    // x[32b..32b+32) <= n; the scale is the first 2 bytes of the block.
    unsafe {
        for b in 0..n / 32 {
            let xb = xp.add(b * 32);
            let xv = [
                _mm256_loadu_ps(xb),
                _mm256_loadu_ps(xb.add(8)),
                _mm256_loadu_ps(xb.add(16)),
                _mm256_loadu_ps(xb.add(24)),
            ];
            for r in 0..R {
                let blk = rows[r].add(b * 34);
                let d = bcast_f16(blk);
                let q = blk.add(2);
                let mut s = [_mm256_setzero_ps(); 2];
                for k in 0..4 {
                    let v = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                        q.add(8 * k) as *const __m128i
                    )));
                    s[k & 1] = _mm256_fmadd_ps(v, xv[k], s[k & 1]);
                }
                acc[r] = _mm256_fmadd_ps(d, _mm256_add_ps(s[0], s[1]), acc[r]);
            }
        }
    }
    let mut out = [0f32; R];
    for r in 0..R {
        out[r] = hsum(acc[r]);
    }
    out
}

/// QG tile for `BITS` in {2,3,4} (layout as in [`dot_qg`]); `sum(x)` per block is shared.
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::needless_range_loop)]
unsafe fn tile_qg<const BITS: usize, const R: usize>(
    rows: [*const u8; R],
    rb: usize,
    x: &[f32],
    group: usize,
) -> [f32; R] {
    let n = x.len();
    let bb = 4 + group * BITS / 8;
    assert!(
        group.is_multiple_of(32) && n.is_multiple_of(group) && rb >= n / group * bb,
        "bad QG row"
    );
    let b = BITS as i32;
    let shifts = _mm256_setr_epi32(0, b, 2 * b, 3 * b, 4 * b, 5 * b, 6 * b, 7 * b);
    let mask = _mm256_set1_epi32((1 << BITS) - 1);
    let xp = x.as_ptr();
    let mut acc = [_mm256_setzero_ps(); R];
    let mut accz = [_mm256_setzero_ps(); R];
    // SAFETY: block k of each row spans [bb*k, bb*k+bb) <= rb (asserted). For j < group/8 the
    // code read touches bytes [4 + BITS*j, 4 + BITS*(j+1)) inside the block; the header read is
    // the first 4 bytes; x reads touch [k*group, (k+1)*group) <= n. x86 is little-endian.
    unsafe {
        for k in 0..n / group {
            let xb = xp.add(k * group);
            let mut qs = [[_mm256_setzero_ps(); 2]; R];
            let mut xs = _mm256_setzero_ps();
            for j in 0..group / 8 {
                let xv = _mm256_loadu_ps(xb.add(8 * j));
                xs = _mm256_add_ps(xs, xv);
                for r in 0..R {
                    let word = read_codes::<BITS>(rows[r].add(k * bb + 4 + BITS * j));
                    let q = _mm256_and_si256(
                        _mm256_srlv_epi32(_mm256_set1_epi32(word as i32), shifts),
                        mask,
                    );
                    qs[r][j & 1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q), xv, qs[r][j & 1]);
                }
            }
            for r in 0..R {
                let hdr = rows[r].add(k * bb);
                let sz = _mm_cvtph_ps(_mm_cvtsi32_si128((hdr as *const i32).read_unaligned()));
                let s = _mm256_broadcastss_ps(sz);
                let z = _mm256_broadcastss_ps(_mm_shuffle_ps::<1>(sz, sz));
                acc[r] = _mm256_fmadd_ps(s, _mm256_add_ps(qs[r][0], qs[r][1]), acc[r]);
                accz[r] = _mm256_fmadd_ps(z, xs, accz[r]);
            }
        }
    }
    let mut out = [0f32; R];
    for r in 0..R {
        out[r] = hsum(_mm256_add_ps(acc[r], accz[r]));
    }
    out
}

// ------------------------------------------------------------ QG4 / QG2 byte-wise tiles
//
// Algebra: row dot = sum_g (s_g * sum_i q_i x_i + z_g * sum_i x_i). The per-group `sum(x)` is
// computed once per matvec call (shared by all rows). Codes are zero-extended a byte at a time
// (`vpmovzxbd` straight from memory) and split into code lanes with one mask/shift each, so a
// 16-weight (QG4) or 32-weight (QG2) step costs ~7 / ~15 vector uops per row instead of ~12 / ~24
// for the per-u32 broadcast + variable-shift path. For that, `x` is deinterleaved once per call
// within each group: QG4 stores [even-index | odd-index] halves (low / high nibble streams), QG2
// stores 4 streams x[4m+i]. Codes are converted to f32 exactly (no quantised x), so numerics only
// differ from the per-u32 kernels by summation order.

thread_local! {
    /// Scratch for the deinterleaved x and per-group sums (reused across calls).
    static XSCRATCH: std::cell::RefCell<(Vec<f32>, Vec<f32>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

/// Deinterleaves `x` per group into `xd` ([even | odd] halves) and writes per-group sums.
///
/// # Safety
/// Requires AVX2+FMA. Shapes are asserted: `group` multiple of 32, `x.len()` multiple of `group`.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::needless_range_loop)]
unsafe fn deint4(x: &[f32], group: usize, xd: &mut [f32], xsum: &mut [f32]) {
    assert!(group.is_multiple_of(32) && x.len().is_multiple_of(group));
    assert!(xd.len() == x.len() && xsum.len() == x.len() / group);
    let h = group / 2;
    // SAFETY: for group k and i < group/16, reads x[k*group + 16i .. +16] and writes
    // xd[k*group + 8i .. +8] and xd[k*group + h + 8i .. +8], all inside the asserted lengths.
    unsafe {
        for k in 0..x.len() / group {
            let (xp, dp) = (x.as_ptr().add(k * group), xd.as_mut_ptr().add(k * group));
            let mut s = _mm256_setzero_ps();
            for i in 0..group / 16 {
                let a = _mm256_loadu_ps(xp.add(16 * i));
                let b = _mm256_loadu_ps(xp.add(16 * i + 8));
                let ev = _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(
                    _mm256_shuffle_ps::<0x88>(a, b),
                )));
                let od = _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(
                    _mm256_shuffle_ps::<0xDD>(a, b),
                )));
                _mm256_storeu_ps(dp.add(8 * i), ev);
                _mm256_storeu_ps(dp.add(h + 8 * i), od);
                s = _mm256_add_ps(s, _mm256_add_ps(ev, od));
            }
            xsum[k] = hsum(s);
        }
    }
}

/// Deinterleaves `x` per group into 4 streams x[4m+i] (QG2) and writes per-group sums.
fn deint2(x: &[f32], group: usize, xd: &mut [f32], xsum: &mut [f32]) {
    let q = group / 4;
    for (k, (xg, dg)) in x
        .chunks_exact(group)
        .zip(xd.chunks_exact_mut(group))
        .enumerate()
    {
        let mut s = [0f32; 4];
        for m in 0..q {
            for i in 0..4 {
                dg[i * q + m] = xg[4 * m + i];
                s[i] += xg[4 * m + i];
            }
        }
        xsum[k] = (s[0] + s[1]) + (s[2] + s[3]);
    }
}

/// Runs `f(xd, xsum)` with the per-call prepared x for `bits` in {2, 4}. Caller must have
/// detected AVX2+FMA.
fn with_deint<T>(bits: usize, x: &[f32], group: usize, f: impl FnOnce(&[f32], &[f32]) -> T) -> T {
    assert!(group.is_multiple_of(32) && x.len().is_multiple_of(group));
    XSCRATCH.with(|c| {
        let mut guard = c.borrow_mut();
        let (xd, xsum) = &mut *guard;
        xd.resize(x.len(), 0.0);
        xsum.resize(x.len() / group, 0.0);
        if bits == 4 {
            // SAFETY: only called from `Avx2::matvec`, i.e. AVX2+FMA were detected; shapes are
            // asserted above and inside `deint4`.
            unsafe { deint4(x, group, xd, xsum) };
        } else {
            deint2(x, group, xd, xsum);
        }
        f(xd, xsum)
    })
}

/// QG4 tile: 8 code bytes = 16 weights; low nibbles pair with the even-index x half, high
/// nibbles with the odd-index half.
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::needless_range_loop)]
unsafe fn tile_qg4_bytes<const R: usize>(
    rows: [*const u8; R],
    rb: usize,
    xd: &[f32],
    xsum: &[f32],
    group: usize,
) -> [f32; R] {
    let n = xd.len();
    let bb = 4 + group / 2;
    assert!(
        group.is_multiple_of(32)
            && n.is_multiple_of(group)
            && xsum.len() == n / group
            && rb >= n / group * bb,
        "bad QG4 row"
    );
    let m0f = _mm256_set1_epi32(0x0F);
    let mut acc = [_mm256_setzero_ps(); R];
    let mut zacc = [0f32; R];
    // SAFETY: block k of each row spans [bb*k, bb*k+bb) <= rb (asserted). For j < group/16 the
    // 8-byte code load covers [4+8j, 12+8j) <= bb; the header read is the first 4 bytes; xd reads
    // touch [k*group+8j, +8) and [k*group+group/2+8j, +8) <= n.
    unsafe {
        for k in 0..n / group {
            let xb = xd.as_ptr().add(k * group);
            let xs = xsum[k];
            let mut qs = [[_mm256_setzero_ps(); 2]; R];
            for j in 0..group / 16 {
                let xe = _mm256_loadu_ps(xb.add(8 * j));
                let xo = _mm256_loadu_ps(xb.add(group / 2 + 8 * j));
                for r in 0..R {
                    let b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                        rows[r].add(k * bb + 4 + 8 * j) as *const __m128i
                    ));
                    let lo = _mm256_and_si256(b, m0f);
                    let hi = _mm256_srli_epi32::<4>(b);
                    qs[r][0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(lo), xe, qs[r][0]);
                    qs[r][1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(hi), xo, qs[r][1]);
                }
            }
            for r in 0..R {
                let hdr = rows[r].add(k * bb);
                let sz = _mm_cvtph_ps(_mm_cvtsi32_si128((hdr as *const i32).read_unaligned()));
                let s = _mm256_broadcastss_ps(sz);
                let z = _mm_cvtss_f32(_mm_shuffle_ps::<1>(sz, sz));
                acc[r] = _mm256_fmadd_ps(s, _mm256_add_ps(qs[r][0], qs[r][1]), acc[r]);
                zacc[r] += z * xs;
            }
        }
    }
    let mut out = [0f32; R];
    for r in 0..R {
        out[r] = hsum(acc[r]) + zacc[r];
    }
    out
}

/// QG2 tile: 8 code bytes = 32 weights = 4 streams of 8 (x deinterleaved by 4).
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::needless_range_loop)]
unsafe fn tile_qg2_bytes<const R: usize>(
    rows: [*const u8; R],
    rb: usize,
    xd: &[f32],
    xsum: &[f32],
    group: usize,
) -> [f32; R] {
    let n = xd.len();
    let bb = 4 + group / 4;
    assert!(
        group.is_multiple_of(32)
            && n.is_multiple_of(group)
            && xsum.len() == n / group
            && rb >= n / group * bb,
        "bad QG2 row"
    );
    let m3 = _mm256_set1_epi32(3);
    let q = group / 4;
    let mut acc = [_mm256_setzero_ps(); R];
    let mut zacc = [0f32; R];
    // SAFETY: block k of each row spans [bb*k, bb*k+bb) <= rb (asserted). For j < group/32 the
    // 8-byte code load covers [4+8j, 12+8j) <= bb; xd stream i reads [k*group+i*q+8j, +8) <= n.
    unsafe {
        for k in 0..n / group {
            let xb = xd.as_ptr().add(k * group);
            let xs = xsum[k];
            let mut qs = [[_mm256_setzero_ps(); 2]; R];
            for j in 0..group / 32 {
                let x0 = _mm256_loadu_ps(xb.add(8 * j));
                let x1 = _mm256_loadu_ps(xb.add(q + 8 * j));
                let x2 = _mm256_loadu_ps(xb.add(2 * q + 8 * j));
                let x3 = _mm256_loadu_ps(xb.add(3 * q + 8 * j));
                for r in 0..R {
                    let b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                        rows[r].add(k * bb + 4 + 8 * j) as *const __m128i
                    ));
                    let c0 = _mm256_and_si256(b, m3);
                    let c1 = _mm256_and_si256(_mm256_srli_epi32::<2>(b), m3);
                    let c2 = _mm256_and_si256(_mm256_srli_epi32::<4>(b), m3);
                    let c3 = _mm256_srli_epi32::<6>(b);
                    qs[r][0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(c0), x0, qs[r][0]);
                    qs[r][1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(c1), x1, qs[r][1]);
                    qs[r][0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(c2), x2, qs[r][0]);
                    qs[r][1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(c3), x3, qs[r][1]);
                }
            }
            for r in 0..R {
                let hdr = rows[r].add(k * bb);
                let sz = _mm_cvtph_ps(_mm_cvtsi32_si128((hdr as *const i32).read_unaligned()));
                let s = _mm256_broadcastss_ps(sz);
                let z = _mm_cvtss_f32(_mm_shuffle_ps::<1>(sz, sz));
                acc[r] = _mm256_fmadd_ps(s, _mm256_add_ps(qs[r][0], qs[r][1]), acc[r]);
                zacc[r] += z * xs;
            }
        }
    }
    let mut out = [0f32; R];
    for r in 0..R {
        out[r] = hsum(acc[r]) + zacc[r];
    }
    out
}

// ------------------------------------------------------------ element-wise kernels

#[target_feature(enable = "avx2,fma")]
unsafe fn rmsnorm_k(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    assert!(weight.len() >= n && out.len() >= n);
    if n == 0 {
        return;
    }
    let (xp, gp, op) = (x.as_ptr(), weight.as_ptr(), out.as_mut_ptr());
    let mut acc = [_mm256_setzero_ps(); 2];
    let mut i = 0;
    // SAFETY: all slices have >= n elements (asserted); loads/stores touch indices < n.
    unsafe {
        while i + 16 <= n {
            for (k, a) in acc.iter_mut().enumerate() {
                let v = _mm256_loadu_ps(xp.add(i + 8 * k));
                *a = _mm256_fmadd_ps(v, v, *a);
            }
            i += 16;
        }
        while i + 8 <= n {
            let v = _mm256_loadu_ps(xp.add(i));
            acc[0] = _mm256_fmadd_ps(v, v, acc[0]);
            i += 8;
        }
    }
    let mut ss = hsum(_mm256_add_ps(acc[0], acc[1]));
    for &v in &x[i..] {
        ss += v * v;
    }
    let ms = ss as f64 / n as f64;
    let inv = (1.0 / (ms + eps as f64).sqrt()) as f32;
    let vinv = _mm256_set1_ps(inv);
    let mut i = 0;
    // SAFETY: as above.
    unsafe {
        while i + 8 <= n {
            let v = _mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), vinv);
            _mm256_storeu_ps(op.add(i), _mm256_mul_ps(v, _mm256_loadu_ps(gp.add(i))));
            i += 8;
        }
    }
    while i < n {
        out[i] = x[i] * inv * weight[i];
        i += 1;
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_k(x: &mut [f32]) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let p = x.as_mut_ptr();
    let mut vm = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut i = 0;
    // SAFETY: loads/stores touch indices < n of `x`.
    unsafe {
        while i + 8 <= n {
            vm = _mm256_max_ps(vm, _mm256_loadu_ps(p.add(i)));
            i += 8;
        }
    }
    let mut lanes = [0f32; 8];
    // SAFETY: `lanes` holds 8 f32.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), vm) };
    let mut m = lanes.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    for &v in &x[i..] {
        m = m.max(v);
    }
    let vm = _mm256_set1_ps(m);
    let mut vs = _mm256_setzero_ps();
    let mut i = 0;
    // SAFETY: as above.
    unsafe {
        while i + 8 <= n {
            let e = exp256(_mm256_sub_ps(_mm256_loadu_ps(p.add(i)), vm));
            _mm256_storeu_ps(p.add(i), e);
            vs = _mm256_add_ps(vs, e);
            i += 8;
        }
    }
    let mut s = hsum(vs);
    for v in &mut x[i..] {
        *v = (*v - m).exp();
        s += *v;
    }
    let inv = _mm256_set1_ps(1.0 / s);
    let mut i = 0;
    // SAFETY: as above.
    unsafe {
        while i + 8 <= n {
            _mm256_storeu_ps(p.add(i), _mm256_mul_ps(_mm256_loadu_ps(p.add(i)), inv));
            i += 8;
        }
    }
    let inv = 1.0 / s;
    for v in &mut x[i..] {
        *v *= inv;
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn silu_mul_k(gate: &mut [f32], up: &[f32]) {
    let n = gate.len().min(up.len());
    let (gp, up_p) = (gate.as_mut_ptr(), up.as_ptr());
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    let mut i = 0;
    // SAFETY: indices < n <= both lengths.
    unsafe {
        while i + 8 <= n {
            let g = _mm256_loadu_ps(gp.add(i));
            let e = exp256(_mm256_sub_ps(zero, g));
            let s = _mm256_div_ps(g, _mm256_add_ps(one, e));
            _mm256_storeu_ps(gp.add(i), _mm256_mul_ps(s, _mm256_loadu_ps(up_p.add(i))));
            i += 8;
        }
    }
    while i < n {
        gate[i] = gate[i] / (1.0 + (-gate[i]).exp()) * up[i];
        i += 1;
    }
}

// ------------------------------------------------------------------ Backend

impl Backend for Avx2 {
    fn name(&self) -> &'static str {
        "avx2"
    }

    fn matvec(&self, w: &WeightView<'_>, x: &[f32], y: &mut [f32]) {
        assert_eq!(x.len(), w.cols);
        assert_eq!(y.len(), w.rows);
        macro_rules! rows {
            ($row:ident => $e:expr) => {
                for (r, out) in y.iter_mut().enumerate() {
                    let $row = w.row(r);
                    // SAFETY: `Avx2` exists only if avx2+fma (and f16c for `dot_f16c`, checked
                    // via `self.f16c`) were detected at construction; kernels assert shapes.
                    *out = unsafe { $e };
                }
            };
        }
        let rb = w.row_bytes();
        macro_rules! tiles {
            ($k:ident $(, $g:expr)?) => {
                // SAFETY: `Avx2` exists only if avx2+fma were detected; the f16c-enabled
                // kernels are reached only when `self.f16c` (checked by the match guards).
                // `drive_tiles` passes row pointers that each have `rb` readable bytes and the
                // kernels assert the row/x shape.
                drive_tiles(
                    w,
                    y,
                    |p| unsafe { $k::<4>(p, rb, x $(, $g)?) },
                    |p| unsafe { $k::<1>(p, rb, x $(, $g)?) },
                )
            };
            ($k:ident :: <$bits:literal>, $g:expr) => {
                // SAFETY: as above.
                drive_tiles(
                    w,
                    y,
                    |p| unsafe { $k::<$bits, 4>(p, rb, x, $g) },
                    |p| unsafe { $k::<$bits, 1>(p, rb, x, $g) },
                )
            };
        }
        match w.dtype {
            DType::F32 => tiles!(tile_f32),
            DType::F16 if self.f16c => tiles!(tile_f16c),
            DType::F16 => rows!(row => dot_f16_soft(row, x)),
            DType::BF16 => tiles!(tile_bf16),
            DType::Q8_0 if self.f16c => tiles!(tile_q8_0),
            DType::QG { bits: 4, group } if self.f16c && self.bytewise => {
                let g = group as usize;
                with_deint(4, x, g, |xd, xs| {
                    // SAFETY: avx2+fma+f16c detected (self.f16c); kernel asserts shapes and
                    // `drive_tiles` supplies rows with `rb` readable bytes.
                    drive_tiles(
                        w,
                        y,
                        |p| unsafe { tile_qg4_bytes::<4>(p, rb, xd, xs, g) },
                        |p| unsafe { tile_qg4_bytes::<1>(p, rb, xd, xs, g) },
                    )
                })
            }
            DType::QG { bits: 2, group } if self.f16c && self.bytewise => {
                let g = group as usize;
                with_deint(2, x, g, |xd, xs| {
                    // SAFETY: as for QG4.
                    drive_tiles(
                        w,
                        y,
                        |p| unsafe { tile_qg2_bytes::<4>(p, rb, xd, xs, g) },
                        |p| unsafe { tile_qg2_bytes::<1>(p, rb, xd, xs, g) },
                    )
                })
            }
            DType::QG { bits: 4, group } if self.f16c => tiles!(tile_qg::<4>, group as usize),
            DType::QG { bits: 3, group } if self.f16c => tiles!(tile_qg::<3>, group as usize),
            DType::QG { bits: 2, group } if self.f16c => tiles!(tile_qg::<2>, group as usize),
            DType::Q8_0 => rows!(row => dot_q8_0(row, x)),
            DType::QG { bits: 4, group } => rows!(row => dot_qg::<4>(row, x, group as usize)),
            DType::QG { bits: 3, group } => rows!(row => dot_qg::<3>(row, x, group as usize)),
            DType::QG { bits: 2, group } => rows!(row => dot_qg::<2>(row, x, group as usize)),
            _ => Scalar.matvec(w, x, y),
        }
    }

    fn rmsnorm(&self, x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
        // SAFETY: avx2+fma verified in `Avx2::new`.
        unsafe { rmsnorm_k(x, weight, eps, out) }
    }

    fn softmax(&self, x: &mut [f32]) {
        // SAFETY: avx2+fma verified in `Avx2::new`.
        unsafe { softmax_k(x) }
    }

    fn silu_mul(&self, gate: &mut [f32], up: &[f32]) {
        // SAFETY: avx2+fma verified in `Avx2::new`.
        unsafe { silu_mul_k(gate, up) }
    }

    fn rope(&self, head: &mut [f32], pos: usize, theta: f32) {
        // Not vectorised: cheap relative to matvec; the scalar path keeps exact parity.
        Scalar.rope(head, pos, theta);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::{check_elementwise, check_matvec_dtypes};

    fn backend() -> Option<Avx2> {
        let b = Avx2::new();
        if b.is_none() {
            eprintln!("AVX2/FMA not detected: skipping");
        }
        b
    }

    const FLOATS: [DType; 3] = [DType::F32, DType::F16, DType::BF16];

    #[test]
    fn float_matvec_matches_scalar() {
        if let Some(b) = backend() {
            check_matvec_dtypes(&b, &FLOATS, 21, 200).unwrap();
        }
    }

    fn qg(bits: u8) -> Vec<DType> {
        [32u8, 64, 128]
            .iter()
            .map(|&group| DType::QG { bits, group })
            .collect()
    }

    #[test]
    fn q8_0_matches_scalar() {
        if let Some(b) = backend() {
            check_matvec_dtypes(&b, &[DType::Q8_0], 24, 300).unwrap();
        }
    }

    #[test]
    fn qg4_matches_scalar() {
        if let Some(b) = backend() {
            check_matvec_dtypes(&b, &qg(4), 25, 200).unwrap();
        }
    }

    #[test]
    fn qg3_matches_scalar() {
        if let Some(b) = backend() {
            check_matvec_dtypes(&b, &qg(3), 26, 200).unwrap();
        }
    }

    #[test]
    fn qg2_matches_scalar() {
        if let Some(b) = backend() {
            check_matvec_dtypes(&b, &qg(2), 27, 200).unwrap();
        }
    }

    #[test]
    fn full_matvec_matches_scalar_all_dtypes() {
        if let Some(b) = backend() {
            crate::testkit::check_matvec(&b, 28, 100).unwrap();
        }
    }

    #[test]
    fn f16_software_fallback_matches_scalar() {
        if let Some(mut b) = backend() {
            b.f16c = false;
            check_matvec_dtypes(&b, &[DType::F16], 22, 200).unwrap();
        }
    }

    #[test]
    fn no_f16c_legacy_paths_match_scalar() {
        if let Some(mut b) = backend() {
            b.f16c = false;
            let mut all = vec![DType::Q8_0];
            all.extend(qg(4));
            all.extend(qg(3));
            all.extend(qg(2));
            check_matvec_dtypes(&b, &all, 29, 100).unwrap();
        }
    }

    #[test]
    fn row_grouping_is_bit_identical() {
        // The result of a row must not depend on which rows share its tile.
        if let Some(b) = backend() {
            let mut rng = crate::testkit::Rng::new(30);
            for dtype in crate::testkit::all_dtypes() {
                let (rows, cols) = (11usize, 256usize);
                let cols = if crate::testkit::is_float(dtype) {
                    cols + 5
                } else {
                    cols
                };
                let bytes = crate::testkit::random_weights(&mut rng, dtype, rows, cols);
                let w = WeightView::new(dtype, rows, cols, &bytes).unwrap();
                let x: Vec<f32> = (0..cols).map(|_| rng.range(-1.0, 1.0)).collect();
                let mut full = vec![0f32; rows];
                b.matvec(&w, &x, &mut full);
                let rb = w.row_bytes();
                for r in 0..rows {
                    let sub =
                        WeightView::new(dtype, 1, cols, &bytes[r * rb..(r + 1) * rb]).unwrap();
                    let mut one = [0f32];
                    b.matvec(&sub, &x, &mut one);
                    assert_eq!(one[0].to_bits(), full[r].to_bits(), "{dtype:?} row {r}");
                }
            }
        }
    }

    #[test]
    fn elementwise_matches_scalar() {
        if let Some(b) = backend() {
            check_elementwise(&b, 23, 300).unwrap();
        }
    }

    #[test]
    fn softmax_extremes() {
        if let Some(b) = backend() {
            let mut x: Vec<f32> = (0..19).map(|i| if i == 3 { 0.0 } else { -500.0 }).collect();
            b.softmax(&mut x);
            assert!((x.iter().sum::<f32>() - 1.0).abs() < 1e-6);
            assert!((x[3] - 1.0).abs() < 1e-6);
            let mut e: Vec<f32> = vec![];
            b.softmax(&mut e);
        }
    }
}
