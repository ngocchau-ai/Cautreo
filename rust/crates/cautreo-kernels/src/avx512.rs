//! AVX-512F backend (x86_64). 16-lane matvec kernels for F32/F16/BF16/Q8_0/QG{2,3,4}; the
//! element-wise ops and any dtype without a 512-bit kernel delegate to the AVX2 backend (every
//! AVX-512F CPU also has AVX2+FMA). Reachable only through [`Avx512`], which is built after
//! `is_x86_feature_detected!("avx512f")` (and F16C, used for the hardware f16 scale/zero
//! conversion). Tests run only on CPUs that report AVX-512F.
//!
//! The matvec kernels work on tiles of 4 rows (1 for the remainder) so every `x` load is shared
//! by 4 weight streams. The per-row arithmetic does not depend on the tile size, so results are
//! bit-identical however rows are grouped (and therefore for any thread partition).
use crate::avx2::{drive_tiles, read_codes, Avx2};
use crate::Backend;
use cautreo_tensor::{f16_to_f32, DType, WeightView};
use core::arch::x86_64::*;

/// AVX-512F backend. Construct with [`Avx512::new`], which checks the CPU.
pub struct Avx512 {
    avx2: Avx2,
}

impl Avx512 {
    /// `Some` only when the CPU supports AVX-512F and F16C (plus AVX2+FMA for the delegated
    /// paths).
    pub fn new() -> Option<Self> {
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("f16c") {
            Some(Self { avx2: Avx2::new()? })
        } else {
            None
        }
    }
}

/// SAFETY (all loaders): caller guarantees 16 elements are readable at `p` (unaligned is fine).
#[inline]
#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn load16_f32(p: *const u8) -> __m512 {
    // SAFETY: see loader contract.
    unsafe { _mm512_loadu_ps(p as *const f32) }
}

#[inline]
#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn load16_f16(p: *const u8) -> __m512 {
    // SAFETY: see loader contract (32 bytes).
    unsafe { _mm512_cvtph_ps(_mm256_loadu_si256(p as *const __m256i)) }
}

#[inline]
#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn load16_bf16(p: *const u8) -> __m512 {
    // SAFETY: see loader contract (32 bytes); bf16 is the top half of an f32.
    unsafe {
        _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
            _mm256_loadu_si256(p as *const __m256i),
        )))
    }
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

/// Defines `unsafe fn $name<R>(rows: [*const u8; R], rb: usize, x: &[f32]) -> [f32; R]`: dots of
/// `R` encoded float rows (each `rb` readable bytes) with `x`. Two accumulators per row.
macro_rules! float_tile512 {
    ($name:ident, $esz:expr, $load:ident, $tail:expr) => {
        #[target_feature(enable = "avx512f,avx2,fma")]
        #[allow(clippy::needless_range_loop)]
        unsafe fn $name<const R: usize>(rows: [*const u8; R], rb: usize, x: &[f32]) -> [f32; R] {
            let n = x.len();
            assert!(rb >= n * $esz, "row shorter than x");
            let xp = x.as_ptr();
            let mut acc = [[_mm512_setzero_ps(); 2]; R];
            let mut i = 0;
            // SAFETY: every row has `rb >= n*esz` readable bytes (caller contract, asserted
            // above) and `x.len() == n`; each load reads 16 elements at index < n.
            unsafe {
                while i + 32 <= n {
                    let x0 = _mm512_loadu_ps(xp.add(i));
                    let x1 = _mm512_loadu_ps(xp.add(i + 16));
                    for r in 0..R {
                        acc[r][0] = _mm512_fmadd_ps($load(rows[r].add(i * $esz)), x0, acc[r][0]);
                        acc[r][1] =
                            _mm512_fmadd_ps($load(rows[r].add((i + 16) * $esz)), x1, acc[r][1]);
                    }
                    i += 32;
                }
                while i + 16 <= n {
                    let x0 = _mm512_loadu_ps(xp.add(i));
                    for r in 0..R {
                        acc[r][0] = _mm512_fmadd_ps($load(rows[r].add(i * $esz)), x0, acc[r][0]);
                    }
                    i += 16;
                }
            }
            let mut out = [0f32; R];
            for r in 0..R {
                let mut s = _mm512_reduce_add_ps(_mm512_add_ps(acc[r][0], acc[r][1]));
                // SAFETY: row r has `rb` readable bytes (caller contract).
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

float_tile512!(tile_f32, 4, load16_f32, tail_f32);
float_tile512!(tile_f16, 2, load16_f16, tail_f16);
float_tile512!(tile_bf16, 2, load16_bf16, tail_bf16);

/// Broadcasts the f16 at `p` (2 readable bytes) as f32 to all 16 lanes (hardware conversion).
#[inline]
#[target_feature(enable = "avx512f,f16c")]
unsafe fn bcast_f16(p: *const u8) -> __m512 {
    // SAFETY: caller guarantees 2 readable bytes; unaligned read; x86 is little-endian.
    let v = unsafe { (p as *const u16).read_unaligned() };
    _mm512_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(v as i32)))
}

/// Q8_0 tile: blocks of f16 scale + 32 i8; `x.len()` must be a multiple of 32.
#[target_feature(enable = "avx512f,avx2,fma,f16c")]
#[allow(clippy::needless_range_loop)]
unsafe fn tile_q8_0<const R: usize>(rows: [*const u8; R], rb: usize, x: &[f32]) -> [f32; R] {
    let n = x.len();
    assert!(n.is_multiple_of(32) && rb >= n / 32 * 34, "bad Q8_0 row");
    let xp = x.as_ptr();
    let mut acc = [_mm512_setzero_ps(); R];
    // SAFETY: block b of each row spans bytes [34b, 34b+34) <= rb (asserted) and reads
    // x[32b..32b+32) <= n; the scale read is the first 2 bytes of the block.
    unsafe {
        for b in 0..n / 32 {
            let x0 = _mm512_loadu_ps(xp.add(b * 32));
            let x1 = _mm512_loadu_ps(xp.add(b * 32 + 16));
            for r in 0..R {
                let blk = rows[r].add(b * 34);
                let d = bcast_f16(blk);
                let q0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                    blk.add(2) as *const __m128i
                )));
                let q1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                    blk.add(18) as *const __m128i
                )));
                let s = _mm512_fmadd_ps(q1, x1, _mm512_mul_ps(q0, x0));
                acc[r] = _mm512_fmadd_ps(d, s, acc[r]);
            }
        }
    }
    let mut out = [0f32; R];
    for r in 0..R {
        out[r] = _mm512_reduce_add_ps(acc[r]);
    }
    out
}

/// Unpacks 16 codes of `BITS` bits (exactly `2*BITS` bytes at `p`, no over-read) to 16 u32 lanes.
///
/// # Safety
/// `p` must be valid for reading `2*BITS` bytes.
#[inline]
#[target_feature(enable = "avx512f,avx2")]
unsafe fn unpack16<const BITS: usize>(p: *const u8, shifts: __m512i, mask: __m512i) -> __m512i {
    // SAFETY: caller guarantees 2*BITS readable bytes; the reads below cover exactly that.
    let words = unsafe {
        if BITS == 2 {
            _mm512_set1_epi32((p as *const i32).read_unaligned())
        } else {
            let lo = read_codes::<BITS>(p) as i32;
            let hi = read_codes::<BITS>(p.add(BITS)) as i32;
            _mm512_mask_blend_epi32(0xFF00, _mm512_set1_epi32(lo), _mm512_set1_epi32(hi))
        }
    };
    _mm512_and_si512(_mm512_srlv_epi32(words, shifts), mask)
}

/// QG tile for `BITS` in {2,3,4}: blocks of `group` weights = f16 scale, f16 zero, then
/// little-endian bit-packed codes (code i at bit i*BITS); w = s*q + z so per block
/// dot = s*sum(q*x) + z*sum(x). The `sum(x)` is shared by all rows of the tile.
#[target_feature(enable = "avx512f,avx2,fma,f16c")]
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
    let shifts = _mm512_setr_epi32(
        0,
        b,
        2 * b,
        3 * b,
        4 * b,
        5 * b,
        6 * b,
        7 * b,
        0,
        b,
        2 * b,
        3 * b,
        4 * b,
        5 * b,
        6 * b,
        7 * b,
    );
    let shifts2 = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    let shifts = if BITS == 2 { shifts2 } else { shifts };
    let mask = _mm512_set1_epi32((1 << BITS) - 1);
    let xp = x.as_ptr();
    let mut acc = [_mm512_setzero_ps(); R];
    let mut accz = [_mm512_setzero_ps(); R];
    // SAFETY: block k of each row spans [bb*k, bb*k+bb) <= rb (asserted). For j < group/16 the
    // code read touches bytes [4 + 2*BITS*j, 4 + 2*BITS*(j+1)) inside the block; the header read
    // is the first 4 bytes; x reads touch [k*group, (k+1)*group) <= n. x86 is little-endian.
    unsafe {
        for k in 0..n / group {
            let xb = xp.add(k * group);
            let mut qs = [[_mm512_setzero_ps(); 2]; R];
            let mut xs = _mm512_setzero_ps();
            for j in 0..group / 16 {
                let xv = _mm512_loadu_ps(xb.add(16 * j));
                xs = _mm512_add_ps(xs, xv);
                for r in 0..R {
                    let c = rows[r].add(k * bb + 4 + 2 * BITS * j);
                    let q = _mm512_cvtepi32_ps(unpack16::<BITS>(c, shifts, mask));
                    qs[r][j & 1] = _mm512_fmadd_ps(q, xv, qs[r][j & 1]);
                }
            }
            for r in 0..R {
                let hdr = rows[r].add(k * bb);
                let sz = _mm_cvtph_ps(_mm_cvtsi32_si128((hdr as *const i32).read_unaligned()));
                let s = _mm512_broadcastss_ps(sz);
                let z = _mm512_broadcastss_ps(_mm_shuffle_ps::<1>(sz, sz));
                acc[r] = _mm512_fmadd_ps(s, _mm512_add_ps(qs[r][0], qs[r][1]), acc[r]);
                accz[r] = _mm512_fmadd_ps(z, xs, accz[r]);
            }
        }
    }
    let mut out = [0f32; R];
    for r in 0..R {
        out[r] = _mm512_reduce_add_ps(_mm512_add_ps(acc[r], accz[r]));
    }
    out
}

impl Backend for Avx512 {
    fn name(&self) -> &'static str {
        "avx512"
    }

    fn matvec(&self, w: &WeightView<'_>, x: &[f32], y: &mut [f32]) {
        assert_eq!(x.len(), w.cols);
        assert_eq!(y.len(), w.rows);
        let rb = w.row_bytes();
        macro_rules! tiles {
            ($k:ident $(, $g:expr)?) => {
                // SAFETY: `Avx512` exists only if avx512f+f16c (and avx2+fma via `Avx2::new`)
                // were detected at construction; `drive_tiles` passes row pointers that each
                // have `rb` readable bytes, and the kernels assert the row/x shape.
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
            DType::F16 => tiles!(tile_f16),
            DType::BF16 => tiles!(tile_bf16),
            d if crate::kquant::is_kquant(d) && crate::q8_int8() => crate::kquant::matvec(w, x, y, false),
            DType::Q8_0 if crate::avx2::q8_int8() && is_x86_feature_detected!("f16c") => {
                crate::avx2::matvec_q8_0_i8(w, x, y)
            }
            DType::Q8_0 => tiles!(tile_q8_0),
            DType::QG { bits: 4, group } => tiles!(tile_qg::<4>, group as usize),
            DType::QG { bits: 3, group } => tiles!(tile_qg::<3>, group as usize),
            DType::QG { bits: 2, group } => tiles!(tile_qg::<2>, group as usize),
            _ => self.avx2.matvec(w, x, y),
        }
    }

    fn kquant_mode(&self) -> Option<bool> {
        crate::q8_int8().then_some(false)
    }

    unsafe fn matmul(&self, w: &WeightView<'_>, xs: &[f32], n: usize, ys: *mut f32, ld: usize) {
        // SAFETY: forwarded contract; avx512f implies avx2+fma, f16c checked at runtime.
        unsafe {
            if crate::kquant::is_kquant(w.dtype) && crate::q8_int8() {
                return crate::kquant::matmul(w, xs, n, ys, ld, false);
            }
            if w.dtype == DType::Q8_0
                && crate::avx2::q8_int8()
                && is_x86_feature_detected!("f16c")
                && w.cols.is_multiple_of(32)
            {
                crate::avx2::matmul_q8_0_i8(w, xs, n, ys, ld)
            } else {
                crate::matmul_by_matvec(self, w, xs, n, ys, ld)
            }
        }
    }

    fn rmsnorm(&self, x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
        self.avx2.rmsnorm(x, weight, eps, out);
    }

    fn softmax(&self, x: &mut [f32]) {
        self.avx2.softmax(x);
    }

    fn silu_mul(&self, gate: &mut [f32], up: &[f32]) {
        self.avx2.silu_mul(gate, up);
    }

    fn rope(&self, head: &mut [f32], pos: usize, theta: f32) {
        self.avx2.rope(head, pos, theta);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::{check_elementwise, check_matvec};

    fn backend() -> Option<Avx512> {
        let b = Avx512::new();
        if b.is_none() {
            eprintln!("AVX-512F not detected: skipping (code compiled, not exercised)");
        }
        b
    }

    #[test]
    fn matvec_all_dtypes_match_scalar() {
        if let Some(b) = backend() {
            check_matvec(&b, 41, 200).unwrap();
        }
    }

    #[test]
    fn elementwise_matches_scalar() {
        if let Some(b) = backend() {
            check_elementwise(&b, 42, 100).unwrap();
        }
    }

    #[test]
    fn parallel_identical() {
        if let Some(b) = backend() {
            let mut rng = crate::testkit::Rng::new(43);
            let dtype = DType::QG { bits: 3, group: 64 };
            let bytes = crate::testkit::random_weights(&mut rng, dtype, 37, 256);
            let w = WeightView::new(dtype, 37, 256, &bytes).unwrap();
            let x: Vec<f32> = (0..256).map(|_| rng.range(-1.0, 1.0)).collect();
            let mut a = vec![0f32; 37];
            b.matvec(&w, &x, &mut a);
            let mut p = vec![0f32; 37];
            crate::parallel::matvec_parallel(&b, &w, &x, &mut p, 5);
            assert!(a.iter().zip(&p).all(|(u, v)| u.to_bits() == v.to_bits()));
        }
    }
}
