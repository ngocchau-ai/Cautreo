//! AVX-512F backend (x86_64). 16-lane matvec kernels for F32/F16/BF16/Q8_0/QG{2,3,4}; the
//! element-wise ops and any dtype without a 512-bit kernel delegate to the AVX2 backend (every
//! AVX-512F CPU also has AVX2+FMA). Reachable only through [`Avx512`], which is built after
//! `is_x86_feature_detected!("avx512f")`. Tests run only on CPUs that report AVX-512F.
// AVX-512 intrinsics are stable since Rust 1.89 while the workspace MSRV is 1.80. Raising the
// workspace `rust-version` is a WS0 decision (reported); until then allow it for this module only.
#![allow(clippy::incompatible_msrv)]
use crate::avx2::{read_codes, Avx2};
use crate::Backend;
use cautreo_tensor::{f16_to_f32, DType, WeightView};
use core::arch::x86_64::*;

/// AVX-512F backend. Construct with [`Avx512::new`], which checks the CPU.
pub struct Avx512 {
    avx2: Avx2,
}

impl Avx512 {
    /// `Some` only when the CPU supports AVX-512F (plus AVX2+FMA for the delegated paths).
    pub fn new() -> Option<Self> {
        if is_x86_feature_detected!("avx512f") {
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

macro_rules! float_dot512 {
    ($name:ident, $esz:expr, $load:ident, $tail:expr) => {
        #[target_feature(enable = "avx512f,avx2,fma")]
        unsafe fn $name(row: &[u8], x: &[f32]) -> f32 {
            let n = x.len();
            assert!(row.len() >= n * $esz, "row shorter than x");
            let (rp, xp) = (row.as_ptr(), x.as_ptr());
            let mut acc = [_mm512_setzero_ps(); 4];
            let mut i = 0;
            // SAFETY: `row.len() >= n*esz` (asserted), `x.len() == n`; each load reads 16
            // elements at index < n.
            unsafe {
                while i + 64 <= n {
                    for (k, a) in acc.iter_mut().enumerate() {
                        let w = $load(rp.add((i + 16 * k) * $esz));
                        *a = _mm512_fmadd_ps(w, _mm512_loadu_ps(xp.add(i + 16 * k)), *a);
                    }
                    i += 64;
                }
                while i + 16 <= n {
                    let w = $load(rp.add(i * $esz));
                    acc[0] = _mm512_fmadd_ps(w, _mm512_loadu_ps(xp.add(i)), acc[0]);
                    i += 16;
                }
            }
            let v = _mm512_add_ps(_mm512_add_ps(acc[0], acc[1]), _mm512_add_ps(acc[2], acc[3]));
            let mut s = _mm512_reduce_add_ps(v);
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

float_dot512!(dot_f32, 4, load16_f32, tail_f32);
float_dot512!(dot_f16, 2, load16_f16, tail_f16);
float_dot512!(dot_bf16, 2, load16_bf16, tail_bf16);

/// Q8_0 row dot (see the AVX2 kernel for the layout); 16 weights per step.
#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn dot_q8_0(row: &[u8], x: &[f32]) -> f32 {
    let n = x.len();
    assert!(n % 32 == 0 && row.len() >= n / 32 * 34, "bad Q8_0 row");
    let (rp, xp) = (row.as_ptr(), x.as_ptr());
    let mut acc = _mm512_setzero_ps();
    // SAFETY: block b spans bytes [34b, 34b+34) < row.len() and x[32b..32b+32) < n (asserted);
    // x86 is little-endian so the unaligned u16 read is the f16 scale.
    unsafe {
        for b in 0..n / 32 {
            let blk = rp.add(b * 34);
            let d = f16_to_f32((blk as *const u16).read_unaligned());
            let (q, xb) = (blk.add(2), xp.add(b * 32));
            let mut s = [_mm512_setzero_ps(); 2];
            for (k, sk) in s.iter_mut().enumerate() {
                let v = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                    q.add(16 * k) as *const __m128i
                )));
                *sk = _mm512_fmadd_ps(v, _mm512_loadu_ps(xb.add(16 * k)), *sk);
            }
            acc = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_add_ps(s[0], s[1]), acc);
        }
    }
    _mm512_reduce_add_ps(acc)
}

/// QG row dot, `BITS` in {2,3,4}; 16 codes (2*BITS bytes) per step. See the AVX2 kernel for the
/// layout: two 8-code words are broadcast into the low/high halves, shifted per lane and masked.
#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn dot_qg<const BITS: usize>(row: &[u8], x: &[f32], group: usize) -> f32 {
    let n = x.len();
    let bb = 4 + group * BITS / 8;
    assert!(
        group % 32 == 0 && n % group == 0 && row.len() >= n / group * bb,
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
    let mask = _mm512_set1_epi32((1 << BITS) - 1);
    let (rp, xp) = (row.as_ptr(), x.as_ptr());
    let (mut acc_q, mut acc_z) = (_mm512_setzero_ps(), _mm512_setzero_ps());
    // SAFETY: block k spans [bb*k, bb*k+bb) <= row.len() (asserted). For j < group/16 the two
    // code reads touch bytes [4 + 2*BITS*j, 4 + 2*BITS*(j+1)) inside the block; x reads touch
    // [k*group, (k+1)*group) <= n. x86 is little-endian.
    unsafe {
        for k in 0..n / group {
            let blk = rp.add(k * bb);
            let s = f16_to_f32((blk as *const u16).read_unaligned());
            let z = f16_to_f32((blk.add(2) as *const u16).read_unaligned());
            let (codes, xb) = (blk.add(4), xp.add(k * group));
            let mut qa = [_mm512_setzero_ps(); 4];
            let mut xa = [_mm512_setzero_ps(); 4];
            for j in 0..group / 16 {
                let c = codes.add(2 * BITS * j);
                let lo = read_codes::<BITS>(c) as i32;
                let hi = read_codes::<BITS>(c.add(BITS)) as i32;
                let words =
                    _mm512_mask_blend_epi32(0xFF00, _mm512_set1_epi32(lo), _mm512_set1_epi32(hi));
                let q = _mm512_and_si512(_mm512_srlv_epi32(words, shifts), mask);
                let xv = _mm512_loadu_ps(xb.add(16 * j));
                qa[j & 3] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(q), xv, qa[j & 3]);
                xa[j & 3] = _mm512_add_ps(xa[j & 3], xv);
            }
            let qs = _mm512_add_ps(_mm512_add_ps(qa[0], qa[1]), _mm512_add_ps(qa[2], qa[3]));
            let xs = _mm512_add_ps(_mm512_add_ps(xa[0], xa[1]), _mm512_add_ps(xa[2], xa[3]));
            acc_q = _mm512_fmadd_ps(_mm512_set1_ps(s), qs, acc_q);
            acc_z = _mm512_fmadd_ps(_mm512_set1_ps(z), xs, acc_z);
        }
    }
    _mm512_reduce_add_ps(acc_q) + _mm512_reduce_add_ps(acc_z)
}

impl Backend for Avx512 {
    fn name(&self) -> &'static str {
        "avx512"
    }

    fn matvec(&self, w: &WeightView<'_>, x: &[f32], y: &mut [f32]) {
        assert_eq!(x.len(), w.cols);
        assert_eq!(y.len(), w.rows);
        macro_rules! rows {
            ($row:ident => $e:expr) => {
                for (r, out) in y.iter_mut().enumerate() {
                    let $row = w.row(r);
                    // SAFETY: `Avx512` exists only if avx512f (which implies avx2+fma, also
                    // checked by `Avx2::new`) was detected at construction; kernels assert shapes.
                    *out = unsafe { $e };
                }
            };
        }
        match w.dtype {
            DType::F32 => rows!(row => dot_f32(row, x)),
            DType::F16 => rows!(row => dot_f16(row, x)),
            DType::BF16 => rows!(row => dot_bf16(row, x)),
            DType::Q8_0 => rows!(row => dot_q8_0(row, x)),
            DType::QG { bits: 4, group } => rows!(row => dot_qg::<4>(row, x, group as usize)),
            DType::QG { bits: 3, group } => rows!(row => dot_qg::<3>(row, x, group as usize)),
            DType::QG { bits: 2, group } => rows!(row => dot_qg::<2>(row, x, group as usize)),
            _ => self.avx2.matvec(w, x, y),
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
