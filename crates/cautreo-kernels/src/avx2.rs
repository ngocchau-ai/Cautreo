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
}

impl Avx2 {
    /// `Some` only when the CPU supports AVX2 and FMA (F16C is used when also present).
    pub fn new() -> Option<Self> {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            Some(Self {
                f16c: is_x86_feature_detected!("f16c"),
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

float_dot!(dot_f32, "avx2,fma", 4, load8_f32, tail_f32);
float_dot!(dot_f16c, "avx2,fma,f16c", 2, load8_f16c, tail_f16);
float_dot!(dot_f16_soft, "avx2,fma", 2, load8_f16_soft, tail_f16);
float_dot!(dot_bf16, "avx2,fma", 2, load8_bf16, tail_bf16);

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
            ($kernel:ident) => {
                for (r, out) in y.iter_mut().enumerate() {
                    // SAFETY: `Avx2` exists only if avx2+fma (and f16c for `dot_f16c`, checked
                    // via `self.f16c`) were detected at construction.
                    *out = unsafe { $kernel(w.row(r), x) };
                }
            };
        }
        match w.dtype {
            DType::F32 => rows!(dot_f32),
            DType::F16 if self.f16c => rows!(dot_f16c),
            DType::F16 => rows!(dot_f16_soft),
            DType::BF16 => rows!(dot_bf16),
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

    #[test]
    fn f16_software_fallback_matches_scalar() {
        if let Some(mut b) = backend() {
            b.f16c = false;
            check_matvec_dtypes(&b, &[DType::F16], 22, 200).unwrap();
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
