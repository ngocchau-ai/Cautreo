//! QSA indexer score scan: one score per pooled block key `j` (`pk[j * HD .. (j+1) * HD]`,
//! f32), from `q` = `NH` heads of `HD`:
//!
//! ```text
//! for j in 0..n_vis:
//!     s = 0
//!     for h in 0..NH:  d = sum_k q[h][k] * pk[j][k];  s += max(0, d)
//!     out[j] = (s * sc, j)
//! ```
//!
//! The reference summation is a plain serial f32 sum over `k` (`Iterator::sum`), then the
//! head sums added in head order. At 256k (`n_vis = 65536`) this scan is 4 x 128 MAC per block
//! and 33.5 MB of `pk` read per layer per token: the serial add chain (128 dependent f32 adds
//! per head) is the bottleneck, not the FLOPs.
//!
//! Two AVX2 kernels, both reading `pk` once per block and reusing it for every head:
//!
//! * [`scan_exact`] — **bit-identical** to the scalar reference: 8 blocks `j` per group, one
//!   lane per block. The 8x8 block transpose (`pk[j0..j0+8][k..k+8]` -> one vector per `k`)
//!   turns the serial-`k` order into 8 lanes, so each lane performs exactly the reference's
//!   `((((0 + t0) + t1) + ...))` sequence with a separate `mul` and `add` (no FMA: the
//!   reference rounds the product and the sum separately). The head sum `max(0,d)` and `* sc`
//!   are also done lane-wise in head order, so every bit of `(s * sc, j)` matches.
//! * [`scan_fma`] — the classic reduction kernel: 2 blocks `j` x 4 heads = 8 `__m256`
//!   accumulators, one `_mm256_loadu_ps` of `pk` feeding 4 `_mm256_fmadd_ps`, horizontal sum
//!   per head at the end. Faster in FLOPs, but the 8-lane partial sums and the trailing
//!   horizontal sum are a different rounding order than the serial reference (epsilon, not
//!   bit-equal).
//!
//! `scan` dispatches: `CAUTREO_QSA_SCALAR=1` -> reference, `CAUTREO_QSA_FMA=1` -> FMA kernel,
//! otherwise the exact kernel when AVX2 is available, else the reference.
//!
//! AVX2 is used without FMA in [`scan_exact`]; `scan_fma` needs AVX2+FMA.
/// Elements per pooled block key (`pk` row / indexer head).
pub const HD: usize = 128;
/// Indexer heads.
pub const NH: usize = 4;

/// True when an AVX2 kernel may run (AVX2 detected, not forced off by env).
pub fn avail() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| {
        if forced_scalar() {
            return false;
        }
        #[cfg(target_arch = "x86_64")]
        {
            is_x86_feature_detected!("avx2")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

fn forced_scalar() -> bool {
    std::env::var_os("CAUTREO_QSA_SCALAR").as_deref() == Some(std::ffi::OsStr::new("1"))
}

fn forced_fma() -> bool {
    std::env::var_os("CAUTREO_QSA_FMA").as_deref() == Some(std::ffi::OsStr::new("1"))
}

/// `scan` for `n_vis` blocks: `out[j] = (s * sc, j)`.
///
/// `pk` must hold at least `n_vis * HD` floats; `q` at least `NH * HD`. `out` must have
/// `n_vis` entries.
pub fn scan(pk: &[f32], q: &[f32], n_vis: usize, sc: f32, out: &mut [(f32, u32)]) {
    assert!(out.len() >= n_vis);
    assert!(pk.len() >= n_vis * HD, "pk too short: {} < {}", pk.len(), n_vis * HD);
    assert!(q.len() >= NH * HD, "q too short: {}", q.len());
    #[cfg(target_arch = "x86_64")]
    if avail() {
        if forced_fma() && is_x86_feature_detected!("fma") {
            // SAFETY: AVX2+FMA detected; lengths asserted above.
            unsafe { scan_fma(pk, q, n_vis, sc, out) };
        } else {
            // SAFETY: AVX2 detected; lengths asserted above.
            unsafe { scan_exact(pk, q, n_vis, sc, out) };
        }
        return;
    }
    scan_scalar(pk, q, n_vis, sc, out);
}

/// Serial reference: the model's original loop, unchanged.
pub fn scan_scalar(pk: &[f32], q: &[f32], n_vis: usize, sc: f32, out: &mut [(f32, u32)]) {
    for j in 0..n_vis {
        let kj = &pk[j * HD..(j + 1) * HD];
        let mut s = 0f32;
        for qh in q[..NH * HD].chunks_exact(HD) {
            let d: f32 = qh.iter().zip(kj).map(|(a, b)| a * b).sum();
            s += d.max(0.0);
        }
        out[j] = (s * sc, j as u32);
    }
}

// ------------------------------------------------------------------ exact (AVX2, no FMA)

/// 8x8 f32 transpose: `row[i]` = 8 consecutive values of block `i`; out `r[c]` lane `i` is
/// `row[i][c]`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn transpose8(r: [std::arch::x86_64::__m256; 8]) -> [std::arch::x86_64::__m256; 8] {
    use std::arch::x86_64::*;
    let t0 = _mm256_unpacklo_ps(r[0], r[1]);
    let t1 = _mm256_unpackhi_ps(r[0], r[1]);
    let t2 = _mm256_unpacklo_ps(r[2], r[3]);
    let t3 = _mm256_unpackhi_ps(r[2], r[3]);
    let t4 = _mm256_unpacklo_ps(r[4], r[5]);
    let t5 = _mm256_unpackhi_ps(r[4], r[5]);
    let t6 = _mm256_unpacklo_ps(r[6], r[7]);
    let t7 = _mm256_unpackhi_ps(r[6], r[7]);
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

/// One `k` step of the exact kernel: `acc[h] += q[h][k] * v` for the 4 heads, where lane `i`
/// of `v` is `pk[j0 + i][k]`. Separate mul and add, matching the scalar two-rounding order.
#[cfg(target_arch = "x86_64")]
macro_rules! step_exact {
    ($acc:expr, $q:expr, $k:expr, $v:expr) => {{
        use std::arch::x86_64::*;
        let v = $v;
        $acc[0] = _mm256_add_ps($acc[0], _mm256_mul_ps(_mm256_broadcast_ss(&*$q.add($k)), v));
        $acc[1] = _mm256_add_ps($acc[1], _mm256_mul_ps(_mm256_broadcast_ss(&*$q.add(HD + $k)), v));
        $acc[2] = _mm256_add_ps($acc[2], _mm256_mul_ps(_mm256_broadcast_ss(&*$q.add(2 * HD + $k)), v));
        $acc[3] = _mm256_add_ps($acc[3], _mm256_mul_ps(_mm256_broadcast_ss(&*$q.add(3 * HD + $k)), v));
    }};
}

/// Finish a group: `s = (((max(0,d0)) + max(0,d1)) + max(0,d2)) + max(0,d3)`, `* sc`, store
/// with index `j = j0 + lane`. Head order and rounding match the reference.
#[cfg(target_arch = "x86_64")]
macro_rules! store_exact {
    ($acc:expr, $out:expr, $j0:expr, $sc:expr) => {{
        use std::arch::x86_64::*;
        let z = _mm256_setzero_ps();
        let mut s = _mm256_max_ps($acc[0], z);
        s = _mm256_add_ps(s, _mm256_max_ps($acc[1], z));
        s = _mm256_add_ps(s, _mm256_max_ps($acc[2], z));
        s = _mm256_add_ps(s, _mm256_max_ps($acc[3], z));
        s = _mm256_mul_ps(s, _mm256_set1_ps($sc));
        let mut v = [0f32; 8];
        _mm256_storeu_ps(v.as_mut_ptr(), s);
        for (i, x) in v.iter().enumerate() {
            $out[$j0 + i] = (*x, ($j0 + i) as u32);
        }
    }};
}

/// Bit-identical AVX2 scan: 8 blocks per group, one lane per block, serial `k` per lane.
/// Two groups (16 blocks) are interleaved so the serial add chains of the two groups hide
/// each other's latency.
///
/// # Safety
/// AVX2 must be available; `pk.len() >= n_vis * HD`, `q.len() >= NH * HD`, `out.len() >= n_vis`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn scan_exact(pk: &[f32], q: &[f32], n_vis: usize, sc: f32, out: &mut [(f32, u32)]) {
    use std::arch::x86_64::*;
    let pp = pk.as_ptr();
    let qp = q.as_ptr();
    let mut j0 = 0usize;
    // 8 blocks of HD per group: `pk` is read once (8 loads per 8 k) and reused for all heads.
    // SAFETY: every load/store below is inside `pk[..n_vis*HD]`, `q[..NH*HD]`, `out[..n_vis]`
    // (caller contract), and the AVX2 target feature is on.
    unsafe {
        while j0 + 16 <= n_vis {
            let mut acc = [_mm256_setzero_ps(); 4];
            let mut acc2 = [_mm256_setzero_ps(); 4];
            let base = pp.add(j0 * HD);
            let base2 = pp.add((j0 + 8) * HD);
            let mut k = 0usize;
            while k < HD {
                let mut r = [_mm256_setzero_ps(); 8];
                let mut r2 = [_mm256_setzero_ps(); 8];
                for i in 0..8 {
                    r[i] = _mm256_loadu_ps(base.add(i * HD + k));
                    r2[i] = _mm256_loadu_ps(base2.add(i * HD + k));
                }
                let c = transpose8(r);
                let c2 = transpose8(r2);
                step_exact!(acc, qp, k, c[0]);
                step_exact!(acc2, qp, k, c2[0]);
                step_exact!(acc, qp, k + 1, c[1]);
                step_exact!(acc2, qp, k + 1, c2[1]);
                step_exact!(acc, qp, k + 2, c[2]);
                step_exact!(acc2, qp, k + 2, c2[2]);
                step_exact!(acc, qp, k + 3, c[3]);
                step_exact!(acc2, qp, k + 3, c2[3]);
                step_exact!(acc, qp, k + 4, c[4]);
                step_exact!(acc2, qp, k + 4, c2[4]);
                step_exact!(acc, qp, k + 5, c[5]);
                step_exact!(acc2, qp, k + 5, c2[5]);
                step_exact!(acc, qp, k + 6, c[6]);
                step_exact!(acc2, qp, k + 6, c2[6]);
                step_exact!(acc, qp, k + 7, c[7]);
                step_exact!(acc2, qp, k + 7, c2[7]);
                k += 8;
            }
            store_exact!(acc, out, j0, sc);
            store_exact!(acc2, out, j0 + 8, sc);
            j0 += 16;
        }
        while j0 + 8 <= n_vis {
            let mut acc = [_mm256_setzero_ps(); 4];
            let base = pp.add(j0 * HD);
            let mut k = 0usize;
            while k < HD {
                let mut r = [_mm256_setzero_ps(); 8];
                for i in 0..8 {
                    r[i] = _mm256_loadu_ps(base.add(i * HD + k));
                }
                let c = transpose8(r);
                step_exact!(acc, qp, k, c[0]);
                step_exact!(acc, qp, k + 1, c[1]);
                step_exact!(acc, qp, k + 2, c[2]);
                step_exact!(acc, qp, k + 3, c[3]);
                step_exact!(acc, qp, k + 4, c[4]);
                step_exact!(acc, qp, k + 5, c[5]);
                step_exact!(acc, qp, k + 6, c[6]);
                step_exact!(acc, qp, k + 7, c[7]);
                k += 8;
            }
            store_exact!(acc, out, j0, sc);
            j0 += 8;
        }
    }
    // Tail (< 8 blocks): the reference loop.
    for j in j0..n_vis {
        let kj = &pk[j * HD..(j + 1) * HD];
        let mut s = 0f32;
        for qh in q[..NH * HD].chunks_exact(HD) {
            let d: f32 = qh.iter().zip(kj).map(|(a, b)| a * b).sum();
            s += d.max(0.0);
        }
        out[j] = (s * sc, j as u32);
    }
}

// ------------------------------------------------------------------ FMA reduction (AVX2+FMA)

/// Horizontal sum of 8 lanes (pairwise tree: same shape as `avx2::hsum`, not an exact replica
/// of any scalar order — this kernel is epsilon-level by design).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps::<1>(s, s));
    _mm_cvtss_f32(s)
}

/// Classic reduction kernel: 8 lanes over `k`, 2 blocks x 4 heads = 8 accumulators, `pk` loaded
/// once and used by all 4 heads (FMA). Epsilon-level vs the serial reference.
///
/// # Safety
/// AVX2+FMA must be available; `pk.len() >= n_vis * HD`, `q.len() >= NH * HD`,
/// `out.len() >= n_vis`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn scan_fma(pk: &[f32], q: &[f32], n_vis: usize, sc: f32, out: &mut [(f32, u32)]) {
    use std::arch::x86_64::*;
    let pp = pk.as_ptr();
    let qp = q.as_ptr();
    let mut j0 = 0usize;
    // SAFETY: as for `scan_exact`; AVX2+FMA target feature on.
    unsafe {
        while j0 + 2 <= n_vis {
            let mut a = [_mm256_setzero_ps(); 4];
            let mut b = [_mm256_setzero_ps(); 4];
            let (pa, pb) = (pp.add(j0 * HD), pp.add((j0 + 1) * HD));
            let mut k = 0usize;
            while k < HD {
                let ka = _mm256_loadu_ps(pa.add(k));
                let kb = _mm256_loadu_ps(pb.add(k));
                let mut h = 0usize;
                while h < NH {
                    let qv = _mm256_loadu_ps(qp.add(h * HD + k));
                    a[h] = _mm256_fmadd_ps(qv, ka, a[h]);
                    b[h] = _mm256_fmadd_ps(qv, kb, b[h]);
                    h += 1;
                }
                k += 8;
            }
            let sa: f32 = (0..NH).map(|h| hsum(a[h]).max(0.0)).sum();
            let sb: f32 = (0..NH).map(|h| hsum(b[h]).max(0.0)).sum();
            out[j0] = (sa * sc, j0 as u32);
            out[j0 + 1] = (sb * sc, (j0 + 1) as u32);
            j0 += 2;
        }
    }
    for j in j0..n_vis {
        let kj = &pk[j * HD..(j + 1) * HD];
        let mut s = 0f32;
        for qh in q[..NH * HD].chunks_exact(HD) {
            let d: f32 = qh.iter().zip(kj).map(|(a, b)| a * b).sum();
            s += d.max(0.0);
        }
        out[j] = (s * sc, j as u32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill(v: &mut [f32], mut s: u64) {
        for x in v.iter_mut() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            // roughly normal-ish, unit scale like post-rmsnorm keys
            let u = |s: u64| (s >> 11) as f32 / (1u64 << 53) as f32;
            *x = (u(s) - 0.5) + (u(s.rotate_left(29)) - 0.5) + (u(s.rotate_left(47)) - 0.5);
        }
    }

    fn case(n_vis: usize) -> (Vec<f32>, Vec<f32>, f32) {
        let mut pk = vec![0f32; n_vis * HD];
        let mut q = vec![0f32; NH * HD];
        fill(&mut pk, 0x1234_5678_9abc_def0);
        fill(&mut q, 0x0fed_cba9_8765_4321);
        (pk, q, 1.0 / (HD as f32).sqrt())
    }

    #[test]
    fn exact_matches_scalar_bit_for_bit() {
        for n in [1usize, 7, 8, 9, 16, 33, 512] {
            let (pk, q, sc) = case(n);
            let mut r = vec![(0f32, 0u32); n];
            let mut e = vec![(0f32, 0u32); n];
            scan_scalar(&pk, &q, n, sc, &mut r);
            if avail() {
                // SAFETY: AVX2 detected by `avail()`.
                unsafe { scan_exact(&pk, &q, n, sc, &mut e) };
                for j in 0..n {
                    assert_eq!(r[j].1, e[j].1);
                    assert_eq!(
                        r[j].0.to_bits(),
                        e[j].0.to_bits(),
                        "n={n} j={j}: {} vs {}",
                        r[j].0,
                        e[j].0
                    );
                }
            }
        }
    }

    #[test]
    fn fma_is_close_to_scalar() {
        let n = 64;
        let (pk, q, sc) = case(n);
        let mut r = vec![(0f32, 0u32); n];
        let mut f = vec![(0f32, 0u32); n];
        scan_scalar(&pk, &q, n, sc, &mut r);
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: features checked.
            unsafe { scan_fma(&pk, &q, n, sc, &mut f) };
            let mut m = 0f32;
            for j in 0..n {
                assert_eq!(r[j].1, f[j].1);
                m = m.max((r[j].0 - f[j].0).abs());
            }
            assert!(m < 1e-5, "max abs diff {m}");
        }
    }

    #[test]
    fn scan_dispatch_matches_scalar() {
        let n = 40;
        let (pk, q, sc) = case(n);
        let mut r = vec![(0f32, 0u32); n];
        let mut d = vec![(0f32, 0u32); n];
        scan_scalar(&pk, &q, n, sc, &mut r);
        scan(&pk, &q, n, sc, &mut d);
        for j in 0..n {
            assert_eq!(r[j].0.to_bits(), d[j].0.to_bits());
            assert_eq!(r[j].1, d[j].1);
        }
    }

    #[test]
    fn transpose8_is_column_major() {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            let mut m = [0f32; 64];
            for r in 0..8 {
                for c in 0..8 {
                    m[r * 8 + c] = (r * 10 + c) as f32;
                }
            }
            // SAFETY: AVX2 checked; 64 floats.
            unsafe {
                let mut rows = [std::arch::x86_64::_mm256_setzero_ps(); 8];
                for r in 0..8 {
                    rows[r] = std::arch::x86_64::_mm256_loadu_ps(m.as_ptr().add(r * 8));
                }
                let t = transpose8(rows);
                let mut o = [0f32; 64];
                for r in 0..8 {
                    std::arch::x86_64::_mm256_storeu_ps(o.as_mut_ptr().add(r * 8), t[r]);
                }
                for c in 0..8 {
                    for r in 0..8 {
                        assert_eq!(o[c * 8 + r], (r * 10 + c) as f32, "c={c} r={r}");
                    }
                }
            }
        }
    }
}
