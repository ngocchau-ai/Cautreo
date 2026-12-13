//! B1/B2: Q8_0 weights pre-packed on disk ("p4u8"), read straight from the mmap.
//!
//! Layout of a packed tensor (rows % 4 == 0, cols % 32 == 0): the same bytes as Q8_0, grouped by
//! 4 rows. For each group g and block b, 136 bytes at `(g * nb + b) * 136`:
//! `[4 x f16 scale of rows 4g..4g+3][4 x 32 u8 = (i8 weight) ^ 0x80]`.
//! 4 rows x 34 bytes = 136 bytes, so a packed tensor has exactly the size and offsets of the
//! original, and any 4-aligned row range of it is itself a valid packed sub-tensor.
//!
//! B2: weights are stored unsigned (w + 128) so `vpdpbusd` takes them directly; the activation
//! side carries, per block and per 4-lane group, `-128 * sum(x[4j..4j+4])`, used as the
//! accumulator's start value. The integer block sum is exactly `sum(w * x)`, and the f32 steps
//! are the same operations in the same order as `tile_q8_0_i8_vnni`: results are bit-identical.
use cautreo_tensor::{f16_to_f32, DType, WeightView};

/// Group of 4 rows x one 32-column block.
pub const GROUP_BLOCK_BYTES: usize = 136;

struct Range {
    start: usize,
    end: usize,
    rb: usize,
}

static REG: std::sync::RwLock<Vec<Range>> = std::sync::RwLock::new(Vec::new());

/// True when this CPU can run packed tensors (AVX-512 F/BW/VL + VNNI + F16C + FMA).
pub fn packed_supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vnni")
            && is_x86_feature_detected!("f16c")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Registers `bytes` (a whole packed Q8_0 tensor of `rows x cols`) so kernels recognise it.
/// The bytes must stay mapped for the life of the process (they are the model's mmap).
pub fn register_packed(bytes: &[u8], rows: usize, cols: usize) -> Result<(), String> {
    if !cols.is_multiple_of(32) || !rows.is_multiple_of(4) {
        return Err(format!("packed tensor {rows}x{cols}: rows%4 or cols%32 != 0"));
    }
    let rb = cols / 32 * 34;
    if bytes.len() != rows * rb {
        return Err(format!("packed tensor {rows}x{cols}: {} bytes", bytes.len()));
    }
    let start = bytes.as_ptr() as usize;
    let mut g = REG.write().unwrap_or_else(|e| e.into_inner());
    g.push(Range {
        start,
        end: start + bytes.len(),
        rb,
    });
    g.sort_by_key(|r| r.start);
    Ok(())
}

/// Whether `w` is (a 4-aligned row range of) a registered packed tensor.
/// Panics if it lies inside one but is not 4-row aligned (a split that would misread groups).
pub fn is_packed(w: &WeightView<'_>) -> bool {
    if w.dtype != DType::Q8_0 {
        return false;
    }
    let p = w.bytes.as_ptr() as usize;
    let g = REG.read().unwrap_or_else(|e| e.into_inner());
    if g.is_empty() {
        return false;
    }
    let i = g.partition_point(|r| r.start <= p);
    if i == 0 {
        return false;
    }
    let r = &g[i - 1];
    if p >= r.end {
        return false;
    }
    assert!(
        (p - r.start).is_multiple_of(4 * r.rb) && w.rows.is_multiple_of(4),
        "packed weight view not aligned to 4-row groups"
    );
    true
}

/// Packs a Q8_0 tensor (`rows x cols`, rows % 4 == 0) into the p4u8 layout.
pub fn pack_q8_0(src: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let nb = cols / 32;
    let rb = nb * 34;
    assert!(rows.is_multiple_of(4) && cols.is_multiple_of(32) && src.len() == rows * rb);
    let mut out = vec![0u8; src.len()];
    for g in 0..rows / 4 {
        for b in 0..nb {
            let o = (g * nb + b) * GROUP_BLOCK_BYTES;
            for r in 0..4 {
                let s = &src[(g * 4 + r) * rb + b * 34..][..34];
                out[o + 2 * r..o + 2 * r + 2].copy_from_slice(&s[..2]);
                for k in 0..32 {
                    out[o + 8 + 32 * r + k] = s[2 + k] ^ 0x80;
                }
            }
        }
    }
    out
}

/// Inverse of [`pack_q8_0`] (tests and tools).
pub fn unpack_q8_0(src: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let nb = cols / 32;
    let rb = nb * 34;
    let mut out = vec![0u8; src.len()];
    for g in 0..rows / 4 {
        for b in 0..nb {
            let o = (g * nb + b) * GROUP_BLOCK_BYTES;
            for r in 0..4 {
                let d = &mut out[(g * 4 + r) * rb + b * 34..][..34];
                d[..2].copy_from_slice(&src[o + 2 * r..o + 2 * r + 2]);
                for k in 0..32 {
                    d[2 + k] = src[o + 8 + 32 * r + k] ^ 0x80;
                }
            }
        }
    }
    out
}

/// Row `r` of `w` dequantised to f32 (embedding lookup), packed or not. Bit-identical to
/// `dequant_row` on the unpacked row.
pub fn embed_row(w: &WeightView<'_>, r: usize, out: &mut [f32]) {
    if !is_packed(w) {
        crate::dequant_row(w.dtype, w.row(r), out);
        return;
    }
    let nb = w.cols / 32;
    let (g, k) = (r / 4, r % 4);
    for b in 0..nb {
        let o = (g * nb + b) * GROUP_BLOCK_BYTES;
        let blk = &w.bytes[o..o + GROUP_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[2 * k], blk[2 * k + 1]]));
        for j in 0..32 {
            let q = (blk[8 + 32 * k + j] ^ 0x80) as i8;
            out[b * 32 + j] = d * q as f32;
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod x86 {
    use super::GROUP_BLOCK_BYTES as GB;
    use core::arch::x86_64::*;

    /// Same horizontal sum as `avx2::hsum` (bit-identical order).
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn hsum(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<1>(s, s));
        _mm_cvtss_f32(s)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx2,fma")]
    fn halves(v: __m512) -> (f32, f32) {
        let lo = _mm512_castps512_ps256(v);
        let hi = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(v)));
        (hsum(lo), hsum(hi))
    }

    /// `corr[b*8 + j] = -128 * sum(q[32b + 4j .. 32b + 4j + 4])`.
    #[target_feature(enable = "avx2,avx512f,avx512vl,avx512vnni")]
    pub(crate) unsafe fn activation_corr(q: &[i8], corr: &mut [i32]) {
        let nb = q.len() / 32;
        assert!(corr.len() == nb * 8);
        let k = _mm256_set1_epi8(0x80u8 as i8);
        // SAFETY: block b reads q[32b..32b+32] and writes corr[8b..8b+8].
        unsafe {
            for b in 0..nb {
                let xv = _mm256_loadu_si256(q.as_ptr().add(b * 32) as *const __m256i);
                let s = _mm256_dpbusd_epi32(_mm256_setzero_si256(), k, xv);
                let c = _mm256_sub_epi32(_mm256_setzero_si256(), s);
                _mm256_storeu_si256(corr.as_mut_ptr().add(b * 8) as *mut __m256i, c);
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx2")]
    fn bcast256i(p: *const u8) -> __m512i {
        // SAFETY: caller guarantees 32 readable bytes.
        unsafe { _mm512_broadcast_i64x4(_mm256_loadu_si256(p as *const __m256i)) }
    }

    /// Scales of a group block (4 x f16), expanded to rows (0,1) and (2,3) across 16 lanes.
    #[inline]
    #[target_feature(enable = "avx512f,avx2,f16c")]
    fn scales(blk: *const u8) -> (__m512, __m512) {
        // SAFETY: caller guarantees 8 readable bytes at blk.
        let sc = unsafe { _mm_cvtph_ps(_mm_loadl_epi64(blk as *const __m128i)) };
        let s = _mm512_castps128_ps512(sc);
        let i01 = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
        let i23 = _mm512_setr_epi32(2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
        (_mm512_permutexvar_ps(i01, s), _mm512_permutexvar_ps(i23, s))
    }

    /// Decode: `y[4g+i] = row(4g+i) . x` for every group of `wb` (packed, nb blocks/row).
    /// Two groups per pass for 4 independent accumulators.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma,f16c")]
    pub(crate) unsafe fn matvec(
        wb: *const u8,
        groups: usize,
        nb: usize,
        xq: *const i8,
        xd: *const f32,
        corr: *const i32,
        y: *mut f32,
    ) {
        // SAFETY: wb has groups*nb*136 bytes; xq nb*32; xd nb; corr nb*8; y groups*4 (caller).
        let pf = prefetch_bytes();
        unsafe {
            let gstride = nb * GB;
            let mut g = 0;
            while g + 2 <= groups {
                let ga = wb.add(g * gstride);
                let gb = wb.add((g + 1) * gstride);
                let mut a = [_mm512_setzero_ps(); 4];
                for b in 0..nb {
                    let xv = bcast256i(xq.add(b * 32) as *const u8);
                    let cv = bcast256i(corr.add(b * 8) as *const u8);
                    let dx = _mm512_set1_ps(*xd.add(b));
                    let pa = ga.add(b * GB);
                    let pb = gb.add(b * GB);
                    if pf != 0 {
                        // Software prefetch `pf` bytes ahead in both group streams (hint only:
                        // never faults, may point past the tensor).
                        for o in [0usize, 64, 128] {
                            _mm_prefetch::<_MM_HINT_T0>(pa.wrapping_add(pf + o) as *const i8);
                            _mm_prefetch::<_MM_HINT_T0>(pb.wrapping_add(pf + o) as *const i8);
                        }
                    }
                    let (sa0, sa1) = scales(pa);
                    let (sb0, sb1) = scales(pb);
                    let ia0 = _mm512_dpbusd_epi32(cv, _mm512_loadu_si512(pa.add(8) as *const _), xv);
                    let ia1 = _mm512_dpbusd_epi32(cv, _mm512_loadu_si512(pa.add(72) as *const _), xv);
                    let ib0 = _mm512_dpbusd_epi32(cv, _mm512_loadu_si512(pb.add(8) as *const _), xv);
                    let ib1 = _mm512_dpbusd_epi32(cv, _mm512_loadu_si512(pb.add(72) as *const _), xv);
                    a[0] = _mm512_fmadd_ps(_mm512_mul_ps(sa0, dx), _mm512_cvtepi32_ps(ia0), a[0]);
                    a[1] = _mm512_fmadd_ps(_mm512_mul_ps(sa1, dx), _mm512_cvtepi32_ps(ia1), a[1]);
                    a[2] = _mm512_fmadd_ps(_mm512_mul_ps(sb0, dx), _mm512_cvtepi32_ps(ib0), a[2]);
                    a[3] = _mm512_fmadd_ps(_mm512_mul_ps(sb1, dx), _mm512_cvtepi32_ps(ib1), a[3]);
                }
                let yp = y.add(g * 4);
                for (i, v) in a.iter().enumerate() {
                    let (l, h) = halves(*v);
                    *yp.add(2 * i) = l;
                    *yp.add(2 * i + 1) = h;
                }
                g += 2;
            }
            while g < groups {
                let ga = wb.add(g * gstride);
                let mut a = [_mm512_setzero_ps(); 2];
                for b in 0..nb {
                    let xv = bcast256i(xq.add(b * 32) as *const u8);
                    let cv = bcast256i(corr.add(b * 8) as *const u8);
                    let dx = _mm512_set1_ps(*xd.add(b));
                    let pa = ga.add(b * GB);
                    let (s0, s1) = scales(pa);
                    let i0 = _mm512_dpbusd_epi32(cv, _mm512_loadu_si512(pa.add(8) as *const _), xv);
                    let i1 = _mm512_dpbusd_epi32(cv, _mm512_loadu_si512(pa.add(72) as *const _), xv);
                    a[0] = _mm512_fmadd_ps(_mm512_mul_ps(s0, dx), _mm512_cvtepi32_ps(i0), a[0]);
                    a[1] = _mm512_fmadd_ps(_mm512_mul_ps(s1, dx), _mm512_cvtepi32_ps(i1), a[1]);
                }
                let yp = y.add(g * 4);
                for (i, v) in a.iter().enumerate() {
                    let (l, h) = halves(*v);
                    *yp.add(2 * i) = l;
                    *yp.add(2 * i + 1) = h;
                }
                g += 1;
            }
        }
    }

    /// `-128 * sum4(x)` per lane, computed from the broadcast activation (exact integers).
    #[inline]
    #[target_feature(enable = "avx512f,avx512vnni")]
    fn neg_corr(xv: __m512i) -> __m512i {
        let s = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_set1_epi8(0x80u8 as i8), xv);
        _mm512_sub_epi32(_mm512_setzero_si512(), s)
    }

    /// B3 micro-kernel: G (1 or 2) consecutive 4-row groups x T tokens, full K. Each token's
    /// int8 block and its +128 correction are formed once and used by all G groups, so the
    /// activations stream once per G groups at 1 byte per value. Token t's activations start
    /// at `xq + t*cols`, scales `xd + t*nb`; outputs go to `ys + t*ld` (4*G consecutive rows).
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma,f16c")]
    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    unsafe fn groups_tokens<const G: usize, const T: usize>(
        grp: *const u8,
        gstride: usize,
        nb: usize,
        cols: usize,
        xq: *const i8,
        xd: *const f32,
        ys: *mut f32,
        ld: usize,
    ) {
        // SAFETY: as documented; every pointer offset stays inside the caller's buffers.
        unsafe {
            let mut a = [[[_mm512_setzero_ps(); 2]; G]; T];
            for b in 0..nb {
                let mut sc = [(_mm512_setzero_ps(), _mm512_setzero_ps()); G];
                let mut w = [[_mm512_setzero_si512(); 2]; G];
                for g in 0..G {
                    let p = grp.add(g * gstride + b * GB);
                    sc[g] = scales(p);
                    w[g][0] = _mm512_loadu_si512(p.add(8) as *const _);
                    w[g][1] = _mm512_loadu_si512(p.add(72) as *const _);
                }
                for t in 0..T {
                    let xv = bcast256i(xq.add(t * cols + b * 32) as *const u8);
                    let cv = neg_corr(xv);
                    let dx = _mm512_set1_ps(*xd.add(t * nb + b));
                    for g in 0..G {
                        let i0 = _mm512_dpbusd_epi32(cv, w[g][0], xv);
                        let i1 = _mm512_dpbusd_epi32(cv, w[g][1], xv);
                        a[t][g][0] = _mm512_fmadd_ps(_mm512_mul_ps(sc[g].0, dx), _mm512_cvtepi32_ps(i0), a[t][g][0]);
                        a[t][g][1] = _mm512_fmadd_ps(_mm512_mul_ps(sc[g].1, dx), _mm512_cvtepi32_ps(i1), a[t][g][1]);
                    }
                }
            }
            for t in 0..T {
                for g in 0..G {
                    let yp = ys.add(t * ld + 4 * g);
                    for i in 0..2 {
                        let (l, h) = halves(a[t][g][i]);
                        *yp.add(2 * i) = l;
                        *yp.add(2 * i + 1) = h;
                    }
                }
            }
        }
    }

    /// Batched packed product for `n` tokens: `ys[t*ld + 4g + i] = row(4g+i) . x_t`.
    /// Loop order: pairs of groups outside, token tiles inside, so each weight byte is read
    /// from memory once per call and the (1 byte/value) activations are re-read from cache.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn matmul(
        wb: *const u8,
        groups: usize,
        nb: usize,
        xq: *const i8,
        xd: *const f32,
        n: usize,
        ys: *mut f32,
        ld: usize,
    ) {
        let cols = nb * 32;
        let gstride = nb * GB;
        let tile = tile_tokens();
        // SAFETY: forwarded caller contract; features checked by the caller.
        unsafe {
            let mut g = 0;
            while g < groups {
                let grp = wb.add(g * gstride);
                let two = g + 2 <= groups;
                let mut t = 0;
                macro_rules! run {
                    ($T:literal) => {
                        while t + $T <= n {
                            let (x, d, y) = (xq.add(t * cols), xd.add(t * nb), ys.add(t * ld + g * 4));
                            if two {
                                groups_tokens::<2, $T>(grp, gstride, nb, cols, x, d, y, ld);
                            } else {
                                groups_tokens::<1, $T>(grp, gstride, nb, cols, x, d, y, ld);
                            }
                            t += $T;
                        }
                    };
                }
                if tile >= 4 {
                    run!(4);
                }
                if tile >= 2 {
                    run!(2);
                }
                run!(1);
                g += if two { 2 } else { 1 };
            }
        }
    }

    /// Decode prefetch distance in bytes (`CAUTREO_PF`, default 4096, 0 = off; picked by a 0..16384 sweep).
    fn prefetch_bytes() -> usize {
        static P: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *P.get_or_init(|| {
            std::env::var("CAUTREO_PF")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(4096)
        })
    }

    /// Token tile for B3 (`CAUTREO_PK_TILE`, default 4; 1 disables batching for ablation).
    fn tile_tokens() -> usize {
        static T: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *T.get_or_init(|| {
            std::env::var("CAUTREO_PK_TILE")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(4)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_roundtrip() {
        let (rows, cols) = (8, 64);
        let src: Vec<u8> = (0..rows * cols / 32 * 34).map(|i| (i * 37 + 11) as u8).collect();
        let p = pack_q8_0(&src, rows, cols);
        assert_eq!(p.len(), src.len());
        assert_eq!(unpack_q8_0(&p, rows, cols), src);
    }

    /// Random Q8_0 tensor with valid f16 scales.
    fn q8(rows: usize, cols: usize, seed: u64) -> Vec<u8> {
        let mut s = seed;
        let mut nx = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 33) as u32
        };
        let mut out = Vec::with_capacity(rows * cols / 32 * 34);
        for _ in 0..rows * cols / 32 {
            let d = 0x2000u16 + (nx() % 0x1800) as u16; // positive normal f16
            out.extend(d.to_le_bytes());
            for _ in 0..32 {
                out.push(nx() as u8);
            }
        }
        out
    }

    /// B1/B2/B3 are bit-identical to the unpacked int8 path: decode, batched prefill (tiles of
    /// 4, 2 and 1 tokens, pairs and single groups), every thread-split sub-view and the embedding lookup.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn packed_bit_identical() {
        if !packed_supported() || !crate::q8_int8() {
            eprintln!("skip: no AVX-512 VNNI or int8 mode off");
            return;
        }
        let (rows, cols, n) = (36, 896, 13);
        let raw = q8(rows, cols, 7);
        let pk: &'static [u8] = Box::leak(pack_q8_0(&raw, rows, cols).into_boxed_slice());
        register_packed(pk, rows, cols).unwrap();
        let wu = WeightView::new(DType::Q8_0, rows, cols, &raw).unwrap();
        let wp = WeightView::new(DType::Q8_0, rows, cols, pk).unwrap();
        assert!(is_packed(&wp) && !is_packed(&wu));
        let xs: Vec<f32> = (0..n * cols).map(|i| ((i * 2654435761usize) % 2001) as f32 / 1000.0 - 1.0).collect();
        let x = &xs[..cols];
        let (mut yu, mut yp) = (vec![0f32; rows], vec![0f32; rows]);
        crate::avx2::matvec_q8_0_i8(&wu, x, &mut yu);
        crate::avx2::matvec_q8_0_i8(&wp, x, &mut yp);
        assert_eq!(yu.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), yp.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        for r0 in (0..rows).step_by(8) {
            let len = 8.min(rows - r0);
            let rb = cols / 32 * 34;
            let sub = WeightView::new(DType::Q8_0, len, cols, &pk[r0 * rb..(r0 + len) * rb]).unwrap();
            let mut ys = vec![0f32; len];
            crate::avx2::matvec_q8_0_i8(&sub, x, &mut ys);
            assert_eq!(ys.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), yu[r0..r0 + len].iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        }
        let (mut mu, mut mp) = (vec![0f32; n * rows], vec![0f32; n * rows]);
        // SAFETY: outputs hold n * rows values (ld = rows); features checked above.
        unsafe {
            crate::avx2::matmul_q8_0_i8(&wu, &xs, n, mu.as_mut_ptr(), rows);
            crate::avx2::matmul_q8_0_i8(&wp, &xs, n, mp.as_mut_ptr(), rows);
        }
        assert_eq!(mu.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), mp.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        for t in 0..n {
            let mut yt = vec![0f32; rows];
            crate::avx2::matvec_q8_0_i8(&wu, &xs[t * cols..(t + 1) * cols], &mut yt);
            assert_eq!(yt.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), mp[t * rows..(t + 1) * rows].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "token {t}");
        }
        for r in 0..rows {
            let (mut eu, mut ep) = (vec![0f32; cols], vec![0f32; cols]);
            embed_row(&wu, r, &mut eu);
            embed_row(&wp, r, &mut ep);
            assert_eq!(eu.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), ep.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        }
    }
}
