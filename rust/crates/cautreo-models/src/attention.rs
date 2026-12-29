//! Grouped-query attention with rotary embedding, on top of the `Backend` trait.
//! KV layout per layer: `[position][kv_head][head_dim]`, f32.
use crate::config::RopeStyle;
use cautreo_kernels::Backend;

#[derive(Clone, Copy, Debug)]
pub struct AttnShape {
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    pub rope_style: RopeStyle,
    /// Score multiplier; `None` = 1/sqrt(head_dim). Granite: `<arch>.attention.scale`.
    pub scale: Option<f32>,
}

impl AttnShape {
    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
    /// Effective attention score scale.
    pub fn score_scale(&self) -> f64 {
        match self.scale {
            Some(s) => s as f64,
            None => 1.0 / (self.head_dim as f64).sqrt(),
        }
    }
}

/// Applies RoPE at `pos` to `n_heads` consecutive heads of `x`, in place.
pub fn rope_heads(be: &dyn Backend, s: &AttnShape, x: &mut [f32], n_heads: usize, pos: usize) {
    let d = s.head_dim;
    debug_assert_eq!(x.len(), n_heads * d);
    let mut tmp = vec![0f32; d];
    for head in x.chunks_exact_mut(d) {
        match s.rope_style {
            RopeStyle::NeoX => be.rope(head, pos, s.rope_theta),
            RopeStyle::Interleaved => {
                // (2i, 2i+1) pairs -> (i, i+d/2) pairs, rotate, and back.
                for i in 0..d / 2 {
                    tmp[i] = head[2 * i];
                    tmp[i + d / 2] = head[2 * i + 1];
                }
                be.rope(&mut tmp, pos, s.rope_theta);
                for i in 0..d / 2 {
                    head[2 * i] = tmp[i];
                    head[2 * i + 1] = tmp[i + d / 2];
                }
            }
        }
    }
}

/// Causal attention for ONE query token (already roped) over the first `n_ctx` cached positions
/// (the query's own position is the last one). The KV cache holds IEEE f16 bits (as llama.cpp
/// does by default): half the RAM and memory traffic of f32. `out` has `q_dim` entries.
pub fn attend(
    be: &dyn Backend,
    s: &AttnShape,
    q: &[f32],
    k_cache: &[u16],
    v_cache: &[u16],
    n_ctx: usize,
    out: &mut [f32],
) {
    let g = s.n_heads / s.n_kv_heads;
    let gd = g * s.head_dim;
    let mut scores = vec![0f32; g * n_ctx];
    for (kvh, og) in out[..s.n_heads * s.head_dim].chunks_exact_mut(gd).enumerate() {
        attend_group(be, s, kvh, q, k_cache, v_cache, n_ctx, og, &mut scores);
    }
}

/// [`attend`] with the KV heads (each with its query-head group) split over `th` threads of the
/// shared pool. Every group is computed by the same code as in [`attend`] and writes only its
/// own `out` slice, so the result is bit-identical. Short contexts run inline.
#[allow(clippy::too_many_arguments)]
pub fn attend_par(
    be: &dyn Backend,
    s: &AttnShape,
    q: &[f32],
    k_cache: &[u16],
    v_cache: &[u16],
    n_ctx: usize,
    out: &mut [f32],
    th: usize,
) {
    let th = th.min(s.n_kv_heads);
    if th <= 1 || n_ctx * s.n_heads < 4096 {
        return attend(be, s, q, k_cache, v_cache, n_ctx, out);
    }
    let g = s.n_heads / s.n_kv_heads;
    let gd = g * s.head_dim;
    struct OutPtr(*mut f32);
    // SAFETY: group kvh writes only out[kvh*gd..(kvh+1)*gd]; groups are split disjointly
    // between chunks and `out` is borrowed exclusively for the call.
    unsafe impl Sync for OutPtr {}
    let op = OutPtr(out.as_mut_ptr());
    let op = &op;
    cautreo_kernels::parallel::run_chunks(th, &|ci| {
        let mut scores = vec![0f32; g * n_ctx];
        for kvh in (ci..s.n_kv_heads).step_by(th) {
            // SAFETY: see OutPtr.
            let og = unsafe { std::slice::from_raw_parts_mut(op.0.add(kvh * gd), gd) };
            attend_group(be, s, kvh, q, k_cache, v_cache, n_ctx, og, &mut scores);
        }
    });
}

/// The query heads that share KV head `kvh`: each K and V row is read once for the whole group
/// (4x less memory traffic for 4 query heads per KV head). Per head the arithmetic is the
/// same as [`attend_head`], so the bits are too.
#[allow(clippy::too_many_arguments)]
#[inline]
fn attend_group(
    be: &dyn Backend,
    s: &AttnShape,
    kvh: usize,
    q: &[f32],
    k_cache: &[u16],
    v_cache: &[u16],
    n_ctx: usize,
    out: &mut [f32],
    scores: &mut [f32],
) {
    let (hd, kvd) = (s.head_dim, s.kv_dim());
    let g = s.n_heads / s.n_kv_heads;
    let scale = s.score_scale() as f32;
    let off = kvh * hd;
    let qg = &q[kvh * g * hd..(kvh + 1) * g * hd];
    for t in 0..n_ctx {
        let kr = &k_cache[t * kvd + off..t * kvd + off + hd];
        for j in 0..g {
            scores[j * n_ctx + t] = fk::dot_h(&qg[j * hd..(j + 1) * hd], kr) * scale;
        }
    }
    for j in 0..g {
        be.softmax(&mut scores[j * n_ctx..(j + 1) * n_ctx]);
    }
    out.iter_mut().for_each(|o| *o = 0.0);
    for t in 0..n_ctx {
        let vr = &v_cache[t * kvd + off..t * kvd + off + hd];
        for (j, oh) in out.chunks_exact_mut(hd).enumerate() {
            fk::axpy_h(oh, scores[j * n_ctx + t], vr);
        }
    }
}

/// The earlier f64-accumulated head (reference for the f32 kernel's tests).
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(test), allow(dead_code))]
fn attend_head_f64(
    be: &dyn Backend,
    s: &AttnShape,
    h: usize,
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_ctx: usize,
    out: &mut [f32],
    scores: &mut [f32],
    acc: &mut Vec<f64>,
) {
    let (hd, kvd) = (s.head_dim, s.kv_dim());
    let group = s.n_heads / s.n_kv_heads;
    let scale = s.score_scale();
    let kvh = h / group;
    let qh = &q[h * hd..(h + 1) * hd];
    // 8 positions at a time: 8 independent f64 chains, each summed in the same order and
    // from the same start value as `.sum()` over d, so every score is bit-identical.
    let zero = F64_SUM_ZERO.with(|z| *z);
    let mut t0 = 0;
    while t0 + 8 <= n_ctx {
        let mut a8 = [zero; 8];
        for (i, q) in qh.iter().enumerate() {
            let q = *q as f64;
            for (j, a) in a8.iter_mut().enumerate() {
                *a += q * k_cache[(t0 + j) * kvd + kvh * hd + i] as f64;
            }
        }
        for (j, a) in a8.iter().enumerate() {
            scores[t0 + j] = (*a * scale) as f32;
        }
        t0 += 8;
    }
    for (t, sc) in scores.iter_mut().enumerate().take(n_ctx).skip(t0) {
        let kh = &k_cache[t * kvd + kvh * hd..t * kvd + (kvh + 1) * hd];
        let dot: f64 = qh.iter().zip(kh).map(|(a, b)| *a as f64 * *b as f64).sum();
        *sc = (dot * scale) as f32;
    }
    be.softmax(&mut scores[..n_ctx]);
    // Same f64 sums as `scores.iter().map(..).sum()` per output (identical start value and
    // order over t), with t outside so the V rows are read contiguously and the i loop
    // vectorises without reassociation: bit-identical to the original loop.
    acc.clear();
    acc.resize(hd, zero);
    for (t, w) in scores[..n_ctx].iter().enumerate() {
        let w = *w as f64;
        let vh = &v_cache[t * kvd + kvh * hd..t * kvd + (kvh + 1) * hd];
        for (a, v) in acc.iter_mut().zip(vh) {
            *a += w * *v as f64;
        }
    }
    for (o, a) in out.iter_mut().zip(acc.iter()) {
        *o = *a as f32;
    }
}


/// One head of [`attend`]: f32 dot products and weighted V sum (AVX-512 when the CPU has it).
/// Each head's result depends only on its own inputs, so splitting heads or query rows between
/// threads, or feeding a prompt in chunks of any size, gives the same bits.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(test), allow(dead_code))]
fn attend_head(
    be: &dyn Backend,
    s: &AttnShape,
    h: usize,
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_ctx: usize,
    out: &mut [f32],
    scores: &mut [f32],
    _acc: &mut Vec<f64>,
) {
    let (hd, kvd) = (s.head_dim, s.kv_dim());
    let kvh = h / (s.n_heads / s.n_kv_heads);
    let scale = s.score_scale() as f32;
    let qh = &q[h * hd..(h + 1) * hd];
    let off = kvh * hd;
    for (t, sc) in scores[..n_ctx].iter_mut().enumerate() {
        *sc = fk::dot(qh, &k_cache[t * kvd + off..t * kvd + off + hd]) * scale;
    }
    be.softmax(&mut scores[..n_ctx]);
    out.iter_mut().for_each(|o| *o = 0.0);
    for (t, w) in scores[..n_ctx].iter().enumerate() {
        fk::axpy(out, *w, &v_cache[t * kvd + off..t * kvd + off + hd]);
    }
}

/// Appends `src` to a KV row buffer as IEEE f16 bits (round to nearest even).
pub fn kv_push(dst: &mut Vec<u16>, src: &[f32]) {
    let at = dst.len();
    dst.resize(at + src.len(), 0);
    fk::to_f16(&mut dst[at..], src);
}

/// f32 kernels for attention.
pub(crate) mod fk {
    use cautreo_tensor::{f16_to_f32, f32_to_f16};

    pub fn to_f16(dst: &mut [u16], src: &[f32]) {
        let mut i = 0;
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: feature checked; `i + 16 <= len` for every block.
            unsafe { i = to_f16_512(dst, src) };
        }
        for j in i..src.len() {
            dst[j] = f32_to_f16(src[j]);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn to_f16_512(dst: &mut [u16], src: &[f32]) -> usize {
        use std::arch::x86_64::*;
        let mut i = 0;
        // SAFETY: the caller checked avx512f; every block is inside both slices.
        unsafe {
            while i + 16 <= src.len() {
                let h = _mm512_cvtps_ph::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                    _mm512_loadu_ps(src.as_ptr().add(i)),
                );
                _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, h);
                i += 16;
            }
        }
        i
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
    fn f16_lut() -> &'static [f32; 65536] {
        static LUT: std::sync::OnceLock<Box<[f32; 65536]>> = std::sync::OnceLock::new();
        LUT.get_or_init(|| {
            let mut t = vec![0f32; 65536].into_boxed_slice();
            for (i, slot) in t.iter_mut().enumerate() {
                *slot = f16_to_f32(i as u16);
            }
            t.try_into().expect("65536 f16 entries")
        })
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn dot_h_neon(a: &[f32], b: &[u16]) -> f32 {
        use std::arch::aarch64::*;
        let lut = f16_lut();
        let (pa, pb, n) = (a.as_ptr(), b.as_ptr(), a.len());
        // Exact 16-lane x 4-accumulator summation order matching `dot_lanes` / `dot512_h` bit-for-bit.
        let z = vdupq_n_f32(0.0);
        let mut acc = [[z; 4]; 4];
        let mut i = 0usize;
        // SAFETY: lengths are equal; every index stays below n.
        unsafe {
            let load4 = |off: usize| -> float32x4_t {
                let b0 = [
                    *lut.get_unchecked(*pb.add(off) as usize),
                    *lut.get_unchecked(*pb.add(off + 1) as usize),
                    *lut.get_unchecked(*pb.add(off + 2) as usize),
                    *lut.get_unchecked(*pb.add(off + 3) as usize),
                ];
                vld1q_f32(b0.as_ptr())
            };
            while i + 64 <= n {
                for u in 0..4usize {
                    let base = i + u * 16;
                    for c in 0..4usize {
                        let off = base + c * 4;
                        acc[u][c] = vfmaq_f32(acc[u][c], vld1q_f32(pa.add(off)), load4(off));
                    }
                }
                i += 64;
            }
            while i + 16 <= n {
                for c in 0..4usize {
                    let off = i + c * 4;
                    acc[0][c] = vfmaq_f32(acc[0][c], vld1q_f32(pa.add(off)), load4(off));
                }
                i += 16;
            }
            let mut s = [0f32; 16];
            for c in 0..4usize {
                let v = vaddq_f32(vaddq_f32(acc[0][c], acc[1][c]), vaddq_f32(acc[2][c], acc[3][c]));
                vst1q_f32(s.as_mut_ptr().add(c * 4), v);
            }
            let mut r: f32 = s.iter().sum();
            while i < n {
                r += *pa.add(i) * *lut.get_unchecked(*pb.add(i) as usize);
                i += 1;
            }
            r
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn axpy_h_neon(y: &mut [f32], w: f32, x: &[u16]) {
        use std::arch::aarch64::*;
        let lut = f16_lut();
        let (py, px, n) = (y.as_mut_ptr(), x.as_ptr(), y.len());
        let wv = vdupq_n_f32(w);
        let mut i = 0usize;
        // SAFETY: lengths are equal; every index stays below n.
        unsafe {
            while i + 4 <= n {
                let xv = [
                    *lut.get_unchecked(*px.add(i) as usize),
                    *lut.get_unchecked(*px.add(i + 1) as usize),
                    *lut.get_unchecked(*px.add(i + 2) as usize),
                    *lut.get_unchecked(*px.add(i + 3) as usize),
                ];
                let yv = vld1q_f32(py.add(i));
                // Match `mul_add` (`f16_paths_agree` checks exact fused rounding).
                vst1q_f32(py.add(i), vfmaq_f32(yv, wv, vld1q_f32(xv.as_ptr())));
                i += 4;
            }
            while i < n {
                *py.add(i) = w.mul_add(*lut.get_unchecked(*px.add(i) as usize), *py.add(i));
                i += 1;
            }
        }
    }

    /// `dot(a, f16 b)`: zero-allocation SIMD on x86_64/aarch64; portable stack fallback otherwise.
    #[inline]
    pub fn dot_h(a: &[f32], b: &[u16]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        #[cfg(target_arch = "x86_64")]
        if a.len() % 16 == 0 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: feature checked above; lengths equal and a multiple of 16.
            return unsafe { dot512_h(a, b) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is mandatory on aarch64.
            return unsafe { dot_h_neon(a, b) };
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut acc = [0f32; 16];
            let mut i = 0;
            while i + 16 <= a.len() {
                for l in 0..16 {
                    acc[l] = a[i + l].mul_add(f16_to_f32(b[i + l]), acc[l]);
                }
                i += 16;
            }
            let mut r: f32 = acc.iter().sum();
            for j in i..a.len() {
                r = a[j].mul_add(f16_to_f32(b[j]), r);
            }
            r
        }
    }

    /// `y += w * f16 x`.
    #[inline]
    pub fn axpy_h(y: &mut [f32], w: f32, x: &[u16]) {
        debug_assert_eq!(y.len(), x.len());
        #[cfg(target_arch = "x86_64")]
        if y.len() % 16 == 0 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: feature checked above; lengths equal and a multiple of 16.
            return unsafe { axpy512_h(y, w, x) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is mandatory on aarch64.
            return unsafe { axpy_h_neon(y, w, x) };
        }
        #[cfg(not(target_arch = "aarch64"))]
        y.iter_mut().zip(x).for_each(|(y, x)| *y = w.mul_add(f16_to_f32(*x), *y));
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn dot512_h(a: &[f32], b: &[u16]) -> f32 {
        use std::arch::x86_64::*;
        // SAFETY: the caller checked avx512f; all offsets stay below the slice lengths.
        unsafe {
            let (pa, pb, n) = (a.as_ptr(), b.as_ptr(), a.len());
            let ld = |i: usize| _mm512_cvtph_ps(_mm256_loadu_si256(pb.add(i) as *const __m256i));
            let mut acc = [_mm512_setzero_ps(); 4];
            let mut i = 0;
            while i + 64 <= n {
                for (u, ac) in acc.iter_mut().enumerate() {
                    *ac = _mm512_fmadd_ps(_mm512_loadu_ps(pa.add(i + u * 16)), ld(i + u * 16), *ac);
                }
                i += 64;
            }
            while i + 16 <= n {
                acc[0] = _mm512_fmadd_ps(_mm512_loadu_ps(pa.add(i)), ld(i), acc[0]);
                i += 16;
            }
            let s = _mm512_add_ps(_mm512_add_ps(acc[0], acc[1]), _mm512_add_ps(acc[2], acc[3]));
            let mut lanes = [0f32; 16];
            _mm512_storeu_ps(lanes.as_mut_ptr(), s);
            lanes.iter().sum()
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn axpy512_h(y: &mut [f32], w: f32, x: &[u16]) {
        use std::arch::x86_64::*;
        // SAFETY: the caller checked avx512f; all offsets stay below the slice lengths.
        unsafe {
            let wv = _mm512_set1_ps(w);
            let (py, px) = (y.as_mut_ptr(), x.as_ptr());
            let mut i = 0;
            while i + 16 <= y.len() {
                let xv = _mm512_cvtph_ps(_mm256_loadu_si256(px.add(i) as *const __m256i));
                _mm512_storeu_ps(py.add(i), _mm512_fmadd_ps(wv, xv, _mm512_loadu_ps(py.add(i))));
                i += 16;
            }
        }
    }

    #[inline]
    pub fn dot(a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        #[cfg(target_arch = "x86_64")]
        if a.len() % 16 == 0 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: feature checked above; lengths equal and a multiple of 16.
            return unsafe { dot512(a, b) };
        }
        dot_lanes(a, b)
    }

    #[inline]
    pub fn axpy(y: &mut [f32], w: f32, x: &[f32]) {
        debug_assert_eq!(y.len(), x.len());
        #[cfg(target_arch = "x86_64")]
        if y.len() % 16 == 0 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: feature checked above; lengths equal and a multiple of 16.
            return unsafe { axpy512(y, w, x) };
        }
        y.iter_mut().zip(x).for_each(|(y, x)| *y = w.mul_add(*x, *y));
    }

    /// Portable version with the same 16-lane, 4-accumulator summation order as `dot512`.
    pub fn dot_lanes(a: &[f32], b: &[f32]) -> f32 {
        let mut acc = [[0f32; 16]; 4];
        let mut i = 0;
        while i + 64 <= a.len() {
            for (u, ac) in acc.iter_mut().enumerate() {
                for (l, x) in ac.iter_mut().enumerate() {
                    let j = i + u * 16 + l;
                    *x = a[j].mul_add(b[j], *x);
                }
            }
            i += 64;
        }
        while i + 16 <= a.len() {
            for (l, x) in acc[0].iter_mut().enumerate() {
                *x = a[i + l].mul_add(b[i + l], *x);
            }
            i += 16;
        }
        let mut s = [0f32; 16];
        for l in 0..16 {
            s[l] = (acc[0][l] + acc[1][l]) + (acc[2][l] + acc[3][l]);
        }
        let mut r: f32 = s.iter().sum();
        for j in i..a.len() {
            r += a[j] * b[j];
        }
        r
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn dot512(a: &[f32], b: &[f32]) -> f32 {
        // SAFETY: the caller checked avx512f; all offsets stay below the slice lengths.
        unsafe {
        use std::arch::x86_64::*;
        let (pa, pb, n) = (a.as_ptr(), b.as_ptr(), a.len());
        let mut acc = [_mm512_setzero_ps(); 4];
        let mut i = 0;
        while i + 64 <= n {
            for (u, ac) in acc.iter_mut().enumerate() {
                *ac = _mm512_fmadd_ps(
                    _mm512_loadu_ps(pa.add(i + u * 16)),
                    _mm512_loadu_ps(pb.add(i + u * 16)),
                    *ac,
                );
            }
            i += 64;
        }
        while i + 16 <= n {
            acc[0] = _mm512_fmadd_ps(_mm512_loadu_ps(pa.add(i)), _mm512_loadu_ps(pb.add(i)), acc[0]);
            i += 16;
        }
        let s = _mm512_add_ps(_mm512_add_ps(acc[0], acc[1]), _mm512_add_ps(acc[2], acc[3]));
        let mut lanes = [0f32; 16];
        _mm512_storeu_ps(lanes.as_mut_ptr(), s);
        lanes.iter().sum()
    }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn axpy512(y: &mut [f32], w: f32, x: &[f32]) {
        // SAFETY: the caller checked avx512f; all offsets stay below the slice lengths.
        unsafe {
        use std::arch::x86_64::*;
        let wv = _mm512_set1_ps(w);
        let (py, px) = (y.as_mut_ptr(), x.as_ptr());
        let mut i = 0;
        while i + 16 <= y.len() {
            _mm512_storeu_ps(py.add(i), _mm512_fmadd_ps(wv, _mm512_loadu_ps(px.add(i)), _mm512_loadu_ps(py.add(i))));
            i += 16;
        }
    }
    }
}

thread_local! {
    /// The start value `Iterator::sum::<f64>` uses (-0.0 or 0.0, depending on the toolchain).
    static F64_SUM_ZERO: f64 = std::iter::empty::<f64>().sum();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::SplitMix;
    use cautreo_kernels::scalar::Scalar;
    use cautreo_tensor::{f16_to_f32, f32_to_f16};

    fn h16(x: &[f32]) -> Vec<u16> {
        x.iter().map(|v| f32_to_f16(*v)).collect()
    }
    fn w32(x: &[u16]) -> Vec<f32> {
        x.iter().map(|v| f16_to_f32(*v)).collect()
    }

    /// The AVX-512 f16 conversion and kernels give the same bits as the portable ones.
    #[test]
    fn f16_paths_agree() {
        let mut r = SplitMix(5);
        let x: Vec<f32> = (0..4096)
            .map(|i| (r.next_f32() * 2.0 - 1.0) * [1e-7f32, 1e-4, 1.0, 300.0, 7e4][i % 5])
            .collect();
        let mut fast = Vec::new();
        kv_push(&mut fast, &x);
        assert_eq!(fast, h16(&x));
        let a: Vec<f32> = (0..256).map(|_| r.next_f32() - 0.5).collect();
        for c in fast.chunks_exact(256) {
            assert_eq!(fk::dot_h(&a, c).to_bits(), fk::dot_lanes(&a, &w32(c)).to_bits());
            let (mut y1, mut y2) = (a.clone(), a.clone());
            fk::axpy_h(&mut y1, 0.37, c);
            y2.iter_mut().zip(c).for_each(|(y, x)| *y = 0.37f32.mul_add(f16_to_f32(*x), *y));
            assert_eq!(y1, y2);
        }
    }

    /// Head-parallel attention is bit-identical to the sequential one.
    #[test]
    fn attend_par_bit_identical() {
        let mut r = SplitMix(7);
        let s = AttnShape {
            n_heads: 8,
            n_kv_heads: 2,
            head_dim: 32,
            rope_theta: 10000.0,
            rope_style: RopeStyle::NeoX,
            scale: None,
        };
        for n in [1usize, 9, 300, 777] {
            let q: Vec<f32> = (0..s.q_dim()).map(|_| r.next_f32() - 0.5).collect();
            let k: Vec<f32> = (0..n * s.kv_dim()).map(|_| r.next_f32() - 0.5).collect();
            let v: Vec<f32> = (0..n * s.kv_dim()).map(|_| r.next_f32() - 0.5).collect();
            let mut a = vec![0f32; s.q_dim()];
            let mut b = vec![1f32; s.q_dim()];
            let (k, v) = (h16(&k), h16(&v));
            attend(&Scalar, &s, &q, &k, &v, n, &mut a);
            for th in [2usize, 3, 4, 8] {
                attend_par(&Scalar, &s, &q, &k, &v, n, &mut b, th);
                assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "n {n} th {th}");
            }
        }
    }

    /// The f32 head stays within 1e-5 of the f64 reference, and the portable dot gives the same
    /// bits as the AVX-512 one.
    #[test]
    fn f32_head_close_to_f64_reference() {
        let mut r = SplitMix(11);
        let s = AttnShape {
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 256,
            rope_theta: 10000.0,
            rope_style: RopeStyle::NeoX,
            scale: None,
        };
        for n in [1usize, 5, 64, 1000] {
            let q: Vec<f32> = (0..s.q_dim()).map(|_| r.next_f32() * 2.0 - 1.0).collect();
            let k: Vec<f32> = (0..n * s.kv_dim()).map(|_| r.next_f32() * 2.0 - 1.0).collect();
            let v: Vec<f32> = (0..n * s.kv_dim()).map(|_| r.next_f32() * 2.0 - 1.0).collect();
            // values exactly representable in f16, so the f16 cache holds them unchanged
            let (kh16, vh16) = (h16(&k), h16(&v));
            let (k, v) = (w32(&kh16), w32(&vh16));
            let (mut sc, mut acc) = (vec![0f32; n], Vec::new());
            for h in 0..s.n_heads {
                let mut a = vec![0f32; s.head_dim];
                let mut b = vec![0f32; s.head_dim];
                attend_head(&Scalar, &s, h, &q, &k, &v, n, &mut a, &mut sc, &mut acc);
                attend_head_f64(&Scalar, &s, h, &q, &k, &v, n, &mut b, &mut sc, &mut acc);
                let d = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                assert!(d < 1e-5, "n {n} h {h} diff {d}");
            }
            let mut og = vec![0f32; s.q_dim()];
            attend(&Scalar, &s, &q, &kh16, &vh16, n, &mut og);
            for h in 0..s.n_heads {
                let mut a = vec![0f32; s.head_dim];
                attend_head(&Scalar, &s, h, &q, &k, &v, n, &mut a, &mut sc, &mut acc);
                let gh = &og[h * s.head_dim..(h + 1) * s.head_dim];
                assert!(a.iter().zip(gh).all(|(x, y)| x.to_bits() == y.to_bits()), "group n {n} h {h}");
            }
            for t in 0..n {
                let kh = &k[t * s.kv_dim()..t * s.kv_dim() + 256];
                assert_eq!(fk::dot(&q[..256], kh).to_bits(), fk::dot_lanes(&q[..256], kh).to_bits());
            }
        }
    }

    /// The V sum written t-outer is bit-identical to the original per-output `.sum()`.
    #[test]
    fn v_sum_reorder_bit_identical() {
        let mut r = SplitMix(42);
        let (n, hd, kvd, kvh) = (97usize, 64usize, 128usize, 1usize);
        let scores: Vec<f32> = (0..n).map(|_| r.next_f32()).collect();
        let v: Vec<f32> = (0..n * kvd).map(|_| r.next_f32() * 2.0 - 1.0).collect();
        let old: Vec<f32> = (0..hd)
            .map(|i| {
                let a: f64 = scores
                    .iter()
                    .enumerate()
                    .map(|(t, w)| *w as f64 * v[t * kvd + kvh * hd + i] as f64)
                    .sum();
                a as f32
            })
            .collect();
        let mut acc = vec![F64_SUM_ZERO.with(|z| *z); hd];
        for (t, w) in scores.iter().enumerate() {
            let w = *w as f64;
            for (a, x) in acc.iter_mut().zip(&v[t * kvd + kvh * hd..t * kvd + (kvh + 1) * hd]) {
                *a += w * *x as f64;
            }
        }
        let new: Vec<f32> = acc.iter().map(|a| *a as f32).collect();
        assert_eq!(old.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), new.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    }

    /// Independent f64 reference: own RoPE, own softmax, loops written differently.
    fn naive(
        s: &AttnShape,
        q: &[Vec<f32>],
        k: &[Vec<f32>],
        v: &[Vec<f32>],
        upto: usize,
    ) -> Vec<f64> {
        let hd = s.head_dim;
        let rot = |x: &[f32], pos: usize, h: usize| -> Vec<f64> {
            let base = &x[h * hd..(h + 1) * hd];
            let mut r = vec![0f64; hd];
            for i in 0..hd / 2 {
                let ang = pos as f64 * (s.rope_theta as f64).powf(-2.0 * i as f64 / hd as f64);
                let (sn, cs) = ang.sin_cos();
                let (ia, ib) = match s.rope_style {
                    RopeStyle::NeoX => (i, i + hd / 2),
                    RopeStyle::Interleaved => (2 * i, 2 * i + 1),
                };
                let (a, b) = (base[ia] as f64, base[ib] as f64);
                r[ia] = a * cs - b * sn;
                r[ib] = a * sn + b * cs;
            }
            r
        };
        let mut out = vec![0f64; s.n_heads * hd];
        for h in 0..s.n_heads {
            let kvh = h * s.n_kv_heads / s.n_heads;
            let qr = rot(&q[upto], upto, h);
            let logits: Vec<f64> = (0..=upto)
                .map(|t| {
                    let kr = rot(&k[t], t, kvh);
                    qr.iter().zip(&kr).map(|(a, b)| a * b).sum::<f64>() / (hd as f64).sqrt()
                })
                .collect();
            let m = logits.iter().cloned().fold(f64::MIN, f64::max);
            let ex: Vec<f64> = logits.iter().map(|l| (l - m).exp()).collect();
            let z: f64 = ex.iter().sum();
            for t in 0..=upto {
                for i in 0..hd {
                    out[h * hd + i] += ex[t] / z * v[t][kvh * hd + i] as f64;
                }
            }
        }
        out
    }

    fn check(style: RopeStyle) {
        let s = AttnShape {
            n_heads: 6,
            n_kv_heads: 2,
            head_dim: 16,
            rope_theta: 10000.0,
            rope_style: style,
            scale: None,
        };
        let n = 9;
        let mut rng = SplitMix(42);
        let mut gen = |dim: usize| -> Vec<Vec<f32>> {
            (0..n)
                .map(|_| (0..dim).map(|_| rng.noise()).collect())
                .collect()
        };
        let (q, k, v) = (gen(s.q_dim()), gen(s.kv_dim()), gen(s.kv_dim()));
        let be = Scalar;
        // Fill the cache incrementally exactly like the decoder does.
        let (mut kc, mut vc) = (Vec::new(), Vec::new());
        for t in 0..n {
            let mut kr = k[t].clone();
            rope_heads(&be, &s, &mut kr, s.n_kv_heads, t);
            kv_push(&mut kc, &kr);
            kv_push(&mut vc, &v[t]);
            let mut qr = q[t].clone();
            rope_heads(&be, &s, &mut qr, s.n_heads, t);
            let mut out = vec![0f32; s.q_dim()];
            attend(&be, &s, &qr, &kc, &vc, t + 1, &mut out);
            let want = naive(&s, &q, &k, &v, t);
            let scale = want.iter().fold(0f64, |m, x| m.max(x.abs()));
            let err = out
                .iter()
                .zip(&want)
                .fold(0f64, |m, (a, b)| m.max((*a as f64 - b).abs()));
            // the f16 cache rounds K and V to 11 significant bits
            assert!(
                err / scale <= 2e-3,
                "{style:?} pos {t}: rel err {}",
                err / scale
            );
        }
    }

    #[test]
    fn matches_naive_neox() {
        check(RopeStyle::NeoX);
    }

    #[test]
    fn matches_naive_interleaved() {
        check(RopeStyle::Interleaved);
    }

    #[test]
    fn single_position_returns_value() {
        let s = AttnShape {
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 4,
            rope_theta: 10000.0,
            rope_style: RopeStyle::NeoX,
            scale: None,
        };
        let q = vec![0.3; 8];
        let k = h16(&[0.1, 0.2, 0.3, 0.4]);
        let v = h16(&[1.0, 2.0, 3.0, 4.0]);
        let mut out = vec![0f32; 8];
        attend(&Scalar, &s, &q, &k, &v, 1, &mut out);
        assert_eq!(&out[..4], &w32(&v)[..]);
        assert_eq!(&out[4..], &w32(&v)[..]);
    }
}
