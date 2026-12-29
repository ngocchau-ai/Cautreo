//! Native GGUF K-quant weights (Q4_K, Q6_K) times int8 activations (Q8_K style).
//!
//! The activation is quantised once per call, per 256 values: `d = amax/127` (f32) and
//! `q = round_half_even(x * 127/amax)`, with 16- and 32-value sums of `q` kept beside it.
//!
//! The function computed is defined lane by lane, exactly as the AVX-512 kernels run it: 16
//! rows at a time, one f32 lane per row, the rows' 4-byte weight groups transposed so that
//! one vpdpbusd with a broadcast activation dword serves all 16 rows. Per super-block, exact
//! i32 sub-block dots are scaled in f32 with fused multiply-adds (see `dot_q45k_ref` and
//! `dot_q6k_ref`). The scalar references compute the same lanes in the same order, so they are
//! bit-identical to the SIMD kernels, for any row tiling, token tiling or thread split.
use cautreo_tensor::kquant::{q5k_codes, q6k_codes, scale_min_k4};
use cautreo_tensor::{f16_to_f32, DType, WeightView};

pub const QK: usize = 256;
pub const Q4K_BYTES: usize = 144;
pub const Q5K_BYTES: usize = 176;
pub const Q6K_BYTES: usize = 210;
/// Tokens per call of the 16-row kernel.
const TB16: usize = 8;

/// Quantised activations for `n` tokens of `cols` values each.
#[derive(Default)]
pub struct XQ8K {
    cols: usize,
    /// Element order.
    q: Vec<i8>,
    d: Vec<f32>,
    bs16: Vec<i16>,
    bs32: Vec<i16>,
    /// Copies in the AMX tile layout (empty unless the batch uses tiles), see `Tiles`.
    tl: Tiles,
    tiled: usize,
}

/// Activations re-laid for AMX, per 16-token tile `tt` and block `b` (`bi = tt*nb + b`):
/// `q`: 8 sub-blocks x 8 rows x (16 tokens x 4 bytes) at `bi*4096`; `d`: 16 scales at `bi*16`;
/// `p32`: 4 x 16 dwords (32-value sums 2p, 2p+1 as i16 pairs); `b16`: 16 x 16 dwords
/// (32 x 16-value sums). Tokens past `n` in the last tile hold stale values; their output
/// columns are never stored.
#[derive(Default)]
pub(crate) struct Tiles {
    pub(crate) q: Vec<i8>,
    pub(crate) d: Vec<f32>,
    pub(crate) p32: Vec<i32>,
    pub(crate) b16: Vec<i32>,
}

#[inline(always)]
fn rne(v: f32) -> f32 {
    // round half to even for |v| < 2^22 under the default rounding mode, no libm call
    const M: f32 = 12_582_912.0;
    (v + M) - M
}

impl XQ8K {
    /// Sizes the buffers for `n` tokens of `xs` (does not quantise).
    pub fn prepare(&mut self, xs: &[f32], n: usize) {
        assert!(n > 0 && xs.len().is_multiple_of(n));
        let cols = xs.len() / n;
        assert!(cols.is_multiple_of(QK), "K-quant row length must be a multiple of 256");
        let nb = xs.len() / QK;
        self.cols = cols;
        self.q.resize(xs.len(), 0);
        self.d.resize(nb, 0.0);
        self.bs16.resize(nb * 16, 0);
        self.bs32.resize(nb * 8, 0);
        #[cfg(target_arch = "x86_64")]
        if n >= crate::amx::min_tokens() && crate::amx::amx_ok() {
            let nbt = n.div_ceil(16) * (cols / QK);
            self.tl.q.resize(nbt * 4096, 0);
            self.tl.d.resize(nbt * 16, 0.0);
            self.tl.p32.resize(nbt * 64, 0);
            self.tl.b16.resize(nbt * 256, 0);
            self.tiled = n;
        } else {
            self.tiled = 0;
        }
    }

    /// Tokens laid out for tiles by the last `prepare` (0: none).
    pub(crate) fn tiled(&self) -> usize {
        self.tiled
    }

    pub(crate) fn tiles(&self) -> &Tiles {
        &self.tl
    }

    pub fn quantize(&mut self, xs: &[f32], n: usize) {
        self.prepare(xs, n);
        let nb = xs.len() / QK;
        // SAFETY: buffers were sized for nb blocks by `prepare`.
        unsafe { self.raw().quant_blocks(xs, 0..nb) };
    }

    /// Raw buffer pointers, for quantising disjoint block ranges from several threads.
    pub fn raw(&mut self) -> XQRaw {
        XQRaw {
            q: self.q.as_mut_ptr(),
            d: self.d.as_mut_ptr(),
            bs16: self.bs16.as_mut_ptr(),
            bs32: self.bs32.as_mut_ptr(),
            nbc: self.cols / QK,
            tiled: self.tiled > 0,
            tq: self.tl.q.as_mut_ptr(),
            td: self.tl.d.as_mut_ptr(),
            tp: self.tl.p32.as_mut_ptr(),
            tb: self.tl.b16.as_mut_ptr(),
        }
    }

    fn tok(&self, t: usize) -> XTok<'_> {
        let (c, nb) = (self.cols, self.cols / QK);
        XTok {
            q: &self.q[t * c..(t + 1) * c],
            d: &self.d[t * nb..(t + 1) * nb],
            bs16: &self.bs16[t * nb * 16..(t + 1) * nb * 16],
            bs32: &self.bs32[t * nb * 8..(t + 1) * nb * 8],
        }
    }
}

/// Raw view of an `XQ8K`'s buffers (see `XQ8K::raw`).
#[derive(Clone, Copy)]
pub struct XQRaw {
    q: *mut i8,
    d: *mut f32,
    bs16: *mut i16,
    bs32: *mut i16,
    nbc: usize,
    tiled: bool,
    tq: *mut i8,
    td: *mut f32,
    tp: *mut i32,
    tb: *mut i32,
}
// SAFETY: callers write disjoint block ranges only (see `quant_blocks`).
unsafe impl Send for XQRaw {}
unsafe impl Sync for XQRaw {}

impl XQRaw {
    /// Quantises blocks `bs` of `xs` (256 values each).
    ///
    /// # Safety
    /// The buffers must hold every block in `bs` (`XQ8K::prepare`), and no other thread may
    /// touch those blocks during the call.
    pub unsafe fn quant_blocks(&self, xs: &[f32], bs: std::ops::Range<usize>) {
        for b in bs {
            let blk = &xs[b * QK..(b + 1) * QK];
            let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
            let id = if amax != 0.0 { 127.0 / amax } else { 0.0 };
            // SAFETY: block b is in bounds and exclusive to this call (contract).
            let (q, d, bs16, bs32) = unsafe {
                (
                    std::slice::from_raw_parts_mut(self.q.add(b * QK), QK),
                    &mut *self.d.add(b),
                    std::slice::from_raw_parts_mut(self.bs16.add(b * 16), 16),
                    std::slice::from_raw_parts_mut(self.bs32.add(b * 8), 8),
                )
            };
            *d = amax / 127.0;
            for (o, v) in q.iter_mut().zip(blk) {
                *o = rne(v * id).clamp(-127.0, 127.0) as i8;
            }
            for k in 0..16 {
                bs16[k] = q[16 * k..16 * k + 16].iter().map(|&v| v as i16).sum();
            }
            for j in 0..8 {
                bs32[j] = bs16[2 * j] + bs16[2 * j + 1];
            }
            if self.tiled {
                // token t = b / nbc, block bc = b % nbc -> tile copies (disjoint per block)
                let (t, bc) = (b / self.nbc, b % self.nbc);
                let (bi, ln) = ((t / 16) * self.nbc + bc, t % 16);
                // SAFETY: `prepare` sized the tile buffers for every block of n tokens.
                unsafe {
                    for j in 0..8 {
                        for kk in 0..8 {
                            let src = q.as_ptr().add(32 * j + 4 * kk) as *const u32;
                            let dst = self.tq.add(bi * 4096 + j * 512 + kk * 64 + ln * 4) as *mut u32;
                            dst.write_unaligned(src.read_unaligned());
                        }
                    }
                    *self.td.add(bi * 16 + ln) = *d;
                    for p in 0..4 {
                        *self.tp.add((bi * 4 + p) * 16 + ln) = (bs32[2 * p] as u16 as u32 | ((bs32[2 * p + 1] as u16 as u32) << 16)) as i32;
                    }
                    for k in 0..16 {
                        *self.tb.add((bi * 16 + k) * 16 + ln) = 32 * bs16[k] as i32;
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct XTok<'a> {
    pub(crate) q: &'a [i8],
    pub(crate) d: &'a [f32],
    pub(crate) bs16: &'a [i16],
    #[allow(dead_code)]
    pub(crate) bs32: &'a [i16],
}

#[inline(always)]
fn h(b: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[0], b[1]]))
}

/// Scalar reference: one Q4_K row against one token (same lanes as the SIMD kernel).
fn dot_q4k_ref(row: &[u8], x: XTok<'_>) -> f32 {
    dot_q45k_ref(row, x, false)
}

/// Q4_K and Q5_K, as the 16-row kernel computes each row (one f32 lane per row): per
/// super-block, exact i32 sub-block dots `S_j` (32 values) and the mins term
/// `M = sum_j m_j * B_j` (B = 32-value sums of the activation), the exact integer
/// `A = sum_j sc_j * S_j`, then `fb = fma(A, d, -M * dmin)`, `F = fma(fb, dx, F)`.
/// Q5_K codes carry a fifth (high) bit.
fn dot_q45k_ref(row: &[u8], x: XTok<'_>, five: bool) -> f32 {
    let mut f = 0f32;
    let bb = if five { Q5K_BYTES } else { Q4K_BYTES };
    let mut u = [0u8; 256];
    for (b, blk) in row.chunks_exact(bb).enumerate() {
        let (d, dmin) = (h(blk), h(&blk[2..]));
        if five {
            q5k_codes(blk, &mut u);
        } else {
            for c in 0..8 {
                for l in 0..32 {
                    let q = blk[16 + 32 * (c / 2) + l];
                    u[32 * c + l] = if c % 2 == 0 { q & 0xf } else { q >> 4 };
                }
            }
        }
        let xq = &x.q[b * QK..(b + 1) * QK];
        let bs = &x.bs32[b * 8..b * 8 + 8];
        let m: i32 = (0..8).map(|j| scale_min_k4(j, &blk[4..16]).1 as i32 * bs[j] as i32).sum();
        // exact integer sum of the scaled sub-block dots (|acc| < 2^27 for Q5_K)
        let acc: i32 = (0..8)
            .map(|j| scale_min_k4(j, &blk[4..16]).0 as i32 * (0..32).map(|e| u[32 * j + e] as i32 * xq[32 * j + e] as i32).sum::<i32>())
            .sum();
        let fb = (acc as f32).mul_add(d, (-(m as f32)).mul_add(dmin, 0.0));
        f = fb.mul_add(x.d[b], f);
    }
    f
}

/// Scalar reference: one Q5_K row against one token.
fn dot_q5k_ref(row: &[u8], x: XTok<'_>) -> f32 {
    dot_q45k_ref(row, x, true)
}

/// Scalar reference: one Q6_K row against one token, as the 16-row kernel computes it: per
/// 16-value sub-block the exact `V_s = sum(code*x) - 32*B_s` (B = 16-value sums), then
/// `fb = fma(V_s, d*sc_s, fb)` for s = 0..16 and `F = fma(fb, dx, F)`.
fn dot_q6k_ref(row: &[u8], x: XTok<'_>) -> f32 {
    let mut f = 0f32;
    let mut u = [0u8; 256];
    for (b, blk) in row.chunks_exact(Q6K_BYTES).enumerate() {
        q6k_codes(blk, &mut u);
        let d = h(&blk[208..]);
        let xq = &x.q[b * QK..(b + 1) * QK];
        let bs = &x.bs16[b * 16..b * 16 + 16];
        let mut fb = 0f32;
        for s in 0..16 {
            let v: i32 = -32 * bs[s] as i32 + (0..16).map(|e| u[16 * s + e] as i32 * xq[16 * s + e] as i32).sum::<i32>();
            fb = (v as f32).mul_add(d * (blk[192 + s] as i8) as f32, fb);
        }
        f = fb.mul_add(x.d[b], f);
    }
    f
}

pub fn is_kquant(d: DType) -> bool {
    matches!(d, DType::Q4K | DType::Q5K | DType::Q6K) || crate::iq::is_iq(d)
}

/// AVX-512 VNNI kernels present on this CPU.
pub fn simd_ok() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *OK.get_or_init(|| {
            is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vl")
                && is_x86_feature_detected!("avx512vnni")
                && is_x86_feature_detected!("f16c")
                && std::env::var("CAUTREO_KQ_SIMD").as_deref() != Ok("0")
        })
    }
    #[cfg(target_arch = "aarch64")]
    {
        static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *OK.get_or_init(|| {
            std::arch::is_aarch64_feature_detected!("dotprod")
                && std::env::var("CAUTREO_KQ_SIMD").as_deref() != Ok("0")
        })
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    false
}

thread_local! {
    static XQ: std::cell::RefCell<XQ8K> = std::cell::RefCell::new(XQ8K::default());
}

/// `y_t = W x_t` for every token in `xs` (`ys[t][r]`, ld = rows of `w`).
fn rows_many(w: &WeightView<'_>, xs: &[XTok<'_>], out: &mut dyn FnMut(usize, usize, f32), force_ref: bool) {
    if crate::iq::is_iq(w.dtype) {
        let _ = force_ref;
        crate::iq::rows(w, xs, out);
        return;
    }
    let rb = w.row_bytes();
    #[cfg(target_arch = "x86_64")]
    if !force_ref && simd_ok() {
        let nb = w.cols / QK;
        let base = w.bytes.as_ptr();
        // 16-row groups; a short tail group repeats its last row (rows are independent lanes)
        let groups: Vec<([*const u8; 16], usize, usize)> = (0..w.rows.div_ceil(16))
            .map(|g| {
                let r = 16 * g;
                let keep = 16.min(w.rows - r);
                // SAFETY: r + i.min(keep-1) < rows, so every pointer is inside w.bytes.
                let p = std::array::from_fn(|i| unsafe { base.add((r + i.min(keep - 1)) * rb) });
                (p, r, keep)
            })
            .collect();
        let kind = match w.dtype {
            DType::Q4K => 0,
            DType::Q5K => 1,
            _ => 2,
        };
        let mut t = 0;
        while t < xs.len() {
            let left = xs.len() - t;
            // exact small batches (speculative verification passes) unpack each weight block once
            let tb = if left >= TB16 { TB16 } else if left >= 8 { 8 } else { left };
            for &(p, r, keep) in &groups {
                let mut o = [[0f32; 16]; TB16];
                // SAFETY: AVX-512 VNNI detected; 16 row pointers with nb blocks each inside
                // w.bytes, every token holds nb blocks.
                unsafe {
                    let x = &xs[t..t + tb];
                    match (tb, kind) {
                        (TB16, 0) => x86::gemm16_q45k::<TB16, false>(&p, nb, x, &mut o),
                        (TB16, 1) => x86::gemm16_q45k::<TB16, true>(&p, nb, x, &mut o),
                        (TB16, _) => x86::gemm16_q6k::<TB16>(&p, nb, x, &mut o),
                        (7, 0) => x86::gemm16_q45k::<7, false>(&p, nb, x, &mut o),
                        (7, 1) => x86::gemm16_q45k::<7, true>(&p, nb, x, &mut o),
                        (7, _) => x86::gemm16_q6k::<7>(&p, nb, x, &mut o),
                        (6, 0) => x86::gemm16_q45k::<6, false>(&p, nb, x, &mut o),
                        (6, 1) => x86::gemm16_q45k::<6, true>(&p, nb, x, &mut o),
                        (6, _) => x86::gemm16_q6k::<6>(&p, nb, x, &mut o),
                        (5, 0) => x86::gemm16_q45k::<5, false>(&p, nb, x, &mut o),
                        (5, 1) => x86::gemm16_q45k::<5, true>(&p, nb, x, &mut o),
                        (5, _) => x86::gemm16_q6k::<5>(&p, nb, x, &mut o),
                        (4, 0) => x86::gemm16_q45k::<4, false>(&p, nb, x, &mut o),
                        (4, 1) => x86::gemm16_q45k::<4, true>(&p, nb, x, &mut o),
                        (4, _) => x86::gemm16_q6k::<4>(&p, nb, x, &mut o),
                        (3, 0) => x86::gemm16_q45k::<3, false>(&p, nb, x, &mut o),
                        (3, 1) => x86::gemm16_q45k::<3, true>(&p, nb, x, &mut o),
                        (3, _) => x86::gemm16_q6k::<3>(&p, nb, x, &mut o),
                        (2, 0) => x86::gemm16_q45k::<2, false>(&p, nb, x, &mut o),
                        (2, 1) => x86::gemm16_q45k::<2, true>(&p, nb, x, &mut o),
                        (2, _) => x86::gemm16_q6k::<2>(&p, nb, x, &mut o),
                        (_, 0) => x86::gemm16_q45k::<1, false>(&p, nb, x, &mut o),
                        (_, 1) => x86::gemm16_q45k::<1, true>(&p, nb, x, &mut o),
                        (_, _) => x86::gemm16_q6k::<1>(&p, nb, x, &mut o),
                    }
                }
                for (i, row) in o.iter().take(tb).enumerate() {
                    for (k, v) in row.iter().take(keep).enumerate() {
                        out(t + i, r + k, *v);
                    }
                }
            }
            t += tb;
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if !force_ref && simd_ok() {
        let nb = w.cols / QK;
        let base = w.bytes.as_ptr();
        let mut r = 0usize;
        while r + 4 <= w.rows {
            // SAFETY: r + 3 < w.rows so all 4 row slices lie within w.bytes.
            let rows4 = [
                unsafe { base.add(r * rb) },
                unsafe { base.add((r + 1) * rb) },
                unsafe { base.add((r + 2) * rb) },
                unsafe { base.add((r + 3) * rb) },
            ];
            for (t, x) in xs.iter().enumerate() {
                // SAFETY: simd_ok() verified dotprod; rows4 hold nb blocks each; x holds nb blocks.
                let vals = unsafe {
                    match w.dtype {
                        DType::Q4K => arm64::dot4_q45k::<false>(rows4, nb, *x),
                        DType::Q5K => arm64::dot4_q45k::<true>(rows4, nb, *x),
                        _ => arm64::dot4_q6k(rows4, nb, *x),
                    }
                };
                for (k, v) in vals.into_iter().enumerate() {
                    out(t, r + k, v);
                }
            }
            r += 4;
        }
        while r < w.rows {
            // SAFETY: r < w.rows.
            let rp = unsafe { base.add(r * rb) };
            for (t, x) in xs.iter().enumerate() {
                // SAFETY: simd_ok() verified dotprod; rp holds nb blocks; x holds nb blocks.
                let v = unsafe {
                    match w.dtype {
                        DType::Q4K => arm64::dot1_q45k::<false>(rp, nb, *x),
                        DType::Q5K => arm64::dot1_q45k::<true>(rp, nb, *x),
                        _ => arm64::dot1_q6k(rp, nb, *x),
                    }
                };
                out(t, r, v);
            }
            r += 1;
        }
        return;
    }
    for r in 0..w.rows {
        for (t, x) in xs.iter().enumerate() {
            let v = match w.dtype {
                DType::Q4K => dot_q4k_ref(w.row(r), *x),
                DType::Q5K => dot_q5k_ref(w.row(r), *x),
                _ => dot_q6k_ref(w.row(r), *x),
            };
            out(t, r, v);
        }
    }
}

/// `y = W x` for a Q4_K / Q6_K weight through the int8 path.
pub fn matvec(w: &WeightView<'_>, x: &[f32], y: &mut [f32], force_ref: bool) {
    assert!(is_kquant(w.dtype) && x.len() == w.cols && y.len() == w.rows);
    XQ.with(|c| {
        let mut g = c.borrow_mut();
        g.quantize(x, 1);
        rows_many(w, &[g.tok(0)], &mut |_, r, v| y[r] = v, force_ref);
    })
}

/// Batched form: rows outer (a 4-row tile stays in L1), tokens inner. Each value is the same as
/// `matvec` on that token.
///
/// # Safety
/// As for `Backend::matmul`.
pub unsafe fn matmul(w: &WeightView<'_>, xs: &[f32], n: usize, ys: *mut f32, ld: usize, force_ref: bool) {
    assert!(is_kquant(w.dtype) && xs.len() == n * w.cols);
    XQ.with(|c| {
        let mut g = c.borrow_mut();
        g.quantize(xs, n);
        // SAFETY: forwarded contract.
        unsafe { matmul_q(w, &g, n, ys, ld, force_ref) }
    })
}

/// `matmul` on activations already quantised (`XQ8K::quantize` or block-parallel
/// `quant_blocks`), so a row-split over threads quantises once instead of once per thread.
///
/// # Safety
/// As for `Backend::matmul`; `xq` holds `n` tokens of `w.cols` values.
pub unsafe fn matmul_q(w: &WeightView<'_>, xq: &XQ8K, n: usize, ys: *mut f32, ld: usize, force_ref: bool) {
    assert!(is_kquant(w.dtype) && xq.cols == w.cols && xq.q.len() >= n * w.cols);
    let toks: Vec<XTok<'_>> = (0..n).map(|t| xq.tok(t)).collect();
    let rb = w.row_bytes();
    #[cfg(target_arch = "x86_64")]
    if !force_ref && xq.tiled() == n && matches!(w.dtype, DType::Q4K | DType::Q6K) && crate::amx::amx_ok() {
        // SAFETY: forwarded contract; tile buffers built for these n tokens.
        let done = unsafe { crate::amx::matmul(w, xq, n, ys, ld) };
        if done < w.rows {
            let sub = WeightView { dtype: w.dtype, rows: w.rows - done, cols: w.cols, bytes: &w.bytes[done * rb..] };
            // SAFETY: as below, rows [done, rows).
            rows_many(&sub, &toks, &mut |t, r, v| unsafe { *ys.add(t * ld + done + r) = v }, force_ref);
        }
        return;
    }
    // 32-row bands keep the band's weights in L1/L2 while all tokens pass
    static BAND: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let band = *BAND.get_or_init(|| std::env::var("CAUTREO_KQ_BAND").ok().and_then(|v| v.parse().ok()).unwrap_or(32));
    let mut r0 = 0;
    while r0 < w.rows {
        let len = band.min(w.rows - r0);
        let sub = WeightView { dtype: w.dtype, rows: len, cols: w.cols, bytes: &w.bytes[r0 * rb..(r0 + len) * rb] };
        // SAFETY: caller contract, ys writable at t*ld + r for r < rows.
        rows_many(&sub, &toks, &mut |t, r, v| unsafe { *ys.add(t * ld + r0 + r) = v }, force_ref);
        r0 += len;
    }
}

#[cfg(target_arch = "aarch64")]
mod arm64 {
    use super::{h, XTok, Q4K_BYTES, Q5K_BYTES, Q6K_BYTES, QK};
    use std::arch::aarch64::*;

    #[inline(always)]
    unsafe fn unpack_scales_k4(q: *const u8) -> ([u8; 8], [u8; 8]) {
        unsafe {
            let (q0, q1, q2, q3) = (*q, *q.add(1), *q.add(2), *q.add(3));
            let (q4, q5, q6, q7) = (*q.add(4), *q.add(5), *q.add(6), *q.add(7));
            let (q8, q9, q10, q11) = (*q.add(8), *q.add(9), *q.add(10), *q.add(11));
            let sc = [
                q0 & 63,
                q1 & 63,
                q2 & 63,
                q3 & 63,
                (q8 & 0x0f) | ((q0 >> 6) << 4),
                (q9 & 0x0f) | ((q1 >> 6) << 4),
                (q10 & 0x0f) | ((q2 >> 6) << 4),
                (q11 & 0x0f) | ((q3 >> 6) << 4),
            ];
            let mn = [
                q4 & 63,
                q5 & 63,
                q6 & 63,
                q7 & 63,
                (q8 >> 4) | ((q4 >> 6) << 4),
                (q9 >> 4) | ((q5 >> 6) << 4),
                (q10 >> 4) | ((q6 >> 6) << 4),
                (q11 >> 4) | ((q7 >> 6) << 4),
            ];
            (sc, mn)
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    unsafe fn block_q45k<const FIVE: bool>(
        blk: *const u8,
        xq: *const i8,
        bs: *const i16,
        xd: f32,
        f: f32,
    ) -> f32 {
        unsafe {
            let b_slice = std::slice::from_raw_parts(blk, if FIVE { Q5K_BYTES } else { Q4K_BYTES });
            let d = h(b_slice);
            let dmin = h(&b_slice[2..]);
            let (sc, mn) = unpack_scales_k4(blk.add(4));
            let m4 = vdupq_n_u8(0x0f);
            let one = vdupq_n_u8(1);
            let mut h0 = if FIVE { vld1q_u8(blk.add(16)) } else { vdupq_n_u8(0) };
            let mut h1 = if FIVE { vld1q_u8(blk.add(32)) } else { vdupq_n_u8(0) };
            let qs = blk.add(if FIVE { 48 } else { 16 });
            let mut m = 0i32;
            for i in 0..8usize {
                m += mn[i] as i32 * *bs.add(i) as i32;
            }
            let mut acc = 0i32;
            for g in 0..4usize {
                let v0 = vld1q_u8(qs.add(32 * g));
                let v1 = vld1q_u8(qs.add(32 * g + 16));
                let mut lo0 = vandq_u8(v0, m4);
                let mut lo1 = vandq_u8(v1, m4);
                let mut hi0 = vshrq_n_u8::<4>(v0);
                let mut hi1 = vshrq_n_u8::<4>(v1);
                if FIVE {
                    lo0 = vorrq_u8(lo0, vshlq_n_u8::<4>(vandq_u8(h0, one)));
                    lo1 = vorrq_u8(lo1, vshlq_n_u8::<4>(vandq_u8(h1, one)));
                    h0 = vshrq_n_u8::<1>(h0);
                    h1 = vshrq_n_u8::<1>(h1);
                    hi0 = vorrq_u8(hi0, vshlq_n_u8::<4>(vandq_u8(h0, one)));
                    hi1 = vorrq_u8(hi1, vshlq_n_u8::<4>(vandq_u8(h1, one)));
                    if g < 3 {
                        h0 = vshrq_n_u8::<1>(h0);
                        h1 = vshrq_n_u8::<1>(h1);
                    }
                }
                let x0 = vld1q_s8(xq.add(64 * g));
                let x1 = vld1q_s8(xq.add(64 * g + 16));
                let x2 = vld1q_s8(xq.add(64 * g + 32));
                let x3 = vld1q_s8(xq.add(64 * g + 48));

                let mut s0 = vdupq_n_s32(0);
                s0 = vdotq_s32(s0, vreinterpretq_s8_u8(lo0), x0);
                s0 = vdotq_s32(s0, vreinterpretq_s8_u8(lo1), x1);
                let mut s1 = vdupq_n_s32(0);
                s1 = vdotq_s32(s1, vreinterpretq_s8_u8(hi0), x2);
                s1 = vdotq_s32(s1, vreinterpretq_s8_u8(hi1), x3);
                let p = vpaddq_s32(s0, s1);
                let q = vpaddq_s32(p, p);
                acc += sc[2 * g] as i32 * vgetq_lane_s32::<0>(q)
                    + sc[2 * g + 1] as i32 * vgetq_lane_s32::<1>(q);
            }
            let fb = (acc as f32).mul_add(d, (-(m as f32)).mul_add(dmin, 0.0));
            fb.mul_add(xd, f)
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    pub(super) unsafe fn dot1_q45k<const FIVE: bool>(row: *const u8, nb: usize, x: XTok<'_>) -> f32 {
        let bb = if FIVE { Q5K_BYTES } else { Q4K_BYTES };
        let mut f = 0f32;
        for b in 0..nb {
            // SAFETY: caller guarantees nb blocks in row and x.
            f = unsafe {
                block_q45k::<FIVE>(
                    row.add(b * bb),
                    x.q.as_ptr().add(b * QK),
                    x.bs32.as_ptr().add(b * 8),
                    *x.d.get_unchecked(b),
                    f,
                )
            };
        }
        f
    }

    /// 4-row batched Q4_K / Q5_K dot sharing activation register loads across all 4 rows.
    #[target_feature(enable = "neon,dotprod")]
    pub(super) unsafe fn dot4_q45k<const FIVE: bool>(rows: [*const u8; 4], nb: usize, x: XTok<'_>) -> [f32; 4] {
        let bb = if FIVE { Q5K_BYTES } else { Q4K_BYTES };
        let qs_off = if FIVE { 48 } else { 16 };
        let mut f = [0f32; 4];
        unsafe {
            let m4 = vdupq_n_u8(0x0f);
            let one = vdupq_n_u8(1);
            for b in 0..nb {
                let xq = x.q.as_ptr().add(b * QK);
                let bs = x.bs32.as_ptr().add(b * 8);
                let xd = *x.d.get_unchecked(b);
                let bs_i32: [i32; 8] = std::array::from_fn(|i| *bs.add(i) as i32);
                let mut m = [0i32; 4];
                let mut acc = [0i32; 4];
                let mut d = [0f32; 4];
                let mut dmin = [0f32; 4];
                let mut sc = [[0u8; 8]; 4];
                let mut h0 = [vdupq_n_u8(0); 4];
                let mut h1 = [vdupq_n_u8(0); 4];
                for r in 0..4usize {
                    let blk = rows[r].add(b * bb);
                    let b_slice = std::slice::from_raw_parts(blk, bb);
                    d[r] = h(b_slice);
                    dmin[r] = h(&b_slice[2..]);
                    let (sr, mr) = unpack_scales_k4(blk.add(4));
                    sc[r] = sr;
                    let mut mr_sum = 0i32;
                    for i in 0..8usize {
                        mr_sum += mr[i] as i32 * bs_i32[i];
                    }
                    m[r] = mr_sum;
                    if FIVE {
                        h0[r] = vld1q_u8(blk.add(16));
                        h1[r] = vld1q_u8(blk.add(32));
                    }
                }
                for g in 0..4usize {
                    let x0 = vld1q_s8(xq.add(64 * g));
                    let x1 = vld1q_s8(xq.add(64 * g + 16));
                    let x2 = vld1q_s8(xq.add(64 * g + 32));
                    let x3 = vld1q_s8(xq.add(64 * g + 48));
                    for r in 0..4usize {
                        let qs = rows[r].add(b * bb + qs_off + 32 * g);
                        let v0 = vld1q_u8(qs);
                        let v1 = vld1q_u8(qs.add(16));
                        let mut lo0 = vandq_u8(v0, m4);
                        let mut lo1 = vandq_u8(v1, m4);
                        let mut hi0 = vshrq_n_u8::<4>(v0);
                        let mut hi1 = vshrq_n_u8::<4>(v1);
                        if FIVE {
                            lo0 = vorrq_u8(lo0, vshlq_n_u8::<4>(vandq_u8(h0[r], one)));
                            lo1 = vorrq_u8(lo1, vshlq_n_u8::<4>(vandq_u8(h1[r], one)));
                            let h0_1 = vshrq_n_u8::<1>(h0[r]);
                            let h1_1 = vshrq_n_u8::<1>(h1[r]);
                            hi0 = vorrq_u8(hi0, vshlq_n_u8::<4>(vandq_u8(h0_1, one)));
                            hi1 = vorrq_u8(hi1, vshlq_n_u8::<4>(vandq_u8(h1_1, one)));
                            if g < 3 {
                                h0[r] = vshrq_n_u8::<1>(h0_1);
                                h1[r] = vshrq_n_u8::<1>(h1_1);
                            }
                        }
                        let mut s0 = vdupq_n_s32(0);
                        s0 = vdotq_s32(s0, vreinterpretq_s8_u8(lo0), x0);
                        s0 = vdotq_s32(s0, vreinterpretq_s8_u8(lo1), x1);
                        let mut s1 = vdupq_n_s32(0);
                        s1 = vdotq_s32(s1, vreinterpretq_s8_u8(hi0), x2);
                        s1 = vdotq_s32(s1, vreinterpretq_s8_u8(hi1), x3);
                        let p = vpaddq_s32(s0, s1);
                        let q = vpaddq_s32(p, p);
                        acc[r] += sc[r][2 * g] as i32 * vgetq_lane_s32::<0>(q)
                            + sc[r][2 * g + 1] as i32 * vgetq_lane_s32::<1>(q);
                    }
                }
                for r in 0..4usize {
                    let fb = (acc[r] as f32).mul_add(d[r], (-(m[r] as f32)).mul_add(dmin[r], 0.0));
                    f[r] = fb.mul_add(xd, f[r]);
                }
            }
        }
        f
    }

    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn block_q6k(blk: *const u8, xq: *const i8, bs: *const i16, xd: f32, f: f32) -> f32 {
        unsafe {
            let b_slice = std::slice::from_raw_parts(blk, Q6K_BYTES);
            let d = h(&b_slice[208..]);
            let m4 = vdupq_n_u8(0x0f);
            let m2 = vdupq_n_u8(0x03);
            let mut fb = 0f32;
            for half in 0..2usize {
                let ql = blk.add(64 * half);
                let qh = blk.add(128 + 32 * half);
                let xb = xq.add(128 * half);
                let sbase = half * 8;
                // Unpack 4 x 32 bytes (q0..q3) from ql/qh
                let ql0_l = vld1q_u8(ql);
                let ql0_h = vld1q_u8(ql.add(16));
                let ql1_l = vld1q_u8(ql.add(32));
                let ql1_h = vld1q_u8(ql.add(48));
                let qh_l = vld1q_u8(qh);
                let qh_h = vld1q_u8(qh.add(16));

                let u: [int8x16_t; 8] = [
                    vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0_l, m4), vshlq_n_u8::<4>(vandq_u8(qh_l, m2)))),
                    vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0_h, m4), vshlq_n_u8::<4>(vandq_u8(qh_h, m2)))),
                    vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1_l, m4), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(qh_l), m2)))),
                    vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1_h, m4), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(qh_h), m2)))),
                    vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql0_l), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(qh_l), m2)))),
                    vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql0_h), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(qh_h), m2)))),
                    vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql1_l), vshlq_n_u8::<4>(vshrq_n_u8::<6>(qh_l)))),
                    vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql1_h), vshlq_n_u8::<4>(vshrq_n_u8::<6>(qh_h)))),
                ];
                for s in 0..8usize {
                    let v = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), u[s], vld1q_s8(xb.add(16 * s))))
                        - 32 * *bs.add(sbase + s) as i32;
                    let sc = (b_slice[192 + sbase + s] as i8) as f32;
                    fb = (v as f32).mul_add(d * sc, fb);
                }
            }
            fb.mul_add(xd, f)
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    pub(super) unsafe fn dot1_q6k(row: *const u8, nb: usize, x: XTok<'_>) -> f32 {
        let mut f = 0f32;
        for b in 0..nb {
            f = unsafe {
                block_q6k(
                    row.add(b * Q6K_BYTES),
                    x.q.as_ptr().add(b * QK),
                    x.bs16.as_ptr().add(b * 16),
                    *x.d.get_unchecked(b),
                    f,
                )
            };
        }
        f
    }

    #[target_feature(enable = "neon,dotprod")]
    pub(super) unsafe fn dot4_q6k(rows: [*const u8; 4], nb: usize, x: XTok<'_>) -> [f32; 4] {
        let mut f = [0f32; 4];
        unsafe {
            let m4 = vdupq_n_u8(0x0f);
            let m2 = vdupq_n_u8(0x03);
            for b in 0..nb {
                let xq = x.q.as_ptr().add(b * QK);
                let bs = x.bs16.as_ptr().add(b * 16);
                let xd = *x.d.get_unchecked(b);
                let mut fb = [0f32; 4];
                let mut d = [0f32; 4];
                for r in 0..4usize {
                    let b_slice = std::slice::from_raw_parts(rows[r].add(b * Q6K_BYTES), Q6K_BYTES);
                    d[r] = h(&b_slice[208..]);
                }
                for half in 0..2usize {
                    let xb = xq.add(128 * half);
                    let sbase = half * 8;
                    let xv: [int8x16_t; 8] = std::array::from_fn(|s| vld1q_s8(xb.add(16 * s)));
                    for r in 0..4usize {
                        let blk = rows[r].add(b * Q6K_BYTES);
                        let ql = blk.add(64 * half);
                        let qh = blk.add(128 + 32 * half);
                        let ql0_l = vld1q_u8(ql);
                        let ql0_h = vld1q_u8(ql.add(16));
                        let ql1_l = vld1q_u8(ql.add(32));
                        let ql1_h = vld1q_u8(ql.add(48));
                        let qh_l = vld1q_u8(qh);
                        let qh_h = vld1q_u8(qh.add(16));
                        let u: [int8x16_t; 8] = [
                            vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0_l, m4), vshlq_n_u8::<4>(vandq_u8(qh_l, m2)))),
                            vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0_h, m4), vshlq_n_u8::<4>(vandq_u8(qh_h, m2)))),
                            vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1_l, m4), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(qh_l), m2)))),
                            vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1_h, m4), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(qh_h), m2)))),
                            vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql0_l), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(qh_l), m2)))),
                            vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql0_h), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(qh_h), m2)))),
                            vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql1_l), vshlq_n_u8::<4>(vshrq_n_u8::<6>(qh_l)))),
                            vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql1_h), vshlq_n_u8::<4>(vshrq_n_u8::<6>(qh_h)))),
                        ];
                        for s in 0..8usize {
                            let v = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), u[s], xv[s]))
                                - 32 * *bs.add(sbase + s) as i32;
                            let sc = (*blk.add(192 + sbase + s) as i8) as f32;
                            fb[r] = (v as f32).mul_add(d[r] * sc, fb[r]);
                        }
                    }
                }
                for r in 0..4usize {
                    f[r] = fb[r].mul_add(xd, f[r]);
                }
            }
        }
        f
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::XTok;
    use std::arch::x86_64::*;

    /// 16x16 dword transpose: out[g] lane r = v[r] dword g.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn transpose16(v: &[__m512i; 16]) -> [__m512i; 16] {
        let a: [__m512i; 16] = std::array::from_fn(|i| {
            let (x, y) = (v[i & !1], v[i | 1]);
            if i % 2 == 0 { _mm512_unpacklo_epi32(x, y) } else { _mm512_unpackhi_epi32(x, y) }
        });
        let b: [__m512i; 16] = std::array::from_fn(|i| {
            let (k, m) = (i / 4, i % 4);
            let (x, y) = (a[4 * k + (m >> 1)], a[4 * k + 2 + (m >> 1)]);
            if m % 2 == 0 { _mm512_unpacklo_epi64(x, y) } else { _mm512_unpackhi_epi64(x, y) }
        });
        let mut o = [_mm512_setzero_si512(); 16];
        for m in 0..4 {
            let c0 = _mm512_shuffle_i32x4::<0x44>(b[m], b[4 + m]);
            let c1 = _mm512_shuffle_i32x4::<0xEE>(b[m], b[4 + m]);
            let c2 = _mm512_shuffle_i32x4::<0x44>(b[8 + m], b[12 + m]);
            let c3 = _mm512_shuffle_i32x4::<0xEE>(b[8 + m], b[12 + m]);
            o[m] = _mm512_shuffle_i32x4::<0x88>(c0, c2);
            o[4 + m] = _mm512_shuffle_i32x4::<0xDD>(c0, c2);
            o[8 + m] = _mm512_shuffle_i32x4::<0x88>(c1, c3);
            o[12 + m] = _mm512_shuffle_i32x4::<0xDD>(c1, c3);
        }
        o
    }

    #[cfg(test)]
    pub(super) fn transpose16_pub(v: &[[u32; 16]; 16]) -> [[u32; 16]; 16] {
        // SAFETY: test only, run after simd_ok().
        unsafe { t16(v) }
    }
    #[cfg(test)]
    #[target_feature(enable = "avx512f")]
    unsafe fn t16(v: &[[u32; 16]; 16]) -> [[u32; 16]; 16] {
        let r: [__m512i; 16] = std::array::from_fn(|i| unsafe { _mm512_loadu_si512(v[i].as_ptr() as *const _) });
        let o = transpose16(&r);
        let mut out = [[0u32; 16]; 16];
        for i in 0..16 {
            unsafe { _mm512_storeu_si512(out[i].as_mut_ptr() as *mut _, o[i]) };
        }
        out
    }

    /// 16 rows x `T` tokens of Q4_K (`FIVE`: Q5_K), one f32 lane per row; see `dot_q45k_ref`.
    /// Each row's 4-byte weight groups are transposed so that one vpdpbusd with a broadcast
    /// activation dword serves all 16 rows; the integer sub-block scales multiply the exact dots
    /// in i32, so each super-block needs one f32 step per token.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,sse4.1,f16c,fma")]
    #[allow(clippy::needless_range_loop)]
    pub(super) unsafe fn gemm16_q45k<const T: usize, const FIVE: bool>(
        rows: &[*const u8; 16],
        nb: usize,
        xs: &[XTok<'_>],
        out: &mut [[f32; 16]],
    ) {
        let bb: usize = if FIVE { 176 } else { 144 };
        let qo: usize = if FIVE { 48 } else { 16 };
        let m4 = _mm512_set1_epi8(0x0f);
        let m6 = _mm512_set1_epi32(63);
        let m2 = _mm512_set1_epi32(3);
        let b1 = _mm512_set1_epi32(0x0101_0101);
        let lo16 = _mm512_set1_epi32(0xffff);
        let offs: __m512i = {
            let o: [i32; 16] = std::array::from_fn(|r| (rows[r] as isize - rows[0] as isize) as i32);
            // SAFETY: 64 readable bytes.
            unsafe { _mm512_loadu_si512(o.as_ptr() as *const _) }
        };
        let mut f = [_mm512_setzero_ps(); T];
        // SAFETY: every read stays inside block b of one of the 16 rows (nb blocks of bb bytes
        // each) or block b of a token; prefetches never fault.
        unsafe {
            for b in 0..nb {
                let base = rows[0].add(b * bb);
                for r in 0..16 {
                    let p = rows[r].wrapping_add((b + 2) * bb);
                    _mm_prefetch::<_MM_HINT_T0>(p as *const i8);
                    _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(64) as *const i8);
                    _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(128) as *const i8);
                    if FIVE {
                        _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(175) as *const i8);
                    }
                }
                let g = |off: usize| _mm512_i32gather_epi32::<1>(offs, base.add(off) as *const i32);
                let (h0, sa, sb, sc) = (g(0), g(4), g(8), g(12));
                let d = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_and_si512(h0, lo16)));
                let dmin = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(h0)));
                // 6-bit scales and mins of sub-block j (ggml get_scale_min_k4), one lane per row
                let scale = |j: usize| -> __m512i {
                    if j < 4 {
                        _mm512_and_si512(_mm512_srl_epi32(sa, _mm_cvtsi32_si128(8 * j as i32)), m6)
                    } else {
                        let k = (j - 4) as i32;
                        let lo = _mm512_and_si512(_mm512_srl_epi32(sc, _mm_cvtsi32_si128(8 * k)), m4);
                        let hi = _mm512_and_si512(_mm512_srl_epi32(sa, _mm_cvtsi32_si128(8 * k + 6)), m2);
                        _mm512_or_si512(_mm512_and_si512(lo, _mm512_set1_epi32(15)), _mm512_slli_epi32::<4>(hi))
                    }
                };
                let minv = |j: usize| -> __m512i {
                    if j < 4 {
                        _mm512_and_si512(_mm512_srl_epi32(sb, _mm_cvtsi32_si128(8 * j as i32)), m6)
                    } else {
                        let k = (j - 4) as i32;
                        let lo = _mm512_and_si512(_mm512_srl_epi32(sc, _mm_cvtsi32_si128(8 * k + 4)), _mm512_set1_epi32(15));
                        let hi = _mm512_and_si512(_mm512_srl_epi32(sb, _mm_cvtsi32_si128(8 * k + 6)), m2);
                        _mm512_or_si512(lo, _mm512_slli_epi32::<4>(hi))
                    }
                };
                // mins term: pairs (m_2p, m_2p+1) as i16 x 2 per lane, vpdpwssd with B pairs
                let mp: [__m512i; 4] = std::array::from_fn(|p| _mm512_or_si512(minv(2 * p), _mm512_slli_epi32::<16>(minv(2 * p + 1))));
                // exact sum of sc_j * S_j per token
                let mut acc = [_mm512_setzero_si512(); T];
                let qh: [__m512i; 8] = if FIVE {
                    std::array::from_fn(|i| g(16 + 4 * i))
                } else {
                    [_mm512_setzero_si512(); 8]
                };
                for hf in 0..2 {
                    let v: [__m512i; 16] = std::array::from_fn(|r| _mm512_loadu_si512(rows[r].add(b * bb + qo + 64 * hf) as *const _));
                    let wt = transpose16(&v);
                    for cc in 0..2 {
                        for nib in 0..2 {
                            let j = 4 * hf + 2 * cc + nib;
                            let mut wv: [__m512i; 8] = std::array::from_fn(|gi| {
                                let x = wt[8 * cc + gi];
                                if nib == 0 { _mm512_and_si512(x, m4) } else { _mm512_and_si512(_mm512_srli_epi32::<4>(x), m4) }
                            });
                            if FIVE {
                                for gi in 0..8 {
                                    let hb = _mm512_and_si512(_mm512_srl_epi32(qh[gi], _mm_cvtsi32_si128(j as i32)), b1);
                                    wv[gi] = _mm512_or_si512(wv[gi], _mm512_slli_epi32::<4>(hb));
                                }
                            }
                            let scj = scale(j);
                            for t in 0..T {
                                let xp = xs[t].q.as_ptr().add(b * 256 + 32 * j) as *const i32;
                                let z = _mm512_setzero_si512();
                                let mut s0 = _mm512_dpbusd_epi32(z, wv[0], _mm512_set1_epi32(xp.read_unaligned()));
                                let mut s1 = _mm512_dpbusd_epi32(z, wv[1], _mm512_set1_epi32(xp.add(1).read_unaligned()));
                                for gi in (2..8).step_by(2) {
                                    s0 = _mm512_dpbusd_epi32(s0, wv[gi], _mm512_set1_epi32(xp.add(gi).read_unaligned()));
                                    s1 = _mm512_dpbusd_epi32(s1, wv[gi + 1], _mm512_set1_epi32(xp.add(gi + 1).read_unaligned()));
                                }
                                let sj = _mm512_add_epi32(s0, s1);
                                acc[t] = _mm512_add_epi32(acc[t], _mm512_mullo_epi32(sj, scj));
                            }
                        }
                    }
                }
                for t in 0..T {
                    let bs = xs[t].bs32.as_ptr().add(b * 8) as *const i32;
                    let mut mi = _mm512_setzero_si512();
                    for p in 0..4 {
                        mi = _mm512_dpwssd_epi32(mi, mp[p], _mm512_set1_epi32(bs.add(p).read_unaligned()));
                    }
                    let fm = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(mi), dmin, _mm512_setzero_ps());
                    let fb = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc[t]), d, fm);
                    f[t] = _mm512_fmadd_ps(fb, _mm512_set1_ps(*xs[t].d.get_unchecked(b)), f[t]);
                }
            }
            for t in 0..T {
                _mm512_storeu_ps(out[t].as_mut_ptr(), f[t]);
            }
        }
    }

    /// 16 rows x `T` tokens of Q6_K, one f32 lane per row; see `dot_q6k_ref`. The -32 code
    /// offset enters as the starting value `-32*B_s` of each sub-block's dot.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,sse4.1,f16c,fma")]
    #[allow(clippy::needless_range_loop)]
    pub(super) unsafe fn gemm16_q6k<const T: usize>(rows: &[*const u8; 16], nb: usize, xs: &[XTok<'_>], out: &mut [[f32; 16]]) {
        const BB: usize = 210;
        let m4 = _mm512_set1_epi8(0x0f);
        let m3 = _mm512_set1_epi8(0x03);
        let offs: __m512i = {
            let o: [i32; 16] = std::array::from_fn(|r| (rows[r] as isize - rows[0] as isize) as i32);
            // SAFETY: 64 readable bytes.
            unsafe { _mm512_loadu_si512(o.as_ptr() as *const _) }
        };
        let mut f = [_mm512_setzero_ps(); T];
        // SAFETY: every read stays inside block b of one of the 16 rows (nb blocks of 210 bytes)
        // or block b of a token; prefetches never fault.
        unsafe {
            for b in 0..nb {
                let base = rows[0].add(b * BB);
                for r in 0..16 {
                    let p = rows[r].wrapping_add((b + 2) * BB);
                    for c in 0..4 {
                        _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(64 * c) as *const i8);
                    }
                }
                let g = |off: usize| _mm512_i32gather_epi32::<1>(offs, base.add(off) as *const i32);
                // bytes 206..210 = scales 14, 15 and d (reads stay inside the block)
                let d = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(g(206))));
                let scw: [__m512i; 4] = std::array::from_fn(|i| g(192 + 4 * i));
                let qhv: [__m512i; 16] = std::array::from_fn(|r| _mm512_loadu_si512(rows[r].add(b * BB + 128) as *const _));
                let qh = transpose16(&qhv);
                let mut fb = [_mm512_setzero_ps(); T];
                for n in 0..2 {
                    let v: [__m512i; 16] = std::array::from_fn(|r| _mm512_loadu_si512(rows[r].add(b * BB + 64 * n) as *const _));
                    let wt = transpose16(&v);
                    for k in 0..4 {
                        for sub in 0..2 {
                            let s = 8 * n + 2 * k + sub;
                            let wv: [__m512i; 4] = std::array::from_fn(|i| {
                                let gi = 4 * sub + i;
                                let ql = wt[8 * (k & 1) + gi];
                                let lo = if k < 2 { _mm512_and_si512(ql, m4) } else { _mm512_and_si512(_mm512_srli_epi32::<4>(ql), m4) };
                                let hb = _mm512_and_si512(_mm512_srl_epi32(qh[8 * n + gi], _mm_cvtsi32_si128(2 * k as i32)), m3);
                                _mm512_or_si512(lo, _mm512_slli_epi32::<4>(hb))
                            });
                            // sign-extended scale s of every row
                            let sc = _mm512_srai_epi32::<24>(_mm512_sll_epi32(scw[s / 4], _mm_cvtsi32_si128(24 - 8 * (s % 4) as i32)));
                            let dsc = _mm512_mul_ps(d, _mm512_cvtepi32_ps(sc));
                            for t in 0..T {
                                let xp = xs[t].q.as_ptr().add(b * 256 + 16 * s) as *const i32;
                                let z = _mm512_set1_epi32(-32 * *xs[t].bs16.get_unchecked(b * 16 + s) as i32);
                                let s0 = _mm512_dpbusd_epi32(z, wv[0], _mm512_set1_epi32(xp.read_unaligned()));
                                let s1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), wv[1], _mm512_set1_epi32(xp.add(1).read_unaligned()));
                                let s0 = _mm512_dpbusd_epi32(s0, wv[2], _mm512_set1_epi32(xp.add(2).read_unaligned()));
                                let s1 = _mm512_dpbusd_epi32(s1, wv[3], _mm512_set1_epi32(xp.add(3).read_unaligned()));
                                fb[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(s0, s1)), dsc, fb[t]);
                            }
                        }
                    }
                }
                for t in 0..T {
                    f[t] = _mm512_fmadd_ps(fb[t], _mm512_set1_ps(*xs[t].d.get_unchecked(b)), f[t]);
                }
            }
            for t in 0..T {
                _mm512_storeu_ps(out[t].as_mut_ptr(), f[t]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cautreo_tensor::kquant::{dequant_q4k_block, dequant_q5k_block, dequant_q6k_block};
    use cautreo_tensor::f32_to_f16;

    fn rng(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    fn random_rows(dt: DType, rows: usize, cols: usize, seed: &mut u64) -> Vec<u8> {
        let bb = dt.block_bytes();
        let mut v = vec![0u8; dt.bytes_for(cols).unwrap() * rows];
        for blk in v.chunks_exact_mut(bb) {
            for c in blk.iter_mut() {
                *c = rng(seed) as u8;
            }
            let d = f32_to_f16(0.001 + (rng(seed) % 1000) as f32 * 1e-5).to_le_bytes();
            let dm = f32_to_f16((rng(seed) % 1000) as f32 * 1e-5).to_le_bytes();
            if dt != DType::Q6K {
                blk[0..2].copy_from_slice(&d);
                blk[2..4].copy_from_slice(&dm);
            } else {
                blk[208..210].copy_from_slice(&d);
            }
        }
        v
    }

    fn xvec(n: usize, seed: &mut u64) -> Vec<f32> {
        (0..n).map(|_| ((rng(seed) >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 3.0).collect()
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn transpose16_is_a_transpose() {
        if !simd_ok() {
            return;
        }
        let v: [[u32; 16]; 16] = std::array::from_fn(|r| std::array::from_fn(|g| (r * 100 + g) as u32));
        let o = x86::transpose16_pub(&v);
        for g in 0..16 {
            for r in 0..16 {
                assert_eq!(o[g][r], v[r][g], "g{g} r{r}");
            }
        }
    }

    #[test]
    fn simd_bit_identical_to_ref_and_close_to_f32() {
        let mut seed = 0x1234_5678_9abc_def1u64;
        for dt in [DType::Q4K, DType::Q5K, DType::Q6K] {
            for &(rows, cols) in &[(1usize, 256usize), (7, 512), (13, 2560), (4, 9728), (37, 512)] {
                let wb = random_rows(dt, rows, cols, &mut seed);
                let w = WeightView::new(dt, rows, cols, &wb).unwrap();
                let x = xvec(cols, &mut seed);
                let mut yr = vec![0f32; rows];
                let mut ys = vec![0f32; rows];
                matvec(&w, &x, &mut yr, true);
                matvec(&w, &x, &mut ys, false);
                assert_eq!(yr.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), ys.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{dt:?} {rows}x{cols}");
                // against f32 dequant
                let mut row = vec![0f32; cols];
                for r in 0..rows {
                    for (blk, o) in w.row(r).chunks_exact(dt.block_bytes()).zip(row.chunks_exact_mut(256)) {
                        match dt {
                            DType::Q4K => dequant_q4k_block(blk, o),
                            DType::Q5K => dequant_q5k_block(blk, o),
                            _ => dequant_q6k_block(blk, o),
                        }
                    }
                    let f: f64 = row.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
                    let scale: f64 = row.iter().zip(&x).map(|(a, b)| (*a as f64 * *b as f64).abs()).sum();
                    assert!(((yr[r] as f64) - f).abs() <= 0.02 * scale + 1e-6, "{dt:?} r{r}: {} vs {f} (scale {scale})", yr[r]);
                }
                // matmul == matvec per token (n = 19 runs the 8-, 4- and 1-token tiles)
                let n = 19;
                let xs = xvec(cols * n, &mut seed);
                let mut ym = vec![0f32; n * rows];
                // SAFETY: ym holds n*rows, ld = rows.
                unsafe { matmul(&w, &xs, n, ym.as_mut_ptr(), rows, false) };
                for t in 0..n {
                    let mut y1 = vec![0f32; rows];
                    matvec(&w, &xs[t * cols..(t + 1) * cols], &mut y1, true);
                    assert_eq!(&ym[t * rows..(t + 1) * rows], &y1[..]);
                }
            }
        }
    }

    #[test]
    fn amx_tiles_bit_identical_to_ref() {
        #[cfg(target_arch = "x86_64")]
        if !crate::amx::amx_ok() {
            eprintln!("no AMX on this CPU: tile path not exercised");
        }
        let mut seed = 0x0bad_cafe_1234_5679u64;
        for dt in [DType::Q4K, DType::Q6K] {
            for &(rows, cols, n) in &[(16usize, 256usize, 16usize), (37, 512, 33), (48, 2560, 64), (32, 768, 17), (16, 256, 5)] {
                let wb = random_rows(dt, rows, cols, &mut seed);
                let w = WeightView::new(dt, rows, cols, &wb).unwrap();
                let xs = xvec(cols * n, &mut seed);
                let (mut ya, mut yr) = (vec![0f32; n * rows], vec![0f32; n * rows]);
                // SAFETY: n*rows outputs, ld = rows.
                unsafe {
                    matmul(&w, &xs, n, ya.as_mut_ptr(), rows, false);
                    matmul(&w, &xs, n, yr.as_mut_ptr(), rows, true);
                }
                assert_eq!(ya.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), yr.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{dt:?} {rows}x{cols} n{n}");
            }
        }
    }
}
