//! Grouped-query attention with rotary embedding, on top of the `Backend` trait.
//! KV layout per layer: `[position][kv_head][head_dim]`, f32.
use crate::config::RopeStyle;
use cautreo_kernels::Backend;
use std::sync::Arc;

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

/// 1-bit KV plane for the positions older than the f16 window (`CAUTREO_KV1`).
///
/// Per position: `ceil(nch/8)` sign bytes and `nch/group` f16 scales. Channel `c` of position
/// `t` is `+d` when bit `c & 7` of byte `c >> 3` is set, else `-d`, with `d` the f16 scale of
/// its group. `group = 128` is the `DType::Q1_0` block layout (4 blocks per 512-channel row:
/// 64 B signs + 8 B scales = 72 B per row); `group = 1` is per-channel (64 B + 1024 B).
/// The scale is `mean |x|` of its group, the L2-optimal value for a fixed sign pattern.
#[derive(Clone, Default, Debug)]
pub struct Kv1 {
    bits: Vec<u8>,
    scales: Vec<u16>,
    nch: usize,
    group: usize,
}

impl Kv1 {
    pub fn new(nch: usize, group: usize) -> Self {
        let group = group.max(1).min(nch.max(1));
        Kv1 { bits: Vec::new(), scales: Vec::new(), nch, group }
    }
    pub fn group(&self) -> usize {
        self.group
    }
    pub fn nch(&self) -> usize {
        self.nch
    }
    pub fn nb(&self) -> usize {
        (self.nch + 7) / 8
    }
    pub fn ns(&self) -> usize {
        if self.group == 0 { 0 } else { (self.nch + self.group - 1) / self.group }
    }
    /// Positions stored.
    pub fn n(&self) -> usize {
        if self.nb() == 0 { 0 } else { self.bits.len() / self.nb() }
    }
    /// SIMD `q . dequant(row t, channels ch0..ch0+q.len())`; `None` if the shape is unsupported.
    pub fn simd_dot(&self, t: usize, ch0: usize, q: &[f32]) -> Option<f32> {
        let (nb, ns) = (self.nb(), self.ns());
        crate::kv1k::dot(
            &self.bits[t * nb..(t + 1) * nb],
            &self.scales[t * ns..(t + 1) * ns],
            ch0,
            self.group,
            q,
        )
    }
    /// SIMD `out += w * dequant(row t, channels ch0..ch0+out.len())`.
    pub fn simd_axpy(&self, t: usize, ch0: usize, w: f32, out: &mut [f32]) -> bool {
        let (nb, ns) = (self.nb(), self.ns());
        crate::kv1k::axpy(
            out,
            w,
            &self.bits[t * nb..(t + 1) * nb],
            &self.scales[t * ns..(t + 1) * ns],
            ch0,
            self.group,
        )
    }
    /// SIMD `out[h*hd..] += w[h] * dequant(row t, ch0..ch0+hd)` for all `h`; dequant once per
    /// 8-channel block for every head.
    pub fn simd_axpy_multi(
        &self,
        t: usize,
        ch0: usize,
        w: &[f32],
        hd: usize,
        out: &mut [f32],
    ) -> bool {
        let (nb, ns) = (self.nb(), self.ns());
        crate::kv1k::axpy_multi(
            out,
            w,
            hd,
            &self.bits[t * nb..(t + 1) * nb],
            &self.scales[t * ns..(t + 1) * ns],
            ch0,
            self.group,
        )
    }
    /// SIMD dequant of channels `ch0..ch0+out.len()` of row `t`.
    pub fn simd_dequant(&self, t: usize, ch0: usize, out: &mut [f32]) -> bool {
        let (nb, ns) = (self.nb(), self.ns());
        crate::kv1k::dequant_f32(
            &self.bits[t * nb..(t + 1) * nb],
            &self.scales[t * ns..(t + 1) * ns],
            ch0,
            self.group,
            out,
        )
    }
    /// SIMD dequant of the whole row `t` straight to f16 bits.
    pub fn simd_dequant_f16(&self, t: usize, out: &mut [u16]) -> bool {
        let (nb, ns) = (self.nb(), self.ns());
        crate::kv1k::dequant_f16(
            &self.bits[t * nb..(t + 1) * nb],
            &self.scales[t * ns..(t + 1) * ns],
            0,
            self.group,
            out,
        )
    }
    pub fn bytes(&self) -> usize {
        self.bits.len() + self.scales.len() * 2
    }
    pub fn is_empty(&self) -> bool {
        self.bits.is_empty()
    }
    /// Raw plane storage (little-endian sign bytes and f16 scale words) for the state file.
    pub fn raw_parts(&self) -> (&[u8], &[u16]) {
        (&self.bits, &self.scales)
    }
    /// Rebuilds a plane from raw storage (`bits` = `n * nb` bytes, `scales` = `n * ns` words).
    pub fn from_raw_parts(nch: usize, group: usize, bits: Vec<u8>, scales: Vec<u16>) -> Self {
        Kv1 { bits, scales, nch, group }
    }
    /// Compresses one row (f32, `nch` values) and appends it as the next position.
    pub fn push(&mut self, src: &[f32]) {
        debug_assert_eq!(src.len(), self.nch);
        let (nb, ns, g) = (self.nb(), self.ns(), self.group);
        let at = self.bits.len();
        self.bits.resize(at + nb, 0);
        self.scales.resize(self.scales.len() + ns, 0);
        let bits = &mut self.bits[at..at + nb];
        for (gi, sc) in self.scales[at / nb * ns..at / nb * ns + ns].iter_mut().enumerate() {
            let grp = &src[gi * g..(gi + 1) * g];
            let d: f32 = grp.iter().map(|x| x.abs()).sum::<f32>() / g as f32;
            *sc = cautreo_tensor::f32_to_f16(d);
            for (j, x) in grp.iter().enumerate() {
                if *x >= 0.0 {
                    let c = gi * g + j;
                    bits[c >> 3] |= 1 << (c & 7);
                }
            }
        }
    }
    /// Drops every position `>= n`.
    pub fn truncate(&mut self, n: usize) {
        let (nb, ns) = (self.nb(), self.ns());
        self.bits.truncate(n * nb);
        self.scales.truncate(n * ns);
    }
    pub fn clear(&mut self) {
        self.bits.clear();
        self.scales.clear();
    }
    /// Dequantises channels `ch0..ch0 + out.len()` of position `t` into `out`.
    pub fn dequant_into(&self, t: usize, ch0: usize, out: &mut [f32]) {
        let (nb, ns, g) = (self.nb(), self.ns(), self.group);
        debug_assert!(ch0 + out.len() <= self.nch);
        let bits = &self.bits[t * nb..(t + 1) * nb];
        let sc = &self.scales[t * ns..(t + 1) * ns];
        let mut i = 0usize;
        while i < out.len() {
            let ch = ch0 + i;
            let gi = ch / g;
            let gend = ((gi + 1) * g).min(ch0 + out.len());
            let d = cautreo_tensor::f16_to_f32(sc[gi]);
            for c in ch..gend {
                out[c - ch0] = if (bits[c >> 3] >> (c & 7)) & 1 != 0 { d } else { -d };
            }
            i = gend - ch0;
        }
    }
    /// Dequantises the whole row of position `t`.
    pub fn dequant_all(&self, t: usize, out: &mut [f32]) {
        self.dequant_into(t, 0, out);
    }
}

/// Fixed per-head orthogonal rotation applied to K and V rows before they enter the 1-bit plane
/// (`CAUTREO_KV1_ROT`): `R = H·D`, a normalised Sylvester Hadamard matrix of the head width
/// times a fixed ±1 sign diagonal (`Rᵀ = D·H`). `R` is orthogonal, so rotating both the query
/// and the key leaves every score unchanged — `(Rq)·(Rk) = q·k` — and rotating V only moves the
/// weighted sum to the rotated basis (undone by `Rᵀ` on the attention output). What changes is
/// the per-channel magnitude profile: each rotated channel is a ± sum of all `hd` channels, so
/// the RMS-norm outliers of K spread evenly and one scale per group of channels is enough.
///
/// The rotation is per head (block-diagonal over the KV heads), which is what GQA allows: each
/// query head only ever dots with its own KV head, so a rotation that mixed the KV heads would
/// need the query lifted to the full `kv_dim` with zeros and would double the dot cost.
#[derive(Clone, Debug)]
pub struct Rot {
    hd: usize,
    sign: Vec<f32>,
}

impl Rot {
    /// `hd` must be a power of two >= 2; the sign pattern is deterministic (fixed seed).
    pub fn new(hd: usize) -> Option<Self> {
        if hd < 2 || hd & (hd - 1) != 0 {
            return None;
        }
        let mut s = 0x9E37_79B9_7F4A_7C15u64 ^ (hd as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
        let sign = (0..hd)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                if s & 1 == 0 { 1.0 } else { -1.0 }
            })
            .collect();
        Some(Rot { hd, sign })
    }
    pub fn hd(&self) -> usize {
        self.hd
    }
    /// Bytes of the sign table (the Hadamard factor itself is implicit).
    pub fn bytes(&self) -> usize {
        self.sign.len() * 4
    }
    /// The ±1 sign diagonal of `R` (the Hadamard factor is implicit in `hd`).
    pub fn sign_pattern(&self) -> &[f32] {
        &self.sign
    }
    /// Rebuilds a rotation from an explicit ±1 sign table of length `hd` (state-file load).
    pub fn from_sign(sign: Vec<f32>) -> Option<Self> {
        let hd = sign.len();
        if hd < 2 || hd & (hd - 1) != 0 {
            return None;
        }
        Some(Rot { hd, sign })
    }
    /// In-place `H x / sqrt(n)` (Sylvester, `log2 n` butterfly passes).
    fn fwht(x: &mut [f32]) {
        let n = x.len();
        let mut h = 1;
        while h < n {
            let mut i = 0;
            while i < n {
                for j in i..i + h {
                    let (a, b) = (x[j], x[j + h]);
                    x[j] = a + b;
                    x[j + h] = a - b;
                }
                i += 2 * h;
            }
            h *= 2;
        }
        let k = 1.0 / (n as f32).sqrt();
        for v in x.iter_mut() {
            *v *= k;
        }
    }
    /// `y = R x` for one head slice (`x.len() == hd`).
    pub fn apply(&self, x: &mut [f32]) {
        debug_assert_eq!(x.len(), self.hd);
        for (v, s) in x.iter_mut().zip(&self.sign) {
            *v *= *s;
        }
        Self::fwht(x);
    }
    /// `x = Rᵀ y` for one head slice.
    pub fn apply_inv(&self, x: &mut [f32]) {
        debug_assert_eq!(x.len(), self.hd);
        Self::fwht(x);
        for (v, s) in x.iter_mut().zip(&self.sign) {
            *v *= *s;
        }
    }
    /// Applies `R` to every `hd`-sized head of `x`.
    pub fn apply_heads(&self, x: &mut [f32]) {
        for h in x.chunks_exact_mut(self.hd) {
            self.apply(h);
        }
    }
    /// Applies `Rᵀ` to every `hd`-sized head of `x`.
    pub fn apply_inv_heads(&self, x: &mut [f32]) {
        for h in x.chunks_exact_mut(self.hd) {
            self.apply_inv(h);
        }
    }
}

/// Optional K-row dump for the outlier histogram (`CAUTREO_KV1_DUMP=<path>`): every plane row is
/// written as the raw f16-widened row followed by the rotated row (`2 * nch` f32 values).
mod kvdump {
    use super::Rot;
    use std::io::Write;
    use std::sync::{Mutex, OnceLock};

    static SINK: OnceLock<Mutex<Option<(std::fs::File, usize)>>> = OnceLock::new();

    fn sink(nch: usize) -> &'static Mutex<Option<(std::fs::File, usize)>> {
        SINK.get_or_init(|| {
            let f = match std::env::var("CAUTREO_KV1_DUMP") {
                Ok(p) if !p.is_empty() => std::fs::File::create(&p).ok(),
                _ => None,
            };
            if let Some(f) = f {
                let mut f = f;
                let _ = f.write_all(&(nch as u32).to_le_bytes());
                return Mutex::new(Some((f, nch)));
            }
            Mutex::new(None)
        })
    }

    pub fn row(raw: &[f32], rot: Option<&Rot>) {
        if std::env::var_os("CAUTREO_KV1_DUMP").is_none() {
            return;
        }
        let m = sink(raw.len());
        let Ok(mut g) = m.lock() else { return };
        let Some((f, nch)) = g.as_mut() else { return };
        if *nch != raw.len() {
            return;
        }
        let mut bytes = Vec::with_capacity(raw.len() * 8);
        for x in raw {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        let mut r = raw.to_vec();
        if let Some(ro) = rot {
            ro.apply_heads(&mut r);
        }
        for x in &r {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        let _ = f.write_all(&bytes);
    }
}

/// Split KV cache for the 1-bit mode: the newest `w` positions stay IEEE f16 (`kf`/`vf`, layout
/// `[pos][kv_head][head_dim]`), every older position is stored in the 1-bit planes `k1`/`v1`
/// (positions `0..n1`). `push` appends f16 and, when the window is over `w`, compresses its
/// oldest row into the plane, so the two regions are always contiguous and in position order.
/// With `rot` set, the rows entering the planes are rotated first (see [`Rot`]); the f16 window
/// stays unrotated so the window path is unchanged.
#[derive(Clone, Default, Debug)]
pub struct KvWin {
    pub kf: Vec<u16>,
    pub vf: Vec<u16>,
    pub k1: Kv1,
    pub v1: Kv1,
    /// f16 window length in positions (0 = no 1-bit plane at all)
    pub w: usize,
    /// per-head rotation applied to the plane rows (`CAUTREO_KV1_ROT`)
    pub rot: Option<Arc<Rot>>,
    /// dump the plane K rows for the outlier histogram (`CAUTREO_KV1_DUMP`)
    pub dump: bool,
}

impl KvWin {
    /// `kg`/`vg` are the scale group sizes of the K and V planes (1 = per-channel).
    pub fn new(nch: usize, w: usize, kg: usize, vg: usize) -> Self {
        KvWin {
            kf: Vec::new(),
            vf: Vec::new(),
            k1: Kv1::new(nch, kg),
            v1: Kv1::new(nch, vg),
            w,
            rot: None,
            dump: false,
        }
    }
    /// Turns the per-head rotation on (`CAUTREO_KV1_ROT`): `hd` must be a power of two.
    pub fn with_rot(mut self, hd: usize, on: bool) -> Self {
        if on {
            self.rot = Rot::new(hd).map(Arc::new);
        }
        self
    }
    pub fn nch(&self) -> usize {
        self.k1.nch()
    }
    pub fn n1(&self) -> usize {
        self.k1.n()
    }
    pub fn nf(&self) -> usize {
        let nch = self.nch();
        if nch == 0 { 0 } else { self.kf.len() / nch }
    }
    /// Total cached positions (compressed plane + f16 window).
    pub fn len(&self) -> usize {
        self.n1() + self.nf()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn bytes(&self) -> usize {
        self.kf.len() * 2 + self.vf.len() * 2 + self.k1.bytes() + self.v1.bytes()
    }
    /// Appends one position (K row, V row) and compresses the oldest window row if needed.
    pub fn push(&mut self, k: &[f32], v: &[f32]) {
        kv_push(&mut self.kf, k);
        kv_push(&mut self.vf, v);
        let nch = self.nch();
        if nch == 0 || self.nf() <= self.w {
            return;
        }
        // The f16 rows are exact f32 after widening (f16 -> f32 is lossless), so the 1-bit plane
        // quantises the very values the baseline cache holds.
        let mut row = vec![0f32; nch];
        for i in 0..nch {
            row[i] = cautreo_tensor::f16_to_f32(self.kf[i]);
        }
        if self.dump {
            kvdump::row(&row, self.rot.as_deref());
        }
        if let Some(r) = &self.rot {
            r.apply_heads(&mut row);
        }
        self.k1.push(&row);
        for i in 0..nch {
            row[i] = cautreo_tensor::f16_to_f32(self.vf[i]);
        }
        if let Some(r) = &self.rot {
            r.apply_heads(&mut row);
        }
        self.v1.push(&row);
        self.kf.drain(..nch);
        self.vf.drain(..nch);
    }
    /// Drops positions `>= n`. Rolling back into the compressed plane cannot restore the f16
    /// rows (they are gone), so it is refused; rollback within the window is exact.
    pub fn truncate(&mut self, n: usize) -> Result<(), String> {
        let total = self.len();
        if n > total {
            return Err(format!("kv1 truncate: {n} > {total}"));
        }
        if n < self.n1() {
            return Err(format!(
                "kv1: rollback to position {n} enters the 1-bit plane ({} positions are compressed; window is {})",
                self.n1(),
                self.nf()
            ));
        }
        let nch = self.nch();
        let keep = n - self.n1();
        self.kf.truncate(keep * nch);
        self.vf.truncate(keep * nch);
        Ok(())
    }
    pub fn clear(&mut self) {
        self.kf.clear();
        self.vf.clear();
        self.k1.clear();
        self.v1.clear();
    }
    /// Attention over the plane then the window (same math as [`attend`] on the window rows).
    #[allow(clippy::too_many_arguments)]
    pub fn attend(&self, be: &dyn Backend, s: &AttnShape, q: &[f32], out: &mut [f32], th: usize) {
        if self.k1.is_empty() {
            attend_par(be, s, q, &self.kf, &self.vf, self.nf(), out, th);
            return;
        }
        let k1 = &self.k1;
        let v1 = &self.v1;
        attend_kv1_rot(be, s, q, k1, v1, &self.kf, &self.vf, out, th, self.rot.as_deref());
    }
    /// Gathers the rows of the given absolute positions into f16 buffers (`cells` sorted).
    /// With `rot` on, the plane rows are un-rotated back to the f16 window's basis.
    pub fn gather(&self, cells: &[usize], kb: &mut Vec<u16>, vb: &mut Vec<u16>) {
        let nch = self.nch();
        let n1 = self.n1();
        let mut row = vec![0f32; nch];
        for &c in cells {
            if c < n1 {
                // SIMD: the plane already holds `±` an f16 scale, so the f16 bits are the scale
                // with its sign bit flipped (bit-exact with dequant + `f32_to_f16`). Only valid
                // while the plane stays in the f16 window's basis: with the per-head rotation on
                // the row must be un-rotated in f32 first, so the SIMD f16 path is skipped.
                if self.rot.is_none() {
                    let at = kb.len();
                    kb.resize(at + nch, 0);
                    if self.k1.simd_dequant_f16(c, &mut kb[at..]) {
                        let at = vb.len();
                        vb.resize(at + nch, 0);
                        if self.v1.simd_dequant_f16(c, &mut vb[at..]) {
                            continue;
                        }
                        vb.truncate(at);
                        self.v1.dequant_all(c, &mut row);
                        for x in &row {
                            vb.push(cautreo_tensor::f32_to_f16(*x));
                        }
                        continue;
                    }
                    kb.truncate(at);
                }
                self.k1.dequant_all(c, &mut row);
                if let Some(r) = &self.rot {
                    r.apply_inv_heads(&mut row);
                }
                for x in &row {
                    kb.push(cautreo_tensor::f32_to_f16(*x));
                }
                self.v1.dequant_all(c, &mut row);
                if let Some(r) = &self.rot {
                    r.apply_inv_heads(&mut row);
                }
                for x in &row {
                    vb.push(cautreo_tensor::f32_to_f16(*x));
                }
            } else {
                let t = c - n1;
                kb.extend_from_slice(&self.kf[t * nch..(t + 1) * nch]);
                vb.extend_from_slice(&self.vf[t * nch..(t + 1) * nch]);
            }
        }
    }
    /// Gathers the rows of the given absolute positions **in the rotated basis** (`rot` on).
    /// The plane rows already live in that basis, so they are decoded straight to f16 bits with
    /// the SIMD kernel (`±` an f16 scale — no un-rotation, no f32 round trip); the f16 window
    /// rows are in the original basis, so they are widened, rotated per head (`R`) and rounded
    /// to f16. The caller rotates the query (`R q`, per head) and the attention output
    /// (`Rᵀ out`) once per layer — same arithmetic as [`attend_kv1_rot`], but over a cell subset.
    /// With `rot` off this is exactly [`KvWin::gather`].
    pub fn gather_rot(&self, cells: &[usize], kb: &mut Vec<u16>, vb: &mut Vec<u16>) {
        let Some(rot) = self.rot.as_deref() else {
            return self.gather(cells, kb, vb);
        };
        let nch = self.nch();
        let n1 = self.n1();
        let mut row = vec![0f32; nch];
        for &c in cells {
            if c < n1 {
                let at = kb.len();
                kb.resize(at + nch, 0);
                if !self.k1.simd_dequant_f16(c, &mut kb[at..]) {
                    self.k1.dequant_all(c, &mut row);
                    fk::to_f16(&mut kb[at..], &row);
                }
                let at = vb.len();
                vb.resize(at + nch, 0);
                if !self.v1.simd_dequant_f16(c, &mut vb[at..]) {
                    self.v1.dequant_all(c, &mut row);
                    fk::to_f16(&mut vb[at..], &row);
                }
            } else {
                let t = c - n1;
                for (i, h) in self.kf[t * nch..(t + 1) * nch].iter().enumerate() {
                    row[i] = cautreo_tensor::f16_to_f32(*h);
                }
                rot.apply_heads(&mut row);
                let at = kb.len();
                kb.resize(at + nch, 0);
                fk::to_f16(&mut kb[at..], &row);
                for (i, h) in self.vf[t * nch..(t + 1) * nch].iter().enumerate() {
                    row[i] = cautreo_tensor::f16_to_f32(*h);
                }
                rot.apply_heads(&mut row);
                let at = vb.len();
                vb.resize(at + nch, 0);
                fk::to_f16(&mut vb[at..], &row);
            }
        }
    }
}

/// Causal attention for one query token over a 1-bit plane (`k1`/`v1`, the older positions) and
/// then the f16 window (`kf`/`vf`). Same per-head arithmetic as [`attend`] for the window rows;
/// the plane rows are dequantised on the fly. `out` has `q_dim` entries.
#[allow(clippy::too_many_arguments)]
pub fn attend_kv1(
    be: &dyn Backend,
    s: &AttnShape,
    q: &[f32],
    k1: &Kv1,
    v1: &Kv1,
    kf: &[u16],
    vf: &[u16],
    out: &mut [f32],
    th: usize,
) {
    let th = th.min(s.n_kv_heads);
    let n_ctx = k1.n() + kf.len() / s.kv_dim().max(1);
    if th <= 1 || n_ctx * s.n_heads < 4096 {
        let mut scores = vec![0f32; (s.n_heads / s.n_kv_heads) * n_ctx];
        for (kvh, og) in out[..s.n_heads * s.head_dim].chunks_exact_mut((s.n_heads / s.n_kv_heads) * s.head_dim).enumerate() {
            attend_group_split(be, s, kvh, q, k1, v1, kf, vf, og, &mut scores);
        }
        return;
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
        let mut row = vec![0f32; s.head_dim];
        for kvh in (ci..s.n_kv_heads).step_by(th) {
            // SAFETY: see OutPtr.
            let og = unsafe { std::slice::from_raw_parts_mut(op.0.add(kvh * gd), gd) };
            attend_group_split_row(be, s, kvh, q, k1, v1, kf, vf, og, &mut scores, &mut row);
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn attend_group_split(
    be: &dyn Backend,
    s: &AttnShape,
    kvh: usize,
    q: &[f32],
    k1: &Kv1,
    v1: &Kv1,
    kf: &[u16],
    vf: &[u16],
    out: &mut [f32],
    scores: &mut [f32],
) {
    let mut row = vec![0f32; s.head_dim];
    attend_group_split_row(be, s, kvh, q, k1, v1, kf, vf, out, scores, &mut row);
}

#[allow(clippy::too_many_arguments)]
fn attend_group_split_row(
    be: &dyn Backend,
    s: &AttnShape,
    kvh: usize,
    q: &[f32],
    k1: &Kv1,
    v1: &Kv1,
    kf: &[u16],
    vf: &[u16],
    out: &mut [f32],
    scores: &mut [f32],
    row: &mut [f32],
) {
    let (hd, kvd) = (s.head_dim, s.kv_dim());
    let g = s.n_heads / s.n_kv_heads;
    let scale = s.score_scale() as f32;
    let off = kvh * hd;
    let qg = &q[kvh * g * hd..(kvh + 1) * g * hd];
    let n1 = k1.n();
    let nf = kf.len() / kvd;
    let n_ctx = n1 + nf;
    // K plane: SIMD dequant of the head slice once, then the usual per-head `fk::dot`
    // (bit-identical: same values, same dot routine). With `CAUTREO_KV1_FUSED=1` the dequant
    // is fused into the dot per query head instead (also bit-identical). The scalar
    // dequantise is the fallback for shapes the kernels do not handle.
    plane_scores(k1, qg, off, hd, g, n_ctx, scale, scores, row);
    for t in 0..nf {
        let kr = &kf[t * kvd + off..t * kvd + off + hd];
        for j in 0..g {
            scores[j * n_ctx + n1 + t] = fk::dot_h(&qg[j * hd..(j + 1) * hd], kr) * scale;
        }
    }
    for j in 0..g {
        be.softmax(&mut scores[j * n_ctx..(j + 1) * n_ctx]);
    }
    out.iter_mut().for_each(|o| *o = 0.0);
    if n1 > 0 {
        // One dequant per 8-channel block for all `g` query heads (bit-identical to one
        // dequantise-then-`axpy` per head).
        let mut wbuf = vec![0f32; g];
        let mut simd = true;
        for t in 0..n1 {
            for (j, w) in wbuf.iter_mut().enumerate() {
                *w = scores[j * n_ctx + t];
            }
            if simd && v1.simd_axpy_multi(t, off, &wbuf, hd, out) {
                continue;
            }
            simd = false;
            v1.dequant_into(t, off, row);
            for (j, oh) in out.chunks_exact_mut(hd).enumerate() {
                fk::axpy(oh, wbuf[j], row);
            }
        }
    }
    for t in 0..nf {
        let vr = &vf[t * kvd + off..t * kvd + off + hd];
        for (j, oh) in out.chunks_exact_mut(hd).enumerate() {
            fk::axpy_h(oh, scores[j * n_ctx + n1 + t], vr);
        }
    }
}

/// Plane K scores for one KV head group: `scores[j * n_ctx + t] = (q_j · K_t) * scale` for
/// `t < k1.n()`, using the AVX2/F16C plane kernels when available and falling back to the
/// scalar `dequant_into` + `fk::dot` loop otherwise. Shared by [`attend_kv1`] and
/// [`attend_kv1_rot`] so both take the same SIMD path.
#[allow(clippy::too_many_arguments)]
fn plane_scores(
    k1: &Kv1,
    qg: &[f32],
    off: usize,
    hd: usize,
    g: usize,
    n_ctx: usize,
    scale: f32,
    scores: &mut [f32],
    row: &mut [f32],
) {
    let n1 = k1.n();
    let mut simd_k = true;
    let fused = crate::kv1k::fused_dot();
    for t in 0..n1 {
        if fused && simd_k {
            let mut ok = true;
            for j in 0..g {
                match k1.simd_dot(t, off + j * hd, &qg[j * hd..(j + 1) * hd]) {
                    Some(v) => scores[j * n_ctx + t] = v * scale,
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                continue;
            }
            simd_k = false;
        }
        if simd_k && !k1.simd_dequant(t, off, row) {
            simd_k = false;
        }
        if !simd_k {
            k1.dequant_into(t, off, row);
        }
        for j in 0..g {
            scores[j * n_ctx + t] = fk::dot(&qg[j * hd..(j + 1) * hd], row) * scale;
        }
    }
}

/// [`attend_kv1`] with the per-head rotation of the plane rows (`CAUTREO_KV1_ROT`): the query is
/// rotated per head for the plane scores only (the f16 window stays in the original basis), and
/// the plane's rotated V sum is un-rotated (`Rᵀ`) before it is added to the window sum.
/// With `rot = None` this is exactly [`attend_kv1`].
#[allow(clippy::too_many_arguments)]
pub fn attend_kv1_rot(
    be: &dyn Backend,
    s: &AttnShape,
    q: &[f32],
    k1: &Kv1,
    v1: &Kv1,
    kf: &[u16],
    vf: &[u16],
    out: &mut [f32],
    th: usize,
    rot: Option<&Rot>,
) {
    let Some(rot) = rot else {
        return attend_kv1(be, s, q, k1, v1, kf, vf, out, th);
    };
    let th = th.min(s.n_kv_heads);
    let n_ctx = k1.n() + kf.len() / s.kv_dim().max(1);
    if th <= 1 || n_ctx * s.n_heads < 4096 {
        let mut scores = vec![0f32; (s.n_heads / s.n_kv_heads) * n_ctx];
        for (kvh, og) in out[..s.n_heads * s.head_dim].chunks_exact_mut((s.n_heads / s.n_kv_heads) * s.head_dim).enumerate() {
            attend_group_rot(be, s, kvh, q, k1, v1, kf, vf, og, &mut scores, rot);
        }
        return;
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
        let mut row = vec![0f32; s.head_dim];
        for kvh in (ci..s.n_kv_heads).step_by(th) {
            // SAFETY: see OutPtr.
            let og = unsafe { std::slice::from_raw_parts_mut(op.0.add(kvh * gd), gd) };
            attend_group_rot_row(be, s, kvh, q, k1, v1, kf, vf, og, &mut scores, &mut row, rot);
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn attend_group_rot(
    be: &dyn Backend,
    s: &AttnShape,
    kvh: usize,
    q: &[f32],
    k1: &Kv1,
    v1: &Kv1,
    kf: &[u16],
    vf: &[u16],
    out: &mut [f32],
    scores: &mut [f32],
    rot: &Rot,
) {
    let mut row = vec![0f32; s.head_dim];
    attend_group_rot_row(be, s, kvh, q, k1, v1, kf, vf, out, scores, &mut row, rot);
}

#[allow(clippy::too_many_arguments)]
fn attend_group_rot_row(
    be: &dyn Backend,
    s: &AttnShape,
    kvh: usize,
    q: &[f32],
    k1: &Kv1,
    v1: &Kv1,
    kf: &[u16],
    vf: &[u16],
    out: &mut [f32],
    scores: &mut [f32],
    row: &mut [f32],
    rot: &Rot,
) {
    let (hd, kvd) = (s.head_dim, s.kv_dim());
    let g = s.n_heads / s.n_kv_heads;
    let scale = s.score_scale() as f32;
    let off = kvh * hd;
    let qg = &q[kvh * g * hd..(kvh + 1) * g * hd];
    let n1 = k1.n();
    let nf = kf.len() / kvd;
    let n_ctx = n1 + nf;
    // The plane rows live in the rotated basis: rotate the query the same way.
    let mut qr = qg.to_vec();
    rot.apply_heads(&mut qr);
    // K plane is in the rotated basis: same SIMD plane path as `attend_kv1`, with `Rq`.
    plane_scores(k1, &qr, off, hd, g, n_ctx, scale, scores, row);
    for t in 0..nf {
        let kr = &kf[t * kvd + off..t * kvd + off + hd];
        for j in 0..g {
            scores[j * n_ctx + n1 + t] = fk::dot_h(&qg[j * hd..(j + 1) * hd], kr) * scale;
        }
    }
    for j in 0..g {
        be.softmax(&mut scores[j * n_ctx..(j + 1) * n_ctx]);
    }
    out.iter_mut().for_each(|o| *o = 0.0);
    if n1 > 0 {
        // Rotated V is accumulated in the rotated basis with the same SIMD kernel as
        // `attend_kv1`; the un-rotation happens once below, on the sum.
        let mut wbuf = vec![0f32; g];
        let mut simd = true;
        for t in 0..n1 {
            for (j, w) in wbuf.iter_mut().enumerate() {
                *w = scores[j * n_ctx + t];
            }
            if simd && v1.simd_axpy_multi(t, off, &wbuf, hd, out) {
                continue;
            }
            simd = false;
            v1.dequant_into(t, off, row);
            for (j, oh) in out.chunks_exact_mut(hd).enumerate() {
                fk::axpy(oh, wbuf[j], row);
            }
        }
    }
    // The plane's V is in the rotated basis: bring it back per head before adding the window.
    for oh in out.chunks_exact_mut(hd) {
        rot.apply_inv(oh);
    }
    for t in 0..nf {
        let vr = &vf[t * kvd + off..t * kvd + off + hd];
        for (j, oh) in out.chunks_exact_mut(hd).enumerate() {
            fk::axpy_h(oh, scores[j * n_ctx + n1 + t], vr);
        }
    }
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

    /// `dot(a, f16 b)`: same lanes and order as [`dot`] on the widened values.
    #[inline]
    pub fn dot_h(a: &[f32], b: &[u16]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        #[cfg(target_arch = "x86_64")]
        if a.len() % 16 == 0 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: feature checked above; lengths equal and a multiple of 16.
            return unsafe { dot512_h(a, b) };
        }
        if cautreo_kernels::fast::avail() {
            return cautreo_kernels::fast::dot_h(a, b);
        }
        let w: Vec<f32> = b.iter().map(|h| f16_to_f32(*h)).collect();
        dot_lanes(a, &w)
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
        if cautreo_kernels::fast::avail() {
            return cautreo_kernels::fast::axpy_h(y, w, x);
        }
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
        if cautreo_kernels::fast::avail() {
            return cautreo_kernels::fast::dot(a, b);
        }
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


    /// A 1-bit plane with per-channel scales (group 1) holds each f16 value exactly: the window
    /// plus plane attention must then match plain f16 attention (the plane is lossless there).
    #[test]
    fn kv1_group1_is_lossless() {
        let mut r = SplitMix(21);
        let s = AttnShape {
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 32,
            rope_theta: 10000.0,
            rope_style: RopeStyle::NeoX,
            scale: None,
        };
        let nch = s.kv_dim();
        let n = 40usize;
        let w = 7usize;
        let q: Vec<f32> = (0..s.q_dim()).map(|_| r.next_f32() - 0.5).collect();
        let ks: Vec<Vec<f32>> = (0..n).map(|_| (0..nch).map(|_| r.next_f32() * 2.0 - 1.0).collect()).collect();
        let vs: Vec<Vec<f32>> = (0..n).map(|_| (0..nch).map(|_| r.next_f32() * 2.0 - 1.0).collect()).collect();
        let mut win = KvWin::new(nch, w, 1, 1);
        let (mut kf, mut vf) = (Vec::new(), Vec::new());
        for t in 0..n {
            win.push(&ks[t], &vs[t]);
            kv_push(&mut kf, &ks[t]);
            kv_push(&mut vf, &vs[t]);
            if win.len() != t + 1 {
                panic!("len {} at {t}", win.len());
            }
            if win.nf() != w.min(t + 1) {
                panic!("nf {} at {t}", win.nf());
            }
            let mut a = vec![0f32; s.q_dim()];
            let mut b = vec![0f32; s.q_dim()];
            attend(&Scalar, &s, &q, &kf, &vf, t + 1, &mut a);
            win.attend(&Scalar, &s, &q, &mut b, 1);
            let d = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            assert!(d < 1e-5, "t {t}: max diff {d}");
        }
    }

    /// The 1-bit plane round-trips: signs and group scales decode to the quantised values, and
    /// `truncate` keeps exactly the first `n` positions.
    #[test]
    fn kv1_plane_roundtrip_and_truncate() {
        let mut r = SplitMix(23);
        for group in [1usize, 4, 8, 32] {
            let nch = 32usize;
            let mut p = Kv1::new(nch, group);
            let rows: Vec<Vec<f32>> = (0..5).map(|_| (0..nch).map(|_| r.next_f32() * 2.0 - 1.0).collect()).collect();
            for row in &rows {
                p.push(row);
            }
            assert_eq!(p.n(), 5);
            for (t, row) in rows.iter().enumerate() {
                let mut out = vec![0f32; nch];
                p.dequant_all(t, &mut out);
                for c in 0..nch {
                    let gi = c / group;
                    let d: f32 = row[gi * group..(gi + 1) * group].iter().map(|x| x.abs()).sum::<f32>() / group as f32;
                    let d = f16_to_f32(f32_to_f16(d));
                    let want = if row[c] >= 0.0 { d } else { -d };
                    assert_eq!(out[c].to_bits(), want.to_bits(), "group {group} t {t} c {c}");
                }
            }
            // a slice of channels decodes to the same values
            let mut part = vec![0f32; 8];
            p.dequant_into(2, 8, &mut part);
            let mut all = vec![0f32; nch];
            p.dequant_all(2, &mut all);
            assert_eq!(part, all[8..16].to_vec());
            p.truncate(3);
            assert_eq!(p.n(), 3);
            assert_eq!(p.bytes(), 3 * (p.nb() + p.ns() * 2));
            p.clear();
            assert_eq!(p.n(), 0);
        }
    }


    /// Same as [`kv1_group1_is_lossless`] at the real Qwen4 shape (nch 512, window 128, 300
    /// positions) and with group 128: reports the max output difference vs the f16 cache.
    #[test]
    fn kv1_window128_lossless_group1() {
        let mut r = SplitMix(29);
        let s = AttnShape {
            n_heads: 16,
            n_kv_heads: 2,
            head_dim: 256,
            rope_theta: 10000.0,
            rope_style: RopeStyle::NeoX,
            scale: None,
        };
        let nch = s.kv_dim();
        let n = 300usize;
        let w = 128usize;
        let q: Vec<f32> = (0..s.q_dim()).map(|_| r.next_f32() - 0.5).collect();
        let ks: Vec<Vec<f32>> = (0..n).map(|_| (0..nch).map(|_| r.next_f32() * 2.0 - 1.0).collect()).collect();
        let vs: Vec<Vec<f32>> = (0..n).map(|_| (0..nch).map(|_| r.next_f32() * 2.0 - 1.0).collect()).collect();
        for (group, tol) in [(1usize, 1e-5f32), (128usize, 1.0)] {
            let mut win = KvWin::new(nch, w, group, group);
            let (mut kf, mut vf) = (Vec::new(), Vec::new());
            for t in 0..n {
                win.push(&ks[t], &vs[t]);
                kv_push(&mut kf, &ks[t]);
                kv_push(&mut vf, &vs[t]);
            }
            assert_eq!(win.len(), n);
            assert_eq!(win.n1(), n - w);
            assert_eq!(win.nf(), w);
            let mut a = vec![0f32; s.q_dim()];
            let mut b = vec![0f32; s.q_dim()];
            attend(&Scalar, &s, &q, &kf, &vf, n, &mut a);
            win.attend(&Scalar, &s, &q, &mut b, 1);
            let d = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            let scale = a.iter().fold(0f32, |m, x| m.max(x.abs()));
            eprintln!("group {group}: max diff {d} (scale {scale})");
            assert!(d <= tol * scale.max(1.0), "group {group}: max diff {d}");
            // and the parallel path agrees with the inline one
            let mut c = vec![0f32; s.q_dim()];
            win.attend(&Scalar, &s, &q, &mut c, 2);
            assert!(b.iter().zip(&c).all(|(x, y)| x.to_bits() == y.to_bits()), "group {group} parallel");
        }
    }

    /// With the per-head rotation on and a per-channel scale (group 1) the plane is lossless in the
    /// rotated basis, so the rotated attention must match plain f16 attention (the rotation is
    /// orthogonal: `(Rq)·(Rk) = q·k` and `Rᵀ(R v) = v`).
    #[test]
    fn kv1_rot_group1_is_lossless() {
        let mut r = SplitMix(31);
        let s = AttnShape {
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 64,
            rope_theta: 10000.0,
            rope_style: RopeStyle::NeoX,
            scale: None,
        };
        let nch = s.kv_dim();
        let (n, w) = (30usize, 6usize);
        let q: Vec<f32> = (0..s.q_dim()).map(|_| r.next_f32() - 0.5).collect();
        let ks: Vec<Vec<f32>> = (0..n).map(|_| (0..nch).map(|_| r.next_f32() * 2.0 - 1.0).collect()).collect();
        let vs: Vec<Vec<f32>> = (0..n).map(|_| (0..nch).map(|_| r.next_f32() * 2.0 - 1.0).collect()).collect();
        let mut win = KvWin::new(nch, w, 1, 1).with_rot(s.head_dim, true);
        assert!(win.rot.is_some());
        let (mut kf, mut vf) = (Vec::new(), Vec::new());
        for t in 0..n {
            win.push(&ks[t], &vs[t]);
            kv_push(&mut kf, &ks[t]);
            kv_push(&mut vf, &vs[t]);
        }
        for th in [1usize, 2] {
            let mut a = vec![0f32; s.q_dim()];
            let mut b = vec![0f32; s.q_dim()];
            attend(&Scalar, &s, &q, &kf, &vf, n, &mut a);
            win.attend(&Scalar, &s, &q, &mut b, th);
            let d = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            let sc = a.iter().fold(0f32, |m, x| m.max(x.abs()));
            assert!(d < 1e-4 * sc.max(1.0), "th {th}: max diff {d} (scale {sc})");
        }
        // RᵀR = I on a single head
        let rot = Rot::new(64).unwrap();
        let mut x: Vec<f32> = (0..64).map(|_| r.next_f32() - 0.5).collect();
        let orig = x.clone();
        rot.apply(&mut x);
        assert!((x.iter().zip(&orig).map(|(a, b)| a - b).fold(0f32, |m, v| m.max(v.abs()))) > 0.01);
        rot.apply_inv(&mut x);
        let e = x.iter().zip(&orig).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(e < 1e-5, "R^T R != I: {e}");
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

    /// The AVX2 plane kernels give the same bits as the scalar dequantise-then-`fk` loops for
    /// every group size the kernels accept (1, 2, 4, 8, 128) and every head-dim slice offset,
    /// and the `gather` f16 output is bit-identical to dequant + `f32_to_f16`.
    #[test]
    fn kv1_simd_matches_scalar() {
        if !crate::kv1k::avail() {
            eprintln!("kv1 simd unavailable on this CPU: skipping parity check");
            return;
        }
        let mut r = SplitMix(31);
        let nch = 512usize;
        let n = 37usize;
        let rows: Vec<Vec<f32>> = (0..n)
            .map(|_| (0..nch).map(|_| (r.next_f32() * 2.0 - 1.0) * 3.0).collect())
            .collect();
        for group in [1usize, 2, 4, 8, 128] {
            let mut p = Kv1::new(nch, group);
            for row in &rows {
                p.push(row);
            }
            let mut row = vec![0f32; nch];
            for t in [0usize, 5, n - 1] {
                // dequant of the whole row and of every 256-channel head slice
                for (ch0, len) in [(0usize, 256usize), (256, 256), (0, 512)] {
                    let mut a = vec![0f32; len];
                    let mut b = vec![0f32; len];
                    p.dequant_into(t, ch0, &mut a);
                    assert!(p.simd_dequant(t, ch0, &mut b));
                    assert!(
                        a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
                        "dequant group {group} t {t} ch0 {ch0}"
                    );
                }
                // dot: same bits as the scalar dequant + fk::dot
                for ch0 in [0usize, 256] {
                    let q: Vec<f32> = (0..256).map(|_| r.next_f32() * 2.0 - 1.0).collect();
                    p.dequant_all(t, &mut row);
                    let want = fk::dot(&q, &row[ch0..ch0 + 256]);
                    let got = p.simd_dot(t, ch0, &q).unwrap();
                    assert_eq!(got.to_bits(), want.to_bits(), "dot group {group} t {t} ch0 {ch0}");
                }
                // axpy per head and for the whole 4-head group (out chunks of hd = 256)
                let hd = 256usize;
                let w: Vec<f32> = (0..4).map(|_| r.next_f32()).collect();
                let init: Vec<f32> = (0..4 * hd).map(|_| r.next_f32() - 0.5).collect();
                for ch0 in [0usize, 256] {
                    p.dequant_all(t, &mut row);
                    let mut a = init.clone();
                    for (j, oh) in a.chunks_exact_mut(hd).enumerate() {
                        fk::axpy(oh, w[j], &row[ch0..ch0 + hd]);
                    }
                    let mut b = init.clone();
                    assert!(p.simd_axpy_multi(t, ch0, &w, hd, &mut b));
                    assert!(
                        a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
                        "axpy_multi group {group} t {t} ch0 {ch0}"
                    );
                    let mut b2 = init.clone();
                    for (j, oh) in b2.chunks_exact_mut(hd).enumerate() {
                        assert!(p.simd_axpy(t, ch0, w[j], oh));
                    }
                    assert!(
                        a.iter().zip(&b2).all(|(x, y)| x.to_bits() == y.to_bits()),
                        "axpy group {group} t {t} ch0 {ch0}"
                    );
                }
                // f16 gather: dequant straight to f16 bits == dequant f32 + f32_to_f16
                let mut a = vec![0f32; nch];
                p.dequant_all(t, &mut a);
                let want: Vec<u16> = a.iter().map(|x| f32_to_f16(*x)).collect();
                let mut got = vec![0u16; nch];
                assert!(p.simd_dequant_f16(t, &mut got));
                assert_eq!(got, want, "f16 dequant group {group} t {t}");
            }
            // gather through KvWin: same f16 buffers as the scalar `dequant_all` path
            let mut win = KvWin::new(nch, 4, group, group);
            for row in &rows {
                win.push(row, row);
            }
            assert_eq!(win.n1(), n - 4);
            let cells: Vec<usize> = (0..win.len()).step_by(3).collect();
            let (mut kb, mut vb) = (Vec::new(), Vec::new());
            win.gather(&cells, &mut kb, &mut vb);
            let mut want = Vec::new();
            for &c in &cells {
                if c < win.n1() {
                    win.k1.dequant_all(c, &mut row);
                    want.extend(row.iter().map(|x| f32_to_f16(*x)));
                } else {
                    let t = c - win.n1();
                    want.extend_from_slice(&win.kf[t * nch..(t + 1) * nch]);
                }
            }
            assert_eq!(kb, want, "gather K group {group}");
            assert_eq!(vb, want, "gather V group {group}");
        }
    }

    /// `gather_rot` on a rotated plane keeps the plane rows in the rotated basis (SIMD f16 path)
    /// and rotates only the f16-window rows, so attending in that basis (`R q`, `Rᵀ out`) matches
    /// the plain `gather` path up to the f16 rounding of the rotated window rows.
    #[test]
    fn gather_rot_matches_rotated_attention() {
        let mut r = SplitMix(37);
        let s = AttnShape {
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 64,
            rope_theta: 10000.0,
            rope_style: RopeStyle::NeoX,
            scale: None,
        };
        let nch = s.kv_dim();
        let (n, w) = (30usize, 6usize);
        let q: Vec<f32> = (0..s.q_dim()).map(|_| r.next_f32() - 0.5).collect();
        let ks: Vec<Vec<f32>> = (0..n).map(|_| (0..nch).map(|_| r.next_f32() * 2.0 - 1.0).collect()).collect();
        let vs: Vec<Vec<f32>> = (0..n).map(|_| (0..nch).map(|_| r.next_f32() * 2.0 - 1.0).collect()).collect();
        let mut win = KvWin::new(nch, w, 1, 1).with_rot(s.head_dim, true);
        let rot = win.rot.clone().unwrap();
        for t in 0..n {
            win.push(&ks[t], &vs[t]);
        }
        // no rot: `gather_rot` is exactly `gather`
        let mut plain = KvWin::new(nch, w, 1, 1);
        for t in 0..n {
            plain.push(&ks[t], &vs[t]);
        }
        let cells: Vec<usize> = (0..n).filter(|c| c % 5 != 3).collect();
        let (mut ka, mut va) = (Vec::new(), Vec::new());
        let (mut kb, mut vb) = (Vec::new(), Vec::new());
        plain.gather(&cells, &mut ka, &mut va);
        plain.gather_rot(&cells, &mut kb, &mut vb);
        assert_eq!(ka, kb);
        assert_eq!(va, vb);
        // plane rows in the rotated basis decode through the SIMD kernel: bit-identical to
        // dequant f32 + to_f16 of the plane row (no un-rotation).
        let (mut kr, mut vr) = (Vec::new(), Vec::new());
        win.gather_rot(&cells, &mut kr, &mut vr);
        let (mut ku, mut vu) = (Vec::new(), Vec::new());
        win.gather(&cells, &mut ku, &mut vu);
        for (i, &c) in cells.iter().enumerate() {
            let got = &kr[i * nch..(i + 1) * nch];
            let mut row = vec![0f32; nch];
            if c < win.n1() {
                win.k1.dequant_all(c, &mut row);
                let want: Vec<u16> = row.iter().map(|x| f32_to_f16(*x)).collect();
                assert_eq!(got, want, "plane K cell {c}");
                win.v1.dequant_all(c, &mut row);
                let want: Vec<u16> = row.iter().map(|x| f32_to_f16(*x)).collect();
                assert_eq!(&vr[i * nch..(i + 1) * nch], &want[..], "plane V cell {c}");
            } else {
                let t = c - win.n1();
                let mut raw: Vec<f32> = win.kf[t * nch..(t + 1) * nch].iter().map(|h| f16_to_f32(*h)).collect();
                rot.apply_heads(&mut raw);
                let want: Vec<u16> = raw.iter().map(|x| f32_to_f16(*x)).collect();
                assert_eq!(got, want, "window K cell {c}");
            }
        }
        // attend in the rotated basis equals the un-rotated gather path (f16 rounding only)
        for th in [1usize, 2] {
            let mut a = vec![0f32; s.q_dim()];
            let mut b = vec![0f32; s.q_dim()];
            attend(&Scalar, &s, &q, &ku, &vu, cells.len(), &mut a);
            let mut qr = q.clone();
            rot.apply_heads(&mut qr);
            attend(&Scalar, &s, &qr, &kr, &vr, cells.len(), &mut b);
            rot.apply_inv_heads(&mut b);
            let d = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            let sc = a.iter().fold(0f32, |m, x| m.max(x.abs()));
            assert!(d < 2e-3 * sc.max(1.0), "th {th}: max diff {d} (scale {sc})");
        }
    }

    /// The switched-off path is the old scalar one, and forcing it keeps `attend_kv1` identical.
    #[test]
    fn kv1_force_scalar_identical() {
        let mut r = SplitMix(33);
        let s = AttnShape {
            n_heads: 8,
            n_kv_heads: 2,
            head_dim: 64,
            rope_theta: 10000.0,
            rope_style: RopeStyle::NeoX,
            scale: None,
        };
        let nch = s.kv_dim();
        let mut win = KvWin::new(nch, 5, 2, 2);
        let mut prev_k = vec![0f32; nch];
        let mut prev_v = vec![0f32; nch];
        for _ in 0..30 {
            for x in prev_k.iter_mut().chain(prev_v.iter_mut()) {
                *x = r.next_f32() * 2.0 - 1.0;
            }
            win.push(&prev_k, &prev_v);
        }
        let q: Vec<f32> = (0..s.q_dim()).map(|_| r.next_f32() - 0.5).collect();
        let mut a = vec![0f32; s.q_dim()];
        let mut b = vec![0f32; s.q_dim()];
        win.attend(&Scalar, &s, &q, &mut a, 1);
        let prev = crate::kv1k::set_force_scalar(true);
        win.attend(&Scalar, &s, &q, &mut b, 1);
        crate::kv1k::set_force_scalar(prev);
        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()));
        let (mut kb, mut vb) = (Vec::new(), Vec::new());
        let cells: Vec<usize> = (0..win.len()).collect();
        win.gather(&cells, &mut kb, &mut vb);
        let (mut kb2, mut vb2) = (Vec::new(), Vec::new());
        let prev = crate::kv1k::set_force_scalar(true);
        win.gather(&cells, &mut kb2, &mut vb2);
        crate::kv1k::set_force_scalar(prev);
        assert_eq!(kb, kb2);
        assert_eq!(vb, vb2);
    }
}
