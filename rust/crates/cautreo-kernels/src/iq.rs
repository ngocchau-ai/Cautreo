//! GGUF low-bit weights (Q2_K, IQ1_S, IQ2_XXS; Q4_0 dequant only) against int8 activations.
//!
//! Each 256-weight block is unpacked once per row into unsigned byte codes `c` and, per 16-value
//! group `g`, an affine map `w = a_g * c + b_g`. A token's dot with that block is then
//! `dx * sum_g (a_g * sum(c*q) + b_g * B_g)` where `q`/`dx` is the Q8_K activation and `B_g` its
//! 16-value sums, so one unpacked row serves every token of a batch.
use crate::kquant::{XTok, QK};
use crate::iq_tables::{IQ1S_GRID_U, IQ2XXS_GRID, KSIGNS_IQ2XS};
use cautreo_tensor::iq::{IQ2XS_GRID, IQ3S_GRID, KVALUES_IQ4NL};
use cautreo_tensor::{f16_to_f32, DType, WeightView};

pub fn is_iq(d: DType) -> bool {
    matches!(
        d,
        DType::Q2K
            | DType::IQ1S
            | DType::IQ1M
            | DType::IQ2XXS
            | DType::IQ2XS
            | DType::IQ3S
            | DType::IQ4XS
    )
}

#[inline(always)]
fn h(b: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[0], b[1]]))
}

/// One unpacked block.
#[derive(Clone)]
pub struct Unp {
    pub c: [u8; QK],
    pub a: [f32; 16],
    pub b: [f32; 16],
}

impl Default for Unp {
    fn default() -> Self {
        Self { c: [0; QK], a: [0.0; 16], b: [0.0; 16] }
    }
}

/// Unpacks one 256-weight block of `dt` (`blk` = its bytes).
#[inline]
pub fn unpack(dt: DType, blk: &[u8], u: &mut Unp) {
    match dt {
        DType::IQ1S => {
            let d = h(blk);
            let qs = &blk[2..34];
            for ib in 0..8 {
                let qh = u16::from_le_bytes([blk[34 + 2 * ib], blk[35 + 2 * ib]]) as usize;
                let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
                let delta = if qh & 0x8000 != 0 { -0.125f32 } else { 0.125 };
                for l in 0..4 {
                    let idx = qs[4 * ib + l] as usize | (((qh >> (3 * l)) & 7) << 8);
                    let g = IQ1S_GRID_U[idx].to_le_bytes();
                    u.c[32 * ib + 8 * l..32 * ib + 8 * l + 8].copy_from_slice(&g);
                }
                u.a[2 * ib] = dl;
                u.a[2 * ib + 1] = dl;
                u.b[2 * ib] = dl * (delta - 1.0);
                u.b[2 * ib + 1] = dl * (delta - 1.0);
            }
        }
        DType::IQ2XXS => {
            let d = h(blk);
            for ib in 0..8 {
                let o = 2 + 8 * ib;
                let a0 = &blk[o..o + 4];
                let a1 = u32::from_le_bytes([blk[o + 4], blk[o + 5], blk[o + 6], blk[o + 7]]);
                let db = d * (0.5 + (a1 >> 28) as f32) * 0.25;
                for l in 0..4 {
                    let g = IQ2XXS_GRID[a0[l] as usize].to_le_bytes();
                    let s = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                    for j in 0..8 {
                        let v = g[j] as i32;
                        let v = if s & (1 << j) != 0 { -v } else { v };
                        u.c[32 * ib + 8 * l + j] = (64 + v) as u8;
                    }
                }
                u.a[2 * ib] = db;
                u.a[2 * ib + 1] = db;
                u.b[2 * ib] = -64.0 * db;
                u.b[2 * ib + 1] = -64.0 * db;
            }
        }
        DType::IQ1M => {
            // 32 grid-index bytes, 16 high-bit bytes, 8 scale bytes; the f16 scale lives in the
            // top nibbles of the four scale u16 words. The grid shift `delta` (+-0.125) varies
            // per 8 values while the affine map has 16-value groups, so the exact integer
            // `8 * (grid + delta)` (in -9..=9) is used as the code with `a = dl / 8`.
            let qs = &blk[0..32];
            let qh = &blk[32..48];
            let sc = &blk[48..56];
            let w16 = |i: usize| u16::from_le_bytes([sc[2 * i], sc[2 * i + 1]]);
            let s16 =
                (w16(0) >> 12) | ((w16(1) >> 8) & 0x00f0) | ((w16(2) >> 4) & 0x0f00) | (w16(3) & 0xf000);
            let d = f16_to_f32(s16);
            for ib in 0..8 {
                let w = w16(ib / 2);
                let dl1 = d * (2 * ((w >> (6 * (ib % 2))) & 7) as i32 + 1) as f32;
                let dl2 = d * (2 * ((w >> (6 * (ib % 2) + 3)) & 7) as i32 + 1) as f32;
                let (q0, q1) = (qh[2 * ib], qh[2 * ib + 1]);
                let q = &qs[4 * ib..4 * ib + 4];
                let idx = [
                    q[0] as usize | (((q0 as usize) << 8) & 0x700),
                    q[1] as usize | (((q0 as usize) << 4) & 0x700),
                    q[2] as usize | (((q1 as usize) << 8) & 0x700),
                    q[3] as usize | (((q1 as usize) << 4) & 0x700),
                ];
                let sgn = [
                    if q0 & 0x08 != 0 { -1i32 } else { 1 },
                    if q0 & 0x80 != 0 { -1i32 } else { 1 },
                    if q1 & 0x08 != 0 { -1i32 } else { 1 },
                    if q1 & 0x80 != 0 { -1i32 } else { 1 },
                ];
                for l in 0..4 {
                    let g = IQ1S_GRID_U[idx[l]].to_le_bytes();
                    for j in 0..8 {
                        // grid byte is 0..=2 (offset by +1 in the table): grid = b - 1
                        let gv = g[j] as i32 - 1;
                        u.c[32 * ib + 8 * l + j] = (8 * gv + sgn[l] + 9) as u8;
                    }
                }
                let dl = [dl1, dl1, dl2, dl2];
                u.a[2 * ib] = dl1 / 8.0;
                u.a[2 * ib + 1] = dl2 / 8.0;
                u.b[2 * ib] = -9.0 * dl1 / 8.0;
                u.b[2 * ib + 1] = -9.0 * dl2 / 8.0;
                let _ = dl;
            }
        }
        DType::IQ2XS => {
            // f16 d, 32 u16 (9-bit grid index + 7-bit sign code), 8 scale bytes: per 32 values
            // one pair of scales, grid magnitudes as unsigned codes `64 + v`.
            let d = h(blk);
            let qs = &blk[2..66];
            let sc = &blk[66..74];
            for ib in 0..8 {
                let db = [
                    d * (0.5 + (sc[ib] & 0xf) as f32) * 0.25,
                    d * (0.5 + (sc[ib] >> 4) as f32) * 0.25,
                ];
                for l in 0..4 {
                    let o = 8 * ib + 2 * l;
                    let q = u16::from_le_bytes([qs[o], qs[o + 1]]);
                    let g = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
                    let s = KSIGNS_IQ2XS[(q >> 9) as usize];
                    for j in 0..8 {
                        let v = g[j] as i32;
                        let v = if s & (1 << j) != 0 { -v } else { v };
                        u.c[32 * ib + 8 * l + j] = (64 + v) as u8;
                    }
                }
                u.a[2 * ib] = db[0];
                u.a[2 * ib + 1] = db[1];
                u.b[2 * ib] = -64.0 * db[0];
                u.b[2 * ib + 1] = -64.0 * db[1];
            }
        }
        DType::IQ3S => {
            // f16 d, 64 grid bytes, 8 high-bit bytes, 32 sign bytes, 4 scale bytes.
            let d = h(blk);
            let (qs, qh, signs, sc) = (&blk[2..66], &blk[66..74], &blk[74..106], &blk[106..110]);
            for pair in 0..4 {
                let db = [
                    d * (1 + 2 * (sc[pair] & 0xf) as i32) as f32,
                    d * (1 + 2 * (sc[pair] >> 4) as i32) as f32,
                ];
                for half in 0..2 {
                    let qb = &qs[16 * pair + 8 * half..][..8];
                    let sb = &signs[8 * pair + 4 * half..][..4];
                    let hb = qh[2 * pair + half] as u32;
                    let base = 64 * pair + 32 * half;
                    for l in 0..4 {
                        let g1 = (qb[2 * l] as u32 | ((hb << (8 - 2 * l)) & 256)) as usize;
                        let g2 = (qb[2 * l + 1] as u32 | ((hb << (7 - 2 * l)) & 256)) as usize;
                        let (v1, v2) = (IQ3S_GRID[g1], IQ3S_GRID[g2]);
                        let s = sb[l];
                        for j in 0..4 {
                            let a = ((v1 >> (8 * j)) & 0xff) as i32;
                            let b = ((v2 >> (8 * j)) & 0xff) as i32;
                            let a = if s & (1 << j) != 0 { -a } else { a };
                            let b = if s & (1 << (j + 4)) != 0 { -b } else { b };
                            u.c[base + 8 * l + j] = (64 + a) as u8;
                            u.c[base + 8 * l + j + 4] = (64 + b) as u8;
                        }
                    }
                    u.a[4 * pair + 2 * half] = db[half];
                    u.a[4 * pair + 2 * half + 1] = db[half];
                    u.b[4 * pair + 2 * half] = -64.0 * db[half];
                    u.b[4 * pair + 2 * half + 1] = -64.0 * db[half];
                }
            }
        }
        DType::IQ4XS => {
            // f16 d, u16 high scale bits, 4 low scale bytes, 128 nibble bytes; the non-linear
            // 16-entry table is encoded as unsigned code `kv + 128`.
            let d = h(blk);
            let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
            let scales_l = &blk[4..8];
            let qs = &blk[8..136];
            for ib in 0..8 {
                let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) as u32
                    | (((scales_h >> (2 * ib)) & 3) as u32) << 4;
                let dl = d * (ls as i32 - 32) as f32;
                let q = &qs[16 * ib..16 * ib + 16];
                for j in 0..16 {
                    u.c[32 * ib + j] = (KVALUES_IQ4NL[(q[j] & 0xf) as usize] as i32 + 128) as u8;
                    u.c[32 * ib + j + 16] = (KVALUES_IQ4NL[(q[j] >> 4) as usize] as i32 + 128) as u8;
                }
                u.a[2 * ib] = dl;
                u.a[2 * ib + 1] = dl;
                u.b[2 * ib] = -128.0 * dl;
                u.b[2 * ib + 1] = -128.0 * dl;
            }
        }
        DType::Q2K => {
            let sc = &blk[0..16];
            let q = &blk[16..80];
            let (d, dmin) = (h(&blk[80..]), h(&blk[82..]));
            let mut is = 0;
            let mut o = 0;
            for n in 0..2 {
                let qq = &q[32 * n..32 * n + 32];
                for j in 0..4 {
                    let sh = 2 * j;
                    for half in 0..2 {
                        let s = sc[is];
                        u.a[is] = d * (s & 0xf) as f32;
                        u.b[is] = -dmin * (s >> 4) as f32;
                        for l in 0..16 {
                            u.c[o + l] = (qq[16 * half + l] >> sh) & 3;
                        }
                        is += 1;
                        o += 16;
                    }
                }
            }
        }
        _ => unreachable!("not an IQ type"),
    }
}

/// Dequantises one row of `dt` (also Q4_0 and Q5_0).
pub fn dequant_row(dt: DType, row: &[u8], out: &mut [f32]) {
    if dt == DType::Q5_0 {
        // f16 d, u32 high bits, 16 nibble bytes; value = d * (5-bit code - 16)
        for (blk, o) in row.chunks_exact(22).zip(out.chunks_exact_mut(32)) {
            let d = h(blk);
            let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
            for j in 0..16 {
                let lo = (blk[6 + j] & 0xf) as u32 | (((qh >> j) << 4) & 0x10);
                let hi = (blk[6 + j] >> 4) as u32 | ((qh >> (j + 12)) & 0x10);
                o[j] = d * (lo as i32 - 16) as f32;
                o[j + 16] = d * (hi as i32 - 16) as f32;
            }
        }
        return;
    }
    if dt == DType::Q4_0 {
        for (blk, o) in row.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
            let d = h(blk);
            for j in 0..16 {
                o[j] = d * ((blk[2 + j] & 0xf) as i32 - 8) as f32;
                o[j + 16] = d * ((blk[2 + j] >> 4) as i32 - 8) as f32;
            }
        }
        return;
    }
    if dt == DType::Q1_0 {
        // 128-value sign blocks: f16 d + 16 sign bytes (bit j&7 of byte j>>3; 1 = +d).
        for (blk, o) in row.chunks_exact(18).zip(out.chunks_exact_mut(128)) {
            let d = h(blk);
            for j in 0..128 {
                o[j] = if (blk[2 + (j >> 3)] >> (j & 7)) & 1 != 0 { d } else { -d };
            }
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if dt == DType::IQ4NL {
        // 32-value blocks of a non-linear table; `out` is block-aligned by every caller.
        if crate::iq_avx2::avail() && out.len().is_multiple_of(32) && row.len() >= out.len() / 32 * 18 {
            // SAFETY: AVX2 checked by `avail()`; `out.len()/32` blocks of 18 bytes are in `row`.
            unsafe {
                crate::iq_avx2::dequant_iq4nl(row.as_ptr(), out.as_mut_ptr(), out.len() / 32)
            };
            return;
        }
        // scalar reference from the tensor crate (same values)
        cautreo_tensor::iq::dequant_row(dt, row, out);
        return;
    }
    let bb = dt.block_bytes();
    let mut u = Unp::default();
    for (blk, o) in row.chunks_exact(bb).zip(out.chunks_exact_mut(QK)) {
        unpack(dt, blk, &mut u);
        for (i, v) in o.iter_mut().enumerate() {
            *v = u.a[i / 16] * u.c[i] as f32 + u.b[i / 16];
        }
    }
}

#[inline]
pub(crate) fn dot_ref(u: &Unp, xq: &[i8], bs16: &[i16], dx: f32) -> f32 {
    let mut f = 0f32;
    for g in 0..16 {
        let s: i32 = (0..16).map(|e| u.c[16 * g + e] as i32 * xq[16 * g + e] as i32).sum();
        f = (s as f32).mul_add(u.a[g], f);
        f = (bs16[g] as f32).mul_add(u.b[g], f);
    }
    f * dx
}

thread_local! {
    static ROW: std::cell::RefCell<Vec<Unp>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// `out(t, r, y)` for every row r of `w` and token t.
pub(crate) fn rows(w: &WeightView<'_>, xs: &[XTok<'_>], out: &mut dyn FnMut(usize, usize, f32)) {
    let nb = w.cols / QK;
    let bb = w.dtype.block_bytes();
    let rb = w.row_bytes();
    #[cfg(target_arch = "x86_64")]
    let simd = crate::kquant::simd_ok();
    ROW.with(|c| {
        let mut buf = c.borrow_mut();
        if buf.len() < nb {
            buf.resize(nb, Unp::default());
        }
        #[cfg(target_arch = "x86_64")]
        if simd && matches!(w.dtype, DType::IQ2XXS | DType::Q2K) {
            let f = |p: [*const u8; 4], x: &XTok<'_>| -> [f32; 4] {
                // SAFETY: AVX-512 VNNI detected; each row holds nb blocks of w.dtype.
                unsafe {
                    if w.dtype == DType::IQ2XXS { x86::dot_iq2xxs_r::<4>(p, nb, x.q, x.d) } else { x86::dot_q2k_r::<4>(p, nb, x.q, x.d, x.bs16) }
                }
            };
            let f1 = |p: *const u8, x: &XTok<'_>| -> f32 {
                // SAFETY: as above.
                unsafe {
                    if w.dtype == DType::IQ2XXS { x86::dot_iq2xxs_r::<1>([p], nb, x.q, x.d)[0] } else { x86::dot_q2k_r::<1>([p], nb, x.q, x.d, x.bs16)[0] }
                }
            };
            let r4 = w.rows / 4 * 4;
            for r in (0..r4).step_by(4) {
                let p: [*const u8; 4] = std::array::from_fn(|k| w.bytes[(r + k) * rb..].as_ptr());
                for (t, x) in xs.iter().enumerate() {
                    let v = f(p, x);
                    for k in 0..4 {
                        out(t, r + k, v[k]);
                    }
                }
            }
            for r in r4..w.rows {
                for (t, x) in xs.iter().enumerate() {
                    out(t, r, f1(w.bytes[r * rb..].as_ptr(), x));
                }
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if simd && w.dtype == DType::IQ1S && xs.len() >= 2 {
            // several tokens: decode each 4-row tile once, then dot every token against it
            let mut cb: Vec<std::arch::x86_64::__m512i> = Vec::with_capacity(4 * 4 * nb);
            // SAFETY: an all-zero bit pattern is a valid __m512i.
            cb.resize(4 * 4 * nb, unsafe { std::mem::zeroed() });
            let cp = cb.as_mut_ptr();
            let mut dlb: Vec<std::arch::x86_64::__m256> = Vec::with_capacity(4 * 2 * nb);
            // SAFETY: all-zero is a valid __m256.
            dlb.resize(4 * 2 * nb, unsafe { std::mem::zeroed() });
            let dp = dlb.as_mut_ptr();
            let mut r = 0;
            while r < w.rows {
                let k = 4.min(w.rows - r);
                for i in 0..k {
                    // SAFETY: AVX-512 VNNI detected; row r+i has nb IQ1_S blocks; cb holds 4*4*nb.
                    unsafe { x86::decode_iq1s(w.bytes[(r + i) * rb..].as_ptr(), nb, cp.add(4 * nb * i), dp.add(2 * nb * i)) };
                }
                for (t, x) in xs.iter().enumerate() {
                    if k == 4 {
                        // SAFETY: as above; cb/dlb rows 0..4 were decoded from these rows.
                        let c: [*const std::arch::x86_64::__m512i; 4] = std::array::from_fn(|i| unsafe { cp.add(4 * nb * i) } as *const _);
                        let dd: [*const std::arch::x86_64::__m256; 4] = std::array::from_fn(|i| unsafe { dp.add(2 * nb * i) } as *const _);
                        let v = unsafe { x86::dot_iq1s_rb::<4>(c, dd, nb, x.q, x.d, x.bs32) };
                        for i in 0..4 {
                            out(t, r + i, v[i]);
                        }
                    } else {
                        for i in 0..k {
                            // SAFETY: as above.
                            let v = unsafe { x86::dot_iq1s_rb::<1>([cp.add(4 * nb * i) as *const _], [dp.add(2 * nb * i) as *const _], nb, x.q, x.d, x.bs32) };
                            out(t, r + i, v[0]);
                        }
                    }
                }
                r += k;
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if simd && w.dtype == DType::IQ1S {
            // fused per token (no row buffer); batched rows give exactly the single-token values
            let r4 = w.rows / 4 * 4;
            for r in (0..r4).step_by(4) {
                let p: [*const u8; 4] = std::array::from_fn(|k| w.bytes[(r + k) * rb..].as_ptr());
                for (t, x) in xs.iter().enumerate() {
                    // SAFETY: AVX-512 VNNI detected; each row holds nb IQ1_S blocks, x nb Q8 blocks.
                    let v = unsafe { x86::dot_iq1s_r::<4>(p, nb, x.q, x.d, x.bs32) };
                    for k in 0..4 {
                        out(t, r + k, v[k]);
                    }
                }
            }
            for r in r4..w.rows {
                for (t, x) in xs.iter().enumerate() {
                    // SAFETY: as above.
                    let v = unsafe { x86::dot_iq1s_r::<1>([w.bytes[r * rb..].as_ptr()], nb, x.q, x.d, x.bs32) };
                    out(t, r, v[0]);
                }
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if !simd
            && crate::vnni::avail()
            && (matches!(w.dtype, DType::IQ1S | DType::IQ1M | DType::IQ2XXS | DType::IQ2XS)
                || (w.dtype == DType::IQ3S && crate::vnni::iq3s_fast()))
        {
            // AVX-VNNI path (vpdpbusd, 256-bit) on CPUs without AVX-512 VNNI: unpack a tile of
            // 8 rows once per token batch, then dot every token against the shared blocks.
            // Values are bit-identical to the scalar reference below (see `vnni`).
            let toks: Vec<(*const i8, *const f32, *const i16)> =
                xs.iter().map(|x| (x.q.as_ptr(), x.d.as_ptr(), x.bs16.as_ptr())).collect();
            crate::iq_avx2::with_scratch(nb, |sc| {
                let mut r = 0;
                while r < w.rows {
                    let k = (w.rows - r).min(crate::vnni::TILE_V);
                    let p: [*const u8; crate::vnni::TILE_V] = std::array::from_fn(|i| {
                        w.bytes[(r + i.min(k - 1)) * rb..].as_ptr()
                    });
                    // SAFETY: AVX-VNNI checked by `avail()`; every pointer has nb blocks of w.dtype.
                    unsafe {
                        crate::vnni::iq_tile_rows_pre::<{ crate::vnni::TILE_V }>(
                            w.dtype,
                            p,
                            nb,
                            &toks,
                            &mut |t, i, v| {
                                if i < k {
                                    out(t, r + i, v);
                                }
                            },
                            sc,
                        )
                    };
                    r += k;
                }
            });
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if !simd
            && crate::iq_avx2::avail()
            && (matches!(w.dtype, DType::IQ1S | DType::IQ1M | DType::IQ2XXS | DType::IQ2XS)
                || (w.dtype == DType::IQ3S && crate::vnni::iq3s_fast()))
        {
            // AVX2 path on CPUs without AVX-512 VNNI: unpack a tile of 8 rows once per token
            // batch, then dot every token against the shared unpacked blocks. Values are
            // bit-identical to the scalar reference below (see `iq_avx2`).
            let toks: Vec<(*const i8, *const f32, *const i16)> =
                xs.iter().map(|x| (x.q.as_ptr(), x.d.as_ptr(), x.bs16.as_ptr())).collect();
            crate::iq_avx2::with_scratch(nb, |sc| {
                let mut r = 0;
                while r < w.rows {
                    let k = (w.rows - r).min(crate::iq_avx2::TILE);
                    let p: [*const u8; crate::iq_avx2::TILE] = std::array::from_fn(|i| {
                        w.bytes[(r + i.min(k - 1)) * rb..].as_ptr()
                    });
                    // SAFETY: AVX2 checked by `avail()`; every pointer has nb blocks of w.dtype.
                    unsafe {
                        crate::iq_avx2::tile_rows_pre::<{ crate::iq_avx2::TILE }>(
                            w.dtype,
                            p,
                            nb,
                            &toks,
                            &mut |t, i, v| {
                                if i < k {
                                    out(t, r + i, v);
                                }
                            },
                            sc,
                        )
                    };
                    r += k;
                }
            });
            return;
        }
        for r in 0..w.rows {
            let row = &w.bytes[r * rb..(r + 1) * rb];
            for b in 0..nb {
                unpack(w.dtype, &row[b * bb..(b + 1) * bb], &mut buf[b]);
            }
            for (t, x) in xs.iter().enumerate() {
                #[cfg(target_arch = "x86_64")]
                if simd {
                    // SAFETY: AVX-512 VNNI detected; x holds nb blocks.
                    let v = unsafe { x86::dot_row(&buf[..nb], x.q, x.d, x.bs16) };
                    out(t, r, v);
                    continue;
                }
                let mut f = 0f32;
                for b in 0..nb {
                    f += dot_ref(&buf[b], &x.q[b * QK..(b + 1) * QK], &x.bs16[b * 16..b * 16 + 16], x.d[b]);
                }
                out(t, r, f);
            }
        }
    });
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::Unp;
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn f16(p: *const u8) -> f32 {
        unsafe { _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(u16::from_le_bytes([*p, *p.add(1)]) as i32))) }
    }

    /// IQ2_XXS rows (66-byte blocks) against one Q8 token: grid magnitudes as unsigned bytes, the
    /// per-weight signs applied to the activations (`x` in [-127, 127], so negation is exact).
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
    pub unsafe fn dot_iq2xxs_r<const R: usize>(rows: [*const u8; R], nb: usize, q: &[i8], d: &[f32]) -> [f32; R] {
        unsafe {
            let grid = crate::iq_tables::IQ2XXS_GRID.as_ptr() as *const i64;
            let ks = crate::iq_tables::KSIGNS_IQ2XS.as_ptr();
            let mut acc = [_mm512_setzero_ps(); R];
            let zero = _mm512_setzero_si512();
            for b in 0..nb {
                let xs: [__m512i; 4] = std::array::from_fn(|p| _mm512_loadu_si512(q.as_ptr().add(256 * b + 64 * p) as *const _));
                let dxv = _mm512_set1_ps(d[b]);
                for r in 0..R {
                    let blk = rows[r].add(66 * b);
                    let dd = f16(blk);
                    let mut bv = _mm512_setzero_ps();
                    for p in 0..4 {
                        let o0 = blk.add(2 + 16 * p);
                        let o1 = o0.add(8);
                        let a0 = (o0 as *const u32).read_unaligned();
                        let a1 = (o1 as *const u32).read_unaligned();
                        let s0 = (o0.add(4) as *const u32).read_unaligned();
                        let s1 = (o1.add(4) as *const u32).read_unaligned();
                        let ix = _mm512_cvtepu8_epi64(_mm_cvtsi64_si128((a0 as u64 | ((a1 as u64) << 32)) as i64));
                        let c = _mm512_i64gather_epi64::<8>(ix, grid);
                        let mut m = 0u64;
                        for l in 0..4 {
                            m |= (*ks.add(((s0 >> (7 * l)) & 127) as usize) as u64) << (8 * l);
                            m |= (*ks.add(((s1 >> (7 * l)) & 127) as usize) as u64) << (8 * l + 32);
                        }
                        let x = _mm512_mask_sub_epi8(xs[p], m, zero, xs[p]);
                        let sm = _mm512_dpbusd_epi32(zero, c, x);
                        let db0 = dd * (0.5 + (s0 >> 28) as f32) * 0.25;
                        let db1 = dd * (0.5 + (s1 >> 28) as f32) * 0.25;
                        let sc = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(db0), _mm512_set1_ps(db1));
                        bv = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sm), sc, bv);
                    }
                    acc[r] = _mm512_fmadd_ps(bv, dxv, acc[r]);
                }
            }
            std::array::from_fn(|r| _mm512_reduce_add_ps(acc[r]))
        }
    }

    /// Q2_K rows (84-byte blocks) against one Q8 token.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
    pub unsafe fn dot_q2k_r<const R: usize>(rows: [*const u8; R], nb: usize, q: &[i8], d: &[f32], bs16: &[i16]) -> [f32; R] {
        unsafe {
            let mut acc = [_mm512_setzero_ps(); R];
            let zero = _mm512_setzero_si512();
            let three = _mm512_set1_epi8(3);
            let idx: [__m512i; 4] = std::array::from_fn(|k| {
                let v: [i32; 16] = std::array::from_fn(|j| (4 * k + j / 4) as i32);
                _mm512_loadu_si512(v.as_ptr() as *const _)
            });
            for b in 0..nb {
                let xs: [__m512i; 4] = std::array::from_fn(|p| _mm512_loadu_si512(q.as_ptr().add(256 * b + 64 * p) as *const _));
                let bsv = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm256_loadu_si256(bs16.as_ptr().add(16 * b) as *const _)));
                let dxv = _mm512_set1_ps(d[b]);
                for r in 0..R {
                    let blk = rows[r].add(84 * b);
                    let (dd, dm) = (f16(blk.add(80)), f16(blk.add(82)));
                    let scb = _mm512_cvtepu8_epi32(_mm_loadu_si128(blk as *const _));
                    let av = _mm512_mul_ps(_mm512_set1_ps(dd), _mm512_cvtepi32_ps(_mm512_and_si512(scb, _mm512_set1_epi32(15))));
                    let bvv = _mm512_mul_ps(_mm512_set1_ps(-dm), _mm512_cvtepi32_ps(_mm512_srli_epi32::<4>(scb)));
                    let mut bv = _mm512_mul_ps(bvv, bsv);
                    for n in 0..2 {
                        let qq = _mm256_loadu_si256(blk.add(16 + 32 * n) as *const _);
                        let q2 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(qq), qq);
                        for jj in 0..2 {
                            // values (n, j = 2jj) in the low half, (n, 2jj+1) in the high half
                            let cnt = _mm512_inserti64x4::<1>(
                                _mm512_castsi256_si512(_mm256_set1_epi16(4 * jj as i16)),
                                _mm256_set1_epi16(4 * jj as i16 + 2),
                            );
                            let sh = _mm512_srlv_epi16(q2, cnt);
                            let c = _mm512_and_si512(sh, three);
                            let k = 2 * n + jj;
                            let sm = _mm512_dpbusd_epi32(zero, c, xs[k]);
                            bv = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sm), _mm512_permutexvar_ps(idx[k], av), bv);
                        }
                    }
                    acc[r] = _mm512_fmadd_ps(bv, dxv, acc[r]);
                }
            }
            std::array::from_fn(|r| _mm512_reduce_add_ps(acc[r]))
        }
    }

    /// One IQ1_S row against one Q8 token without a row buffer: per 64 weights one 8-way grid
    /// gather, one `dpbusd`; the per-32 offset `dl*(delta-1)` uses the token's 32-value sums.
    /// Same value as `unpack` + `dot_row` up to float summation order.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
    pub unsafe fn dot_iq1s_r<const R: usize>(rows: [*const u8; R], nb: usize, q: &[i8], d: &[f32], bs32: &[i16]) -> [f32; R] {
        unsafe {
            let grid = crate::iq_tables::IQ1S_GRID_U.as_ptr() as *const i64;
            let mut acc = [_mm512_setzero_ps(); R];
            let mut offv = [_mm256_setzero_ps(); R];
            let shv = _mm512_set_epi64(25, 22, 19, 16, 9, 6, 3, 0);
            let seven = _mm512_set1_epi64(7);
            let pidx: [__m512i; 4] = std::array::from_fn(|p| {
                let v: [i32; 16] = std::array::from_fn(|j| (2 * p + j / 8) as i32);
                _mm512_loadu_si512(v.as_ptr() as *const _)
            });
            for b in 0..nb {
              let bsv = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(bs32.as_ptr().add(8 * b) as *const _)));
              let dxv = _mm256_set1_ps(d[b]);
              let bsx = _mm256_mul_ps(bsv, dxv);
              let dxv512 = _mm512_set1_ps(d[b]);
              let xs: [__m512i; 4] = std::array::from_fn(|p| _mm512_loadu_si512(q.as_ptr().add(256 * b + 64 * p) as *const _));
              for r in 0..R {
                let blk = rows[r].add(50 * b);
                let dd = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(u16::from_le_bytes([*blk, *blk.add(1)]) as i32)));
                let qs = blk.add(2);
                let qh = blk.add(34);
                let q32 = _mm256_cvtepu16_epi32(_mm_loadu_si128(qh as *const _));
                let sc = _mm256_add_epi32(_mm256_slli_epi32::<1>(_mm256_and_si256(_mm256_srli_epi32::<12>(q32), _mm256_set1_epi32(7))), _mm256_set1_epi32(1));
                let dlv = _mm256_mul_ps(_mm256_cvtepi32_ps(sc), _mm256_set1_ps(dd));
                let neg = _mm256_cmpgt_epi32(_mm256_srli_epi32::<15>(q32), _mm256_setzero_si256());
                let m = _mm256_blendv_ps(_mm256_set1_ps(-0.875), _mm256_set1_ps(-1.125), _mm256_castsi256_ps(neg));
                offv[r] = _mm256_fmadd_ps(_mm256_mul_ps(dlv, m), bsx, offv[r]);
                let dl512 = _mm512_castps256_ps512(dlv);
                let mut bv = _mm512_setzero_ps();
                for p in 0..4 {
                    let hh = (qh.add(4 * p) as *const u32).read_unaligned();
                    let hv = _mm512_srlv_epi64(_mm512_set1_epi64(hh as i64), shv);
                    let ix = _mm512_or_si512(
                        _mm512_cvtepu8_epi64(_mm_loadl_epi64(qs.add(8 * p) as *const _)),
                        _mm512_slli_epi64::<8>(_mm512_and_si512(hv, seven)),
                    );
                    let c = _mm512_i64gather_epi64::<8>(ix, grid);
                    let s = _mm512_dpbusd_epi32(_mm512_setzero_si512(), c, xs[p]);
                    bv = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s), _mm512_permutexvar_ps(pidx[p], dl512), bv);
                }
                acc[r] = _mm512_fmadd_ps(bv, dxv512, acc[r]);
              }
            }
            std::array::from_fn(|r| {
                let o = _mm_add_ps(_mm256_castps256_ps128(offv[r]), _mm256_extractf128_ps::<1>(offv[r]));
                let o = _mm_add_ps(o, _mm_movehl_ps(o, o));
                let o = _mm_add_ss(o, _mm_shuffle_ps::<1>(o, o));
                _mm512_reduce_add_ps(acc[r]) + _mm_cvtss_f32(o)
            })
        }
    }

    /// `dot_iq1s_r` with the grid lookups read from rows pre-decoded by `decode_iq1s` (same
    /// integers, same arithmetic, so the same values); for many tokens per row.
    /// Original note: per 64 weights one 8-way grid
    /// gather, one `dpbusd`; the per-32 offset `dl*(delta-1)` uses the token's 32-value sums.
    /// Same value as `unpack` + `dot_row` up to float summation order.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
    pub unsafe fn dot_iq1s_rb<const R: usize>(cb: [*const __m512i; R], db: [*const __m256; R], nb: usize, q: &[i8], d: &[f32], bs32: &[i16]) -> [f32; R] {
        unsafe {
            let mut acc = [_mm512_setzero_ps(); R];
            let mut offv = [_mm256_setzero_ps(); R];
            let pidx: [__m512i; 4] = std::array::from_fn(|p| {
                let v: [i32; 16] = std::array::from_fn(|j| (2 * p + j / 8) as i32);
                _mm512_loadu_si512(v.as_ptr() as *const _)
            });
            for b in 0..nb {
              let bsv = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(bs32.as_ptr().add(8 * b) as *const _)));
              let dxv = _mm256_set1_ps(d[b]);
              let bsx = _mm256_mul_ps(bsv, dxv);
              let dxv512 = _mm512_set1_ps(d[b]);
              let xs: [__m512i; 4] = std::array::from_fn(|p| _mm512_loadu_si512(q.as_ptr().add(256 * b + 64 * p) as *const _));
              for r in 0..R {
                let dlv = _mm256_loadu_ps(db[r].add(2 * b) as *const f32);
                offv[r] = _mm256_fmadd_ps(_mm256_loadu_ps(db[r].add(2 * b + 1) as *const f32), bsx, offv[r]);
                let dl512 = _mm512_castps256_ps512(dlv);
                let mut bv = _mm512_setzero_ps();
                for p in 0..4 {
                    let c = _mm512_loadu_si512(cb[r].add(4 * b + p) as *const _);
                    let s = _mm512_dpbusd_epi32(_mm512_setzero_si512(), c, xs[p]);
                    bv = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s), _mm512_permutexvar_ps(pidx[p], dl512), bv);
                }
                acc[r] = _mm512_fmadd_ps(bv, dxv512, acc[r]);
              }
            }
            std::array::from_fn(|r| {
                let o = _mm_add_ps(_mm256_castps256_ps128(offv[r]), _mm256_extractf128_ps::<1>(offv[r]));
                let o = _mm_add_ps(o, _mm_movehl_ps(o, o));
                let o = _mm_add_ss(o, _mm_shuffle_ps::<1>(o, o));
                _mm512_reduce_add_ps(acc[r]) + _mm_cvtss_f32(o)
            })
        }
    }

    /// The 8-way grid lookups of one IQ1_S row: `4*nb` vectors of 64 signed weights.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
    pub unsafe fn decode_iq1s(row: *const u8, nb: usize, out: *mut __m512i, dl: *mut __m256) {
        unsafe {
            let grid = crate::iq_tables::IQ1S_GRID_U.as_ptr() as *const i64;
            let shv = _mm512_set_epi64(25, 22, 19, 16, 9, 6, 3, 0);
            let seven = _mm512_set1_epi64(7);
            for b in 0..nb {
                let blk = row.add(50 * b);
                let qs = blk.add(2);
                let qh = blk.add(34);
                // per-32 scales exactly as `dot_iq1s_r` computes them (dlv, dlv*m)
                let dd = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(u16::from_le_bytes([*blk, *blk.add(1)]) as i32)));
                let q32 = _mm256_cvtepu16_epi32(_mm_loadu_si128(qh as *const _));
                let sc = _mm256_add_epi32(_mm256_slli_epi32::<1>(_mm256_and_si256(_mm256_srli_epi32::<12>(q32), _mm256_set1_epi32(7))), _mm256_set1_epi32(1));
                let dlv = _mm256_mul_ps(_mm256_cvtepi32_ps(sc), _mm256_set1_ps(dd));
                let neg = _mm256_cmpgt_epi32(_mm256_srli_epi32::<15>(q32), _mm256_setzero_si256());
                let m = _mm256_blendv_ps(_mm256_set1_ps(-0.875), _mm256_set1_ps(-1.125), _mm256_castsi256_ps(neg));
                _mm256_storeu_ps(dl.add(2 * b) as *mut f32, dlv);
                _mm256_storeu_ps(dl.add(2 * b + 1) as *mut f32, _mm256_mul_ps(dlv, m));
                for p in 0..4 {
                    let hh = (qh.add(4 * p) as *const u32).read_unaligned();
                    let hv = _mm512_srlv_epi64(_mm512_set1_epi64(hh as i64), shv);
                    let ix = _mm512_or_si512(
                        _mm512_cvtepu8_epi64(_mm_loadl_epi64(qs.add(8 * p) as *const _)),
                        _mm512_slli_epi64::<8>(_mm512_and_si512(hv, seven)),
                    );
                    _mm512_storeu_si512(out.add(4 * b + p) as *mut _, _mm512_i64gather_epi64::<8>(ix, grid));
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub unsafe fn dot_row(us: &[Unp], q: &[i8], d: &[f32], bs16: &[i16]) -> f32 {
        unsafe {
            let mut acc = _mm512_setzero_ps();
            let idx: [__m512i; 4] = std::array::from_fn(|k| {
                let v: [i32; 16] = std::array::from_fn(|j| (4 * k + j / 4) as i32);
                _mm512_loadu_si512(v.as_ptr() as *const _)
            });
            for (b, u) in us.iter().enumerate() {
                let av = _mm512_loadu_ps(u.a.as_ptr());
                let mut blk = _mm512_mul_ps(
                    _mm512_loadu_ps(u.b.as_ptr()),
                    _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm256_loadu_si256(bs16.as_ptr().add(16 * b) as *const _))),
                );
                for k in 0..4 {
                    let c = _mm512_loadu_si512(u.c.as_ptr().add(64 * k) as *const _);
                    let x = _mm512_loadu_si512(q.as_ptr().add(256 * b + 64 * k) as *const _);
                    let s = _mm512_dpbusd_epi32(_mm512_setzero_si512(), c, x);
                    blk = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s), _mm512_permutexvar_ps(idx[k], av), blk);
                }
                acc = _mm512_fmadd_ps(blk, _mm512_set1_ps(d[b]), acc);
            }
            _mm512_reduce_add_ps(acc)
        }
    }
}

#[cfg(test)]
mod q5_0_tests {
    use super::*;
    const BLK: [u8; 44] = [0,32,59,175,109,27,122,145,80,57,115,233,227,230,169,184,242,130,114,96,120,3,102,161,205,204,1,112,193,110,77,182,178,136,102,31,163,224,177,244,25,36,221,252,];
    const WANT: [f32; 64] = [7.812500000e-02,7.812500000e-03,-1.250000000e-01,7.031250000e-02,2.343750000e-02,7.031250000e-02,-1.015625000e-01,-7.812500000e-02,7.031250000e-02,6.250000000e-02,1.562500000e-02,1.562500000e-02,-1.093750000e-01,0.000000000e+00,-6.250000000e-02,2.343750000e-02,5.468750000e-02,-5.468750000e-02,3.906250000e-02,2.343750000e-02,-7.031250000e-02,1.093750000e-01,1.093750000e-01,-1.562500000e-02,7.812500000e-02,8.593750000e-02,-7.812500000e-03,6.250000000e-02,5.468750000e-02,-7.812500000e-02,-7.031250000e-02,-1.250000000e-01,-1.054382324e-02,2.108764648e-02,-1.370697021e-01,-6.326293945e-02,1.476135254e-01,8.435058594e-02,-6.326293945e-02,-1.581573486e-01,1.370697021e-01,1.687011719e-01,-1.054382324e-02,-4.217529297e-02,7.380676270e-02,1.265258789e-01,-1.370697021e-01,-1.265258789e-01,-1.265258789e-01,1.054382324e-01,1.265258789e-01,5.271911621e-02,5.271911621e-02,8.435058594e-02,1.054382324e-01,1.581573486e-01,6.326293945e-02,2.108764648e-02,5.271911621e-02,1.054382324e-02,-1.054382324e-02,-2.108764648e-02,-1.370697021e-01,1.054382324e-02,];
    #[test]
    fn q5_0_dequant_matches_ggml() {
        let mut out = [0f32; 64];
        dequant_row(DType::Q5_0, &BLK, &mut out);
        assert_eq!(out, WANT);
    }
}
