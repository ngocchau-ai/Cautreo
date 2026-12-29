//! Expert weights re-laid for streaming from RAM ("EX" layouts), built at load time.
//!
//! The GGUF IQ formats store a grid index per 8 weights. Reading them back costs a table load per
//! 8 weights and a transpose per 32, so on AVX2 laptops the expert kernels run far below the
//! memory bandwidth. The EX layouts hold the *same* weight values (no re-quantisation) as plain
//! bit-packed codes in the order the kernel consumes them: tiles of 8 rows, one 256-bit vector =
//! 8 rows x 4 columns, so one `vpdpbusd` with a broadcast activation dword serves 8 rows.
//!
//! | source           | dtype  | codes                       | bytes per 256 weights | native |
//! |------------------|--------|-----------------------------|-----------------------|--------|
//! | IQ1_S            | `EX2`  | 2 bits (grid value + 1)     | 70                    | 50     |
//! | IQ2_XXS          | `EX3A` | 3 bits, one scale per 32    | 102                   | 66     |
//! | IQ2_XS           | `EX3B` | 3 bits, one scale per 16    | 106                   | 74     |
//! | IQ1_M            | `EX3C` | 3 bits, one scale per 16    | 106                   | 56     |
//!
//! | IQ1_S            | `ET3`  | base 3, five per byte       | 58                    | 50     |
//! | IQ2_XXS          | `EG8`  | grid index + 8 signs        | 70                    | 66     |
//! | IQ2_XS           | `EG9`  | grid index + 7 signs        | 74                    | 74     |
//!
//! | Q4_K             | `ED4`  | 4 bits                      | 148                   | 144    |
//! | Q5_K             | `ED5`  | 4 bits + 1 bit              | 180                   | 176    |
//!
//! The three before the K-quants are the compact set: about a quarter fewer bytes than the first, more
//! instructions per weight. They win where RAM bandwidth is the limit (dual-channel laptops) and
//! lose where the cores are; `Pack` holds the choice, which the model loader makes by timing both.
//!
//! Tile layout, per 256-column block: 8 x f16 `d` (one per row), then the scale nibbles (`8` bytes
//! hold two groups of 8 rows: low nibble = even group), then the codes: per 32 columns, 2 vectors
//! (2-bit) or 3 vectors (3-bit) of 32 bytes.
//!
//! The integer dots are exact; the f32 steps are defined by `dot_ref` and are the same in every
//! kernel, so AVX-VNNI, AVX2 and scalar give the same bits. They are not the same f32 steps as the
//! native IQ kernels (one scale per 32 values instead of an affine pair per 16), so results differ
//! from those in the last bits only.
use crate::iq::{unpack, Unp};
use crate::kquant::{XTok, QK};
use cautreo_tensor::{f16_to_f32, DType, WeightView};

/// Rows per tile.
pub const TILE: usize = 8;

/// The layout chosen for each native type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pack {
    pub iq1s: DType,
    pub iq2xxs: DType,
    pub iq2xs: DType,
}

/// Whether this CPU has a SIMD kernel for these layouts (AVX2). Elsewhere they fall back to the
/// scalar reference, which loses to the native kernels.
pub fn has_simd() -> bool {
    #[cfg(target_arch = "x86_64")]
    return std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

impl Pack {
    /// Least work per weight.
    pub const FAST: Pack = Pack { iq1s: DType::EX2, iq2xxs: DType::EX3A, iq2xs: DType::EX3B };
    /// Fewest bytes.
    pub const SMALL: Pack = Pack { iq1s: DType::ET3, iq2xxs: DType::EG8, iq2xs: DType::EG9 };

    /// The EX dtype that stores `d` without loss, if there is one.
    pub fn target(&self, d: DType) -> Option<DType> {
        match d {
            DType::IQ1S => Some(self.iq1s),
            DType::IQ2XXS => Some(self.iq2xxs),
            DType::IQ2XS => Some(self.iq2xs),
            DType::IQ1M => Some(DType::EX3C),
            DType::Q4K => Some(DType::ED4),
            DType::Q5K => Some(DType::ED5),
            _ => None,
        }
    }

    pub fn set(&mut self, d: DType, t: DType) {
        match d {
            DType::IQ1S => self.iq1s = t,
            DType::IQ2XXS => self.iq2xxs = t,
            DType::IQ2XS => self.iq2xs = t,
            _ => {}
        }
    }
}

pub const fn is_ex(d: DType) -> bool {
    matches!(d, DType::EX2 | DType::EX3A | DType::EX3B | DType::EX3C | DType::ET3 | DType::EG8 | DType::EG9 | DType::ED4 | DType::ED5)
}

/// Unsigned code values of the 3-bit layouts; `OFF` is subtracted after the dot.
const V2: [u8; 6] = [0, 18, 35, 51, 68, 86];
const OFF2: i32 = 43;
const V1M: [u8; 6] = [0, 2, 8, 10, 16, 18];
const OFF1M: i32 = 9;

fn table(dt: DType) -> ([u8; 6], i32) {
    if matches!(dt, DType::EX3C) { (V1M, OFF1M) } else { (V2, OFF2) }
}

const fn nibble_bytes(dt: DType) -> usize {
    if matches!(dt, DType::EX2 | DType::EX3A | DType::ET3 | DType::EG8) { 32 } else { 64 }
}
/// Code bytes per 32 columns of a tile (`ET3`: 13 vectors of 32 bytes per 256 columns instead).
const fn code_bytes(dt: DType) -> usize {
    if matches!(dt, DType::EX2 | DType::EG8 | DType::EG9 | DType::ET3) { 64 } else { 96 }
}
const fn ternary(dt: DType) -> bool {
    matches!(dt, DType::EX2 | DType::ET3)
}
/// Row held by qword lane `l` of half `h` in the grid layouts (chosen so that one `vphaddd`
/// of the two halves gives rows 0..8 in lane order).
const GROW: [[usize; 4]; 2] = [[0, 1, 4, 5], [2, 3, 6, 7]];
/// K-quant tile-block header: 8 x f16 d, 8 x f16 dmin, 8 x 8 u8 scales (group-major), 4 x 8 pairs
/// of u8 mins (groups 2p and 2p + 1 side by side).
const KH: usize = 16 + 16 + 64 + 64;

/// Bytes of one tile (8 rows) x 256 columns.
pub const fn tile_block(dt: DType) -> usize {
    match dt {
        DType::ED4 => return KH + 8 * 128,
        DType::ED5 => return KH + 8 * 160,
        _ => {}
    }
    16 + nibble_bytes(dt) + if matches!(dt, DType::ET3) { 13 * 32 } else { 8 * code_bytes(dt) }
}

/// Repacks a whole `rows x cols` matrix (rows a multiple of 8, cols of 256). Fails, leaving `out`
/// unspecified, when a weight value is not one the EX codes can hold.
pub fn repack(src: &WeightView<'_>, dt: DType, out: &mut [u8]) -> Result<(), String> {
    if ![Pack::FAST, Pack::SMALL].iter().any(|p| p.target(src.dtype) == Some(dt)) {
        return Err(format!("{:?} does not hold {:?}", dt, src.dtype));
    }
    if !src.rows.is_multiple_of(TILE) || !src.cols.is_multiple_of(QK) {
        return Err("EX layout needs rows % 8 == 0 and cols % 256 == 0".into());
    }
    let (nb, sb, tb) = (src.cols / QK, src.dtype.block_bytes(), tile_block(dt));
    if out.len() != src.rows / TILE * nb * tb {
        return Err("EX output size".into());
    }
    if matches!(dt, DType::ED4 | DType::ED5) {
        repack_k(src, dt, out);
        return Ok(());
    }
    let mut u = Unp::default();
    let (tab, off) = table(dt);
    let mut inv = [255u8; 256];
    for (i, v) in tab.iter().enumerate() {
        // `unpack` codes: 64 + value for IQ2, value + 9 for IQ1_M
        let c = if dt == DType::EX3C { *v as i32 } else { *v as i32 - off + 64 };
        inv[c as usize] = i as u8;
    }
    for t in 0..src.rows / TILE {
        for b in 0..nb {
            let o = &mut out[(t * nb + b) * tb..(t * nb + b + 1) * tb];
            o.fill(0);
            // codes[ib][v][byte]: 8 vectors of 32 codes per 32 columns
            let mut codes = [[[0u8; 32]; 8]; 8];
            for r in 0..TILE {
                let blk = &src.row(t * TILE + r)[b * sb..(b + 1) * sb];
                unpack(src.dtype, blk, &mut u);
                let (d, nib) = scales(src.dtype, blk);
                o[2 * r..2 * r + 2].copy_from_slice(&d.to_le_bytes());
                for (g, n) in nib.iter().take(if nibble_bytes(dt) == 32 { 8 } else { 16 }).enumerate() {
                    o[16 + g / 2 * 8 + r] |= n << (4 * (g % 2));
                }
                if matches!(dt, DType::EG8 | DType::EG9) {
                    let h = GROW.iter().position(|g| g.contains(&r)).unwrap_or(0);
                    let l = GROW[h].iter().position(|x| *x == r).unwrap_or(0);
                    for ib in 0..8 {
                        for j in 0..4 {
                            // vector v = 2 * j + h of this 32-column group, qword lane l
                            let p = 16 + nibble_bytes(dt) + ib * 64 + (2 * j + h) * 8;
                            if dt == DType::EG8 {
                                let (g, s) = (blk[2 + 8 * ib + j], u32::from_le_bytes([blk[6 + 8 * ib], blk[7 + 8 * ib], blk[8 + 8 * ib], blk[9 + 8 * ib]]));
                                o[p + l] = g;
                                o[p + 4 + l] = crate::iq_tables::KSIGNS_IQ2XS[((s >> (7 * j)) & 127) as usize];
                            } else {
                                o[p + 2 * l..p + 2 * l + 2].copy_from_slice(&blk[2 + 8 * ib + 2 * j..4 + 8 * ib + 2 * j]);
                            }
                        }
                    }
                    continue;
                }
                for (i, c) in u.c.iter().enumerate() {
                    let code = if ternary(dt) { *c } else { inv[*c as usize] };
                    if code > if ternary(dt) { 2 } else { 5 } {
                        return Err(format!("{:?}: weight code {c} has no EX code", src.dtype));
                    }
                    codes[i / 32][i % 32 / 4][4 * r + i % 4] = code;
                }
            }
            let cb = code_bytes(dt);
            let c0 = 16 + nibble_bytes(dt);
            if matches!(dt, DType::EG8 | DType::EG9) {
                continue;
            }
            if dt == DType::ET3 {
                // vectors 5k..5k+5 of the block share 32 bytes; first vector = top digit;
                // y = ceil(v * 256 / 243) gives digit = (3 * y) >> 8, y *= 3 (mod 256, never 0);
                // stored as y - 1, which makes the kernel's rounding-up averages exact
                for (i, q) in o[c0..].iter_mut().enumerate() {
                    let v = (0..5).fold(0u32, |a, j| {
                        let k = i / 32 * 5 + j;
                        a * 3 + if k < 64 { codes[k / 8][k % 8][i % 32] as u32 } else { 0 }
                    });
                    *q = ((v * 256).div_ceil(243).max(1) - 1) as u8;
                }
                continue;
            }
            for (ib, c) in codes.iter().enumerate() {
                let p = &mut o[c0 + ib * cb..c0 + (ib + 1) * cb];
                for i in 0..32 {
                    if dt == DType::EX2 {
                        p[i] = c[0][i] | c[1][i] << 2 | c[2][i] << 4 | c[3][i] << 6;
                        p[32 + i] = c[4][i] | c[5][i] << 2 | c[6][i] << 4 | c[7][i] << 6;
                    } else {
                        p[i] = c[0][i] | c[1][i] << 3 | (c[2][i] & 3) << 6;
                        p[32 + i] = c[3][i] | c[4][i] << 3 | (c[5][i] & 3) << 6;
                        p[64 + i] = c[6][i] | c[7][i] << 3 | (c[2][i] >> 2) << 6 | (c[5][i] >> 2) << 7;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Q4_K / Q5_K rows into `ED4` / `ED5` tiles. Codes, per 32 columns: 8 vectors `c0..c7` (8 rows x
/// 4 columns) as 4 vectors `c[2k] | c[2k + 1] << 4`, then for Q5_K one vector whose bit `v` is the
/// fifth bit of `c[v]`.
fn repack_k(src: &WeightView<'_>, dt: DType, out: &mut [u8]) {
    let five = dt == DType::ED5;
    let (nb, sb, tb, cb) = (src.cols / QK, src.dtype.block_bytes(), tile_block(dt), if five { 160 } else { 128 });
    let mut u = [0u8; QK];
    for t in 0..src.rows / TILE {
        for b in 0..nb {
            let o = &mut out[(t * nb + b) * tb..(t * nb + b + 1) * tb];
            o.fill(0);
            for r in 0..TILE {
                let blk = &src.row(t * TILE + r)[b * sb..(b + 1) * sb];
                if five {
                    cautreo_tensor::kquant::q5k_codes(blk, &mut u);
                } else {
                    for (i, v) in u.iter_mut().enumerate() {
                        let q = blk[16 + 32 * (i / 64) + i % 32];
                        *v = if i / 32 % 2 == 0 { q & 15 } else { q >> 4 };
                    }
                }
                o[2 * r..2 * r + 2].copy_from_slice(&blk[..2]);
                o[16 + 2 * r..18 + 2 * r].copy_from_slice(&blk[2..4]);
                for j in 0..8 {
                    let (s, m) = cautreo_tensor::kquant::scale_min_k4(j, &blk[4..16]);
                    o[32 + 8 * j + r] = s as u8;
                    o[96 + 16 * (j / 2) + 2 * r + j % 2] = m as u8;
                }
                for (i, &c) in u.iter().enumerate() {
                    let (ib, v, at) = (i / 32, i % 32 / 4, 4 * r + i % 4);
                    let p = KH + ib * cb;
                    o[p + 32 * (v / 2) + at] |= (c & 15) << (4 * (v % 2));
                    if five {
                        o[p + 128 + at] |= (c >> 4) << v;
                    }
                }
            }
        }
    }
}

/// Scalar reference for `ED4` / `ED5`: the same steps as `kquant`'s Q4_K / Q5_K reference, so the
/// same bits.
fn dot_ref_k(dt: DType, tile: &[u8], nb: usize, r: usize, x: &XTok<'_>) -> f32 {
    let (tb, cb) = (tile_block(dt), if dt == DType::ED5 { 160 } else { 128 });
    let mut f = 0f32;
    for b in 0..nb {
        let o = &tile[b * tb..(b + 1) * tb];
        let h = |i: usize| f16_to_f32(u16::from_le_bytes([o[i], o[i + 1]]));
        let (mut a, mut m) = (0i32, 0i32);
        for j in 0..8 {
            let p = &o[KH + j * cb..];
            let s: i32 = (0..32)
                .map(|i| {
                    let (v, at) = (i / 4, 4 * r + i % 4);
                    let mut c = (p[32 * (v / 2) + at] >> (4 * (v % 2))) & 15;
                    if dt == DType::ED5 {
                        c |= ((p[128 + at] >> v) & 1) << 4;
                    }
                    c as i32 * x.q[256 * b + 32 * j + i] as i32
                })
                .sum();
            a += o[32 + 8 * j + r] as i32 * s;
            m += o[96 + 16 * (j / 2) + 2 * r + j % 2] as i32 * x.bs32[8 * b + j] as i32;
        }
        let fb = (a as f32).mul_add(h(2 * r), (-(m as f32)).mul_add(h(16 + 2 * r), 0.0));
        f = fb.mul_add(x.d[b], f);
    }
    f
}

/// f16 `d` and the scale nibbles of one native block: value scale = d * (2*(n & 7) + 1) for the
/// IQ1 types (bit 3 of IQ1_S = sign of the 1/8 shift) and d * (2*n + 1) / 8 for the IQ2 types.
fn scales(dt: DType, blk: &[u8]) -> (u16, [u8; 16]) {
    let w = |i: usize| u16::from_le_bytes([blk[i], blk[i + 1]]);
    let mut n = [0u8; 16];
    match dt {
        DType::IQ1S => {
            for ib in 0..8 {
                n[ib] = (w(34 + 2 * ib) >> 12) as u8;
            }
            (w(0), n)
        }
        DType::IQ2XXS => {
            for ib in 0..8 {
                n[ib] = blk[2 + 8 * ib + 7] >> 4;
            }
            (w(0), n)
        }
        DType::IQ2XS => {
            for ib in 0..8 {
                n[2 * ib] = blk[66 + ib] & 15;
                n[2 * ib + 1] = blk[66 + ib] >> 4;
            }
            (w(0), n)
        }
        _ => {
            let s = [w(48), w(50), w(52), w(54)];
            for ib in 0..8 {
                n[2 * ib] = ((s[ib / 2] >> (6 * (ib % 2))) & 7) as u8;
                n[2 * ib + 1] = ((s[ib / 2] >> (6 * (ib % 2) + 3)) & 7) as u8;
            }
            ((s[0] >> 12) | ((s[1] >> 8) & 0xf0) | ((s[2] >> 4) & 0xf00) | (s[3] & 0xf000), n)
        }
    }
}

/// Scalar reference: lane `r` of one tile against one token.
fn dot_ref(dt: DType, tile: &[u8], nb: usize, r: usize, x: &XTok<'_>) -> f32 {
    if matches!(dt, DType::ED4 | DType::ED5) {
        return dot_ref_k(dt, tile, nb, r, x);
    }
    let (tab, off) = table(dt);
    let (tb, cb, c0) = (tile_block(dt), code_bytes(dt), 16 + nibble_bytes(dt));
    let per16 = nibble_bytes(dt) == 64;
    let mut acc = 0f32;
    for b in 0..nb {
        let o = &tile[b * tb..(b + 1) * tb];
        let d = f16_to_f32(u16::from_le_bytes([o[2 * r], o[2 * r + 1]]));
        let mut f = 0f32;
        for ib in 0..8 {
            let p = if dt == DType::ET3 { o } else { &o[c0 + ib * cb..] };
            let code = |v: usize, i: usize| -> i32 {
                if matches!(dt, DType::EG8 | DType::EG9) {
                    // v = 4-column group, i = 4 * r + c
                    let (h, l) = (0..2).flat_map(|h| (0..4).map(move |l| (h, l))).find(|&(h, l)| GROW[h][l] == i / 4).unwrap_or((0, 0));
                    let q = &p[(2 * (v / 2) + h) * 8..];
                    let (g, s) = if dt == DType::EG8 {
                        (crate::iq_tables::IQ2XXS_GRID[q[l] as usize], q[4 + l])
                    } else {
                        let w = u16::from_le_bytes([q[2 * l], q[2 * l + 1]]) as usize;
                        (cautreo_tensor::iq::IQ2XS_GRID[w & 511], crate::iq_tables::KSIGNS_IQ2XS[w >> 9])
                    };
                    let j = 4 * (v % 2) + i % 4;
                    let m = g.to_le_bytes()[j] as i32;
                    return off + if s >> j & 1 != 0 { -m } else { m };
                }
                if dt == DType::ET3 {
                    let k = 8 * ib + v;
                    let mut b = o[c0 + k / 5 * 32 + i] + 1;
                    for _ in 0..k % 5 {
                        b = b.wrapping_mul(3);
                    }
                    return (b as i32 * 3) >> 8;
                }
                if dt == DType::EX2 {
                    ((p[32 * (v / 4) + i] >> (2 * (v % 4))) & 3) as i32
                } else {
                    let k = match v {
                        0 => p[i] & 7,
                        1 => (p[i] >> 3) & 7,
                        2 => (p[i] >> 6) | ((p[64 + i] >> 4) & 4),
                        3 => p[32 + i] & 7,
                        4 => (p[32 + i] >> 3) & 7,
                        5 => (p[32 + i] >> 6) | ((p[64 + i] >> 5) & 4),
                        6 => p[64 + i] & 7,
                        _ => (p[64 + i] >> 3) & 7,
                    };
                    tab[k as usize] as i32
                }
            };
            let sum = |v0: usize, v1: usize| -> i32 {
                (v0..v1).map(|v| (0..4).map(|c| code(v, 4 * r + c) * x.q[256 * b + 32 * ib + 4 * v + c] as i32).sum::<i32>()).sum()
            };
            let nib = |g: usize| (o[16 + g / 2 * 8 + r] >> (4 * (g % 2))) & 15;
            if ternary(dt) {
                let n = nib(ib);
                let bs = x.bs32[8 * b + ib] as f32;
                // grid + 1 - (1 -+ 1/8): the shift is folded into the activation-sum term
                let k = if n & 8 != 0 { -1.125 } else { -0.875 };
                let s = (2 * (n & 7) + 1) as f32;
                f = bs.mul_add(k, sum(0, 8) as f32).mul_add(s, f);
            } else if !per16 {
                let s = (2 * nib(ib) + 1) as f32;
                f = ((sum(0, 8) - off * x.bs32[8 * b + ib] as i32) as f32).mul_add(s, f);
            } else {
                for h in 0..2 {
                    let s = (2 * nib(2 * ib + h) + 1) as f32;
                    f = ((sum(4 * h, 4 * h + 4) - off * x.bs16[16 * b + 2 * ib + h] as i32) as f32).mul_add(s, f);
                }
            }
        }
        let dx = if ternary(dt) { x.d[b] } else { x.d[b] * 0.125 };
        acc = (f * d).mul_add(dx, acc);
    }
    acc
}

/// 0 = scalar, 1 = AVX2, 2 = AVX-VNNI.
fn level() -> u8 {
    static L: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *L.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") {
            let v = is_x86_feature_detected!("avxvnni") && std::env::var("CAUTREO_AVXVNNI").as_deref() != Ok("0");
            return if v { 2 } else { 1 };
        }
        0
    })
}

/// `ys[t * ld + r] = row r of w . token t`, for an EX view of whole tiles.
///
/// # Safety
/// `ys` must be valid for writes at every `t * ld + r`, `t < xs.len()`, `r < w.rows`.
pub(crate) unsafe fn matmul(w: &WeightView<'_>, xs: &[XTok<'_>], ys: *mut f32, ld: usize, force_ref: bool) {
    assert!(is_ex(w.dtype) && w.rows.is_multiple_of(TILE), "EX views are whole 8-row tiles");
    let nb = w.cols / QK;
    let tb = nb * tile_block(w.dtype);
    assert_eq!(w.bytes.len(), w.rows / TILE * tb);
    let lv = if force_ref { 0 } else { level() };
    for t in 0..w.rows / TILE {
        let tile = &w.bytes[t * tb..(t + 1) * tb];
        #[cfg(target_arch = "x86_64")]
        if lv > 0 {
            let mut i = 0;
            while i < xs.len() {
                let g = (xs.len() - i).min(4);
                // SAFETY: features checked by `level`; the tile holds nb blocks, tokens nb blocks,
                // and rows t*8..t*8+8 of tokens i..i+g are writable (caller contract).
                unsafe {
                    let y = ys.add(i * ld + t * TILE);
                    macro_rules! go {
                        ($g:literal) => {
                            if lv == 2 { x86::tile_vnni::<$g>(w.dtype, tile.as_ptr(), nb, &xs[i..], y, ld) } else { x86::tile_avx2::<$g>(w.dtype, tile.as_ptr(), nb, &xs[i..], y, ld) }
                        };
                    }
                    match g {
                        1 => go!(1),
                        2 => go!(2),
                        3 => go!(3),
                        _ => go!(4),
                    }
                }
                i += g;
            }
            continue;
        }
        let _ = lv;
        for (i, x) in xs.iter().enumerate() {
            for r in 0..TILE {
                // SAFETY: caller contract.
                unsafe { *ys.add(i * ld + t * TILE + r) = dot_ref(w.dtype, tile, nb, r, x) };
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn dp<const VNNI: bool>(s: __m256i, u: __m256i, x: __m256i) -> __m256i {
        // SAFETY: inlined into functions that enable the features used.
        unsafe {
            if VNNI {
                _mm256_dpbusd_avx_epi32(s, u, x)
            } else {
                // codes <= 86, |x| <= 127: 2 * 86 * 127 fits i16, no saturation
                _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_maddubs_epi16(u, x), _mm256_set1_epi16(1)))
            }
        }
    }

    #[inline(always)]
    unsafe fn tile<const G: usize, const VNNI: bool>(dt: DType, tile: *const u8, nb: usize, xs: &[XTok<'_>], ys: *mut f32, ld: usize) {
        match dt {
            // SAFETY: forwarded contract.
            DType::EX2 => unsafe { body::<G, VNNI, true, false>(dt, tile, nb, xs, ys, ld) },
            DType::EX3A => unsafe { body::<G, VNNI, false, false>(dt, tile, nb, xs, ys, ld) },
            DType::ED4 => unsafe { body_k::<G, VNNI, false>(tile, nb, xs, ys, ld) },
            DType::ED5 => unsafe { body_k::<G, VNNI, true>(tile, nb, xs, ys, ld) },
            DType::ET3 => unsafe { body_t3::<G, VNNI>(dt, tile, nb, xs, ys, ld) },
            DType::EG8 => unsafe { body_grid::<G, VNNI, false>(dt, tile, nb, xs, ys, ld) },
            DType::EG9 => unsafe { body_grid::<G, VNNI, true>(dt, tile, nb, xs, ys, ld) },
            _ => unsafe { body::<G, VNNI, false, true>(dt, tile, nb, xs, ys, ld) },
        }
    }

    #[target_feature(enable = "avx2,fma,f16c,avxvnni")]
    pub(super) unsafe fn tile_vnni<const G: usize>(dt: DType, t: *const u8, nb: usize, xs: &[XTok<'_>], ys: *mut f32, ld: usize) {
        // SAFETY: forwarded contract.
        unsafe { tile::<G, true>(dt, t, nb, xs, ys, ld) }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn tile_avx2<const G: usize>(dt: DType, t: *const u8, nb: usize, xs: &[XTok<'_>], ys: *mut f32, ld: usize) {
        // SAFETY: forwarded contract.
        unsafe { tile::<G, false>(dt, t, nb, xs, ys, ld) }
    }

    /// `ED4` / `ED5`.
    #[inline(always)]
    #[allow(clippy::needless_range_loop)]
    unsafe fn body_k<const G: usize, const VNNI: bool, const FIVE: bool>(tile: *const u8, nb: usize, xs: &[XTok<'_>], ys: *mut f32, ld: usize) {
        // SAFETY: as for `body`.
        unsafe {
            let cb = if FIVE { 160 } else { 128 };
            let tb = KH + 8 * cb;
            let (m15, b16) = (_mm256_set1_epi8(15), _mm256_set1_epi8(16));
            let mut acc = [_mm256_setzero_ps(); G];
            for b in 0..nb {
                let o = tile.add(b * tb);
                let mut a = [_mm256_setzero_si256(); G];
                for j in 0..8 {
                    let p = o.add(KH + j * cb);
                    _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(2048) as *const i8);
                    _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(2048 + 64) as *const i8);
                    let mut s = [_mm256_setzero_si256(); G];
                    let hb = if FIVE { _mm256_loadu_si256(p.add(128) as *const __m256i) } else { _mm256_setzero_si256() };
                    macro_rules! pair {
                        ($k:literal, $lo:expr, $hi:expr) => {
                            let c = _mm256_loadu_si256(p.add(32 * $k) as *const __m256i);
                            let (mut c0, mut c1) = (_mm256_and_si256(c, m15), _mm256_and_si256(_mm256_srli_epi16::<4>(c), m15));
                            if FIVE {
                                c0 = _mm256_or_si256(c0, _mm256_and_si256($lo, b16));
                                c1 = _mm256_or_si256(c1, _mm256_and_si256($hi, b16));
                            }
                            for t in 0..G {
                                let q = xs.get_unchecked(t).q.as_ptr().add(256 * b + 32 * j + 8 * $k) as *const i32;
                                s[t] = dp::<VNNI>(s[t], c0, _mm256_set1_epi32(q.read_unaligned()));
                                s[t] = dp::<VNNI>(s[t], c1, _mm256_set1_epi32(q.add(1).read_unaligned()));
                            }
                        };
                    }
                    pair!(0, _mm256_slli_epi16::<4>(hb), _mm256_slli_epi16::<3>(hb));
                    pair!(1, _mm256_slli_epi16::<2>(hb), _mm256_slli_epi16::<1>(hb));
                    pair!(2, hb, _mm256_srli_epi16::<1>(hb));
                    pair!(3, _mm256_srli_epi16::<2>(hb), _mm256_srli_epi16::<3>(hb));
                    let sc = _mm256_cvtepu8_epi32(_mm_loadl_epi64(o.add(32 + 8 * j) as *const __m128i));
                    for t in 0..G {
                        a[t] = _mm256_add_epi32(a[t], _mm256_mullo_epi32(s[t], sc));
                    }
                }
                let mp: [__m256i; 4] = std::array::from_fn(|k| _mm256_cvtepu8_epi16(_mm_loadu_si128(o.add(96 + 16 * k) as *const __m128i)));
                let d = _mm256_cvtph_ps(_mm_loadu_si128(o as *const __m128i));
                let dm = _mm256_cvtph_ps(_mm_loadu_si128(o.add(16) as *const __m128i));
                for t in 0..G {
                    let x = xs.get_unchecked(t);
                    let bs = x.bs32.as_ptr().add(8 * b) as *const i32;
                    let mut m = _mm256_setzero_si256();
                    for k in 0..4 {
                        m = _mm256_add_epi32(m, _mm256_madd_epi16(mp[k], _mm256_set1_epi32(bs.add(k).read_unaligned())));
                    }
                    let neg = _mm256_xor_ps(_mm256_cvtepi32_ps(m), _mm256_set1_ps(-0.0));
                    let mt = _mm256_fmadd_ps(neg, dm, _mm256_setzero_ps());
                    let fb = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a[t]), d, mt);
                    acc[t] = _mm256_fmadd_ps(fb, _mm256_set1_ps(*x.d.get_unchecked(b)), acc[t]);
                }
            }
            for t in 0..G {
                _mm256_storeu_ps(ys.add(t * ld), acc[t]);
            }
        }
    }

    /// `ET3`: base-3 digits, five vectors of 8 rows x 4 columns per 32 bytes.
    #[inline(always)]
    #[allow(clippy::needless_range_loop)]
    unsafe fn body_t3<const G: usize, const VNNI: bool>(dt: DType, tile: *const u8, nb: usize, xs: &[XTok<'_>], ys: *mut f32, ld: usize) {
        // SAFETY: as for `body`.
        unsafe {
            let (tb, c0) = (tile_block(dt), 16 + nibble_bytes(dt));
            let (m3, n7, one, zero) = (_mm256_set1_epi8(3), _mm256_set1_epi32(7), _mm256_set1_epi32(1), _mm256_setzero_si256());
            let two = _mm256_set1_epi8(2);
            let mut buf = [zero; 65];
            let (k0, k1) = (_mm256_set1_ps(-0.875), _mm256_set1_ps(-1.125));
            let mut acc = [_mm256_setzero_ps(); G];
            for b in 0..nb {
                let o = tile.add(b * tb);
                let mut f = [_mm256_setzero_ps(); G];
                // decode the block first (2 KB, stays in L1), then the plain 8 x 8 dot loops
                for i in 0..13 {
                    let p = o.add(c0 + 32 * i);
                    if i % 2 == 0 {
                        _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(1408) as *const i8);
                    }
                    let mut z = _mm256_loadu_si256(p as *const __m256i); // y - 1
                    macro_rules! digit {
                        ($j:literal) => {
                            // digit = (3 * y) >> 8 = avg(z, avg(z, 0)) >> 6 (checked for every y in the test)
                            let a = _mm256_avg_epu8(z, _mm256_avg_epu8(z, zero));
                            _mm256_store_si256(buf.as_mut_ptr().add(5 * i + $j), _mm256_and_si256(_mm256_srli_epi16::<6>(a), m3));
                        };
                    }
                    macro_rules! next {
                        () => {
                            z = _mm256_add_epi8(_mm256_add_epi8(z, two), _mm256_add_epi8(z, z));
                        };
                    }
                    digit!(0);
                    next!();
                    digit!(1);
                    next!();
                    digit!(2);
                    next!();
                    digit!(3);
                    if i < 12 {
                        next!();
                        digit!(4);
                    }
                }
                for ib in 0..8 {
                    let mut s = [zero; G];
                    for v in 0..8 {
                        let c = _mm256_load_si256(buf.as_ptr().add(8 * ib + v));
                        for t in 0..G {
                            let x = _mm256_set1_epi32((xs.get_unchecked(t).q.as_ptr().add(256 * b + 32 * ib + 4 * v) as *const i32).read_unaligned());
                            s[t] = dp::<VNNI>(s[t], c, x);
                        }
                    }
                    let raw = _mm256_cvtepu8_epi32(_mm_loadl_epi64(o.add(16 + ib / 2 * 8) as *const __m128i));
                    let n = if ib % 2 == 0 { raw } else { _mm256_srli_epi32::<4>(raw) };
                    let sf = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_slli_epi32::<1>(_mm256_and_si256(n, n7)), one));
                    let kk = _mm256_blendv_ps(k0, k1, _mm256_castsi256_ps(_mm256_slli_epi32::<28>(n)));
                    for t in 0..G {
                        let bs = _mm256_set1_ps(*xs.get_unchecked(t).bs32.get_unchecked(8 * b + ib) as f32);
                        f[t] = _mm256_fmadd_ps(_mm256_fmadd_ps(bs, kk, _mm256_cvtepi32_ps(s[t])), sf, f[t]);
                    }
                }
                let d = _mm256_cvtph_ps(_mm_loadu_si128(o as *const __m128i));
                for t in 0..G {
                    acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(f[t], d), _mm256_set1_ps(*xs.get_unchecked(t).d.get_unchecked(b)), acc[t]);
                }
            }
            for t in 0..G {
                _mm256_storeu_ps(ys.add(t * ld), acc[t]);
            }
        }
    }

    /// `EG8` / `EG9`: one vector = 4 rows x 8 columns, magnitudes from the IQ2 grid (four 8-byte
    /// loads, no gather), signs from a bit mask; two halves of 4 rows joined by `vphaddd`.
    #[inline(always)]
    #[allow(clippy::needless_range_loop)]
    unsafe fn body_grid<const G: usize, const VNNI: bool, const XS: bool>(dt: DType, tile: *const u8, nb: usize, xs: &[XTok<'_>], ys: *mut f32, ld: usize) {
        // SAFETY: as for `body`; grid indices are 8 or 9 bits wide, the tables hold 256 / 512.
        unsafe {
            let (tb, c0) = (tile_block(dt), 16 + nibble_bytes(dt));
            let grid = if XS { cautreo_tensor::iq::IQ2XS_GRID.as_ptr() } else { crate::iq_tables::IQ2XXS_GRID.as_ptr() } as *const u64;
            let (mut wi, mut ws) = ([_mm256_setzero_si256(); 2], _mm256_setzero_si256());
            let (m511, lo4) = (_mm256_set1_epi16(511), _mm256_set1_epi8(15));
            let par = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0));
            let (n15, one, off) = (_mm256_set1_epi32(15), _mm256_set1_epi32(1), _mm256_set1_epi8(OFF2 as i8));
            let spread = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
            let bits = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
            let mut acc = [_mm256_setzero_ps(); G];
            for b in 0..nb {
                let o = tile.add(b * tb);
                let mut f = [_mm256_setzero_ps(); G];
                for ib in 0..8 {
                    let p = o.add(c0 + ib * 64);
                    _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(1152) as *const i8);
                    let mut s = [[_mm256_setzero_si256(); 2]; G];
                    if XS {
                        let (w0, w1) = (_mm256_loadu_si256(p as *const __m256i), _mm256_loadu_si256(p.add(32) as *const __m256i));
                        _mm256_store_si256(wi.as_mut_ptr(), _mm256_and_si256(w0, m511));
                        _mm256_store_si256(wi.as_mut_ptr().add(1), _mm256_and_si256(w1, m511));
                        // the 8th sign is the parity of the other seven
                        let s7 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(_mm256_srli_epi16::<9>(w0), _mm256_srli_epi16::<9>(w1)));
                        let p1 = _mm256_shuffle_epi8(par, _mm256_and_si256(s7, lo4));
                        let p2 = _mm256_shuffle_epi8(par, _mm256_and_si256(_mm256_srli_epi16::<4>(s7), lo4));
                        _mm256_store_si256(&mut ws, _mm256_or_si256(s7, _mm256_xor_si256(p1, p2)));
                    }
                    macro_rules! fin {
                        ($g:expr) => {{
                            let g: usize = $g;
                        let raw = _mm256_cvtepu8_epi32(_mm_loadl_epi64(o.add(16 + g / 2 * 8) as *const __m128i));
                        let n = if g % 2 == 0 { raw } else { _mm256_srli_epi32::<4>(raw) };
                        let sf = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_slli_epi32::<1>(_mm256_and_si256(n, n15)), one));
                        for t in 0..G {
                            let x = xs.get_unchecked(t);
                            let bs = if XS { *x.bs16.get_unchecked(16 * b + g) } else { *x.bs32.get_unchecked(8 * b + g) } as i32;
                            let v = _mm256_sub_epi32(_mm256_hadd_epi32(s[t][0], s[t][1]), _mm256_set1_epi32(OFF2 * bs));
                            f[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(v), sf, f[t]);
                        }
                    }};
                    }
                    for j in 0..4 {
                        for h in 0..2 {
                            let q = p.add((2 * j + h) * 8);
                            let (g, sg) = if XS {
                                let w = (wi.as_ptr() as *const u16).add(4 * (2 * j + h));
                                let sg = (&ws as *const __m256i as *const i32).add(2 * j + h);
                                // volatile: LLVM would turn these reloads into slow lane extracts
                                ([w.read_volatile() as usize, w.add(1).read_volatile() as usize, w.add(2).read_volatile() as usize, w.add(3).read_volatile() as usize], _mm256_set1_epi32(sg.read_volatile()))
                            } else {
                                ([*q as usize, *q.add(1) as usize, *q.add(2) as usize, *q.add(3) as usize], _mm256_set1_epi32((q.add(4) as *const i32).read_unaligned()))
                            };
                            let lo = _mm_castpd_si128(_mm_loadh_pd(_mm_load_sd(grid.add(g[0]) as *const f64), grid.add(g[1]) as *const f64));
                            let hi = _mm_castpd_si128(_mm_loadh_pd(_mm_load_sd(grid.add(g[2]) as *const f64), grid.add(g[3]) as *const f64));
                            let mag = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
                            let m = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(sg, spread), bits), bits);
                            // OFF2 + (sign ? -mag : mag)
                            let c = _mm256_sub_epi8(_mm256_add_epi8(off, _mm256_xor_si256(mag, m)), m);
                            for t in 0..G {
                                let x = _mm256_set1_epi64x((xs.get_unchecked(t).q.as_ptr().add(256 * b + 32 * ib + 8 * j) as *const i64).read_unaligned());
                                s[t][h] = dp::<VNNI>(s[t][h], c, x);
                            }
                        }
                        if XS && j == 1 {
                            fin!(2 * ib);
                            s = [[_mm256_setzero_si256(); 2]; G];
                        }
                    }
                    fin!(if XS { 2 * ib + 1 } else { ib });
                }
                let d = _mm256_cvtph_ps(_mm_loadu_si128(o as *const __m128i));
                for t in 0..G {
                    acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(f[t], d), _mm256_set1_ps(*xs.get_unchecked(t).d.get_unchecked(b) * 0.125), acc[t]);
                }
            }
            for t in 0..G {
                _mm256_storeu_ps(ys.add(t * ld), acc[t]);
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::needless_range_loop)]
    unsafe fn body<const G: usize, const VNNI: bool, const TWO: bool, const P16: bool>(dt: DType, tile: *const u8, nb: usize, xs: &[XTok<'_>], ys: *mut f32, ld: usize) {
        // SAFETY: all loads stay inside the tile (nb blocks) and the tokens (nb blocks); features
        // are enabled by the callers.
        unsafe {
            let (tb, cb, c0) = (tile_block(dt), code_bytes(dt), 16 + nibble_bytes(dt));
            let (tab, off) = table(dt);
            let lut = {
                let mut l = [0u8; 16];
                l[..6].copy_from_slice(&tab);
                l[8..14].copy_from_slice(&tab);
                _mm256_broadcastsi128_si256(_mm_loadu_si128(l.as_ptr() as *const __m128i))
            };
            let m7 = _mm256_set1_epi8(7);
            let m3 = _mm256_set1_epi8(3);
            let m4 = _mm256_set1_epi8(4);
            let n7 = _mm256_set1_epi32(if TWO { 7 } else { 15 });
            let one = _mm256_set1_epi32(1);
            let (k0, k1) = (_mm256_set1_ps(-0.875), _mm256_set1_ps(-1.125));
            let mut acc = [_mm256_setzero_ps(); G];
            for b in 0..nb {
                let o = tile.add(b * tb);
                let mut f = [_mm256_setzero_ps(); G];
                for ib in 0..8 {
                    let p = o.add(c0 + ib * cb);
                    _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(1536) as *const i8);
                    if !TWO || ib % 2 == 0 {
                        _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(1536 + 64) as *const i8);
                    }
                    let q = |t: usize, v: usize| _mm256_set1_epi32((xs.get_unchecked(t).q.as_ptr().add(256 * b + 32 * ib + 4 * v) as *const i32).read_unaligned());
                    let scale = |g: usize| {
                        let raw = _mm256_cvtepu8_epi32(_mm_loadl_epi64(o.add(16 + g / 2 * 8) as *const __m128i));
                        if g % 2 == 0 { raw } else { _mm256_srli_epi32::<4>(raw) }
                    };
                    let mut s = [_mm256_setzero_si256(); G];
                    if TWO {
                        for h in 0..2 {
                            let c = _mm256_loadu_si256(p.add(32 * h) as *const __m256i);
                            let cs = [_mm256_and_si256(c, m3), _mm256_and_si256(_mm256_srli_epi16::<2>(c), m3), _mm256_and_si256(_mm256_srli_epi16::<4>(c), m3), _mm256_and_si256(_mm256_srli_epi16::<6>(c), m3)];
                            for v in 0..4 {
                                for t in 0..G {
                                    s[t] = dp::<VNNI>(s[t], cs[v], q(t, 4 * h + v));
                                }
                            }
                        }
                        let n = scale(ib);
                        let sf = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_slli_epi32::<1>(_mm256_and_si256(n, n7)), one));
                        let k = _mm256_blendv_ps(k0, k1, _mm256_castsi256_ps(_mm256_slli_epi32::<28>(n)));
                        for t in 0..G {
                            let bs = _mm256_set1_ps(*xs.get_unchecked(t).bs32.get_unchecked(8 * b + ib) as f32);
                            f[t] = _mm256_fmadd_ps(_mm256_fmadd_ps(bs, k, _mm256_cvtepi32_ps(s[t])), sf, f[t]);
                        }
                    } else {
                        let va = _mm256_loadu_si256(p as *const __m256i);
                        let vb = _mm256_loadu_si256(p.add(32) as *const __m256i);
                        let vc = _mm256_loadu_si256(p.add(64) as *const __m256i);
                        let lo = |v: __m256i| _mm256_shuffle_epi8(lut, _mm256_and_si256(v, m7));
                        let mid = |v: __m256i| _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16::<3>(v), m7));
                        let top = |v: __m256i, hi: __m256i| {
                            _mm256_shuffle_epi8(lut, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<6>(v), m3), _mm256_and_si256(hi, m4)))
                        };
                        macro_rules! add {
                            ($v:expr, $c:expr) => {
                                let c = $c;
                                for t in 0..G {
                                    s[t] = dp::<VNNI>(s[t], c, q(t, $v));
                                }
                            };
                        }
                        macro_rules! finish {
                            ($g:expr, $bs:ident, $i:expr) => {
                                let n = scale($g);
                                let sf = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_slli_epi32::<1>(_mm256_and_si256(n, n7)), one));
                                for t in 0..G {
                                    let bs = _mm256_set1_epi32(off * *xs.get_unchecked(t).$bs.get_unchecked($i) as i32);
                                    f[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(s[t], bs)), sf, f[t]);
                                }
                            };
                        }
                        add!(0, lo(va));
                        add!(1, mid(va));
                        add!(2, top(va, _mm256_srli_epi16::<4>(vc)));
                        add!(3, lo(vb));
                        if P16 {
                            finish!(2 * ib, bs16, 16 * b + 2 * ib);
                            s = [_mm256_setzero_si256(); G];
                        }
                        add!(4, mid(vb));
                        add!(5, top(vb, _mm256_srli_epi16::<5>(vc)));
                        add!(6, lo(vc));
                        add!(7, mid(vc));
                        if P16 {
                            finish!(2 * ib + 1, bs16, 16 * b + 2 * ib + 1);
                        } else {
                            finish!(ib, bs32, 8 * b + ib);
                        }
                    }
                }
                let d = _mm256_cvtph_ps(_mm_loadu_si128(o as *const __m128i));
                for t in 0..G {
                    let dx = *xs.get_unchecked(t).d.get_unchecked(b) * if TWO { 1.0 } else { 0.125 };
                    acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(f[t], d), _mm256_set1_ps(dx), acc[t]);
                }
            }
            for t in 0..G {
                _mm256_storeu_ps(ys.add(t * ld), acc[t]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kquant;

    fn rnd(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    /// Random native bytes -> EX: same dequantised weights, kernels == scalar reference bit for
    /// bit, and both close to the native kernel.
    #[test]
    fn ex_holds_the_same_weights_and_kernels_match_ref() {
        let mut seed = 0x1234_5678_9abc_def1u64;
        let (rows, cols) = (32usize, 512usize);
        for dt in [DType::IQ1S, DType::IQ1M, DType::IQ2XXS, DType::IQ2XS, DType::Q4K, DType::Q5K] {
            let bb = dt.block_bytes();
            let mut w: Vec<u8> = (0..rows * cols / 256 * bb).map(|_| rnd(&mut seed) as u8).collect();
            for blk in w.chunks_exact_mut(bb) {
                if dt == DType::IQ1M {
                    // the f16 scale sits in the top nibbles of the four scale words: 0x1555
                    for (i, n) in [5u8, 5, 5, 1].iter().enumerate() {
                        blk[49 + 2 * i] = (blk[49 + 2 * i] & 0x0f) | n << 4;
                    }
                } else {
                    blk[..2].copy_from_slice(&0x1555u16.to_le_bytes());
                    if matches!(dt, DType::Q4K | DType::Q5K) {
                        blk[2..4].copy_from_slice(&0x1655u16.to_le_bytes());
                    }
                }
            }
            let v = WeightView::new(dt, rows, cols, &w).unwrap();
            for et in [Pack::FAST, Pack::SMALL].map(|p| p.target(dt).unwrap()) {
            let mut e = vec![0u8; et.bytes_for(cols).unwrap() * rows];
            repack(&v, et, &mut e).unwrap();
            let ev = WeightView::new(et, rows, cols, &e).unwrap();
            for n in 1..=6usize {
                let xs: Vec<f32> = (0..n * cols).map(|_| (rnd(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
                let mut y = [vec![0f32; n * rows], vec![0f32; n * rows], vec![0f32; n * rows]];
                // SAFETY: each buffer holds n * rows floats.
                unsafe {
                    kquant::matmul(&v, &xs, n, y[0].as_mut_ptr(), rows, false);
                    kquant::matmul(&ev, &xs, n, y[1].as_mut_ptr(), rows, false);
                    kquant::matmul(&ev, &xs, n, y[2].as_mut_ptr(), rows, true);
                }
                let scale = y[0].iter().fold(0f32, |m, v| m.max(v.abs()));
                for i in 0..n * rows {
                    assert_eq!(y[1][i].to_bits(), y[2][i].to_bits(), "{dt:?} {et:?} n={n} i={i}");
                    if matches!(dt, DType::Q4K | DType::Q5K) {
                        assert_eq!(y[0][i].to_bits(), y[1][i].to_bits(), "{dt:?} n={n} i={i}");
                    }
                    assert!((y[0][i] - y[1][i]).abs() <= 2e-6 * scale, "{dt:?} {et:?} n={n} i={i}: {} vs {}", y[0][i], y[1][i]);
                }
            }
            }
        }
    }
}
