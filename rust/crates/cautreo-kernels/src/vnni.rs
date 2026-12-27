//! AVX-VNNI (`vpdpbusd`, 256-bit, VEX-encoded) kernels for the int8 weight types: IQ1_S, IQ1_M,
//! IQ2_XXS, IQ2_XS and Q4_K / Q5_K / Q6_K.
//!
//! Same arithmetic as `iq_avx2` / `kquant_avx2`, bit for bit, with one change in the integer dot:
//! where the AVX2 kernels compute `vpmaddubsw` + `vpmaddwd` (two instructions, 16-bit pair sums
//! then 32-bit sums), these use one `vpdpbusd` that multiplies 4 unsigned weight bytes by 4
//! signed activation bytes and accumulates straight into the i32 lane. Codes are in 0..=241 and
//! activations in -127..=127, and neither `vpmaddubsw` (pair sum <= 2*67*127 = 17018) nor
//! `vpdpbusd` (4-term sum <= 4*67*127 = 34036, in i32) saturates, so both compute the same exact
//! integer sums. Every f32 operation (`fmaf_sw`, the platform's software `fmaf` replica) and its
//! order are unchanged, so the outputs are identical to the scalar reference and to the AVX2
//! kernels.
//!
//! Reachable only after `avail()` (AVX-VNNI + AVX2 + FMA + F16C detected, `CAUTREO_AVXVNNI` not
//! `0`, and the platform `f32::mul_add` matches `fmaf_sw`).
use crate::iq_avx2::{block_bytes, codes32, fmaf_sw, sw_check, unpack_scales, Scratch, TILE};
use crate::kquant::{XTok, QK};
use crate::kquant_avx2::{h16, ld256, scales_k4, transpose8_i32};
use cautreo_tensor::DType;
use std::arch::x86_64::*;

/// Rows per tile (one f32 lane per row).
pub const TILE_V: usize = TILE;

/// Blocks per chunk of the IQ1_S one-token kernel.
const CH1S: usize = 4;

/// True when the IQ1_S one-token fast kernel may run: AVX-VNNI, BMI2 (index packing), F16C
/// (scale conversion), and the same platform checks as [`avail`].
pub fn iq1s_fast() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| {
        avail()
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("f16c")
            && std::env::var("CAUTREO_IQ1S_FAST").as_deref() != Ok("0")
    })
}

/// True when the IQ3_S tile kernels may run (AVX2/VNNI path for IQ3_S). `CAUTREO_IQ3S=0` falls
/// back to the scalar `unpack` path (A/B switch, bit-identical either way).
pub fn iq3s_fast() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| std::env::var("CAUTREO_IQ3S").as_deref() != Ok("0"))
}

/// True when the IQ2_XXS / IQ2_XS / IQ1_M one-token fast kernel may run: AVX-VNNI, F16C and
/// the same platform checks as [`avail`]. `CAUTREO_IQ2_FAST=0` disables it (A/B).
pub fn iq2_fast() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| {
        avail()
            && is_x86_feature_detected!("f16c")
            && std::env::var("CAUTREO_IQ2_FAST").as_deref() != Ok("0")
    })
}

/// Splits `v` into the Dekker high/low halves used by [`fmaf_sw_y`] and stores them.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn store_split(hi: *mut f32, lo: *mut f32, v: __m256) {
    // SAFETY: `hi` and `lo` are 8 writable floats (checked by the caller).
    unsafe {
        let hi_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0xFFFF_E000u32 as i32));
        let h = _mm256_and_ps(v, hi_mask);
        _mm256_storeu_ps(hi, h);
        _mm256_storeu_ps(lo, _mm256_sub_ps(v, h));
    }
}

/// Zero if the scales of block `off` of the 8 rows are all finite; otherwise false. Also writes
/// the pre-split scales of the 16 sixteen-value groups into `sc.ah/al/bh/bl` at
/// `(k * 16 + g) * TILE` (one vector = the 8 rows of one group), which is the same value the
/// scalar `unpack` computes for `a[g]`, `b[g]`, bit for bit.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq2_unpack_block(
    dt: DType,
    rows: [*const u8; TILE],
    off: usize,
    sc: &mut Scratch,
    k: usize,
) -> bool {
    // SAFETY: caller guarantees the block's bytes at every row + off; sc has nb*16*TILE slots.
    unsafe {
        let mut h = [0u16; TILE];
        match dt {
            DType::IQ1M => {
                // f16 d lives in the top nibbles of the four u16 words at bytes 48..56.
                for i in 0..TILE {
                    let p = rows[i].add(off + 48) as *const u16;
                    let w0 = p.read_unaligned();
                    let w1 = p.add(1).read_unaligned();
                    let w2 = p.add(2).read_unaligned();
                    let w3 = p.add(3).read_unaligned();
                    h[i] = (w0 >> 12) | ((w1 >> 8) & 0x00f0) | ((w2 >> 4) & 0x0f00) | (w3 & 0xf000);
                }
            }
            _ => {
                for i in 0..TILE {
                    h[i] = (rows[i].add(off) as *const u16).read_unaligned();
                }
            }
        }
        for &v in &h {
            if v & 0x7C00 == 0x7C00 {
                return false;
            }
        }
        // finite halves: `_mm256_cvtph_ps` equals `f16_to_f32` bit for bit (NaN payloads excluded).
        let dv = _mm256_cvtph_ps(_mm_loadu_si128(h.as_ptr() as *const __m128i));
        let half = _mm256_set1_ps(0.5);
        let quarter = _mm256_set1_ps(0.25);
        let m64 = _mm256_set1_ps(-64.0);
        match dt {
            DType::IQ2XXS => {
                for ib in 0..8 {
                    let mut ls = [0i32; TILE];
                    for i in 0..TILE {
                        let a1 = (rows[i].add(off + 2 + 8 * ib + 4) as *const u32).read_unaligned();
                        ls[i] = (a1 >> 28) as i32;
                    }
                    let lsv = _mm256_cvtepi32_ps(_mm256_loadu_si256(ls.as_ptr() as *const __m256i));
                    // d * (0.5 + ls) * 0.25, left to right as `ab_iq2xxs`
                    let db = _mm256_mul_ps(_mm256_mul_ps(dv, _mm256_add_ps(half, lsv)), quarter);
                    let b = _mm256_mul_ps(m64, db);
                    for g in [2 * ib, 2 * ib + 1] {
                        let o = (k * 16 + g) * TILE;
                        let p = sc.ah.as_mut_ptr().add(o);
                        store_split(p, sc.al.as_mut_ptr().add(o), db);
                        let pb = sc.bh.as_mut_ptr().add(o);
                        store_split(pb, sc.bl.as_mut_ptr().add(o), b);
                    }
                }
            }
            DType::IQ2XS => {
                for ib in 0..8 {
                    let mut s0 = [0i32; TILE];
                    let mut s1 = [0i32; TILE];
                    for i in 0..TILE {
                        let s = *rows[i].add(off + 66 + ib) as i32;
                        s0[i] = s & 0xf;
                        s1[i] = s >> 4;
                    }
                    let p0 = _mm256_cvtepi32_ps(_mm256_loadu_si256(s0.as_ptr() as *const __m256i));
                    let p1 = _mm256_cvtepi32_ps(_mm256_loadu_si256(s1.as_ptr() as *const __m256i));
                    let da = _mm256_mul_ps(_mm256_mul_ps(dv, _mm256_add_ps(half, p0)), quarter);
                    let db = _mm256_mul_ps(_mm256_mul_ps(dv, _mm256_add_ps(half, p1)), quarter);
                    for (j, v) in [da, db].into_iter().enumerate() {
                        let o = (k * 16 + 2 * ib + j) * TILE;
                        let p = sc.ah.as_mut_ptr().add(o);
                        store_split(p, sc.al.as_mut_ptr().add(o), v);
                        let pb = sc.bh.as_mut_ptr().add(o);
                        store_split(pb, sc.bl.as_mut_ptr().add(o), _mm256_mul_ps(m64, v));
                    }
                }
            }
            DType::IQ3S => {
                // 4 scale bytes at 106..110: low nibble = group pair*2, high nibble = +1.
                let m64 = _mm256_set1_ps(-64.0);
                for pair in 0..4 {
                    let mut lo = [0i32; TILE];
                    let mut hi = [0i32; TILE];
                    for i in 0..TILE {
                        let s = *rows[i].add(off + 106 + pair) as i32;
                        lo[i] = s & 0xf;
                        hi[i] = s >> 4;
                    }
                    let l0 = _mm256_cvtepi32_ps(_mm256_loadu_si256(lo.as_ptr() as *const __m256i));
                    let l1 = _mm256_cvtepi32_ps(_mm256_loadu_si256(hi.as_ptr() as *const __m256i));
                    let k0 = _mm256_add_ps(_mm256_set1_ps(1.0), _mm256_mul_ps(_mm256_set1_ps(2.0), l0));
                    let k1 = _mm256_add_ps(_mm256_set1_ps(1.0), _mm256_mul_ps(_mm256_set1_ps(2.0), l1));
                    let da = _mm256_mul_ps(dv, k0);
                    let db = _mm256_mul_ps(dv, k1);
                    for (half, v) in [da, db].into_iter().enumerate() {
                        for j in 0..2 {
                            let o = (k * 16 + 4 * pair + 2 * half + j) * TILE;
                            let p = sc.ah.as_mut_ptr().add(o);
                            store_split(p, sc.al.as_mut_ptr().add(o), v);
                            let pb = sc.bh.as_mut_ptr().add(o);
                            store_split(pb, sc.bl.as_mut_ptr().add(o), _mm256_mul_ps(m64, v));
                        }
                    }
                }
            }
            _ => {
                // DType::IQ1M: 8 groups pairs (dl1, dl2) from the 4 u16 scale words.
                let m9 = _mm256_set1_ps(-9.0);
                let eighth = _mm256_set1_ps(0.125);
                for ib in 0..8 {
                    let wi = ib / 2;
                    let sh = 6 * (ib % 2);
                    let mut t1 = [0i32; TILE];
                    let mut t2 = [0i32; TILE];
                    for i in 0..TILE {
                        let w = (rows[i].add(off + 48 + 2 * wi) as *const u16).read_unaligned() as i32;
                        t1[i] = 2 * ((w >> sh) & 7) + 1;
                        t2[i] = 2 * ((w >> (sh + 3)) & 7) + 1;
                    }
                    let k1 = _mm256_cvtepi32_ps(_mm256_loadu_si256(t1.as_ptr() as *const __m256i));
                    let k2 = _mm256_cvtepi32_ps(_mm256_loadu_si256(t2.as_ptr() as *const __m256i));
                    let dl1 = _mm256_mul_ps(dv, k1);
                    let dl2 = _mm256_mul_ps(dv, k2);
                    for (j, dl) in [dl1, dl2].into_iter().enumerate() {
                        let av = _mm256_mul_ps(dl, eighth);
                        let bv = _mm256_mul_ps(_mm256_mul_ps(m9, dl), eighth);
                        let o = (k * 16 + 2 * ib + j) * TILE;
                        let p = sc.ah.as_mut_ptr().add(o);
                        store_split(p, sc.al.as_mut_ptr().add(o), av);
                        let pb = sc.bh.as_mut_ptr().add(o);
                        store_split(pb, sc.bl.as_mut_ptr().add(o), bv);
                    }
                }
            }
        }
        true
    }
}

/// One token against a tile of 8 rows of IQ2_XXS / IQ2_XS / IQ1_M (m = 1): vectorised scale
/// unpack with pre-split halves, codes gathered per 32-value chunk and consumed straight into
/// `vpdpbusd` group sums (no tile code buffer), then the per-row f32 chain in the reference's
/// group order: `f = fma(s, a, f)` (full Dekker replica of the software fmaf) and
/// `f = fma(B, b, f)` (`fma_sw_int`: `|B| <= 2032` makes `bh * B` exact, so the hardware FMA
/// equals `fmaf_sw`'s `add(mul(yh, x), z)`), then `acc += f * d[b]` in block order.
/// Bit-identical to the scalar reference; `None` when a scale is not finite or a chunk
/// overflows (the caller falls back to the general kernel, which replays the Inf/NaN branches).
#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
unsafe fn iq2_dot_tile_1(
    dt: DType,
    rows: [*const u8; TILE],
    nb: usize,
    sc: &mut Scratch,
    q: *const i8,
    d: *const f32,
    bs16: *const i16,
) -> Option<__m256> {
    const CH: usize = 4;
    let bb = block_bytes(dt);
    let mut acc = _mm256_setzero_ps();
    // SAFETY: caller guarantees `nb` blocks per row, `q` nb*256 activations, `d` nb scales,
    // `bs16` nb*16 sums and scratch space for `nb` blocks.
    unsafe {
        let mut b = 0;
        while b < nb {
            let m = CH.min(nb - b);
            for k in 0..m {
                if !iq2_unpack_block(dt, rows, bb * (b + k), sc, k) {
                    return None;
                }
            }
            let mut sums = [[_mm256_setzero_si256(); 16]; CH];
            for k in 0..m {
                for ib in 0..8 {
                    let mut cv = [_mm256_setzero_si256(); TILE];
                    for i in 0..TILE {
                        cv[i] = codes32(dt, rows[i].add(bb * (b + k)), ib);
                    }
                    let td = transpose8_i32(cv);
                    for sb in 0..2 {
                        let xq = q.add(256 * (b + k) + 32 * ib + 16 * sb) as *const i32;
                        let mut s0 = _mm256_setzero_si256();
                        let mut s1 = _mm256_setzero_si256();
                        s0 = _mm256_dpbusd_avx_epi32(s0, td[4 * sb], _mm256_set1_epi32(xq.add(0).read_unaligned()));
                        s1 = _mm256_dpbusd_avx_epi32(s1, td[4 * sb + 1], _mm256_set1_epi32(xq.add(1).read_unaligned()));
                        s0 = _mm256_dpbusd_avx_epi32(s0, td[4 * sb + 2], _mm256_set1_epi32(xq.add(2).read_unaligned()));
                        s1 = _mm256_dpbusd_avx_epi32(s1, td[4 * sb + 3], _mm256_set1_epi32(xq.add(3).read_unaligned()));
                        sums[k][2 * ib + sb] = _mm256_add_epi32(s0, s1);
                    }
                }
            }
            let mut f = [_mm256_setzero_ps(); CH];
            for g in 0..16 {
                for k in 0..m {
                    let o = (k * 16 + g) * TILE;
                    let ah = _mm256_loadu_ps(sc.ah.as_ptr().add(o));
                    let al = _mm256_loadu_ps(sc.al.as_ptr().add(o));
                    let bh = _mm256_loadu_ps(sc.bh.as_ptr().add(o));
                    let bl = _mm256_loadu_ps(sc.bl.as_ptr().add(o));
                    let sv = _mm256_cvtepi32_ps(sums[k][g]);
                    let bsv = _mm256_set1_ps(*bs16.add(16 * (b + k) + g) as f32);
                    if iq_fma() {
                        // `CAUTREO_IQ_FMA=1`: hardware FMA; `ah + al` is the exact full scale.
                        let av = _mm256_add_ps(ah, al);
                        let bv = _mm256_add_ps(bh, bl);
                        f[k] = _mm256_fmadd_ps(sv, av, f[k]);
                        f[k] = _mm256_fmadd_ps(bsv, bv, f[k]);
                        continue;
                    }
                    // same bits as the plain Dekker chain `fmaf(sv, ah + al, f)`: `fmadd(yh, xh, z)` equals
                    // `add(mul(yh, xh), z)` because the split operands' product is exact
                    // (<= 22 bits), so the 6-op plain chain collapses to `fma_sw_gen`.
                    let (svh, svl) = split_hi_lo(sv);
                    f[k] = fma_sw_gen(svh, svl, ah, al, f[k]);
                    let bsv = _mm256_set1_ps(*bs16.add(16 * (b + k) + g) as f32);
                    f[k] = fma_sw_int(bsv, bh, bl, f[k]);
                }
            }
            for k in 0..m {
                // overflow check: a non-finite chunk result falls back to the guarded kernel
                let mut t = [0f32; TILE];
                _mm256_storeu_ps(t.as_mut_ptr(), f[k]);
                if t.iter().any(|v| !v.is_finite()) {
                    return None;
                }
                acc = _mm256_add_ps(acc, _mm256_mul_ps(f[k], _mm256_set1_ps(*d.add(b + k))));
            }
            b += m;
        }
    }
    Some(acc)
}

/// Zero if the 8 f16 scales (one per row, for block `off` of each row) are all finite.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn iq1s_unpack_block(
    rows: [*const u8; TILE],
    off: usize,
    sc: &mut Scratch,
    k: usize,
) -> bool {
    let hmask = _mm256_castsi256_ps(_mm256_set1_epi32(0xFFFF_E000u32 as i32));
    // SAFETY: caller guarantees 50 readable bytes at every row + off; sc has nb*16*TILE slots
    // per array and k*8*TILE + 8*TILE fits for k < nb.
    unsafe {
        let mut h = [0u16; TILE];
        let mut finite = true;
        for i in 0..TILE {
            h[i] = (rows[i].add(off) as *const u16).read_unaligned();
            if h[i] & 0x7C00 == 0x7C00 {
                finite = false;
            }
        }
        if !finite {
            return false;
        }
        // all 65536 half values convert identically to `f16_to_f32` except NaN payloads, which
        // the check above rejects (exponent all ones), so this is the scalar path's value.
        let dv = _mm256_cvtph_ps(_mm_loadu_si128(h.as_ptr() as *const __m128i));
        let mut d = [0f32; TILE];
        _mm256_storeu_ps(d.as_mut_ptr(), dv);
        let mut va = [_mm256_setzero_ps(); TILE];
        let mut vb = [_mm256_setzero_ps(); TILE];
        for i in 0..TILE {
            let blk = rows[i].add(off);
            let qh = _mm_loadu_si128(blk.add(34) as *const __m128i);
            let q32 = _mm256_cvtepu16_epi32(qh);
            let scv = _mm256_add_epi32(
                _mm256_slli_epi32::<1>(_mm256_and_si256(
                    _mm256_srli_epi32::<12>(q32),
                    _mm256_set1_epi32(7),
                )),
                _mm256_set1_epi32(1),
            );
            let dl = _mm256_mul_ps(_mm256_cvtepi32_ps(scv), _mm256_set1_ps(d[i]));
            let pos = _mm256_cmpeq_epi32(
                _mm256_and_si256(q32, _mm256_set1_epi32(0x8000)),
                _mm256_setzero_si256(),
            );
            let m = _mm256_blendv_ps(
                _mm256_set1_ps(-1.125),
                _mm256_set1_ps(-0.875),
                _mm256_castsi256_ps(pos),
            );
            va[i] = dl;
            vb[i] = _mm256_mul_ps(dl, m);
        }
        let ta = crate::iq_avx2::transpose8(va);
        let tb = crate::iq_avx2::transpose8(vb);
        for ib in 0..8 {
            let o = (k * 8 + ib) * TILE;
            let av = ta[ib];
            let bv = tb[ib];
            let ah = _mm256_and_ps(av, hmask);
            let bh = _mm256_and_ps(bv, hmask);
            if iq_fma() {
                // full-precision scales for the hardware-FMA chain (`CAUTREO_IQ_FMA=1`)
                _mm256_storeu_ps(sc.a.as_mut_ptr().add(o), av);
                _mm256_storeu_ps(sc.b.as_mut_ptr().add(o), bv);
            } else {
                _mm256_storeu_ps(sc.ah.as_mut_ptr().add(o), ah);
                _mm256_storeu_ps(sc.al.as_mut_ptr().add(o), _mm256_sub_ps(av, ah));
                _mm256_storeu_ps(sc.bh.as_mut_ptr().add(o), bh);
                _mm256_storeu_ps(sc.bl.as_mut_ptr().add(o), _mm256_sub_ps(bv, bh));
            }
        }
        true
    }
}

/// True when the IQ kernels use plain hardware FMA (`CAUTREO_IQ_FMA=1`) instead of the
/// Dekker-split software-FMA replica. Off by default: the replica is what makes the AVX-VNNI
/// kernels bit-identical to the scalar reference.
pub fn iq_fma() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let o = IQ_FMA_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed);
    if o != 2 {
        return o == 1;
    }
    *ON.get_or_init(|| std::env::var("CAUTREO_IQ_FMA").as_deref() == Ok("1"))
}

/// Bench-only override of [`iq_fma`] (2 = env default, 0/1 = forced), for interleaved A/B runs.
static IQ_FMA_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

/// Forces the hardware-FMA chain on/off for an interleaved A/B bench (`None` = env default).
pub fn iq_fma_set(on: Option<bool>) {
    IQ_FMA_OVERRIDE.store(match on {
        Some(true) => 1,
        Some(false) => 0,
        None => 2,
    }, std::sync::atomic::Ordering::Relaxed);
}

/// IQ1_S code-expansion mode: `CAUTREO_IQ1S_SHUF` unset/`0` = 4 scalar table loads (default),
/// `1` = `vpshufb` bit-plane expansion, `2` = `_mm256_i32gather_epi64` (the original path).
/// All three produce identical codes (bit-exact, tested).
pub fn iq1s_shuf() -> u32 {
    static MODE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("CAUTREO_IQ1S_SHUF").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        _ => 0,
    })
}

/// Overrides the code-expansion mode for an interleaved A/B bench (0 loads, 1 pshufb, 2 gather).
/// Only the bench examples call this; `IQ1S_MODE` starts unset, i.e. the env default applies.
static IQ1S_MODE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);

#[inline]
fn iq1s_mode() -> u32 {
    let m = IQ1S_MODE.load(std::sync::atomic::Ordering::Relaxed);
    if m != u32::MAX {
        m
    } else {
        iq1s_shuf()
    }
}

/// Sets the code-expansion mode (bench only; 0 loads, 1 pshufb, 2 gather).
pub fn iq1s_set_mode(m: u32) {
    IQ1S_MODE.store(m, std::sync::atomic::Ordering::Relaxed);
}

/// Bit-plane table: `IQ1S_PLANES[idx] = (byte j == 2)` in bits 8..16, `(byte j != 0)` in 0..8.
use crate::iq_tables::IQ1S_PLANES;

/// Expands 4 IQ1_S grid indices (11-bit each) into 4 × 8 code bytes (values 0..=2) with two
/// `vpshufb` broadcasts of the per-group bit planes: one pshufb to smear each group's 8-bit
/// "nonzero" plane over its 8 output bytes, one for the "== 2" plane, then two masked compares.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn iq1s_codes_shuf(ix: __m128i) -> __m256i {
    // indices < 2048 (11-bit) and the tables hold 2048 entries, so the plain indexing below is
    // in bounds; AVX2 checked by the caller. No raw-pointer access, so no unsafe block.
    {
        let i0 = (_mm_cvtsi128_si32(ix) & 0x7ff) as usize;
        let i1 = (_mm_extract_epi32::<1>(ix) & 0x7ff) as usize;
        let i2 = (_mm_extract_epi32::<2>(ix) & 0x7ff) as usize;
        let i3 = (_mm_extract_epi32::<3>(ix) & 0x7ff) as usize;
        let p0 = IQ1S_PLANES[i0] as i64;
        let p1 = IQ1S_PLANES[i1] as i64;
        let p2 = IQ1S_PLANES[i2] as i64;
        let p3 = IQ1S_PLANES[i3] as i64;
        let planes = _mm256_set_epi64x(p3, p2, p1, p0);
        // each 64-bit lane: byte 0 = nonzero plane, byte 1 = "== 2" plane
        let smear = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8, 0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8,
            8, 8, 8, 8,
        );
        let bits = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
        let one = _mm256_set1_epi8(1);
        let lo = _mm256_shuffle_epi8(planes, smear);
        let hi = _mm256_shuffle_epi8(_mm256_srli_epi64::<8>(planes), smear);
        let lo = _mm256_min_epu8(_mm256_and_si256(lo, bits), one);
        let hi = _mm256_min_epu8(_mm256_and_si256(hi, bits), one);
        _mm256_add_epi8(lo, hi)
    }
}

/// Same codes via 4 independent scalar table loads (no gather).
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn iq1s_codes_ld(ix: __m128i) -> __m256i {
    // SAFETY: indices < 2048; table is 2048 u64.
    unsafe {
        let i0 = (_mm_cvtsi128_si32(ix) & 0x7ff) as usize;
        let i1 = (_mm_extract_epi32::<1>(ix) & 0x7ff) as usize;
        let i2 = (_mm_extract_epi32::<2>(ix) & 0x7ff) as usize;
        let i3 = (_mm_extract_epi32::<3>(ix) & 0x7ff) as usize;
        let g = crate::iq_tables::IQ1S_GRID_U.as_ptr();
        _mm256_set_epi64x(
            *g.add(i3) as i64,
            *g.add(i2) as i64,
            *g.add(i1) as i64,
            *g.add(i0) as i64,
        )
    }
}

/// Packs 4 11-bit grid indices (`q` low 8 bits, `qh` field 3 bits) from one block's `ib`.
#[inline]
#[target_feature(enable = "avx2,bmi2")]
pub(crate) unsafe fn iq1s_index(blk: *const u8, ib: usize) -> __m128i {
    // SAFETY: 50-byte block, ib < 8.
    unsafe {
        let qs = blk.add(2);
        let qh = blk.add(34);
        let q4 = (qs.add(4 * ib) as *const u32).read_unaligned() as u64;
        let q = u16::from_le_bytes([*qh.add(2 * ib), *qh.add(2 * ib + 1)]) as u64;
        let packed = _pdep_u64(q4, 0x00ff_00ff_00ff_00ff) | _pdep_u64(q, 0x0700_0700_0700_0700);
        _mm_cvtepu16_epi32(_mm_cvtsi64_si128(packed as i64))
    }
}

/// IQ1_S codes from a 4-lane vector of 11-bit grid indices (see [`iq1s_codes`]): 4 scalar table
/// loads (default), the `vpshufb` bit-plane expansion (1) or one 4-qword gather (2).
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn iq1s_codes_from_index(ix: __m128i) -> __m256i {
    // SAFETY: indices < 2048; AVX2 checked by the callers (`avail()` / `iq1s_fast()`).
    unsafe {
        match iq1s_mode() {
            1 => iq1s_codes_shuf(ix),
            2 => _mm256_i32gather_epi64::<8>(
                crate::iq_tables::IQ1S_GRID_U.as_ptr() as *const i64,
                ix,
            ),
            _ => iq1s_codes_ld(ix),
        }
    }
}

/// IQ1_S codes for `ib` of one block, index packed with `pdep` (as in llama.cpp's BMI2 path):
/// 4 grid indices in one 32-bit index vector, one 4-qword gather (or the shuffle / scalar
/// table path when `CAUTREO_IQ1S_SHUF` selects it; bit-identical codes).
#[inline]
#[target_feature(enable = "avx2,bmi2")]
unsafe fn iq1s_codes(blk: *const u8, ib: usize) -> __m256i {
    // SAFETY: 50-byte block, ib < 8; indices are < 2048 (the 11-bit grid index).
    unsafe {
        let ix = iq1s_index(blk, ib);
        iq1s_codes_from_index(ix)
    }
}

/// A/B microbench entry: the codes loop of [`iq1s_dot_tile_1`] for a tile of 8 rows and `nb`
/// blocks, `mode` 0 = 4 scalar loads, 1 = vpshufb bit-planes, 2 = gather. Returns the XOR of
/// every code vector so nothing is optimised away.
#[target_feature(enable = "avx2,bmi2")]
pub unsafe fn iq1s_bench_codes(mode: u32, rows: [*const u8; TILE], nb: usize) -> u64 {
    // SAFETY: caller guarantees `nb` readable 50-byte IQ1_S blocks at each row pointer.
    unsafe {
        let bb = 50usize;
        let mut acc = _mm256_setzero_si256();
        for b in 0..nb {
            for ib in 0..8 {
                for i in 0..TILE {
                    let blk = rows[i].add(bb * b);
                    let ix = iq1s_index(blk, ib);
                    let c = match mode {
                        1 => iq1s_codes_shuf(ix),
                        2 => _mm256_i32gather_epi64::<8>(
                            crate::iq_tables::IQ1S_GRID_U.as_ptr() as *const i64,
                            ix,
                        ),
                        _ => iq1s_codes_ld(ix),
                    };
                    acc = _mm256_xor_si256(acc, c);
                }
            }
        }
        let mut t = [0i64; 4];
        _mm256_storeu_si256(t.as_mut_ptr() as *mut __m256i, acc);
        (t[0] ^ t[1] ^ t[2] ^ t[3]) as u64
    }
}

/// `fmaf_sw(x, y, z)` with `y = yh + yl` (`yh` = top 10 mantissa bits) and `x` an integer with
/// `|x| < 2048`: then `x - (x & 0xFFFFE000) == 0`, `yh * x` is exact in f32 (<= 21 significant
/// bits), so `fma(yh, x, z)` equals `fmaf_sw`'s `add(mul(yh, x), z)` bit for bit and the rest
/// of the chain collapses to `add(mul(yl, x), p0)`.
#[cfg(not(all(windows, target_env = "gnu")))]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn fma_sw_int(x: __m256, yh: __m256, yl: __m256, z: __m256) -> __m256 {
    _mm256_fmadd_ps(x, _mm256_add_ps(yh, yl), z)
}

/// mingw-w64: the scalar `f32::mul_add` is the library's non-fused software `fmaf`; replay it.
#[cfg(all(windows, target_env = "gnu"))]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn fma_sw_int(x: __m256, yh: __m256, yl: __m256, z: __m256) -> __m256 {
    // SAFETY: avx2+fma detected (checked by `iq1s_fast`).
    let p0 = _mm256_fmadd_ps(yh, x, z);
    let p1 = _mm256_mul_ps(yl, x);
    _mm256_add_ps(p1, p0)
}

/// `fmaf_sw(x, y, z)` with `y = yh + yl` pre-split and `x = xh + xl` pre-split: identical
/// operation order and rounding to `fmaf_sw` (whose `mul(yh, xh)` is exact for pre-split
/// operands, hence equal to `fmadd(yh, xh, z)`).
#[cfg(not(all(windows, target_env = "gnu")))]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn fma_sw_gen(xh: __m256, xl: __m256, yh: __m256, yl: __m256, z: __m256) -> __m256 {
    _mm256_fmadd_ps(_mm256_add_ps(xh, xl), _mm256_add_ps(yh, yl), z)
}

/// mingw-w64: the scalar `f32::mul_add` is the library's non-fused software `fmaf`; replay it.
#[cfg(all(windows, target_env = "gnu"))]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn fma_sw_gen(xh: __m256, xl: __m256, yh: __m256, yl: __m256, z: __m256) -> __m256 {
    // SAFETY: as above.
    let p0 = _mm256_fmadd_ps(yh, xh, z);
    let p1 = _mm256_mul_ps(yl, xh);
    let p2 = _mm256_mul_ps(yh, xl);
    let t = _mm256_add_ps(_mm256_add_ps(p1, p2), p0);
    _mm256_add_ps(t, _mm256_mul_ps(xl, yl))
}

/// One token against a tile of 8 rows of IQ1_S (m = 1): vectorised scale unpack, `pdep` +
/// 4-qword gather codes, `vpdpbusd` group sums, and the pre-split FMA chain (`fma_sw_int` when
/// every group sum of the chunk has `|s| < 2048`, `fma_sw_gen` otherwise). Bit-identical to
/// `iq_dot_tile_1` / the scalar reference; returns `None` when a scale is not finite (caller
/// falls back to `iq_dot_tile_1`, which replays the Inf/NaN branches of `fmaf_sw`).
#[target_feature(enable = "avx2,avxvnni,fma,bmi2,f16c")]
unsafe fn iq1s_dot_tile_1(
    rows: [*const u8; TILE],
    nb: usize,
    sc: &mut Scratch,
    q: *const i8,
    d: *const f32,
    bs16: *const i16,
) -> Option<__m256> {
    let bb = block_bytes(DType::IQ1S);
    let hmask = _mm256_castsi256_ps(_mm256_set1_epi32(0xFFFF_E000u32 as i32));
    let mut acc = _mm256_setzero_ps();
    // SAFETY: caller guarantees `nb` blocks per row, `q` nb*256 activations, `d` nb scales,
    // `bs16` nb*16 sums and scratch space for `nb` blocks.
    unsafe {
        let mut b = 0;
        while b < nb {
            let m = CH1S.min(nb - b);
            for k in 0..m {
                if !iq1s_unpack_block(rows, bb * (b + k), sc, k) {
                    return None;
                }
            }
            let mut f = [_mm256_setzero_ps(); CH1S];
            let mut mx = _mm256_setzero_si256();
            let mut sums = [[_mm256_setzero_si256(); 16]; CH1S];
            let fma_on = iq_fma();
            for k in 0..m {
                for ib in 0..8 {
                    let mut cv = [_mm256_setzero_si256(); TILE];
                    for i in 0..TILE {
                        cv[i] = iq1s_codes(rows[i].add(bb * (b + k)), ib);
                    }
                    let td = crate::kquant_avx2::transpose8_i32(cv);
                    for sb in 0..2 {
                        let xq = q.add(256 * (b + k) + 32 * ib + 16 * sb) as *const i32;
                        let mut s0 = _mm256_setzero_si256();
                        let mut s1 = _mm256_setzero_si256();
                        s0 = _mm256_dpbusd_avx_epi32(
                            s0,
                            td[4 * sb],
                            _mm256_set1_epi32(xq.add(0).read_unaligned()),
                        );
                        s1 = _mm256_dpbusd_avx_epi32(
                            s1,
                            td[4 * sb + 1],
                            _mm256_set1_epi32(xq.add(1).read_unaligned()),
                        );
                        s0 = _mm256_dpbusd_avx_epi32(
                            s0,
                            td[4 * sb + 2],
                            _mm256_set1_epi32(xq.add(2).read_unaligned()),
                        );
                        s1 = _mm256_dpbusd_avx_epi32(
                            s1,
                            td[4 * sb + 3],
                            _mm256_set1_epi32(xq.add(3).read_unaligned()),
                        );
                        let s = _mm256_add_epi32(s0, s1);
                        sums[k][2 * ib + sb] = s;
                        mx = _mm256_max_epi32(mx, _mm256_abs_epi32(s));
                    }
                }
            }
            // every group sum |s| < 2048 -> xl == 0 for every integer operand of the chain
            let fast =
                _mm256_movemask_epi8(_mm256_cmpgt_epi32(_mm256_set1_epi32(2048), mx)) == -1;
            for g in 0..16 {
                let ib = g / 2;
                for k in 0..m {
                    let o = (k * 8 + ib) * TILE;
                    let sv = _mm256_cvtepi32_ps(sums[k][g]);
                    let bsv = _mm256_set1_ps(*bs16.add(16 * (b + k) + g) as f32);
                    if fma_on {
                        // `CAUTREO_IQ_FMA=1`: plain hardware FMA, same order as the reference
                        // chain `fma(s, a, f); fma(B, b, f)`. Not bit-exact with the Dekker
                        // replica (1 ulp), gated by the teacher-forced KL/same-top test.
                        let av = _mm256_loadu_ps(sc.a.as_ptr().add(o));
                        let bv = _mm256_loadu_ps(sc.b.as_ptr().add(o));
                        f[k] = _mm256_fmadd_ps(sv, av, f[k]);
                        f[k] = _mm256_fmadd_ps(bsv, bv, f[k]);
                        continue;
                    }
                    let ah = _mm256_loadu_ps(sc.ah.as_ptr().add(o));
                    let al = _mm256_loadu_ps(sc.al.as_ptr().add(o));
                    let bh = _mm256_loadu_ps(sc.bh.as_ptr().add(o));
                    let bl = _mm256_loadu_ps(sc.bl.as_ptr().add(o));
                    if fast {
                        f[k] = fma_sw_int(sv, ah, al, f[k]);
                    } else {
                        let sh = _mm256_and_ps(sv, hmask);
                        f[k] = fma_sw_gen(sh, _mm256_sub_ps(sv, sh), ah, al, f[k]);
                    }
                    f[k] = fma_sw_int(bsv, bh, bl, f[k]);
                }
            }
            for k in 0..m {
                acc = _mm256_add_ps(acc, _mm256_mul_ps(f[k], _mm256_set1_ps(*d.add(b + k))));
            }
            b += m;
        }
    }
    Some(acc)
}

/// True when these kernels may run: AVX-VNNI (256-bit `vpdpbusd`) and its prerequisites
/// detected, not disabled by env (`CAUTREO_AVXVNNI=0` forces the AVX2/scalar path), and the
/// platform's scalar `f32::mul_add` matches the software FMA this module replays.
pub fn avail() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| {
        is_x86_feature_detected!("avxvnni")
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
            && std::env::var_os("CAUTREO_AVXVNNI").as_deref() != Some(std::ffi::OsStr::new("0"))
            // SAFETY: avx2 detected just above.
            && unsafe { sw_check() }
    })
}

// ------------------------------------------------------------------ IQ: dot (G tokens)

/// `G` tokens against one tile of 8 rows of `dt` (IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS); `acc[t]`
/// lane i = row i.
///
/// Identical to `iq_avx2::dot_tile_g` except that each 16-value group sum is one `vpdpbusd`
/// chain over the group's four 4-byte chunks (each dword is one row, so the four chunks
/// accumulate into the same dword and no horizontal reduction is needed) instead of
/// `vpmaddubsw` + `vpmaddwd` + adds. Same per-token chain order, so same bits.
#[allow(dead_code)]
#[target_feature(enable = "avx2,avxvnni")]
#[allow(clippy::needless_range_loop)]
unsafe fn iq_dot_tile_g<const G: usize>(
    dt: DType,
    rows: [*const u8; TILE],
    nb: usize,
    sc: &mut Scratch,
    qs: [*const i8; G],
    ds: [*const f32; G],
    bss: [*const i16; G],
) -> [__m256; G] {
    let bb = block_bytes(dt);
    let mut acc = [_mm256_setzero_ps(); G];
    // SAFETY: the caller guarantees `nb` blocks per row, `q` nb*256 activations, `d` nb scales
    // and `bs16` nb*16 sums; `sc` holds the matching `nb` blocks of scales.
    unsafe {
        for b in 0..nb {
            for i in 0..TILE {
                let p = rows[i].wrapping_add((b + 2) * bb);
                _mm_prefetch(p as *const i8, _MM_HINT_T0);
            }
            let mut f = [_mm256_setzero_ps(); G];
            for ib in 0..8 {
                // shared: the codes of the 8 rows for this 32-value chunk, transposed so each
                // dword holds one 4-value group of all 8 rows
                let mut cv = [_mm256_setzero_si256(); TILE];
                for i in 0..TILE {
                    cv[i] = codes32(dt, rows[i].add(bb * b), ib);
                }
                let td = transpose8_i32(cv);
                for sb in 0..2 {
                    let g = 2 * ib + sb;
                    let o = (b * 16 + g) * TILE;
                    let av = _mm256_loadu_ps(sc.a.as_ptr().add(o));
                    let bv = _mm256_loadu_ps(sc.b.as_ptr().add(o));
                    for t in 0..G {
                        let xq = qs[t].add(256 * b + 32 * ib + 16 * sb) as *const i32;
                        let mut s0 = _mm256_setzero_si256();
                        let mut s1 = _mm256_setzero_si256();
                        s0 = _mm256_dpbusd_avx_epi32(
                            s0,
                            td[4 * sb],
                            _mm256_set1_epi32(xq.add(0).read_unaligned()),
                        );
                        s1 = _mm256_dpbusd_avx_epi32(
                            s1,
                            td[4 * sb + 1],
                            _mm256_set1_epi32(xq.add(1).read_unaligned()),
                        );
                        s0 = _mm256_dpbusd_avx_epi32(
                            s0,
                            td[4 * sb + 2],
                            _mm256_set1_epi32(xq.add(2).read_unaligned()),
                        );
                        s1 = _mm256_dpbusd_avx_epi32(
                            s1,
                            td[4 * sb + 3],
                            _mm256_set1_epi32(xq.add(3).read_unaligned()),
                        );
                        let sum = _mm256_add_epi32(s0, s1);
                        let bsv = _mm256_set1_ps(*bss[t].add(16 * b + g) as f32);
                        f[t] = fmaf_sw(_mm256_cvtepi32_ps(sum), av, f[t]);
                        f[t] = fmaf_sw(bsv, bv, f[t]);
                    }
                }
            }
            for t in 0..G {
                acc[t] = _mm256_add_ps(acc[t], _mm256_mul_ps(f[t], _mm256_set1_ps(*ds[t].add(b))));
            }
        }
    }
    acc
}

/// One token against one tile of 8 rows of `dt`: same as `iq_avx2::dot_tile` (4 blocks'
/// `fma(s, a, f); fma(B, b, f)` chains interleaved to hide the software FMA's latency), with
/// `vpdpbusd` in place of `vpmaddubsw` + `vpmaddwd` for each 16-value group sum. Per row the
/// f32 chain runs in the scalar reference's order, so the bits are the reference's bits.
#[allow(dead_code)]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn iq_dot_tile_1(
    dt: DType,
    rows: [*const u8; TILE],
    nb: usize,
    sc: &mut Scratch,
    q: *const i8,
    d: *const f32,
    bs16: *const i16,
) -> __m256 {
    const CH: usize = 4;
    let bb = block_bytes(dt);
    let mut acc = _mm256_setzero_ps();
    // SAFETY: the caller guarantees `nb` blocks per row, `q` nb*256 activations, `d` nb scales
    // and `bs16` nb*16 sums; `sc` holds the matching `nb` blocks of scales.
    unsafe {
        let mut b = 0;
        while b < nb {
            let m = CH.min(nb - b);
            let mut gs = [[_mm256_setzero_ps(); 16]; CH];
            for k in 0..m {
                for ib in 0..8 {
                    // the codes of the 8 rows for this 32-value chunk, transposed so each dword
                    // holds one 4-value group of all 8 rows
                    let mut cv = [_mm256_setzero_si256(); TILE];
                    for i in 0..TILE {
                        cv[i] = codes32(dt, rows[i].add(bb * (b + k)), ib);
                    }
                    let td = transpose8_i32(cv);
                    for sb in 0..2 {
                        let xq = q.add(256 * (b + k) + 32 * ib + 16 * sb) as *const i32;
                        let mut s0 = _mm256_setzero_si256();
                        let mut s1 = _mm256_setzero_si256();
                        s0 = _mm256_dpbusd_avx_epi32(
                            s0,
                            td[4 * sb],
                            _mm256_set1_epi32(xq.add(0).read_unaligned()),
                        );
                        s1 = _mm256_dpbusd_avx_epi32(
                            s1,
                            td[4 * sb + 1],
                            _mm256_set1_epi32(xq.add(1).read_unaligned()),
                        );
                        s0 = _mm256_dpbusd_avx_epi32(
                            s0,
                            td[4 * sb + 2],
                            _mm256_set1_epi32(xq.add(2).read_unaligned()),
                        );
                        s1 = _mm256_dpbusd_avx_epi32(
                            s1,
                            td[4 * sb + 3],
                            _mm256_set1_epi32(xq.add(3).read_unaligned()),
                        );
                        gs[k][2 * ib + sb] =
                            _mm256_cvtepi32_ps(_mm256_add_epi32(s0, s1));
                    }
                }
            }
            let mut f = [_mm256_setzero_ps(); CH];
            for g in 0..16 {
                for k in 0..m {
                    let o = ((b + k) * 16 + g) * TILE;
                    let av = _mm256_loadu_ps(sc.a.as_ptr().add(o));
                    let bv = _mm256_loadu_ps(sc.b.as_ptr().add(o));
                    let bsv = _mm256_set1_ps(*bs16.add(16 * (b + k) + g) as f32);
                    f[k] = fmaf_sw(gs[k][g], av, f[k]);
                    f[k] = fmaf_sw(bsv, bv, f[k]);
                }
            }
            for k in 0..m {
                acc = _mm256_add_ps(acc, _mm256_mul_ps(f[k], _mm256_set1_ps(*d.add(b + k))));
            }
            b += m;
        }
    }
    acc
}

/// Fast, bit-exact replacement for `iq_dot_tile_1` on the AVX-VNNI path (all four IQ types).
///
/// Same arithmetic as `iq_dot_tile_1` / the scalar reference, with the per-group f32 chain
/// shortened: every group sum `s = sum(c * q)` satisfies `|s| <= 16 * 67 * 127 = 136144 < 2^18`
/// and every `bs16` satisfies `|B| <= 2032 < 2^11`, so both integer operands have `xl == 0` in
/// the Dekker split of `fmaf_sw`. With `y = yh + yl` (top 10 mantissa bits / remainder),
/// `yh * x` is exact in f32 (`<= 21` significant bits), so `fma(yh, x, z)` equals `fmaf_sw`'s
/// `add(mul(yh, x), z)` bit for bit and the rest of the chain collapses to
/// `add(mul(yl, x), p0)` — the same collapse `iq1s_dot_tile_1` uses. The a/b scales are read
/// from `sc.a`/`sc.b` (split once per group, shared by the 4 interleaved blocks). When a chunk
/// produces a non-finite value (overflow / Inf scale), the chunk is redone with the full
/// guarded replica, so the bits are always the guarded reference's bits.
#[allow(dead_code)]
#[target_feature(enable = "avx2,avxvnni,fma")]
unsafe fn iq_dot_tile_1_fast(
    dt: DType,
    rows: [*const u8; TILE],
    nb: usize,
    sc: &mut Scratch,
    q: *const i8,
    d: *const f32,
    bs16: *const i16,
) -> __m256 {
    const CH: usize = 4;
    let bb = block_bytes(dt);
    let mut acc = _mm256_setzero_ps();
    // SAFETY: the caller guarantees `nb` blocks per row, `q` nb*256 activations, `d` nb scales
    // and `bs16` nb*16 sums; `sc` holds the matching `nb` blocks of scales.
    unsafe {
        let mut b = 0;
        while b < nb {
            let m = CH.min(nb - b);
            let mut gs = [[_mm256_setzero_ps(); 16]; CH];
            for k in 0..m {
                for ib in 0..8 {
                    let mut cv = [_mm256_setzero_si256(); TILE];
                    for i in 0..TILE {
                        cv[i] = codes32(dt, rows[i].add(bb * (b + k)), ib);
                    }
                    let td = transpose8_i32(cv);
                    for sb in 0..2 {
                        let xq = q.add(256 * (b + k) + 32 * ib + 16 * sb) as *const i32;
                        let mut s0 = _mm256_setzero_si256();
                        let mut s1 = _mm256_setzero_si256();
                        s0 = _mm256_dpbusd_avx_epi32(
                            s0,
                            td[4 * sb],
                            _mm256_set1_epi32(xq.add(0).read_unaligned()),
                        );
                        s1 = _mm256_dpbusd_avx_epi32(
                            s1,
                            td[4 * sb + 1],
                            _mm256_set1_epi32(xq.add(1).read_unaligned()),
                        );
                        s0 = _mm256_dpbusd_avx_epi32(
                            s0,
                            td[4 * sb + 2],
                            _mm256_set1_epi32(xq.add(2).read_unaligned()),
                        );
                        s1 = _mm256_dpbusd_avx_epi32(
                            s1,
                            td[4 * sb + 3],
                            _mm256_set1_epi32(xq.add(3).read_unaligned()),
                        );
                        gs[k][2 * ib + sb] =
                            _mm256_cvtepi32_ps(_mm256_add_epi32(s0, s1));
                    }
                }
            }
            let mut f = [_mm256_setzero_ps(); CH];
            for g in 0..16 {
                for k in 0..m {
                    let o = ((b + k) * 16 + g) * TILE;
                    let av = _mm256_loadu_ps(sc.a.as_ptr().add(o));
                    let bv = _mm256_loadu_ps(sc.b.as_ptr().add(o));
                    let (ah, al) = split_hi_lo(av);
                    let (bh, bl) = split_hi_lo(bv);
                    let bsv = _mm256_set1_ps(*bs16.add(16 * (b + k) + g) as f32);
                    // `s` reaches 2^18 (both halves needed); `bs16` stays below 2048 (3-op chain).
                    let (sh, sl) = split_hi_lo(gs[k][g]);
                    f[k] = fma_sw_gen(sh, sl, ah, al, f[k]);
                    f[k] = fma_sw_int(bsv, bh, bl, f[k]);
                }
            }
            let mut finite = true;
            for k in 0..m {
                let mut t = [0f32; TILE];
                _mm256_storeu_ps(t.as_mut_ptr(), f[k]);
                finite &= t.iter().all(|v| v.is_finite());
            }
            if !finite {
                // rare: overflow / Inf scale -> redo this chunk with the full guarded replica
                let mut fb = [_mm256_setzero_ps(); CH];
                for g in 0..16 {
                    for k in 0..m {
                        let o = ((b + k) * 16 + g) * TILE;
                        let av = _mm256_loadu_ps(sc.a.as_ptr().add(o));
                        let bv = _mm256_loadu_ps(sc.b.as_ptr().add(o));
                        let bsv = _mm256_set1_ps(*bs16.add(16 * (b + k) + g) as f32);
                        fb[k] = fmaf_sw(gs[k][g], av, fb[k]);
                        fb[k] = fmaf_sw(bsv, bv, fb[k]);
                    }
                }
                for k in 0..m {
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(fb[k], _mm256_set1_ps(*d.add(b + k))));
                }
            } else {
                for k in 0..m {
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(f[k], _mm256_set1_ps(*d.add(b + k))));
                }
            }
            b += m;
        }
    }
    acc
}

/// `fmaf_sw(x, y, z)` with `y`'s Dekker split (`yh`, `yl`) precomputed, so a scale shared by
/// every token of a group is split once instead of once per token.
///
/// # Safety
/// `avx2` must be available (the caller has checked `avail()`).
#[cfg(not(all(windows, target_env = "gnu")))]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn fmaf_sw_y(x: __m256, y: __m256, yh: __m256, yl: __m256, z: __m256) -> __m256 {
    let _ = (yh, yl); _mm256_fmadd_ps(x, y, z)
}

/// mingw-w64: the scalar `f32::mul_add` is the library's non-fused software `fmaf`; replay it.
#[cfg(all(windows, target_env = "gnu"))]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn fmaf_sw_y(x: __m256, y: __m256, yh: __m256, yl: __m256, z: __m256) -> __m256 {
    let r = _mm256_add_ps(_mm256_mul_ps(x, y), z);
    let hi_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0xFFFF_E000u32 as i32));
    let xh = _mm256_and_ps(x, hi_mask);
    let xl = _mm256_sub_ps(x, xh);
    let p0 = _mm256_add_ps(_mm256_mul_ps(yh, xh), z);
    let p1 = _mm256_mul_ps(yl, xh);
    let p2 = _mm256_mul_ps(yh, xl);
    let t = _mm256_add_ps(_mm256_add_ps(p1, p2), p0);
    let res = _mm256_add_ps(t, _mm256_mul_ps(xl, yl));
    let absr = _mm256_andnot_ps(_mm256_set1_ps(-0.0), r);
    let nle = _mm256_cmp_ps::<_CMP_NLE_UQ>(absr, _mm256_set1_ps(f32::MAX));
    _mm256_blendv_ps(res, r, nle)
}



/// Splits `y` into the Dekker high/low halves used by [`fmaf_sw_y`].
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn split_hi_lo(y: __m256) -> (__m256, __m256) {
    let hi_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0xFFFF_E000u32 as i32));
    let yh = _mm256_and_ps(y, hi_mask);
    (yh, _mm256_sub_ps(y, yh))
}

/// `out(t, i, y)` for a tile of `R` rows (`1..=TILE`) of an IQ type against `toks`, decoding
/// the tile's grid codes ONCE and reusing them for every token (the VNNI path otherwise
/// re-decodes each 4-token group). Same per-token arithmetic as [`iq_tile_rows`] (each token
/// keeps its own `fma(s, a, f); fma(B, b, f)` chain and `acc += f * d[b]` per block), so the
/// values are bit-identical to the one-token path.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,avxvnni,fma")]
pub unsafe fn iq_tile_rows_pre<const R: usize>(
    dt: DType,
    rows: [*const u8; R],
    nb: usize,
    toks: &[(*const i8, *const f32, *const i16)],
    out: &mut dyn FnMut(usize, usize, f32),
    sc: &mut Scratch,
) {
    use std::arch::x86_64::*;
    assert!(R >= 1 && R <= TILE);
    let mut r8 = [rows[R - 1]; TILE];
    r8[..R].copy_from_slice(&rows);
    // IQ1_S, one token, fast kernel (ekernel merge): as in `iq_tile_rows`, skip the general
    // scale unpack and read the bits directly. Bit-identical to the scalar reference; returns
    // `None` on non-finite scales (falls through to the general path below).
    if dt == DType::IQ1S && toks.len() == 1 && iq1s_fast() {
        // SAFETY: caller guarantees `nb` blocks of IQ1_S at each row pointer; one token holds
        // nb blocks of 256 activations, nb scales and nb*16 sums.
        let v = unsafe { iq1s_dot_tile_1(r8, nb, sc, toks[0].0, toks[0].1, toks[0].2) };
        if let Some(a) = v {
            let mut f = [0f32; TILE];
            // SAFETY: 8 writable floats.
            unsafe { _mm256_storeu_ps(f.as_mut_ptr(), a) };
            for i in 0..R {
                out(0, i, f[i]);
            }
            return;
        }
    }
    // IQ2_XXS / IQ2_XS / IQ1_M, one token, fast kernel: vectorised scale unpack, codes consumed
    // straight into vpdpbusd group sums, reference f32 chain. Bit-identical to the scalar
    // reference; `None` on non-finite scales or overflowing chunks falls through below.
    if matches!(dt, DType::IQ2XXS | DType::IQ2XS | DType::IQ1M | DType::IQ3S) && toks.len() == 1 && iq2_fast() {
        // SAFETY: caller guarantees `nb` blocks of `dt` at each row pointer; one token holds
        // nb blocks of 256 activations, nb scales and nb*16 sums.
        let v = unsafe { iq2_dot_tile_1(dt, r8, nb, sc, toks[0].0, toks[0].1, toks[0].2) };
        if let Some(a) = v {
            let mut f = [0f32; TILE];
            // SAFETY: 8 writable floats.
            unsafe { _mm256_storeu_ps(f.as_mut_ptr(), a) };
            for i in 0..R {
                out(0, i, f[i]);
            }
            return;
        }
    }
    // SAFETY: caller guarantees `nb` blocks of `dt` at each row pointer.
    unsafe { unpack_scales(dt, r8, nb, sc) };
    let bb = block_bytes(dt);
    // Pre-decoded codes: `code[(b * 64 + g4) * TILE + r]` = the 4 code bytes of values
    // `4 * g4 .. 4 * g4 + 4` of row `r` in block `b` (the same bytes `codes32` returns,
    // transposed so one i32 lane is one row). Kept in a thread-local buffer so each tile does
    // not allocate.
    thread_local! {
        static CODE: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    CODE.with(|c| {
        let mut code = c.borrow_mut();
        let need = nb * 64 * TILE;
        if code.len() < need {
            code.resize(need, 0);
        }
        // SAFETY: every pointer is inside `r8[i]`'s `nb` blocks; `code` is sized for all blocks.
        unsafe {
            for b in 0..nb {
                for ib in 0..8 {
                    let mut cv = [_mm256_setzero_si256(); TILE];
                    for i in 0..TILE {
                        cv[i] = codes32(dt, r8[i].add(bb * b), ib);
                    }
                    let td = transpose8_i32(cv);
                    for sb in 0..2 {
                        let g4_base = (b * 64 + 4 * (2 * ib + sb)) * TILE;
                        for j in 0..4 {
                            _mm256_storeu_si256(
                                code.as_mut_ptr().add(g4_base + j * TILE) as *mut __m256i,
                                td[4 * sb + j],
                            );
                        }
                    }
                }
            }
        }
        let cp = code.as_ptr();
        // SAFETY: every access stays inside `nb` blocks of `dt` at `r8[i]`, `nb` blocks of the
        // token's activations and scales, and `sc`'s `nb * 16 * TILE` entries.
        unsafe {
            let nt = toks.len();
            // Fixed 4-token groups: the four tokens' independent `fma(s, a, f); fma(B, b, f)`
            // chains interleave (hiding the software FMA's latency), while each token's chain
            // order is unchanged, so the values are the one-token values.
            //
            // The Inf/NaN guard of `fmaf_sw` only changes a value when an intermediate
            // overflows f32 or is NaN, which shows up in the output as non-finite. So the
            // group is computed without the guard first and redone with it when any output is
            // non-finite: the values are always the guarded replica's bits.
            let mut t0 = 0;
            while t0 < nt {
                let g = (nt - t0).min(8);
                let mut qs = [toks[t0].0; 8];
                let mut ds = [toks[t0].1; 8];
                let mut bss = [toks[t0].2; 8];
                for k in 0..g {
                    qs[k] = toks[t0 + k].0;
                    ds[k] = toks[t0 + k].1;
                    bss[k] = toks[t0 + k].2;
                }
                // `$guarded`: false = plain Dekker replica, true = with the Inf/NaN guard.
                macro_rules! run_group {
                    ($guarded:expr) => {{
                        let mut acc = [_mm256_setzero_ps(); 8];
                        for b in 0..nb {
                            let mut f = [_mm256_setzero_ps(); 8];
                            for gg in 0..16 {
                                let o = (b * 16 + gg) * TILE;
                                let av = _mm256_loadu_ps(sc.a.as_ptr().add(o));
                                let bv = _mm256_loadu_ps(sc.b.as_ptr().add(o));
                                // `a` and `b` are the same for every token: split once.
                                let (ah, al) = split_hi_lo(av);
                                let (bh, bl) = split_hi_lo(bv);
                                let c0 = _mm256_loadu_si256(cp.add((b * 64 + 4 * gg) * TILE) as *const __m256i);
                                let c1 = _mm256_loadu_si256(cp.add((b * 64 + 4 * gg + 1) * TILE) as *const __m256i);
                                let c2 = _mm256_loadu_si256(cp.add((b * 64 + 4 * gg + 2) * TILE) as *const __m256i);
                                let c3 = _mm256_loadu_si256(cp.add((b * 64 + 4 * gg + 3) * TILE) as *const __m256i);
                                for k in 0..g {
                                    let xq = qs[k].add(256 * b + 16 * gg) as *const i32;
                                    let mut s0 = _mm256_setzero_si256();
                                    let mut s1 = _mm256_setzero_si256();
                                    s0 = _mm256_dpbusd_avx_epi32(s0, c0, _mm256_set1_epi32(xq.add(0).read_unaligned()));
                                    s1 = _mm256_dpbusd_avx_epi32(s1, c1, _mm256_set1_epi32(xq.add(1).read_unaligned()));
                                    s0 = _mm256_dpbusd_avx_epi32(s0, c2, _mm256_set1_epi32(xq.add(2).read_unaligned()));
                                    s1 = _mm256_dpbusd_avx_epi32(s1, c3, _mm256_set1_epi32(xq.add(3).read_unaligned()));
                                    let sum = _mm256_cvtepi32_ps(_mm256_add_epi32(s0, s1));
                                    let bsv = _mm256_set1_ps(*bss[k].add(16 * b + gg) as f32);
                                    if $guarded {
                                        f[k] = fmaf_sw_y(sum, av, ah, al, f[k]);
                                        f[k] = fmaf_sw_y(bsv, bv, bh, bl, f[k]);
                                    } else if iq_fma() {
                                        // `CAUTREO_IQ_FMA=1`: plain hardware FMA in the
                                        // reference's order; see `iq1s_dot_tile_1`.
                                        f[k] = _mm256_fmadd_ps(sum, av, f[k]);
                                        f[k] = _mm256_fmadd_ps(bsv, bv, f[k]);
                                    } else {
                                        // Same bits as the plain Dekker chain `fmaf(.., ah + al, ..)`: the split
                                        // operands' product is exact in f32 (<= 22 bits), so
                                        // `fmadd(yh, xh, z)` equals `add(mul(yh, xh), z)`; and
                                        // `|bs16| <= 2032 < 2048` is an integer, so its low Dekker
                                        // half is zero and the chain collapses to `fma_sw_int`.
                                        let (sh, sl) = split_hi_lo(sum);
                                        f[k] = fma_sw_gen(sh, sl, ah, al, f[k]);
                                        f[k] = fma_sw_int(bsv, bh, bl, f[k]);
                                    }
                                }
                            }
                            for k in 0..g {
                                let d = *ds[k].add(b);
                                acc[k] = _mm256_add_ps(acc[k], _mm256_mul_ps(f[k], _mm256_set1_ps(d)));
                            }
                        }
                        acc
                    }};
                }
                let acc = run_group!(false);
                let mut finite = true;
                for k in 0..g {
                    let mut v = [0f32; TILE];
                    _mm256_storeu_ps(v.as_mut_ptr(), acc[k]);
                    finite &= v.iter().take(R).all(|x| x.is_finite());
                }
                let acc = if finite { acc } else { run_group!(true) };
                for k in 0..g {
                    let mut v = [0f32; TILE];
                    _mm256_storeu_ps(v.as_mut_ptr(), acc[k]);
                    for (i, &val) in v.iter().enumerate().take(R) {
                        out(t0 + k, i, val);
                    }
                }
                t0 += g;
            }
        }
    });
}

/// `out(t, i, y)` for a tile of `R` rows (`1..=TILE`) of an IQ type against `toks`
/// (`(q, d, bs16)` per token). Tokens go 4 (then 3 or 2, then 1) at a time; every token's values
/// equal the scalar reference bit for bit.
#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn iq_tile_rows<const R: usize>(
    dt: DType,
    rows: [*const u8; R],
    nb: usize,
    toks: &[(*const i8, *const f32, *const i16)],
    out: &mut dyn FnMut(usize, usize, f32),
    sc: &mut Scratch,
) {
    assert!(R >= 1 && R <= TILE);
    let mut r8 = [rows[R - 1]; TILE];
    r8[..R].copy_from_slice(&rows);
    // IQ1_S, one token, fast kernel: skip the general scale unpack and read the bits directly.
    if dt == DType::IQ1S && toks.len() == 1 && iq1s_fast() {
        // SAFETY: caller guarantees `nb` blocks of IQ1_S at each row pointer; one token holds
        // nb blocks of 256 activations, nb scales and nb*16 sums.
        let v = unsafe { iq1s_dot_tile_1(r8, nb, sc, toks[0].0, toks[0].1, toks[0].2) };
        if let Some(a) = v {
            let mut f = [0f32; TILE];
            // SAFETY: 8 writable floats.
            unsafe { _mm256_storeu_ps(f.as_mut_ptr(), a) };
            for i in 0..R {
                out(0, i, f[i]);
            }
            return;
        }
    }
    // IQ2_XXS / IQ2_XS / IQ1_M, one token, fast kernel (same as `iq_tile_rows_pre`).
    if matches!(dt, DType::IQ2XXS | DType::IQ2XS | DType::IQ1M | DType::IQ3S) && toks.len() == 1 && iq2_fast() {
        // SAFETY: as above.
        let v = unsafe { iq2_dot_tile_1(dt, r8, nb, sc, toks[0].0, toks[0].1, toks[0].2) };
        if let Some(a) = v {
            let mut f = [0f32; TILE];
            // SAFETY: 8 writable floats.
            unsafe { _mm256_storeu_ps(f.as_mut_ptr(), a) };
            for i in 0..R {
                out(0, i, f[i]);
            }
            return;
        }
    }
    // SAFETY: caller guarantees `nb` blocks of `dt` at each row pointer.
    unsafe { unpack_scales(dt, r8, nb, sc) };
    let mut t0 = 0;
    while t0 < toks.len() {
        let left = toks.len() - t0;
        let mut emit = |t0: usize, g: usize, accs: &[__m256; 4]| {
            for k in 0..g {
                let mut v = [0f32; TILE];
                // SAFETY: 8 writable floats.
                unsafe { _mm256_storeu_ps(v.as_mut_ptr(), accs[k]) };
                for (i, &val) in v.iter().enumerate().take(R) {
                    out(t0 + k, i, val);
                }
            }
        };
        let (g, accs) = match left {
            n if n >= 4 => {
                let sel = &toks[t0..t0 + 4];
                let qs = [sel[0].0, sel[1].0, sel[2].0, sel[3].0];
                let ds = [sel[0].1, sel[1].1, sel[2].1, sel[3].1];
                let bs = [sel[0].2, sel[1].2, sel[2].2, sel[3].2];
                // SAFETY: every token holds nb blocks of 256 i8, nb scales and nb*16 sums.
                let r = unsafe { iq_dot_tile_g::<4>(dt, r8, nb, sc, qs, ds, bs) };
                (4, r)
            }
            n if n >= 3 => {
                let sel = &toks[t0..t0 + 3];
                let qs = [sel[0].0, sel[1].0, sel[2].0];
                let ds = [sel[0].1, sel[1].1, sel[2].1];
                let bs = [sel[0].2, sel[1].2, sel[2].2];
                // SAFETY: as above.
                let r = unsafe { iq_dot_tile_g::<3>(dt, r8, nb, sc, qs, ds, bs) };
                let mut a = [_mm256_setzero_ps(); 4];
                a[..3].copy_from_slice(&r);
                (3, a)
            }
            n if n >= 2 => {
                let sel = &toks[t0..t0 + 2];
                let qs = [sel[0].0, sel[1].0];
                let ds = [sel[0].1, sel[1].1];
                let bs = [sel[0].2, sel[1].2];
                // SAFETY: as above.
                let r = unsafe { iq_dot_tile_g::<2>(dt, r8, nb, sc, qs, ds, bs) };
                let mut a = [_mm256_setzero_ps(); 4];
                a[..2].copy_from_slice(&r);
                (2, a)
            }
            _ => {
                let sel = &toks[t0..t0 + 1];
                // SAFETY: as above; one token holds nb blocks of 256 i8, nb scales, nb*16 sums.
                let r = unsafe { iq_dot_tile_1_fast(dt, r8, nb, sc, sel[0].0, sel[0].1, sel[0].2) };
                let mut a = [_mm256_setzero_ps(); 4];
                a[0] = r;
                (1, a)
            }
        };
        emit(t0, g, &accs);
        t0 += g;
    }
}

// ------------------------------------------------------------------ K-quant: Q4_K / Q5_K / Q6_K

/// Q4_K (`FIVE` = false) or Q5_K (`FIVE` = true): one tile of 8 rows against `G` tokens.
/// Identical to `kquant_avx2::dot_q45k_g` with `vpdpbusd` in place of `vpmaddubsw` + `vpmaddwd`.
/// `GUARD` = false runs the unguarded Decimal-chain collapse (see `fma_sw_gen`); `GUARD` = true
/// replays `fmaf_sw` exactly (Inf/NaN inputs), used when the unguarded pass yields a non-finite
/// value.
#[target_feature(enable = "avx2,avxvnni,fma")]
#[allow(clippy::needless_range_loop)]
unsafe fn q45k_tile_g<const FIVE: bool, const G: usize, const GUARD: bool>(
    rows: &[*const u8; TILE],
    nb: usize,
    xs: &[XTok<'_>; G],
) -> [__m256; G] {
    let bb: usize = if FIVE { 176 } else { 144 };
    let qo: usize = if FIVE { 48 } else { 16 };
    let m4 = _mm256_set1_epi32(0x0f0f_0f0f);
    let one = _mm256_set1_epi32(0x0101_0101);
    let mut f = [_mm256_setzero_ps(); G];
    // SAFETY: the caller guarantees `nb` blocks of `bb` bytes at each row pointer, and that a
    // token holds `nb` blocks of 256 activations, `nb` scales, `nb*8` 32-value sums and
    // `nb*16` 16-value sums; prefetches never fault.
    unsafe {
        for b in 0..nb {
            for i in 0..TILE {
                let p = rows[i].wrapping_add((b + 2) * bb);
                _mm_prefetch(p as *const i8, _MM_HINT_T0);
                _mm_prefetch(p.wrapping_add(64) as *const i8, _MM_HINT_T0);
                _mm_prefetch(p.wrapping_add(128) as *const i8, _MM_HINT_T0);
                if FIVE {
                    _mm_prefetch(p.wrapping_add(160) as *const i8, _MM_HINT_T0);
                }
            }
            let mut dv = [0f32; TILE];
            let mut dmv = [0f32; TILE];
            let mut scv = [_mm256_setzero_si256(); TILE];
            let mut mv = [_mm256_setzero_si256(); TILE];
            let mut qhv = [_mm256_setzero_si256(); TILE];
            for i in 0..TILE {
                let p = rows[i].add(b * bb);
                dv[i] = h16(p);
                dmv[i] = h16(p.add(2));
                let (sc, mm) = scales_k4(p.add(4));
                scv[i] = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(sc as i64));
                mv[i] = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(mm as i64));
                if FIVE {
                    qhv[i] = ld256(p.add(16));
                }
            }
            let sc_t = transpose8_i32(scv);
            let m_t = transpose8_i32(mv);
            let qh_t = transpose8_i32(qhv);
            let mut acc = [_mm256_setzero_si256(); G];
            for chunk in 0..4 {
                let mut v = [_mm256_setzero_si256(); TILE];
                for i in 0..TILE {
                    v[i] = ld256(rows[i].add(b * bb + qo + 32 * chunk));
                }
                let w = transpose8_i32(v);
                for nib in 0..2 {
                    let j = 2 * chunk + nib;
                    // the weight codes of sub-block j, shared by every token
                    let mut codes = [_mm256_setzero_si256(); TILE];
                    for g in 0..TILE {
                        let mut c = if nib == 0 {
                            _mm256_and_si256(w[g], m4)
                        } else {
                            _mm256_and_si256(_mm256_srli_epi32::<4>(w[g]), m4)
                        };
                        if FIVE {
                            // fifth (high) bit of sub-block j: bit j of qh[l]
                            let hb = _mm256_and_si256(
                                _mm256_srl_epi32(qh_t[g], _mm_cvtsi32_si128(j as i32)),
                                one,
                            );
                            c = _mm256_or_si256(c, _mm256_slli_epi32::<4>(hb));
                        }
                        codes[g] = c;
                    }
                    let scj = sc_t[j];
                    // Two i32 accumulators per token (group pairs): integer addition is
                    // associative, so the final sum is identical, and the two independent chains
                    // per token hide the dpbusd latency (only G chains otherwise).
                    let mut sums0 = [_mm256_setzero_si256(); G];
                    let mut sums1 = [_mm256_setzero_si256(); G];
                    for gg in (0..TILE).step_by(2) {
                        for t in 0..G {
                            let xp = xs[t].q.as_ptr().add(b * QK + 32 * j) as *const i32;
                            sums0[t] = _mm256_dpbusd_avx_epi32(
                                sums0[t],
                                codes[gg],
                                _mm256_set1_epi32(xp.add(gg).read_unaligned()),
                            );
                            sums1[t] = _mm256_dpbusd_avx_epi32(
                                sums1[t],
                                codes[gg + 1],
                                _mm256_set1_epi32(xp.add(gg + 1).read_unaligned()),
                            );
                        }
                    }
                    for t in 0..G {
                        let sums = _mm256_add_epi32(sums0[t], sums1[t]);
                        acc[t] = _mm256_add_epi32(acc[t], _mm256_mullo_epi32(sums, scj));
                    }
                }
            }
            let d = _mm256_loadu_ps(dv.as_ptr());
            let dmin = _mm256_loadu_ps(dmv.as_ptr());
            for t in 0..G {
                // mins term: M = sum_j m_j * B_j (exact i32)
                let bs = xs[t].bs32.as_ptr().add(b * 8);
                let mut msum = _mm256_setzero_si256();
                for j in 0..8 {
                    msum = _mm256_add_epi32(
                        msum,
                        _mm256_mullo_epi32(m_t[j], _mm256_set1_epi32(*bs.add(j) as i32)),
                    );
                }
                let neg_m = _mm256_castsi256_ps(_mm256_xor_si256(
                    _mm256_castps_si256(_mm256_cvtepi32_ps(msum)),
                    _mm256_set1_epi32(i32::MIN),
                ));
                if GUARD {
                    let fm = fmaf_sw(neg_m, dmin, _mm256_setzero_ps());
                    let fb = fmaf_sw(_mm256_cvtepi32_ps(acc[t]), d, fm);
                    f[t] = fmaf_sw(fb, _mm256_set1_ps(*xs[t].d.get_unchecked(b)), f[t]);
                } else {
                    // Same bits as the three `fmaf_sw` calls above: `fmaf_sw`'s `mul(yh, xh)` is
                    // exact in f32 for the split halves, so each step equals `fma_sw_gen`.
                    let (nh, nl) = split_hi_lo(neg_m);
                    let (dh, dl) = split_hi_lo(dmin);
                    let fm = fma_sw_gen(nh, nl, dh, dl, _mm256_setzero_ps());
                    let (ah, al) = split_hi_lo(_mm256_cvtepi32_ps(acc[t]));
                    let (ddh, ddl) = split_hi_lo(d);
                    let fb = fma_sw_gen(ah, al, ddh, ddl, fm);
                    let (fh, fl) = split_hi_lo(fb);
                    let (vh, vl) = split_hi_lo(_mm256_set1_ps(*xs[t].d.get_unchecked(b)));
                    f[t] = fma_sw_gen(fh, fl, vh, vl, f[t]);
                }
            }
        }
    }
    f
}

/// Q6_K: one tile of 8 rows against `G` tokens. Identical to `kquant_avx2::dot_q6k_g` with
/// `vpdpbusd` in place of `vpmaddubsw` + `vpmaddwd`.
#[target_feature(enable = "avx2,avxvnni")]
#[allow(clippy::needless_range_loop)]
unsafe fn q6k_tile_g<const G: usize>(
    rows: &[*const u8; TILE],
    nb: usize,
    xs: &[XTok<'_>; G],
) -> [__m256; G] {
    const BB: usize = 210;
    let m4 = _mm256_set1_epi32(0x0f0f_0f0f);
    let m3 = _mm256_set1_epi32(0x0303_0303);
    let mut f = [_mm256_setzero_ps(); G];
    // SAFETY: the caller guarantees `nb` blocks of 210 bytes at each row pointer, and that a
    // token holds `nb` blocks of 256 activations, `nb` scales and `nb*16` 16-value sums;
    // prefetches never fault.
    unsafe {
        for b in 0..nb {
            for i in 0..TILE {
                let p = rows[i].wrapping_add((b + 2) * BB);
                for c in 0..4 {
                    _mm_prefetch(p.wrapping_add(64 * c) as *const i8, _MM_HINT_T0);
                }
            }
            let mut dv = [0f32; TILE];
            let mut sc0 = [_mm256_setzero_si256(); TILE];
            let mut sc1 = [_mm256_setzero_si256(); TILE];
            for i in 0..TILE {
                let p = rows[i].add(b * BB);
                dv[i] = h16(p.add(208));
                let s = _mm_loadu_si128(p.add(192) as *const __m128i);
                sc0[i] = _mm256_cvtepi8_epi32(s);
                sc1[i] = _mm256_cvtepi8_epi32(_mm_srli_si128::<8>(s));
            }
            let sca = transpose8_i32(sc0);
            let scb = transpose8_i32(sc1);
            let d = _mm256_loadu_ps(dv.as_ptr());
            let mut fb = [_mm256_setzero_ps(); G];
            for half in 0..2 {
                let mut qa = [_mm256_setzero_si256(); TILE];
                let mut qb = [_mm256_setzero_si256(); TILE];
                let mut qh = [_mm256_setzero_si256(); TILE];
                for i in 0..TILE {
                    let p = rows[i].add(b * BB);
                    qa[i] = ld256(p.add(64 * half));
                    qb[i] = ld256(p.add(64 * half + 32));
                    qh[i] = ld256(p.add(128 + 32 * half));
                }
                let qa = transpose8_i32(qa);
                let qb = transpose8_i32(qb);
                let qh = transpose8_i32(qh);
                for c in 0..4 {
                    let src = if c % 2 == 0 { &qa } else { &qb };
                    let s0 = 8 * half + 2 * c;
                    // the 4-bit codes (plus the 2 high bits) of the 8 groups, shared by
                    // every token
                    let mut codes = [_mm256_setzero_si256(); TILE];
                    for g in 0..TILE {
                        let w = src[g];
                        let lo = if c < 2 {
                            _mm256_and_si256(w, m4)
                        } else {
                            _mm256_and_si256(_mm256_srli_epi32::<4>(w), m4)
                        };
                        let hb = _mm256_and_si256(
                            _mm256_srl_epi32(qh[g], _mm_cvtsi32_si128(2 * c as i32)),
                            m3,
                        );
                        codes[g] = _mm256_or_si256(lo, _mm256_slli_epi32::<4>(hb));
                    }
                    let mut sums = [[_mm256_setzero_si256(); 2]; G];
                    for g in 0..TILE {
                        let sb = g / 4;
                        let gi = g % 4;
                        for t in 0..G {
                            let xp = xs[t].q.as_ptr()
                                .add(b * QK + 16 * (s0 + sb) + 4 * gi) as *const i32;
                            let xd = _mm256_set1_epi32(xp.read_unaligned());
                            sums[t][sb] = _mm256_dpbusd_avx_epi32(sums[t][sb], codes[g], xd);
                        }
                    }
                    for sb in 0..2 {
                        let s = s0 + sb;
                        let sc = if s < 8 { sca[s] } else { scb[s - 8] };
                        let dsc = _mm256_mul_ps(d, _mm256_cvtepi32_ps(sc));
                        for t in 0..G {
                            let bs = *xs[t].bs16.get_unchecked(b * 16 + s) as i32;
                            let v = _mm256_sub_epi32(sums[t][sb], _mm256_set1_epi32(32 * bs));
                            fb[t] = fmaf_sw(_mm256_cvtepi32_ps(v), dsc, fb[t]);
                        }
                    }
                }
            }
            for t in 0..G {
                f[t] = fmaf_sw(fb[t], _mm256_set1_ps(*xs[t].d.get_unchecked(b)), f[t]);
            }
        }
    }
    f
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,avxvnni,fma")]
unsafe fn kq_emit<const G: usize>(
    dt: DType,
    rows: &[*const u8; TILE],
    nb: usize,
    xs: &[XTok<'_>; G],
    r: usize,
    t0: usize,
    out: &mut dyn FnMut(usize, usize, f32),
) {
    // SAFETY: caller guarantees `nb` blocks of `dt` at each row pointer and `nb` activation
    // blocks per token.
    let fs = unsafe {
        match dt {
            DType::Q4K => q45k_tile_g::<false, G, false>(rows, nb, xs),
            DType::Q5K => q45k_tile_g::<true, G, false>(rows, nb, xs),
            _ => q6k_tile_g::<G>(rows, nb, xs),
        }
    };
    // The unguarded Dekker collapse equals `fmaf_sw` unless an intermediate overflows f32 or is
    // NaN, which shows up in the output as non-finite: redo the tile with the guarded replay.
    let mut finite = true;
    for t in 0..G {
        let mut v = [0f32; TILE];
        // SAFETY: 8 writable floats.
        unsafe { _mm256_storeu_ps(v.as_mut_ptr(), fs[t]) };
        finite &= v.iter().take(r).all(|x| x.is_finite());
    }
    let fs = if finite || !matches!(dt, DType::Q4K | DType::Q5K) {
        fs
    } else {
        // SAFETY: as above.
        unsafe {
            match dt {
                DType::Q4K => q45k_tile_g::<false, G, true>(rows, nb, xs),
                DType::Q5K => q45k_tile_g::<true, G, true>(rows, nb, xs),
                _ => q6k_tile_g::<G>(rows, nb, xs),
            }
        }
    };
    for t in 0..G {
        let mut v = [0f32; TILE];
        // SAFETY: 8 writable floats.
        unsafe { _mm256_storeu_ps(v.as_mut_ptr(), fs[t]) };
        for (i, &val) in v.iter().enumerate().take(r) {
            out(t0 + t, i, val);
        }
    }
}

/// `out(t, i, y)` for a tile of `R` rows (`1..=TILE`) of Q4_K / Q5_K / Q6_K against `xs`.
/// Tokens are handled 4 (then 3 or 2, then 1) at a time; the single-token group uses the same
/// `vpdpbusd` kernel with `G = 1` (same arithmetic as the `G > 1` and scalar chains).
#[target_feature(enable = "avx2,avxvnni,fma")]
pub unsafe fn kq_tile_rows<const R: usize>(
    dt: DType,
    rows: [*const u8; R],
    nb: usize,
    xs: &[XTok<'_>],
    out: &mut dyn FnMut(usize, usize, f32),
) {
    assert!(R >= 1 && R <= TILE);
    let mut r8 = [rows[R - 1]; TILE];
    r8[..R].copy_from_slice(&rows);
    let gmax = crate::kquant_avx2::gmax();
    let mut t = 0;
    while t < xs.len() {
        let left = xs.len() - t;
        if left >= 16 && gmax >= 16 {
            let g: [XTok<'_>; 16] = std::array::from_fn(|i| xs[t + i]);
            // SAFETY: caller guarantees `nb` blocks of `dt` at each row pointer and `nb`
            // activation blocks per token.
            unsafe { kq_emit::<16>(dt, &r8, nb, &g, R, t, out) };
            t += 16;
        } else if left >= 8 && gmax >= 8 {
            let g: [XTok<'_>; 8] = std::array::from_fn(|i| xs[t + i]);
            // SAFETY: as above.
            unsafe { kq_emit::<8>(dt, &r8, nb, &g, R, t, out) };
            t += 8;
        } else if left >= 4 && gmax >= 4 {
            let g: [XTok<'_>; 4] = [xs[t], xs[t + 1], xs[t + 2], xs[t + 3]];
            // SAFETY: caller guarantees `nb` blocks of `dt` at each row pointer and `nb`
            // activation blocks per token.
            unsafe { kq_emit::<4>(dt, &r8, nb, &g, R, t, out) };
            t += 4;
        } else if left >= 3 {
            let g: [XTok<'_>; 3] = [xs[t], xs[t + 1], xs[t + 2]];
            // SAFETY: as above.
            unsafe { kq_emit::<3>(dt, &r8, nb, &g, R, t, out) };
            t += 3;
        } else if left >= 2 {
            let g: [XTok<'_>; 2] = [xs[t], xs[t + 1]];
            // SAFETY: as above.
            unsafe { kq_emit::<2>(dt, &r8, nb, &g, R, t, out) };
            t += 2;
        } else {
            let g: [XTok<'_>; 1] = [xs[t]];
            // SAFETY: as above.
            unsafe { kq_emit::<1>(dt, &r8, nb, &g, R, t, out) };
            t += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iq::{dot_ref as ref_dot, unpack as ref_unpack, Unp};
    use crate::testkit::{random_weights, Rng};

    const IQ_TYPES: [DType; 5] = [DType::IQ1S, DType::IQ1M, DType::IQ2XXS, DType::IQ2XS, DType::IQ3S];
    const KQ_TYPES: [DType; 3] = [DType::Q4K, DType::Q5K, DType::Q6K];

    fn q8_token(rng: &mut Rng, nb: usize) -> (Vec<i8>, Vec<f32>, Vec<i16>) {
        let q: Vec<i8> = (0..nb * 256).map(|_| rng.int(0, 254) as i8 - 127).collect();
        let d: Vec<f32> = (0..nb).map(|_| rng.range(0.0005, 0.01)).collect();
        let mut bs16 = vec![0i16; nb * 16];
        for b in 0..nb {
            for g in 0..16 {
                bs16[16 * b + g] = q[256 * b + 16 * g..256 * b + 16 * g + 16]
                    .iter()
                    .map(|&v| v as i16)
                    .sum();
            }
        }
        (q, d, bs16)
    }

    #[test]
    fn avxvnni_detected_on_this_cpu() {
        // Informational: the kernels skip themselves when the CPU lacks AVX-VNNI.
        eprintln!(
            "avxvnni={} avail={}",
            is_x86_feature_detected!("avxvnni"),
            avail()
        );
    }

    /// The pre-decode kernel (`iq_tile_rows_pre`, production) equals the per-token kernel
    /// (`iq_tile_rows`) bit for bit, for every token count and dtype.
    #[test]
    fn iq_tile_rows_pre_equals_per_token_kernel() {
        if !avail() {
            return;
        }
        let mut rng = Rng::new(0x9a11);
        for dt in IQ_TYPES {
            for nb in [1usize, 2, 5] {
                let rows = 2 * TILE;
                let bytes = random_weights(&mut rng, dt, rows, nb * 256);
                let bb = dt.block_bytes();
                for nt in [1usize, 2, 3, 4, 5, 8, 11] {
                    let toks: Vec<_> = (0..nt).map(|_| q8_token(&mut rng, nb)).collect();
                    let ptrs: Vec<(*const i8, *const f32, *const i16)> = toks
                        .iter()
                        .map(|(q, d, b)| (q.as_ptr(), d.as_ptr(), b.as_ptr()))
                        .collect();
                    let mut a = vec![vec![f32::NAN; rows]; nt];
                    let mut b = vec![vec![f32::NAN; rows]; nt];
                    crate::iq_avx2::with_scratch(nb, |sc| {
                        let mut r = 0;
                        while r < rows {
                            let k = (rows - r).min(TILE);
                            let p: [*const u8; TILE] = std::array::from_fn(|i| {
                                bytes[(r + i.min(k - 1)) * nb * bb..].as_ptr()
                            });
                            // SAFETY: both kernels require nb blocks at each row pointer.
                            unsafe {
                                iq_tile_rows::<TILE>(dt, p, nb, &ptrs, &mut |t, i, v| {
                                    if i < k {
                                        a[t][r + i] = v;
                                    }
                                }, sc);
                                iq_tile_rows_pre::<TILE>(dt, p, nb, &ptrs, &mut |t, i, v| {
                                    if i < k {
                                        b[t][r + i] = v;
                                    }
                                }, sc);
                            }
                            r += k;
                        }
                    });
                    for t in 0..nt {
                        for r in 0..rows {
                            assert_eq!(
                                a[t][r].to_bits(),
                                b[t][r].to_bits(),
                                "{dt:?} nb={nb} nt={nt} token {t} row {r}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// IQ tile: `iq_tile_rows` equals the scalar reference bit for bit for every row and token,
    /// including partial tiles and every token group size (1, 2, 3, 4, 5, 8).
    #[test]
    fn iq_tile_rows_matches_scalar_bits() {
        if !avail() {
            return;
        }
        let mut rng = Rng::new(0x7711);
        for dt in IQ_TYPES {
            for nb in [1usize, 2, 5] {
                let rows = 3 * TILE;
                let bytes = random_weights(&mut rng, dt, rows, nb * 256);
                let bb = dt.block_bytes();
                for nt in [1usize, 2, 3, 4, 5, 8] {
                    let toks: Vec<_> = (0..nt).map(|_| q8_token(&mut rng, nb)).collect();
                    let ptrs: Vec<(*const i8, *const f32, *const i16)> = toks
                        .iter()
                        .map(|(q, d, b)| (q.as_ptr(), d.as_ptr(), b.as_ptr()))
                        .collect();
                    let mut got = vec![vec![f32::NAN; rows]; toks.len()];
                    crate::iq_avx2::with_scratch(nb, |sc| {
                        let mut r = 0;
                        while r < rows {
                            let k = (rows - r).min(TILE);
                            let p: [*const u8; TILE] = std::array::from_fn(|i| {
                                bytes[(r + i.min(k - 1)) * nb * bb..].as_ptr()
                            });
                            // SAFETY: avxvnni checked by `avail()`; TILE row pointers each with
                            // nb blocks.
                            unsafe {
                                iq_tile_rows::<TILE>(
                                    dt,
                                    p,
                                    nb,
                                    &ptrs,
                                    &mut |t, i, v| {
                                        if i < k {
                                            got[t][r + i] = v;
                                        }
                                    },
                                    sc,
                                )
                            };
                            r += k;
                        }
                    });
                    let mut want = Unp::default();
                    for t in 0..toks.len() {
                        let (q, d, bs16) = &toks[t];
                        for r in 0..rows {
                            let mut f = 0f32;
                            for b in 0..nb {
                                ref_unpack(
                                    dt,
                                    &bytes[(r * nb + b) * bb..(r * nb + b + 1) * bb],
                                    &mut want,
                                );
                                f += ref_dot(
                                    &want,
                                    &q[256 * b..256 * b + 256],
                                    &bs16[16 * b..16 * b + 16],
                                    d[b],
                                );
                            }
                            assert_eq!(
                                got[t][r].to_bits(),
                                f.to_bits(),
                                "{dt:?} nb={nb} nt={nt} token {t} row {r}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// IQ2_XXS / IQ2_XS / IQ1_M one-token fast kernel: bit-identical to the scalar reference for
    /// every row, on random tokens, extreme tokens (q = +-127) and non-finite scales (fallback).
    #[test]
    fn iq2_fast_matches_scalar_bits() {
        if !iq2_fast() {
            eprintln!("iq2_fast() false on this CPU: skipped");
            return;
        }
        let mut rng = Rng::new(0x1f7);
        for dt in [DType::IQ2XXS, DType::IQ2XS, DType::IQ1M, DType::IQ3S] {
            for nb in [1usize, 2, 5, 7, 16] {
                let rows = 3 * TILE;
                let bytes = random_weights(&mut rng, dt, rows, nb * 256);
                let bb = dt.block_bytes();
                let tok = q8_token(&mut rng, nb);
                let mut tok_big = tok.clone();
                for v in tok_big.0.iter_mut() {
                    *v = if rng.next_u64() & 1 == 0 { 127 } else { -127 };
                }
                for b in 0..nb {
                    for g in 0..16 {
                        tok_big.2[16 * b + g] = tok_big.0[256 * b + 16 * g..256 * b + 16 * g + 16]
                            .iter()
                            .map(|&v| v as i16)
                            .sum();
                    }
                }
                for (tag, t) in [("rand", &tok), ("max", &tok_big)] {
                    let ptrs = [(t.0.as_ptr(), t.1.as_ptr(), t.2.as_ptr())];
                    let mut got = vec![f32::NAN; rows];
                    crate::iq_avx2::with_scratch(nb, |sc| {
                        let mut r = 0;
                        while r < rows {
                            let k = (rows - r).min(TILE);
                            let p: [*const u8; TILE] = std::array::from_fn(|i| {
                                bytes[(r + i.min(k - 1)) * nb * bb..].as_ptr()
                            });
                            // SAFETY: iq2_fast() checked above; TILE row pointers, nb blocks each.
                            unsafe {
                                iq_tile_rows::<TILE>(dt, p, nb, &ptrs, &mut |_, i, v| {
                                    if i < k {
                                        got[r + i] = v;
                                    }
                                }, sc);
                            }
                            r += k;
                        }
                    });
                    let mut want = Unp::default();
                    for r in 0..rows {
                        let mut f = 0f32;
                        for b in 0..nb {
                            ref_unpack(
                                dt,
                                &bytes[(r * nb + b) * bb..(r * nb + b + 1) * bb],
                                &mut want,
                            );
                            f += ref_dot(
                                &want,
                                &t.0[256 * b..256 * b + 256],
                                &t.2[16 * b..16 * b + 16],
                                t.1[b],
                            );
                        }
                        assert_eq!(
                            got[r].to_bits(),
                            f.to_bits(),
                            "{dt:?} fast nb={nb} {tag} row {r}: got {} want {}",
                            got[r],
                            f
                        );
                    }
                }
            }
        }
    }

    /// IQ2 fast kernel with a non-finite scale falls back to the general kernel and gives the
    /// scalar reference's bits.
    #[test]
    fn iq2_fast_nonfinite_scale_falls_back() {
        if !iq2_fast() {
            return;
        }
        let mut rng = Rng::new(0x1f8);
        for dt in [DType::IQ2XXS, DType::IQ2XS, DType::IQ1M, DType::IQ3S] {
            let (nb, rows) = (2usize, TILE);
            let bb = dt.block_bytes();
            let mut bytes = random_weights(&mut rng, dt, rows, nb * 256);
            let o = (3 * nb + 1) * bb;
            if dt == DType::IQ1M {
                // set the packed f16 d's exponent to all ones (0x7C00) through the top nibbles
                for i in 0..4 {
                    bytes[o + 48 + 2 * i..o + 50 + 2 * i].copy_from_slice(&0x7C00u16.to_le_bytes());
                }
            } else {
                bytes[o..o + 2].copy_from_slice(&0x7C00u16.to_le_bytes());
            }
            let t = q8_token(&mut rng, nb);
            let ptrs = [(t.0.as_ptr(), t.1.as_ptr(), t.2.as_ptr())];
            let mut got = vec![f32::NAN; rows];
            crate::iq_avx2::with_scratch(nb, |sc| {
                let p: [*const u8; TILE] = std::array::from_fn(|i| bytes[i * nb * bb..].as_ptr());
                // SAFETY: iq2_fast() checked; TILE rows of nb blocks.
                unsafe {
                    iq_tile_rows::<TILE>(dt, p, nb, &ptrs, &mut |_, i, v| got[i] = v, sc)
                };
            });
            let mut want = Unp::default();
            for r in 0..rows {
                let mut f = 0f32;
                for b in 0..nb {
                    ref_unpack(dt, &bytes[(r * nb + b) * bb..(r * nb + b + 1) * bb], &mut want);
                    f += ref_dot(
                        &want,
                        &t.0[256 * b..256 * b + 256],
                        &t.2[16 * b..16 * b + 16],
                        t.1[b],
                    );
                }
                assert_eq!(got[r].to_bits(), f.to_bits(), "{dt:?} inf row {r}");
            }
        }
    }

    /// IQ1_S one-token fast kernel: bit-identical to the scalar reference for every row, for
    /// every group-sum range (random tokens and extreme tokens whose group sums exceed 2048,
    /// which need the xl terms of the FMA chain).
    #[test]
    fn iq1s_fast_matches_scalar_bits() {
        if !iq1s_fast() {
            eprintln!("iq1s_fast() false on this CPU: skipped");
            return;
        }
        let mut rng = Rng::new(0x1f5);
        for nb in [1usize, 2, 5, 7, 16] {
            let rows = 3 * TILE;
            let bytes = random_weights(&mut rng, DType::IQ1S, rows, nb * 256);
            let bb = DType::IQ1S.block_bytes();
            let tok = q8_token(&mut rng, nb);
            // extreme token: all q = +-127 -> group sums up to 2 * 16 * 127 = 4064 (|s| >= 2048)
            let mut tok_big = tok.clone();
            for v in tok_big.0.iter_mut() {
                *v = if rng.next_u64() & 1 == 0 { 127 } else { -127 };
            }
            for b in 0..nb {
                for g in 0..16 {
                    tok_big.2[16 * b + g] = tok_big.0[256 * b + 16 * g..256 * b + 16 * g + 16]
                        .iter()
                        .map(|&v| v as i16)
                        .sum();
                }
            }
            for (tag, t) in [("rand", &tok), ("max", &tok_big)] {
                let ptrs = [(t.0.as_ptr(), t.1.as_ptr(), t.2.as_ptr())];
                let mut got = vec![f32::NAN; rows];
                crate::iq_avx2::with_scratch(nb, |sc| {
                    let mut r = 0;
                    while r < rows {
                        let k = (rows - r).min(TILE);
                        let p: [*const u8; TILE] = std::array::from_fn(|i| {
                            bytes[(r + i.min(k - 1)) * nb * bb..].as_ptr()
                        });
                        // SAFETY: iq1s_fast() checked above; TILE row pointers, nb blocks each.
                        unsafe {
                            iq_tile_rows::<TILE>(DType::IQ1S, p, nb, &ptrs, &mut |_, i, v| {
                                if i < k {
                                    got[r + i] = v;
                                }
                            }, sc);
                        }
                        r += k;
                    }
                });
                let mut want = Unp::default();
                for r in 0..rows {
                    let mut f = 0f32;
                    for b in 0..nb {
                        ref_unpack(
                            DType::IQ1S,
                            &bytes[(r * nb + b) * bb..(r * nb + b + 1) * bb],
                            &mut want,
                        );
                        f += ref_dot(
                            &want,
                            &t.0[256 * b..256 * b + 256],
                            &t.2[16 * b..16 * b + 16],
                            t.1[b],
                        );
                    }
                    assert_eq!(
                        got[r].to_bits(),
                        f.to_bits(),
                        "fast nb={nb} {tag} row {r}: got {} want {}",
                        got[r],
                        f
                    );
                }
            }
        }
    }

    /// IQ1_S fast kernel with an infinite scale falls back to the general kernel and gives the
    /// same bits as the scalar reference (Inf/NaN branch of `fmaf_sw`).
    #[test]
    fn iq1s_fast_nonfinite_scale_falls_back() {
        if !iq1s_fast() {
            return;
        }
        let mut rng = Rng::new(0x1f6);
        let (nb, rows) = (2usize, TILE);
        let bb = DType::IQ1S.block_bytes();
        let mut bytes = random_weights(&mut rng, DType::IQ1S, rows, nb * 256);
        // set row 3's block 1 scale to +Inf (0x7C00)
        let o = (3 * nb + 1) * bb;
        bytes[o..o + 2].copy_from_slice(&0x7C00u16.to_le_bytes());
        let t = q8_token(&mut rng, nb);
        let ptrs = [(t.0.as_ptr(), t.1.as_ptr(), t.2.as_ptr())];
        let mut got = vec![f32::NAN; rows];
        crate::iq_avx2::with_scratch(nb, |sc| {
            let p: [*const u8; TILE] = std::array::from_fn(|i| bytes[i * nb * bb..].as_ptr());
            // SAFETY: iq1s_fast() checked; TILE rows of nb blocks.
            unsafe {
                iq_tile_rows::<TILE>(DType::IQ1S, p, nb, &ptrs, &mut |_, i, v| got[i] = v, sc)
            };
        });
        let mut want = Unp::default();
        for r in 0..rows {
            let mut f = 0f32;
            for b in 0..nb {
                ref_unpack(
                    DType::IQ1S,
                    &bytes[(r * nb + b) * bb..(r * nb + b + 1) * bb],
                    &mut want,
                );
                f += ref_dot(&want, &t.0[256 * b..256 * b + 256], &t.2[16 * b..16 * b + 16], t.1[b]);
            }
            assert_eq!(got[r].to_bits(), f.to_bits(), "nonfinite row {r}");
        }
    }

    /// K-quant tile: `kq_tile_rows` equals the scalar reference bit for bit for every row and
    /// token, for full and partial tiles, every token group size and several block counts.
    #[test]
    fn kq_tile_rows_matches_scalar_bits() {
        if !avail() {
            return;
        }
        let mut rng = Rng::new(0x7a13a);
        for dt in KQ_TYPES {
            for &(rows, nb, nt) in &[
                (8usize, 2usize, 1usize),
                (8, 2, 2),
                (5, 3, 3),
                (8, 2, 4),
                (13, 1, 5),
                (8, 2, 8),
                (19, 2, 7),
                (1, 1, 1),
                // G = 16 and a 16 + 8 + 4 + 3 + 2 + 1 remainder chain
                (8, 2, 16),
                (8, 2, 17),
                (13, 1, 31),
                (5, 2, 32),
            ] {
                let bytes = random_weights(&mut rng, dt, rows, nb * 256);
                let bb = dt.block_bytes();
                let xv: Vec<f32> = (0..nt * nb * 256)
                    .map(|_| ((rng.int(0, 1000) as f32) / 500.0) - 1.0)
                    .collect();
                let mut xq = crate::kquant::XQ8K::default();
                xq.quantize(&xv, nt);
                let toks: Vec<_> = (0..nt).map(|t| crate::kquant::tok_for_test(&xq, t)).collect();
                let mut got = vec![vec![f32::NAN; rows]; nt];
                let mut r = 0;
                while r < rows {
                    let k = (rows - r).min(TILE);
                    let p: [*const u8; TILE] = std::array::from_fn(|i| {
                        bytes[(r + i.min(k - 1)) * nb * bb..].as_ptr()
                    });
                    // SAFETY: avxvnni checked by `avail()`; TILE row pointers each with nb blocks.
                    unsafe {
                        kq_tile_rows::<TILE>(dt, p, nb, &toks, &mut |t, i, v| {
                            if i < k {
                                got[t][r + i] = v;
                            }
                        })
                    };
                    r += k;
                }
                for t in 0..nt {
                    for row in 0..rows {
                        let want = crate::kquant::dot_ref_tok_for_test(
                            dt,
                            &bytes[row * nb * bb..(row + 1) * nb * bb],
                            &xq,
                            t,
                        );
                        assert_eq!(
                            got[t][row].to_bits(),
                            want.to_bits(),
                            "{dt:?} rows={rows} nb={nb} nt={nt} token {t} row {row}"
                        );
                    }
                }
            }
        }
    }

    /// A/B: the VNNI kernels equal the AVX2 kernels bit for bit on the same input (when the
    /// AVX2 kernels are available on this platform).
    #[test]
    fn vnni_equals_avx2_kernels() {
        if !avail() || !crate::kquant_avx2::avail() || !crate::iq_avx2::avail() {
            return;
        }
        let mut rng = Rng::new(0x0a2b);
        for dt in IQ_TYPES {
            let nb = 2usize;
            let rows = 8usize;
            let bytes = random_weights(&mut rng, dt, rows, nb * 256);
            let bb = dt.block_bytes();
            let (q, d, bs) = q8_token(&mut rng, nb);
            let ptrs = [(q.as_ptr(), d.as_ptr(), bs.as_ptr())];
            let p: [*const u8; TILE] = std::array::from_fn(|i| bytes[i * nb * bb..].as_ptr());
            let mut a = vec![f32::NAN; rows];
            let mut b = vec![f32::NAN; rows];
            crate::iq_avx2::with_scratch(nb, |sc| {
                // SAFETY: both avail() checked above.
                unsafe {
                    iq_tile_rows::<TILE>(dt, p, nb, &ptrs, &mut |_, i, v| a[i] = v, sc);
                    crate::iq_avx2::tile_rows::<TILE>(dt, p, nb, &ptrs, &mut |_, i, v| b[i] = v, sc);
                }
            });
            assert_eq!(a, b, "{dt:?}");
        }
        for dt in KQ_TYPES {
            let (nb, rows) = (2usize, 8usize);
            let bytes = random_weights(&mut rng, dt, rows, nb * 256);
            let bb = dt.block_bytes();
            let xv: Vec<f32> = (0..nb * 256)
                .map(|_| ((rng.int(0, 1000) as f32) / 500.0) - 1.0)
                .collect();
            let mut xq = crate::kquant::XQ8K::default();
            xq.quantize(&xv, 1);
            let toks = [crate::kquant::tok0_for_test(&xq)];
            let p: [*const u8; TILE] = std::array::from_fn(|i| bytes[i * nb * bb..].as_ptr());
            let mut a = vec![f32::NAN; rows];
            let mut b = vec![f32::NAN; rows];
            // SAFETY: both avail() checked above.
            unsafe {
                kq_tile_rows::<TILE>(dt, p, nb, &toks, &mut |_, i, v| a[i] = v);
                crate::kquant_avx2::tile_rows::<TILE>(dt, p, nb, &toks, &mut |_, i, v| b[i] = v);
            }
            assert_eq!(a, b, "{dt:?}");
        }
    }


}
