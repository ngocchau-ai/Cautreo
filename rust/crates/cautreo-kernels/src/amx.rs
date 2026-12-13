//! Intel AMX (tile) path for Q4_K and Q6_K weights times a batch of int8 activations.
//!
//! AMX exists on recent Xeon server CPUs (Sapphire Rapids and later), not on laptop or desktop
//! chips, so this path only ever helps servers / VPS hosts; every other CPU keeps the
//! AVX-512 VNNI or scalar kernels.
//!
//! The weights are never repacked in memory: each thread unpacks one 16-row group's codes
//! into a small scratch buffer (16 x cols bytes) and runs every token tile over it. Per
//! sub-block the tile unit produces the exact i32 dots `S_j` for 16 rows x 16 tokens, and the
//! f32 epilogue applies the scales in exactly the order of `dot_q45k_ref` / `dot_q6k_ref`, so
//! the results are bit-identical to the scalar references (and to the VNNI kernels).
use crate::kquant::{XQ8K, QK, Q4K_BYTES, Q6K_BYTES};
use cautreo_tensor::kquant::q6k_codes;
use cautreo_tensor::{f16_to_f32, DType, WeightView};
use std::arch::asm;
use std::arch::x86_64::*;

/// AMX-INT8 is present, the OS granted the tile state and `CAUTREO_KQ_AMX` is not `0`.
pub fn amx_ok() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| {
        if std::env::var("CAUTREO_KQ_AMX").as_deref() == Ok("0") || !crate::kquant::simd_ok() {
            return false;
        }
        // CPUID.(7,0):EDX bit 24 AMX-TILE, bit 25 AMX-INT8
        let r = __cpuid_count(7, 0);
        if r.edx & (3 << 24) != 3 << 24 {
            return false;
        }
        // Linux: ask for the XTILEDATA state (arch_prctl ARCH_REQ_XCOMP_PERM, feature 18)
        let ret: i64;
        // SAFETY: plain syscall with register arguments, no memory touched.
        unsafe {
            asm!("syscall", inlateout("rax") 158i64 => ret, in("rdi") 0x1023i64, in("rsi") 18i64,
                 lateout("rcx") _, lateout("r11") _, options(nostack));
        }
        ret == 0
    })
}

/// Smallest batch that uses tiles (below it the VNNI kernels win: the unpack is not amortised).
pub fn min_tokens() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("CAUTREO_KQ_AMX_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(32))
}

#[repr(C, align(64))]
struct Cfg([u8; 64]);

impl Cfg {
    /// Q4_K: tmm0/tmm2 A (16 x 64 bytes), tmm1/tmm3 B (16 rows x 64 bytes), tmm4/tmm5 C.
    fn q4() -> Cfg {
        let mut c = Cfg([0; 64]);
        c.0[0] = 1;
        for t in 0..6 {
            c.0[16 + 2 * t..18 + 2 * t].copy_from_slice(&64u16.to_le_bytes());
            c.0[48 + t] = 16;
        }
        c
    }

    /// tmm0/tmm2: A (16 rows x `ka` bytes), tmm1/tmm3: B (`ka/4` rows x 64 bytes),
    /// tmm4..7: C (16 x 16 i32).
    fn new(ka: u16) -> Cfg {
        let mut c = Cfg([0; 64]);
        c.0[0] = 1;
        let mut set = |t: usize, rows: u8, colsb: u16| {
            c.0[16 + 2 * t..18 + 2 * t].copy_from_slice(&colsb.to_le_bytes());
            c.0[48 + t] = rows;
        };
        for t in [0, 2] {
            set(t, 16, ka);
        }
        for t in [1, 3] {
            set(t, (ka / 4) as u8, 64);
        }
        for t in 4..8 {
            set(t, 16, 64);
        }
        c
    }
}

#[repr(C, align(64))]
struct CBuf([[[i32; 16]; 16]; 4]);

#[derive(Default)]
struct Scratch {
    a: Vec<u8>,
    dsc: Vec<f32>,
    dmin: Vec<f32>,
    mp: Vec<i32>,
    f: Vec<f32>,
}

thread_local! {
    static SCR: std::cell::RefCell<Scratch> = std::cell::RefCell::new(Scratch::default());
}

/// Four sub-blocks: C[k] = A[k] x B[k] for k = 0..4, A k-th at `a + k*astep` (row stride `sa`),
/// B k-th at `b + k*bstep` (row stride 64), C stored to `c` (4 x 1 KiB).
#[inline(always)]
unsafe fn four(a: *const u8, sa: usize, astep: usize, b: *const i8, bstep: usize, c: *mut CBuf) {
    // SAFETY: caller guarantees the tile shapes configured by `Cfg::new` fit the buffers.
    unsafe {
        asm!(
            "tilezero tmm4", "tilezero tmm5", "tilezero tmm6", "tilezero tmm7",
            "tileloadd tmm0, [{a0} + {sa}*1]", "tileloadd tmm1, [{b0} + {s64}*1]", "tdpbusd tmm4, tmm0, tmm1",
            "tileloadd tmm2, [{a1} + {sa}*1]", "tileloadd tmm3, [{b1} + {s64}*1]", "tdpbusd tmm5, tmm2, tmm3",
            "tileloadd tmm0, [{a2} + {sa}*1]", "tileloadd tmm1, [{b2} + {s64}*1]", "tdpbusd tmm6, tmm0, tmm1",
            "tileloadd tmm2, [{a3} + {sa}*1]", "tileloadd tmm3, [{b3} + {s64}*1]", "tdpbusd tmm7, tmm2, tmm3",
            "tilestored [{c} + {s64}*1], tmm4",
            "tilestored [{c} + {s64}*1 + 1024], tmm5",
            "tilestored [{c} + {s64}*1 + 2048], tmm6",
            "tilestored [{c} + {s64}*1 + 3072], tmm7",
            a0 = in(reg) a, a1 = in(reg) a.add(astep), a2 = in(reg) a.add(2 * astep), a3 = in(reg) a.add(3 * astep),
            b0 = in(reg) b, b1 = in(reg) b.add(bstep), b2 = in(reg) b.add(2 * bstep), b3 = in(reg) b.add(3 * bstep),
            sa = in(reg) sa, s64 = in(reg) 64usize, c = in(reg) c,
            options(nostack),
        );
    }
}

/// `ys[t*ld + r] = (W x_t)[r]` for rows `[0, 16*(rows/16))` through tiles; returns how many rows
/// were done (the caller finishes the tail).
///
/// # Safety
/// `amx_ok()`; `xq` holds `n` tokens with tile buffers; ys writable at `t*ld + r`.
pub(crate) unsafe fn matmul(w: &WeightView<'_>, xq: &XQ8K, n: usize, ys: *mut f32, ld: usize) -> usize {
    let groups = w.rows / 16;
    if groups == 0 {
        return 0;
    }
    SCR.with(|s| {
        let mut s = s.borrow_mut();
        // SAFETY: forwarded contract.
        unsafe {
            match w.dtype {
                DType::Q4K => q4k(w, xq, n, ys, ld, groups, &mut s),
                _ => q6k(w, xq, n, ys, ld, groups, &mut s),
            }
        }
    });
    16 * groups
}

/// One Q4_K super-block for 16 rows x 16 tokens: the integer scales enter the tiles split as
/// `sc = (sc & 3) + 4*(sc >> 2)`, so both code copies stay below 256 and the exact integer
/// `A = sum_j sc_j * S_j` is `C1 + 4*C2`, with the full 64-byte tile depth.
#[inline(always)]
unsafe fn q4_block(a1: *const u8, a2: *const u8, b: *const i8, c: *mut CBuf) {
    // SAFETY: caller guarantees 4 KiB of A1, A2 and B, and the `Cfg::q4` shapes.
    unsafe {
        asm!(
            "tilezero tmm4", "tilezero tmm5",
            "tileloadd tmm1, [{b} + {s}*1]", "tileloadd tmm0, [{a1} + {s}*1]", "tileloadd tmm2, [{a2} + {s}*1]",
            "tdpbusd tmm4, tmm0, tmm1", "tdpbusd tmm5, tmm2, tmm1",
            "tileloadd tmm3, [{b} + {s}*1 + 1024]", "tileloadd tmm0, [{a1} + {s}*1 + 1024]", "tileloadd tmm2, [{a2} + {s}*1 + 1024]",
            "tdpbusd tmm4, tmm0, tmm3", "tdpbusd tmm5, tmm2, tmm3",
            "tileloadd tmm1, [{b} + {s}*1 + 2048]", "tileloadd tmm0, [{a1} + {s}*1 + 2048]", "tileloadd tmm2, [{a2} + {s}*1 + 2048]",
            "tdpbusd tmm4, tmm0, tmm1", "tdpbusd tmm5, tmm2, tmm1",
            "tileloadd tmm3, [{b} + {s}*1 + 3072]", "tileloadd tmm0, [{a1} + {s}*1 + 3072]", "tileloadd tmm2, [{a2} + {s}*1 + 3072]",
            "tdpbusd tmm4, tmm0, tmm3", "tdpbusd tmm5, tmm2, tmm3",
            "tilestored [{c} + {s}*1], tmm4",
            "tilestored [{c} + {s}*1 + 1024], tmm5",
            a1 = in(reg) a1, a2 = in(reg) a2, b = in(reg) b, s = in(reg) 64usize, c = in(reg) c,
            options(nostack),
        );
    }
}

/// Unpacks super-block `b` of a 16-row Q4_K group (rows at `rows[r]`): per-row d, dmin, the
/// mins pairs and the scale-split code copies (see `q4_block`).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2,f16c")]
unsafe fn q4_unpack(rows: &[*const u8; 16], offs: __m512i, b: usize, s: &mut Scratch, half: usize) {
    let m6 = _mm512_set1_epi32(63);
    let m2 = _mm512_set1_epi32(3);
    let k15 = _mm512_set1_epi32(15);
    let lo16 = _mm512_set1_epi32(0xffff);
    // SAFETY: reads inside block b of the 16 rows; writes inside the scratch (sized by q4k).
    unsafe {
        let base = rows[0].add(b * Q4K_BYTES);
        for r in 0..16 {
            let p = rows[r].wrapping_add((b + 1) * Q4K_BYTES);
            _mm_prefetch::<_MM_HINT_T0>(p as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(64) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(128) as *const i8);
        }
        let g = |off: usize| _mm512_i32gather_epi32::<1>(offs, base.add(off) as *const i32);
        let (h0, sa, sb, sc) = (g(0), g(4), g(8), g(12));
        _mm512_storeu_ps(s.dsc.as_mut_ptr().add(b * 16), _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_and_si512(h0, lo16))));
        _mm512_storeu_ps(s.dmin.as_mut_ptr().add(b * 16), _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(h0))));
        let sh = |v: __m512i, k: i32| _mm512_srl_epi32(v, _mm_cvtsi32_si128(k));
        let scale = |j: usize| -> __m512i {
            if j < 4 {
                _mm512_and_si512(sh(sa, 8 * j as i32), m6)
            } else {
                let k = (j - 4) as i32;
                _mm512_or_si512(_mm512_and_si512(sh(sc, 8 * k), k15), _mm512_slli_epi32::<4>(_mm512_and_si512(sh(sa, 8 * k + 6), m2)))
            }
        };
        let minv = |j: usize| -> __m512i {
            if j < 4 {
                _mm512_and_si512(sh(sb, 8 * j as i32), m6)
            } else {
                let k = (j - 4) as i32;
                _mm512_or_si512(_mm512_and_si512(sh(sc, 8 * k + 4), k15), _mm512_slli_epi32::<4>(_mm512_and_si512(sh(sb, 8 * k + 6), m2)))
            }
        };
        for p in 0..4 {
            let v = _mm512_or_si512(minv(2 * p), _mm512_slli_epi32::<16>(minv(2 * p + 1)));
            _mm512_storeu_si512(s.mp.as_mut_ptr().add((b * 4 + p) * 16) as *mut _, v);
        }
        // per row, per sub-block: (sc & 3) in the low 16 bits, (sc >> 2) in the high 16 bits
        let mut spl = [[0u32; 16]; 8];
        for j in 0..8 {
            let v = scale(j);
            let w = _mm512_or_si512(_mm512_and_si512(v, m2), _mm512_slli_epi32::<16>(_mm512_srli_epi32::<2>(v)));
            _mm512_storeu_si512(spl[j].as_mut_ptr() as *mut _, w);
        }
        let m4 = _mm256_set1_epi8(0x0f);
        for r in 0..16 {
            let q0 = rows[r].add(b * Q4K_BYTES + 16);
            for c in 0..4 {
                let q = _mm256_loadu_si256(q0.add(32 * c) as *const _);
                let lo = _mm256_and_si256(q, m4);
                let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(q), m4);
                // bytes < 16 times a factor < 16: the 16-bit product never carries
                let (w0, w1) = (spl[2 * c][r], spl[2 * c + 1][r]);
                let o = (b * 4 + c) * 1024 + r * 64;
                let p1 = s.a.as_mut_ptr().add(o);
                let p2 = s.a.as_mut_ptr().add(half + o);
                _mm256_storeu_si256(p1 as *mut _, _mm256_mullo_epi16(lo, _mm256_set1_epi16((w0 & 0xffff) as i16)));
                _mm256_storeu_si256(p1.add(32) as *mut _, _mm256_mullo_epi16(hi, _mm256_set1_epi16((w1 & 0xffff) as i16)));
                _mm256_storeu_si256(p2 as *mut _, _mm256_mullo_epi16(lo, _mm256_set1_epi16((w0 >> 16) as i16)));
                _mm256_storeu_si256(p2.add(32) as *mut _, _mm256_mullo_epi16(hi, _mm256_set1_epi16((w1 >> 16) as i16)));
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,f16c,fma")]
unsafe fn q4k(w: &WeightView<'_>, xq: &XQ8K, n: usize, ys: *mut f32, ld: usize, groups: usize, s: &mut Scratch) {
    let nb = w.cols / QK;
    let rb = w.row_bytes();
    // a: codes x (sc & 3) then codes x (sc >> 2), each [block][4 slices][16 rows][64]
    s.a.resize(2 * 16 * w.cols, 0);
    s.dsc.resize(nb * 16, 0.0);
    s.dmin.resize(nb * 16, 0.0);
    s.mp.resize(nb * 4 * 16, 0);
    let ntt = n.div_ceil(16);
    s.f.resize(ntt * 256, 0.0);
    let cfg = Cfg::q4();
    let mut cb = [CBuf([[[0; 16]; 16]; 4]), CBuf([[[0; 16]; 16]; 4])];
    let mut fo = [[0f32; 16]; 16];
    let t = xq.tiles();
    let half = 16 * w.cols;
    let offs: __m512i = _mm512_mullo_epi32(_mm512_set1_epi32(rb as i32), _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
    // SAFETY: tile config valid; every pointer below stays inside the scratch, the tile
    // buffers (ntt x nb blocks) or the weight rows of group g.
    unsafe {
        asm!("ldtilecfg [{}]", in(reg) cfg.0.as_ptr(), options(nostack));
        for g in 0..groups {
            let rows: [*const u8; 16] = std::array::from_fn(|r| w.bytes.as_ptr().add((16 * g + r) * rb));
            for v in s.f.iter_mut() {
                *v = 0.0;
            }
            // block-outer: a block's codes (8 KiB) stay in L1 while every token tile passes;
            // the tiles of step k+1 run while the f32 epilogue of step k reads its copy
            let steps = nb * ntt;
            let mut pend: Option<(usize, usize, usize)> = None;
            for k in 0..=steps {
                if k < steps {
                    let (b, tt) = (k / ntt, k % ntt);
                    if tt == 0 {
                        q4_unpack(&rows, offs, b, s, half);
                    }
                    let bi = tt * nb + b;
                    q4_block(s.a.as_ptr().add(b * 4096), s.a.as_ptr().add(half + b * 4096), t.q.as_ptr().add(bi * 4096), &mut cb[k & 1]);
                }
                if let Some((b, tt, kk)) = pend {
                    let bi = tt * nb + b;
                    let c = &cb[kk & 1];
                    let pr: [__m512i; 4] = std::array::from_fn(|p| _mm512_loadu_si512(t.p32.as_ptr().add((bi * 4 + p) * 16) as *const _));
                    let dx = _mm512_loadu_ps(t.d.as_ptr().add(bi * 16));
                    let fp = s.f.as_mut_ptr().add(tt * 256);
                    for r in 0..16 {
                        let mut mi = _mm512_setzero_si512();
                        for p in 0..4 {
                            mi = _mm512_dpwssd_epi32(mi, _mm512_set1_epi32(*s.mp.get_unchecked((b * 4 + p) * 16 + r)), pr[p]);
                        }
                        let fm = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(mi), _mm512_set1_ps(*s.dmin.get_unchecked(b * 16 + r)), _mm512_setzero_ps());
                        let c1 = _mm512_load_si512(c.0[0][r].as_ptr() as *const _);
                        let c2 = _mm512_load_si512(c.0[1][r].as_ptr() as *const _);
                        let acc = _mm512_add_epi32(c1, _mm512_slli_epi32::<2>(c2));
                        let fb = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(*s.dsc.get_unchecked(b * 16 + r)), fm);
                        let fr = fp.add(16 * r);
                        _mm512_storeu_ps(fr, _mm512_fmadd_ps(fb, dx, _mm512_loadu_ps(fr)));
                    }
                }
                pend = if k < steps { Some((k / ntt, k % ntt, k)) } else { None };
            }
            for tt in 0..ntt {
                let f: [__m512; 16] = std::array::from_fn(|r| _mm512_loadu_ps(s.f.as_ptr().add(tt * 256 + 16 * r)));
                store(&f, &mut fo, ys, ld, 16 * g, tt, n);
            }
        }
        asm!("tilerelease", options(nostack));
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
unsafe fn q6k(w: &WeightView<'_>, xq: &XQ8K, n: usize, ys: *mut f32, ld: usize, groups: usize, s: &mut Scratch) {
    let nb = w.cols / QK;
    let rb = w.row_bytes();
    s.a.resize(16 * w.cols, 0);
    s.dsc.resize(nb * 16 * 16, 0.0);
    let cfg = Cfg::new(16);
    let mut cb = CBuf([[[0; 16]; 16]; 4]);
    let mut fo = [[0f32; 16]; 16];
    let t = xq.tiles();
    let ntt = n.div_ceil(16);
    let mut u = [0u8; 256];
    // SAFETY: as in `q4k`.
    unsafe {
        asm!("ldtilecfg [{}]", in(reg) cfg.0.as_ptr(), options(nostack));
        for g in 0..groups {
            for r in 0..16 {
                let row = &w.bytes[(16 * g + r) * rb..(16 * g + r + 1) * rb];
                for (b, blk) in row.chunks_exact(Q6K_BYTES).enumerate() {
                    q6k_codes(blk, &mut u);
                    let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
                    for sb in 0..16 {
                        s.dsc[(b * 16 + sb) * 16 + r] = d * (blk[192 + sb] as i8) as f32;
                        let v = _mm_loadu_si128(u.as_ptr().add(16 * sb) as *const _);
                        _mm_storeu_si128(s.a.as_mut_ptr().add((b * 16 + sb) * 256 + r * 16) as *mut _, v);
                    }
                }
            }
            for tt in 0..ntt {
                let mut f = [_mm512_setzero_ps(); 16];
                for b in 0..nb {
                    let bi = tt * nb + b;
                    let mut fb = [_mm512_setzero_ps(); 16];
                    for q in 0..4 {
                        let s0 = 4 * q;
                        // sub-block s of block b: B rows at block offset s*256 (16 values = 4 rows)
                        four(s.a.as_ptr().add((b * 16 + s0) * 256), 16, 256, t.q.as_ptr().add(bi * 4096 + s0 * 256), 256, &mut cb);
                        for k in 0..4 {
                            let ds = s.dsc.as_ptr().add((b * 16 + s0 + k) * 16);
                            let off = _mm512_loadu_si512(t.b16.as_ptr().add((bi * 16 + s0 + k) * 16) as *const _);
                            for r in 0..16 {
                                let c = _mm512_sub_epi32(_mm512_load_si512(cb.0[k][r].as_ptr() as *const _), off);
                                fb[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(c), _mm512_set1_ps(*ds.add(r)), fb[r]);
                            }
                        }
                    }
                    let dx = _mm512_loadu_ps(t.d.as_ptr().add(bi * 16));
                    for r in 0..16 {
                        f[r] = _mm512_fmadd_ps(fb[r], dx, f[r]);
                    }
                }
                store(&f, &mut fo, ys, ld, 16 * g, tt, n);
            }
        }
        asm!("tilerelease", options(nostack));
    }
}

/// f[r] lane t = output of row r0+r, token 16*tt+t: transpose through `fo` and store per token.
#[target_feature(enable = "avx512f")]
unsafe fn store(f: &[__m512; 16], fo: &mut [[f32; 16]; 16], ys: *mut f32, ld: usize, r0: usize, tt: usize, n: usize) {
    // SAFETY: fo is 16x16; ys writable at t*ld + r0..r0+16 for t < n (caller).
    unsafe {
        for r in 0..16 {
            _mm512_storeu_ps(fo[r].as_mut_ptr(), f[r]);
        }
        for tl in 0..16.min(n - 16 * tt) {
            let v: [f32; 16] = std::array::from_fn(|r| fo[r][tl]);
            std::ptr::copy_nonoverlapping(v.as_ptr(), ys.add((16 * tt + tl) * ld + r0), 16);
        }
    }
}
