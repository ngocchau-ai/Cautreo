//! QG row packer: the byte layout read by `cautreo_kernels::dequant_row` for `DType::QG`.
//!
//! One block per `group` weights: f16 scale `s`, f16 zero `z` (little endian), then `group`
//! codes of `bits` bits packed LSB-first into little-endian bytes. value = s * q + z.
//!
//! Fit: per group, start from min/max, then alternate "assign codes" and a 2x2 least-squares
//! solve for (s, z). Every candidate is rounded to f16 and its codes re-assigned against the
//! rounded values; the candidate with the lowest MSE wins. The min/max candidate is always in
//! the pool, so the result is never worse than `pack_row_minmax`. All maths in f64, so the
//! Python reference (`notebooks/quant/qg_reference.py`) can reproduce it.

use cautreo_tensor::{f16_to_f32, f32_to_f16};

/// Number of assign/solve rounds after the min/max start.
pub const LS_ITERS: usize = 8;

fn round_f16(x: f64) -> f64 {
    f16_to_f32(f32_to_f16(x as f32)) as f64
}

/// Codes for `g` against fixed (s, z): clamp(floor((x - z)/s + 0.5), 0, qmax). s == 0 -> all 0.
fn assign(g: &[f32], s: f64, z: f64, qmax: u32, out: &mut [u32]) {
    for (o, &x) in out.iter_mut().zip(g) {
        *o = if s == 0.0 {
            0
        } else {
            let t = ((x as f64 - z) / s + 0.5).floor();
            t.clamp(0.0, qmax as f64) as u32
        };
    }
}

fn mse(g: &[f32], s: f64, z: f64, q: &[u32]) -> f64 {
    g.iter()
        .zip(q)
        .map(|(&x, &c)| {
            let e = s * c as f64 + z - x as f64;
            e * e
        })
        .sum::<f64>()
}

/// Round (s, z) to f16, re-assign codes against them, return (s16, z16, sse).
fn finish(g: &[f32], s: f64, z: f64, qmax: u32, q: &mut [u32]) -> (u16, u16, f64) {
    let (sh, zh) = (f32_to_f16(s as f32), f32_to_f16(z as f32));
    let (s, z) = (f16_to_f32(sh) as f64, f16_to_f32(zh) as f64);
    assign(g, s, z, qmax, q);
    (sh, zh, mse(g, s, z, q))
}

fn minmax_params(g: &[f32], qmax: u32) -> (f64, f64) {
    let lo = g.iter().copied().fold(f32::INFINITY, f32::min) as f64;
    let hi = g.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let s = (hi - lo) / qmax as f64;
    (if s.is_finite() && s > 0.0 { s } else { 0.0 }, lo)
}

/// Least-squares (s, z) for fixed codes; `None` when the system is singular.
fn solve_ls(g: &[f32], q: &[u32]) -> Option<(f64, f64)> {
    let n = g.len() as f64;
    let (mut sq, mut sqq, mut sx, mut sqx) = (0.0, 0.0, 0.0, 0.0);
    for (&x, &c) in g.iter().zip(q) {
        let (x, c) = (x as f64, c as f64);
        sq += c;
        sqq += c * c;
        sx += x;
        sqx += c * x;
    }
    let det = n * sqq - sq * sq;
    if det.abs() < 1e-12 {
        return None;
    }
    let s = (n * sqx - sq * sx) / det;
    Some((s, (sx - s * sq) / n))
}

fn emit(out: &mut Vec<u8>, sh: u16, zh: u16, q: &[u32], bits: u8) {
    out.extend_from_slice(&sh.to_le_bytes());
    out.extend_from_slice(&zh.to_le_bytes());
    let start = out.len();
    out.resize(start + q.len() * bits as usize / 8, 0);
    for (i, &c) in q.iter().enumerate() {
        let bit = i * bits as usize;
        let v = (c as u64) << (bit % 8);
        for k in 0..2 {
            if let Some(b) = out.get_mut(start + bit / 8 + k) {
                *b |= (v >> (8 * k)) as u8;
            }
        }
    }
}

fn check(row: &[f32], bits: u8, group: usize) {
    assert!((1..=8).contains(&bits), "bits must be 1..=8");
    assert!(
        group > 0 && (group * bits as usize).is_multiple_of(8),
        "group*bits must be a multiple of 8"
    );
    assert!(
        row.len().is_multiple_of(group),
        "row length must be a multiple of group"
    );
}

fn pack_with(row: &[f32], bits: u8, group: usize, ls: bool) -> Vec<u8> {
    check(row, bits, group);
    let qmax = (1u32 << bits) - 1;
    let mut out = Vec::with_capacity(row.len() / group * (4 + group * bits as usize / 8));
    let mut q = vec![0u32; group];
    let mut best_q = vec![0u32; group];
    for g in row.chunks_exact(group) {
        let (mut s, mut z) = minmax_params(g, qmax);
        let (mut bs, mut bz, mut be) = finish(g, s, z, qmax, &mut best_q);
        if ls && s > 0.0 {
            for _ in 0..LS_ITERS {
                assign(g, round_f16(s), round_f16(z), qmax, &mut q);
                match solve_ls(g, &q) {
                    Some((ns, nz)) if ns > 0.0 && ns.is_finite() && nz.is_finite() => {
                        s = ns;
                        z = nz;
                    }
                    _ => break,
                }
                let mut cq = vec![0u32; group];
                let (cs, cz, ce) = finish(g, s, z, qmax, &mut cq);
                if ce < be {
                    (bs, bz, be) = (cs, cz, ce);
                    best_q = cq;
                }
            }
        }
        emit(&mut out, bs, bz, &best_q, bits);
    }
    out
}

/// Pack one f32 row into QG{bits, group} with the least-squares scale/zero fit.
/// Panics unless `group * bits % 8 == 0` and `row.len() % group == 0`.
pub fn pack_row(row: &[f32], bits: u8, group: usize) -> Vec<u8> {
    pack_with(row, bits, group, true)
}

/// Naive baseline: scale/zero straight from group min/max (f16-rounded). Test reference.
pub fn pack_row_minmax(row: &[f32], bits: u8, group: usize) -> Vec<u8> {
    pack_with(row, bits, group, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cautreo_kernels::dequant_row;
    use cautreo_tensor::DType;

    /// Deterministic pseudo-random row (xorshift), roughly gaussian via sum of uniforms.
    pub(crate) fn rows(n: usize, seed: u64) -> Vec<f32> {
        let mut x = seed | 1;
        let mut u = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as f64 / (1u64 << 53) as f64
        };
        (0..n)
            .map(|_| ((u() + u() + u() + u() - 2.0) * 0.5) as f32)
            .collect()
    }

    fn deq(bytes: &[u8], bits: u8, group: usize, n: usize) -> Vec<f32> {
        let mut out = vec![0f32; n];
        dequant_row(
            DType::QG {
                bits,
                group: group as u8,
            },
            bytes,
            &mut out,
        );
        out
    }

    fn mse_of(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| ((x - y) as f64).powi(2))
            .sum::<f64>()
            / a.len() as f64
    }

    #[test]
    fn layout_size_matches_dtype() {
        for bits in [2u8, 3, 4, 5, 8] {
            let r = rows(128, 7);
            let p = pack_row(&r, bits, 32);
            let dt = DType::QG { bits, group: 32 };
            assert_eq!(p.len(), dt.bytes_for(128).unwrap());
        }
    }

    #[test]
    fn ls_not_worse_than_minmax_and_roundtrips() {
        for bits in [2u8, 3, 4, 5] {
            for seed in 1..6u64 {
                let r = rows(256, seed);
                let ls = mse_of(&r, &deq(&pack_row(&r, bits, 32), bits, 32, 256));
                let mm = mse_of(&r, &deq(&pack_row_minmax(&r, bits, 32), bits, 32, 256));
                assert!(ls <= mm, "bits {bits} seed {seed}: ls {ls} > minmax {mm}");
            }
        }
        let r = rows(256, 3);
        let e = mse_of(&r, &deq(&pack_row(&r, 4, 32), 4, 32, 256));
        assert!(e < 1e-3, "{e}");
    }

    #[test]
    fn ls_strictly_better_somewhere() {
        let mut better = 0;
        for seed in 1..20u64 {
            let r = rows(256, seed);
            let ls = mse_of(&r, &deq(&pack_row(&r, 3, 32), 3, 32, 256));
            let mm = mse_of(&r, &deq(&pack_row_minmax(&r, 3, 32), 3, 32, 256));
            if ls < mm {
                better += 1;
            }
        }
        assert!(better >= 10, "{better}");
    }

    #[test]
    fn codes_in_range_and_deterministic() {
        let r = rows(64, 9);
        let a = pack_row(&r, 3, 32);
        assert_eq!(a, pack_row(&r, 3, 32));
        // dequantised values stay inside the f16 affine range implied by the codes
        let d = deq(&a, 3, 32, 64);
        assert!(d.iter().all(|v| v.is_finite()));
        // every dequantised value lies within one step of the block's affine range
        for (blk, o) in a.as_chunks::<16>().0.iter().zip(d.as_chunks::<32>().0) {
            let sc = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let zr = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            assert!(o
                .iter()
                .all(|v| *v >= zr - 1e-6 && *v <= zr + 7.0 * sc + 1e-6));
        }
        // total size has no padding: 2 blocks * (4 + 32*3/8)
        assert_eq!(a.len(), 2 * 16);
    }

    #[test]
    fn constant_and_zero_groups() {
        let r = vec![0.5f32; 32];
        let d = deq(&pack_row(&r, 4, 32), 4, 32, 32);
        assert!(d.iter().all(|v| (v - 0.5).abs() < 1e-3));
        let z = vec![0f32; 32];
        assert_eq!(deq(&pack_row(&z, 2, 32), 2, 32, 32), z);
    }

    #[test]
    fn high_bits_nearly_lossless() {
        let r = rows(32, 11);
        let d = deq(&pack_row(&r, 8, 32), 8, 32, 32);
        assert!(mse_of(&r, &d) < 1e-5);
    }

    // ---- W4-1: reference vectors from notebooks/quant/qg_reference.py ----
    const REF: &str = include_str!("../../../bench/vectors/quant/qg_ref.json");

    /// Numbers of the array following `"key":[` (first occurrence at or after `from`).
    fn nums(from: usize, key: &str) -> (Vec<f64>, usize) {
        let pat = format!("\"{key}\":[");
        let a = from + REF[from..].find(&pat).expect(key) + pat.len();
        let b = a + REF[a..].find(']').unwrap();
        let v = REF[a..b].split(',').map(|t| t.parse().unwrap()).collect();
        (v, b)
    }

    fn scalar(key: &str) -> usize {
        let pat = format!("\"{key}\":");
        let a = REF.find(&pat).unwrap() + pat.len();
        let b = a + REF[a..].find([',', '}']).unwrap();
        REF[a..b].parse().unwrap()
    }

    #[test]
    fn matches_python_reference() {
        let (rows, cols, group) = (scalar("rows"), scalar("cols"), scalar("group"));
        let (data, _) = nums(0, "data");
        let data: Vec<f32> = data.iter().map(|v| *v as f32).collect();
        assert_eq!(data.len(), rows * cols);
        let mut at = REF.find("\"cases\"").unwrap();
        for bits in [2u8, 3, 4] {
            let (sc, a) = nums(at, "scales");
            let (zr, b) = nums(a, "zeros");
            let (codes, c) = nums(b, "codes");
            at = c;
            let bb = 4 + group * bits as usize / 8;
            let mut blk_i = 0;
            let mut code_i = 0;
            let (mut code_diff, mut total) = (0usize, 0usize);
            for r in 0..rows {
                let p = pack_row(&data[r * cols..(r + 1) * cols], bits, group);
                for blk in p.chunks_exact(bb) {
                    let s = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
                    let z = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]])) as f64;
                    assert!(
                        (s - sc[blk_i]).abs() <= 1e-3 * sc[blk_i].abs().max(1e-6),
                        "s {s} {}",
                        sc[blk_i]
                    );
                    assert!(
                        (z - zr[blk_i]).abs() <= 1e-3 * zr[blk_i].abs().max(1e-6),
                        "z {z} {}",
                        zr[blk_i]
                    );
                    for i in 0..group {
                        let bit = i * bits as usize;
                        let lo = blk[4 + bit / 8] as u32
                            | (*blk.get(4 + bit / 8 + 1).unwrap_or(&0) as u32) << 8;
                        let q = (lo >> (bit % 8)) & ((1 << bits) - 1);
                        code_diff += (q as f64 != codes[code_i]) as usize;
                        total += 1;
                        code_i += 1;
                    }
                    blk_i += 1;
                }
            }
            assert_eq!(code_i, codes.len());
            assert!(
                code_diff * 100 <= total,
                "bits {bits}: {code_diff}/{total} codes differ"
            );
        }
    }
}
