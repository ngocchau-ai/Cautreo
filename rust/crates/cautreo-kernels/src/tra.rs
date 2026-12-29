//! Native `12x` compressed tensor kernels: `TRA`/`BEN` MoE experts and `BANG` TCQ embedding tables.
//!
//! Ported directly from the reference `tra.h`, `tra2.h`, `tra_cb.h`, `tra_ops.h`, and `bang.h`
//! implementations. Uses ARM64 NEON (`vqtbl1q_u8` / `tbl`) when compiled for `aarch64`, with an
//! exact scalar reference for non-aarch64 hosts and unit-test verification.

use cautreo_tensor::f16_to_f32;

pub const BEN_MAGIC: u32 = 0x4e45_4254; // b"TBEN" little-endian
pub const BEN_SB: [usize; 7] = [0, 256, 128, 86, 64, 52, 44];

pub const TRA_CB1: [f32; 16] = [
    -2.786753, -2.037174, -1.557745, -1.185214, -0.873938, -0.600591, -0.351032, -0.113481,
    0.118485, 0.354321, 0.602666, 0.873457, 1.182269, 1.550654, 2.025180, 2.766985,
];
pub const TRA_CB2: [f32; 32] = [
    1.343420, -0.695346, 1.540172, -1.918160, 0.241268, 0.835371, -1.781743, -0.933749,
    0.010483, -0.088574, 1.922379, 0.367714, 0.124053, -0.874845, -0.969206, 0.769458,
    1.280485, 0.516738, -1.248761, -0.701880, 2.053686, 0.339491, 0.552465, -1.601117,
    -0.005437, -0.901643, 0.041046, -1.897092, 0.957149, -0.382679, 1.564415, -0.576604,
];
pub const TRA_CB3: [f32; 48] = [
    -0.403652, 0.349806, 0.832290, -0.605405, -0.468733, -1.145616, 0.930539, -1.004641,
    1.197525, 0.392624, 0.635708, -0.776909, 0.457709, -0.351545, -1.728167, 1.721255,
    0.062475, 0.663081, -1.514460, 1.278054, 0.086964, -0.177498, 0.887598, 1.311938,
    -0.627199, -0.744778, 1.453517, -1.381033, -0.085794, -1.202267, -0.104424, 0.081809,
    -1.578736, 1.417929, 0.138462, -0.775252, 0.116192, 1.345199, -1.113194, 0.666741,
    -1.184028, 1.336451, 0.220913, 0.389681, -0.113849, -0.961344, -0.405302, 0.417986,
];
pub const TRA_CB4: [f32; 64] = [
    0.481468, 1.377041, -0.083076, -1.191947, 0.659831, -0.091598, -0.557508, -1.273237,
    -0.435022, 1.429856, 0.168694, -1.347954, 0.262907, 0.005576, 0.785999, -0.218928,
    -1.251994, 0.439003, -1.485625, 0.007205, 1.301453, 1.468060, 0.273375, 0.964998,
    0.206471, -0.489698, 0.478786, -0.878712, -0.756010, 0.006968, 0.197534, -0.476134,
    -0.910975, -0.219080, 0.675279, 1.172741, -0.229975, 0.589359, -0.520357, -0.462961,
    0.775259, -0.073928, -1.636756, -0.505235, 0.788401, -0.002095, 1.504968, -0.931874,
    0.524496, 0.869175, -0.493314, 0.292743, -0.856344, 0.636795, 1.512456, -0.364325,
    -1.448403, -0.767690, 0.113546, 0.149792, 1.268076, 0.004550, -0.139343, -1.323231,
];
pub const TRA_CB5: [f32; 80] = [
    1.103020, 1.297585, 0.651583, -0.649284, -0.513117, 0.244119, 0.572961, -1.177553,
    -0.511242, -0.744163, 0.680586, 0.527833, 0.307871, -1.208232, -0.380463, -0.184523,
    0.325109, -0.351435, -1.330315, -0.150580, -1.297857, 0.660601, -0.018347, -0.620098,
    0.226510, 1.031652, 0.025216, 1.525899, -0.029854, 0.663469, 0.136232, -0.830640,
    -0.977410, -0.075589, 0.181576, -0.389334, 0.456416, 0.652098, 0.850186, 0.235567,
    -0.063434, -0.896558, -0.213136, 0.111915, 1.539957, 0.844010, -0.769120, -1.403020,
    -0.680088, 0.541799, -0.457073, -1.495550, 0.139955, -0.541660, -1.130042, 0.260582,
    1.487410, 0.175406, 1.097907, 0.139508, 0.653966, -0.247667, -0.369993, 0.371208,
    0.293871, -0.859851, 0.670341, 0.249712, -0.828039, 1.270963, -0.677397, 0.960891,
    -0.541775, 0.591466, 1.034205, -0.473060, 0.103727, -0.414791, -1.383412, 0.070911,
];
pub const TRA_CB6: [f32; 96] = [
    -1.402535, -0.187352, -0.803338, 1.333054, 0.082760, -0.325297, 0.261889, 0.852517,
    -0.707452, 0.493956, -0.501210, -0.155669, 0.194944, 0.947682, 0.378016, -0.304349,
    0.484309, -0.586128, -1.299804, -0.411590, -0.609428, -0.095839, 0.315263, 0.804161,
    0.425530, 1.280254, 0.373525, 0.985759, -0.911525, -0.468443, -0.258609, -0.063977,
    -0.331445, -1.530992, 0.229414, 0.247875, 1.326762, -0.126613, 0.169022, -1.160579,
    0.002870, 0.629484, 1.431455, -0.368723, -0.459080, 0.307242, -0.398816, 0.038077,
    0.466879, -0.113598, 0.169887, -0.383727, 0.398540, -0.509560, 1.487435, -0.103638,
    -0.142965, -0.151003, -0.136199, -0.127466, -0.047252, -0.291765, 1.283232, -1.686129,
    0.396578, -0.370888, -0.251621, 0.429777, 0.384446, 1.624254, -0.744214, -0.019496,
    -1.354446, 0.408497, -0.106516, -0.185243, 0.178660, -1.302648, 0.951977, -0.072525,
    0.441778, -0.468221, -0.663678, -0.751518, 0.763871, -0.254191, -0.069569, 0.505319,
    0.704675, 0.671249, -0.761261, -1.314001, 1.343815, -0.018458, -0.306977, 0.167321,
];

#[inline]
pub fn codebook(d: usize) -> &'static [f32] {
    match d {
        1 => &TRA_CB1,
        2 => &TRA_CB2,
        3 => &TRA_CB3,
        4 => &TRA_CB4,
        5 => &TRA_CB5,
        6 => &TRA_CB6,
        _ => panic!("invalid TRA codebook dimension d={d}"),
    }
}

#[inline]
pub fn ben_d(m: u32) -> usize {
    (m >> 29) as usize
}

#[inline]
pub fn ben_ss(m: u32) -> usize {
    let r = ((m >> 22) & 127) as usize;
    if r != 0 {
        r * 2
    } else {
        256
    }
}

#[inline]
pub fn ben_pos(m: u32) -> usize {
    ((m & 0x3f_ffff) as usize) * 32
}

#[inline]
pub fn ben_blk_bytes(ss: usize) -> usize {
    64 + ss * 16
}

#[inline]
pub fn ben_lut_bytes(ss: usize) -> usize {
    64 + ss * 32
}

#[inline]
fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

/// Scalar reference: builds a 16-bit split-plane lookup table for one 256-column block.
pub fn ben_mklut_block_scalar(x: &[f32], d: usize, ss: usize, out_lut: &mut [u8]) {
    assert!(x.len() >= 256);
    assert!((1..=6).contains(&d));
    assert!(ss <= 256 && ss.is_multiple_of(2));
    assert!(out_lut.len() >= ben_lut_bytes(ss));

    let cb = codebook(d);
    let mut t = [0f32; 256 * 16];
    let mut max_abs = 0f32;
    for s in 0..ss {
        let i = s * d;
        let mut acc = [0f32; 16];
        for k in 0..d {
            if i + k >= 256 {
                break;
            }
            let v = x[i + k];
            let c = &cb[k * 16..k * 16 + 16];
            for j in 0..16 {
                acc[j] = v.mul_add(c[j], acc[j]);
            }
        }
        let dst = &mut t[s * 16..s * 16 + 16];
        dst.copy_from_slice(&acc);
        for &a in &acc {
            max_abs = max_abs.max(a.abs());
        }
    }
    let m = if max_abs > 1e-30 { max_abs } else { 1e-30 };
    let sc = m / 32000.0;
    let q = 32000.0 / m;
    out_lut[0..4].copy_from_slice(&sc.to_le_bytes());
    out_lut[4..64].fill(0);

    let o = &mut out_lut[64..64 + ss * 32];
    for s in (0..ss).step_by(2) {
        let base = (s / 2) * 64;
        for j in 0..16 {
            let w0 = (t[s * 16 + j] * q).round_ties_even().clamp(-32768.0, 32767.0) as i32 as i16;
            let w1 = (t[(s + 1) * 16 + j] * q)
                .round_ties_even()
                .clamp(-32768.0, 32767.0) as i32 as i16;
            o[base + j] = (w0 & 0xff) as u8;
            o[base + 16 + j] = (w1 & 0xff) as u8;
            o[base + 32 + j] = ((w0 >> 8) as i8 as u8) ^ 0x80;
            o[base + 48 + j] = ((w1 >> 8) as i8 as u8) ^ 0x80;
        }
    }
}

/// Scalar reference: multiplies one 32-row × 256-col BEN block and accumulates into `y[0..32]`.
pub fn ben_g32_block_scalar(g: &[u8], ss: usize, lut: &[u8], y: &mut [f32]) {
    assert!(g.len() >= ben_blk_bytes(ss));
    assert!(lut.len() >= ben_lut_bytes(ss));
    assert!(y.len() >= 32);

    let sc = f32::from_le_bytes([lut[0], lut[1], lut[2], lut[3]]);
    let l = &lut[64..];
    let c = &g[64..];
    let mut lo = [0u32; 32];
    let mut hi = [0u32; 32];

    for s in (0..ss).step_by(2) {
        let c_off = (s / 2) * 32;
        let l_off = (s / 2) * 64;
        let t0 = &l[l_off..l_off + 16];
        let t1 = &l[l_off + 16..l_off + 32];
        let t2 = &l[l_off + 32..l_off + 48];
        let t3 = &l[l_off + 48..l_off + 64];
        for r in 0..32 {
            let b = c[c_off + r];
            let i0 = (b & 0x0f) as usize;
            let i1 = (b >> 4) as usize;
            lo[r] += t0[i0] as u32 + t1[i1] as u32;
            hi[r] += t2[i0] as u32 + t3[i1] as u32;
        }
    }

    let bias = (ss * 128) as i32;
    for r in 0..32 {
        let t = ((hi[r] as i32 - bias) << 8) + lo[r] as i32;
        let scale = f16_to_f32(u16::from_le_bytes([g[2 * r], g[2 * r + 1]]));
        y[r] += (sc * (t as f32)) * scale;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn ben_mklut_block_neon(x: &[f32], d: usize, ss: usize, out_lut: &mut [u8]) {
    use std::arch::aarch64::*;
    let cb = codebook(d);
    let mut t = [0f32; 256 * 16];
    let mut mx = vdupq_n_f32(0.0);
    unsafe {
        for s in 0..ss {
            let i = s * d;
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = a0;
            let mut a2 = a0;
            let mut a3 = a0;
            for k in 0..d {
                if i + k >= 256 {
                    break;
                }
                let v = vdupq_n_f32(*x.get_unchecked(i + k));
                let cp = cb.as_ptr().add(k * 16);
                a0 = vfmaq_f32(a0, v, vld1q_f32(cp));
                a1 = vfmaq_f32(a1, v, vld1q_f32(cp.add(4)));
                a2 = vfmaq_f32(a2, v, vld1q_f32(cp.add(8)));
                a3 = vfmaq_f32(a3, v, vld1q_f32(cp.add(12)));
            }
            let tp = t.as_mut_ptr().add(s * 16);
            vst1q_f32(tp, a0);
            vst1q_f32(tp.add(4), a1);
            vst1q_f32(tp.add(8), a2);
            vst1q_f32(tp.add(12), a3);
            let m01 = vmaxq_f32(vabsq_f32(a0), vabsq_f32(a1));
            let m23 = vmaxq_f32(vabsq_f32(a2), vabsq_f32(a3));
            mx = vmaxq_f32(mx, vmaxq_f32(m01, m23));
        }
        let max_abs = vmaxvq_f32(mx);
        let m = if max_abs > 1e-30 { max_abs } else { 1e-30 };
        let sc = m / 32000.0;
        out_lut[0..4].copy_from_slice(&sc.to_le_bytes());
        out_lut[4..64].fill(0);

        let q = vdupq_n_f32(32000.0 / m);
        let bias = vdupq_n_u8(0x80);
        let mut o = out_lut.as_mut_ptr().add(64);
        let mut s = 0usize;
        while s < ss {
            let tp0 = t.as_ptr().add(s * 16);
            let tp1 = tp0.add(16);
            let w0l = vcombine_s16(
                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(q, vld1q_f32(tp0)))),
                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(q, vld1q_f32(tp0.add(4))))),
            );
            let w0h = vcombine_s16(
                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(q, vld1q_f32(tp0.add(8))))),
                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(q, vld1q_f32(tp0.add(12))))),
            );
            let w1l = vcombine_s16(
                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(q, vld1q_f32(tp1)))),
                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(q, vld1q_f32(tp1.add(4))))),
            );
            let w1h = vcombine_s16(
                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(q, vld1q_f32(tp1.add(8))))),
                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(q, vld1q_f32(tp1.add(12))))),
            );
            let lo0 = vcombine_u8(
                vmovn_u16(vreinterpretq_u16_s16(w0l)),
                vmovn_u16(vreinterpretq_u16_s16(w0h)),
            );
            let lo1 = vcombine_u8(
                vmovn_u16(vreinterpretq_u16_s16(w1l)),
                vmovn_u16(vreinterpretq_u16_s16(w1h)),
            );
            let hi0 = veorq_u8(
                vreinterpretq_u8_s8(vcombine_s8(
                    vqmovn_s16(vshrq_n_s16(w0l, 8)),
                    vqmovn_s16(vshrq_n_s16(w0h, 8)),
                )),
                bias,
            );
            let hi1 = veorq_u8(
                vreinterpretq_u8_s8(vcombine_s8(
                    vqmovn_s16(vshrq_n_s16(w1l, 8)),
                    vqmovn_s16(vshrq_n_s16(w1h, 8)),
                )),
                bias,
            );
            vst1q_u8(o, lo0);
            vst1q_u8(o.add(16), lo1);
            vst1q_u8(o.add(32), hi0);
            vst1q_u8(o.add(48), hi1);
            o = o.add(64);
            s += 2;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn ben_g32_block_neon(g: &[u8], ss: usize, lut: &[u8], y: &mut [f32]) {
    use std::arch::aarch64::*;
    let f16_tbl = crate::neon::f16_lut();
    let sc = f32::from_le_bytes([lut[0], lut[1], lut[2], lut[3]]);
    unsafe {
        let m4 = vdupq_n_u8(0x0f);
        let mut l = lut.as_ptr().add(64);
        let mut c = g.as_ptr().add(64);
        let mut lo0 = vdupq_n_u16(0);
        let mut lo1 = lo0;
        let mut lo2 = lo0;
        let mut lo3 = lo0;
        let mut hi0 = lo0;
        let mut hi1 = lo0;
        let mut hi2 = lo0;
        let mut hi3 = lo0;
        let mut s = 0usize;
        while s < ss {
            let v0 = vld1q_u8(c);
            let v1 = vld1q_u8(c.add(16));
            let i0_0 = vandq_u8(v0, m4);
            let i1_0 = vshrq_n_u8(v0, 4);
            let i0_1 = vandq_u8(v1, m4);
            let i1_1 = vshrq_n_u8(v1, 4);
            let tbl0 = vld1q_u8(l);
            let tbl1 = vld1q_u8(l.add(16));
            let tbl2 = vld1q_u8(l.add(32));
            let tbl3 = vld1q_u8(l.add(48));
            let a0 = vqtbl1q_u8(tbl0, i0_0);
            let e0 = vqtbl1q_u8(tbl1, i1_0);
            let h0 = vqtbl1q_u8(tbl2, i0_0);
            let k0 = vqtbl1q_u8(tbl3, i1_0);
            let a1 = vqtbl1q_u8(tbl0, i0_1);
            let e1 = vqtbl1q_u8(tbl1, i1_1);
            let h1 = vqtbl1q_u8(tbl2, i0_1);
            let k1 = vqtbl1q_u8(tbl3, i1_1);
            lo0 = vaddq_u16(lo0, vaddl_u8(vget_low_u8(a0), vget_low_u8(e0)));
            lo1 = vaddq_u16(lo1, vaddl_high_u8(a0, e0));
            lo2 = vaddq_u16(lo2, vaddl_u8(vget_low_u8(a1), vget_low_u8(e1)));
            lo3 = vaddq_u16(lo3, vaddl_high_u8(a1, e1));
            hi0 = vaddq_u16(hi0, vaddl_u8(vget_low_u8(h0), vget_low_u8(k0)));
            hi1 = vaddq_u16(hi1, vaddl_high_u8(h0, k0));
            hi2 = vaddq_u16(hi2, vaddl_u8(vget_low_u8(h1), vget_low_u8(k1)));
            hi3 = vaddq_u16(hi3, vaddl_high_u8(h1, k1));
            c = c.add(32);
            l = l.add(64);
            s += 2;
        }
        let of = vdupq_n_s32((ss * 128) as i32);
        let z = vdupq_n_f32(sc);
        let los = [lo0, lo1, lo2, lo3];
        let his = [hi0, hi1, hi2, hi3];
        let gp = g.as_ptr();
        let yp = y.as_mut_ptr();
        for k in 0..4 {
            let t_l = vaddq_s32(
                vshlq_n_s32(vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(his[k]))), of), 8),
                vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(los[k]))),
            );
            let t_h = vaddq_s32(
                vshlq_n_s32(vsubq_s32(vreinterpretq_s32_u32(vmovl_high_u16(his[k])), of), 8),
                vreinterpretq_s32_u32(vmovl_high_u16(los[k])),
            );
            let base = k * 16;
            let s0 = *f16_tbl.get_unchecked(u16::from_le_bytes([*gp.add(base), *gp.add(base + 1)]) as usize);
            let s1 = *f16_tbl.get_unchecked(u16::from_le_bytes([*gp.add(base + 2), *gp.add(base + 3)]) as usize);
            let s2 = *f16_tbl.get_unchecked(u16::from_le_bytes([*gp.add(base + 4), *gp.add(base + 5)]) as usize);
            let s3 = *f16_tbl.get_unchecked(u16::from_le_bytes([*gp.add(base + 6), *gp.add(base + 7)]) as usize);
            let s4 = *f16_tbl.get_unchecked(u16::from_le_bytes([*gp.add(base + 8), *gp.add(base + 9)]) as usize);
            let s5 = *f16_tbl.get_unchecked(u16::from_le_bytes([*gp.add(base + 10), *gp.add(base + 11)]) as usize);
            let s6 = *f16_tbl.get_unchecked(u16::from_le_bytes([*gp.add(base + 12), *gp.add(base + 13)]) as usize);
            let s7 = *f16_tbl.get_unchecked(u16::from_le_bytes([*gp.add(base + 14), *gp.add(base + 15)]) as usize);
            let sl_arr = [s0, s1, s2, s3];
            let sh_arr = [s4, s5, s6, s7];
            let s_l = vld1q_f32(sl_arr.as_ptr());
            let s_h = vld1q_f32(sh_arr.as_ptr());
            let yptr = yp.add(k * 8);
            let yl = vfmaq_f32(vld1q_f32(yptr), vmulq_f32(z, vcvtq_f32_s32(t_l)), s_l);
            let yh = vfmaq_f32(vld1q_f32(yptr.add(4)), vmulq_f32(z, vcvtq_f32_s32(t_h)), s_h);
            vst1q_f32(yptr, yl);
            vst1q_f32(yptr.add(4), yh);
        }
    }
}

/// Builds one 256-column LUT using ARM64 NEON on `aarch64` or scalar elsewhere.
#[inline]
pub fn ben_mklut_block(x: &[f32], d: usize, ss: usize, out_lut: &mut [u8]) {
    assert!(x.len() >= 256);
    assert!((1..=6).contains(&d));
    assert!(ss <= 256 && ss.is_multiple_of(2));
    assert!(out_lut.len() >= ben_lut_bytes(ss));
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is mandatory on aarch64 and bounds are asserted above.
    unsafe {
        ben_mklut_block_neon(x, d, ss, out_lut);
    }
    #[cfg(not(target_arch = "aarch64"))]
    ben_mklut_block_scalar(x, d, ss, out_lut);
}

/// Multiplies one 32-row × 256-col BEN block and accumulates into `y[0..32]`.
#[inline]
pub fn ben_g32_block(g: &[u8], ss: usize, lut: &[u8], y: &mut [f32]) {
    assert!(g.len() >= ben_blk_bytes(ss));
    assert!(lut.len() >= ben_lut_bytes(ss));
    assert!(y.len() >= 32);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is mandatory on aarch64 and bounds are asserted above.
    unsafe {
        ben_g32_block_neon(g, ss, lut, y);
    }
    #[cfg(not(target_arch = "aarch64"))]
    ben_g32_block_scalar(g, ss, lut, y);
}

/// Parsed 64-byte `"TBEN"` header of a stacked 3-D expert tensor.
#[derive(Clone, Debug)]
pub struct BenHeader {
    pub d_mask: u32,
    pub p: usize,
    pub n_exp: usize,
    pub rows: usize,
    pub cols: usize,
}

impl BenHeader {
    pub fn parse(bytes: &[u8], n_exp: usize, rows: usize, cols: usize) -> Result<Self, String> {
        if bytes.len() < 64 {
            return Err("TBEN tensor smaller than 64 bytes".into());
        }
        let magic = read_u32_le(bytes, 0);
        if magic != BEN_MAGIC {
            return Err(format!("bad TBEN magic {magic:#010x}"));
        }
        if rows == 0 || !rows.is_multiple_of(32) || cols == 0 || !cols.is_multiple_of(256) {
            return Err(format!("invalid TBEN shape [{n_exp}, {rows}, {cols}]"));
        }
        let d_mask = read_u32_le(bytes, 4);
        let p = read_u32_le(bytes, 8) as usize;
        if cols == 512 {
            if p != 2 {
                return Err(format!("TBEN down tensor expects p=2, got {p}"));
            }
        } else if p != rows / 32 {
            return Err(format!(
                "TBEN gate/up tensor expects p={}, got {p}",
                rows / 32
            ));
        }
        let tab_bytes = n_exp
            .checked_mul(p)
            .and_then(|v| v.checked_mul(4))
            .and_then(|v| v.checked_add(64))
            .ok_or("TBEN index table overflow")?;
        if tab_bytes > bytes.len() {
            return Err("TBEN index table exceeds tensor size".into());
        }
        Ok(Self {
            d_mask,
            p,
            n_exp,
            rows,
            cols,
        })
    }

    #[inline]
    pub fn entry(&self, bytes: &[u8], e: usize, idx: usize) -> u32 {
        read_u32_le(bytes, 64 + (e * self.p + idx) * 4)
    }

    /// Bounding byte range of all non-frozen blocks belonging to expert `e`, for `madvise`.
    pub fn expert_byte_range(&self, bytes: &[u8], e: usize) -> Option<(usize, usize)> {
        if e >= self.n_exp {
            return None;
        }
        let mut lo = usize::MAX;
        let mut hi = 0usize;
        for idx in 0..self.p {
            let m = self.entry(bytes, e, idx);
            let d = ben_d(m);
            if d == 0 || d > 6 {
                continue;
            }
            let pos = ben_pos(m);
            let len = if self.cols == 512 {
                (self.rows / 32) * ben_blk_bytes(ben_ss(m))
            } else {
                (self.cols / 256) * ben_blk_bytes(BEN_SB[d])
            };
            let end = pos.saturating_add(len).min(bytes.len());
            if pos < end {
                lo = lo.min(pos);
                hi = hi.max(end);
            }
        }
        (lo < hi).then_some((lo, hi))
    }
}

/// Precomputed LUTs for one token activation vector across all codebook dimensions in `d_mask`.
pub struct BenGateUpLut {
    nb: usize,
    offsets: [usize; 7],
    buf: Vec<u8>,
}

impl BenGateUpLut {
    pub fn build(x: &[f32], d_mask: u32) -> Self {
        assert!(x.len().is_multiple_of(256));
        let nb = x.len() / 256;
        let mut offsets = [0usize; 7];
        let mut total = 0usize;
        for d in 1..=6 {
            if (d_mask >> d) & 1 != 0 {
                offsets[d] = total;
                total += nb * ben_lut_bytes(BEN_SB[d]);
            }
        }
        let mut buf = vec![0u8; total];
        for d in 1..=6 {
            if (d_mask >> d) & 1 == 0 {
                continue;
            }
            let ss = BEN_SB[d];
            let lb = ben_lut_bytes(ss);
            let base = offsets[d];
            for q in 0..nb {
                ben_mklut_block(
                    &x[q * 256..(q + 1) * 256],
                    d,
                    ss,
                    &mut buf[base + q * lb..base + (q + 1) * lb],
                );
            }
        }
        Self { nb, offsets, buf }
    }

    #[inline]
    fn block(&self, d: usize, z: usize) -> &[u8] {
        let ss = BEN_SB[d];
        let lb = ben_lut_bytes(ss);
        let start = self.offsets[d] + z * lb;
        &self.buf[start..start + lb]
    }
}

/// Computes one 32-row output group `g` for gate or up expert `e`.
pub fn ben_expert_gate_up_group(
    hdr: &BenHeader,
    bytes: &[u8],
    e: usize,
    g: usize,
    lut: &BenGateUpLut,
    y_g32: &mut [f32],
) {
    debug_assert_eq!(y_g32.len(), 32);
    y_g32.fill(0.0);
    let m = hdr.entry(bytes, e, g);
    let d = ben_d(m);
    if d == 0 || d > 6 || (hdr.d_mask >> d) & 1 == 0 {
        return;
    }
    let ss = BEN_SB[d];
    let blk_b = ben_blk_bytes(ss);
    let base = ben_pos(m);
    let nb = lut.nb;
    if base.saturating_add(nb * blk_b) > bytes.len() {
        return;
    }
    for z in 0..nb {
        let g_slice = &bytes[base + z * blk_b..base + (z + 1) * blk_b];
        ben_g32_block(g_slice, ss, lut.block(d, z), y_g32);
    }
}

/// Computes `y[0..hdr.rows] = W_down[e] * x[0..512]` for one BEN down expert (`cols == 512`).
pub fn ben_expert_down(hdr: &BenHeader, bytes: &[u8], e: usize, x: &[f32], y: &mut [f32]) {
    let mut lut_buf = vec![0u8; 64 + 256 * 32];
    ben_expert_down_with_buf(hdr, bytes, e, x, y, &mut lut_buf);
}

/// Same as [`ben_expert_down`], reusing a caller-supplied scratch buffer (`>= 64 + 256 * 32` bytes).
pub fn ben_expert_down_with_buf(
    hdr: &BenHeader,
    bytes: &[u8],
    e: usize,
    x: &[f32],
    y: &mut [f32],
    lut_buf: &mut Vec<u8>,
) {
    debug_assert_eq!(hdr.cols, 512);
    debug_assert_eq!(x.len(), 512);
    debug_assert_eq!(y.len(), hdr.rows);
    if lut_buf.len() < 64 + 256 * 32 {
        lut_buf.resize(64 + 256 * 32, 0);
    }
    y.fill(0.0);
    let g_cnt = hdr.rows / 32;
    for z in 0..2 {
        let m = hdr.entry(bytes, e, z);
        let d = ben_d(m);
        if d == 0 || d > 6 {
            continue;
        }
        let ss = ben_ss(m);
        let blk_b = ben_blk_bytes(ss);
        let base = ben_pos(m);
        if base.saturating_add(g_cnt * blk_b) > bytes.len() {
            continue;
        }
        let lb = ben_lut_bytes(ss);
        ben_mklut_block(&x[z * 256..(z + 1) * 256], d, ss, &mut lut_buf[..lb]);
        for g in 0..g_cnt {
            let g_slice = &bytes[base + g * blk_b..base + (g + 1) * blk_b];
            ben_g32_block(g_slice, ss, &lut_buf[..lb], &mut y[g * 32..(g + 1) * 32]);
        }
    }
}

// ---------------------------------------------------------------------------
// BANG TCQ embedding table decoder (`per_layer_token_embd.nen`)
// ---------------------------------------------------------------------------

const BG_SUB: [[usize; 2]; 8] = [
    [0, 2],
    [1, 3],
    [2, 0],
    [3, 1],
    [2, 0],
    [3, 1],
    [0, 2],
    [1, 3],
];

#[derive(Clone, Debug)]
pub struct BangTier {
    pub bit: [u8; 128],
    pub bh: usize,
    pub vt: usize,
}

#[derive(Clone, Debug)]
pub struct BangMeta {
    pub n_rows: usize,
    pub tiers: Vec<BangTier>,
    pub tier_off: usize,
    pub rank_off: usize,
    pub muc: [f32; 160],
}

impl BangMeta {
    /// Parses a `"BANG"` TCQ embedding table header from a memory-mapped blob.
    pub fn open(data: &[u8]) -> Result<Self, String> {
        if data.len() < 64 {
            return Err("BANG table is too small".into());
        }
        if &data[0..4] != b"BANG" {
            return Err("bad BANG magic".into());
        }
        let n_rows = usize::try_from(read_u64_le(data, 8))
            .map_err(|_| "BANG row count overflow".to_string())?;
        let t_cnt = read_u32_le(data, 16) as usize;
        if !(1..=4).contains(&t_cnt) {
            return Err(format!("bad BANG tier count {t_cnt}"));
        }
        let mut tiers = Vec::with_capacity(t_cnt);
        let q = 24usize
            .checked_add(t_cnt * 144)
            .ok_or("BANG header overflow")?;
        if q.checked_add(16 + 160 * 4).is_none_or(|end| end > data.len()) {
            return Err("BANG header truncated".into());
        }
        for t in 0..t_cnt {
            let off = 24 + t * 144;
            let mut bit = [0u8; 128];
            bit.copy_from_slice(&data[off..off + 128]);
            let bh = read_u32_le(data, off + 128) as usize;
            let vt = usize::try_from(read_u64_le(data, off + 136))
                .map_err(|_| "BANG vt overflow".to_string())?;
            if bh > 64 || vt > data.len() {
                return Err(format!("bad BANG tier {t} (bh={bh}, vt={vt})"));
            }
            if bit.iter().any(|&r| r > 4) {
                return Err(format!("bad BANG bit width in tier {t}"));
            }
            tiers.push(BangTier { bit, bh, vt });
        }
        let tier_off = usize::try_from(read_u64_le(data, q))
            .map_err(|_| "BANG tier_off overflow".to_string())?;
        let rank_off = usize::try_from(read_u64_le(data, q + 8))
            .map_err(|_| "BANG rank_off overflow".to_string())?;
        let tier_bytes = n_rows.div_ceil(32).checked_mul(8).ok_or("BANG tier size overflow")?;
        let rank_bytes = n_rows.div_ceil(512).checked_mul(16).ok_or("BANG rank size overflow")?;
        if tier_off.checked_add(tier_bytes).is_none_or(|e| e > data.len())
            || rank_off.checked_add(rank_bytes).is_none_or(|e| e > data.len())
        {
            return Err("BANG tier/rank tables out of bounds".into());
        }
        let mut muc = [0f32; 160];
        let mp = q + 16;
        for (i, slot) in muc.iter_mut().enumerate() {
            *slot = f32::from_le_bytes([
                data[mp + 4 * i],
                data[mp + 4 * i + 1],
                data[mp + 4 * i + 2],
                data[mp + 4 * i + 3],
            ]);
        }
        Ok(Self {
            n_rows,
            tiers,
            tier_off,
            rank_off,
            muc,
        })
    }

    #[inline]
    fn tier_word(&self, data: &[u8], word_idx: usize) -> u64 {
        read_u64_le(data, self.tier_off + word_idx * 8)
    }

    #[inline]
    fn rank_val(&self, data: &[u8], superblock: usize, t: usize) -> u64 {
        read_u32_le(data, self.rank_off + (superblock * 4 + t) * 4) as u64
    }

    /// Returns `(tier, encoded_row_bytes)` for row `r`.
    pub fn row_slice<'a>(&self, data: &'a [u8], r: usize) -> (usize, &'a [u8]) {
        assert!(r < self.n_rows, "BANG row {r} >= {}", self.n_rows);
        let tw = self.tier_word(data, r >> 5);
        let t = ((tw >> ((r & 31) * 2)) & 3) as usize;
        assert!(t < self.tiers.len(), "BANG tier {t} out of range");

        let k = r >> 9;
        let mut n = self.rank_val(data, k, t);
        let mask_mul = 0x5555_5555_5555_5555u64.wrapping_mul((3 - t) as u64);
        let w_start = (k << 9) >> 5;
        let w_end = r >> 5;
        for w in w_start..w_end {
            let mut x = self.tier_word(data, w) ^ mask_mul;
            x = x & (x >> 1) & 0x5555_5555_5555_5555u64;
            n += x.count_ones() as u64;
        }
        let rem = r & 31;
        if rem != 0 {
            let mut x = tw ^ mask_mul;
            x = x & (x >> 1) & 0x5555_5555_5555_5555u64;
            n += (x & ((1u64 << (rem * 2)) - 1)).count_ones() as u64;
        }
        let tier = &self.tiers[t];
        let start = tier.vt + (n as usize) * tier.bh;
        (t, &data[start..start + tier.bh])
    }

    /// Decodes row `r` (128 floats) into `out[0..128]`.
    pub fn decode_row(&self, data: &[u8], r: usize, out: &mut [f32]) {
        assert!(out.len() >= 128);
        let (t, src) = self.row_slice(data, r);
        let mut tmp = [0u8; 72];
        tmp[..src.len()].copy_from_slice(src);
        let bit = &self.tiers[t].bit;
        let mut s = 0usize;
        let mut o = 0usize;
        for i in 0..128 {
            let r_bits = bit[i] as usize;
            if r_bits == 0 {
                out[i] = 0.0;
                continue;
            }
            let bi = o >> 3;
            let hi = if bi + 1 < 64 { tmp[bi + 1] as u32 } else { 0 };
            let mut w = tmp[bi] as u32 | (hi << 8);
            w = (w >> (o & 7)) & ((1u32 << r_bits) - 1);
            o += r_bits;
            let b = (w & 1) as usize;
            out[i] = self.muc[r_bits * 32 + BG_SUB[s][b] + 4 * ((w >> 1) as usize)];
            s = ((s << 1) & 7) | b;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cautreo_tensor::f32_to_f16;

    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *seed
    }

    #[test]
    fn ben_matches_scalar_and_exact_all_d() {
        let mut seed = 0x1234_5678_9abc_def0u64;
        for d in 1..=6 {
            let ss = BEN_SB[d];
            let mut x = [0f32; 256];
            for v in &mut x {
                *v = ((lcg(&mut seed) >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
            }
            let mut g = vec![0u8; ben_blk_bytes(ss)];
            for r in 0..32 {
                let s = ((lcg(&mut seed) >> 40) as f32 / (1u32 << 24) as f32) * 0.5 - 0.25;
                g[2 * r..2 * r + 2].copy_from_slice(&f32_to_f16(s).to_le_bytes());
            }
            for byte in &mut g[64..] {
                *byte = (lcg(&mut seed) >> 56) as u8;
            }

            let mut lut_ref = vec![0u8; ben_lut_bytes(ss)];
            let mut lut_fast = vec![0u8; ben_lut_bytes(ss)];
            ben_mklut_block_scalar(&x, d, ss, &mut lut_ref);
            ben_mklut_block(&x, d, ss, &mut lut_fast);
            assert_eq!(lut_ref[0..4], lut_fast[0..4], "scale mismatch d={d}");
            let lut_diff = lut_ref[64..]
                .iter()
                .zip(&lut_fast[64..])
                .filter(|(a, b)| a != b)
                .count();
            assert!(lut_diff == 0, "LUT byte mismatch d={d}: {lut_diff} bytes");

            let mut y_ref = [0f32; 32];
            let mut y_fast = [0f32; 32];
            ben_g32_block_scalar(&g, ss, &lut_ref, &mut y_ref);
            ben_g32_block(&g, ss, &lut_fast, &mut y_fast);
            let mut max_err = 0f32;
            for r in 0..32 {
                max_err = max_err.max((y_ref[r] - y_fast[r]).abs());
            }
            assert!(max_err <= 1e-4, "d={d} max_err={max_err}");

            // Direct dot-product check against the unquantized codebook.
            let cb = codebook(d);
            let mut y_exact = [0f32; 32];
            for r in 0..32 {
                let scale = f16_to_f32(u16::from_le_bytes([g[2 * r], g[2 * r + 1]]));
                let mut acc = 0f32;
                for s in (0..ss).step_by(2) {
                    let b = g[64 + (s / 2) * 32 + r];
                    let c0 = (b & 0x0f) as usize;
                    let c1 = (b >> 4) as usize;
                    for (seg, code) in [(s, c0), (s + 1, c1)] {
                        for k in 0..d {
                            let xi = seg * d + k;
                            if xi < 256 {
                                acc += x[xi] * cb[k * 16 + code];
                            }
                        }
                    }
                }
                y_exact[r] = acc * scale;
            }
            let mut q_err = 0f32;
            for r in 0..32 {
                q_err = q_err.max((y_exact[r] - y_fast[r]).abs());
            }
            assert!(q_err <= 5e-3, "d={d} quant error vs exact={q_err}");
        }
    }

    #[test]
    fn ben_ss256_edge_case() {
        let mut seed = 0xdead_beef_cafe_babeu64;
        let ss = 256usize;
        let d = 1usize;
        let mut x = [0f32; 256];
        for v in &mut x {
            *v = ((lcg(&mut seed) >> 40) as f32 / (1u32 << 24) as f32) - 0.5;
        }
        let mut g = vec![0u8; ben_blk_bytes(ss)];
        for r in 0..32 {
            let s = ((lcg(&mut seed) >> 40) as f32 / (1u32 << 24) as f32) * 0.2 - 0.1;
            g[2 * r..2 * r + 2].copy_from_slice(&f32_to_f16(s).to_le_bytes());
        }
        for byte in &mut g[64..] {
            *byte = (lcg(&mut seed) >> 56) as u8;
        }
        let mut lut_ref = vec![0u8; ben_lut_bytes(ss)];
        let mut lut_fast = vec![0u8; ben_lut_bytes(ss)];
        ben_mklut_block_scalar(&x, d, ss, &mut lut_ref);
        ben_mklut_block(&x, d, ss, &mut lut_fast);
        let mut y_ref = [0f32; 32];
        let mut y_fast = [0f32; 32];
        ben_g32_block_scalar(&g, ss, &lut_ref, &mut y_ref);
        ben_g32_block(&g, ss, &lut_fast, &mut y_fast);
        for r in 0..32 {
            assert!((y_ref[r] - y_fast[r]).abs() <= 1e-4);
        }
    }

    #[test]
    fn bang_roundtrip_synthetic() {
        let n_rows = 600usize;
        let t_cnt = 2usize;
        let mut bit0 = [0u8; 128];
        let mut bit1 = [0u8; 128];
        for i in 0..128 {
            bit0[i] = if i % 4 == 0 { 0 } else { 2 }; // 96*2 = 192 bits = 24 bytes
            bit1[i] = 1; // 128*1 = 128 bits = 16 bytes
        }
        let bh = [24usize, 16usize];
        let row_tier: Vec<usize> = (0..n_rows).map(|r| if (r * 7 + r / 13) % 3 == 0 { 1 } else { 0 }).collect();

        let n_words = n_rows.div_ceil(32);
        let n_sb = n_rows.div_ceil(512);
        let mut tier_words = vec![0u64; n_words];
        let mut rank_table = vec![0u32; n_sb * 4];
        let mut counts = [0u32; 4];
        for r in 0..n_rows {
            if r % 512 == 0 {
                let sb = r / 512;
                for t in 0..4 {
                    rank_table[sb * 4 + t] = counts[t];
                }
            }
            let t = row_tier[r];
            tier_words[r >> 5] |= (t as u64) << ((r & 31) * 2);
            counts[t] += 1;
        }

        let mut muc = [0f32; 160];
        for (i, v) in muc.iter_mut().enumerate() {
            *v = (i as f32) * 0.125 - 10.0;
        }

        let header_end = 24 + t_cnt * 144 + 16 + 160 * 4;
        let tier_off = header_end;
        let rank_off = tier_off + n_words * 8;
        let vt0 = rank_off + n_sb * 16;
        let vt1 = vt0 + counts[0] as usize * bh[0];
        let total = vt1 + counts[1] as usize * bh[1];
        let mut blob = vec![0u8; total];

        blob[0..4].copy_from_slice(b"BANG");
        blob[4..8].copy_from_slice(&1u32.to_le_bytes());
        blob[8..16].copy_from_slice(&(n_rows as u64).to_le_bytes());
        blob[16..20].copy_from_slice(&(t_cnt as u32).to_le_bytes());
        blob[24..24 + 128].copy_from_slice(&bit0);
        blob[24 + 128..24 + 132].copy_from_slice(&(bh[0] as u32).to_le_bytes());
        blob[24 + 136..24 + 144].copy_from_slice(&(vt0 as u64).to_le_bytes());
        blob[24 + 144..24 + 144 + 128].copy_from_slice(&bit1);
        blob[24 + 144 + 128..24 + 144 + 132].copy_from_slice(&(bh[1] as u32).to_le_bytes());
        blob[24 + 144 + 136..24 + 144 + 144].copy_from_slice(&(vt1 as u64).to_le_bytes());
        let q = 24 + t_cnt * 144;
        blob[q..q + 8].copy_from_slice(&(tier_off as u64).to_le_bytes());
        blob[q + 8..q + 16].copy_from_slice(&(rank_off as u64).to_le_bytes());
        for (i, v) in muc.iter().enumerate() {
            blob[q + 16 + 4 * i..q + 20 + 4 * i].copy_from_slice(&v.to_le_bytes());
        }
        for (i, w) in tier_words.iter().enumerate() {
            blob[tier_off + i * 8..tier_off + (i + 1) * 8].copy_from_slice(&w.to_le_bytes());
        }
        for (i, rv) in rank_table.iter().enumerate() {
            blob[rank_off + i * 4..rank_off + (i + 1) * 4].copy_from_slice(&rv.to_le_bytes());
        }

        let mut cur = [0usize; 2];
        let mut expected_bytes = Vec::with_capacity(n_rows);
        for r in 0..n_rows {
            let t = row_tier[r];
            let sz = bh[t];
            let start = if t == 0 { vt0 } else { vt1 } + cur[t] * sz;
            cur[t] += 1;
            let mut row_b = vec![0u8; sz];
            for (j, b) in row_b.iter_mut().enumerate() {
                *b = ((r * 31 + j * 17 + t * 5) & 0xff) as u8;
            }
            blob[start..start + sz].copy_from_slice(&row_b);
            expected_bytes.push(row_b);
        }

        let meta = BangMeta::open(&blob).expect("open BANG");
        assert_eq!(meta.n_rows, n_rows);
        for r in [0, 1, 31, 32, 511, 512, 513, 599] {
            let (t, sl) = meta.row_slice(&blob, r);
            assert_eq!(t, row_tier[r], "tier mismatch at row {r}");
            assert_eq!(sl, expected_bytes[r].as_slice(), "slice mismatch at row {r}");
            let mut out = [0f32; 128];
            meta.decode_row(&blob, r, &mut out);
            // Independent decode reference.
            let bit = if t == 0 { &bit0 } else { &bit1 };
            let mut tmp = [0u8; 72];
            tmp[..sl.len()].copy_from_slice(sl);
            let (mut s, mut o) = (0usize, 0usize);
            for i in 0..128 {
                let rb = bit[i] as usize;
                let want = if rb == 0 {
                    0.0
                } else {
                    let bi = o >> 3;
                    let w = ((tmp[bi] as u32 | ((tmp[bi + 1] as u32) << 8)) >> (o & 7))
                        & ((1u32 << rb) - 1);
                    o += rb;
                    let b = (w & 1) as usize;
                    let val = muc[rb * 32 + BG_SUB[s][b] + 4 * ((w >> 1) as usize)];
                    s = ((s << 1) & 7) | b;
                    val
                };
                assert_eq!(out[i].to_bits(), want.to_bits(), "row {r} elem {i}");
            }
        }
    }
}
