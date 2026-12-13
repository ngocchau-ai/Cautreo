//! Builds a tiered FFN model: per layer, the FFN neurons are grouped in 256-neuron blocks and
//! ranked by importance (calibration E[a^2] times the down column energy). Hot blocks keep their
//! original bytes (k-quant super-blocks are self-contained, so rows and down super-blocks are
//! just reordered); cold blocks are dequantised and re-packed as QG{bits, group}. Reordering
//! neurons does not change the FFN's result.
//!
//! usage: tier BASE.gguf STATS.bin OUT.gguf COLD_FRAC BITS GROUP
//! COLD_FRAC = 1 packs every block (uniform baseline, no split).
use cautreo_formats::gguf::{GgufFile, GgufWriter};
use cautreo_formats::MetaValue;
use cautreo_kernels::dequant_row;
use cautreo_quant::pack_row;
use cautreo_tensor::DType;
use std::collections::HashMap;

const B: usize = 256;

fn h16(b: &[u8]) -> f32 {
    half_to_f32(u16::from_le_bytes([b[0], b[1]]))
}
fn half_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    if e == 0 {
        let v = m as f32 / 1024.0 * 2f32.powi(-14);
        return if s != 0 { -v } else { v };
    }
    if e == 31 {
        return f32::from_bits(s | 0x7f80_0000 | (m << 13));
    }
    f32::from_bits(s | ((e + 112) << 23) | (m << 13))
}
fn f32_to_half(x: f32) -> u16 {
    let b = x.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let m = b & 0x7f_ffff;
    if e <= 0 {
        if e < -10 {
            return s;
        }
        let m = m | 0x80_0000;
        let sh = (14 - e) as u32;
        let mut r = (m >> sh) as u16;
        if (m >> (sh - 1)) & 1 == 1 && ((m & ((1 << (sh - 1)) - 1)) != 0 || r & 1 == 1) {
            r += 1;
        }
        return s | r;
    }
    if e >= 31 {
        return s | 0x7c00;
    }
    let mut r = ((e as u32) << 10 | (m >> 13)) as u16;
    if (m >> 12) & 1 == 1 && ((m & 0xfff) != 0 || r & 1 == 1) {
        r += 1;
    }
    s | r
}

/// ggml block_q2_K: scales[16], qs[64], d, dmin (84 bytes)
fn deq_q2k(b: &[u8], y: &mut [f32]) {
    let (sc, qs) = (&b[0..16], &b[16..80]);
    let (d, mn) = (h16(&b[80..82]), h16(&b[82..84]));
    let (mut is, mut o) = (0usize, 0usize);
    for n in 0..2 {
        let q = &qs[n * 32..n * 32 + 32];
        let mut shift = 0;
        for _ in 0..4 {
            for half in 0..2 {
                let s = sc[is];
                is += 1;
                let (dl, ml) = (d * (s & 0xF) as f32, mn * (s >> 4) as f32);
                for l in 0..16 {
                    y[o] = dl * ((q[l + 16 * half] >> shift) & 3) as f32 - ml;
                    o += 1;
                }
            }
            shift += 2;
        }
    }
}

/// ggml block_q3_K: hmask[32], qs[64], scales[12], d (110 bytes)
fn deq_q3k(b: &[u8], y: &mut [f32]) {
    let (hm, qs, sb) = (&b[0..32], &b[32..96], &b[96..108]);
    let d = h16(&b[108..110]);
    let a = |k: usize| u32::from_le_bytes(sb[4 * k..4 * k + 4].try_into().unwrap());
    let (k1, k2) = (0x0303_0303u32, 0x0f0f_0f0fu32);
    let (a0, a1, tmp) = (a(0), a(1), a(2));
    let aux = [
        (a0 & k2) | ((tmp & k1) << 4),
        (a1 & k2) | (((tmp >> 2) & k1) << 4),
        ((a0 >> 4) & k2) | (((tmp >> 4) & k1) << 4),
        ((a1 >> 4) & k2) | (((tmp >> 6) & k1) << 4),
    ];
    let scales: Vec<i8> = aux.iter().flat_map(|v| v.to_le_bytes()).map(|x| x as i8).collect();
    let (mut is, mut o, mut m) = (0usize, 0usize, 1u8);
    for n in 0..2 {
        let q = &qs[n * 32..n * 32 + 32];
        let mut shift = 0;
        for _ in 0..4 {
            for half in 0..2 {
                let dl = d * (scales[is] as f32 - 32.0);
                is += 1;
                for l in 0..16 {
                    let i = l + 16 * half;
                    let v = ((q[i] >> shift) & 3) as i32 - if hm[i] & m != 0 { 0 } else { 4 };
                    y[o] = dl * v as f32;
                    o += 1;
                }
            }
            shift += 2;
            m <<= 1;
        }
    }
}

/// Dequantise one row of a tensor given by its raw GGML type id (k-quants incl. Q2_K/Q3_K).
fn deq_any(ty: cautreo_formats::gguf::GgmlType, row: &[u8], out: &mut [f32]) {
    use cautreo_formats::gguf::GgmlType as G;
    match ty {
        G::Other(10) => row.chunks_exact(84).zip(out.chunks_exact_mut(256)).for_each(|(b, y)| deq_q2k(b, y)),
        G::Other(11) => row.chunks_exact(110).zip(out.chunks_exact_mut(256)).for_each(|(b, y)| deq_q3k(b, y)),
        t => dequant_row(t.dtype().expect("dtype"), row, out),
    }
}

fn read_stats(p: &str) -> (usize, usize, Vec<Vec<f64>>) {
    let b = std::fs::read(p).unwrap();
    let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
    let (nl, nf) = (u32_at(0), u32_at(4));
    let mut o = 8;
    let f64s = |o: usize, n: usize| (0..n).map(|i| f64::from_le_bytes(b[o + 8 * i..o + 8 * i + 8].try_into().unwrap())).collect::<Vec<_>>();
    let mut l2 = Vec::new();
    for _ in 0..nl {
        let _l1 = f64s(o, nf);
        o += 8 * nf;
        let v = f64s(o, nf);
        o += 8 * nf;
        let toks = u64::from_le_bytes(b[o..o + 8].try_into().unwrap()) as f64;
        o += 8;
        l2.push(v.into_iter().map(|x| x / toks.max(1.0)).collect());
    }
    (nl, nf, l2)
}

struct LayerOut {
    tensors: Vec<(String, DType, Vec<usize>, Vec<u8>)>,
    meta: Vec<(String, MetaValue)>,
    /// FFN bytes this layer would take in its real format (cold part counted at the source's size)
    acct: usize,
}

fn rows_f32(dt: DType, raw: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let rb = raw.len() / rows;
    let mut out = vec![0f32; rows * cols];
    for r in 0..rows {
        dequant_row(dt, &raw[r * rb..(r + 1) * rb], &mut out[r * cols..(r + 1) * cols]);
    }
    out
}

fn layer(f: &GgufFile, src8: Option<&GgufFile>, li: usize, ea2: &[f64], frac: f64, bits: u8, group: usize) -> LayerOut {
    let name = |s: &str| format!("blk.{li}.{s}.weight");
    let t = |s: &str| f.find(&name(s)).unwrap().clone();
    let (tg, tu, td) = (t("ffn_gate"), t("ffn_up"), t("ffn_down"));
    let (nf, d) = (tg.shape[0], tg.shape[1]);
    let (gdt, udt, ddt) = (tg.ggml_type.dtype().unwrap(), tu.ggml_type.dtype().unwrap(), td.ggml_type.dtype().unwrap());
    let (graw, uraw, draw) = (f.tensor_raw(&tg.name).unwrap(), f.tensor_raw(&tu.name).unwrap(), f.tensor_raw(&td.name).unwrap());
    let nb = nf / B;
    let dn = rows_f32(ddt, draw, d, nf);
    let store16 = std::env::var("TIER_STORE").as_deref() == Ok("f16");
    // cold-part source (same tensor names): another quantisation of the same model, else the base
    let hp = |s: &str| -> (cautreo_formats::gguf::GgmlType, &[u8]) {
        match src8 {
            Some(g) => {
                let t = g.find(&name(s)).unwrap();
                (t.ggml_type, g.tensor_raw(&t.name).unwrap())
            }
            None => {
                let t = f.find(&name(s)).unwrap();
                (t.ggml_type, f.tensor_raw(&t.name).unwrap())
            }
        }
    };
    let (dlt, dlraw) = hp("ffn_down");
    let dlrb = dlraw.len() / d;
    let mut dn_hp = vec![0f32; d * nf];
    for r in 0..d {
        deq_any(dlt, &dlraw[r * dlrb..(r + 1) * dlrb], &mut dn_hp[r * nf..(r + 1) * nf]);
    }
    let mut imp: Vec<(f64, usize)> = (0..nb)
        .map(|b| {
            let mut s = 0f64;
            for j in b * B..(b + 1) * B {
                let mut c = 0f64;
                for r in 0..d {
                    let v = dn[r * nf + j] as f64;
                    c += v * v;
                }
                s += ea2[j] * c;
            }
            (s, b)
        })
        .collect();
    imp.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    let ncold = ((nb as f64) * frac).round() as usize;
    let nhot = nb - ncold;
    let mut hot: Vec<usize> = imp[..nhot].iter().map(|x| x.1).collect();
    let mut cold: Vec<usize> = imp[nhot..].iter().map(|x| x.1).collect();
    hot.sort();
    cold.sort();
    let (h, c) = (nhot * B, ncold * B);
    let qg = if store16 { DType::F16 } else { DType::QG { bits, group: group as u8 } };
    let enc = |v: &[f32]| -> Vec<u8> {
        if store16 { v.iter().flat_map(|x| f32_to_half(*x).to_le_bytes()).collect() } else { pack_row(v, bits, group) }
    };
    let mut out = LayerOut { tensors: Vec::new(), meta: Vec::new(), acct: 0 };
    for (tn, raw, dt) in [("ffn_gate", graw, gdt), ("ffn_up", uraw, udt)] {
        let rb = raw.len() / nf;
        let (cdt, craw) = hp(tn);
        let crb = craw.len() / nf;
        let mut hb = Vec::with_capacity(h * rb);
        for &b in &hot {
            hb.extend_from_slice(&raw[b * B * rb..(b + 1) * B * rb]);
        }
        out.acct += hb.len();
        let mut cb = Vec::new();
        let mut row = vec![0f32; d];
        for &b in &cold {
            for j in b * B..(b + 1) * B {
                deq_any(cdt, &craw[j * crb..(j + 1) * crb], &mut row);
                let e = enc(&row);
                out.acct += if store16 { crb } else { e.len() };
                cb.extend(e);
            }
        }
        if c == 0 {
            out.tensors.push((name(tn), dt, vec![nf, d], hb));
        } else if h == 0 {
            out.tensors.push((name(tn), qg, vec![nf, d], cb));
        } else {
            let n = name(tn);
            out.tensors.push((format!("{n}.qg.0"), dt, vec![h, d], hb));
            out.tensors.push((format!("{n}.qg.1"), qg, vec![c, d], cb));
            let part = |s: usize, e: usize, bt: i64| MetaValue::Array(vec![MetaValue::Int(s as i64), MetaValue::Int(e as i64), MetaValue::Int(bt)]);
            out.meta.push((format!("cautreo.split.{n}"), MetaValue::Array(vec![part(0, h, 4), part(h, nf, bits as i64)])));
        }
    }
    let rb = draw.len() / d;
    let bb = rb / nb;
    let lbb = dlrb / nb;
    let mut hb = Vec::with_capacity(d * nhot * bb);
    let mut cb = Vec::new();
    let mut cr = vec![0f32; c];
    for r in 0..d {
        for &b in &hot {
            hb.extend_from_slice(&draw[r * rb + b * bb..r * rb + (b + 1) * bb]);
        }
        if c > 0 {
            for (k, &b) in cold.iter().enumerate() {
                cr[k * B..(k + 1) * B].copy_from_slice(&dn_hp[r * nf + b * B..r * nf + (b + 1) * B]);
            }
            let e = enc(&cr);
            out.acct += if store16 { ncold * lbb } else { e.len() };
            cb.extend(e);
        }
    }
    out.acct += hb.len();
    if c == 0 {
        out.tensors.push((name("ffn_down"), ddt, vec![d, nf], hb));
    } else if h == 0 {
        out.tensors.push((name("ffn_down"), qg, vec![d, nf], cb));
    } else {
        out.tensors.push((name("ffn_down"), ddt, vec![d, h], hb));
        out.tensors.push((name("ffn_down_cold"), qg, vec![d, c], cb));
        out.meta.push((format!("cautreo.tier.{}", name("ffn_down")), MetaValue::Int(h as i64)));
    }
    if li == 0 {
        // self-check of the cold source decode against the base (relative rms difference)
        let (mut e, mut n) = (0f64, 0f64);
        for i in 0..dn.len() {
            e += ((dn[i] - dn_hp[i]) as f64).powi(2);
            n += (dn[i] as f64).powi(2);
        }
        eprintln!("check: layer 0 down, cold source vs base rel rms {:.4} ({:?})", (e / n).sqrt(), dlt);
        for tn in ["ffn_gate", "ffn_up"] {
            let (ct, craw) = hp(tn);
            let (bt, braw) = (f.find(&name(tn)).unwrap().ggml_type, f.tensor_raw(&name(tn)).unwrap());
            let (crb, brb) = (craw.len() / nf, braw.len() / nf);
            let (mut a, mut b) = (vec![0f32; d], vec![0f32; d]);
            let (mut e, mut n) = (0f64, 0f64);
            for j in 0..nf {
                deq_any(ct, &craw[j * crb..(j + 1) * crb], &mut a);
                deq_any(bt, &braw[j * brb..(j + 1) * brb], &mut b);
                for k in 0..d {
                    e += ((a[k] - b[k]) as f64).powi(2);
                    n += (b[k] as f64).powi(2);
                }
            }
            eprintln!("check: layer 0 {tn}, cold source vs base rel rms {:.4} ({:?})", (e / n).sqrt(), ct);
        }
    }
    out
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let t0 = std::time::Instant::now();
    let f = GgufFile::open(&a[1]).unwrap();
    let src8 = std::env::var("TIER_SRC").ok().map(|p| GgufFile::open(p).unwrap());
    let (nl, _nf, ea2) = read_stats(&a[2]);
    let frac: f64 = a[4].parse().unwrap();
    let bits: u8 = a[5].parse().unwrap();
    let group: usize = a[6].parse().unwrap();
    let mut outs: HashMap<usize, LayerOut> = HashMap::new();
    let th = 4;
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..th)
            .map(|k| {
                let (f, ea2, src8) = (&f, &ea2, src8.as_ref());
                s.spawn(move || (k..nl).step_by(th).map(|li| (li, layer(f, src8, li, &ea2[li], frac, bits, group))).collect::<Vec<_>>())
            })
            .collect();
        for h in hs {
            outs.extend(h.join().unwrap());
        }
    });
    let mut w = GgufWriter::new();
    for (k, v) in f.metadata() {
        w.meta(k, v.clone());
    }
    for li in 0..nl {
        for (k, v) in &outs[&li].meta {
            w.meta(k, v.clone());
        }
    }
    let ffn = |n: &str| {
        let li = n.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|x| x.parse::<usize>().ok());
        matches!(li, Some(l) if l < nl) && (n.ends_with(".ffn_gate.weight") || n.ends_with(".ffn_up.weight") || n.ends_with(".ffn_down.weight"))
    };
    let (mut ffn_old, mut ffn_new) = (0usize, 0usize);
    for t in f.all_tensors() {
        if ffn(&t.name) {
            ffn_old += f.tensor_raw(&t.name).unwrap().len();
            continue;
        }
        w.tensor(&t.name, t.ggml_type.dtype().unwrap(), &t.shape, f.tensor_raw(&t.name).unwrap().to_vec()).unwrap();
    }
    for li in 0..nl {
        ffn_new += outs[&li].acct;
        for (n, dt, sh, b) in &outs[&li].tensors {
            w.tensor(n, *dt, sh, b.clone()).unwrap();
        }
    }
    drop(outs);
    w.write_to(&a[3]).unwrap();
    eprintln!(
        "tier: frac {frac} QG{bits}/{group}: FFN {:.1} MB -> {:.1} MB ({:.1}%), {:.1} s",
        ffn_old as f64 / 1e6,
        ffn_new as f64 / 1e6,
        100.0 * ffn_new as f64 / ffn_old as f64,
        t0.elapsed().as_secs_f64()
    );
}
