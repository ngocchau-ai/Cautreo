//! Experiment probe for 05l (e-gram / hot-cold FFN neurons). Off unless an env var is set:
//! - `CAUTREO_FFN_STATS=f`: accumulate, per layer and FFN neuron, sum |g| (g = silu(gate)*up,
//!   the input of `down`), sum g^2, and the token count; written to `f` by [`write_stats`].
//! - `CAUTREO_FFN_SKIP=mode:frac` zeroes part of `g` before `down` (simulates not reading
//!   those `down` columns): `tok` = per token the `frac` smallest |g| neurons; `blk` = neurons
//!   sorted by the hotness file `CAUTREO_FFN_HOT` into blocks of 256, per token the `frac`
//!   blocks with the smallest L1; `static` = always the `frac` coldest blocks of that order.
//!   `blkp` = like `blk` but the block choice comes from a cheap predictor: the block's sum of
//!   |hidden . mean-row| is not available, so it uses |up| magnitudes (needs the up output).
use std::sync::{Mutex, OnceLock};

struct Stats {
    l1: Vec<Vec<f64>>,
    l2: Vec<Vec<f64>>,
    toks: Vec<u64>,
}

static STATS: Mutex<Option<Stats>> = Mutex::new(None);

#[derive(Clone)]
enum Skip {
    Tok(f32),
    Blk(f32),
    Static(f32),
}

fn skip() -> &'static Option<Skip> {
    static S: OnceLock<Option<Skip>> = OnceLock::new();
    S.get_or_init(|| {
        let v = std::env::var("CAUTREO_FFN_SKIP").ok()?;
        let (m, f) = v.split_once(':')?;
        let f: f32 = f.parse().ok()?;
        match m {
            "tok" => Some(Skip::Tok(f)),
            "blk" => Some(Skip::Blk(f)),
            "static" => Some(Skip::Static(f)),
            _ => None,
        }
    })
}

/// Per layer: neuron order, hottest first (from a stats file's sum |g|).
fn hot_order() -> &'static Vec<Vec<usize>> {
    static H: OnceLock<Vec<Vec<usize>>> = OnceLock::new();
    H.get_or_init(|| {
        let Ok(f) = std::env::var("CAUTREO_FFN_HOT") else { return Vec::new() };
        let b = std::fs::read(&f).unwrap_or_default();
        if b.len() < 8 {
            return Vec::new();
        }
        let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
        let (nl, nf) = (u(0), u(4));
        let mut o = 8;
        (0..nl)
            .map(|_| {
                let v: Vec<f64> = (0..nf).map(|j| f64::from_le_bytes(b[o + 8 * j..o + 8 * j + 8].try_into().unwrap())).collect();
                o += 8 * nf * 2 + 8; // l1, l2, toks
                let mut idx: Vec<usize> = (0..nf).collect();
                idx.sort_by(|a, b| v[*b].total_cmp(&v[*a]));
                idx
            })
            .collect()
    })
}

/// `CAUTREO_FFN_XSKIP=frac`: per token, zero the `frac` smallest |x| of the gate/up input.
pub(crate) fn xskip(n: usize, d: usize, x: &mut [f32]) {
    static F: OnceLock<Option<f32>> = OnceLock::new();
    let Some(fr) = *F.get_or_init(|| std::env::var("CAUTREO_FFN_XSKIP").ok().and_then(|v| v.parse().ok())) else { return };
    let k = (fr * d as f32) as usize;
    if k == 0 {
        return;
    }
    for t in 0..n {
        let row = &mut x[t * d..(t + 1) * d];
        let mut a: Vec<f32> = row.iter().map(|v| v.abs()).collect();
        a.select_nth_unstable_by(k - 1, |p, q| p.total_cmp(q));
        let th = a[k - 1];
        let mut z = 0;
        for v in row.iter_mut() {
            if v.abs() <= th && z < k {
                *v = 0.0;
                z += 1;
            }
        }
    }
}

pub(crate) fn active() -> bool {
    static A: OnceLock<bool> = OnceLock::new();
    *A.get_or_init(|| std::env::var_os("CAUTREO_FFN_STATS").is_some() || skip().is_some() || std::env::var_os("CAUTREO_FFN_XSKIP").is_some())
}

/// `g`: `n` rows of `f` values for layer `li` of `nl`.
pub(crate) fn probe(li: usize, nl: usize, n: usize, f: usize, g: &mut [f32]) {
    if std::env::var_os("CAUTREO_FFN_STATS").is_some() {
        let mut s = STATS.lock().unwrap();
        let s = s.get_or_insert_with(|| Stats { l1: vec![vec![0.0; f]; nl], l2: vec![vec![0.0; f]; nl], toks: vec![0; nl] });
        for t in 0..n {
            for (j, &v) in g[t * f..(t + 1) * f].iter().enumerate() {
                s.l1[li][j] += v.abs() as f64;
                s.l2[li][j] += (v as f64) * (v as f64);
            }
        }
        s.toks[li] += n as u64;
    }
    let Some(sk) = skip().clone() else { return };
    const B: usize = 256;
    let nb = f / B;
    for t in 0..n {
        let row = &mut g[t * f..(t + 1) * f];
        match sk {
            Skip::Tok(fr) => {
                let k = (fr * f as f32) as usize;
                if k == 0 {
                    continue;
                }
                let mut a: Vec<f32> = row.iter().map(|v| v.abs()).collect();
                a.select_nth_unstable_by(k - 1, |x, y| x.total_cmp(y));
                let th = a[k - 1];
                let mut z = 0;
                for v in row.iter_mut() {
                    if v.abs() <= th && z < k {
                        *v = 0.0;
                        z += 1;
                    }
                }
            }
            Skip::Blk(fr) | Skip::Static(fr) => {
                let ord = &hot_order()[li];
                let k = (fr * nb as f32).round() as usize;
                let drop: Vec<usize> = if matches!(sk, Skip::Static(_)) {
                    (nb - k..nb).collect()
                } else {
                    let mut bl: Vec<(f32, usize)> =
                        (0..nb).map(|b| (ord[b * B..(b + 1) * B].iter().map(|&j| row[j].abs()).sum::<f32>(), b)).collect();
                    bl.sort_by(|x, y| x.0.total_cmp(&y.0));
                    bl[..k].iter().map(|x| x.1).collect()
                };
                for b in drop {
                    for &j in &ord[b * B..(b + 1) * B] {
                        row[j] = 0.0;
                    }
                }
            }
        }
    }
}

/// Writes the accumulated stats: u32 layers, u32 neurons, then per layer l1[f] f64, l2[f] f64,
/// tokens u64.
pub fn write_stats() {
    let Ok(f) = std::env::var("CAUTREO_FFN_STATS") else { return };
    let s = STATS.lock().unwrap();
    let Some(s) = s.as_ref() else { return };
    let mut b = Vec::new();
    b.extend_from_slice(&(s.l1.len() as u32).to_le_bytes());
    b.extend_from_slice(&(s.l1[0].len() as u32).to_le_bytes());
    for li in 0..s.l1.len() {
        s.l1[li].iter().for_each(|v| b.extend_from_slice(&v.to_le_bytes()));
        s.l2[li].iter().for_each(|v| b.extend_from_slice(&v.to_le_bytes()));
        b.extend_from_slice(&s.toks[li].to_le_bytes());
    }
    let _ = std::fs::write(&f, b);
}
