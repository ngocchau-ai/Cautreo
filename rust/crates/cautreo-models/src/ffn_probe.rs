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
        let s = match m {
            "tok" => Some(Skip::Tok(f)),
            "blk" => Some(Skip::Blk(f)),
            "static" => Some(Skip::Static(f)),
            _ => None,
        };
        if s.is_some() {
            eprintln!("cautreo: CAUTREO_FFN_SKIP={v} is on: FFN neurons are skipped, output is NOT the reference model's");
        }
        s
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
    if hist_on() {
        let mut s = STATS.lock().unwrap_or_else(|p| p.into_inner());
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

/// Relative thresholds (x rms(|g|) of the row) used by the Qwen4/MoE histogram probe.
pub const HIST_EPS: [f32; 5] = [1e-3, 1e-2, 1e-1, 0.5, 1.0];

/// `CAUTREO_NSKIP=<eps>`: per row, zero the `g` neurons with `|g| < eps * rms(|g|)` before
/// `down` (step 1 of the neuron-skip experiment: same matvec, zeroed activations; measures
/// quality only). Stats are accumulated and written by [`write_nskip_json`] when
/// `CAUTREO_NSKIP_STATS=<path>` is set.
fn nskip_eps() -> Option<f32> {
    static E: OnceLock<Option<f32>> = OnceLock::new();
    *E.get_or_init(|| {
        let e = std::env::var("CAUTREO_NSKIP")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|e| *e > 0.0 && e.is_finite());
        if let Some(e) = e {
            eprintln!("cautreo: CAUTREO_NSKIP={e} is on: small neurons are skipped, output is NOT the reference model's");
        }
        e
    })
}

#[derive(Default)]
struct NSkipStats {
    rows: u64,
    neurons: u64,
    dead: u64,
    dead_mass: f64,
    tot_mass: f64,
}

static NSTATS: Mutex<Option<NSkipStats>> = Mutex::new(None);

/// Zeroes `|g| < eps * rms` per row of `n` rows of `f` values. No-op unless `CAUTREO_NSKIP`.
pub(crate) fn nskip_rows(n: usize, f: usize, g: &mut [f32]) {
    let Some(eps) = nskip_eps() else { return };
    if f == 0 || g.len() < n * f {
        return;
    }
    let (mut rows, mut neurons, mut dead, mut dmass, mut tmass) = (0u64, 0u64, 0u64, 0f64, 0f64);
    for t in 0..n {
        let (r, f_, d, m, l) = nskip_apply(eps, &mut g[t * f..(t + 1) * f]);
        rows += r;
        neurons += f_;
        dead += d;
        dmass += m;
        tmass += l;
    }
    let mut s = NSTATS.lock().unwrap_or_else(|p| p.into_inner());
    let s = s.get_or_insert_with(NSkipStats::default);
    s.rows += rows;
    s.neurons += neurons;
    s.dead += dead;
    s.dead_mass += dmass;
    s.tot_mass += tmass;
}

/// One row: returns (rows=1, neurons, dead, dead L1 mass, total L1 mass).
fn nskip_apply(eps: f32, row: &mut [f32]) -> (u64, u64, u64, f64, f64) {
    let f = row.len();
    let ms: f64 = row.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / f as f64;
    let th = eps * ms.sqrt() as f32;
    let l1: f64 = row.iter().map(|v| f64::from(v.abs())).sum();
    let mut d = 0u64;
    let mut m = 0f64;
    for v in row.iter_mut() {
        if v.abs() < th {
            m += f64::from(v.abs());
            *v = 0.0;
            d += 1;
        }
    }
    (1, f as u64, d, m, l1)
}

/// Writes the `CAUTREO_NSKIP` stats as JSON when `CAUTREO_NSKIP_STATS=<path>` is set.
pub fn write_nskip_json() {
    let Ok(path) = std::env::var("CAUTREO_NSKIP_STATS") else { return };
    let s = NSTATS.lock().unwrap_or_else(|p| p.into_inner());
    let s = s.as_ref();
    let (rows, neurons, dead, dmass, tmass) = match s {
        Some(s) => (s.rows, s.neurons, s.dead, s.dead_mass, s.tot_mass),
        None => (0, 0, 0, 0.0, 0.0),
    };
    let j = format!(
        "{{\"eps\":{},\"rows\":{rows},\"neurons\":{neurons},\"dead\":{dead},\"dead_pct\":{:.4},\"dead_mass_pct\":{:.4}}}\n",
        nskip_eps().map(|e| e as f64).unwrap_or(0.0),
        if neurons > 0 { 100.0 * dead as f64 / neurons as f64 } else { 0.0 },
        if tmass > 0.0 { 100.0 * dmass / tmass } else { 0.0 }
    );
    let _ = std::fs::write(path, j);
}

#[derive(Clone, Default)]
struct HistAcc {
    rows: u64,
    neurons: u64,
    dead: [u64; 5],
    groups: u64,
    half: [u64; 5],
    all: [u64; 5],
    dead_mass: [f64; 5],
    tot_mass: f64,
    gbucket: [[u64; 6]; 5],
    /// per neuron, per eps: how many rows had |g| < eps*rms
    ncount: [Vec<u32>; 5],
    /// per neuron, per eps: rows observed
    nrows: [Vec<u32>; 5],
}

impl HistAcc {
    fn add(&mut self, o: &HistAcc) {
        self.rows += o.rows;
        self.neurons += o.neurons;
        self.groups += o.groups;
        self.tot_mass += o.tot_mass;
        for i in 0..5 {
            self.dead[i] += o.dead[i];
            self.half[i] += o.half[i];
            self.all[i] += o.all[i];
            self.dead_mass[i] += o.dead_mass[i];
            for b in 0..6 {
                self.gbucket[i][b] += o.gbucket[i][b];
            }
        }
        // neuron counts are per-layer arrays; only merge when shapes match (layer totals
        // concatenate, which is fine for the percentages derived from them)
        for i in 0..5 {
            if self.ncount[i].len() == o.ncount[i].len() && self.ncount[i].len() > 0 {
                for (a, b) in self.ncount[i].iter_mut().zip(&o.ncount[i]) {
                    *a += *b;
                }
                for (a, b) in self.nrows[i].iter_mut().zip(&o.nrows[i]) {
                    *a += *b;
                }
            } else {
                self.ncount[i].extend_from_slice(&o.ncount[i]);
                self.nrows[i].extend_from_slice(&o.nrows[i]);
            }
        }
    }
}

/// (layer, kind) -> accumulator; kind 0 = routed expert, 1 = shared expert.
static HIST: Mutex<Option<std::collections::BTreeMap<(usize, u8), HistAcc>>> = Mutex::new(None);

fn hist_on() -> bool {
    env_once!(bool, std::env::var_os("CAUTREO_FFN_STATS").is_some())
}

/// Histogram of |g| over `n` rows of `f` neurons (`g` = silu(gate)*up, the input of `down`).
/// Enabled by `CAUTREO_FFN_STATS=<csv path>`; written by [`write_hist_csv`].
pub(crate) fn hist_rows(layer: usize, kind: u8, n: usize, f: usize, g: &[f32]) {
    if f == 0 || !hist_on() {
        return;
    }
    let mut h = HIST.lock().unwrap_or_else(|p| p.into_inner());
    let map = h.get_or_insert_with(std::collections::BTreeMap::new);
    let e = map.entry((layer, kind)).or_default();
    let ng = if f % 64 == 0 { f / 64 } else { 0 };
    let is_new = e.ncount[0].len() != f;
    if is_new {
        for i in 0..5 {
            e.ncount[i] = vec![0; f];
            e.nrows[i] = vec![0; f];
        }
    }
    for t in 0..n {
        let row = &g[t * f..(t + 1) * f];
        let ms: f64 = row.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / f as f64;
        let rms = ms.sqrt() as f32;
        e.rows += 1;
        e.neurons += f as u64;
        e.groups += ng as u64;
        let l1: f64 = row.iter().map(|v| f64::from(v.abs())).sum();
        e.tot_mass += l1;
        for k in 0..5 {
            let th = HIST_EPS[k] * rms;
            let mut d = 0u64;
            let mut dm = 0f64;
            for &v in row {
                if v.abs() < th {
                    d += 1;
                    dm += f64::from(v.abs());
                }
            }
            e.dead[k] += d;
            e.dead_mass[k] += dm;
            for (j, &v) in row.iter().enumerate() {
                e.nrows[k][j] += 1;
                if v.abs() < th {
                    e.ncount[k][j] += 1;
                }
            }
            if ng > 0 {
                let mut half = 0u64;
                let mut all = 0u64;
                for gi in 0..ng {
                    let sl = &row[gi * 64..(gi + 1) * 64];
                    let dg = sl.iter().filter(|v| v.abs() < th).count();
                    if dg * 2 >= 64 {
                        half += 1;
                    }
                    if dg == 64 {
                        all += 1;
                    }
                    let b = match dg {
                        0 => 0,
                        1..=16 => 1,
                        17..=32 => 2,
                        33..=48 => 3,
                        49..=63 => 4,
                        _ => 5,
                    };
                    e.gbucket[k][b] += 1;
                }
                e.half[k] += half;
                e.all[k] += all;
            }
        }
    }
}

/// Writes the `CAUTREO_FFN_STATS` histogram as CSV (one row per layer/kind/eps plus totals).
pub fn write_hist_csv() {
    let Ok(path) = std::env::var("CAUTREO_FFN_STATS") else { return };
    let h = HIST.lock().unwrap_or_else(|p| p.into_inner());
    let Some(map) = h.as_ref() else { return };
    if map.is_empty() {
        return;
    }
    let mut s = String::from(
        "scope,layer,kind,rows,dim,eps,dead_pct,mass_dead_pct,grp64_half_dead_pct,grp64_all_dead_pct,grp0_pct,grp1_16_pct,grp17_32_pct,grp33_48_pct,grp49_63_pct,grp64_pct\n",
    );
    let mut tot = [HistAcc::default(), HistAcc::default(), HistAcc::default()];
    let emit = |s: &mut String, scope: &str, layer: i64, kind: &str, e: &HistAcc| {
        let dim = if e.rows > 0 { e.neurons / e.rows } else { 0 };
        for k in 0..5 {
            let dead = if e.neurons > 0 { 100.0 * e.dead[k] as f64 / e.neurons as f64 } else { 0.0 };
            let mass = if e.tot_mass > 0.0 { 100.0 * e.dead_mass[k] / e.tot_mass } else { 0.0 };
            let half = if e.groups > 0 { 100.0 * e.half[k] as f64 / e.groups as f64 } else { 0.0 };
            let all = if e.groups > 0 { 100.0 * e.all[k] as f64 / e.groups as f64 } else { 0.0 };
            let gb: Vec<String> = (0..6)
                .map(|b| format!("{:.4}", if e.groups > 0 { 100.0 * e.gbucket[k][b] as f64 / e.groups as f64 } else { 0.0 }))
                .collect();
            s.push_str(&format!(
                "{scope},{layer},{kind},{},{dim},{},{dead:.4},{mass:.4},{half:.4},{all:.4},{}\n",
                e.rows,
                HIST_EPS[k],
                gb.join(",")
            ));
        }
    };
    for ((li, kind), e) in map.iter() {
        let kn = if *kind == 0 { "routed" } else { "shared" };
        emit(&mut s, "layer", *li as i64, kn, e);
        let ki = *kind as usize;
        if ki < 2 {
            tot[ki].add(e);
        }
        tot[2].add(e);
    }
    emit(&mut s, "total", -1, "routed", &tot[0]);
    emit(&mut s, "total", -1, "shared", &tot[1]);
    emit(&mut s, "total", -1, "all", &tot[2]);
    let _ = std::fs::write(&path, s);
    // per-neuron CSV: is a neuron *always* dead (structured) or just dead on some rows?
    let mut n = String::from("layer,kind,eps,neuron,rows,dead_rows,dead_rate\n");
    for ((li, kind), e) in map.iter() {
        let kn = if *kind == 0 { "routed" } else { "shared" };
        for k in 0..5 {
            for j in 0..e.ncount[k].len() {
                let r = e.nrows[k][j].max(1);
                n.push_str(&format!(
                    "{li},{kn},{},{j},{},{},{:.4}\n",
                    HIST_EPS[k],
                    e.nrows[k][j],
                    e.ncount[k][j],
                    e.ncount[k][j] as f64 / r as f64
                ));
            }
        }
    }
    let _ = std::fs::write(format!("{path}.neurons.csv"), n);
}

/// Writes the accumulated stats: u32 layers, u32 neurons, then per layer l1[f] f64, l2[f] f64,
/// tokens u64.
pub fn write_stats() {
    let Ok(f) = std::env::var("CAUTREO_FFN_STATS") else { return };
    let s = STATS.lock().unwrap_or_else(|p| p.into_inner());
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
