//! Synthetic files for the tests. Built from a fixed generator, so the same bytes can be given to
//! the C++ reference (`kiem/README.md`); nothing here comes from a real model.
#![allow(dead_code)]

/// The generator of `kiem/doi_chieu.cpp`.
pub struct Rng(pub u64);
impl Rng {
    pub fn u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.u32() >> 8) as usize % n
    }
    /// In `[-1, 1)`.
    pub fn f32(&mut self) -> f32 {
        (self.u32() >> 8) as f32 / (1u32 << 23) as f32 - 1.0
    }
    pub fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.f32()).collect()
    }
}

/// FNV-1a over the bits of the values.
pub fn hash(v: impl IntoIterator<Item = f32>) -> u64 {
    v.into_iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325, |h, b| {
            (h ^ b as u64).wrapping_mul(0x100_0000_01b3)
        })
}

fn put(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_le_bytes());
}

pub const SEGS: [usize; 7] = [0, 256, 128, 86, 64, 52, 44];
/// Row scales: ordinary, negative, zero, smallest subnormal, largest finite.
const SCALES: [u16; 8] = [0x3c00, 0x1234, 0xb123, 0, 0x8000, 1, 0x7bff, 0x2e66];

/// A BEN tensor of `n` experts whose entries walk through every `d`, dropped blocks and, for down
/// (`cols == 512`), short entries.
pub fn ben(seed: u64, n: usize, rows: usize, cols: usize) -> Vec<u8> {
    ben_scaled(seed, n, rows, cols, &SCALES)
}
/// [`ben`] with the given row scales (half precision), repeated.
pub fn ben_scaled(seed: u64, n: usize, rows: usize, cols: usize, scales: &[u16]) -> Vec<u8> {
    let mut g = Rng(seed);
    let down = cols == 512;
    let per = if down { 2 } else { rows / 32 };
    let tiles = if down { rows / 32 } else { cols / 256 };
    let mut b = Vec::new();
    for v in [doc_nen::ben::MAGIC, 0x7e, per as u32, 0] {
        put(&mut b, v);
    }
    b.resize((64 + 4 * n * per).next_multiple_of(32), 0);
    for i in 0..n * per {
        let d = i % 7;
        if d == 0 {
            continue;
        }
        let short = down && g.below(2) == 0;
        let segs = if short {
            2 * (1 + g.below(SEGS[d] / 2))
        } else {
            SEGS[d]
        };
        let m = (d as u32) << 29 | ((segs / 2 % 128) as u32) << 22 | (b.len() / 32) as u32;
        b[64 + 4 * i..68 + 4 * i].copy_from_slice(&m.to_le_bytes());
        for t in 0..tiles {
            for r in 0..32 {
                let s = scales[(r + t) % scales.len()];
                b.extend_from_slice(&s.to_le_bytes());
            }
            for _ in 0..segs * 4 {
                let v = g.u32();
                put(&mut b, v);
            }
        }
        b.resize(b.len().next_multiple_of(32), 0);
    }
    b
}

/// Frequencies of `q` contexts with `n` symbols that sum to 2^14, peaked in the middle.
fn freqs(g: &mut Rng, b: &mut Vec<u8>, q: usize, n: usize, zeros: bool) {
    for _ in 0..q {
        let mut f: Vec<usize> = (0..n)
            .map(|i| {
                if zeros && i % 9 == 0 {
                    0
                } else {
                    1 + g.below(600) / (1 + i.abs_diff(n / 2))
                }
            })
            .collect();
        f[n / 2] += (1 << 14) - f.iter().sum::<usize>();
        f.iter()
            .for_each(|&f| b.extend_from_slice(&(f as u16).to_le_bytes()));
    }
}
fn ghead(b: &mut Vec<u8>) {
    b.extend_from_slice(b"GGUF");
    b.resize(b.len() + 28, 7);
}
fn noise(g: &mut Rng, b: &mut Vec<u8>, n: usize) {
    (0..n).for_each(|_| b.push((g.u32() >> 24) as u8));
}

/// The coder maps any bytes to some row, so random rows cover it better than encoded ones.
pub fn ztab3(seed: u64, rows: u64, s: u32) -> Vec<u8> {
    let (mut g, mut b) = (Rng(seed), b"ZTAB3\0\0\0".to_vec());
    put(&mut b, s);
    put(&mut b, 32);
    b.extend_from_slice(&rows.to_le_bytes());
    freqs(&mut g, &mut b, 4, 31, false);
    assert_eq!(b.len(), 272);
    ghead(&mut b);
    for _ in 0..rows {
        let scale = g.u32() as u16 & 0xbfff; // any finite half below 2
        b.extend_from_slice(&scale.to_le_bytes());
        noise(&mut g, &mut b, s as usize);
    }
    b
}

pub fn ztab4(seed: u64, groups: &[(u64, u32)]) -> Vec<u8> {
    let (mut g, mut b) = (Rng(seed), b"ZTAB4\0\0\0".to_vec());
    put(&mut b, groups.len() as u32);
    put(&mut b, 32);
    b.extend_from_slice(&groups.iter().map(|x| x.0).sum::<u64>().to_le_bytes());
    for &(rows, s) in groups {
        b.extend_from_slice(&rows.to_le_bytes());
        put(&mut b, s);
        put(&mut b, 0);
        (0..16)
            .for_each(|_| b.extend_from_slice(&((1 + g.below(1000)) as f32 * 1e-3).to_le_bytes()));
        freqs(&mut g, &mut b, 2, 32, true);
    }
    b.resize(440, 0);
    ghead(&mut b);
    groups
        .iter()
        .for_each(|&(rows, s)| noise(&mut g, &mut b, rows as usize * s as usize));
    b
}

pub fn ztab5(seed: u64, rows: u64, width: u32, s: u32) -> Vec<u8> {
    let (mut g, mut b) = (Rng(seed), b"ZTAB5\0\0\0".to_vec());
    for v in [width, s, 32, 0] {
        put(&mut b, v);
    }
    b.extend_from_slice(&rows.to_le_bytes());
    freqs(&mut g, &mut b, 2, 32, true);
    assert_eq!(b.len(), 160);
    ghead(&mut b);
    noise(&mut g, &mut b, rows as usize * s as usize);
    b
}

/// `BANG` with four tiers of different widths, rows spread at random over them.
pub fn bang(seed: u64, rows: usize) -> Vec<u8> {
    let mut g = Rng(seed);
    let bits: Vec<Vec<u8>> = (0..4)
        .map(|t| {
            (0..128)
                .map(|_| [g.below(5), 4, g.below(2), 0][t] as u8)
                .collect()
        })
        .collect();
    let size: Vec<usize> = bits
        .iter()
        .map(|b| b.iter().map(|&x| x as usize).sum::<usize>().div_ceil(8))
        .collect();
    let tier: Vec<usize> = (0..rows).map(|_| g.below(4)).collect();
    let head = 24 + 4 * 144 + 16 + 160 * 4;
    let tier_off = head;
    let rank_off = tier_off + rows.div_ceil(32) * 8;
    let mut off = rank_off + rows.div_ceil(512) * 16;
    let mut b = b"BANG".to_vec();
    put(&mut b, 1);
    b.extend_from_slice(&(rows as u64).to_le_bytes());
    put(&mut b, 4);
    put(&mut b, 0);
    for t in 0..4 {
        b.extend_from_slice(&bits[t]);
        put(&mut b, size[t] as u32);
        put(&mut b, 0);
        b.extend_from_slice(&(off as u64).to_le_bytes());
        off += tier.iter().filter(|&&x| x == t).count() * size[t];
    }
    b.extend_from_slice(&(tier_off as u64).to_le_bytes());
    b.extend_from_slice(&(rank_off as u64).to_le_bytes());
    (0..160).for_each(|_| b.extend_from_slice(&g.f32().to_le_bytes()));
    for w in tier.chunks(32) {
        let w = w
            .iter()
            .enumerate()
            .fold(0u64, |w, (i, &t)| w | (t as u64) << (2 * i));
        b.extend_from_slice(&w.to_le_bytes());
    }
    let mut n = [0u32; 4];
    for (r, &t) in tier.iter().enumerate() {
        if r % 512 == 0 {
            n.iter().for_each(|&n| put(&mut b, n));
        }
        n[t] += 1;
    }
    assert_eq!(b.len(), rank_off + rows.div_ceil(512) * 16);
    noise(&mut g, &mut b, off - rank_off - rows.div_ceil(512) * 16);
    b
}
