//! Compressed per-layer embedding tables: `BANG`, `ZTAB3`, `ZTAB4`, `ZTAB5`.
//!
//! The bytes are either a `.bg` / `.z3` file or the [`crate::TABLE_TENSOR`] tensor of a
//! single-file GGUF: same content. Rows are decoded one at a time, a few microseconds each.
//!
//! `ZTAB*` rows are rounded to BF16, as `z3run` and `Qwen4-nen` do, so a model sees the same
//! numbers whichever program reads the table.
use crate::num::{f16_to_f32, f32_at, round_bf16, u16_at, u32_at, u64_at};
use crate::{err, Error};
use std::ops::Range;

/// Largest row width of any format.
pub const MAX_WIDTH: usize = 128;

/// Parsed header of a compressed table. Holds no reference to the file bytes.
#[derive(Clone)]
pub struct Table {
    rows: u64,
    width: usize,
    len: usize,
    kind: Kind,
}

#[derive(Clone)]
enum Kind {
    Bang(Box<Bang>),
    Z3 {
        start: usize,
        s: usize,
        t: Box<Freq<4, 31>>,
    },
    Z4 {
        start: usize,
        groups: Vec<Z4Group>,
    },
    Z5 {
        start: usize,
        s: usize,
        t: Box<Freq<2, 32>>,
    },
}

#[derive(Clone)]
struct Z4Group {
    rows: u64,
    s: usize,
    scale: [f32; 16],
    t: Box<Freq<2, 32>>,
}

impl std::fmt::Debug for Table {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Table({}, {} rows x {})",
            self.format(),
            self.rows,
            self.width
        )
    }
}

const MAX_ROWS: u64 = 1 << 40;
/// Bytes before the embedded GGUF header.
const Z3_HEAD: usize = 272;
const Z4_HEAD: usize = 440;
const Z5_HEAD: usize = 160;
const BAD: &str = "damaged table header";
const SHORT: &str = "the table is incomplete";

impl Table {
    /// Reads and checks the header. `bytes` is the whole table.
    pub fn open(bytes: &[u8]) -> Result<Self, Error> {
        match bytes.get(..8) {
            Some(m) if m.starts_with(b"BANG") => Self::bang(bytes),
            Some(m) if m.starts_with(b"ZTAB3\0") => Self::z3(bytes),
            Some(b"ZTAB4\0\0\0") => Self::z4(bytes),
            Some(b"ZTAB5\0\0\0") => Self::z5(bytes),
            Some(_) => err("unknown compressed table format"),
            None => err(SHORT),
        }
    }

    /// `true` if `bytes` starts like a table this module knows.
    pub fn sniff(bytes: &[u8]) -> bool {
        bytes.starts_with(b"BANG")
            || [b"ZTAB3\0", b"ZTAB4\0", b"ZTAB5\0"]
                .iter()
                .any(|m| bytes.starts_with(*m))
    }

    pub fn format(&self) -> &'static str {
        match self.kind {
            Kind::Bang(_) => "BANG",
            Kind::Z3 { .. } => "ZTAB3",
            Kind::Z4 { .. } => "ZTAB4",
            Kind::Z5 { .. } => "ZTAB5",
        }
    }
    pub fn rows(&self) -> u64 {
        self.rows
    }
    /// Values per row.
    pub fn width(&self) -> usize {
        self.width
    }

    fn check(&self, bytes: &[u8], r: u64) -> Result<(), Error> {
        if bytes.len() != self.len {
            return err("not the bytes this table was opened with");
        }
        if r >= self.rows {
            return err(format!("row {r} of a table with {} rows", self.rows));
        }
        Ok(())
    }

    /// Where row `r` lies in the table, for read-ahead and page-cache hints.
    pub fn row_range(&self, bytes: &[u8], r: u64) -> Result<Range<usize>, Error> {
        self.check(bytes, r)?;
        // `r < rows` and the bodies were measured in `open`, so nothing below can overflow
        Ok(match &self.kind {
            Kind::Bang(b) => b.locate(bytes, r)?.1,
            Kind::Z3 { start, s, .. } => fixed(*start, s + 2, r),
            Kind::Z5 { start, s, .. } => fixed(*start, *s, r),
            Kind::Z4 { start, groups } => z4_find(*start, groups, r).1,
        })
    }

    /// Header of the BF16 GGUF file a `ZTAB*` table stands for; `None` for `BANG`, which has none.
    pub fn gguf_header<'a>(&self, bytes: &'a [u8]) -> Option<&'a [u8]> {
        let (head, start) = match &self.kind {
            Kind::Bang(_) => return None,
            Kind::Z3 { start, .. } => (Z3_HEAD, *start),
            Kind::Z4 { start, .. } => (Z4_HEAD, *start),
            Kind::Z5 { start, .. } => (Z5_HEAD, *start),
        };
        bytes.get(head..start)
    }

    /// Decodes row `r` into `out[..width]`.
    pub fn row(&self, bytes: &[u8], r: u64, out: &mut [f32]) -> Result<(), Error> {
        self.check(bytes, r)?;
        let Some(out) = out.get_mut(..self.width) else {
            return err("row buffer too short");
        };
        match &self.kind {
            Kind::Bang(b) => {
                let (t, at) = b.locate(bytes, r)?;
                b.decode(t, &bytes[at], out);
                return Ok(());
            }
            Kind::Z3 { start, s, t } => {
                let b = &bytes[fixed(*start, s + 2, r)];
                t.decode(&b[2..], !0, 0, out, |state, k| {
                    let v = 2 * k - if state >= 2 { k.signum() } else { 0 };
                    (v, [[0, 2], [2, 0], [1, 3], [3, 1]][state][(k & 1) as usize])
                });
                unmix(out, f16_to_f32(u16_at(b, 0)));
            }
            Kind::Z4 { start, groups } => {
                let (g, at) = z4_find(*start, groups, r);
                let b = &bytes[at];
                // the first 4 bits select the scale, the coder starts below them
                g.t.decode(b, 1 << 60, 60, out, |state, i| {
                    (2 * i + (state & 1) as i32, next4(state, i))
                });
                unmix(out, g.scale[(b[0] >> 4) as usize]);
            }
            Kind::Z5 { start, s, t } => {
                t.decode(&bytes[fixed(*start, *s, r)], !0, 0, out, |state, i| {
                    (2 * i + (state & 1) as i32, next4(state, i))
                });
            }
        }
        out.iter_mut().for_each(|v| *v = round_bf16(*v));
        Ok(())
    }

    fn z3(b: &[u8]) -> Result<Self, Error> {
        if b.len() < Z3_HEAD {
            return err(SHORT);
        }
        let (s, ghead, rows) = (u32_at(b, 8) as usize, u32_at(b, 12) as usize, u64_at(b, 16));
        if !(16..=158).contains(&s) || !ghead_ok(ghead) || !rows_ok(rows) {
            return err(BAD);
        }
        let t = Freq::<4, 31>::new(&b[24..], true)?;
        let start = body(b, Z3_HEAD, ghead, rows as u128 * (s as u128 + 2))?;
        Ok(Self {
            rows,
            width: 128,
            len: b.len(),
            kind: Kind::Z3 { start, s, t },
        })
    }

    fn z4(b: &[u8]) -> Result<Self, Error> {
        if b.len() < Z4_HEAD {
            return err(SHORT);
        }
        let (ng, ghead, rows) = (u32_at(b, 8) as usize, u32_at(b, 12) as usize, u64_at(b, 16));
        if !(1..=2).contains(&ng) || !ghead_ok(ghead) || !rows_ok(rows) {
            return err(BAD);
        }
        let (mut groups, mut n, mut size) = (Vec::new(), 0u64, 0u128);
        for i in 0..ng {
            let g = &b[24 + i * 208..24 + (i + 1) * 208];
            let (gr, s) = (u64_at(g, 0), u32_at(g, 8) as usize);
            let scale: [f32; 16] = std::array::from_fn(|k| f32_at(g, 16 + 4 * k));
            if !(16..=160).contains(&s)
                || gr == 0
                || gr > rows
                || scale.iter().any(|x| !(*x > 0.0 && *x < 1e6))
            {
                return err(BAD);
            }
            n += gr;
            size += gr as u128 * s as u128;
            groups.push(Z4Group {
                rows: gr,
                s,
                scale,
                t: Freq::<2, 32>::new(&g[80..], false)?,
            });
        }
        if n != rows {
            return err(BAD);
        }
        let start = body(b, Z4_HEAD, ghead, size)?;
        Ok(Self {
            rows,
            width: 128,
            len: b.len(),
            kind: Kind::Z4 { start, groups },
        })
    }

    fn z5(b: &[u8]) -> Result<Self, Error> {
        if b.len() < Z5_HEAD {
            return err(SHORT);
        }
        let (width, s) = (u32_at(b, 8) as usize, u32_at(b, 12) as usize);
        let (ghead, zero, rows) = (u32_at(b, 16) as usize, u32_at(b, 20), u64_at(b, 24));
        if !(16..=MAX_WIDTH).contains(&width)
            || !(8..=160).contains(&s)
            || !ghead_ok(ghead)
            || zero != 0
            || !rows_ok(rows)
        {
            return err(BAD);
        }
        let t = Freq::<2, 32>::new(&b[32..], false)?;
        let start = body(b, Z5_HEAD, ghead, rows as u128 * s as u128)?;
        Ok(Self {
            rows,
            width,
            len: b.len(),
            kind: Kind::Z5 { start, s, t },
        })
    }

    fn bang(b: &[u8]) -> Result<Self, Error> {
        if b.len() < 24 {
            return err(SHORT);
        }
        let (rows, nt) = (u64_at(b, 8), u32_at(b, 16) as usize);
        if !rows_ok(rows) || !(1..=4).contains(&nt) {
            return err(BAD);
        }
        let q = 24 + nt * 144;
        if b.len() < q + 16 + 160 * 4 {
            return err(SHORT);
        }
        let at = |v: u64| usize::try_from(v).map_err(|_| Error(BAD.into()));
        let mut tiers = Vec::with_capacity(nt);
        for t in 0..nt {
            let h = &b[24 + t * 144..24 + (t + 1) * 144];
            let mut bits = [0u8; 128];
            bits.copy_from_slice(&h[..128]);
            let (bytes, off) = (u32_at(h, 128) as usize, at(u64_at(h, 136))?);
            let need: usize = bits.iter().map(|&x| x as usize).sum();
            if bits.iter().any(|&x| x > 4) || bytes > 64 || need > bytes * 8 || off > b.len() {
                return err(BAD);
            }
            tiers.push(Tier { bits, bytes, off });
        }
        let (tier_off, rank_off) = (at(u64_at(b, q))?, at(u64_at(b, q + 8))?);
        let fits = |off: usize, n: u128| off as u128 + n <= b.len() as u128;
        if !fits(tier_off, rows.div_ceil(32) as u128 * 8)
            || !fits(rank_off, rows.div_ceil(512) as u128 * 16)
        {
            return err(SHORT);
        }
        let level = std::array::from_fn(|i| f32_at(b, q + 16 + 4 * i));
        Ok(Self {
            rows,
            width: 128,
            len: b.len(),
            kind: Kind::Bang(Box::new(Bang {
                tiers,
                tier_off,
                rank_off,
                level,
            })),
        })
    }
}

fn ghead_ok(g: usize) -> bool {
    (24..=1 << 20).contains(&g)
}
fn rows_ok(r: u64) -> bool {
    (1..=MAX_ROWS).contains(&r)
}
/// Start of the rows: after the header and the embedded GGUF header. The file must end with them.
fn body(b: &[u8], head: usize, ghead: usize, size: u128) -> Result<usize, Error> {
    let start = head + ghead;
    if start as u128 + size != b.len() as u128 {
        return err(SHORT);
    }
    if &b[head..head + 4] != b"GGUF" {
        return err(BAD);
    }
    Ok(start)
}
fn fixed(start: usize, n: usize, r: u64) -> Range<usize> {
    let a = start + r as usize * n;
    a..a + n
}
fn z4_find(start: usize, groups: &[Z4Group], r: u64) -> (&Z4Group, Range<usize>) {
    let a = &groups[0];
    match groups.get(1) {
        Some(b) if r >= a.rows => (b, fixed(start + a.rows as usize * a.s, b.s, r - a.rows)),
        _ => (a, fixed(start, a.s, r)),
    }
}
/// 256-state trellis of ZTAB4 and ZTAB5; bit 0 of the symbol selects the next state.
#[inline]
fn next4(state: usize, i: i32) -> usize {
    (state >> 1) ^ if state & 1 != 0 { 0xa6 } else { 0 } ^ if i & 1 != 0 { 0x79 } else { 0 }
}

/// Range-coder tables: symbol frequencies of `Q` contexts with `N` symbols, each summing to 2^14.
#[derive(Clone)]
struct Freq<const Q: usize, const N: usize> {
    f: [[u16; N]; Q],
    cum: [[u32; N]; Q],
    look: [[u8; 1 << 14]; Q],
}

impl<const Q: usize, const N: usize> Freq<Q, N> {
    fn new(b: &[u8], nonzero: bool) -> Result<Box<Self>, Error> {
        let mut t = Box::new(Self {
            f: [[0; N]; Q],
            cum: [[0; N]; Q],
            look: [[0; 1 << 14]; Q],
        });
        for q in 0..Q {
            let mut c = 0usize;
            for y in 0..N {
                let f = u16_at(b, 2 * (q * N + y));
                let e = c + f as usize;
                if e > 1 << 14 || (nonzero && f == 0) {
                    return err(BAD);
                }
                (t.f[q][y], t.cum[q][y]) = (f, c as u32);
                t.look[q][c..e].fill(y as u8);
                c = e;
            }
            if c != 1 << 14 {
                return err(BAD);
            }
        }
        Ok(t)
    }

    /// Decodes `out.len()` symbols. `range` is the coder's first range and `low` the number of
    /// code bits it covers (0: all 64). `step(state, symbol - N/2) -> (value, next state)`.
    #[inline]
    fn decode(
        &self,
        b: &[u8],
        mut range: u64,
        low: u32,
        out: &mut [f32],
        step: impl Fn(usize, i32) -> (i32, usize),
    ) {
        let mut src = b.iter();
        let mut next = || src.next().copied().unwrap_or(0) as u64; // zeros after the end
        let mut code = 0u64;
        for _ in 0..8 {
            code = code << 8 | next();
        }
        if low != 0 {
            code &= (1 << low) - 1;
        }
        let mut state = 0usize;
        for y in out {
            // ZTAB3 has a table per state, the others one per parity
            let q = state % Q;
            let r = range >> 14;
            let i = self.look[q][(code / r).min((1 << 14) - 1) as usize] as usize;
            code = code.wrapping_sub(r * self.cum[q][i] as u64);
            range = r * self.f[q][i] as u64;
            while range < 1 << 56 {
                code = code << 8 | next();
                range <<= 8;
            }
            let (v, s) = step(state, i as i32 - (N / 2) as i32);
            *y = v as f32;
            state = s;
        }
    }
}

/// Undoes the block transform: two orthonormal 64-point Walsh-Hadamard transforms, then the scale
/// and the fixed signs.
fn unmix(y: &mut [f32], scale: f32) {
    /// Bit `j` set: value `j` changes sign.
    const NEG: u128 = {
        const S: &[u8; 128] = b"+-++-+-+-++++++-+--+++-+++++++--+-+-+-+++++++++-++---+-+++-+-++---+-+---+++++-++-++-+--+----+-++-+-+++-+--+--++--++--+-++++-----";
        let (mut m, mut j) = (0u128, 0);
        while j < 128 {
            if S[j] == b'-' {
                m |= 1 << j;
            }
            j += 1;
        }
        m
    };
    for a in y.as_chunks_mut::<64>().0 {
        let mut h = 1;
        while h < 64 {
            for p in a.chunks_exact_mut(2 * h) {
                let (u, v) = p.split_at_mut(h);
                for (u, v) in u.iter_mut().zip(v) {
                    (*u, *v) = (*u + *v, *u - *v);
                }
            }
            h *= 2;
        }
        a.iter_mut().for_each(|v| *v *= 0.125);
    }
    for (j, v) in y.iter_mut().enumerate() {
        *v *= scale * if NEG >> j & 1 != 0 { -1.0 } else { 1.0 };
    }
}

/// `BANG`: trellis-coded rows in up to four tiers; the tier sets the bits of every dimension.
#[derive(Clone)]
struct Bang {
    tiers: Vec<Tier>,
    tier_off: usize,
    rank_off: usize,
    /// `level[32 * bits + ...]`: reconstruction levels per bit width.
    level: [f32; 160],
}

#[derive(Clone)]
struct Tier {
    bits: [u8; 128],
    /// Bytes per row, at most 64.
    bytes: usize,
    off: usize,
}

impl Bang {
    /// Tier and position of row `r < rows`: rows of a tier are stored back to back, so the
    /// position is the number of rows of the same tier before `r`.
    fn locate(&self, b: &[u8], r: u64) -> Result<(&Tier, Range<usize>), Error> {
        const LOW: u64 = 0x5555_5555_5555_5555;
        let r = r as usize;
        let word = |w: usize| u64_at(b, self.tier_off + 8 * w);
        let t = (word(r / 32) >> (r % 32 * 2) & 3) as usize;
        let Some(tier) = self.tiers.get(t) else {
            return err(format!("row {r}: bad tier"));
        };
        let same = |w: usize| {
            let x = word(w) ^ (LOW * (3 - t as u64));
            x & (x >> 1) & LOW
        };
        let mut n = u32_at(b, self.rank_off + r / 512 * 16 + 4 * t) as u64;
        for w in r / 512 * 16..r / 32 {
            n += same(w).count_ones() as u64;
        }
        n += (same(r / 32) & ((1u64 << (r % 32 * 2)) - 1)).count_ones() as u64;
        // n < 2^33 and bytes <= 64: no overflow on 64-bit; checked for the others
        let a = usize::try_from(n)
            .ok()
            .and_then(|n| n.checked_mul(tier.bytes))
            .and_then(|x| x.checked_add(tier.off));
        match a.and_then(|a| Some(a..a.checked_add(tier.bytes)?)) {
            Some(at) if at.end <= b.len() => Ok((tier, at)),
            _ => err(format!("row {r}: outside the table")),
        }
    }

    fn decode(&self, t: &Tier, src: &[u8], out: &mut [f32]) {
        /// Subset of the codebook per trellis state and branch bit.
        const SUB: [[u8; 2]; 8] = [
            [0, 2],
            [1, 3],
            [2, 0],
            [3, 1],
            [2, 0],
            [3, 1],
            [0, 2],
            [1, 3],
        ];
        let mut c = [0u8; 65];
        c[..src.len()].copy_from_slice(src);
        let (mut s, mut o) = (0usize, 0usize);
        for (y, &n) in out.iter_mut().zip(&t.bits) {
            if n == 0 {
                *y = 0.0;
                continue;
            }
            let n = n as usize;
            // `open` checked that all bits of a row fit in `bytes`
            let w = (u16_at(&c, o / 8) >> (o % 8)) as usize & ((1 << n) - 1);
            o += n;
            *y = self.level[32 * n + SUB[s][w & 1] as usize + 4 * (w >> 1)];
            s = (s << 1 & 7) | (w & 1);
        }
    }
}
