//! `BEN`: stacked expert matrices of the 12x builds, multiplied straight from the file bytes.
//!
//! # Layout
//! One tensor holds one projection (gate, up or down) of every expert of a layer. A 64-byte
//! header `{magic, mask of the d in use, entries per expert, 0}` is followed by one `u32` per
//! entry: bits 29..31 `d` (0: the block was dropped, its weights are zero), bits 22..28 half the
//! number of segments (0: 256), bits 0..21 the position in units of 32 bytes.
//!
//! Weights come in tiles of 32 rows x 256 columns: 32 half-precision row scales, then 4-bit codes,
//! two segments per byte, 32 rows per 32 bytes. A code picks one of 16 codebook vectors of `d`
//! weights, so a tile has `256 / d` segments and `4 / d` bits per weight.
//! * gate and up (`cols` a multiple of 256, not 512): an entry covers 32 rows, all columns;
//! * down (`cols == 512`): an entry covers 256 columns, all rows, and may stop early (the
//!   columns after its last segment are zero).
//!
//! # Product
//! For each input block a table of the 16 partial sums per segment is built once (16-bit fixed
//! point), then every tile that reads the block only looks up and adds bytes. The integer sums are
//! exact and the float steps are fixed (fused multiply-add), so every [`Cpu`] gives the same bits.
//!
//! # Use
//! [`Experts::parse`] checks the header and every entry once. An engine then either calls
//! [`route`] for a whole batch of tokens, or [`Lut`], [`Experts::mul_wide`] and
//! [`Experts::mul_down`] with a scheduler of its own.
use crate::num::u32_at;
use crate::{codebook, err, Error};
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};

mod kernel;
pub use kernel::Cpu;

/// `"TBEN"`, little-endian.
pub const MAGIC: u32 = 0x4e45_4254;
/// GGUF type ids of BEN tensors: `200 + s`, `s` = average bytes per 512 weights, for size only.
pub const GGUF_TYPES: std::ops::RangeInclusive<u32> = 208..=499;
/// Rows per tile.
pub const TILE_ROWS: usize = 32;
/// Columns per tile.
pub const TILE_COLS: usize = 256;

/// Segments of a full tile, by `d`.
const SEGS: [usize; 7] = [0, 256, 128, 86, 64, 52, 44];

const fn tile_bytes(segs: usize) -> usize {
    64 + segs * 16
}
const fn lut_bytes(segs: usize) -> usize {
    64 + segs * 32
}

/// One checked index entry. `d == 0`: dropped.
#[derive(Clone, Copy, Debug, Default)]
struct Entry {
    off: usize,
    d: u8,
    segs: u16,
}

/// Parsed index of one stacked expert tensor. Holds no reference to the tensor bytes.
#[derive(Clone, Debug)]
pub struct Experts {
    n: usize,
    rows: usize,
    cols: usize,
    per: usize,
    len: usize,
    entries: Vec<Entry>,
}

impl Experts {
    /// Reads and checks the index of a tensor of `n` experts of `rows x cols` weights.
    pub fn parse(bytes: &[u8], n: usize, rows: usize, cols: usize) -> Result<Self, Error> {
        if bytes.len() < 64 {
            return err("BEN tensor is too small");
        }
        if u32_at(bytes, 0) != MAGIC {
            return err("not a BEN tensor");
        }
        if n == 0
            || rows == 0
            || cols == 0
            || !rows.is_multiple_of(TILE_ROWS)
            || !cols.is_multiple_of(TILE_COLS)
        {
            return err(format!("BEN tensor of shape [{n}, {rows}, {cols}]"));
        }
        let (mask, per) = (u32_at(bytes, 4), u32_at(bytes, 8) as usize);
        if mask & !0x7e != 0 || u32_at(bytes, 12) != 0 {
            return err("BEN header: unknown variant");
        }
        let down = cols == 2 * TILE_COLS;
        let (groups, blocks) = (rows / TILE_ROWS, cols / TILE_COLS);
        let want = if down { 2 } else { groups };
        if per != want {
            return err(format!(
                "BEN index has {per} entries per expert, want {want}"
            ));
        }
        let head = n
            .checked_mul(per)
            .and_then(|x| x.checked_mul(4))
            .and_then(|x| x.checked_add(64));
        let Some(head) = head.filter(|h| *h <= bytes.len()) else {
            return err("BEN index is cut short");
        };
        let mut entries = Vec::with_capacity(n * per);
        for i in 0..n * per {
            let m = u32_at(bytes, 64 + 4 * i);
            let d = (m >> 29) as usize;
            if d == 0 {
                entries.push(Entry::default());
                continue;
            }
            let bad = |w: &str| {
                err(format!(
                    "BEN index, expert {}, entry {}: {w}",
                    i / per,
                    i % per
                ))
            };
            if d > 6 || mask >> d & 1 == 0 {
                return bad("codebook not declared");
            }
            let segs = match (m >> 22 & 127) as usize {
                0 if down => 256,
                h if down => 2 * h,
                _ => SEGS[d],
            };
            // more segments than cover the 256 columns would read past the tables
            if segs > SEGS[d] {
                return bad("too many segments");
            }
            let off = (m & 0x3f_ffff) as usize * 32;
            let size = if down { groups } else { blocks }.checked_mul(tile_bytes(segs));
            if off < head
                || size
                    .and_then(|s| s.checked_add(off))
                    .is_none_or(|e| e > bytes.len())
            {
                return bad("outside the tensor");
            }
            entries.push(Entry {
                off,
                d: d as u8,
                segs: segs as u16,
            });
        }
        Ok(Self {
            n,
            rows,
            cols,
            per,
            len: bytes.len(),
            entries,
        })
    }

    pub fn n_experts(&self) -> usize {
        self.n
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn cols(&self) -> usize {
        self.cols
    }
    /// Down-projection layout (entries split the columns, not the rows).
    pub fn is_down(&self) -> bool {
        self.cols == 2 * TILE_COLS
    }
    fn of(&self, e: usize) -> &[Entry] {
        &self.entries[e * self.per..(e + 1) * self.per]
    }
    fn size(&self, x: &Entry) -> usize {
        let tiles = if self.is_down() {
            self.rows / TILE_ROWS
        } else {
            self.cols / TILE_COLS
        };
        if x.d == 0 {
            0
        } else {
            tiles * tile_bytes(x.segs as usize)
        }
    }

    /// Smallest byte range that holds expert `e`, for read-ahead and page-cache hints.
    /// `None`: every weight of the expert is zero.
    pub fn byte_range(&self, e: usize) -> Option<Range<usize>> {
        let live = || self.of(e).iter().filter(|x| x.d != 0);
        Some(live().map(|x| x.off).min()?..live().map(|x| x.off + self.size(x)).max()?)
    }
    /// Bytes the products with expert `e` read.
    pub fn stored_bytes(&self, e: usize) -> usize {
        self.of(e).iter().map(|x| self.size(x)).sum()
    }
    /// Bit `d` set: expert `e` uses the codebook of dimension `d`.
    pub fn codebooks(&self, e: usize) -> u32 {
        self.of(e).iter().fold(0, |m, x| m | 1 << x.d) & !1
    }
    /// Row group `g` (32 rows) of gate or up expert `e` is all zero, and so is its output.
    pub fn is_zero(&self, e: usize, g: usize) -> bool {
        !self.is_down() && self.of(e)[g].d == 0
    }

    fn check(&self, bytes: &[u8], down: bool) {
        assert_eq!(
            bytes.len(),
            self.len,
            "not the bytes this index was parsed from"
        );
        assert_eq!(
            self.is_down(),
            down,
            "gate/up and down use different products"
        );
    }

    /// `y = W[e][32 g .., ..] x` for one row group `g` of a gate or up expert; `lut` holds `x`.
    /// Panics if `lut` was built without a codebook the expert uses.
    pub fn mul_wide(
        &self,
        cpu: Cpu,
        bytes: &[u8],
        e: usize,
        g: usize,
        lut: &Lut,
        y: &mut [f32; TILE_ROWS],
    ) {
        self.check(bytes, false);
        let x = self.of(e)[g];
        y.fill(0.0);
        if x.d == 0 {
            return;
        }
        let (d, segs) = (x.d as usize, x.segs as usize);
        assert!(
            lut.mask >> d & 1 != 0 && lut.blocks * TILE_COLS == self.cols,
            "table does not fit the expert"
        );
        let (tb, lb) = (tile_bytes(segs), lut_bytes(segs));
        let w = &bytes[x.off..x.off + lut.blocks * tb];
        for (w, l) in w
            .chunks_exact(tb)
            .zip(lut.bytes()[lut.off[d]..].chunks_exact(lb))
        {
            kernel::tile(cpu, w, segs, l, y);
        }
    }

    /// Builds the tables of one down product: `x` is the expert's activation, `t` is reused.
    pub fn down_tables(&self, cpu: Cpu, e: usize, x: &[f32], t: &mut DownLut) {
        assert!(
            self.is_down() && x.len() == self.cols,
            "down expects {} inputs",
            self.cols
        );
        t.buf.resize(2 * DownLut::BLOCK, Line([0; 64]));
        t.e = e;
        for (z, en) in self.of(e).iter().enumerate() {
            if en.d != 0 {
                let l = &mut as_bytes_mut(&mut t.buf[z * DownLut::BLOCK..])
                    [..lut_bytes(en.segs as usize)];
                kernel::table(
                    cpu,
                    x[z * TILE_COLS..][..TILE_COLS]
                        .try_into()
                        .expect("256 columns"),
                    en.d as usize,
                    en.segs as usize,
                    l,
                );
            }
        }
    }

    /// `y = W[e][32 g0 .., ..] x` for `y.len() / 32` row groups from `g0`, with the tables of `x`.
    pub fn mul_down(&self, cpu: Cpu, bytes: &[u8], g0: usize, t: &DownLut, y: &mut [f32]) {
        self.check(bytes, true);
        assert!(
            y.len().is_multiple_of(TILE_ROWS) && g0 * TILE_ROWS + y.len() <= self.rows,
            "row groups out of range"
        );
        y.fill(0.0);
        for (z, en) in self.of(t.e).iter().enumerate() {
            if en.d == 0 {
                continue;
            }
            let (segs, tb) = (en.segs as usize, tile_bytes(en.segs as usize));
            let l = &as_bytes(&t.buf[z * DownLut::BLOCK..])[..lut_bytes(segs)];
            let w = &bytes[en.off + g0 * tb..][..y.len() / TILE_ROWS * tb];
            for (w, y) in w.chunks_exact(tb).zip(y.as_chunks_mut::<TILE_ROWS>().0) {
                kernel::tile(cpu, w, segs, l, y);
            }
        }
    }

    /// Unpacks expert `e` to `rows x cols` floats (row-major): codebook value times row scale.
    /// For converters, checks and engines without a BEN product; it is not how products run.
    pub fn unpack(&self, bytes: &[u8], e: usize, out: &mut [f32]) {
        assert_eq!(
            bytes.len(),
            self.len,
            "not the bytes this index was parsed from"
        );
        assert_eq!(out.len(), self.rows * self.cols, "output size");
        out.fill(0.0);
        let (groups, blocks, down) = (self.rows / TILE_ROWS, self.cols / TILE_COLS, self.is_down());
        for g in 0..groups {
            for z in 0..blocks {
                let x = self.of(e)[if down { z } else { g }];
                if x.d == 0 {
                    continue;
                }
                let (d, segs) = (x.d as usize, x.segs as usize);
                let w = &bytes[x.off + if down { g } else { z } * tile_bytes(segs)..]
                    [..tile_bytes(segs)];
                let cb = codebook(d);
                for r in 0..TILE_ROWS {
                    let scale = crate::f16_to_f32(crate::num::u16_at(w, 2 * r));
                    let row =
                        &mut out[(g * TILE_ROWS + r) * self.cols + z * TILE_COLS..][..TILE_COLS];
                    for (i, v) in row.iter_mut().enumerate().take(segs * d) {
                        let s = i / d;
                        let c = w[64 + s / 2 * 32 + r] >> (4 * (s % 2)) & 15;
                        *v = cb[16 * (i % d) + c as usize] * scale;
                    }
                }
            }
        }
    }
}

/// One cache line, so that tables start on one.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([u8; 64]);

fn as_bytes(l: &[Line]) -> &[u8] {
    // SAFETY: `Line` is 64 plain bytes without padding.
    unsafe { std::slice::from_raw_parts(l.as_ptr().cast(), l.len() * 64) }
}
fn as_bytes_mut(l: &mut [Line]) -> &mut [u8] {
    // SAFETY: as above, borrowed exclusively.
    unsafe { std::slice::from_raw_parts_mut(l.as_mut_ptr().cast(), l.len() * 64) }
}

/// Tables of one input vector for gate and up experts, one set per codebook dimension.
#[derive(Clone, Default)]
pub struct Lut {
    mask: u32,
    blocks: usize,
    off: [usize; 7],
    buf: Vec<Line>,
}

impl Lut {
    /// Tables of `x` for the codebooks in `mask` (see [`Experts::codebooks`]); reuses the buffer.
    pub fn build(&mut self, cpu: Cpu, x: &[f32], mask: u32) {
        assert!(
            x.len().is_multiple_of(TILE_COLS) && mask & !0x7e == 0,
            "bad table request"
        );
        (self.mask, self.blocks) = (mask, x.len() / TILE_COLS);
        let mut n = 0;
        for d in 1..=6 {
            self.off[d] = n;
            n += if mask >> d & 1 != 0 {
                self.blocks * lut_bytes(SEGS[d])
            } else {
                0
            };
        }
        self.buf.resize(n / 64, Line([0; 64]));
        for d in (1..=6).filter(|d| mask >> d & 1 != 0) {
            let lb = lut_bytes(SEGS[d]);
            let t = &mut as_bytes_mut(&mut self.buf)[self.off[d]..][..self.blocks * lb];
            for (x, l) in x
                .as_chunks::<TILE_COLS>()
                .0
                .iter()
                .zip(t.chunks_exact_mut(lb))
            {
                kernel::table(cpu, x, d, SEGS[d], l);
            }
        }
    }
    fn bytes(&self) -> &[u8] {
        as_bytes(&self.buf)
    }
}

/// Tables of one activation vector for its down expert.
#[derive(Clone, Default)]
pub struct DownLut {
    e: usize,
    buf: Vec<Line>,
}
impl DownLut {
    /// Lines of one block of 256 columns at `d == 1`.
    const BLOCK: usize = lut_bytes(256) / 64;
}

/// One projection: its index and the bytes of the whole tensor.
#[derive(Clone, Copy)]
pub struct Mat<'a> {
    pub index: &'a Experts,
    pub bytes: &'a [u8],
}

/// What the engine lends to [`route`].
#[derive(Clone, Copy)]
pub struct Exec<'a> {
    pub cpu: Cpu,
    pub threads: usize,
    /// `run(n, f)`: calls `f(0)`, ..., `f(n - 1)`, in any order, on any threads, and returns when
    /// all are done.
    #[allow(clippy::type_complexity)]
    pub run: &'a (dyn Fn(usize, &(dyn Fn(usize) + Sync)) + Sync + 'a),
    /// Activation: `gate = act(gate) * up`, in place. Must map `gate == 0` to 0.
    pub act: &'a (dyn Fn(&mut [f32], &[f32]) + Sync + 'a),
}

/// A buffer whose disjoint parts are written by different jobs.
struct Shared<T>(*mut T, usize);
// SAFETY: only handed out through `part`, whose callers keep the parts disjoint.
unsafe impl<T: Send> Sync for Shared<T> {}
impl<T> Shared<T> {
    fn new(v: &mut [T]) -> Self {
        Self(v.as_mut_ptr(), v.len())
    }
    /// # Safety
    /// No other live reference to `[at, at + n)`.
    #[allow(clippy::mut_from_ref)]
    unsafe fn part(&self, at: usize, n: usize) -> &mut [T] {
        assert!(at.checked_add(n).is_some_and(|e| e <= self.1));
        // SAFETY: in bounds (checked), exclusive (promised by the caller).
        unsafe { std::slice::from_raw_parts_mut(self.0.add(at), n) }
    }
}

/// Runs `n` jobs on up to `threads` workers that take the next job when free.
fn steal(ex: &Exec<'_>, n: usize, job: impl Fn(usize) + Sync) {
    let next = AtomicUsize::new(0);
    (ex.run)(ex.threads.min(n).max(1), &|_| loop {
        let j = next.fetch_add(1, Ordering::Relaxed);
        if j >= n {
            break;
        }
        job(j);
    });
}

/// Expert outputs for a batch: `out[slot] = down[e] (act(gate[e] h[t]) * (up[e] h[t]))` for every
/// `(t, e) = picks[slot]`, without the routing weight. `h` holds the tokens (`d` floats each),
/// `out` has `d` floats per slot. Same bits for any thread count and any batch.
pub fn route(
    ex: &Exec<'_>,
    gate: Mat<'_>,
    up: Mat<'_>,
    down: Mat<'_>,
    picks: &[(usize, usize)],
    h: &[f32],
    out: &mut [f32],
) -> Result<(), Error> {
    let (gi, ui, di) = (gate.index, up.index, down.index);
    let (d, f) = (gi.cols, gi.rows);
    if (ui.rows, ui.cols, di.rows, di.cols) != (f, d, d, f) || gi.is_down() || !di.is_down() {
        return err("BEN experts: gate, up and down do not fit together");
    }
    if [&gate, &up, &down]
        .iter()
        .any(|m| m.bytes.len() != m.index.len)
    {
        return err("BEN experts: not the bytes the index was parsed from");
    }
    let nt = h.len() / d;
    let ne = gi.n.min(ui.n).min(di.n);
    if h.len() != nt * d
        || out.len() != picks.len() * d
        || picks.iter().any(|&(t, e)| t >= nt || e >= ne)
    {
        return err("BEN experts: sizes");
    }
    // NaN and infinity have no fixed-point table; refuse them instead of returning other numbers
    if h.iter().any(|v| !v.is_finite()) {
        return err("BEN experts: the input is not finite");
    }
    if picks.is_empty() {
        return Ok(());
    }

    // 1. gate and up of all experts of a token read the same input: one table set per token
    let mut mask = vec![0u32; nt];
    for &(t, e) in picks {
        mask[t] |= gi.codebooks(e) | ui.codebooks(e);
    }
    let mut luts = vec![Lut::default(); nt];
    let l = Shared::new(&mut luts);
    // SAFETY: job t owns table t.
    steal(ex, nt, |t| {
        let lut = &mut unsafe { l.part(t, 1) }[0];
        lut.build(ex.cpu, &h[t * d..][..d], mask[t]);
    });

    // slots that share an expert run back to back, so its bytes are read from memory once
    let mut order: Vec<usize> = (0..picks.len()).collect();
    order.sort_by_key(|&s| (picks[s].1, s));

    // 2. gate, up and the activation, a few row groups per job
    const STEP: usize = 4;
    let (groups, jobs) = (f / TILE_ROWS, (f / TILE_ROWS).div_ceil(STEP));
    let runs: Vec<&[usize]> = order.chunk_by(|a, b| picks[*a].1 == picks[*b].1).collect();
    let mut act = vec![0f32; picks.len() * f];
    let a = Shared::new(&mut act);
    steal(ex, runs.len() * jobs, |j| {
        let slots = runs[j / jobs];
        for g in (j % jobs * STEP..groups).take(STEP) {
            let e = picks[slots[0]].1;
            // act(0) * u and act(g) * 0 are both zero: nothing to compute
            if gi.is_zero(e, g) || ui.is_zero(e, g) {
                continue;
            }
            for &s in slots {
                let mut u = [0f32; TILE_ROWS];
                // SAFETY: group g of slot s belongs to this job only.
                let y: &mut [f32; TILE_ROWS] = unsafe { a.part(s * f + g * TILE_ROWS, TILE_ROWS) }
                    .try_into()
                    .expect("32 rows");
                gi.mul_wide(ex.cpu, gate.bytes, e, g, &luts[picks[s].0], y);
                ui.mul_wide(ex.cpu, up.bytes, e, g, &luts[picks[s].0], &mut u);
                (ex.act)(y, &u);
            }
        }
    });

    // 3. down: tables per slot, then row groups
    let mut dl = vec![DownLut::default(); picks.len()];
    let t = Shared::new(&mut dl);
    // SAFETY: job s owns table s.
    steal(ex, picks.len(), |s| {
        di.down_tables(
            ex.cpu,
            picks[s].1,
            &act[s * f..][..f],
            &mut unsafe { t.part(s, 1) }[0],
        )
    });
    const DSTEP: usize = 16;
    let (groups, jobs) = (d / TILE_ROWS, (d / TILE_ROWS).div_ceil(DSTEP));
    let o = Shared::new(out);
    steal(ex, runs.len() * jobs, |j| {
        let g = j % jobs * DSTEP;
        let n = DSTEP.min(groups - g) * TILE_ROWS;
        for &s in runs[j / jobs] {
            // SAFETY: these rows of slot s belong to this job only.
            di.mul_down(ex.cpu, down.bytes, g, &dl[s], unsafe {
                o.part(s * d + g * TILE_ROWS, n)
            });
        }
    });
    Ok(())
}
