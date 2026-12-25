//! z3 codec (ZTAB3): a compressed table of 128-wide rows.
//!
//! Port of the `Tab`/`Head`/`ZTable` codec used by the Qwen4 PLE table (`per_layer_token_embd`):
//! every row is `2 + S` bytes — an f16 scale followed by 128 arithmetic-coded symbols (a 4-state
//! Markov chain, `f[4][31]` frequencies over `k = i - 15` values, range coder with a 14-bit
//! lookup table), then two 64-point FWHTs and a per-channel sign/scale (`sc * ZMAP_S_IN[j]`).
//!
//! File layout (little-endian): 8-byte magic `ZTAB3\0\0\0`, `S: u32`, `ghead: u32`,
//! `rows: u64`, `f: [4][31] u16` (248 bytes), `ghead` bytes of the GGUF header the table stands
//! for, then `rows * (S + 2)` bytes of coded rows. Rows are read with `pread` (no mmap of the
//! whole ~7.68 GB file).

use std::fs::File;
use std::io;
use std::path::Path;

/// Per-channel output gain after the two FWHT64s (`ZMAP_S_IN[128]` in the C header).
#[rustfmt::skip]
pub const ZMAP_S_IN: [f32; 128] = [
     1.0, -1.0,  1.0,  1.0, -1.0,  1.0, -1.0,  1.0, -1.0,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0, -1.0,
     1.0, -1.0, -1.0,  1.0,  1.0,  1.0, -1.0,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0, -1.0, -1.0,
     1.0, -1.0,  1.0, -1.0,  1.0, -1.0,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0, -1.0,
     1.0,  1.0, -1.0, -1.0, -1.0,  1.0, -1.0,  1.0,  1.0,  1.0, -1.0,  1.0, -1.0,  1.0,  1.0, -1.0,
    -1.0, -1.0,  1.0, -1.0,  1.0, -1.0, -1.0, -1.0,  1.0,  1.0,  1.0,  1.0,  1.0, -1.0,  1.0,  1.0,
    -1.0,  1.0,  1.0, -1.0,  1.0, -1.0, -1.0,  1.0, -1.0, -1.0, -1.0, -1.0,  1.0, -1.0,  1.0,  1.0,
    -1.0,  1.0, -1.0,  1.0,  1.0,  1.0, -1.0,  1.0, -1.0, -1.0,  1.0, -1.0, -1.0,  1.0,  1.0, -1.0,
    -1.0,  1.0,  1.0, -1.0, -1.0,  1.0, -1.0,  1.0,  1.0,  1.0,  1.0, -1.0, -1.0, -1.0, -1.0, -1.0,
];

const NEXT: [[usize; 2]; 4] = [[0, 2], [2, 0], [1, 3], [3, 1]];
pub const Z3_MAGIC: &[u8; 8] = b"ZTAB3\0\0\0";
pub const Z3_ROW_WIDTH: usize = 128;
/// Size of the fixed header before the GGUF header bytes (`Head`).
pub const HEADER_LEN: u64 = 8 + 4 + 4 + 8 + 248;

/// IEEE half -> f32, bit-identical to `zmap_fp16_to_fp32` (subnormals, inf/NaN included).
#[inline]
pub fn fp16_to_fp32(h: u16) -> f32 {
    let s = ((h & 0x8000) as u32) << 16;
    let mut e = ((h >> 10) & 0x1f) as u32;
    let mut m = (h & 0x03ff) as u32;
    let f = if e == 0 {
        if m == 0 {
            s
        } else {
            e = 1;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e = e.wrapping_sub(1);
            }
            m &= 0x03ff;
            s | ((e + 112) << 23) | (m << 13)
        }
    } else if e == 31 {
        s | 0x7f80_0000 | (m << 13)
    } else {
        s | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(f)
}

/// In-place 64-point FWHT with the 1/8 normalisation, as `zmap_fwht64_inplace`.
#[inline]
pub fn fwht64(a: &mut [f32]) {
    debug_assert!(a.len() >= 64);
    let a = &mut a[..64];
    let mut h = 1;
    while h < 64 {
        let mut i = 0;
        while i < 64 {
            for j in i..i + h {
                let (u, v) = (a[j], a[j + h]);
                a[j] = u + v;
                a[j + h] = u - v;
            }
            i += h << 1;
        }
        h <<= 1;
    }
    for x in a.iter_mut() {
        *x *= 0.125;
    }
}

/// Decoder state: header frequencies and the 4 x 16384 range-coder lookup table.
pub struct Z3Table {
    file: File,
    s: u32,
    ghead: u32,
    rows: u64,
    f: [[u16; 31]; 4],
    cum: [[u32; 32]; 4],
    look: Vec<u8>,
    data_start: u64,
    file_len: u64,
}

#[cfg(windows)]
fn read_at(file: &File, buf: &mut [u8], off: u64) -> io::Result<usize> {
    use std::os::windows::fs::FileExt;
    file.seek_read(buf, off)
}

#[cfg(unix)]
fn read_at(file: &File, buf: &mut [u8], off: u64) -> io::Result<usize> {
    use std::os::unix::fs::FileExt;
    file.read_at(buf, off)
}

impl Z3Table {
    /// Opens a `.z3` (ZTAB3) file and validates its header.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let file_len = file.metadata().map_err(|e| format!("{}: {e}", path.display()))?.len();
        if file_len < 8 + 4 + 4 + 8 + 248 {
            return Err(format!("{}: not a z3 table file ({} bytes)", path.display(), file_len));
        }
        let mut head = [0u8; 8 + 4 + 4 + 8 + 248];
        let mut got = 0usize;
        while got < head.len() {
            let n = read_at(&file, &mut head[got..], got as u64).map_err(|e| format!("{}: {e}", path.display()))?;
            if n == 0 {
                return Err(format!("{}: short read on header", path.display()));
            }
            got += n;
        }
        if &head[0..8] != Z3_MAGIC {
            return Err(format!("{}: not a Z3 table file (bad magic)", path.display()));
        }
        let u32_at = |o: usize| u32::from_le_bytes([head[o], head[o + 1], head[o + 2], head[o + 3]]);
        let s = u32_at(8);
        let ghead = u32_at(12);
        let rows = u64::from_le_bytes([head[16], head[17], head[18], head[19], head[20], head[21], head[22], head[23]]);
        if !(16..=158).contains(&s) || !(24..=1 << 20).contains(&ghead) || rows == 0 || rows > 1u64 << 40 {
            return Err(format!("{}: damaged z3 table header (S={s} ghead={ghead} rows={rows})", path.display()));
        }
        let mut f = [[0u16; 31]; 4];
        for (st, row) in f.iter_mut().enumerate() {
            let mut sum = 0u32;
            for (y, v) in row.iter_mut().enumerate() {
                let o = 24 + (st * 31 + y) * 2;
                *v = u16::from_le_bytes([head[o], head[o + 1]]);
                if *v == 0 {
                    return Err(format!("{}: damaged z3 table header (zero frequency)", path.display()));
                }
                sum += *v as u32;
            }
            if sum != 16384 {
                return Err(format!("{}: damaged z3 table header (state {st} sums to {sum})", path.display()));
            }
        }
        let data_start = (8 + 4 + 4 + 8 + 248) as u64 + ghead as u64;
        let want = data_start + rows * (s as u64 + 2);
        if file_len != want {
            return Err(format!(
                "{}: the z3 table file is incomplete ({} bytes, want {want})",
                path.display(),
                file_len
            ));
        }
        let mut gh = [0u8; 4];
        read_at(&file, &mut gh, (8 + 4 + 4 + 8 + 248) as u64).map_err(|e| format!("{}: {e}", path.display()))?;
        if &gh != b"GGUF" {
            return Err(format!("{}: damaged z3 table header (no GGUF header)", path.display()));
        }
        let mut t = Self {
            file,
            s,
            ghead,
            rows,
            f,
            cum: [[0; 32]; 4],
            look: vec![0u8; 4 * 16384],
            data_start,
            file_len,
        };
        t.init()?;
        Ok(t)
    }

    /// Builds `cum` and `look` exactly like `Tab::init`.
    fn init(&mut self) -> Result<(), String> {
        for st in 0..4 {
            let mut c: u32 = 0;
            for y in 0..31 {
                self.cum[st][y] = c;
                let n = self.f[st][y] as u32;
                for _ in 0..n {
                    if c >= 16384 {
                        return Err("z3: bad table (frequency sum exceeds 16384)".into());
                    }
                    self.look[st * 16384 + c as usize] = y as u8;
                    c += 1;
                }
            }
            self.cum[st][31] = c;
            if c != 16384 {
                return Err("z3: bad table (frequency sum is not 16384)".into());
            }
        }
        Ok(())
    }

    pub fn s(&self) -> u32 {
        self.s
    }
    pub fn ghead(&self) -> u32 {
        self.ghead
    }
    pub fn rows(&self) -> u64 {
        self.rows
    }
    pub fn file_len(&self) -> u64 {
        self.file_len
    }
    /// Bytes per coded row (`2 + S`).
    pub fn row_bytes(&self) -> usize {
        self.s as usize + 2
    }
    /// Reads the `ghead` bytes of GGUF header the table stands for into `out`; returns the
    /// number of bytes read.
    pub fn read_ghead(&self, out: &mut [u8]) -> usize {
        let n = (self.ghead as usize).min(out.len());
        let mut got = 0usize;
        while got < n {
            match read_at(&self.file, &mut out[got..n], HEADER_LEN + got as u64) {
                Ok(0) | Err(_) => break,
                Ok(k) => got += k,
            }
        }
        got
    }

    fn read_row_bytes(&self, r: u64, buf: &mut [u8]) -> io::Result<()> {
        let off = self.data_start + r * (self.s as u64 + 2);
        let mut got = 0usize;
        while got < buf.len() {
            let n = read_at(&self.file, &mut buf[got..], off + got as u64)?;
            if n == 0 {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "z3 row read past end of file"));
            }
            got += n;
        }
        Ok(())
    }

    /// Decodes row `r` into 128 floats (same arithmetic as `Tab::decode`).
    pub fn decode_row(&self, r: u64, out: &mut [f32]) -> Result<(), String> {
        if r >= self.rows {
            return Err(format!("z3: row {r} out of range ({} rows)", self.rows));
        }
        if out.len() < Z3_ROW_WIDTH {
            return Err(format!("z3: output has {} floats, need {Z3_ROW_WIDTH}", out.len()));
        }
        let s = self.s as usize;
        let mut b = [0u8; 160];
        let b = &mut b[..s + 2];
        self.read_row_bytes(r, b).map_err(|e| format!("z3 row {r}: {e}"))?;
        self.decode_bytes(b, out);
        Ok(())
    }

    /// Decodes `n` consecutive rows `r0..r0+n` into `out` (`n * 128` floats) with one contiguous
    /// read (used by the fingerprint checker and the comparison bench).
    pub fn decode_rows(&self, r0: u64, n: usize, out: &mut [f32]) -> Result<(), String> {
        if r0 + n as u64 > self.rows {
            return Err(format!("z3: rows {r0}..{} out of range ({} rows)", r0 + n as u64, self.rows));
        }
        if out.len() < n * Z3_ROW_WIDTH {
            return Err(format!("z3: output has {} floats, need {}", out.len(), n * Z3_ROW_WIDTH));
        }
        let rb = self.s as usize + 2;
        let mut raw = vec![0u8; n * rb];
        let off = self.data_start + r0 * rb as u64;
        let mut got = 0usize;
        while got < raw.len() {
            let k = read_at(&self.file, &mut raw[got..], off + got as u64)
                .map_err(|e| format!("z3 rows {r0}..{}: {e}", r0 + n as u64))?;
            if k == 0 {
                return Err(format!("z3 rows {r0}..{}: unexpected end of file", r0 + n as u64));
            }
            got += k;
        }
        for i in 0..n {
            self.decode_bytes(&raw[i * rb..(i + 1) * rb], &mut out[i * Z3_ROW_WIDTH..(i + 1) * Z3_ROW_WIDTH]);
        }
        Ok(())
    }

    /// Decodes one coded row (`2 + S` bytes) into 128 floats.
    pub fn decode_bytes(&self, b: &[u8], out: &mut [f32]) {
        assert!(b.len() >= self.s as usize + 2 && out.len() >= Z3_ROW_WIDTH);
        let s = self.s as usize;
        let sc = fp16_to_fp32(u16::from_le_bytes([b[0], b[1]]));
        let q = &b[2..2 + s];
        let (mut range, mut code) = (u64::MAX, 0u64);
        let (mut st, mut pos) = (0usize, 0usize);
        let mut nx = || -> u64 {
            let v = if pos < s { q[pos] as u64 } else { 0 };
            pos += 1;
            v
        };
        for _ in 0..8 {
            code = (code << 8) | nx();
        }
        for p in 0..Z3_ROW_WIDTH {
            let r = range >> 14;
            let v = (code / r).min(16383) as usize;
            let i = self.look[st * 16384 + v] as usize;
            code = code.wrapping_sub(r.wrapping_mul(self.cum[st][i] as u64));
            range = r.wrapping_mul(self.f[st][i] as u64);
            while range < (1u64 << 56) {
                code = (code << 8) | nx();
                range <<= 8;
            }
            let k = i as i32 - 15;
            let corr = if st >= 2 {
                (if k > 0 { 1 } else { 0 }) - (if k < 0 { 1 } else { 0 })
            } else {
                0
            };
            out[p] = (2 * k - corr) as f32;
            st = NEXT[st][(k & 1) as usize];
        }
        fwht64(&mut out[..64]);
        fwht64(&mut out[64..128]);
        for (j, y) in out[..Z3_ROW_WIDTH].iter_mut().enumerate() {
            *y *= sc * ZMAP_S_IN[j];
        }
    }

    /// Decodes row `r` into BF16 (round-to-nearest-even), as `ZTable::read` does.
    pub fn decode_row_bf16(&self, r: u64, out: &mut [u16]) -> Result<(), String> {
        let mut y = [0f32; Z3_ROW_WIDTH];
        self.decode_row(r, &mut y)?;
        for (j, v) in y.iter().enumerate() {
            let mut u = v.to_bits();
            u += 0x7fff + ((u >> 16) & 1);
            out[j] = (u >> 16) as u16;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn real_z3() -> Option<String> {
        std::env::var("CAUTREO_PLE_Z3").ok().or_else(|| {
            let p = "D:/91sLab_tiny/release_z3/Qwen4-35B-A3B-engram.z3";
            if Path::new(p).exists() {
                Some(p.to_string())
            } else {
                None
            }
        })
    }

    #[test]
    fn fp16_matches_ieee() {
        for h in [0u16, 1, 0x03ff, 0x0400, 0x3c00, 0xbc00, 0x7bff, 0x7c00, 0xfc00, 0x0001] {
            let want = half_bits(h);
            assert_eq!(fp16_to_fp32(h).to_bits(), want.to_bits(), "h={h:#06x}");
        }
    }

    fn half_bits(h: u16) -> f32 {
        // exhaustive-free reference: expand through the same rules but written independently
        let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
        let e = (h >> 10) & 0x1f;
        let m = h & 0x3ff;
        match e {
            0 => sign * m as f32 * 2f32.powi(-24),
            31 => {
                if m == 0 {
                    sign * f32::INFINITY
                } else {
                    f32::NAN
                }
            }
            _ => sign * (1.0 + m as f32 / 1024.0) * 2f32.powi(e as i32 - 15),
        }
    }

    #[test]
    fn fwht64_roundtrip() {
        let mut a = [0f32; 64];
        for (i, v) in a.iter_mut().enumerate() {
            *v = (i as f32 * 0.37).sin();
        }
        let orig = a;
        fwht64(&mut a);
        fwht64(&mut a); // (H/8)^2 = I: the normalised transform is its own inverse
        for i in 0..64 {
            assert!((a[i] - orig[i]).abs() < 1e-4, "i={i} {} vs {}", a[i], orig[i]);
        }
    }

    #[test]
    fn real_table_header_and_rows_decode() {
        let Some(p) = real_z3() else {
            eprintln!("no z3 table on this machine, skipping");
            return;
        };
        let t = Z3Table::open(&p).expect("open z3");
        assert_eq!(t.rows(), 160_003_584);
        assert_eq!(t.s(), 46);
        assert_eq!(t.ghead(), 192);
        let mut y = [0f32; Z3_ROW_WIDTH];
        let mut finite = 0usize;
        for &r in &[0u64, 1, 777, 12345, 1_000_000, 80_000_000, 160_003_583] {
            t.decode_row(r, &mut y).expect("decode");
            assert!(y.iter().all(|v| v.is_finite()), "row {r} not finite");
            let rms = (y.iter().map(|v| (*v) * (*v)).sum::<f32>() / 128.0).sqrt();
            assert!(rms > 0.0, "row {r} zero");
            finite += 1;
        }
        assert_eq!(finite, 7);
    }
}
