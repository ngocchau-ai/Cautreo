//! KV snapshot (tier T1): f32 K and V tensors quantised to 8 bit with one absmax scale per row
//! (a row = one head vector of `head_dim` values). Layout of K and V: [layer][kv_head][pos][dim].
//!
//! File: magic "CTKV" | version u32 | n_layers u32 | n_kv_heads u32 | head_dim u32 | n_pos u32 |
//! model sha-256 (32 bytes) | for K then V: for each row { scale f32 LE, head_dim x i8 }.
//! All integers little endian. Corrupt input returns `Err`, never panics.

pub const MAGIC: [u8; 4] = *b"CTKV";
pub const VERSION: u32 = 1;
const HEADER_LEN: usize = 4 + 4 * 5 + 32;

#[derive(Clone, Debug, PartialEq)]
pub struct KvSnapshot {
    pub n_layers: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub n_pos: u32,
    pub model_sha: [u8; 32],
    /// Dequantised (or source) values, length `n_layers * n_kv_heads * n_pos * head_dim`.
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}

fn rows(n_layers: u32, n_kv_heads: u32, n_pos: u32) -> Option<usize> {
    (n_layers as usize)
        .checked_mul(n_kv_heads as usize)?
        .checked_mul(n_pos as usize)
}

impl KvSnapshot {
    pub fn expected_len(&self) -> Option<usize> {
        rows(self.n_layers, self.n_kv_heads, self.n_pos)?.checked_mul(self.head_dim as usize)
    }

    /// Serialises with 8-bit per-row absmax quantisation.
    pub fn write(&self) -> Result<Vec<u8>, String> {
        let n = self
            .expected_len()
            .ok_or_else(|| "snapshot dimensions overflow".to_string())?;
        if self.k.len() != n || self.v.len() != n {
            return Err(format!(
                "tensor length mismatch: expected {n}, k={} v={}",
                self.k.len(),
                self.v.len()
            ));
        }
        if self.head_dim == 0 {
            return Err("head_dim must be > 0".into());
        }
        if self.k.iter().chain(&self.v).any(|x| !x.is_finite()) {
            return Err("non-finite value in KV tensor".into());
        }
        let hd = self.head_dim as usize;
        let mut out = Vec::with_capacity(HEADER_LEN + 2 * (n + 4 * (n / hd)));
        out.extend_from_slice(&MAGIC);
        for x in [
            VERSION,
            self.n_layers,
            self.n_kv_heads,
            self.head_dim,
            self.n_pos,
        ] {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out.extend_from_slice(&self.model_sha);
        for t in [&self.k, &self.v] {
            for row in t.chunks(hd) {
                let amax = row.iter().fold(0.0f32, |m, x| m.max(x.abs()));
                let scale = amax / 127.0;
                out.extend_from_slice(&scale.to_le_bytes());
                for &x in row {
                    let q = if scale > 0.0 {
                        (x / scale).round().clamp(-127.0, 127.0) as i8
                    } else {
                        0
                    };
                    out.push(q as u8);
                }
            }
        }
        Ok(out)
    }

    /// Parses and dequantises. Validates magic, version, sizes and scales.
    pub fn read(data: &[u8]) -> Result<Self, String> {
        if data.len() < HEADER_LEN {
            return Err("snapshot truncated (header)".into());
        }
        if data[..4] != MAGIC {
            return Err("bad magic".into());
        }
        let u = |i: usize| u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]);
        let version = u(4);
        if version != VERSION {
            return Err(format!("unsupported snapshot version {version}"));
        }
        let (n_layers, n_kv_heads, head_dim, n_pos) = (u(8), u(12), u(16), u(20));
        let mut model_sha = [0u8; 32];
        model_sha.copy_from_slice(&data[24..56]);
        if head_dim == 0 {
            return Err("head_dim is zero".into());
        }
        let n_rows = rows(n_layers, n_kv_heads, n_pos).ok_or("snapshot dimensions overflow")?;
        let row_bytes = 4usize
            .checked_add(head_dim as usize)
            .ok_or("snapshot dimensions overflow")?;
        let body = n_rows
            .checked_mul(row_bytes)
            .and_then(|x| x.checked_mul(2))
            .ok_or("snapshot dimensions overflow")?;
        if data.len() - HEADER_LEN != body {
            return Err(format!(
                "snapshot size mismatch: body {} bytes, expected {body}",
                data.len() - HEADER_LEN
            ));
        }
        let hd = head_dim as usize;
        let n = n_rows * hd;
        let mut tensors: [Vec<f32>; 2] = [Vec::with_capacity(n), Vec::with_capacity(n)];
        let mut off = HEADER_LEN;
        for t in &mut tensors {
            for _ in 0..n_rows {
                let scale =
                    f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
                if !scale.is_finite() || scale < 0.0 {
                    return Err("invalid row scale".into());
                }
                off += 4;
                t.extend(
                    data[off..off + hd]
                        .iter()
                        .map(|&b| f32::from(b as i8) * scale),
                );
                off += hd;
            }
        }
        let [k, v] = tensors;
        Ok(Self {
            n_layers,
            n_kv_heads,
            head_dim,
            n_pos,
            model_sha,
            k,
            v,
        })
    }

    /// Resume: parse and require it to belong to this model and shape.
    pub fn resume(
        data: &[u8],
        model_sha: &[u8; 32],
        n_layers: u32,
        n_kv_heads: u32,
        head_dim: u32,
    ) -> Result<Self, String> {
        let s = Self::read(data)?;
        if &s.model_sha != model_sha {
            return Err("snapshot was written for a different model".into());
        }
        if (s.n_layers, s.n_kv_heads, s.head_dim) != (n_layers, n_kv_heads, head_dim) {
            return Err("snapshot shape does not match the model".into());
        }
        Ok(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn f(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
        }
        fn u(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    fn synth(seed: u64, l: u32, h: u32, p: u32, d: u32) -> KvSnapshot {
        let mut r = Rng(seed);
        let n = (l * h * p * d) as usize;
        KvSnapshot {
            n_layers: l,
            n_kv_heads: h,
            head_dim: d,
            n_pos: p,
            model_sha: [7; 32],
            k: (0..n).map(|_| r.f() * 3.0).collect(),
            v: (0..n).map(|_| r.f() * 0.01).collect(),
        }
    }

    #[test]
    fn roundtrip_error_bound() {
        let s = synth(1, 2, 3, 5, 16);
        let bytes = s.write().unwrap();
        // 8 bit + one f32 scale per 16 values
        assert_eq!(bytes.len(), HEADER_LEN + 2 * 2 * 3 * 5 * (4 + 16));
        let r = KvSnapshot::read(&bytes).unwrap();
        assert_eq!(r.model_sha, s.model_sha);
        assert_eq!(
            (r.n_layers, r.n_kv_heads, r.head_dim, r.n_pos),
            (2, 3, 16, 5)
        );
        for (a, b) in [(&s.k, &r.k), (&s.v, &r.v)] {
            for (ra, rb) in a.chunks(16).zip(b.chunks(16)) {
                let amax = ra.iter().fold(0.0f32, |m, x| m.max(x.abs()));
                let bound = amax / 127.0 / 2.0 * 1.0001 + 1e-12;
                for (x, y) in ra.iter().zip(rb) {
                    assert!((x - y).abs() <= bound, "{x} vs {y} bound {bound}");
                }
            }
        }
    }

    #[test]
    fn zero_rows_and_requantise_is_stable() {
        let mut s = synth(2, 1, 1, 4, 8);
        s.k[..8].fill(0.0);
        let r1 = KvSnapshot::read(&s.write().unwrap()).unwrap();
        assert!(r1.k[..8].iter().all(|&x| x == 0.0));
        let r2 = KvSnapshot::read(&r1.write().unwrap()).unwrap();
        for (a, b) in r1.k.iter().zip(&r2.k) {
            assert!((a - b).abs() <= a.abs() * 1e-5 + 1e-7);
        }
    }

    #[test]
    fn resume_checks_model_and_shape() {
        let s = synth(3, 2, 2, 3, 4);
        let bytes = s.write().unwrap();
        assert!(KvSnapshot::resume(&bytes, &[7; 32], 2, 2, 4).is_ok());
        assert!(KvSnapshot::resume(&bytes, &[8; 32], 2, 2, 4).is_err());
        assert!(KvSnapshot::resume(&bytes, &[7; 32], 3, 2, 4).is_err());
    }

    #[test]
    fn write_rejects_bad_input() {
        let mut s = synth(4, 1, 1, 2, 4);
        s.k[0] = f32::NAN;
        assert!(s.write().is_err());
        let mut s = synth(4, 1, 1, 2, 4);
        s.v.pop();
        assert!(s.write().is_err());
    }

    #[test]
    fn corrupt_input_is_err_not_panic() {
        let bytes = synth(5, 2, 2, 3, 8).write().unwrap();
        // every truncation
        for cut in 0..bytes.len() {
            assert!(KvSnapshot::read(&bytes[..cut]).is_err(), "cut {cut}");
        }
        // trailing garbage
        let mut t = bytes.clone();
        t.push(0);
        assert!(KvSnapshot::read(&t).is_err());
        // bad magic / version
        let mut b = bytes.clone();
        b[0] = b'X';
        assert!(KvSnapshot::read(&b).is_err());
        let mut b = bytes.clone();
        b[4] = 9;
        assert!(KvSnapshot::read(&b).is_err());
        // huge dimensions must not allocate or overflow
        let mut b = bytes.clone();
        b[8..24].fill(0xff);
        assert!(KvSnapshot::read(&b).is_err());
        // NaN / negative scale
        let mut b = bytes.clone();
        b[HEADER_LEN..HEADER_LEN + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(KvSnapshot::read(&b).is_err());
        let mut b = bytes.clone();
        b[HEADER_LEN..HEADER_LEN + 4].copy_from_slice(&(-1.0f32).to_le_bytes());
        assert!(KvSnapshot::read(&b).is_err());
        // random byte flips never panic
        let mut r = Rng(99);
        for _ in 0..2000 {
            let mut b = bytes.clone();
            for _ in 0..1 + (r.u() % 4) {
                let i = (r.u() % b.len() as u64) as usize;
                b[i] = r.u() as u8;
            }
            let _ = KvSnapshot::read(&b);
        }
    }
}
