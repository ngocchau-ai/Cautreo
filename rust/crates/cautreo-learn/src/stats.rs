//! W10-2: additive sufficient statistics for ridge regression (X^T X, X^T Y, n).
//! Inputs are f32, accumulation is f64. Statistics merge by summation, so traces processed
//! separately (or by different users) combine without revisiting the data.

use crate::LearnError;

const MAGIC: &[u8; 8] = b"CTLSTAT1";

#[derive(Clone, Debug, PartialEq)]
pub struct Stats {
    d: usize,
    m: usize,
    n: u64,
    /// d x d, row-major, full (symmetric).
    xtx: Vec<f64>,
    /// d x m, row-major.
    xty: Vec<f64>,
}

impl Stats {
    pub fn new(d: usize, m: usize) -> Self {
        Stats {
            d,
            m,
            n: 0,
            xtx: vec![0.0; d * d],
            xty: vec![0.0; d * m],
        }
    }

    pub fn d(&self) -> usize {
        self.d
    }
    pub fn m(&self) -> usize {
        self.m
    }
    pub fn n(&self) -> u64 {
        self.n
    }
    pub fn xtx(&self) -> &[f64] {
        &self.xtx
    }
    pub fn xty(&self) -> &[f64] {
        &self.xty
    }

    /// Adds `x.len() / d` samples. `x` is n x d row-major, `y` is n x m row-major.
    pub fn add_batch(&mut self, x: &[f32], y: &[f32]) -> Result<(), LearnError> {
        let (d, m) = (self.d, self.m);
        if d == 0 || !x.len().is_multiple_of(d) {
            return Err(LearnError::Shape(format!(
                "x len {} not multiple of d={d}",
                x.len()
            )));
        }
        let n = x.len() / d;
        if y.len() != n * m {
            return Err(LearnError::Shape(format!(
                "y len {} != n*m = {}",
                y.len(),
                n * m
            )));
        }
        for (xr, yr) in x.chunks_exact(d).zip(y.chunks_exact(m.max(1))) {
            for (i, &xi) in xr.iter().enumerate() {
                let xi = f64::from(xi);
                let row = &mut self.xtx[i * d..(i + 1) * d];
                for (acc, &xj) in row.iter_mut().zip(xr) {
                    *acc += xi * f64::from(xj);
                }
                let trow = &mut self.xty[i * m..(i + 1) * m];
                for (acc, &yj) in trow.iter_mut().zip(yr) {
                    *acc += xi * f64::from(yj);
                }
            }
        }
        self.n += n as u64;
        Ok(())
    }

    /// Adds another accumulator (summation). Dimensions must match.
    pub fn merge(&mut self, other: &Stats) -> Result<(), LearnError> {
        if self.d != other.d || self.m != other.m {
            return Err(LearnError::Shape(format!(
                "merge ({},{}) with ({},{})",
                self.d, self.m, other.d, other.m
            )));
        }
        for (a, b) in self.xtx.iter_mut().zip(&other.xtx) {
            *a += b;
        }
        for (a, b) in self.xty.iter_mut().zip(&other.xty) {
            *a += b;
        }
        self.n += other.n;
        Ok(())
    }

    /// Binary form, little-endian: magic, d, m, n (u64), xtx (f64), xty (f64).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(32 + 8 * (self.xtx.len() + self.xty.len()));
        v.extend_from_slice(MAGIC);
        v.extend_from_slice(&(self.d as u64).to_le_bytes());
        v.extend_from_slice(&(self.m as u64).to_le_bytes());
        v.extend_from_slice(&self.n.to_le_bytes());
        for x in self.xtx.iter().chain(&self.xty) {
            v.extend_from_slice(&x.to_le_bytes());
        }
        v
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, LearnError> {
        if b.len() < 32 || &b[..8] != MAGIC {
            return Err(LearnError::Format("bad magic or short header".into()));
        }
        let rd = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().expect("8 bytes"));
        let (d, m, n) = (rd(8), rd(16), rd(24));
        let cells = d
            .checked_mul(d)
            .and_then(|a| d.checked_mul(m).and_then(|c| a.checked_add(c)))
            .and_then(|c| c.checked_mul(8))
            .ok_or_else(|| LearnError::Format("dims overflow".into()))?;
        if (b.len() as u64) != 32 + cells {
            return Err(LearnError::Format(format!(
                "length {} != expected {}",
                b.len(),
                32 + cells
            )));
        }
        let (d, m) = (d as usize, m as usize);
        let mut vals = b[32..]
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c));
        let xtx: Vec<f64> = vals.by_ref().take(d * d).collect();
        let xty: Vec<f64> = vals.collect();
        Ok(Stats { d, m, n, xtx, xty })
    }

    pub fn save(&self, path: &std::path::Path) -> std::io::Result<()> {
        std::fs::write(path, self.to_bytes())
    }

    pub fn load(path: &std::path::Path) -> Result<Self, LearnError> {
        let b = std::fs::read(path).map_err(|e| LearnError::Format(e.to_string()))?;
        Self::from_bytes(&b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn data(n: usize, d: usize, m: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
        let mut r = Rng::new(seed);
        let x = (0..n * d).map(|_| r.gauss() as f32).collect();
        let y = (0..n * m).map(|_| r.gauss() as f32).collect();
        (x, y)
    }

    fn close(a: &Stats, b: &Stats) {
        assert_eq!(a.n, b.n);
        for (p, q) in a.xtx.iter().chain(&a.xty).zip(b.xtx.iter().chain(&b.xty)) {
            let tol = 1e-9 * p.abs().max(q.abs()).max(1.0);
            assert!((p - q).abs() <= tol, "{p} vs {q}");
        }
    }

    #[test]
    fn merge_of_halves_equals_whole_and_is_order_independent() {
        let (d, m, n) = (6, 3, 200);
        let (x, y) = data(n, d, m, 7);
        let mut whole = Stats::new(d, m);
        whole.add_batch(&x, &y).unwrap();

        let h = 90;
        let (mut a, mut b) = (Stats::new(d, m), Stats::new(d, m));
        a.add_batch(&x[..h * d], &y[..h * m]).unwrap();
        b.add_batch(&x[h * d..], &y[h * m..]).unwrap();

        let mut ab = a.clone();
        ab.merge(&b).unwrap();
        let mut ba = b.clone();
        ba.merge(&a).unwrap();
        close(&ab, &whole);
        close(&ba, &whole);
        close(&ab, &ba);
    }

    #[test]
    fn xtx_is_symmetric_and_matches_manual_value() {
        let mut s = Stats::new(2, 1);
        s.add_batch(&[1.0, 2.0, 3.0, 4.0], &[5.0, 6.0]).unwrap();
        assert_eq!(s.xtx(), &[10.0, 14.0, 14.0, 20.0]);
        assert_eq!(s.xty(), &[23.0, 34.0]);
        assert_eq!(s.n(), 2);
    }

    #[test]
    fn binary_round_trip_is_bit_exact() {
        let (x, y) = data(50, 4, 2, 3);
        let mut s = Stats::new(4, 2);
        s.add_batch(&x, &y).unwrap();
        let back = Stats::from_bytes(&s.to_bytes()).unwrap();
        assert_eq!(s, back);
        let p = std::env::temp_dir().join("cautreo_learn_stats_test.bin");
        s.save(&p).unwrap();
        assert_eq!(Stats::load(&p).unwrap(), s);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn rejects_bad_input() {
        let s = Stats::new(3, 2);
        let mut bytes = s.to_bytes();
        assert!(Stats::from_bytes(&bytes[..10]).is_err());
        bytes[0] = b'X';
        assert!(Stats::from_bytes(&bytes).is_err());
        let mut good = s.to_bytes();
        good.pop();
        assert!(Stats::from_bytes(&good).is_err());
        let mut a = Stats::new(3, 2);
        assert!(a.merge(&Stats::new(3, 1)).is_err());
        assert!(a.add_batch(&[1.0; 4], &[1.0; 2]).is_err());
        assert!(a.add_batch(&[1.0; 3], &[1.0; 3]).is_err());
    }
}
