//! Property-test harness: compares any `Backend` against `Scalar` on random shapes and dtypes.
//!
//! Error measure (robust to near-zero outputs): for matvec output `a` (candidate), `b` (scalar
//! reference, f64 accumulation) and the row magnitude `m = sum_i |w_i * x_i|`:
//!     |a - b| <= tol * (|b| + m)
//! `m` is the natural scale of floating-point accumulation error, so a row whose terms cancel to
//! ~0 is judged against its terms, not against ~0. Tolerances: floats (F32/F16/BF16) 1e-5,
//! quantised (Q8_0/QG) 1e-4. Element-wise ops use |a - b| <= 1e-5 * |b| + 1e-30.
use crate::scalar::Scalar;
use crate::{dequant_row, Backend};
use cautreo_tensor::{f32_to_f16, DType, WeightView};

/// Deterministic xorshift64* PRNG (no external deps).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform in [0, 1).
    pub fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    /// Uniform in [lo, hi).
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }
    /// Uniform integer in [lo, hi] inclusive.
    pub fn int(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next_u64() % (hi - lo + 1) as u64) as usize
    }
}

/// All dtypes under test.
pub fn all_dtypes() -> Vec<DType> {
    let mut v = vec![DType::F32, DType::F16, DType::BF16, DType::Q8_0];
    v.extend([
        DType::Q4_0,
        DType::Q5_0,
        DType::Q1_0,
        DType::Q2K,
        DType::IQ1S,
        DType::IQ1M,
        DType::IQ2XXS,
        DType::IQ2XS,
        DType::IQ3S,
        DType::IQ4NL,
        DType::IQ4XS,
        DType::Q4K,
        DType::Q5K,
        DType::Q6K,
    ]);
    for bits in [2u8, 3, 4] {
        for group in [32u8, 64, 128] {
            v.push(DType::QG { bits, group });
        }
    }
    v
}

pub fn is_float(d: DType) -> bool {
    matches!(d, DType::F32 | DType::F16 | DType::BF16)
}

/// Random weight bytes for `rows x cols` of `dtype`.
pub fn random_weights(rng: &mut Rng, dtype: DType, rows: usize, cols: usize) -> Vec<u8> {
    let nblk = dtype.bytes_for(cols).expect("cols block aligned") * rows / dtype.block_bytes();
    let mut out = Vec::with_capacity(nblk * dtype.block_bytes());
    match dtype {
        DType::EX2 | DType::EX3A | DType::EX3B | DType::EX3C | DType::ET3 | DType::EG8 | DType::EG9 | DType::ED4 | DType::ED5 => unreachable!("built by expk::repack only"),
        DType::I8 | DType::Ben(_) => unreachable!("not a weight matrix"),
        DType::F32 | DType::F16 | DType::BF16 => {
            for _ in 0..rows * cols {
                let v = rng.range(-1.0, 1.0);
                match dtype {
                    DType::F32 => out.extend_from_slice(&v.to_le_bytes()),
                    DType::F16 => out.extend_from_slice(&f32_to_f16(v).to_le_bytes()),
                    _ => out.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes()),
                }
            }
        }
        DType::Q8_0 => {
            for _ in 0..nblk {
                out.extend_from_slice(&f32_to_f16(rng.range(0.001, 0.05)).to_le_bytes());
                out.extend((0..32).map(|_| rng.next_u64() as u8));
            }
        }
        DType::QG { bits, group } => {
            let code_bytes = group as usize * bits as usize / 8;
            for _ in 0..nblk {
                let s = rng.range(0.005, 0.2);
                // half the blocks use a mid-range zero point so terms cancel (stress test)
                let z = if rng.unit() < 0.5 {
                    -s * ((1u32 << bits) as f32 - 1.0) / 2.0 + rng.range(-0.01, 0.01)
                } else {
                    rng.range(-1.0, 1.0)
                };
                out.extend_from_slice(&f32_to_f16(s).to_le_bytes());
                out.extend_from_slice(&f32_to_f16(z).to_le_bytes());
                out.extend((0..code_bytes).map(|_| rng.next_u64() as u8));
            }
        }
        DType::IQ1M => {
            // f16 d packed in the scale nibbles: set a small positive exponent in the u16 words
            for _ in 0..nblk {
                let start = out.len();
                out.extend((0..dtype.block_bytes()).map(|_| rng.next_u64() as u8));
                let blk = &mut out[start..];
                for i in 0..4 {
                    blk[48 + 2 * i..50 + 2 * i].copy_from_slice(&0x3400u16.to_le_bytes());
                }
            }
        }
        DType::IQ4NL | DType::IQ4XS => {
            for _ in 0..nblk {
                let start = out.len();
                out.extend((0..dtype.block_bytes()).map(|_| rng.next_u64() as u8));
                let d = f32_to_f16(rng.range(0.0005, 0.005)).to_le_bytes();
                let blk = &mut out[start..];
                blk[0..2].copy_from_slice(&d);
            }
        }
        DType::Q4_0 | DType::Q5_0 | DType::Q1_0 | DType::IQ1S | DType::IQ2XXS | DType::IQ2XS | DType::IQ3S | DType::Q2K => {
            // random codes; a small valid f16 scale (Q2_K: d and dmin at the block end)
            for _ in 0..nblk {
                let start = out.len();
                out.extend((0..dtype.block_bytes()).map(|_| rng.next_u64() as u8));
                let d = f32_to_f16(rng.range(0.0005, 0.005)).to_le_bytes();
                let blk = &mut out[start..];
                if dtype == DType::Q2K {
                    blk[80..82].copy_from_slice(&d);
                    blk[82..84].copy_from_slice(&f32_to_f16(rng.range(0.0, 0.005)).to_le_bytes());
                } else {
                    blk[0..2].copy_from_slice(&d);
                }
            }
        }
        DType::Q4K | DType::Q5K | DType::Q6K => {
            for _ in 0..nblk {
                let start = out.len();
                out.extend((0..dtype.block_bytes()).map(|_| rng.next_u64() as u8));
                let d = f32_to_f16(rng.range(0.0005, 0.005)).to_le_bytes();
                let blk = &mut out[start..];
                if dtype != DType::Q6K {
                    blk[0..2].copy_from_slice(&d);
                    blk[2..4].copy_from_slice(&f32_to_f16(rng.range(0.0, 0.005)).to_le_bytes());
                } else {
                    blk[208..210].copy_from_slice(&d);
                }
            }
        }
    }
    out
}

fn tol(d: DType) -> f32 {
    if is_float(d) {
        1e-5
    } else {
        1e-4
    }
}

/// Compare `backend.matvec` to `Scalar` on `cases` random shapes per dtype.
pub fn check_matvec(backend: &dyn Backend, seed: u64, cases: usize) -> Result<(), String> {
    check_matvec_dtypes(backend, &all_dtypes(), seed, cases)
}

/// Same as [`check_matvec`] restricted to the given dtypes.
pub fn check_matvec_dtypes(
    backend: &dyn Backend,
    dtypes: &[DType],
    seed: u64,
    cases: usize,
) -> Result<(), String> {
    let mut rng = Rng::new(seed);
    for &dtype in dtypes {
        for case in 0..cases {
            let rows = rng.int(1, 9);
            let cols = if is_float(dtype) {
                // arbitrary lengths exercise SIMD tails
                rng.int(1, 300)
            } else {
                dtype.block_elems() * rng.int(1, 12)
            };
            let bytes = random_weights(&mut rng, dtype, rows, cols);
            let w = WeightView::new(dtype, rows, cols, &bytes).map_err(|e| e.to_string())?;
            let x: Vec<f32> = (0..cols).map(|_| rng.range(-1.0, 1.0)).collect();
            let mut want = vec![0f32; rows];
            let mut got = vec![0f32; rows];
            Scalar.matvec(&w, &x, &mut want);
            backend.matvec(&w, &x, &mut got);
            let mut deq = vec![0f32; cols];
            for r in 0..rows {
                dequant_row(dtype, w.row(r), &mut deq);
                let mag: f32 = deq.iter().zip(&x).map(|(a, b)| (a * b).abs()).sum();
                let err = (got[r] - want[r]).abs();
                let lim = tol(dtype) * (want[r].abs() + mag);
                if err.is_nan() || err > lim {
                    return Err(format!(
                        "{} matvec {dtype:?} case {case} rows={rows} cols={cols} row {r}: \
                         got {} want {} err {err:e} > {lim:e}",
                        backend.name(),
                        got[r],
                        want[r]
                    ));
                }
            }
        }
    }
    Ok(())
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() <= 1e-5 * b.abs() + 1e-30
}

/// Compare rmsnorm / softmax / silu_mul / rope to `Scalar` on random lengths.
pub fn check_elementwise(backend: &dyn Backend, seed: u64, cases: usize) -> Result<(), String> {
    let mut rng = Rng::new(seed);
    for case in 0..cases {
        let n = rng.int(1, 300);
        let x: Vec<f32> = (0..n).map(|_| rng.range(-4.0, 4.0)).collect();
        let g: Vec<f32> = (0..n).map(|_| rng.range(0.5, 1.5)).collect();
        let mut want = vec![0f32; n];
        let mut got = vec![0f32; n];

        Scalar.rmsnorm(&x, &g, 1e-5, &mut want);
        backend.rmsnorm(&x, &g, 1e-5, &mut got);
        cmp("rmsnorm", backend, case, &got, &want)?;

        // wide range softmax inputs include very negative logits after max subtraction
        let big: Vec<f32> = x.iter().map(|v| v * 12.0).collect();
        let (mut a, mut b) = (big.clone(), big.clone());
        Scalar.softmax(&mut a);
        backend.softmax(&mut b);
        cmp("softmax", backend, case, &b, &a)?;

        let up: Vec<f32> = (0..n).map(|_| rng.range(-2.0, 2.0)).collect();
        let gate: Vec<f32> = x.iter().map(|v| v * 4.0).collect();
        let (mut a, mut b) = (gate.clone(), gate.clone());
        Scalar.silu_mul(&mut a, &up);
        backend.silu_mul(&mut b, &up);
        cmp("silu_mul", backend, case, &b, &a)?;

        let d = 2 * rng.int(1, 64);
        let h: Vec<f32> = (0..d).map(|_| rng.range(-2.0, 2.0)).collect();
        let pos = rng.int(0, 5000);
        let (mut a, mut b) = (h.clone(), h.clone());
        Scalar.rope(&mut a, pos, 10000.0);
        backend.rope(&mut b, pos, 10000.0);
        for i in 0..d {
            if (a[i] - b[i]).abs() > 1e-5 * (1.0 + a[i].abs()) {
                return Err(format!("{} rope case {case} d={d} i={i}", backend.name()));
            }
        }
    }
    Ok(())
}

fn cmp(op: &str, be: &dyn Backend, case: usize, got: &[f32], want: &[f32]) -> Result<(), String> {
    for i in 0..got.len() {
        if !close(got[i], want[i]) {
            return Err(format!(
                "{} {op} case {case} n={} i={i}: got {} want {}",
                be.name(),
                got.len(),
                got[i],
                want[i]
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_matches_itself() {
        check_matvec(&Scalar, 1, 20).unwrap();
        check_elementwise(&Scalar, 2, 50).unwrap();
    }

    /// Harness sanity: a backend that is slightly wrong must be rejected.
    struct Skewed;
    impl Backend for Skewed {
        fn name(&self) -> &'static str {
            "skewed"
        }
        fn matvec(&self, w: &WeightView<'_>, x: &[f32], y: &mut [f32]) {
            Scalar.matvec(w, x, y);
            for v in y.iter_mut() {
                *v = *v * 1.001 + 1e-3;
            }
        }
        fn rmsnorm(&self, x: &[f32], g: &[f32], e: f32, o: &mut [f32]) {
            Scalar.rmsnorm(x, g, e, o);
            o[0] *= 1.001;
        }
        fn softmax(&self, x: &mut [f32]) {
            Scalar.softmax(x);
        }
        fn silu_mul(&self, g: &mut [f32], u: &[f32]) {
            Scalar.silu_mul(g, u);
        }
        fn rope(&self, h: &mut [f32], p: usize, t: f32) {
            Scalar.rope(h, p, t);
        }
    }

    #[test]
    fn harness_rejects_wrong_backend() {
        assert!(check_matvec(&Skewed, 3, 5).is_err());
        assert!(check_elementwise(&Skewed, 4, 5).is_err());
    }

    #[test]
    fn rng_is_deterministic_and_ranged() {
        let (mut a, mut b) = (Rng::new(9), Rng::new(9));
        for _ in 0..100 {
            let v = a.range(-1.0, 1.0);
            assert_eq!(v, b.range(-1.0, 1.0));
            assert!((-1.0..1.0).contains(&v));
            assert!((3..=7).contains(&a.int(3, 7)));
            b.int(3, 7);
        }
    }

    /// Micro benchmark: `cargo test -p cautreo-kernels --release -- --ignored --nocapture bench`.
    /// Prints weight-read GB/s for a 4096x4096 matvec (not a published result).
    #[test]
    #[ignore]
    fn bench_matvec_gbps() {
        use std::time::Instant;
        let mut backends: Vec<Box<dyn crate::Backend>> = vec![crate::detect()];
        #[cfg(target_arch = "x86_64")]
        if backends[0].name() != "avx2" {
            backends
                .extend(crate::avx2::Avx2::new().map(|b| Box::new(b) as Box<dyn crate::Backend>));
        }
        for be in backends {
            let mut rng = Rng::new(77);
            let (rows, cols) = (4096usize, 4096usize);
            let x: Vec<f32> = (0..cols).map(|_| rng.range(-1.0, 1.0)).collect();
            let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
            for dtype in [
                DType::F16,
                DType::Q8_0,
                DType::QG { bits: 4, group: 32 },
                DType::QG { bits: 3, group: 32 },
                DType::QG { bits: 2, group: 32 },
            ] {
                let bytes = random_weights(&mut rng, dtype, rows, cols);
                let w = WeightView::new(dtype, rows, cols, &bytes).unwrap();
                let mut y = vec![0f32; rows];
                for (label, t) in [("1 thread", 1usize), ("all threads", threads)] {
                    crate::parallel::matvec_parallel(be.as_ref(), &w, &x, &mut y, t);
                    // best of 15 windows of 10 calls: the box may be shared, means are noisy
                    let mut best = f64::MAX;
                    for _ in 0..15 {
                        let start = Instant::now();
                        for _ in 0..10 {
                            crate::parallel::matvec_parallel(be.as_ref(), &w, &x, &mut y, t);
                        }
                        best = best.min(start.elapsed().as_secs_f64() / 10.0);
                    }
                    let gbps = bytes.len() as f64 / best / 1e9;
                    println!(
                        "[MEASURED local, not a published result] {} {dtype:?} 4096x4096 {label}({t}): \
                         {gbps:.1} GB/s ({:.2} ms/matvec, best of 15x10)",
                        be.name(),
                        best * 1e3
                    );
                }
            }
        }
    }

    #[test]
    fn detected_backend_matches_scalar() {
        let be = crate::detect();
        check_matvec(be.as_ref(), 11, 30).unwrap();
        check_elementwise(be.as_ref(), 12, 60).unwrap();
    }
}
