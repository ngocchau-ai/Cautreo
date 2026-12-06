//! Row-parallel matvec on `std::thread::scope` (no dependencies).
//!
//! Rows are split into contiguous chunks and each chunk is computed by the backend's own
//! single-threaded `matvec` on a sub-view. Each output row depends only on its own weight row
//! and `x`, so the result is bit-identical to the single-thread call for any thread count.
use crate::Backend;
use cautreo_tensor::WeightView;

/// Below this many rows per thread the spawn cost outweighs the work; fewer threads are used.
const MIN_ROWS_PER_THREAD: usize = 1;

/// `y = W x` using up to `threads` OS threads (`0` or `1` runs on the caller thread).
pub fn matvec_parallel(
    backend: &dyn Backend,
    w: &WeightView<'_>,
    x: &[f32],
    y: &mut [f32],
    threads: usize,
) {
    assert_eq!(x.len(), w.cols);
    assert_eq!(y.len(), w.rows);
    let t = threads.max(1).min(w.rows / MIN_ROWS_PER_THREAD).max(1);
    if t == 1 {
        backend.matvec(w, x, y);
        return;
    }
    let rb = w.row_bytes();
    let chunk_rows = w.rows.div_ceil(t);
    std::thread::scope(|s| {
        for (ci, yc) in y.chunks_mut(chunk_rows).enumerate() {
            let r0 = ci * chunk_rows;
            let sub = WeightView {
                dtype: w.dtype,
                rows: yc.len(),
                cols: w.cols,
                bytes: &w.bytes[r0 * rb..(r0 + yc.len()) * rb],
            };
            s.spawn(move || backend.matvec(&sub, x, yc));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::Scalar;
    use crate::testkit::{all_dtypes, is_float, random_weights, Rng};

    fn identical_for(backend: &dyn Backend, seed: u64) {
        let mut rng = Rng::new(seed);
        for dtype in all_dtypes() {
            for rows in [1usize, 2, 3, 7, 16, 33, 100] {
                let cols = if is_float(dtype) {
                    rng.int(1, 150)
                } else {
                    dtype.block_elems() * rng.int(1, 4)
                };
                let bytes = random_weights(&mut rng, dtype, rows, cols);
                let w = WeightView::new(dtype, rows, cols, &bytes).unwrap();
                let x: Vec<f32> = (0..cols).map(|_| rng.range(-1.0, 1.0)).collect();
                let mut single = vec![0f32; rows];
                backend.matvec(&w, &x, &mut single);
                for threads in [0usize, 1, 2, 3, 4, 8, 64] {
                    let mut par = vec![f32::NAN; rows];
                    matvec_parallel(backend, &w, &x, &mut par, threads);
                    let same = single
                        .iter()
                        .zip(&par)
                        .all(|(a, b)| a.to_bits() == b.to_bits());
                    assert!(
                        same,
                        "{} {dtype:?} rows={rows} threads={threads} differs",
                        backend.name()
                    );
                }
            }
        }
    }

    #[test]
    fn parallel_is_bit_identical_scalar() {
        identical_for(&Scalar, 31);
    }

    #[test]
    fn parallel_is_bit_identical_detected() {
        let be = crate::detect();
        identical_for(be.as_ref(), 32);
    }

    #[test]
    fn empty_rows_ok() {
        let w = WeightView::new(cautreo_tensor::DType::F32, 0, 4, &[]).unwrap();
        matvec_parallel(&Scalar, &w, &[0.0; 4], &mut [], 4);
    }
}
