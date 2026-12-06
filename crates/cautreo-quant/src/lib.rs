//! Mixed-precision quantisation: per-group sensitivity -> bit allocation with an average
//! target (3.5 bpw). Owner: WS4. Contract: `allocate_bits` is pure and deterministic.

mod mixed;
mod pack;
pub mod tool;

pub use mixed::{pack_mixed, MixedPack, Segment, TensorIn};
pub use pack::{pack_row, pack_row_minmax};

/// Greedy allocation: start every group at `lo` bits, then upgrade the most sensitive
/// groups one bit at a time while the size-weighted average stays <= `target_avg`.
pub fn allocate_bits(
    sensitivity: &[f64],
    sizes: &[usize],
    lo: u8,
    hi: u8,
    target_avg: f64,
) -> Vec<u8> {
    assert_eq!(sensitivity.len(), sizes.len());
    let total: usize = sizes.iter().sum();
    let mut bits = vec![lo; sizes.len()];
    let mut budget = (target_avg - lo as f64) * total as f64;
    let mut order: Vec<usize> = (0..sizes.len()).collect();
    order.sort_by(|a, b| sensitivity[*b].total_cmp(&sensitivity[*a]).then(a.cmp(b)));
    for _ in lo..hi {
        for &g in &order {
            if bits[g] < hi && budget >= sizes[g] as f64 {
                bits[g] += 1;
                budget -= sizes[g] as f64;
            }
        }
    }
    bits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hits_target_and_favours_sensitive() {
        let s = [5.0, 1.0, 3.0, 0.5];
        let n = [100, 100, 100, 100];
        let b = allocate_bits(&s, &n, 2, 4, 3.5);
        let avg = b
            .iter()
            .zip(&n)
            .map(|(b, n)| *b as f64 * *n as f64)
            .sum::<f64>()
            / 400.0;
        assert!((3.25..=3.5).contains(&avg), "{avg}");
        assert!(b[0] >= b[2] && b[2] >= b[1] && b[1] >= b[3]);
    }
}
