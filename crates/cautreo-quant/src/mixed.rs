//! Mixed-bit pack writer (W4-3).
//!
//! Allocation unit: a *row block* of `block_rows` consecutive rows of one tensor (the last
//! block of a tensor may be shorter). Why not per tensor-group: a loader hands the matvec a
//! `WeightView`, which has exactly one `DType` per view, so bits can only vary between views;
//! a row block is a self-contained view whose output rows simply concatenate. Per-tensor
//! allocation is the special case `block_rows >= rows`. Per-column groups are not an option
//! because a dot product would then mix bit widths inside one row.
//!
//! `allocate_bits` counts payload bits only, but every `group` weights also carry 32 bits of
//! f16 scale+zero. We therefore ask it for `target_bpw - 32/group`, so the TRUE bpw (reported
//! by `MixedPack::bpw`, scale/zero included) stays at or under `target_bpw`.

use crate::{allocate_bits, pack_row};
use std::io::Write;

/// One tensor to quantise. `sensitivity` has one entry per row block.
pub struct TensorIn {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
    pub sensitivity: Vec<f64>,
}

/// One packed row block: rows `row_start..row_start+rows` of tensor `name`, stored at
/// `data[offset..offset+len]` as QG{bits, group}.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    pub name: String,
    pub row_start: usize,
    pub rows: usize,
    pub cols: usize,
    pub bits: u8,
    pub group: usize,
    pub offset: usize,
    pub len: usize,
}

/// Result of `pack_mixed`: concatenated segment bytes plus the index.
#[derive(Debug)]
pub struct MixedPack {
    pub segments: Vec<Segment>,
    pub data: Vec<u8>,
    pub total_weights: usize,
}

impl MixedPack {
    /// TRUE bits per weight: all bytes written (codes + scale + zero) * 8 / weights.
    pub fn bpw(&self) -> f64 {
        self.data.len() as f64 * 8.0 / self.total_weights as f64
    }

    /// Write the raw segment bytes (the index is `self.segments`).
    pub fn write_to<W: Write>(&self, w: &mut W) -> std::io::Result<()> {
        w.write_all(&self.data)
    }
}

/// Quantise `tensors` to QG with per-row-block bits in `lo..=hi`, true bpw <= `target_bpw`.
/// Panics on inconsistent shapes/sensitivity lengths or an unreachable target.
pub fn pack_mixed(
    tensors: &[TensorIn],
    block_rows: usize,
    group: usize,
    lo: u8,
    hi: u8,
    target_bpw: f64,
) -> MixedPack {
    assert!(block_rows > 0 && group > 0);
    let overhead = 32.0 / group as f64;
    let target_payload = target_bpw - overhead;
    assert!(
        target_payload >= lo as f64,
        "target_bpw {target_bpw} below lo {lo} + scale overhead {overhead}"
    );

    // Flatten all row blocks into allocation units.
    let mut sens = Vec::new();
    let mut sizes = Vec::new();
    for t in tensors {
        assert_eq!(t.data.len(), t.rows * t.cols, "{}: data size", t.name);
        assert_eq!(
            t.sensitivity.len(),
            t.rows.div_ceil(block_rows),
            "{}: sensitivity per row block",
            t.name
        );
        for (b, s) in t.sensitivity.iter().enumerate() {
            sens.push(*s);
            sizes.push(block_rows.min(t.rows - b * block_rows) * t.cols);
        }
    }
    let bits = allocate_bits(&sens, &sizes, lo, hi, target_payload);

    let mut segments = Vec::new();
    let mut data = Vec::new();
    let mut unit = 0;
    for t in tensors {
        for b in 0..t.rows.div_ceil(block_rows) {
            let r0 = b * block_rows;
            let nrows = block_rows.min(t.rows - r0);
            let offset = data.len();
            for r in r0..r0 + nrows {
                data.extend(pack_row(
                    &t.data[r * t.cols..(r + 1) * t.cols],
                    bits[unit],
                    group,
                ));
            }
            segments.push(Segment {
                name: t.name.clone(),
                row_start: r0,
                rows: nrows,
                cols: t.cols,
                bits: bits[unit],
                group,
                offset,
                len: data.len() - offset,
            });
            unit += 1;
        }
    }
    MixedPack {
        segments,
        data,
        total_weights: sizes.iter().sum(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cautreo_kernels::dequant_row;
    use cautreo_tensor::DType;

    fn tensor(name: &str, rows: usize, cols: usize, sens: Vec<f64>) -> TensorIn {
        let mut x = 0x9e37_79b9_7f4a_7c15u64 ^ name.len() as u64;
        let data = (0..rows * cols)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((x >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect();
        TensorIn {
            name: name.into(),
            rows,
            cols,
            data,
            sensitivity: sens,
        }
    }

    fn fixture() -> Vec<TensorIn> {
        vec![
            tensor("a", 8, 64, vec![9.0, 1.0]),
            tensor("b", 6, 64, vec![0.5, 4.0]),
        ]
    }

    #[test]
    fn reported_bpw_is_exactly_bytes_over_weights() {
        let p = pack_mixed(&fixture(), 4, 32, 2, 5, 3.5);
        let n = (8 + 6) * 64;
        assert_eq!(p.total_weights, n);
        assert_eq!(p.bpw(), p.data.len() as f64 * 8.0 / n as f64);
        assert_eq!(
            p.segments.iter().map(|s| s.len).sum::<usize>(),
            p.data.len()
        );
    }

    #[test]
    fn bpw_includes_scale_overhead_and_meets_target() {
        let p = pack_mixed(&fixture(), 4, 32, 2, 5, 3.5);
        // true bpw is strictly above payload-only average because of 32 bits per 32 weights
        let payload: f64 = p
            .segments
            .iter()
            .map(|s| s.bits as f64 * (s.rows * s.cols) as f64)
            .sum::<f64>()
            / p.total_weights as f64;
        assert!((p.bpw() - (payload + 1.0)).abs() < 1e-12);
        assert!(p.bpw() <= 3.5, "{}", p.bpw());
    }

    #[test]
    fn sensitive_blocks_get_more_bits_and_segments_decode() {
        let ts = fixture();
        let p = pack_mixed(&ts, 4, 32, 2, 5, 3.5);
        assert!(p.segments[0].bits >= p.segments[1].bits); // 9.0 vs 1.0
        assert!(p.segments[3].bits >= p.segments[2].bits); // 4.0 vs 0.5
        for s in &p.segments {
            let t = ts.iter().find(|t| t.name == s.name).unwrap();
            let dt = DType::QG {
                bits: s.bits,
                group: s.group as u8,
            };
            let rb = dt.bytes_for(s.cols).unwrap();
            assert_eq!(s.len, rb * s.rows);
            let mut out = vec![0f32; s.cols];
            dequant_row(dt, &p.data[s.offset..s.offset + rb], &mut out);
            let src = &t.data[s.row_start * s.cols..(s.row_start + 1) * s.cols];
            let err = out
                .iter()
                .zip(src)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(err < 0.2, "{err}");
        }
    }

    #[test]
    fn deterministic_and_short_last_block() {
        let ts = vec![tensor("c", 5, 32, vec![1.0, 2.0])];
        let a = pack_mixed(&ts, 4, 32, 2, 4, 3.5);
        let b = pack_mixed(&ts, 4, 32, 2, 4, 3.5);
        assert_eq!(a.data, b.data);
        assert_eq!(a.segments, b.segments);
        assert_eq!(a.segments[1].rows, 1);
        let mut buf = Vec::new();
        a.write_to(&mut buf).unwrap();
        assert_eq!(buf, a.data);
    }
}
