//! Weight statistics (pure functions): all-zero groups and frozen (all ~0) rows.
//! NPS measures only; nothing here changes a weight.
use cautreo_tensor::{f16_to_f32, DType, TensorError, WeightView};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StatsError {
    /// `bytes` is not a whole number of blocks of the dtype.
    NotBlockAligned {
        len: usize,
        block_bytes: usize,
    },
    /// Float group size must be at least 1.
    ZeroGroup,
    Tensor(TensorError),
}

impl std::fmt::Display for StatsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for StatsError {}

/// Result of a zero-group count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZeroStats {
    /// Groups examined (a trailing partial float group counts as one).
    pub groups: usize,
    /// Groups whose dequantised values are all exactly zero (-0.0 counts as zero, NaN does not).
    pub zero_groups: usize,
}

impl ZeroStats {
    pub fn fraction(&self) -> f64 {
        if self.groups == 0 {
            0.0
        } else {
            self.zero_groups as f64 / self.groups as f64
        }
    }
}

/// Result of a frozen-row count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrozenStats {
    pub rows: usize,
    /// Rows where every |w| <= eps.
    pub frozen_rows: usize,
}

/// Dequantises one block (same math as the scalar reference: `QG` = s*q + z, `Q8_0` = d*q).
fn decode_block(dtype: DType, blk: &[u8], out: &mut [f32]) {
    match dtype {
        DType::F32 => out[0] = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]),
        DType::F16 => out[0] = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])),
        DType::BF16 => out[0] = f32::from_bits((u16::from_le_bytes([blk[0], blk[1]]) as u32) << 16),
        DType::Q8_0 => {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            for (v, q) in out.iter_mut().zip(&blk[2..]) {
                *v = d * (*q as i8) as f32;
            }
        }
        DType::QG { bits, .. } => {
            let s = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let z = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            let codes = &blk[4..];
            let mask = (1u32 << bits) - 1;
            for (i, v) in out.iter_mut().enumerate() {
                let bit = i * bits as usize;
                let lo =
                    codes[bit / 8] as u32 | (*codes.get(bit / 8 + 1).unwrap_or(&0) as u32) << 8;
                *v = s * ((lo >> (bit % 8)) & mask) as f32 + z;
            }
        }
        DType::Q4K => cautreo_tensor::kquant::dequant_q4k_block(blk, out),
        DType::Q5K => cautreo_tensor::kquant::dequant_q5k_block(blk, out),
        DType::Q6K => cautreo_tensor::kquant::dequant_q6k_block(blk, out),
        // low-bit GGUF types are not analysed here
        DType::Q4_0
        | DType::Q5_0
        | DType::Q2K
        | DType::IQ1S
        | DType::IQ1M
        | DType::IQ2XXS
        | DType::IQ2XS
        | DType::IQ3S
        | DType::IQ4NL
        | DType::IQ4XS
        | DType::Q1_0
        | DType::EX2
        | DType::EX3A
        | DType::EX3B
        | DType::EX3C
        | DType::ET3
        | DType::EG8
        | DType::EG9
        | DType::ED4
        | DType::ED5
        | DType::I8
        | DType::Ben(_) => out.fill(0.0),
    }
}

fn check_aligned(dtype: DType, len: usize) -> Result<(), StatsError> {
    let bb = dtype.block_bytes();
    if !len.is_multiple_of(bb) {
        return Err(StatsError::NotBlockAligned {
            len,
            block_bytes: bb,
        });
    }
    Ok(())
}

/// Counts all-zero groups in a tensor stored as `dtype` in `bytes`.
///
/// Float types: a group is `float_group` consecutive elements. Block types (`Q8_0`, `QG`):
/// a group is one quantisation block, zero when every dequantised value is exactly zero
/// (scale 0, or scale*code + zero == 0 for all codes). `float_group` is ignored for block types.
pub fn zero_block_stats(
    dtype: DType,
    bytes: &[u8],
    float_group: usize,
) -> Result<ZeroStats, StatsError> {
    check_aligned(dtype, bytes.len())?;
    let be = dtype.block_elems();
    let bb = dtype.block_bytes();
    let mut buf = vec![0f32; be];
    let mut st = ZeroStats {
        groups: 0,
        zero_groups: 0,
    };
    if be > 1 {
        for blk in bytes.chunks_exact(bb) {
            decode_block(dtype, blk, &mut buf);
            st.groups += 1;
            st.zero_groups += buf.iter().all(|v| *v == 0.0) as usize;
        }
        return Ok(st);
    }
    if float_group == 0 {
        return Err(StatsError::ZeroGroup);
    }
    let (mut in_group, mut all_zero) = (0usize, true);
    for blk in bytes.chunks_exact(bb) {
        decode_block(dtype, blk, &mut buf);
        all_zero &= buf[0] == 0.0;
        in_group += 1;
        if in_group == float_group {
            st.groups += 1;
            st.zero_groups += all_zero as usize;
            (in_group, all_zero) = (0, true);
        }
    }
    if in_group > 0 {
        st.groups += 1;
        st.zero_groups += all_zero as usize;
    }
    Ok(st)
}

/// Counts rows of a row-major `rows x cols` matrix whose weights are all within `|w| <= eps`.
/// A NaN weight is never frozen.
pub fn frozen_rows(
    dtype: DType,
    rows: usize,
    cols: usize,
    bytes: &[u8],
    eps: f32,
) -> Result<FrozenStats, StatsError> {
    let view = WeightView::new(dtype, rows, cols, bytes).map_err(StatsError::Tensor)?;
    let be = dtype.block_elems();
    let bb = dtype.block_bytes();
    let mut buf = vec![0f32; be];
    let mut frozen = 0;
    for r in 0..rows {
        let ok = view.row(r).chunks_exact(bb).all(|blk| {
            decode_block(dtype, blk, &mut buf);
            buf.iter().all(|v| v.abs() <= eps)
        });
        frozen += ok as usize;
    }
    Ok(FrozenStats {
        rows,
        frozen_rows: frozen,
    })
}

/// One tensor handed to `weight_report` (a `ModelSource`-like view: name, dtype, raw bytes).
#[derive(Debug, Clone, Copy)]
pub struct TensorBytes<'a> {
    pub name: &'a str,
    pub dtype: DType,
    /// Row length in elements; `Some` enables the frozen-row count (rows = elements / cols).
    pub cols: Option<usize>,
    pub bytes: &'a [u8],
}

/// Per-tensor line of a `WeightReport`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorReport {
    pub name: String,
    pub dtype: String,
    pub groups: usize,
    pub zero_groups: usize,
    /// Rows examined / frozen rows; 0 when `cols` was not given.
    pub rows: usize,
    pub frozen_rows: usize,
}

/// Summary over a whole model (measurement only).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct WeightReport {
    pub tensors: Vec<TensorReport>,
    pub total_groups: usize,
    pub total_zero_groups: usize,
    pub total_rows: usize,
    pub total_frozen_rows: usize,
}

fn json_str(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

impl WeightReport {
    /// Dependency-free JSON rendering (stable key order).
    pub fn to_json(&self) -> String {
        let mut o = String::from("{\"tensors\":[");
        for (i, t) in self.tensors.iter().enumerate() {
            if i > 0 {
                o.push(',');
            }
            o.push_str("{\"name\":");
            json_str(&mut o, &t.name);
            o.push_str(",\"dtype\":");
            json_str(&mut o, &t.dtype);
            o.push_str(&format!(
                ",\"groups\":{},\"zero_groups\":{},\"rows\":{},\"frozen_rows\":{}}}",
                t.groups, t.zero_groups, t.rows, t.frozen_rows
            ));
        }
        o.push_str(&format!(
            "],\"total_groups\":{},\"total_zero_groups\":{},\"total_rows\":{},\"total_frozen_rows\":{}}}",
            self.total_groups, self.total_zero_groups, self.total_rows, self.total_frozen_rows
        ));
        o
    }
}

/// Runs `zero_block_stats` (and `frozen_rows` where `cols` is known) over a tensor list.
pub fn weight_report(
    tensors: &[TensorBytes<'_>],
    float_group: usize,
    eps: f32,
) -> Result<WeightReport, StatsError> {
    let mut rep = WeightReport::default();
    for t in tensors {
        let z = zero_block_stats(t.dtype, t.bytes, float_group)?;
        let (rows, frozen) = match t.cols {
            Some(cols) if cols > 0 => {
                let elems = t.bytes.len() / t.dtype.block_bytes() * t.dtype.block_elems();
                let f = frozen_rows(t.dtype, elems / cols, cols, t.bytes, eps)?;
                (f.rows, f.frozen_rows)
            }
            _ => (0, 0),
        };
        rep.total_groups += z.groups;
        rep.total_zero_groups += z.zero_groups;
        rep.total_rows += rows;
        rep.total_frozen_rows += frozen;
        rep.tensors.push(TensorReport {
            name: t.name.to_string(),
            dtype: format!("{:?}", t.dtype),
            groups: z.groups,
            zero_groups: z.zero_groups,
            rows,
            frozen_rows: frozen,
        });
    }
    Ok(rep)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weight_report_summarises_and_renders_json() {
        let a: Vec<u8> = [0.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let b: Vec<u8> = [0.0f32, 0.0].iter().flat_map(|x| x.to_le_bytes()).collect();
        let r = weight_report(
            &[
                TensorBytes {
                    name: "a\"x",
                    dtype: DType::F32,
                    cols: Some(4),
                    bytes: &a,
                },
                TensorBytes {
                    name: "b",
                    dtype: DType::F32,
                    cols: None,
                    bytes: &b,
                },
            ],
            2,
            0.0,
        )
        .unwrap();
        assert_eq!((r.total_groups, r.total_zero_groups), (5, 4));
        assert_eq!((r.total_rows, r.total_frozen_rows), (2, 1));
        let j = r.to_json();
        assert!(j.starts_with("{\"tensors\":[{\"name\":\"a\\\"x\",\"dtype\":\"F32\",\"groups\":4,"));
        assert!(j.ends_with("\"total_frozen_rows\":1}"));
    }

    use cautreo_tensor::f32_to_f16;

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn float_groups() {
        let v = [0.0, -0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let s = zero_block_stats(DType::F32, &f32_bytes(&v), 4).unwrap();
        // groups: [0,-0,0,0] zero, [1,0,0,0] no, [0,0] partial zero
        assert_eq!(
            s,
            ZeroStats {
                groups: 3,
                zero_groups: 2
            }
        );
        assert!((s.fraction() - 2.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn float_nan_is_not_zero_and_f16_bf16() {
        let s = zero_block_stats(DType::F32, &f32_bytes(&[f32::NAN, 0.0]), 1).unwrap();
        assert_eq!(s.zero_groups, 1);
        let h: Vec<u8> = [0.0f32, 1.0, 0.0, 0.0]
            .iter()
            .flat_map(|x| f32_to_f16(*x).to_le_bytes())
            .collect();
        assert_eq!(
            zero_block_stats(DType::F16, &h, 2).unwrap(),
            ZeroStats {
                groups: 2,
                zero_groups: 1
            }
        );
        let b: Vec<u8> = [0.0f32, 0.0, 2.0, 0.0]
            .iter()
            .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        assert_eq!(zero_block_stats(DType::BF16, &b, 2).unwrap().zero_groups, 1);
    }

    #[test]
    fn errors() {
        assert_eq!(
            zero_block_stats(DType::F32, &[0; 3], 1),
            Err(StatsError::NotBlockAligned {
                len: 3,
                block_bytes: 4
            })
        );
        assert_eq!(
            zero_block_stats(DType::F32, &[0; 4], 0),
            Err(StatsError::ZeroGroup)
        );
        assert_eq!(
            zero_block_stats(DType::F32, &[], 1).unwrap(),
            ZeroStats {
                groups: 0,
                zero_groups: 0
            }
        );
        assert!(frozen_rows(DType::F32, 2, 2, &[0; 4], 0.0).is_err());
    }

    fn q8_block(scale: f32, q: i8) -> Vec<u8> {
        let mut b = f32_to_f16(scale).to_le_bytes().to_vec();
        b.extend(std::iter::repeat_n(q as u8, 32));
        b
    }

    #[test]
    fn q8_blocks() {
        let mut bytes = q8_block(0.0, 55); // scale 0 -> zero
        bytes.extend(q8_block(1.0, 0)); // codes 0 -> zero
        bytes.extend(q8_block(1.0, 3)); // non-zero
        let s = zero_block_stats(DType::Q8_0, &bytes, 999).unwrap();
        assert_eq!(
            s,
            ZeroStats {
                groups: 3,
                zero_groups: 2
            }
        );
    }

    fn qg_block(scale: f32, zero: f32, code: u8) -> Vec<u8> {
        // 2-bit, group 32 -> 8 code bytes
        let mut b = f32_to_f16(scale).to_le_bytes().to_vec();
        b.extend_from_slice(&f32_to_f16(zero).to_le_bytes());
        b.extend(std::iter::repeat_n(code, 8));
        b
    }

    #[test]
    fn qg_blocks() {
        let dt = DType::QG { bits: 2, group: 32 };
        let mut bytes = qg_block(0.0, 0.0, 0b11_10_01_00); // scale 0, zero 0
        bytes.extend(qg_block(1.0, -1.0, 0b01_01_01_01)); // 1*1 + -1 = 0 for every code 1
        bytes.extend(qg_block(1.0, -1.0, 0b01_01_01_10)); // one code 2 -> 1.0
        bytes.extend(qg_block(0.0, 0.5, 0)); // scale 0 but zero point 0.5
        let s = zero_block_stats(dt, &bytes, 0).unwrap();
        assert_eq!(
            s,
            ZeroStats {
                groups: 4,
                zero_groups: 2
            }
        );
    }

    #[test]
    fn frozen_rows_float_and_quant() {
        let w = [
            0.0,
            0.001,
            -0.001,
            0.0,
            0.0,
            0.5,
            0.0,
            0.0,
            f32::NAN,
            0.0,
            0.0,
            0.0,
        ];
        let s = frozen_rows(DType::F32, 3, 4, &f32_bytes(&w), 0.001).unwrap();
        assert_eq!(
            s,
            FrozenStats {
                rows: 3,
                frozen_rows: 1
            }
        );
        let s0 = frozen_rows(DType::F32, 3, 4, &f32_bytes(&w), 0.0).unwrap();
        assert_eq!(s0.frozen_rows, 0);

        // Q8_0: row 0 all codes 0, row 1 non-zero
        let mut q = q8_block(1.0, 0);
        q.extend(q8_block(1.0, 1));
        let sq = frozen_rows(DType::Q8_0, 2, 32, &q, 0.5).unwrap();
        assert_eq!(sq.frozen_rows, 1);
        let sq = frozen_rows(DType::Q8_0, 2, 32, &q, 1.0).unwrap();
        assert_eq!(sq.frozen_rows, 2);
    }
}
