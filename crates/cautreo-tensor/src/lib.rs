//! Shared data contracts: dtypes, quant block layouts, weight views.
//! CONTRACT (WS0): changing anything public here needs review by the coordinator.

/// Storage type of a weight tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    F16,
    BF16,
    /// 32 int8 values + one f16 scale per block (GGUF Q8_0 compatible layout).
    Q8_0,
    /// Cautreo k-bit blocks of `group` weights: f16 scale + f16 zero + packed codes.
    /// `group` is 32, 64 or 128; bigger groups cost less overhead (32 bits per group).
    QG {
        bits: u8,
        group: u8,
    },
}

impl DType {
    /// Elements per block (1 for float types).
    pub const fn block_elems(self) -> usize {
        match self {
            DType::F32 | DType::F16 | DType::BF16 => 1,
            DType::Q8_0 => 32,
            DType::QG { group, .. } => group as usize,
        }
    }

    /// Bytes per block.
    pub const fn block_bytes(self) -> usize {
        match self {
            DType::F32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::Q8_0 => 2 + 32,
            DType::QG { bits, group } => 4 + (group as usize * bits as usize) / 8,
        }
    }

    /// Average bits per weight including scales.
    pub fn bits_per_weight(self) -> f64 {
        (self.block_bytes() * 8) as f64 / self.block_elems() as f64
    }

    /// Bytes needed for `n` elements; `None` when `n` is not a whole number of blocks.
    pub fn bytes_for(self, n: usize) -> Option<usize> {
        let be = self.block_elems();
        n.is_multiple_of(be).then(|| n / be * self.block_bytes())
    }
}

/// Borrowed view of one 2-D weight matrix, row-major, rows = output features.
#[derive(Clone, Copy, Debug)]
pub struct WeightView<'a> {
    pub dtype: DType,
    pub rows: usize,
    pub cols: usize,
    pub bytes: &'a [u8],
}

impl<'a> WeightView<'a> {
    /// Checks that `bytes` holds exactly `rows * cols` elements of `dtype`.
    pub fn new(
        dtype: DType,
        rows: usize,
        cols: usize,
        bytes: &'a [u8],
    ) -> Result<Self, TensorError> {
        let want = dtype
            .bytes_for(cols)
            .ok_or(TensorError::NotBlockAligned { cols, dtype })?
            * rows;
        if bytes.len() != want {
            return Err(TensorError::SizeMismatch {
                want,
                got: bytes.len(),
            });
        }
        Ok(Self {
            dtype,
            rows,
            cols,
            bytes,
        })
    }

    pub fn row_bytes(&self) -> usize {
        self.bytes.len() / self.rows.max(1)
    }

    pub fn row(&self, r: usize) -> &'a [u8] {
        let rb = self.row_bytes();
        &self.bytes[r * rb..(r + 1) * rb]
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorError {
    NotBlockAligned { cols: usize, dtype: DType },
    SizeMismatch { want: usize, got: usize },
}

impl std::fmt::Display for TensorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for TensorError {}

/// IEEE f16 -> f32 (exact, no deps).
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = match (exp, mant) {
        (0, 0) => sign,
        (0, m) => {
            // subnormal: normalise
            let mut e = 127 - 15 + 1;
            let mut m = m;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
        (0x1f, 0) => sign | 0x7f80_0000,
        (0x1f, m) => sign | 0x7fc0_0000 | (m << 13),
        (e, m) => sign | ((e + 127 - 15) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

/// f32 -> IEEE f16, round to nearest even.
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let mant = b & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rem = m & ((1 << shift) - 1);
        let mut r = m >> shift;
        if rem > half || (rem == half && r & 1 == 1) {
            r += 1;
        }
        return sign | r as u16;
    }
    let mut r = ((e as u32) << 10) | (mant >> 13);
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && r & 1 == 1) {
        r += 1;
    }
    sign | r as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bpw() {
        assert_eq!(DType::Q8_0.bits_per_weight(), 8.5);
        assert_eq!(DType::QG { bits: 4, group: 32 }.bits_per_weight(), 5.0);
        assert_eq!(
            DType::QG {
                bits: 4,
                group: 128
            }
            .bits_per_weight(),
            4.25
        );
        assert_eq!(
            DType::QG {
                bits: 2,
                group: 128
            }
            .bits_per_weight(),
            2.25
        );
    }

    #[test]
    fn f16_roundtrip() {
        for x in [0.0f32, -0.0, 1.0, -2.5, 65504.0, 6.1e-5, 1e-7, 0.333_333] {
            let back = f16_to_f32(f32_to_f16(x));
            assert!((back - x).abs() <= x.abs() * 1e-3 + 6e-8, "{x} -> {back}");
        }
        for h in 0u16..=0xffff {
            let f = f16_to_f32(h);
            if f.is_finite() {
                assert_eq!(f32_to_f16(f), h, "h={h:#x}");
            }
        }
    }

    #[test]
    fn view_checks_size() {
        let buf = vec![0u8; 2 * 34];
        assert!(WeightView::new(DType::Q8_0, 2, 32, &buf).is_ok());
        assert!(WeightView::new(DType::Q8_0, 2, 33, &buf).is_err());
        assert!(WeightView::new(DType::Q8_0, 3, 32, &buf).is_err());
    }
}
