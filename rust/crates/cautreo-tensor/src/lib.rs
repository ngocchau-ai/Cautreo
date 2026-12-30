//! Shared data contracts: dtypes, quant block layouts, weight views.
//! CONTRACT (WS0): changing anything public here needs review by the coordinator.

/// GGUF IQ-quant reference decoders (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ3_S, IQ4_NL, IQ4_XS).
pub mod iq;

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
    /// GGUF Q4_K super-block: 256 weights, f16 d + f16 dmin + 12 bytes of 6-bit sub-block
    /// scales/mins + 128 bytes of 4-bit codes (144 bytes, 4.5 bits per weight).
    Q4K,
    /// GGUF Q5_K super-block: as Q4_K plus 32 bytes of high bits before the codes
    /// (f16 d, f16 dmin, 12 scale bytes, 32 qh bytes, 128 code bytes: 176 bytes, 5.5 bits/weight).
    Q5K,
    /// GGUF Q6_K super-block: 256 weights, 128 bytes low nibbles + 64 bytes high 2-bit pairs +
    /// 16 i8 sub-block scales + f16 d (210 bytes, 6.5625 bits per weight).
    Q6K,
    /// GGUF Q4_0: 32 weights, f16 d + 16 nibble bytes (18 bytes). Gather/dequant only.
    Q4_0,
    /// GGUF Q5_0: 32 weights, f16 d + 4 high-bit bytes + 16 nibble bytes (22 bytes). Gather/dequant only.
    Q5_0,
    /// GGUF Q2_K: 256 weights, 16 scale/min bytes + 64 code bytes + f16 d + f16 dmin (84 bytes).
    Q2K,
    /// GGUF IQ1_S: 256 weights, f16 d + 32 grid-index bytes + 8 u16 high bits/scales (50 bytes).
    IQ1S,
    /// GGUF IQ1_M: 256 weights, 32 grid-index + 16 high-bit + 8 scale bytes, f16 d packed in
    /// the scale nibbles (56 bytes).
    IQ1M,
    /// GGUF IQ2_XXS: 256 weights, f16 d + 32 u16 (66 bytes).
    IQ2XXS,
    /// GGUF IQ2_XS: 256 weights, f16 d + 32 u16 grid/sign words + 8 scale bytes (74 bytes).
    IQ2XS,
    /// GGUF IQ3_S: 256 weights, f16 d + 64 grid + 8 high + 32 sign + 4 scale bytes (110 bytes).
    IQ3S,
    /// GGUF IQ4_NL: 32 weights, f16 d + 16 nibble bytes (18 bytes), non-linear table.
    IQ4NL,
    /// GGUF IQ4_XS: 256 weights, f16 d + u16 high scales + 4 low scale bytes + 128 nibble
    /// bytes (136 bytes).
    IQ4XS,
    /// GGUF Q1_0 (ggml type id 41 = upstream `GGML_TYPE_Q1_0`, same layout and `dequantize_row_q1_0`
    /// semantics as llama.cpp 80d05b1): 128 weights, f16 d + 16 sign bytes (18 bytes), bit 1 = +d.
    /// Element j uses bit `j & 7` of byte `qs[j >> 3]` (LSB-first); 1 -> +d, 0 -> -d.
    Q1_0,
    /// In-memory expert layouts of `cautreo-kernels::expk` (never in a file): the same weight
    /// values as IQ1_S / IQ2_XXS / IQ2_XS / IQ1_M, as bit-packed codes in 8-row tiles. A view must
    /// cover whole tiles; sizes below are per row and 256 columns.
    EX2,
    EX3A,
    EX3B,
    EX3C,
    /// Compact EX layouts: fewer bytes, more work per weight (see `expk`).
    ET3,
    EG8,
    EG9,
    /// Q4_K / Q5_K in 8-row tiles (see `cautreo-kernels::expk`).
    ED4,
    ED5,
    /// GGUF I8: raw bytes, e.g. a compressed embedding table (`doc_nen::TABLE_TENSOR`).
    I8,
    /// `BEN` expert tensor (GGUF type `200 + s`). Block size is for the tensor's total length only;
    /// the content has an index of its own and is read by `doc_nen::ben`, never through a view.
    Ben(u16),
}

impl DType {
    /// Elements per block (1 for float types).
    pub const fn block_elems(self) -> usize {
        match self {
            DType::F32 | DType::F16 | DType::BF16 => 1,
            DType::Q8_0 => 32,
            DType::QG { group, .. } => group as usize,
            DType::Q4K | DType::Q5K | DType::Q6K => 256,
            DType::Q4_0 | DType::Q5_0 | DType::IQ4NL => 32,
            DType::Q1_0 => 128,
            DType::Q2K
            | DType::IQ1S
            | DType::IQ1M
            | DType::IQ2XXS
            | DType::IQ2XS
            | DType::IQ3S
            | DType::IQ4XS
            | DType::EX2
            | DType::EX3A
            | DType::EX3B
            | DType::EX3C
            | DType::ET3
            | DType::EG8
            | DType::EG9
            | DType::ED4
            | DType::ED5 => 256,
            DType::I8 => 1,
            DType::Ben(_) => 512,
        }
    }

    /// Bytes per block.
    pub const fn block_bytes(self) -> usize {
        match self {
            DType::F32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::Q8_0 => 2 + 32,
            DType::QG { bits, group } => 4 + (group as usize * bits as usize) / 8,
            DType::Q4K => 144,
            DType::Q5K => 176,
            DType::Q6K => 210,
            DType::Q4_0 => 18,
            DType::Q5_0 => 22,
            DType::Q2K => 84,
            DType::IQ1S => 50,
            DType::IQ1M => 56,
            DType::IQ2XXS => 66,
            DType::IQ2XS => 74,
            DType::IQ3S => 110,
            DType::IQ4NL => 18,
            DType::IQ4XS => 136,
            DType::Q1_0 => 18,
            DType::EX2 => 70,
            DType::EX3A => 102,
            DType::EX3B | DType::EX3C => 106,
            DType::ET3 => 58,
            DType::EG8 => 70,
            DType::EG9 => 74,
            DType::ED4 => 148,
            DType::ED5 => 180,
            DType::I8 => 1,
            DType::Ben(s) => s as usize,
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

/// GGUF K-quant block layouts (Q4_K, Q6_K): decoders shared by every crate that reads them.
pub mod kquant {
    use super::f16_to_f32;

    /// ggml `get_scale_min_k4`: 6-bit scale and min of sub-block `j` (0..8) of a Q4_K block.
    #[inline]
    pub fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
        if j < 4 {
            (q[j] & 63, q[j + 4] & 63)
        } else {
            (
                (q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4),
                (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
            )
        }
    }

    /// One Q4_K block (144 bytes) to 256 f32: `d*sc_j*q - dmin*m_j` per 32-weight sub-block.
    pub fn dequant_q4k_block(b: &[u8], out: &mut [f32]) {
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([b[2], b[3]]));
        let (sc, qs) = (&b[4..16], &b[16..144]);
        for j in 0..4 {
            let (s1, m1) = scale_min_k4(2 * j, sc);
            let (s2, m2) = scale_min_k4(2 * j + 1, sc);
            let (d1, n1) = (d * s1 as f32, dmin * m1 as f32);
            let (d2, n2) = (d * s2 as f32, dmin * m2 as f32);
            for l in 0..32 {
                let q = qs[32 * j + l];
                out[64 * j + l] = d1 * (q & 0xf) as f32 - n1;
                out[64 * j + 32 + l] = d2 * (q >> 4) as f32 - n2;
            }
        }
    }

    /// The 256 unsigned 5-bit codes (0..32) of a Q5_K block, in element order.
    pub fn q5k_codes(b: &[u8], out: &mut [u8; 256]) {
        let (qh, ql) = (&b[16..48], &b[48..176]);
        for j in 0..4 {
            for l in 0..32 {
                let q = ql[32 * j + l];
                out[64 * j + l] = (q & 0xf) | (((qh[l] >> (2 * j)) & 1) << 4);
                out[64 * j + 32 + l] = (q >> 4) | (((qh[l] >> (2 * j + 1)) & 1) << 4);
            }
        }
    }

    pub fn dequant_q5k_block(b: &[u8], out: &mut [f32]) {
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([b[2], b[3]]));
        let mut u = [0u8; 256];
        q5k_codes(b, &mut u);
        for c in 0..8 {
            let (s, m) = scale_min_k4(c, &b[4..16]);
            let (dc, mc) = (d * s as f32, dmin * m as f32);
            for l in 0..32 {
                out[32 * c + l] = dc * u[32 * c + l] as f32 - mc;
            }
        }
    }

    /// The 256 unsigned 6-bit codes (0..64) of a Q6_K block, in element order.
    pub fn q6k_codes(b: &[u8], out: &mut [u8; 256]) {
        for half in 0..2 {
            let (ql, qh) = (&b[64 * half..], &b[128 + 32 * half..]);
            let o = &mut out[128 * half..];
            for l in 0..32 {
                o[l] = (ql[l] & 0xf) | ((qh[l] & 3) << 4);
                o[l + 32] = (ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4);
                o[l + 64] = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
                o[l + 96] = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
            }
        }
    }

    /// One Q6_K block (210 bytes) to 256 f32: `d*sc_k*(q-32)` per 16-weight sub-block.
    pub fn dequant_q6k_block(b: &[u8], out: &mut [f32]) {
        let mut q = [0u8; 256];
        q6k_codes(b, &mut q);
        let d = f16_to_f32(u16::from_le_bytes([b[208], b[209]]));
        for (i, (o, c)) in out.iter_mut().zip(q.iter()).enumerate() {
            *o = d * (b[192 + i / 16] as i8) as f32 * (*c as i32 - 32) as f32;
        }
    }
}
