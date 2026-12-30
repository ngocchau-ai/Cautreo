//! Little-endian reads and the two float conversions the formats need.

#[inline]
pub(crate) fn u16_at(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
#[inline]
pub(crate) fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
#[inline]
pub(crate) fn u64_at(b: &[u8], o: usize) -> u64 {
    u32_at(b, o) as u64 | (u32_at(b, o + 4) as u64) << 32
}
#[inline]
pub(crate) fn f32_at(b: &[u8], o: usize) -> f32 {
    f32::from_bits(u32_at(b, o))
}

/// IEEE half to single, exact (subnormals included).
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h & 0x8000) as u32) << 16;
    let (e, m) = (((h >> 10) & 31) as u32, (h & 1023) as u32);
    f32::from_bits(match (e, m) {
        (31, _) => s | 0x7f80_0000 | m << 13,
        (0, 0) => s,
        (0, _) => {
            let k = m.leading_zeros() - 21; // shift that brings the top bit to position 10
            s | (113 - k) << 23 | ((m << k) & 1023) << 13
        }
        _ => s | (e + 112) << 23 | m << 13,
    })
}

/// Rounds a finite value to the nearest BF16 (ties to even), returned as `f32`.
#[inline]
pub(crate) fn round_bf16(x: f32) -> f32 {
    let u = x.to_bits();
    f32::from_bits(u.wrapping_add(0x7fff + ((u >> 16) & 1)) & 0xffff_0000)
}

#[cfg(test)]
mod tests {
    #[test]
    fn f16_known_values() {
        for (h, f) in [
            (0x3c00u16, 1.0f32),
            (0xc000, -2.0),
            (0x7bff, 65504.0),
            (0x0400, 6.103_515_6e-5),
            (0x0001, 5.960_464_5e-8),
            (0x03ff, 6.097_555e-5),
            (0, 0.0),
        ] {
            assert_eq!(super::f16_to_f32(h), f, "{h:#x}");
        }
        assert!(super::f16_to_f32(0x7c00).is_infinite() && super::f16_to_f32(0x7e00).is_nan());
    }
}
