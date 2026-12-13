//! Scalar reference backend. Correctness first, never optimise here.
use super::{dequant_row, Backend};
use cautreo_tensor::WeightView;

pub struct Scalar;

impl Backend for Scalar {
    fn name(&self) -> &'static str {
        "scalar"
    }

    fn matvec(&self, w: &WeightView<'_>, x: &[f32], y: &mut [f32]) {
        assert_eq!(x.len(), w.cols);
        assert_eq!(y.len(), w.rows);
        if crate::kquant::is_kquant(w.dtype) && crate::q8_int8() {
            crate::kquant::matvec(w, x, y, true);
            return;
        }
        if w.dtype == cautreo_tensor::DType::Q8_0 && crate::q8_int8() && w.cols.is_multiple_of(32)
        {
            // A1 reference: exact integer block sums, f64 accumulation of d_w * d_x * sum.
            let (q, d) = crate::quantize_q8_ref(x);
            for (r, out) in y.iter_mut().enumerate() {
                let row = w.row(r);
                let mut acc = 0f64;
                for (b, blk) in row.chunks_exact(34).take(w.cols / 32).enumerate() {
                    let dw = cautreo_tensor::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let s: i32 = blk[2..]
                        .iter()
                        .zip(&q[b * 32..b * 32 + 32])
                        .map(|(a, c)| (*a as i8 as i32) * (*c as i32))
                        .sum();
                    acc += (dw * d[b]) as f64 * s as f64;
                }
                *out = acc as f32;
            }
            return;
        }
        let mut row = vec![0f32; w.cols];
        for (r, out) in y.iter_mut().enumerate() {
            dequant_row(w.dtype, w.row(r), &mut row);
            // f64 accumulation: the reference must not drift with length
            *out = row
                .iter()
                .zip(x)
                .map(|(a, b)| *a as f64 * *b as f64)
                .sum::<f64>() as f32;
        }
    }

    fn rmsnorm(&self, x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
        let ms = x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / x.len() as f64;
        let inv = 1.0 / (ms + eps as f64).sqrt();
        for ((o, v), g) in out.iter_mut().zip(x).zip(weight) {
            *o = (*v as f64 * inv) as f32 * g;
        }
    }

    fn softmax(&self, x: &mut [f32]) {
        let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut s = 0f64;
        for v in x.iter_mut() {
            *v = (*v - m).exp();
            s += *v as f64;
        }
        for v in x.iter_mut() {
            *v = (*v as f64 / s) as f32;
        }
    }

    fn silu_mul(&self, gate: &mut [f32], up: &[f32]) {
        for (g, u) in gate.iter_mut().zip(up) {
            *g = *g / (1.0 + (-*g).exp()) * u;
        }
    }

    fn rope(&self, head: &mut [f32], pos: usize, theta: f32) {
        let d = head.len();
        let half = d / 2;
        for i in 0..half {
            let freq = (theta as f64).powf(-((2 * i) as f64) / d as f64);
            let (s, c) = (pos as f64 * freq).sin_cos();
            let (a, b) = (head[i] as f64, head[i + half] as f64);
            head[i] = (a * c - b * s) as f32;
            head[i + half] = (a * s + b * c) as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cautreo_tensor::{f32_to_f16, DType};

    #[test]
    fn matvec_f32_and_q8() {
        let cols = 64;
        let w: Vec<f32> = (0..2 * cols)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.5)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| (i as f32).sin()).collect();
        let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        let view = WeightView::new(DType::F32, 2, cols, &bytes).unwrap();
        let mut y = [0f32; 2];
        Scalar.matvec(&view, &x, &mut y);
        let want0: f32 = w[..cols].iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!((y[0] - want0).abs() < 1e-4);

        // Q8_0: values are exact multiples of 0.5 in [-1.5, 1.5] -> scale 1.5/127 lossy, check tolerance
        let mut q = Vec::new();
        for blk in w.chunks(32) {
            let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
            let d = amax / 127.0;
            q.extend_from_slice(&f32_to_f16(d).to_le_bytes());
            q.extend(blk.iter().map(|v| (v / d).round() as i8 as u8));
        }
        let vq = WeightView::new(DType::Q8_0, 2, cols, &q).unwrap();
        let mut yq = [0f32; 2];
        Scalar.matvec(&vq, &x, &mut yq);
        let (abs, _) = crate::max_err(&yq, &y);
        assert!(abs < 0.05, "q8 err {abs}");
    }

    #[test]
    fn softmax_sums_to_one() {
        let mut x = vec![1000.0, 1001.0, 999.0];
        Scalar.softmax(&mut x);
        assert!((x.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(x[1] > x[0] && x[0] > x[2]);
    }

    #[test]
    fn rope_pos0_is_identity_and_norm_kept() {
        let mut h: Vec<f32> = (0..8).map(|i| i as f32).collect();
        let orig = h.clone();
        Scalar.rope(&mut h, 0, 10000.0);
        assert_eq!(h, orig);
        Scalar.rope(&mut h, 17, 10000.0);
        let n0: f32 = orig.iter().map(|v| v * v).sum();
        let n1: f32 = h.iter().map(|v| v * v).sum();
        assert!((n0 - n1).abs() < 1e-3);
    }

    #[test]
    fn qg32_dequant() {
        // 2-bit codes 0,1,2,3 repeating, scale 0.5, zero -1 -> -1,-0.5,0,0.5
        let mut blk = Vec::new();
        blk.extend_from_slice(&f32_to_f16(0.5).to_le_bytes());
        blk.extend_from_slice(&f32_to_f16(-1.0).to_le_bytes());
        blk.extend(std::iter::repeat_n(0b11_10_01_00u8, 8));
        let mut out = [0f32; 32];
        crate::dequant_row(DType::QG { bits: 2, group: 32 }, &blk, &mut out);
        assert_eq!(&out[..4], &[-1.0, -0.5, 0.0, 0.5]);
    }
}
