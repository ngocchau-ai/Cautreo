# WS2 kernels  (crate: cautreo-kernels)
Goal: AVX2 then AVX-512 backends for matvec on F16, Q8_0, QG bits 4/3/2 (group 32/64/128), plus rmsnorm/softmax/silu_mul/rope; runtime dispatch in `detect()`.
Keep: `Backend` trait, `scalar` untouched (reference).
Gate: property tests vs scalar on random shapes: F32/F16 rel err <= 1e-5; quant types rel err <= 1e-4; `unsafe` blocks each carry a SAFETY comment and are behind `is_x86_feature_detected!`; bench JSON (GB/s, tok-equivalent) from CI runner.
