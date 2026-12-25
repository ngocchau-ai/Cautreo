# cautreo-final3 — gộp band + n-gram MTP K=3 + FMA, chẩn đoán trần cứng

Workspace: `D:/hermes/workspace/91slab/agents/cautreo-final3/rust` (từ `cautreo-qgexp` = final2 + band/work-steal + quantise 1 lần/layer).

## Cấu hình tốt nhất (đã đo)
```
CAUTREO_Q4_MAX_CTX=262144 CAUTREO_MTP=1 CAUTREO_MTP_K=1
CAUTREO_MOE_BAND_GU=128 CAUTREO_MOE_BAND_DN=512
CAUTREO_IQ_FMA=1
```
- **s2 MTP decode_tok_s: 15.57 / 15.70** (FMA=0: 15.10 / 14.55); hash bit-exact `80b0f50d0ec17c20,06a1f9636a5ec05f`.
- **s1 K1: 11.11**; **s1 K3+NGRAM (prompt lặp): 12.93** (tpp 3.182 vs 1.938).
- 12/12 hash gate OK (greedy / MTP K1 / K3+NGRAM, s1/s2, prompt thường + lặp, n=8/32).
- Tests: kernels 62/62, cli 20/20, models 83 pass + 1 fail có sẵn `attention::tests::f32_head_close_to_f64_reference`.
- `CAUTREO_IQ_FMA=1` KL teacher-forced @256+16: **0.0116**, same-top 93.75%, greedy 93.75% (trong ngân sách chất lượng ≤25%); làm đổi hash prompt lặp (near-tie).

## Chẩn đoán trần (số đo thật)
- Profile s2 n=64 (35 pass, 149 rows, decode 8.905 s): `experts` **4.326 s** (48.6%, 29.0 ms/row = **8.45 GB/s**),
  `lin_proj` 0.962, `other` 0.748, `lin_step` 0.610, `attn` 0.576, `lm_head` 0.476, `router` 0.164, `embed` 0.134.
- `dense_stream_bench` (960 matrix 512×2048, DRAM, 8 thread): **Q4_K 20.21 GB/s (29.2 µs/matrix)**,
  Q6_K 22.67 (37.9), Q8_0 31.90 (34.9) → Q4_K dense **đã đạt trần DRAM đo được (19–22 GB/s)**.
- `iq1s_ablate` (512×2048, L2-hot, 1 thread): index `pdep` **19.7 µs**, +codes gather **14.7**,
  +transpose8 **13.0** = **90%**; +dpbusd 2.6, +f32 chain 2.1 → **52.1 µs total**.
  Thử thay: register-fused 2 load/row-block → 63.9 µs (chậm hơn), shift/mask thay pdep → 100.8 µs (chậm hơn 2×),
  prefetch → 52.8 µs. ⇒ **kernel IQ1_S chạm sàn vi kiến trúc**.
- **Trần cứng suy ra**: 128 token / (149 row × 29.0 ms/row) = **29.6 tok/s** giới hạn tuyệt đối ở tpp→∞
  (dense → 0). Ở tpp thực 1.83/pass/session: trần ~19 tok/s; thực tế 14.4–15.7 ⇒ đã dùng 76–83% trần.
- **40–50 tok/s cho 2 agent không đạt được trên i5-12450H với trọng số IQ1_S hiện tại** nếu không đổi
  biểu diễn trọng số hoặc phần cứng.

## Đòn đã thử và loại bằng số
- **CAUTREO_MOE_TOPK=7/6/5/4** (thêm vào `qwen4.rs`, renormalise router): cắt byte expert 12–50% nhưng
  **acceptance MTP sụp** (k=4: 87 rows/20 pass so với k=8: 72/17), nên decode không tăng (k=7 14.7, k=4 15.5–16.5
  vs k=8 15.6–15.7). Chất lượng: k=7 KL 0.0365 / same-top 87.5%, k=6 KL 0.103, k=4 KL 0.301 → **loại**.
- Quét band GU/DN: `gu128_dn512` 15.68 (tốt nhất), `gu256_dn512` 15.44, `gu64_dn384` 15.53; mặc định đã là 128/512.
- E-core (PIN=0 t=10/12/16): ≤15.24, không hơn P-core t=8.

## Con đường duy nhất tới 40–50 (chưa làm)
- `91sLab_tiny` cùng CPU đã đạt **30.36 GB/s (83.2% BW)** với `32-row group-major AVX2 vpshufb` + spin-barrier
  trên PA1 4-bit (`exp8b_pa1_vpshufb32_spin_cpu.json`) — **3.6× expert kernel hiện tại**.
- Muốn dùng phải **đổi biểu diễn expert** sang LUT-direct (repack IQ1_S → 2-bit/PA1 + kernel vpshufb mới),
  không phải tối ưu thêm kernel IQ1_S hiện hữu. Ngân sách chất lượng ≤25% cho phép (PA1 C1+C2 cos 0.9394).
- Ước tính nếu expert đạt 25–30 GB/s: 29 → ~12 ms/row ⇒ trần 29.6 → ~70 tok/s; ở tpp 1.83 ⇒ ~35–40 tok/s.
