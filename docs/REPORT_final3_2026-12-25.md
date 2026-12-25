# Báo cáo trung thực — Cautreo Rust `final3` (25/12/2026)

Branch: `feat/qwen4-iq1s-final3-20261225` (dựa trên `feat/qwen4-avx2-q10-batch` @ `20d59bc`).
Nội dung đẩy: toàn bộ `rust/` từ workspace đã kiểm chứng `cautreo-final3` + báo cáo này.
Lưu ý trung thực: 15 file tracked bị sửa trong working copy cũ là bản cũ hơn 10 commit trên remote
(`f12fc90` so với `20d59bc`), đã bỏ qua để không lùi lại các fix đã push; không có mã nào của
nhánh `final3` bị mất.

## 1. Thành quả đo được (thật, có hash)

Máy: i5-12450H (4 P-core / 8 luồng pin `0xff`, AVX2+FMA+F16C+AVX-VNNI+BMI2), 34.1 GB RAM.
Model: `Qwen4-35B-A3B-UD-IQ1_S` (IQ1_S + PLE Z3 7.68 GB), ctx 262144, t=8.

| Cấu hình | tok/s |
|---|---|
| s2 MTP K=1, `CAUTREO_IQ_FMA=1`, band `gu128/dn512` | **15.57 / 15.70** |
| s2 MTP K=1, `CAUTREO_IQ_FMA=0` | 14.55 / 15.10 |
| s1 MTP K=1 | 11.11 |
| s1 MTP K=3+NGRAM (prompt lặp), tpp 3.182 | 12.93 |
| **llama.cpp b13435, cùng GGUF/máy, tg32** | **11.07 ± 0.43** |

⇒ Cautreo nhanh hơn **1.42× llama.cpp** ở 2 phiên. **Chưa đạt 40–50 tok/s tổng.**

- Hash bit-exact (`FMA=0`): `664b473e49e84bed` (16 tok), `80b0f50d0ec17c20` (s1 n32),
  `80b0f50d0ec17c20,06a1f9636a5ec05f` (s2 n32), `48345c7727861641` (n64),
  `0ff8beaa8a8d9ea5` (KV1@1024), `0a6f09ebc38f71e1` (prompt lặp) — **12/12 gate OK**.
- `CAUTREO_IQ_FMA=1`: KL teacher-forced 0.0116, same-top 93.75%, greedy 93.75% @256+16
  (trong ngân sách chất lượng ≤25%); đổi hash near-tie trên prompt lặp ⇒ để opt-in, default tắt.
- Z3 PLE: 11.52 → 7.68 GB, fingerprint `04641588df158ebb`, KL 4.03e-5, greedy 64/64.
- Tests trong repo sau khi chép: `cautreo-kernels` 62/62 (+3 ignored), `cautreo-cli` 20/20,
  `cautreo-models` 83 pass + **1 fail có sẵn** `attention::tests::f32_head_close_to_f64_reference`.
  Build `cargo +stable-x86_64-pc-windows-gnu build --release -p cautreo-cli`: OK (35.18 s).

## 2. Tính năng đã gộp
- Band + work-stealing + quantise activations 1 lần/layer (`CAUTREO_MOE_FINE`, `_BAND_GU/DN`, `_FINE_MAX`, `mprof.rs`).
- N-gram MTP K=3 (`CAUTREO_MTP_NGRAM`), spin barrier 200k (`parallel.rs`), Z3 PLE (`z3.rs`, `CAUTREO_PLE_Z3`).
- IQ_FMA (`CAUTREO_IQ_FMA`), IQ1S_SHUF (`CAUTREO_IQ1S_SHUF`), KV1 + ring, pk int8, ik ring,
  `CAUTREO_MOE_TOPK` (opt-in, default 8).
- Benchmark examples: `iq_stream_bench.rs`, `dense_stream_bench.rs`, `dispatch_bench.rs`, `qg_bench.rs`.

## 3. Vì sao chưa tới 40–50 (chứng minh bằng số, không ước lượng)
- Profile s2 n=64 (35 pass, 149 rows, decode 8.905 s): `experts` **4.326 s = 29.0 ms/row = 8.45 GB/s**
  (245 MB/row), `lin_proj` 0.962, `other` 0.748, `lin_step` 0.610, `attn` 0.576, `lm_head` 0.476.
- `iq1s_ablate` (512×2048 L2-hot 1 luồng): `pdep` 19.7 µs + `codes` 14.7 + `transpose8` 13.0 = 90%;
  thay bằng register-fused 2-load → 63.9 µs, shift/mask thay pdep → 100.8 µs, prefetch → 52.8 µs,
  baseline 52.1 µs ⇒ **sàn vi kiến trúc, không còn room trong kernel IQ1_S hiện tại**.
- `dense_stream_bench` (960 matrix 512×2048, DRAM 8 luồng): Q4_K **20.21 GB/s** (29.2 µs/matrix),
  Q6_K 22.67 (37.9), Q8_0 31.90 (34.9) ⇒ Q4_K đã đạt trần DRAM đo được (raw 19–22 GB/s).
- **Trần cứng**: 245 MB/row @ 8.45 GB/s ⇒ ở tpp→∞ tối đa **29.6 tok/s**; ở tpp thực 1.83 ≈ 19 tok/s.
  40–50 đòi expert **≥25 GB/s** (gấp 3× hiện tại).
- `CAUTREO_MOE_TOPK` (cắt 7/6/5/4 expert): quality k=7 KL 0.0365, k=4 KL 0.301 → vượt ngân sách;
  đồng thời acceptance MTP sụp (k=4: 87 rows/20 pass vs k=8: 72/17) ⇒ **không dùng**.
- E-core (`PIN=0` t=10/12/16): ≤15.24, không hơn P-core t=8.

## 4. Đường duy nhất còn lại
Đổi biểu diễn expert sang **LUT-direct 4/2-bit `vpshufb` 32-row group-major + spin-barrier**.
Cùng CPU, `91sLab_tiny` exp8b đã đạt **30.36 GB/s (83.2% BW)**, PA1 C1+C2 cos 0.9394 (trong ngân sách
≤25%). Cần repack trọng số + kernel mới; chưa làm trong push này.

## 5. Bước kiểm chứng tiếp (24h)
Dựng `lut32_bench` (32-row group-major AVX2 `vpshufb`, 197 MB expert-shaped, 8 luồng spin-barrier)
và đo ≥25 GB/s trên i5-12450H trước khi cam kết repack toàn bộ expert.
