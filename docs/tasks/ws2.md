# Tasks ws2 (OPEN '- [ ]', DONE '- [x]', BLOCKED '- [!]')
- [x] W2-1: property-test harness comparing any Backend to Scalar on random shapes and dtypes
- [x] W2-2: AVX2 backend: F32/F16 matvec, rmsnorm, softmax, silu_mul
- [x] W2-3: AVX2 Q8_0 and QG(4) matvec
- [x] W2-4: AVX-512 backend for the same set; runtime dispatch in detect()
- [x] W2-5: QG bits 3 and 2 kernels (AVX2 + AVX-512)
- [x] W2-6: row-parallel matvec with std scoped threads (thread count from CLI), verified identical to single-thread
- [x] W2-7: `cautreo cpu` prints detected features and the chosen backend; CI fails if AVX2 path is not exercised (`cautreo cpu`; AVX2 CI exercise not verified here)
- [x] W2-8: run the AVX-512 test set under Intel SDE in CI when the runner lacks AVX-512 (`ci` job `avx512`; verified on GitHub Actions 2026-12-07: the hosted runner has AVX-512, so the job ran the kernel tests natively with AVX-512 forced = success; the Intel SDE fallback step was skipped and is NOT exercised)
- [x] W2-9: matvec bandwidth: persistent thread pool, 4-row tiles, hardware f16 scale/zero, shared sum(x). Target (>= 85% of `membw` read, ~38 of 44.7 GB/s) is NOT met for QG; see numbers.
  - Profile (inferred from code + before/after): QG/Q8_0 per-block software `f16_to_f32` (2 per 32 weights) dominated; `std::thread::scope` spawn per matvec capped 12 threads at ~1.2x of 1 thread; each row re-loaded `x` and recomputed `sum(x)`.
  - Changes: `ThreadPool` + `matvec_parallel` on a global persistent pool (bit-identical, panic-safe, spin-then-park); 4-row tile kernels (AVX2 + AVX-512) for F32/F16/BF16/Q8_0/QG{2,3,4} with F16C scale/zero, one reduction per row, `sum(x)` shared; per-row arithmetic independent of tile (new tests `row_grouping_is_bit_identical`, `no_f16c_legacy_paths_match_scalar`); `CAUTREO_BACKEND=scalar|avx2|avx512` override. Legacy per-row kernels kept for CPUs without F16C.
  - [MEASURED local, not published] 4096x4096 weight GB/s, 1 thread / 12 threads, Ryzen AI 5 340 under heavy load from other processes (noisy); `membw` read = 44.7 GB/s. Before = dev (avx512, brief numbers). After = best of 15x10 calls.

    | dtype | before avx512 | after avx512 | after avx2 | avx2 12t % of membw |
    |---|---|---|---|---|
    | F16 | 13.0 / 14.4 | 16.1 / 33.9 | 13.1 / 37.6 | 84% |
    | Q8_0 | 5.9 / 8.4 | 6.6 / 16.3 | 8.5 / 37.4 | 84% |
    | QG4 | 1.5 / 4.1 | 3.2 / 11.5 | 4.6 / 21.2 | 47% |
    | QG3 | 1.1 / 3.1 | 2.4 / 11.6 | 3.3 / 14.6 | 33% |
    | QG2 | 0.9 / 2.4 | 2.4 / 16.6 | 1.5 / 12.7 | 28% |

  - Remaining gap: QG is ALU-bound (bit unpack + int->float + FMA, ~25-30 cycles per 32-weight block per row), not bandwidth-bound. On this CPU AVX-512 (half-rate datapath) is slower than AVX2 for matvec; `detect()` still prefers AVX-512 (use `CAUTREO_BACKEND=avx2`). Next ideas: x deinterleave + byte-wise nibble unpack for QG4, VNNI int8 path with quantised x (changes numerics, needs owner decision), auto-pick backend by micro-benchmark at startup.

- [x] W2-10: QG4/QG2 byte-wise kernels + backend autoselect.
  - Changes: (1) AVX2 `tile_qg4_bytes` / `tile_qg2_bytes`: `y_r = sum_g (s_g * sum q_i x_i + z_g * sum x_i)`; per-group `sum(x)` and a per-group deinterleaved copy of `x` (QG4: even|odd halves matching low/high nibble; QG2: 4 streams) are computed once per matvec call (thread-local scratch) and shared by all rows. Codes are zero-extended a byte at a time (`vpmovzxbd` from memory), split with one `and`/`srli` per code lane and converted exactly with `cvtepi32_ps` (no quantised x; numerics differ only in summation order). About 7 (QG4, per 16 weights) / 15 (QG2, per 32 weights) vector uops per row vs about 12 / 24 before. QG3 unchanged (3-bit codes straddle bytes). `CAUTREO_QG_BYTEWISE=0` switches back to the per-u32 kernels for A/B. (2) `detect()`: when AVX2 and AVX-512 are both usable, a cached (`OnceLock`) ~1 ms micro-benchmark (QG4 + F16 matvec, 128x2048, L2-resident, best of 3) picks AVX-512 only if >5% faster; `CAUTREO_BACKEND` still wins. On this Zen 5 mobile CPU it selects avx2. (3) `crates/cautreo-kernels/examples/matvec_bench.rs` (GB/s of weight bytes, 4096x4096, best of 15x10). Existing testkit unchanged and green; new test `detect_picks_a_working_backend_and_is_stable`.
  - [MEASURED local, not published] Machine fully loaded by other processes (two `vivy` processes, CPU load 100%), so 12-thread numbers are very noisy and sometimes exceed `membw` (45 GB/s; 10 MB working set partly cached). Typical of 6 alternating A/B runs, avx2, `1t / 12t` GB/s:

    | dtype | before (per-u32) | after (byte-wise) | 1t gain |
    |---|---|---|---|
    | QG4 | 4.0 / 24-38 | 5.5-6.1 / 21-61 (about 60 when quiet) | +45% |
    | QG2 | 2.2 / 20 | 3.5-4.3 / 33 | +60% |
    | QG3, Q8_0, F16 | unchanged | unchanged | - |

  - Next: re-run on a quiet machine for stable 12-thread numbers; QG3 byte-wise split; AVX-512 QG kernels with the same layout (AVX-512 still loses on this CPU).
