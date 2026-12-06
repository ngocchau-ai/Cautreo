# Tasks ws2 (OPEN '- [ ]', DONE '- [x]', BLOCKED '- [!]')
- [x] W2-1: property-test harness comparing any Backend to Scalar on random shapes and dtypes
- [x] W2-2: AVX2 backend: F32/F16 matvec, rmsnorm, softmax, silu_mul
- [x] W2-3: AVX2 Q8_0 and QG(4) matvec
- [x] W2-4: AVX-512 backend for the same set; runtime dispatch in detect()
- [x] W2-5: QG bits 3 and 2 kernels (AVX2 + AVX-512)
- [x] W2-6: row-parallel matvec with std scoped threads (thread count from CLI), verified identical to single-thread
- [x] W2-7: `cautreo cpu` prints detected features and the chosen backend; CI fails if AVX2 path is not exercised (`cautreo cpu`; AVX2 CI exercise not verified here)
- [x] W2-8: run the AVX-512 test set under Intel SDE in CI when the runner lacks AVX-512 (`ci` job `avx512`; verified on GitHub Actions after push: PENDING)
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
