# Tasks ws2 (OPEN '- [ ]', DONE '- [x]', BLOCKED '- [!]')
- [ ] W2-1: property-test harness comparing any Backend to Scalar on random shapes and dtypes
- [ ] W2-2: AVX2 backend: F32/F16 matvec, rmsnorm, softmax, silu_mul
- [ ] W2-3: AVX2 Q8_0 and QG(4) matvec
- [ ] W2-4: AVX-512 backend for the same set; runtime dispatch in detect()
- [ ] W2-5: QG bits 3 and 2 kernels (AVX2 + AVX-512)
- [ ] W2-6: row-parallel matvec with std scoped threads (thread count from CLI), verified identical to single-thread
- [ ] W2-7: `cautreo cpu` prints detected features and the chosen backend; CI fails if AVX2 path is not exercised
- [ ] W2-8: run the AVX-512 test set under Intel SDE in CI when the runner lacks AVX-512
