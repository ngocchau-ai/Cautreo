# Running a Qwen4-35B-A3B 1-bit file next to the 4-bit one: what the gap actually costs

*18 December 2026 · 91sLab (Ngoc Chau Co., Ltd., Vietnam) · all numbers [MEASURED] unless tagged*

We took the same Qwen4-35B-A3B model in two quantizations, measured both with the same
harness on the same laptop, and wrote down the losses before we looked at the wins.

**Hardware:** i5-12450H, 8C/12T, AVX2/FMA/F16C, no AVX-512, 32 GB RAM, no GPU, Windows.
Measured memory bandwidth ceiling: 34.2–36.1 GB/s across 4/8/12 threads.
**Harness:** llama.cpp b13435 (CPU only), llama-perplexity + llama-bench. Context 512,
4 chunks of a Vietnamese corpus built from our own lab docs, 8 threads.

## The table

| | `UD-Q3_K_XL` | `UD-IQ1_S` | ratio |
|---|---|---|---|
| file size | 30.87 GB | 21.27 GB | 1.45x smaller |
| PPL (VI corpus, ctx 512) | 4.4989 ±0.352 | 4.8384 ±0.383 | +7.5% worse |
| KL vs the 4-bit file | — | 0.1821 ±0.0109 | — |
| top-1 token agreement | 100% (reference) | 84.12% ±1.15 | — |
| prefill tok/s | 29.10 | 41.58 | 1.43x |
| decode tok/s | 8.67 | 12.46 | 1.44x |

Read that last column honestly: **we shrank the file 1.45x and gained 1.44x in speed.**
Compression bought memory, not speed. That is the whole finding.

## Why that happens, and how we know

Thread scaling on the 1-bit file (same machine, same flags):

| threads | prefill tok/s | decode tok/s |
|---|---|---|
| 4 | 39.45 | 11.61 |
| 8 | 42.63 | 12.45 |
| 12 | 44.32 | 12.69 |

4 → 12 threads is 1.09x on decode. `mmap` vs `mmap+mlock` differs by 3% (12.26 vs 12.69),
so it is not paging. The 4-bit file over the same range does 4.25 → 9.13 tok/s (2.15x), so
the 4-bit path is still compute-bound while the 1-bit path is already sitting on the memory
wall.

Simple arithmetic from there: 34.2 GB/s ÷ 11.61 tok/s ≈ **2.9 GB read per token**
[ESTIMATE from measured numbers]. The active slice of a ~1-bit MoE this size should be in
the 0.56–0.76 GB/token range [ESTIMATE]. That leaves the engine reading **4–5x more bytes
per token than it needs**. So the next 3x is not more threads and not a faster kernel — it
is the expert/PLE load path. We are now measuring byte-per-token as a first-class metric.

## The losses, before anyone asks

- **Our own engine is not the winner here.** Cautreo's Rust engine, same machine, same
  0.5B Q8_0 file at 8 threads: 25.32 tok/s decode vs llama.cpp's 65.78 — **0.385x, i.e.
  2.6x slower**. It does read cleanly (527 MB/token = 0.78x the 676 MB file), but it is slow.
- **Cautreo cannot load this 35B file yet.** Its GGUF reader has no block/dequant for
  IQ4_NL(20), IQ3_S(21), IQ4_XS(23); 81 of the 911 tensors get dropped and `token_embd.weight`
  is one of them. So the 35B comparison above is llama.cpp only.
- **C11 server doesn't build** at commit 37154b4 (`src/server/server.c:517`, `client_alive`
  was removed in that commit). `make test` is 37/37 green. Rust engine: 1 failing test
  (`attention.rs:555`, f32 vs f64 reference, >1e-5) on GNU.
- **No task-accuracy number here.** PPL, KL and top-1 agreement are all we have. Same-token
  agreement of 84% is not the same as "answers are as good".
- **4 chunks of context.** The ± is across chunks, not a confidence interval over a dataset.
- **One machine, one CPU family.** No ARM, no GPU, no second box.
- **Parameter counts don't reconcile.** The file is named 35B-A3B and our llama-bench log
  reports `n_params = 56,376,690,560` for the Q3_K_XL file. We don't have an explanation yet,
  so we quote file sizes and do not derive anything from parameter count.

## What's next (24h)

Measure bytes-per-token on the expert load path and publish the same table again with
batch=2 and batch=4. Target is 86.7 tok/s (10x the 8.67 baseline) on this exact laptop —
arithmetic says it needs ~0.56 GB/token and two concurrent sessions, not more cores.

Raw JSON for every row above: https://huggingface.co/datasets/ngocchau-ai/cautreo-measurements
(or `departments/measurements/` in the repo).

*Reproduce / argue: numbers, commit hash, flags and the uncomfortable parts are all in the
linked JSON. If a number here looks wrong, we want the correction more than the compliment.*
