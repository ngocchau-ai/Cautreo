# FINAL — 2026-12-06

DONE with evidence: WS1-WS9, WS11, W12-1, W12-4 (size-only), W8-3 (code). Parity gates: granite-4.2-3b (top1 1.0), Qwen3.5-0.8B 512 pos (top1 1.0).
1M/5M long-context tests pass locally. Kernels: see PROGRESS.md for measured numbers (labelled MEASURED).

## Not finished (no result is claimed)
- W12-2/3 (BLOCKED, partial): both 3xB models packed at 3.5 linear bpw (sizes MEASURED, see W12_COMPARISON.md). Missing: the 2 other bpw settings and PPL/parity; needs repack + CPU ppl beyond one 12 h session, or a larger runner. W12-4 written size-only.
- W10-4: pure R2 refit done; model integration blocked on a per-layer activation capture hook in cautreo-models.
- W10-5: R3 adapter notebook + Rust loader not started; needs GPU runner and an adapter file contract.
- W10-6 (BLOCKED, no result yet): R1 round on the real 3.5-bit student launched on Kaggle (kernel vinguynvn/cautreo-w10-6-r1-granite-3b v2); teacher trace recorded, R1 step unfinished at the time of writing. 3.5-bit quality is therefore unimproved and unproven.
- W2-8: AVX-512 verified natively on the Actions runner; the Intel SDE fallback path is not exercised.

## Measured quality result (important, negative)
granite-4.2-3b, wikitext-2 test, ctx 512, 8192 tokens (cautreo ppl): BF16 23.01 | QG 4.25 bpw 64.23 | QG 3.5 bpw 12627.9.
llama.cpp reference (different protocol, 32768 tokens): Q4_K_M 17.76 @4.91 bpw, Q3_K_M 19.46 @4.01 bpw.
So the current mixed-bit QG pack without learned correction does NOT hold quality at 3.5 bpw whole-model (collapse) and is
behind llama.cpp k-quants at about 4 bpw.

Diagnosis (VERIFIED from the pack tool error): on granite-4.2-3b the fixed embedding tables take 1.195 bpw of a whole-model 3.5 bpw
budget, leaving 2.18 payload bits for linear layers, so the pack falls into 2/3-bit blocks and collapses. A whole-model 3.5 target is
not meaningful on small models with large vocab tables; the linear-layer target (`--linear-bpw`) is.

Second attempt (linear payload 3.0 bit = 3.5 linear bpw, uniform 3-bit g64, whole-model 4.20 bpw; same text/budget):
PPL 110.70 vs BF16 23.01 (bench/results/2026-12-06_ppl_granite-4.2-3b-lin3_*.json). Better than the collapse, still ~4.8x BF16 and
well behind llama.cpp Q3_K_M (19.46 at 4.01 bpw, different protocol). Plain group quantisation alone is not enough at 3.5 linear bpw;
learned correction (W10 R1/R2) and smarter bit allocation are the remaining levers, both unmeasured on a real model.
