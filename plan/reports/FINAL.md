# FINAL — 2026-12-06

DONE with evidence: WS1-WS9, WS11, W12-1, W12-4 (size-only), W8-3 (code). Parity gates: granite-4.2-3b (top1 1.0), Qwen3.5-0.8B 512 pos (top1 1.0).
1M/5M long-context tests pass locally. Kernels: see PROGRESS.md for measured numbers (labelled MEASURED).

## Not finished (no result is claimed)
- W12-2/3 (BLOCKED, partial): both 3xB models packed at 3.5 linear bpw (sizes MEASURED, see W12_COMPARISON.md). Missing: the 2 other bpw settings and PPL/parity; needs repack + CPU ppl beyond one 12 h session, or a larger runner. W12-4 written size-only.
- W10-4: pure R2 refit done; model integration blocked on a per-layer activation capture hook in cautreo-models.
- W10-5: R3 adapter notebook + Rust loader not started; needs GPU runner and an adapter file contract.
- Pending first cloud runs: W2-8 CI on Actions, W10-3 real-model round (R1/R2 on the real 3.5-bit student).

## Measured quality result (important, negative)
granite-4.2-3b, wikitext-2 test, ctx 512, 8192 tokens (cautreo ppl): BF16 23.01 | QG 4.25 bpw 64.23 | QG 3.5 bpw 12627.9.
llama.cpp reference (different protocol, 32768 tokens): Q4_K_M 17.76 @4.91 bpw, Q3_K_M 19.46 @4.01 bpw.
So the current mixed-bit QG pack without learned correction does NOT hold quality at 3.5 bpw (collapse) and is clearly
behind llama.cpp k-quants at about 4 bpw. This is the case the learned correction (W10 R1/R2) is meant to address; its real-model
run is not done. No 3.5-bit quality claim can be made. Likely causes to investigate (unverified): weight-only sensitivity,
2-bit blocks in the mix, RMS-sensitive layers; check per-tensor bits in bench/pack_reports/2026-12-06_pack_granite-4.2-3b_3.5.json.
