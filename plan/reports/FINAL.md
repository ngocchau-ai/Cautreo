# FINAL — 2026-12-06

DONE with evidence: WS1-WS9, WS11, W12-1, W12-4 (size-only), W8-3 (code). Parity gates: granite-4.2-3b (top1 1.0), Qwen3.5-0.8B 512 pos (top1 1.0).
1M/5M long-context tests pass locally. Kernels: see PROGRESS.md for measured numbers (labelled MEASURED).

## Not finished (no result is claimed)
- W12-2/3 (BLOCKED, partial): both 3xB models packed at 3.5 linear bpw (sizes MEASURED, see W12_COMPARISON.md). Missing: the 2 other bpw settings and PPL/parity; needs repack + CPU ppl beyond one 12 h session, or a larger runner. W12-4 written size-only.
- W10-4: pure R2 refit done; model integration blocked on a per-layer activation capture hook in cautreo-models.
- W10-5: R3 adapter notebook + Rust loader not started; needs GPU runner and an adapter file contract.
- Pending first cloud runs: W8-3 llama.cpp baseline JSON, W2-8 CI on Actions, W10-3 real-model round, W4-5 real PPL.
