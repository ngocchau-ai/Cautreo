# FINAL (interim) — 2026-12-06

DONE with evidence: WS1-WS9, WS11, W12-1, W8-3 (code). Parity gates: granite-4.2-3b (top1 1.0), Qwen3.5-0.8B 512 pos (top1 1.0).
1M/5M long-context tests pass locally. Kernels: see PROGRESS.md for measured numbers (labelled MEASURED).

## Not finished (no result is claimed)
- W12-2/3/4: need multi-hour Kaggle runs on Qwen3.8-27B and granite-4.2-30b via notebooks/big/shard_pack.py
  + notebooks/quant/d4_pack_ppl_kaggle.py. Risk: ppl over 32768 tokens on 4 vCPU may exceed the 12 h session; lower MAX_TOKENS
  and record the budget. Engine parity for these two architectures is unmeasured.
- W10-4: pure R2 refit done; model integration blocked on a per-layer activation capture hook in cautreo-models.
- W10-5: R3 adapter notebook + Rust loader not started; needs GPU runner and an adapter file contract.
- Pending first cloud runs: W8-3 llama.cpp baseline JSON, W2-8 CI on Actions, W10-3 real-model round, W4-5 real PPL.
