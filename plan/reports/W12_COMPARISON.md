# W12-4 — 3xB shard packs, size comparison (quality NOT measured)

Source: bench/results/2026-12-06_pack_qwen3.8-27b_3.5.json, 2026-12-06_pack_granite-4.2-30b_3.5.json
(script notebooks/big/collect_pack_result.py; packs by notebooks/big/shard_pack.py, commit 145fb8c, Kaggle CPU kernels).
Allocation is per shard (each shard meets 3.5 payload bpw on its own), which differs from one global pack.

| model | shards | total GB | true bpw (all) | linear-only bpw | fixed tensors GB |
|---|---|---|---|---|---|
| Qwen3.8-27B | 18 | 13.36 | 3.974 | 3.504 | 2.71 (embed + lm_head Q8_0, untied) |
| granite-4.2-30b | 11 | 13.32 | 3.641 | 3.505 | 0.88 |

Findings (MEASURED): both fit ~13.3 GB at a 3.5 linear target; the fixed embedding tables decide the
whole-model bpw (Qwen 0.47 bpw above linear, granite 0.14). Shard-by-shard packing worked end to end on a
free CPU runner (~2 h each) with no OOM.

NOT measured: PPL, parity, decode speed on either model. No quality claim is made.

Recommendation (per family, provisional): Granite is the cheaper family to hold at a given whole-model bpw
because its fixed tensors are small; Qwen needs a lower embedding precision (Q4-class) to approach 3.5 whole-model.
Both need a PPL run before any shipping decision; that run needs a larger runner (see W12-2/3 BLOCKED reasons).
