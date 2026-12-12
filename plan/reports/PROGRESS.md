# Progress log (one line per task: date | task | result | model | evidence)
2026-12-06 | W8-1 | partial: schema + checker (cautreo bench CLI pending WS3) | opus | bench/schema.json, bench/check_results.py
2026-12-06 | W8-2 | script done, Kaggle run pushed (granite-4.2-3b) | opus | notebooks/ref/hf_logits.py
2026-12-06 | W8-3 | script done, not yet run | opus | notebooks/ref/llamacpp_baseline.sh
2026-12-06 | W7-1 | DONE | sonnet | crates/cautreo-teach/src/format.rs, docs/specs/TRACE_FORMAT.md (6+8k bytes/token)
2026-12-06 | W7-2 | DONE | sonnet | crates/cautreo-teach/src/verify.rs
2026-12-06 | W6-2 | DONE | sonnet | crates/nps-core/src/hash.rs
2026-12-06 | W6-1 | DONE | sonnet | crates/nps-core/src/ledger.rs (tamper tests; truncation needs verify_head)
2026-12-06 | W6-3 | DONE | sonnet | crates/nps-core/src/stats.rs, gate.rs
2026-12-06 | W4-2 | DONE | sonnet | crates/cautreo-quant (LS fit <= min/max MSE)
2026-12-06 | W4-3 | DONE | sonnet | crates/cautreo-quant pack_mixed, true bpw incl. scales
2026-12-06 | W4-1 | DONE | sonnet | notebooks/quant/qg_reference.py, bench/vectors/quant/qg_ref.json
2026-12-06 | W5-1 | DONE | sonnet | crates/cautreo-pager replay (EMA beats LRU on hot+scan synthetic)
2026-12-06 | W5-2 | DONE | sonnet | crates/cautreo-pager coact link keys
2026-12-06 | W10-1 | DONE | sonnet | crates/cautreo-learn split + guard, bench/sets/README.md
2026-12-06 | W10-2 | DONE | sonnet | crates/cautreo-learn Stats merge (1e-9)
2026-12-06 | W3-1..W3-5, W3-0 | DONE (W3-0 on synthetic model, real GGUF pending WS1) | sonnet | crates/cautreo-models, cautreo-runtime, cautreo-cli
2026-12-06 | W9-1..W9-4 | DONE | sonnet | crates/cautreo-memory, bench/results/2026-12-06_longctx_1M.json [MEASURED local: recall 200/200, overflow 0; RSS is store proxy]
2026-12-06 | W8-2 | DONE (granite-4.2-3b, Kaggle CPU, transformers 5.26.0) | opus | bench/vectors/granite-4.2-3b/
2026-12-06 | W2-1,W2-2,W2-6,W2-3,W2-5,W2-4 | DONE | sonnet | crates/cautreo-kernels (AVX2+AVX-512 parity vs scalar; local matvec far below ceiling, tuning open)
2026-12-06 | W1-1..W1-8 | DONE | sonnet | crates/cautreo-formats (43 tests; sharded safetensors not yet)
2026-12-06 | WS0 | MSRV 1.89 + newer clippy lints | opus | Cargo.toml
2026-12-06 | W3-6 | DONE (Gated DeltaNet formula [HYPOTHESIS until HF parity]) | sonnet | crates/cautreo-models/src/layers.rs
2026-12-06 | W11-1 | DONE | sonnet | crates/cautreo-server (13 contract tests)
2026-12-06 | W1-9 | DONE | sonnet | crates/cautreo-formats/src/hf.rs (HfDir)
2026-12-06 | W3-7, W2-7 | DONE (real-model parity pending Kaggle run) | sonnet | crates/cautreo-cli run/parity/cpu
2026-12-06 | W4-4 | DONE | sonnet | crates/cautreo-quant pack tool
2026-12-06 | W9-5 | DONE local (5M: single 200/200, multi-hop 98/100, RSS proxy 75MB) | sonnet | bench/results/2026-12-06_longctx_5M.json
2026-12-06 | W6-4 | DONE | sonnet | crates/cautreo-runtime/src/session.rs
2026-12-06 | W8-1 | DONE (local membw read 50.2 GB/s, not published) | sonnet | cautreo bench/membw
2026-12-06 | W11-2 | DONE (zero-dep local web UI) | sonnet | apps/desktop, docs/specs/DESKTOP_UI.md
2026-12-06 | W5-3,W5-4 | DONE (pager on/off bit-identical, synthetic) | sonnet | crates/cautreo-models/src/moe.rs
2026-12-06 | D2 gate | HF parity granite-4.2-3b BF16, 128 pos: top1 1.0, max |dlogprob| 5.0e-5 [MEASURED, Kaggle CPU] | opus | bench/results/2026-12-06_parity_granite-4.2-3b_128pos.json
2026-12-06 | W7-3 | DONE | sonnet | crates/cautreo-teach/src/record.rs, .docs sidecar
2026-12-06 | W10-3 | DONE synthetic (G on H = 0.992, KL metric); real-model round pending | sonnet | crates/cautreo-learn/src/round.rs
2026-12-06 | W4-5 | DONE code; real pack+PPL running on Kaggle | sonnet | notebooks/quant/d4_pack_ppl_kaggle.py
2026-12-06 | W8-2 | Qwen3.5-0.8B reference vectors | opus | bench/vectors/qwen3.5-0.8b
2026-12-06 | W2-9 | DONE partial: F16/Q8_0 avx2 12t ~84% of local membw; QG4 47%, QG3 33%, QG2 28% (compute-bound) [MEASURED local, noisy] | sonnet | crates/cautreo-kernels
2026-12-06 | W2-8, W11-3 | DONE locally; pending first Actions run | sonnet | .github/workflows/ci.yml, release.yml
2026-12-06 | W2-10 | DONE: QG4 1t +45%, QG2 1t +60% (12t numbers noisy, machine loaded) [MEASURED local]; detect() autoselects avx2/avx512 | sonnet | crates/cautreo-kernels
2026-12-06 | W3-8 gate | HF parity Qwen3.5-0.8B BF16, 512 pos: top1 1.0, max |dlogprob| 2.6e-5 [MEASURED, Kaggle CPU] (Gated DeltaNet hypothesis confirmed) | sonnet | bench/results/2026-12-06_parity_qwen3.5-0.8b_512pos.json
2026-12-06 | W8-2 | Ministral-3-3B reference vectors | opus | bench/vectors/ministral-3-3b
2026-12-06 | W12-1, W8-3 | DONE code (shard_pack selftest ok; llamacpp baseline script ready); cloud runs pending | sonnet | notebooks/big/shard_pack.py, notebooks/ref/llamacpp_baseline.sh
2026-12-06 | W10-4, W10-5 | BLOCKED (dependency, see ws10.md); W12-2..4 open pending cloud runs | sonnet | plan/reports/FINAL.md
2026-12-06 W12-2 partial: Qwen3.8-27B packed at 3.5 bpw (3.97 incl fixed), quality unmeasured; bench/results/2026-12-06_pack_qwen3.8-27b_3.5.json
2026-12-06 W12-3 partial/W12-4 done: granite-4.2-30b 3.5 pack measured; plan/reports/W12_COMPARISON.md
2026-12-06 W4-5/W8-3 first real runs: granite-4.2-3b ppl bf16 23.01, qg4.25 64.23, qg3.5 12627.9 (FAILS quality), llama.cpp Q4_K_M 17.76/Q3_K_M 19.46; bench/results/
2026-12-07 granite-4.2-3b linear-3.5bpw (uniform 3-bit g64): ppl 110.70 vs bf16 23.01; whole-model 3.5 unreachable (fixed embeddings)
2026-12-08 W10-6: kernel v2 CANCEL_ACKNOWLEDGED during r1_round; no R1 number; stays BLOCKED
2026-12-11 | Review | DONE: full engine & llama.cpp comparison review (MVP pre-alpha; 309 tests + clippy green; gaps: mmap, GEMM prefill, QG3/4 speed & PPL, K-quant GGUF, server real loader) | antigravity | plan/reports/REVIEW_2026-12-11.md
