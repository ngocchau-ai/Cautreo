# Tasks ws8 (OPEN '- [ ]', DONE '- [x]', BLOCKED '- [!]')
- [x] W8-1: bench JSON schema + `cautreo bench` skeleton (tok/s, peak RSS)
- [x] W8-2: notebook: HF reference logits dump for one model into bench/vectors format
- [x] W8-3: notebook: llama.cpp baseline on the same runner, same JSON schema :: notebooks/ref/llamacpp_baseline.sh (also driven by d4 LLAMACPP=1); first cloud run done 2026-12-06 (granite-4.2-3b: Q4_K_M ppl 17.76 @4.91 bpw, Q3_K_M 19.46 @4.01 bpw; bench/results/2026-12-06_llamacpp_*.json). Protocol differs from cautreo ppl, so values are a reference, not a like-for-like comparison
