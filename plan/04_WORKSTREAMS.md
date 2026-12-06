# 04 — Work streams

Briefs: `docs/briefs/wsN.md`. Queues: `docs/tasks/wsN.md`. Paths a stream may edit:

| WS | Scope | Paths | Depends on |
|---|---|---|---|
| ws1 | formats, tokenizers, chat templates | crates/cautreo-formats | contracts |
| ws2 | kernels, threading | crates/cautreo-kernels | contracts |
| ws3 | models, runtime, sampler, CLI | crates/cautreo-models, cautreo-runtime, cautreo-cli | ws1, ws2 scalar |
| ws4 | mixed-bit quantisation | crates/cautreo-quant, notebooks/quant | ws1 |
| ws5 | MoE block, pager, link keys | crates/cautreo-pager (+ MoE module in models via PR to ws3) | ws3 |
| ws6 | nps-core, guards, zero-block stats | crates/nps-core | contracts |
| ws7 | teacher trace format, recorder, verifier | crates/cautreo-teach | contracts |
| ws8 | CI, cloud jobs, bench, reference vectors | .github (via WS0 PR), bench/, notebooks/ | ws3 |
| ws9 | memory tiers, context composer, long-context tests | crates/cautreo-memory (new) | contracts |
| ws10 | learning rounds R1-R3, held-out evaluation | crates/cautreo-teach/learn, notebooks/learn | ws3, ws7 |
| ws11 | desktop app | apps/desktop (new), crates/cautreo-server (new) | ws3 |
| ws12 | ~3xB models | bench/, notebooks/big | ws4, ws8 |

The coordinator (WS0) owns: `plan/`, `AGENTS.md`, `tools/`, `.github/`, contracts, `dev` -> `rust-next`
merges. Reference for porting ideas: the C11 engine on `main` (`src/gguf`, `src/tokenizer`,
`src/streaming`, `src/wvs`). Read it; do not transliterate code that fails the Rust gates.
