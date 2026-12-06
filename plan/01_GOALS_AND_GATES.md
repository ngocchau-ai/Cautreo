# 01 — Goals and gates

Priority order (owner, 2026-12-06). Speed is NOT the main goal.

| # | Goal | Gate (how it is judged) |
|---|---|---|
| A | Accuracy of deeply compressed models improves and keeps improving | Gap closure G = (M_before - M_after) / (M_before - M_teacher) on a HELD-OUT set never used for learning, M = perplexity (and task accuracy on GSM8K/MMLU subsets). Required: G > 0 after round 1 and non-decreasing over >= 3 consecutive rounds; a round that regresses is rolled back automatically by nps-core |
| B | Speed at the device ceiling | tok/s >= 85% of ceiling, ceiling = measured memory bandwidth (GB/s, own stream benchmark on that machine) / bytes that must be read per token. Beating the ceiling is only claimed via fewer bytes per token (MoE, zero-block skip, lower bits) |
| C | Multi-million-token tasks without overflow | Synthetic task of 1M and 5M tokens with facts planted at random positions: zero overflow errors, peak RSS under a fixed cap, recall rate measured and published |
| D | Desktop app with UI | Installs and runs on Windows and Linux: pick model, chat, live tok/s + RAM + ledger view |
| E | ~3xB models, >= 2 families, deep-compressed | Same pipeline as <= 8B with no architecture-specific code added; report per family which compression setting is best |

Supporting goals: formats GGUF + safetensors; mixed precision ~3.5 TRUE bits/weight (scales
included); dense -> tiny MoE (research); deeper MoE split + expert link keys; heat-based loading;
neuron / zero-state freezing; teacher traces shareable between users.

## Engineering gates (every PR)
- `tools/gate.sh` green on Linux and Windows.
- Parity: float weights vs Hugging Face reference, top-1 agreement >= 99% over 512 tokens.
- SIMD vs scalar: rel err <= 1e-5 (float), <= 1e-4 (quantised).
- Pager on/off: logits bit-identical.
- Ledger: flipping any byte makes `verify()` fail.
- Context: never truncates silently; every eviction is logged.

## Week gates
- W1 (13/12): three model families <= 8B run end to end; one mixed 3.5-bit pack with measured PPL;
  learning round 1 with G reported; memory v0 passes the 1M-token test; v0.1-rc tagged on `dev`.
- W2 (20/12): two ~3xB models compressed and evaluated; learning rounds 2-3; desktop app builds on
  both OSes; 5M-token test; all numbers reproducible by one command each.

## Evidence labels (mandatory in every doc and PR)
[MEASURED] JSON exists · [IMPLEMENTED] tests pass, no end-to-end number · [DESIGN] · [HYPOTHESIS]
