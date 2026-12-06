# Handoff: Cautreo (Rust) project state, 2026-12-06

For the coordinator/agents of the standalone "91sLab Cautreo" project. Read this, then `AGENTS.md`.

## What this is
Rust rewrite of Cautreo on branch `rust-next`. `main` still holds the C11 engine v0.10.0 (MIT),
kept as reference (GGUF reader, BPE tokenizer, SSD expert streaming). Rust becomes `main` at v0.1.

## Owner goals (priority order, set 2026-12-06)
A. Accuracy of deeply compressed models improves and KEEPS improving (teacher traces from 8/16-bit runs,
   shareable; NPS core measures and rolls back regressions). This is the main goal, not speed.
B. Speed reaches the device ceiling (memory-bandwidth bound) or slightly better.
C. Multi-million-token tasks without context overflow: memory architecture built for AI models.
D. Desktop app with UI (Windows + Linux first).
E. After <=8B models: deep-compress ~3xB models of the same architectures, at least 2 families.
Also: mixed ~3.5 true bits/weight, dense -> tiny MoE, deeper MoE split with expert link keys,
heat-based weight loading, context-overflow guard, neuron / zero-state freezing.

## State
- Scaffold: 10 crates, contracts, scalar reference kernels, EMA pager policy, context guard,
  bit allocator. `tools/gate.sh` green; CI green on ubuntu-latest and windows-latest.
- Task queues: `docs/tasks/ws*.md` (35 open tasks). Briefs: `docs/briefs/`.
- Loop runner: `tools/agent_loop.sh` (syntax-checked only; not yet run with a real agent).
- Not started: everything in the queues, `cautreo-memory` crate (goal C), learning loop (goal A),
  desktop app (goal D).

## Decisions already made by the owner
- Timeline in days/weeks, many agents in parallel; coordinator reviews, does not build alone.
- Windows + Linux x86-64 first; own kernels; other devices via community PRs.
- No vendor model APIs for building Cautreo (owner, 2026-12-06 16:12). Agents: Claude Code (Sonnet),
  Antigravity (Hydro) and their sub-agents.
  ECC workflow for Claude Code agents. No agent stops until its queue is empty.
- Heavy work on cloud runners (GitHub Actions, Kaggle, Colab, Hugging Face); model data and results
  on Google Drive, not on the workstation. Downloading open models <= 8B on cloud runners: approved.
- Public from day one, labelled pre-alpha. Public name: 91sLab - Công ty TNHH 199X Ngọc Châu.
- Licence: MIT OR Apache-2.0 (owner chose to stay permissive, 2026-12-06), same family as the C11 `main` (MIT).

## Open items for the owner
1. Repository secret `HF_TOKEN` for model downloads on Actions (value from the owner's vault).
2. Which ~3xB models (2 families) for goal E.

## Gates (short)
Parity vs Hugging Face logits (top-1 >= 99% on 512 tokens, float weights); SIMD equals scalar within
tolerance; compression reported in TRUE bits/weight including scales; speed vs measured memory
bandwidth ceiling (>= 85%); learning judged only on a held-out set, monotone over >= 3 rounds.
