# Rules for every agent (human or AI) working in this repo

Coordinator and reviewer: Fable (WS0). Owner: Anh Vĩ, 91sLab.

## Hard rules
1. Work only inside your work stream's crates (see `docs/briefs/`). Shared contracts
   (`pub trait`, `pub struct` marked CONTRACT) change only through a `contract:` PR reviewed by WS0.
2. Branch `ws<N>/<topic>`; small commits. Agents push to their branch and open a PR into `dev`.
   `dev` merges automatically when CI is green AND the PR touches only that work stream's paths.
   `main` moves only when WS0 (Fable) reviews a `dev` batch (at least daily) or a `contract:` PR.
3. Every change passes `tools/gate.sh` (fmt, clippy -D warnings, tests) before commit.
4. Every number in docs or PR text carries an evidence label: [MEASURED] with a JSON under
   `bench/results/`, [IMPLEMENTED] (tests pass, no end-to-end number), [DESIGN], [HYPOTHESIS].
5. The scalar backend is the reference. SIMD code must match it within the tolerance in the brief.
6. No secrets, API keys, model weights, traces or private data in git. Weights and big data live
   on Google Drive / Hugging Face, never on the workstation SSD.
7. Nothing from the private Vivy repo is copied verbatim: read, then rewrite against these
   contracts. Never bring Vivy core, audit keys or hidden eval sets.
8. Downloads on Anh Vĩ's workstation, pushes to public remotes and deletions need his approval.
9. New dependencies need WS0 approval (licence must be MIT/Apache-2.0/BSD compatible).

## Independence (why work streams do not wait for each other)
Only WS1 -> WS3 -> bench is a chain. WS2 tests against scalar; WS4, WS5, WS6, WS7 are pure
crates with synthetic-data tests and start on day 1. Integration happens on D5-D6.

## Priorities (owner, 2026-12-06) and cut order
Main goal is accuracy that keeps improving, not speed. See `docs/HANDOFF.md` goals A-E.
MUST (week 1, models <= 8B): GGUF + safetensors load, generic decoder, AVX2, 3 model families,
mixed-bit pack with measured PPL at true bpw, teacher trace recorder + learning round 1 judged on a
held-out set, context guard + memory v0, heat pager on one MoE, ledger.
WEEK 2: ~3xB models from 2 families, learning rounds 2-3, desktop app, multi-million-token test.
STRETCH: AVX-512, 5+ families, HF Space demo. RESEARCH: dense->MoE, deep expert splitting.
Speed gate: >= 85% of the measured memory-bandwidth ceiling of the machine; llama.cpp is reference only.

## Never stop silently
Agents run under `tools/agent_loop.sh`. A task ends only as DONE (gate green, pushed) or BLOCKED
(3 failed attempts, reason written in the task file). After BLOCKED, take the next task. The loop
exits only when the queue has no OPEN task. Session limits: resume from git state.

## Workflow (ECC)
Claude Code agents use the ECC plugin for the whole cycle: `/ecc:plan` -> `/ecc:tdd-workflow` ->
`/ecc:rust-build` on failures -> `/ecc:rust-review` -> `/ecc:verification-loop` before PR;
`/ecc:loop-start` + `/ecc:loop-status` for unattended runs; `/ecc:santa-loop` for contract PRs.
Other agents follow the same order: plan, test first, implement, gate, self-review, PR.

## Models (owner decision 2026-12-06: NO vendor model APIs for building Cautreo)
Do not call Alibaba/Qwen or any other metered model API to write, test or review this project.
1. Sonnet (Claude Code) and its sub-agents: kernels, model code, formats, tests.
2. Hydro (Antigravity) and its sub-agents: CI, notebooks, Python reference code.
3. Haiku-class sub-agents: bulk and simple work.
Review of `dev` -> `rust-next` batches and contract PRs: Fable.
