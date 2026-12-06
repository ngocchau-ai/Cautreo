# Rules for every agent (human or AI) working in this repo

Coordinator and reviewer: Fable (WS0). Owner: Anh Vĩ, 91sLab.

## Hard rules
1. Work only inside your work stream's crates (see `docs/briefs/`). Shared contracts
   (`pub trait`, `pub struct` marked CONTRACT) change only through a `contract:` PR reviewed by WS0.
2. Branch `ws<N>/<topic>`; small commits; never push to `main` directly.
3. Every change passes `tools/gate.sh` (fmt, clippy -D warnings, tests) before commit.
4. Every number in docs or PR text carries an evidence label: [MEASURED] with a JSON under
   `bench/results/`, [IMPLEMENTED] (tests pass, no end-to-end number), [DESIGN], [HYPOTHESIS].
5. The scalar backend is the reference. SIMD code must match it within the tolerance in the brief.
6. No secrets, API keys, model weights, traces or private data in git. Weights and big data live
   on Google Drive / Hugging Face, never on the workstation SSD.
7. Nothing from the private Vivy repo is copied verbatim: read, then rewrite against these
   contracts. Never bring Vivy core, audit keys or hidden eval sets.
8. Downloads on Anh Vĩ's workstation, pushes to public remotes and deletions need his approval.
9. New dependencies need WS0 approval (licence must be Apache-2.0/MIT/BSD compatible).

## Never stop silently
Agents run under `tools/agent_loop.sh`. A task ends only as DONE (gate green, pushed) or BLOCKED
(3 failed attempts, reason written in the task file). After BLOCKED, take the next task. The loop
exits only when the queue has no OPEN task. Quota or session limits: rotate model, then resume.

## Workflow (ECC)
Claude Code agents use the ECC plugin for the whole cycle: `/ecc:plan` -> `/ecc:tdd-workflow` ->
`/ecc:rust-build` on failures -> `/ecc:rust-review` -> `/ecc:verification-loop` before PR;
`/ecc:loop-start` + `/ecc:loop-status` for unattended runs; `/ecc:santa-loop` for contract PRs.
Other agents follow the same order: plan, test first, implement, gate, self-review, PR.

## Models (priority)
1. Alibaba Model Studio (intl endpoint, free quota per model, stop-at-quota enabled): rotate
   through the coder / max / plus models listed in `tools/models.txt`.
2. Sonnet (Claude Code) for kernels, model code and anything a Qwen model failed twice.
3. Hydro (Antigravity) for CI, notebooks, Python reference code.
Review of every PR: Fable.
