# 05 — Agents and models

## Roles
- Executor: Claude Code (this runbook). Spawns one subagent per work stream.
- Reviewer: Fable. Reviews `dev` -> `rust-next` batches and every `contract:` PR.
- Owner: Anh Vĩ. Only the cases in 00 "When to stop and report".

## Model routing (owner's priority)
1. Alibaba Model Studio (OpenAI-compatible, international endpoint; free quota per model, stops at
   quota). Use for: tests, docs, format parsers, Python reference code, second-opinion review,
   bulk refactors. Rotate to the next model id in `tools/models.txt` when one is exhausted.
2. Sonnet: kernels with `unsafe`, model forward code, anything a Qwen model failed twice.
3. Hydro (Antigravity): CI, notebooks, cloud job plumbing.
4. Haiku-class: status, file moves, changelog, simple edits.
Record per task in PROGRESS.md which model did it and the tokens used; after D1 recompute whether the
free quota lasts the week and note the result in `plan/reports/QUOTA.md`.

## ECC workflow (Claude Code agents)
`/ecc:plan` -> `/ecc:tdd-workflow` -> `/ecc:rust-build` (on failures) -> `/ecc:rust-review` ->
`/ecc:verification-loop`; unattended: `/ecc:loop-start`, monitor `/ecc:loop-status`;
contract PRs: `/ecc:santa-loop`. Non-Claude agents follow the same order by hand.

## Never-stop mechanics
- Queue files are the single state. Any agent can resume from git alone.
- `tools/agent_loop.sh` runs a headless agent over one queue: DONE or BLOCKED, then next task;
  refuses test deletion and edits to protected paths; rotates models on agent failure.
- Cloud sessions expire (Actions ~6 h/job, Kaggle/Colab ~12 h): schedule re-launch, state is in git.
- A BLOCKED task never blocks its stream: take the next task whose dependencies are met.
- Watchdog: if PROGRESS.md has no new line for 3 hours while OPEN tasks exist, restart the loops.

## Security on a public repository
Agent workflows run only on `workflow_dispatch` or `schedule` on our own branches, never on
`pull_request_target` or fork PRs. Secrets are referenced by name only; never echo them.
Use a dedicated API key for CI that the owner can revoke without touching other projects.
