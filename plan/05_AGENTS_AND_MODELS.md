# 05 — Agents and models

## Roles
- Executor: Claude Code (this runbook). Spawns one subagent per work stream.
- Reviewer: Fable. Reviews `dev` -> `rust-next` batches and every `contract:` PR.
- Owner: Anh Vĩ. Only the cases in 00 "When to stop and report".

## Model routing (owner decision 2026-12-06: NO vendor model APIs)
Building Cautreo uses only Claude Code, Antigravity and their sub-agents. Do not call Alibaba/Qwen
or any other metered model API for coding, testing, reviewing, or as a teacher.
1. Sonnet (Claude Code): kernels with `unsafe`, model forward code, formats, runtime, memory, learning.
2. Hydro (Antigravity): CI, notebooks, cloud job plumbing, Python reference code.
3. Haiku-class sub-agents: tests from a spec, docs, status, file moves, simple edits.
Record per task in PROGRESS.md which agent/model did it.

## ECC workflow (Claude Code agents)
`/ecc:plan` -> `/ecc:tdd-workflow` -> `/ecc:rust-build` (on failures) -> `/ecc:rust-review` ->
`/ecc:verification-loop`; unattended: `/ecc:loop-start`, monitor `/ecc:loop-status`;
contract PRs: `/ecc:santa-loop`. Non-Claude agents follow the same order by hand.

## Never-stop mechanics
- Queue files are the single state. Any agent can resume from git alone.
- `tools/agent_loop.sh` runs a headless agent over one queue: DONE or BLOCKED, then next task;
  refuses test deletion and edits to protected paths; retries on agent failure.
- Cloud sessions expire (Actions ~6 h/job, Kaggle/Colab ~12 h): schedule re-launch, state is in git.
- A BLOCKED task never blocks its stream: take the next task whose dependencies are met.
- Watchdog: if PROGRESS.md has no new line for 3 hours while OPEN tasks exist, restart the loops.

## Security on a public repository
Agent workflows run only on `workflow_dispatch` or `schedule` on our own branches, never on
`pull_request_target` or fork PRs. Secrets are referenced by name only; never echo them.
No model API key is stored in this repository's secrets.
