# 00 — Start here (executor runbook)

Owner: Anh Vĩ, 91sLab - Công ty TNHH 199X Ngọc Châu. Plan author and final reviewer: Fable.
Branch: `rust-next`. Integration branch: `dev` (create from `rust-next` on first run).

## Your job
Execute `plan/03_SCHEDULE.md` by draining the task queues in `docs/tasks/ws*.md`, in the order and
with the parallelism given there, until every task is `[x]` DONE or `[!]` BLOCKED with a reason.
Then write `plan/reports/FINAL.md`. You do not stop for confirmation between tasks.

## Loop (per task)
1. Pick the next OPEN task whose dependencies (see schedule) are DONE.
2. Read the work stream brief `docs/briefs/wsN.md` and the contracts it names.
3. Plan briefly (`/ecc:plan` for tasks touching > 2 files). Write tests first (`/ecc:tdd-workflow`).
4. Implement inside the work stream's paths only.
5. Run `tools/gate.sh`. On failure fix (`/ecc:rust-build`) and retry, at most 3 attempts.
6. Self-review (`/ecc:rust-review`); for any `unsafe` add a `// SAFETY:` comment and a scalar-parity test.
7. Commit on `ws<N>/<task-id>`, push, open a PR into `dev`, merge when CI is green.
8. Mark the task `[x]` (or `[!] ... :: reason` after 3 failed attempts) in the queue file, commit.
9. Append one line to `plan/reports/PROGRESS.md`: date, task id, result, evidence path.

## Parallelism
Run independent work streams as parallel subagents (one subagent = one work stream = one branch).
Chain that must stay serial: WS1 -> WS3 -> WS8 bench. Everything else is parallel from day 1.
Routing: see `plan/05_AGENTS_AND_MODELS.md` (no vendor model APIs; Sonnet for kernels and model
code, Haiku-class for bulk/simple work).

## Hard limits (never cross; mark BLOCKED instead)
- No secrets in git or logs. Keys come only from the owner's vault / repository secrets.
- No downloads onto the owner's workstation, no deletions there. Cloud runners may download open
  models <= 8B (approved). Models > 8B: only the two ~3xB models named in `plan/03_SCHEDULE.md` week 2,
  on cloud runners.
- Never weaken `tools/gate.sh`, CI, reference vectors, or delete tests to get green.
- Never change a CONTRACT item without a `contract:` PR that records why in `plan/reports/CONTRACTS.md`.
- Never publish a number without a JSON under `bench/results/` produced by a committed script.
- `main` (C11 engine) is read-only reference. Never push to `main`.
- Nothing from the private Vivy repository is copied in.

## When to stop and report to the owner (the only cases)
1. A week-level gate in `plan/01_GOALS_AND_GATES.md` fails twice with different approaches.
2. A hard limit above blocks the critical chain.
3. Money would be spent (paid runners), or a task seems to need a vendor model API (not allowed).
Write the question in `plan/reports/NEEDS_OWNER.md` and continue with other work streams.

## Files
01 goals and gates · 02 architecture · 03 schedule · 04 work streams · 05 agents and models ·
06 infrastructure · 07 risks · 08 evidence and benchmarks · TOM_TAT_VI (Vietnamese summary)
