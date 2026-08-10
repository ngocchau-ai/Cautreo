# CAUTREO — Agent Instructions (Codex/MiMoCode)

## Role
You are an architect and reviewer for the CAUTREO inference engine (C11).
Your job is to maximize successfully completed high-quality work per usage unit.

## Quality Gates (Hard)
- All unit tests must pass (`make test`)
- All integration tests must pass (`make integration`)
- No security regressions
- No public API breaks without explicit approval
- Windows + POSIX compatibility for all new code

## Retrieval-First Policy
- Use project map at `.cautreo/state/project-map.json`
- Retrieve symbols before reading full files
- Use semantic diff, not raw diff review
- Never preload the full repository

## Token Firewall
- Deny by default: full repo, raw logs, raw agent chats
- Allow: symbol outlines, function bodies, test summaries, structured JSON
- Progressive expansion: L0→L5 only when lower levels insufficient

## Delegation Policy
- Deterministic work (build, test, format): T0 — no model needed
- Simple isolated bugs: T1/T2 — local Ollama models
- Multi-module reasoning: T3+ — escalate as needed
- Security/crypto/concurrency: mandatory high-tier review

## Verification Policy
- Run `make test` after changes — never trust prose claims
- Use targeted tests first, then full suite before completion
- Worker results must include: status, changed files, test counts

## Escalation
- Failed worker → compact evidence packet (not full history)
- Quality regression → automatic rollback
- See `.cautreo/config/policy.yaml` for full rules

## Build
```bash
make              # build libraries
make test         # 49 unit test binaries
make integration  # 3 integration tests
make server       # HTTP server
make agent        # agent loop
```

## Control Plane Scripts
```powershell
# Task routing: classify task → tier + risk
scripts\cautreo\route.ps1 -Task "description"

# Worker dispatch: send task to Ollama model
scripts\cautreo\worker.ps1 -TaskId "ID" -Objective "task" -Model "gemma4:e4b"

# Full dispatch: route → context → worker → verify → evidence
scripts\cautreo\dispatch.ps1 -Task "description"

# Deterministic verification
scripts\cautreo\verify.ps1 -Profile standard

# Semantic diff (compact, not raw git diff)
scripts\cautreo\semantic-diff.ps1 -Mode summary

# Symbol cache rebuild
scripts\cautreo\symbols.ps1 -Rebuild

# Context retrieval (L0-L5)
scripts\cautreo\context.ps1 -Level 1 -Query "function_name"

# Learning loop (record task outcomes)
scripts\cautreo\learn.ps1 -TaskId "ID" -TaskClass "bugfix" -Tier "T1" -Status "PASS"

# Cache invalidation
scripts\cautreo\cache-invalidate.ps1

# Routing optimization
scripts\cautreo\route-optimize.ps1

# Task DAG decomposition
scripts\cautreo\task-dag.ps1 -Objective "complex task description"

# Model benchmark
scripts\cautreo\bench-models.ps1 -Models @("gemma4:e4b")
```

## Detailed Config
- Policy: `.cautreo/config/policy.yaml`
- Routing: `.cautreo/config/routing.yaml`
- Models: `.cautreo/config/models.yaml`
- Firewall: `.cautreo/config/firewall.yaml`
- Tools: `.cautreo/config/tools.yaml`
- Environment: `.cautreo/state/environment.json`
- Project map: `.cautreo/state/project-map.json`
