# CAUTREO Control Plane

Token-optimization infrastructure for Codex/MiMoCode workload management.

## Structure

```
.cautreo/
├── state/          # Environment, project map, decisions
├── config/         # Policy, routing, models, tools
│   ├── stable/     # Rollback-safe configs
│   └── experimental/ # Active experiments
├── cache/          # Symbols, context, evidence (gitignored)
├── tasks/          # Task queue/active/complete
├── benchmarks/     # Baseline, optimized, reports
└── adapters/       # Local/external/tool adapters
```

## Quick Reference

- **Environment**: `state/environment.json` — toolchain, models, build info
- **Project Map**: `state/project-map.json` — modules, interfaces, risk zones
- **Policy**: `config/policy.yaml` — context budgets, quality gates
- **Routing**: `config/routing.yaml` — task→tier routing rules
- **Models**: `config/models.yaml` — available worker models

## Principles

1. Retrieval on demand, not preloading
2. Deterministic verification before model escalation
3. Structured evidence packets, not raw logs
4. Quality is a hard gate, never traded for efficiency
