# 06 — Infrastructure

| Need | Where | Notes |
|---|---|---|
| Build + unit tests | GitHub Actions (public repo: 4 vCPU / 16 GB, free) | matrix ubuntu-latest, windows-latest |
| AVX-512 correctness | Actions under Intel SDE; speed on Kaggle/Colab CPUs that have it | print CPU features in every job |
| Reference logits, PPL, learning | Kaggle (CPU 30 GB RAM, weekly GPU quota), Colab | notebooks in `notebooks/`, results JSON back to repo |
| Model weights, traces, big outputs | Google Drive (owner's 5 TB) and Hugging Face | never in git, never on the workstation SSD |
| Final speed/RAM numbers on target hardware | owner's workstation, owner runs them | cloud speed numbers are labelled as such |
| Secrets | repository secret `HF_TOKEN` only (owner sets it); no model API keys | values never appear in files or logs |

The owner already has a job dispatcher for cloud runners (plan / run / status / fetch / quota) and a
key vault on the workstation; when running on that machine use those instead of writing new ones.
Paths are in the owner's private handoff note, not in this public repo.

Data layout on Drive: `Cautreo/models/<id>/`, `Cautreo/packs/<id>/<bpw>/`, `Cautreo/traces/<teacher-sha>/`,
`Cautreo/bench/<date>/`. Every object has a `.sha256` next to it.
