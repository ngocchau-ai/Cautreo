# Questions for the owner (only the three cases in 00)

## 2026-12-06 — Alibaba-first routing cannot start yet (not blocking; Sonnet covers)
`qwen` CLI is installed but has no auth configured ("No auth type is selected"), and `tools/models.txt` is empty.
Agents may not read the key vault on their own (the permission layer refused it). Needed from the owner:
configure Qwen Code auth (DashScope intl key) once, and list model ids in `tools/models.txt`.
