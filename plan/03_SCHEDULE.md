# 03 — Schedule (06/12 -> 20/12/2026)

Serial chain: WS1 formats -> WS3 models/runtime -> WS8 bench. All other streams run in parallel
from D1 against synthetic data and the contracts. D5-D6 are integration days. D7 is buffer.

## Week 1 — models <= 8B
| Day | Serial chain | Parallel streams | Gate at end of day |
|---|---|---|---|
| D0 Sun 06/12 | scaffold, contracts, queues (DONE) | — | 10 tests, CI green [MEASURED] |
| D1 Mon 07/12 | W1-1..3, W3-0 walking skeleton | W2-1,2 · W4-1 · W6-1 · W7-1 · W8-1,2 · W9-1 | synthetic model generates text via CLI |
| D2 Tue 08/12 | W1-5, W3-1..3 on Qwen 0.6B-class F16 | W2-3,6 · W4-2 · W5-1 · W10-1 | HF parity >= 99% top-1 |
| D3 Wed 09/12 | W1-6..8, two more families | W2-4,7,8 · W4-3 · W5-2 · W9-2 | 3 families run; SIMD == scalar |
| D4 Thu 10/12 | W8-3 bench + bandwidth ceiling | W4 first 3.5-bit pack + PPL · W10-2 | true-bpw PPL table; speed vs ceiling |
| D5 Fri 11/12 | integrate MoE + pager | W6-3 · W7-2 · W10-3 round 1 · W9-3 | pager on/off identical; G reported |
| D6 Sat 12/12 | integrate ledger + context + traces in session | W9-4 1M-token test · docs | tamper detected; 1M test passes |
| D7 Sun 13/12 | buffer, fixes, tag v0.1-rc | grant evidence pack | W1 week gate |

## Week 2 — ~3xB models, learning, desktop
| Day | Work |
|---|---|
| D8-D9 14-15/12 | W12-1,2: shard-by-shard compression of 3xB model #1 (Qwen family) on a 30 GB-RAM runner; W11-1 desktop shell |
| D10-D11 16-17/12 | W12-3: 3xB model #2 (second family, e.g. Gemma 27B-class); W10-4 learning round 2; W11-2 |
| D12 18/12 | W12-4 evaluation of both vs their teachers; W10-5 round 3 (GPU runner); W9-5 5M-token test |
| D13 19/12 | W11-3 installers Windows + Linux; W2 AVX-512 polish; research spikes (dense->MoE) time-boxed |
| D14 20/12 | buffer; `plan/reports/FINAL.md`; W2 week gate |

Model choice rule: first ungated models (no licence click-through) so CI can fetch them; exact
repository ids are recorded in `bench/models.toml` at download time with their SHA-256.
3xB pair: one Qwen-family model of the same generation as the <= 8B one tested, one from a second
family with a <= 8B sibling already running in week 1. If a model does not fit the runner disk,
compress shard by shard (download shard, pack, upload to Drive, drop the shard).

## Cut order when late (drop from the bottom)
research spikes -> AVX-512 polish -> 5+ families -> HF Space demo -> desktop installers
(keep `cargo run` app) -> second 3xB family. Never cut: goals A gate, C 1M test, evidence rules.
