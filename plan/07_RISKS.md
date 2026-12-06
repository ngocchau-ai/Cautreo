# 07 — Risks, each with its countermeasure

| Risk | Countermeasure |
|---|---|
| Learning round 1 gives little or no gain | Report honestly; R2/R3 are the fallback; goal A gate needs G > 0, not a big G. If all three fail, stop-and-report case 1 |
| Agent capacity (no vendor APIs, subscription limits on Claude Code / Antigravity) | Small tasks, Haiku-class sub-agents for bulk work, serial chain first; cut order in 03 |
| Weak model writes wrong SIMD that passes weak tests | Scalar reference + random property tests; reviewer reads every `unsafe` |
| Agents game the gate | Loop rejects test-count drops and protected-path edits; CI path check on PRs |
| Reviewer becomes the bottleneck | `dev` auto-merges on green + path ownership; reviewer batches `dev` -> `rust-next` daily |
| Runner lacks AVX-512 | SDE emulation for correctness; real speed on Kaggle/Colab |
| ~3xB weights exceed runner disk/RAM | Shard-by-shard packing; the teacher is run locally at 8-bit through the pager (slow is acceptable), never through a vendor API |
| Teacher licence forbids using outputs to improve other models | Shared traces only from Apache/MIT teachers; licence field in the trace header; verifier refuses unknown licences |
| Poisoned or private data in shared traces | SHA pinning, signatures, replay sample check, opt-in sharing, PII filter before upload |
| Multi-million-token quality disappoints | Publish recall as measured; improve T2/T3; never claim attention over millions of tokens |
| Scope creep in two weeks | Cut order in 03; research spikes are time-boxed and outside release gates |
| Workstation contention with the owner's other project | All heavy jobs on cloud; nothing downloaded or built heavily on the workstation |
