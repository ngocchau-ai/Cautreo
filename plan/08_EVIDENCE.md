# 08 — Evidence and benchmarks

## Result file (one per run): `bench/results/<date>_<name>.json`
```json
{"schema":1,"name":"","date":"","commit":"","runner":{"os":"","cpu":"","features":[],"threads":0,"ram_gb":0},
 "model":{"id":"","weights_sha256":"","dtype":"","true_bpw":0.0},
 "metrics":{"tok_s":0.0,"ceiling_tok_s":0.0,"mem_bw_gb_s":0.0,"peak_rss_gb":0.0,
            "ppl":{"set":"","value":0.0},"task":{"set":"","acc":0.0},"gap_closure":0.0},
 "command":"","label":"MEASURED"}
```
## Sets
- PPL: wikitext-2 test + one Vietnamese set (non-Wikipedia). Fixed token count, fixed stride.
- Task: GSM8K and MMLU subsets, fixed item ids committed in `bench/sets/`.
- Learning splits L / V / H are disjoint by document; H ids are committed before round 1 and never
  read by any learning code (CI checks the learner's inputs against the H id list).
- Long context: generator script with a seed; facts and questions derived from the seed.

## Rules
1. Every published number = a JSON + the exact command + commit hash. Re-running reproduces it.
2. Comparisons are at equal TRUE bits/weight. llama.cpp numbers are reference, same runner, same threads.
3. Cloud speed is labelled cloud; target-hardware speed only from the owner's machine.
4. Failed experiments are kept in `bench/results/` with `"label":"FAILED"`, not deleted.
