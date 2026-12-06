# bench/

- `schema.json` — every result file in `results/` follows it (see `plan/08_EVIDENCE.md`).
- `results/<date>_<name>.json` — one file per run, produced by a committed script; failed runs are kept with `"label":"FAILED"`.
- `vectors/<model>/` — reference vectors (HF logits, tokenizer ids) produced by `notebooks/ref/hf_logits.py`.
- `models.toml` — models in use; `weights_sha256` is filled at download time.
- `check_results.py` — validates all result files against the schema rules (no deps).

Cloud speed numbers carry `runner.kind = "cloud"`; target-hardware speed only from the owner's workstation.
