"""Summarise a shard_pack output dir into one bench/results JSON (MEASURED sizes only).

usage: collect_pack_result.py <out_dir> <model_id> <commit> <kernel> <result.json> [date]
Quality (PPL / parity) is NOT measured here; the JSON says so explicitly.
"""
import glob, json, os, sys

def main(d, model, commit, kernel, dst, date="2026-12-06"):
    agg = json.load(open(os.path.join(d, "aggregate.json")))
    man = json.load(open(os.path.join(d, "manifest.json")))
    shards, fixed_b, fixed_w, lin_b, lin_w = [], 0, 0, 0, 0
    for f in sorted(glob.glob(os.path.join(d, "model-*.report.json"))):
        r = json.load(open(f))
        w = sum(v["weights"] for v in r["bits_histogram"].values())
        fixed_b += r["bytes_kept_fixed"]
        lin_b += r["file_bytes"] - r["bytes_kept_fixed"]
        lin_w += w
        shards.append({"shard": os.path.basename(f).split(".")[0], "file_bytes": r["file_bytes"],
                       "linear_weights": w, "linear_bpw": r["linear_bpw"], "target_bpw": r["target_bpw"]})
    out = {
        "schema": 1, "name": f"pack_{model.split('/')[-1]}_{shards[0]['target_bpw']}",
        "date": date, "commit": commit,
        "command": f"python notebooks/big/shard_pack.py (MODEL={model} TARGETS={shards[0]['target_bpw']}) via notebooks/big/w12_kaggle.py; summarised by collect_pack_result.py",
        "runner": {"os": "linux", "kind": "kaggle cpu kernel", "kernel": kernel},
        "metrics": {"total_bytes": agg["total_bytes"], "true_bpw": agg["true_bpw"], "shards": agg["shards"]},
        "label": "MEASURED", "what": "pack size only (no PPL, no parity, no decode)",
        "model": model,
        "allocation": "per-shard (differs from one global pack)",
        "target_bpw": shards[0]["target_bpw"],
        "aggregate": agg,
        "linear_only": {"weights": lin_w, "bytes": lin_b, "true_bpw": lin_b * 8 / lin_w},
        "fixed_tensors": {"bytes": fixed_b, "note": "tensors kept at source precision class (embedding, lm_head, norms; Q8_0/F16)"},
        "shard_sha256": {k: v["sha256"] for k, v in man["done"].items()},
        "shards": shards,
        "quality": "NOT MEASURED",
    }
    json.dump(out, open(dst, "w"), indent=1)

if __name__ == "__main__":
    main(*sys.argv[1:7])
