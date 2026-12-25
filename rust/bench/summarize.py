"""Aggregate the ablation/interleave JSONL logs into one summary JSON."""
import json, statistics

SCR = "D:/hermes/cache/scratch"


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


rep = load(SCR + "/repeat.jsonl")
base = [r["out"]["decode_tok_s"] for r in rep if r["cfg"] == "base"]
allc = [r["out"]["decode_tok_s"] for r in rep if r["cfg"] == "all"]
res = {
    "tok_s_2sess_base_samples": base,
    "tok_s_2sess_all_on_samples": allc,
    "tok_s_2sess_base_median": statistics.median(base),
    "tok_s_2sess_all_on_median": statistics.median(allc),
    "tok_s_2sess_base_max": max(base),
    "tok_s_2sess_all_on_max": max(allc),
}
ab = load(SCR + "/ablate.jsonl")
res["ablation"] = [
    {"cfg": a["cfg"], "decode_tok_s": a["out"]["decode_tok_s"],
     "prefill_s": a["out"]["prefill_s"], "state_bytes": a["out"]["state_bytes"],
     "hashes": a["out"]["hashes"]}
    for a in ab
]
json.dump(res, open(SCR + "/summary.json", "w"), indent=2)
print(json.dumps(res, indent=2))
