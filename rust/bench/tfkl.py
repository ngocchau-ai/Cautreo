"""Teacher-forced logit comparison: f16 KV cache vs the 1-bit KV cache (CAUTREO_KV1).

Usage: python3 tfkl.py <prompt_file> <ngen> <tag> [env key=val ...]
  The f16 baseline logits are cached per (prompt, ngen) in tf_f16_<n>_<ngen>.bin so every
  sweep point reuses one f16 pass. Prints one JSON line per run.
"""
import importlib.util, json, os, subprocess, sys
import numpy as np

WS = "D:/hermes/workspace/91slab/agents/cautreo-all"
RUST = WS + "/rust"
EXE = RUST + "/target/release/cautreo-cli.exe"
MODEL = "D:/vivy_test/models/qwen4_iq1s/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
BENCH = WS + "/rust/bench"

sys.path.insert(0, BENCH)
spec = importlib.util.spec_from_file_location("klmod", BENCH + "/kl.py")
klm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(klm)


def run(env_extra, args):
    env = dict(os.environ)
    env["CAUTREO_Q4_MAX_CTX"] = "262144"
    for k in ("CAUTREO_KV1", "CAUTREO_KV1_GROUP", "CAUTREO_KV1_KG", "CAUTREO_KV1_VG",
              "CAUTREO_KV1_ROT", "CAUTREO_KV1_DUMP", "CAUTREO_TF", "CAUTREO_DUMP_LOGITS"):
        env.pop(k, None)
    env.update(env_extra)
    return subprocess.run([EXE] + args, env=env, capture_output=True, text=True)


def main():
    prompt_path, ngen = sys.argv[1], int(sys.argv[2])
    tag = sys.argv[3] if len(sys.argv) > 3 else "kv1"
    extra = {}
    for a in sys.argv[4:]:
        k, v = a.split("=", 1)
        extra[k] = v
    prompt = open(prompt_path).read().strip()
    ntok = len(prompt.split(","))
    base = os.path.splitext(os.path.basename(prompt_path))[0]
    lg_f16 = BENCH + f"/tf_f16_{base}_{ntok}_{ngen}.bin"
    genf = BENCH + f"/tf_gen_{base}_{ntok}_{ngen}.txt"
    lg_kv1 = BENCH + f"/tf_{tag}.bin"
    args = ["run", MODEL, "--prompt-ids", prompt, "-n", str(ngen), "--threads", "8"]
    if not (os.path.exists(genf) and os.path.exists(lg_f16) and os.path.getsize(lg_f16) > 8):
        r = run({"CAUTREO_DUMP_LOGITS": lg_f16}, args)
        out = r.stdout.strip().splitlines()[-1]
        gen = [g.strip() for g in out.strip("[]").split(",") if g.strip()]
        open(genf, "w").write(" ".join(gen))
        r = run({"CAUTREO_TF": genf, "CAUTREO_DUMP_LOGITS": lg_f16}, args)
        print("f16:", r.stderr.strip().splitlines()[-1][:200], file=sys.stderr)
    r = run(dict(extra, CAUTREO_TF=genf, CAUTREO_DUMP_LOGITS=lg_kv1), args)
    print("kv1:", r.stderr.strip().splitlines()[-1][:200], file=sys.stderr)
    m = klm.main(lg_f16, lg_kv1)
    m = {k: (bool(v) if isinstance(v, (np.bool_, bool)) else (float(v) if isinstance(v, (np.floating,)) else v))
         for k, v in m.items()}
    res = dict(tag=tag, prompt=base, ngen=ngen, env=extra, **m)
    res["greedy_match_pct"] = 100.0 if m["greedy_match"] else 0.0
    print("JSON " + json.dumps(res))


main()
