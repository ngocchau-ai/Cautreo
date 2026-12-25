"""Teacher-forced logit comparison for the PLE z3 table: GGUF IQ4_NL table (baseline) vs the
z3 table (`CAUTREO_PLE_Z3=<file.z3>`).

Usage: python3 tfkl_z3.py <prompt_file> <ngen> <tag> [env key=val ...]
  The baseline (z3 off) logits are cached per (prompt, ngen) in tf_z3base_<n>_<ngen>.bin so every
  sweep point reuses one pass. Prints one JSON line per run.
"""
import importlib.util, json, os, subprocess, sys
import numpy as np

WS = "D:/hermes/workspace/91slab/agents/cautreo-final2"
RUST = WS + "/rust"
EXE = RUST + "/target/release/cautreo-cli.exe"
MODEL = "D:/vivy_test/models/qwen4_iq1s/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
BENCH = WS + "/rust/bench"
Z3 = "D:/91sLab_tiny/release_z3/Qwen4-35B-A3B-engram.z3"

sys.path.insert(0, BENCH)
spec = importlib.util.spec_from_file_location("klmod", BENCH + "/kl.py")
klm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(klm)


def run(env_extra, args):
    env = dict(os.environ)
    env["CAUTREO_Q4_MAX_CTX"] = "262144"
    for k in ("CAUTREO_PLE_Z3", "CAUTREO_KV1", "CAUTREO_TF", "CAUTREO_DUMP_LOGITS", "CAUTREO_MTP"):
        env.pop(k, None)
    env.update(env_extra)
    return subprocess.run([EXE] + args, env=env, capture_output=True, text=True)


def main():
    prompt_path, ngen = sys.argv[1], int(sys.argv[2])
    tag = sys.argv[3] if len(sys.argv) > 3 else "z3"
    extra = {}
    for a in sys.argv[4:]:
        k, v = a.split("=", 1)
        extra[k] = v
    prompt = open(prompt_path).read().strip()
    ntok = len(prompt.split(","))
    base = os.path.splitext(os.path.basename(prompt_path))[0]
    lg_base = BENCH + f"/tf_z3base_{base}_{ntok}_{ngen}.bin"
    genf = BENCH + f"/tf_gen_{base}_{ntok}_{ngen}.txt"
    lg_z3 = BENCH + f"/tf_{tag}.bin"
    args = ["run", MODEL, "--prompt-ids", prompt, "-n", str(ngen), "--threads", "8"]
    if not (os.path.exists(genf) and os.path.exists(lg_base) and os.path.getsize(lg_base) > 8):
        r = run({"CAUTREO_DUMP_LOGITS": lg_base}, args)
        out = r.stdout.strip().splitlines()[-1]
        gen = [g.strip() for g in out.strip("[]").split(",") if g.strip()]
        open(genf, "w").write(" ".join(gen))
        r = run({"CAUTREO_TF": genf, "CAUTREO_DUMP_LOGITS": lg_base}, args)
        print("base:", r.stderr.strip().splitlines()[-1][:200], file=sys.stderr)
    r = run(dict(extra, CAUTREO_TF=genf, CAUTREO_DUMP_LOGITS=lg_z3), args)
    print("z3:", r.stderr.strip().splitlines()[-1][:200], file=sys.stderr)
    m = klm.main(lg_base, lg_z3)
    m = {k: (bool(v) if isinstance(v, (np.bool_, bool)) else (float(v) if isinstance(v, (np.floating,)) else v))
         for k, v in m.items()}
    res = dict(tag=tag, prompt=base, ngen=ngen, env=extra, **m)
    res["greedy_match_pct"] = 100.0 if m["greedy_match"] else 0.0
    print("JSON " + json.dumps(res))


if __name__ == "__main__":
    main()
