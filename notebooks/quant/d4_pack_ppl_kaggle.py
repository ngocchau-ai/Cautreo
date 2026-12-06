"""Kaggle CPU job (D4): pack a model to mixed-bit QG and measure wikitext-2 perplexity.

Env:
  MODEL    HF repo id, e.g. ibm-granite/granite-4.2-3b
  NAME     short label used in file names, e.g. granite-4.2-3b
  TARGETS  space separated true-bpw targets, default "3.5 4.25"
  [LINEAR_BPW=] [BRANCH=dev] [THREADS=4] [CTX=512] [MAX_TOKENS=32768] [GROUP=] [LO=] [HI=] [LLAMACPP=0]

Steps: install rust, clone Cautreo (BRANCH), build release cautreo-cli + cautreo-quant,
download MODEL and the wikitext-2-raw-v1 test split (one text file), then
  1. `cautreo ppl` on the BF16 HF directory (baseline),
  2. `cautreo-quant pack` to every TARGET, then `cautreo ppl` on each pack,
all with the same text, the same tokenizer (the HF directory), ctx = stride = CTX and the same
fixed MAX_TOKENS budget (plan/08_EVIDENCE.md). Every JSON (ppl results and pack reports) is
copied to /kaggle/working and printed. With LLAMACPP=1 it also runs
notebooks/ref/llamacpp_baseline.sh (Q4_K_M / Q3_K_M); that script uses ctx 512 and 64 chunks
= 32768 tokens, and llama-perplexity scores only the second half of each chunk, so its PPL is a
reference at equal token budget, not an identical protocol.

Time: the decoder streams all weights per token, so expect hours per run on 4 vCPU
(32768 tokens). Lower MAX_TOKENS for a smoke run; results at different budgets are not comparable.
"""
import datetime
import glob
import os
import pathlib
import shutil
import subprocess
import sys

MODEL = os.environ["MODEL"]
NAME = os.environ["NAME"]
TARGETS = os.environ.get("TARGETS", "3.5 4.25").split()
BRANCH = os.environ.get("BRANCH", "dev")
THREADS = os.environ.get("THREADS", "4")
CTX = os.environ.get("CTX", "512")
MAX_TOKENS = os.environ.get("MAX_TOKENS", "32768")
LLAMACPP = os.environ.get("LLAMACPP", "0") == "1"
REPO = "https://github.com/ngocchau-ai/Cautreo"
WORK = pathlib.Path("/kaggle/working")
CARGO = pathlib.Path.home() / ".cargo" / "bin"
DATE = datetime.date.today().isoformat()


def sh(cmd, **kw):
    print("+", cmd if isinstance(cmd, str) else " ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, check=True, **kw)


def main():
    env = dict(os.environ, PATH=f"{CARGO}{os.pathsep}{os.environ['PATH']}")
    if not (CARGO / "cargo").exists():
        sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable", shell=True)
    src = pathlib.Path("/tmp/Cautreo")
    if not src.exists():
        sh(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO, str(src)])
    sh(["cargo", "build", "--release", "-p", "cautreo-cli", "-p", "cautreo-quant"], cwd=src, env=env)
    cli = str(src / "target" / "release" / "cautreo-cli")
    quant = str(src / "target" / "release" / "cautreo-quant")

    sh([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "datasets"])
    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    model_dir = snapshot_download(MODEL, allow_patterns=["*.json", "*.safetensors", "*.txt"])
    text = WORK / "wiki.test.raw"
    if not text.exists():
        d = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        text.write_text("".join(d["text"]), encoding="utf-8")

    results = []

    def ppl(model, label):
        out = WORK / f"{DATE}_ppl_{NAME}_{label}.json"
        sh([cli, "ppl", model, "--text-file", str(text), "--tokenizer", model_dir,
            "--ctx", CTX, "--stride", CTX, "--max-tokens", MAX_TOKENS,
            "--threads", THREADS, "--set", "wikitext-2-raw-v1-test",
            "--out", str(out)], cwd=src, env=env)
        results.append(out)

    ppl(model_dir, "bf16")
    for t in TARGETS:
        pack = pathlib.Path("/tmp") / f"{NAME}_{t}.gguf"
        report = WORK / f"{DATE}_pack_{NAME}_{t}.json"
        cmd = [quant, "pack", model_dir, str(pack), "--target-bpw", t, "--report", str(report)]
        for flag, var in (("--group", "GROUP"), ("--lo", "LO"), ("--hi", "HI"), ("--linear-bpw", "LINEAR_BPW")):
            if os.environ.get(var):
                cmd += [flag, os.environ[var]]
        sh(cmd, cwd=src, env=env)
        results.append(report)
        ppl(str(pack), f"qg{t}")
        pack.unlink()  # free disk; the pack is reproducible from the report + commit

    if LLAMACPP:
        run_env = dict(env, MODEL=MODEL, THREADS=THREADS, WORK="/tmp/lcpp")
        r = subprocess.run(["bash", "notebooks/ref/llamacpp_baseline.sh"], cwd=src, env=run_env)
        print("llama.cpp baseline exit code", r.returncode)
        for p in glob.glob(str(src / "bench" / "results" / f"*_llamacpp_*{pathlib.Path(MODEL).name}*.json")):
            shutil.copy(p, WORK)
            results.append(pathlib.Path(p))

    for p in results:
        print(f"==== {p.name}")
        print(p.read_text())


if __name__ == "__main__":
    main()
