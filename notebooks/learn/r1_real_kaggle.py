"""W10-6 Kaggle CPU script: one real R1 round. Teacher = granite-4.2-3b BF16, student = the same model packed
at 3.5 LINEAR bpw (--linear-bpw 3.0, lo 3, hi 4, g64: the pack measured at PPL 110.7 in
bench/results/2026-12-06_ppl_granite-4.2-3b-lin3_qg3.5.json).
Corpus: wikitext-2 test text, cut into 512-token documents (ids wt-00000 ..), first MAX_TOKENS tokens.
Split protocol: bench/sets/README.md. The H id list is derived from the committed id scheme + split rule
(written by `record_text`), before any learning; learner code never reads H.
Env: [MAX_TOKENS=16384] [MODEL=ibm-granite/granite-4.2-3b] [BRANCH=dev].
Teacher/student sanity (verify_sample) is NOT run here: no seeded replay example exists yet.
"""
import datetime, hashlib, os, pathlib, subprocess, sys

MODEL = os.environ.get("MODEL", "ibm-granite/granite-4.2-3b")
BRANCH = os.environ.get("BRANCH", "dev")
MAX_TOKENS = os.environ.get("MAX_TOKENS", "16384")
W = pathlib.Path("/kaggle/working"); SRC = pathlib.Path("/tmp/Cautreo")
DATE = datetime.date.today().isoformat()
CARGO = pathlib.Path.home() / ".cargo" / "bin"
env = dict(os.environ, PATH=f"{CARGO}{os.pathsep}{os.environ['PATH']}")

def sh(c, **k):
    print("+", c, flush=True); subprocess.run(c, check=True, shell=isinstance(c, str), env=env, **k)

def sha(paths):
    h = hashlib.sha256()
    for p in sorted(paths):
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""):
                h.update(b)
    return h.hexdigest()

if not (CARGO / "cargo").exists():
    sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable")
sh(f"git clone --depth 1 --branch {BRANCH} https://github.com/ngocchau-ai/Cautreo {SRC}")
commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=SRC, text=True).strip()
sh("cargo build --release -p cautreo-quant && cargo build --release -p cautreo-learn --examples", cwd=SRC)
sh([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "datasets"])
from datasets import load_dataset
from huggingface_hub import snapshot_download
mdir = pathlib.Path(snapshot_download(MODEL, allow_patterns=["*.json", "*.safetensors", "*.txt"]))
text = W / "wiki.test.raw"
text.write_text("".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"]), encoding="utf-8")
wsha, tsha = sha(mdir.glob("*.safetensors")), sha([mdir / "tokenizer.json"])
rel = SRC / "target/release"
trace, heldout, student = W / "teacher.ctrc", W / "heldout_H.txt", pathlib.Path("/tmp/student.gguf")
PRE = pathlib.Path("/kaggle/input/cautreo-w10-6-teacher-trace")  # trace of an earlier run of this same script (record step only)
if (PRE / "teacher.ctrc").exists():
    import shutil
    for n in ("teacher.ctrc", "teacher.ctrc.docs", "heldout_H.txt"):
        shutil.copy(PRE / n, W / n)
else:
    sh([str(rel / "examples/record_text"), "--model", str(mdir), "--tokenizer", str(mdir), "--text-file", str(text),
        "--out", str(trace), "--heldout-out", str(heldout), "--weights-sha", wsha, "--tokenizer-sha", tsha,
        "--max-tokens", MAX_TOKENS])
sh([str(rel / "cautreo-quant"), "pack", str(mdir), str(student), "--target-bpw", "3.5", "--linear-bpw", "3.0",
    "--lo", "3", "--hi", "4", "--report", str(W / f"{DATE}_pack_r1_student.json")])
out = W / f"{DATE}_r1_round_{MODEL.split('/')[-1]}.json"
sh([str(rel / "examples/r1_round"), "--student", str(student), "--trace", str(trace), "--heldout", str(heldout),
    "--subset", "4096", "--out", str(out), "--runner", "kaggle cpu kernel", "--dtype", "3.5 linear bpw (3-bit g64)",
    "--date", DATE, "--commit", commit, "--bpw", "4.2036"])
print(out.read_text())
