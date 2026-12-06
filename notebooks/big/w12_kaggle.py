"""W12-2/3 Kaggle CPU driver: build cautreo-quant, pack MODEL shard by shard at TARGETS, copy JSON to /kaggle/working.
Env: MODEL NAME [TARGETS="3.5"] [BRANCH=dev]. Models > 8B are allowed only for the two 3xB models of the plan."""
import os, pathlib, shutil, subprocess, sys
MODEL = os.environ.get("MODEL", "Qwen/Qwen3.8-27B"); NAME = os.environ.get("NAME", "qwen3.8-27b")
TARGETS = os.environ.get("TARGETS", "3.5"); BRANCH = os.environ.get("BRANCH", "dev")
CARGO = pathlib.Path.home() / ".cargo" / "bin"
env = dict(os.environ, PATH=f"{CARGO}{os.pathsep}{os.environ['PATH']}", MODEL=MODEL, NAME=NAME, TARGETS=TARGETS)
def sh(c, **k): print("+", c, flush=True); subprocess.run(c, check=True, shell=isinstance(c, str), **k)
if not (CARGO / "cargo").exists():
    sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable")
src = pathlib.Path("/tmp/Cautreo")
sh(f"git clone --depth 1 --branch {BRANCH} https://github.com/ngocchau-ai/Cautreo {src}")
sh("cargo build --release -p cautreo-quant", cwd=src, env=env)
sh([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"])
env.update(QUANT=str(src / "target/release/cautreo-quant"), OUT="/kaggle/working/shard_out", WORK="/tmp/shards")
sh([sys.executable, str(src / "notebooks/big/shard_pack.py")], env=env)
# keep only JSON in the output (packs are reproducible from commit + reports)
for p in pathlib.Path("/kaggle/working/shard_out").rglob("*.gguf"): p.unlink()
