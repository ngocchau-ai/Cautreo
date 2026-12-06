"""Kaggle CPU job: build Cautreo and run logits parity against the committed HF reference vectors.

Env: MODEL (HF repo id, e.g. ibm-granite/granite-4.2-3b)  NAME (vector dir name under
bench/vectors/, e.g. granite-4.2-3b)  [BRANCH=dev]  [THREADS=4]  [POSITIONS=]
Writes /kaggle/working/<date>_parity_<NAME>.json and prints it.
"""
import datetime, os, pathlib, subprocess, sys

MODEL = os.environ["MODEL"]
NAME = os.environ["NAME"]
BRANCH = os.environ.get("BRANCH", "dev")
THREADS = os.environ.get("THREADS", "4")
POSITIONS = os.environ.get("POSITIONS", "")
REPO = "https://github.com/ngocchau-ai/Cautreo"
WORK = pathlib.Path("/kaggle/working")
CARGO = pathlib.Path.home() / ".cargo" / "bin"


def sh(cmd, **kw):
    print("+", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


def main():
    env = dict(os.environ, PATH=f"{CARGO}{os.pathsep}{os.environ['PATH']}")
    if not (CARGO / "cargo").exists():
        sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable", shell=True)
    src = pathlib.Path("/tmp/Cautreo")
    if not src.exists():
        sh(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO, str(src)])
    sh(["cargo", "build", "--release", "-p", "cautreo-cli"], cwd=src, env=env)

    sh([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"])
    from huggingface_hub import snapshot_download

    model_dir = snapshot_download(MODEL, allow_patterns=["*.json", "*.safetensors", "*.txt"])
    out = WORK / f"{datetime.date.today().isoformat()}_parity_{NAME}.json"
    cmd = [
        str(src / "target" / "release" / "cautreo-cli"),
        "parity", model_dir,
        "--vectors", str(src / "bench" / "vectors" / NAME),
        "--threads", THREADS,
        "--out", str(out),
    ]
    if POSITIONS:
        cmd += ["--positions", POSITIONS]
    rc = subprocess.run(cmd, cwd=src, env=env).returncode
    if out.exists():
        print(out.read_text())
    sys.exit(rc)


if __name__ == "__main__":
    main()
