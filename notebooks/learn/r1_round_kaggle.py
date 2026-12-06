"""R1 learning round on Kaggle (SKELETON, not run). Plan for W10-3 real-model evidence.

Teacher = the model in F16/BF16 (Apache-2.0 or MIT only; the trace writer rejects other licences).
Student = the same model packed at ~3.5 bpw. Result: bench JSON with metrics.gap_closure on split H.

Runs as a Kaggle script (CPU is enough for <= 8B with a 4-8k vocab subset; 30 GB RAM).
Nothing here is executed by CI. Network access must be enabled in the Kaggle session.
Every number produced is labelled MEASURED only when it comes from this run's JSON.
"""
import os
import pathlib
import subprocess

REPO = "https://github.com/ngocchau-ai/Cautreo"
BRANCH = "dev"
WORK = pathlib.Path("/kaggle/working")
SRC = pathlib.Path("/tmp/Cautreo")

# Filled in by the owner before the run (no weights or traces are committed to git).
TEACHER_GGUF = os.environ.get("TEACHER_GGUF", "/kaggle/input/teacher/model-f16.gguf")
STUDENT_GGUF = os.environ.get("STUDENT_GGUF", "/kaggle/input/student/model-3p5bpw.gguf")
CORPUS_JSONL = os.environ.get("CORPUS_JSONL", "/kaggle/input/corpus/docs.jsonl")  # {"id", "tokens"}
HELDOUT_H = SRC / "bench/sets/heldout_H.txt"  # committed before round 1, never edited
TRACE = WORK / "teacher.ctrc"  # plus teacher.ctrc.docs (document index sidecar)
OUT = WORK / "r1_round.json"
TOP_K = 32          # 262 bytes/token, see docs/specs/TRACE_FORMAT.md
SUBSET = 4096       # cap of the vocab subset S (union of teacher top-k ids over L)


def sh(cmd: str, **kw) -> None:
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, **kw)


def install_and_build() -> None:
    sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.89.0")
    os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + os.pathsep + os.environ["PATH"]
    if not SRC.exists():
        sh(f"git clone --depth 1 --branch {BRANCH} {REPO} {SRC}")
    sh("cargo build --release -p cautreo-learn --examples", cwd=SRC)


def record_teacher_trace() -> None:
    """Teacher pass over the corpus: top-k logprobs per position + <trace>.docs sidecar.

    TODO(owner decision): add a small `record` example/subcommand around
    `cautreo_teach::record_trace(model, docs, TOP_K, header, path)`; the library function exists
    (W7-3). Tokenisation must use the tokenizer whose SHA goes into the header.
    The header pins weights_sha256 + tokenizer_sha256 + licence.
    """
    raise NotImplementedError("planned: cargo run --release -p cautreo-teach --example record -- ...")


def verify_trace() -> None:
    """Replay a seeded sample on the local teacher weights (cautreo_teach::verify_sample); abort on mismatch."""
    raise NotImplementedError("planned: verify top-1 / top-k overlap thresholds before learning")


def run_round() -> None:
    sh(
        f"cargo run --release -p cautreo-learn --example r1_round -- "
        f"--student {STUDENT_GGUF} --trace {TRACE} --heldout {HELDOUT_H} --subset {SUBSET} "
        f"--out {OUT} --runner cloud --dtype 3.5bpw",
        cwd=SRC,
    )


def main() -> None:
    install_and_build()
    record_teacher_trace()   # teacher F16/BF16
    verify_trace()
    run_round()              # student 3.5-bit pack; learns on L, selects on V, reports on H once
    print(OUT.read_text())
    # Next: copy OUT to bench/results/<date>_r1_round.json via a PR (python bench/check_results.py).


if __name__ == "__main__":
    main()
