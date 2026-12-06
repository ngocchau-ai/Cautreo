"""W12-1: shard-by-shard packer for models that do not fit the runner disk/RAM.

For every safetensors shard of MODEL: download the shard, stage it with config.json and an index
filtered to that shard, run `cautreo-quant pack` (one target bpw), write <OUT>/<target>/<shard>.gguf
and its report, record sha256 in <OUT>/<target>/manifest.json, optionally upload, then drop the shard.
A killed job resumes: shards already listed in the manifest with an existing output are skipped.

Env: MODEL, NAME, TARGETS ("3.0 3.5 4.25"), QUANT (path to cautreo-quant), OUT (default ./shard_out),
     [UPLOAD_CMD "rclone copy {path} gdrive:cautreo/{name}/{target}"] [REVISION] [WORK=/tmp/shards]
Allocation is per shard (linear layers get target - 0.5 payload bits, fixed tensors such as embeddings stay F16/Q8_0, so the model total is above target by their share; report the aggregate true bpw): each shard hits the target true bpw on its own tensors, so the model total
is a weighted mean (see `aggregate`). This differs from the global allocation of a single pack;
report it as such. `python shard_pack.py --selftest` checks the pure helpers without network.
"""
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys


def stage_index(index: dict, shard: str) -> dict:
    """Index restricted to the tensors of one shard."""
    wm = {t: f for t, f in index["weight_map"].items() if f == shard}
    if not wm:
        raise ValueError(f"shard {shard} has no tensors in the index")
    return {"metadata": index.get("metadata", {}), "weight_map": wm}


def shards_of(index: dict) -> list:
    return sorted(set(index["weight_map"].values()))


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def aggregate(reports: list) -> dict:
    """Combine per-shard pack reports: true bpw = total bits / total weights."""
    w = sum(r["total_weights"] for r in reports)
    b = sum(r["total_bytes"] for r in reports)
    return {"shards": len(reports), "total_weights": w, "total_bytes": b,
            "true_bpw": b * 8 / w if w else None}


def load_manifest(p: pathlib.Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {"done": {}}


def run(model, name, targets, quant, out, work, upload_cmd=None, revision=None):
    from huggingface_hub import hf_hub_download, snapshot_download
    cfg = pathlib.Path(snapshot_download(model, revision=revision, allow_patterns=["*.json", "*.txt"]))
    index = json.loads((cfg / "model.safetensors.index.json").read_text())
    for target in targets:
        tdir = pathlib.Path(out) / name / target
        tdir.mkdir(parents=True, exist_ok=True)
        mpath = tdir / "manifest.json"
        man = load_manifest(mpath)
        for shard in shards_of(index):
            prev = man["done"].get(shard)
            if prev and (tdir / prev["file"]).exists():
                print("skip", shard, flush=True)
                continue
            stage = pathlib.Path(work) / f"{name}_{target}"
            shutil.rmtree(stage, ignore_errors=True)
            stage.mkdir(parents=True)
            shutil.copy(cfg / "config.json", stage / "config.json")
            (stage / "model.safetensors.index.json").write_text(json.dumps(stage_index(index, shard)))
            src = hf_hub_download(model, shard, revision=revision, local_dir=stage)
            gguf = tdir / (shard.replace(".safetensors", "") + ".gguf")
            rep = tdir / (gguf.stem + ".report.json")
            subprocess.run([quant, "pack", str(stage), str(gguf), "--target-bpw", target,
                            "--linear-bpw", str(round(float(target) - 32 / 64, 4)),  # payload; group 64 adds 0.5
                            "--report", str(rep)], check=True)
            man["done"][shard] = {"file": gguf.name, "sha256": sha256(gguf),
                                  "report": rep.name, "bytes": gguf.stat().st_size}
            mpath.write_text(json.dumps(man, indent=1))  # after every shard => resumable
            if upload_cmd:
                subprocess.run(upload_cmd.format(path=gguf, name=name, target=target), shell=True, check=True)
            os.remove(src)
            shutil.rmtree(stage, ignore_errors=True)
        reps = [json.loads((tdir / v["report"]).read_text()) for v in man["done"].values()]
        agg = aggregate(reps)
        (tdir / "aggregate.json").write_text(json.dumps(agg, indent=1))
        print(target, agg, flush=True)


def selftest():
    idx = {"weight_map": {"a": "s1", "b": "s2", "c": "s1"}}
    assert shards_of(idx) == ["s1", "s2"]
    assert set(stage_index(idx, "s1")["weight_map"]) == {"a", "c"}
    try:
        stage_index(idx, "s3")
        raise SystemExit("expected ValueError")
    except ValueError:
        pass
    a = aggregate([{"total_weights": 100, "total_bytes": 40}, {"total_weights": 300, "total_bytes": 160}])
    assert abs(a["true_bpw"] - 4.0) < 1e-9, a
    print("selftest ok")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        e = os.environ
        run(e["MODEL"], e["NAME"], e.get("TARGETS", "3.5").split(), e["QUANT"],
            e.get("OUT", "shard_out"), e.get("WORK", "/tmp/shards"), e.get("UPLOAD_CMD"), e.get("REVISION"))
