"""Dump Hugging Face reference logits for parity tests (WS8 / W8-2). Run on a cloud runner.

usage: python hf_logits.py --model ibm-granite/granite-4.2-3b --out bench/vectors/granite-4.2-3b \
           [--tokens 512] [--topk 20] [--text-file prompt.txt]

Writes into --out:
  meta.json      model id, revision sha, weights sha256 (per file), dtype, n_tokens, topk, torch/transformers versions
  tokens.json    input token ids (the tokenizer's encoding of the fixed text) -> also a tokenizer vector
  topk.bin       per position: topk x (u32 id, f32 logit) little-endian, plus f32 logsumexp per position
Float weights only (bf16/f16 upcast to f32 for the forward), eval mode, no sampling.
"""
import argparse, hashlib, json, os, pathlib, struct, sys

DEFAULT_TEXT = (
    "The history of computing is a story of abstractions layered on top of each other. "
    "Lịch sử máy tính là câu chuyện về những lớp trừu tượng chồng lên nhau. "
) * 64

def sha256_file(p, buf=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(buf):
            h.update(chunk)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--text-file")
    a = ap.parse_args()

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    local = snapshot_download(a.model, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken"])
    tok = AutoTokenizer.from_pretrained(local)
    text = open(a.text_file, encoding="utf-8").read() if a.text_file else DEFAULT_TEXT
    ids = tok(text, add_special_tokens=True)["input_ids"][: a.tokens]
    if len(ids) < a.tokens:
        sys.exit(f"text too short: {len(ids)} tokens")
    try:
        model = AutoModelForCausalLM.from_pretrained(local, torch_dtype=torch.float32)
    except ValueError:
        # multimodal wrappers (e.g. Mistral3ForConditionalGeneration): text-only input_ids still give LM logits
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(local, torch_dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor([ids])).logits[0].float()  # [T, V]
    lse = torch.logsumexp(logits, dim=-1)
    vals, idx = torch.topk(logits, a.topk, dim=-1)

    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "topk.bin", "wb") as f:
        f.write(b"CTRV" + struct.pack("<III", 1, len(ids), a.topk))
        for t in range(len(ids)):
            for j in range(a.topk):
                f.write(struct.pack("<If", int(idx[t, j]), float(vals[t, j])))
            f.write(struct.pack("<f", float(lse[t])))
    (out / "tokens.json").write_text(json.dumps({"text_sha256": hashlib.sha256(text.encode()).hexdigest(), "ids": ids}))
    files = sorted(p for p in pathlib.Path(local).glob("*.safetensors"))
    import transformers
    meta = {
        "model": a.model, "local_snapshot": os.path.basename(local), "n_tokens": len(ids), "topk": a.topk,
        "weights_sha256": {p.name: sha256_file(p) for p in files},
        "torch": torch.__version__, "transformers": transformers.__version__, "dtype": "f32",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))

if __name__ == "__main__":
    main()
