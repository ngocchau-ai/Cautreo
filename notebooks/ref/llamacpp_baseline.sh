#!/usr/bin/env bash
# W8-3: llama.cpp reference numbers on the SAME runner (cloud). Writes bench/results/<date>_llamacpp_<model>_<q>.json
# usage: MODEL=ibm-granite/granite-4.2-3b THREADS=4 notebooks/ref/llamacpp_baseline.sh
set -euo pipefail
: "${MODEL:?}"; THREADS="${THREADS:-$(nproc)}"; QUANTS="${QUANTS:-Q4_K_M Q3_K_M}"
ROOT=$(git rev-parse --show-toplevel); WORK="${WORK:-/tmp/lcpp}"; mkdir -p "$WORK"
DATE=$(date -u +%F); COMMIT=$(git -C "$ROOT" rev-parse --short HEAD); NAME=$(basename "$MODEL")
[[ -d "$WORK/llama.cpp" ]] || git clone --depth 1 https://github.com/ggml-org/llama.cpp "$WORK/llama.cpp"
cmake -S "$WORK/llama.cpp" -B "$WORK/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON >/dev/null
cmake --build "$WORK/build" -j "$THREADS" --target llama-quantize llama-perplexity llama-bench >/dev/null
pip install -q -r "$WORK/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt"
python -c "from huggingface_hub import snapshot_download as s; print(s('$MODEL', local_dir='$WORK/hf'))"
python "$WORK/llama.cpp/convert_hf_to_gguf.py" "$WORK/hf" --outtype f16 --outfile "$WORK/f16.gguf"
[[ -f "$WORK/wiki.test.raw" ]] || python - "$WORK" <<'PY'
import sys; from datasets import load_dataset
d = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
open(sys.argv[1] + "/wiki.test.raw", "w").write("\n".join(d["text"]))
PY
CPU=$(lscpu | sed -n 's/^Model name:\s*//p'); FEAT=$(grep -o -w -E 'avx2|avx512f|avx512bw|avx512vnni|f16c|fma' /proc/cpuinfo | sort -u | python -c "import json,sys; print(json.dumps(sys.stdin.read().split()))")
RAM=$(awk '/MemTotal/{printf "%.1f", $2/1048576}' /proc/meminfo)
for Q in $QUANTS; do
  "$WORK/build/bin/llama-quantize" "$WORK/f16.gguf" "$WORK/$Q.gguf" "$Q" >/dev/null
  PPL=$("$WORK/build/bin/llama-perplexity" -m "$WORK/$Q.gguf" -f "$WORK/wiki.test.raw" -t "$THREADS" -c 512 --chunks 64 2>&1 | sed -n 's/.*Final estimate: PPL = \([0-9.]*\).*/\1/p')
  TG=$("$WORK/build/bin/llama-bench" -m "$WORK/$Q.gguf" -t "$THREADS" -p 0 -n 128 -o json | python -c "import json,sys; print(json.load(sys.stdin)[0]['avg_ts'])")
  BYTES=$(stat -c %s "$WORK/$Q.gguf"); NP=$(python -c "import gguf,sys; r=gguf.GGUFReader('$WORK/f16.gguf'); print(sum(int(t.n_elements) for t in r.tensors))")
  BPW=$(python -c "print(round($BYTES*8/$NP,4))")
  cat > "$ROOT/bench/results/${DATE}_llamacpp_${NAME}_${Q}.json" <<JSON
{"schema":1,"name":"llamacpp_${NAME}_${Q}","date":"$DATE","commit":"$COMMIT",
 "runner":{"os":"$(uname -sr)","cpu":"$CPU","features":$FEAT,"threads":$THREADS,"ram_gb":$RAM,"kind":"cloud"},
 "model":{"id":"$MODEL","weights_sha256":"","dtype":"$Q","true_bpw":$BPW},
 "metrics":{"tok_s":$TG,"ppl":{"set":"wikitext-2-raw test, ctx 512, 64 chunks","value":${PPL:-null}}},
 "command":"MODEL=$MODEL THREADS=$THREADS QUANTS=$Q notebooks/ref/llamacpp_baseline.sh","label":"MEASURED","reference":"llama.cpp"}
JSON
done
