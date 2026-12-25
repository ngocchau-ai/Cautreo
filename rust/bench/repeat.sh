#!/bin/bash
# Interleaved repeats: base (no features) vs all-on, 2 sessions x 32 tokens, 8 threads.
cd /d/hermes/workspace/91slab/agents/cautreo-all/rust || exit 1
M=D:/vivy_test/models/qwen4_iq1s/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
E=./target/release/cautreo-cli.exe
OUT=D:/hermes/cache/scratch/repeat.jsonl
: > "$OUT"
for i in 1 2 3 4; do
  line=$(env -u CAUTREO_KV1 -u CAUTREO_PK8 -u CAUTREO_PK4 -u CAUTREO_MTP CAUTREO_Q4_MAX_CTX=262144 \
        $E multi $M --sessions 2 --prompt-len 16 -n 32 --threads 8 2>/dev/null | tail -1)
  printf '{"cfg":"base","rep":%s,"out":%s}\n' "$i" "$line" >> "$OUT"
  line=$(env CAUTREO_Q4_MAX_CTX=262144 CAUTREO_KV1=128 CAUTREO_PK8=1 CAUTREO_MTP=1 \
        $E multi $M --sessions 2 --prompt-len 16 -n 32 --threads 8 2>/dev/null | tail -1)
  printf '{"cfg":"all","rep":%s,"out":%s}\n' "$i" "$line" >> "$OUT"
  echo "rep $i done"
done
