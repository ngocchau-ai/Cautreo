#!/bin/bash
# 2x2x2 ablation of KV1 x PK8 x MTP for cautreo-all, 2 sessions x 32 tokens.
cd /d/hermes/workspace/91slab/agents/cautreo-all/rust || exit 1
M=D:/vivy_test/models/qwen4_iq1s/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
E=./target/release/cautreo-cli.exe
OUT=D:/hermes/cache/scratch/ablate.jsonl
: > "$OUT"
run() {
  tag="$1"; shift
  # all optional env vars cleared, then only the ones this cell asks for
  line=$(env -u CAUTREO_KV1 -u CAUTREO_PK8 -u CAUTREO_PK4 -u CAUTREO_MTP \
        CAUTREO_Q4_MAX_CTX=262144 "$@" \
        $E multi $M --sessions 2 --prompt-len 16 -n 32 --threads 8 2>/dev/null | tail -1)
  printf '{"cfg":"%s","load":"%s","out":%s}\n' "$tag" "$LOAD" "$line" >> "$OUT"
  echo "$tag done"
}
for kv in 0 1; do
  for pk in 0 1; do
    for mtp in 0 1; do
      envs=""
      [ "$kv" = 1 ] && envs="$envs CAUTREO_KV1=128"
      [ "$pk" = 1 ] && envs="$envs CAUTREO_PK8=1"
      [ "$mtp" = 1 ] && envs="$envs CAUTREO_MTP=1"
      LOAD=$(wmic path Win32_PerfFormattedData_PerfProc_Process get Name,PercentProcessorTime 2>/dev/null | grep -i cautreo | tr -s ' ' | tr '\n' ';')
      run "kv1=${kv},pk8=${pk},mtp=${mtp}" $envs
    done
  done
done
