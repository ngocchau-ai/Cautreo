#!/usr/bin/env bash
# Unattended task loop. Usage: WS=ws1 AGENT_CMD='qwen -p' tools/agent_loop.sh
# Task file: docs/tasks/$WS.md, one task per line:  - [ ] T-id: text   (OPEN)
#                                                    - [x] ...           (DONE)
#                                                    - [!] ... :: reason (BLOCKED)
# The loop never waits for a human: a task ends DONE or BLOCKED, then the next one starts.
set -uo pipefail
: "${WS:?set WS}" "${AGENT_CMD:?set AGENT_CMD (headless agent command reading a prompt argument)}"
TASKS="docs/tasks/$WS.md"; MAX_TRIES="${MAX_TRIES:-3}"
MODELS=(); while IFS= read -r m; do [[ -n "$m" && "$m" != \#* ]] && MODELS+=("$m"); done < tools/models.txt
mi=0
while :; do
  git pull --rebase --autostash -q || true
  line=$(grep -n -m1 '^- \[ \] ' "$TASKS" || true)
  [[ -z "$line" ]] && { echo "[$WS] queue empty, exiting"; exit 0; }
  n=${line%%:*}; task=${line#*:}; task=${task#- \[ \] }
  ok=0; err=""; tests_before=$(grep -rE '#\[test\]' crates | wc -l)
  for try in $(seq 1 "$MAX_TRIES"); do
    [[ ${#MODELS[@]} -gt 0 ]] && export OPENAI_MODEL="${MODELS[$mi]}"
    prompt="Read AGENTS.md and docs/briefs/$WS.md. Do exactly this task, tests first: $task. Previous gate errors (if any): $err"
    if ! $AGENT_CMD "$prompt" > .agent_last.log 2>&1; then
      # agent itself failed (quota, network): rotate model and retry without burning the attempt logic
      [[ ${#MODELS[@]} -gt 0 ]] && mi=$(( (mi + 1) % ${#MODELS[@]} ))
      err="agent command failed: $(tail -c 400 .agent_last.log)"; sleep 20; continue
    fi
    # guards: an agent may not weaken the gate, the contracts' reference tests, or delete tests
    tests_now=$(grep -rE '#\[test\]' crates | wc -l)
    if [[ -n "$(git status --porcelain tools .github bench/vectors AGENTS.md)" ]]; then err="protected paths changed (tools/, .github/, bench/vectors, AGENTS.md): revert them"; git checkout -q -- tools .github AGENTS.md; continue; fi
    if (( tests_now < tests_before )); then err="test count dropped from $tests_before to $tests_now: tests may not be deleted"; continue; fi
    if err=$(set -o pipefail; tools/gate.sh 2>&1 | tail -c 3000); then ok=1; break; fi
  done
  if [[ $ok -eq 1 ]]; then sed -i "${n}s/^- \[ \]/- [x]/" "$TASKS"; msg="$WS: done ${task%%:*}"
  else git stash -u -q 2>/dev/null; git stash drop -q 2>/dev/null; sed -i "${n}s/^- \[ \]/- [!]/; ${n}s/\$/ :: gate failed ${MAX_TRIES}x/" "$TASKS"; msg="$WS: BLOCKED ${task%%:*}"; fi
  git add -A && git commit -q -m "$msg" && git push -q origin HEAD || true
done
