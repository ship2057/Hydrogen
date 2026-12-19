#!/usr/bin/env bash
# Milestone A audit runner (128 main model). Usage: run_milestone_a.sh [model] [model256]
set -uo pipefail
cd /home/ship-2057/dsh-space/tai/hydrogen_h1
mkdir -p verify/out/logs
LOG=verify/out/logs/milestone_a.log
run(){ echo "=== $* === ($(date '+%H:%M:%S'))"; taskset -c 6,7 nice -n 10 "$@"; echo "rc=$? ($(date '+%H:%M:%S'))"; }
MODEL=${1:-infer_go/models/h1_128.h1m}
echo "[milestone A] start $(date '+%H:%M:%S') model=$MODEL" | tee -a "$LOG"
run python3 verify/scripts/verify_model.py "$MODEL" 2>&1 | tee -a "$LOG"
run python3 verify/scripts/replay.py --model "$MODEL" --prompts verify/out/prompts_open.json --tag 128_open 2>&1 | tee -a "$LOG"
run python3 verify/scripts/replay.py --model "$MODEL" --prompts verify/out/prompts_test.jsonl --tag 128_full 2>&1 | tee -a "$LOG"
run python3 verify/scripts/cli_audit.py --model128 "$MODEL" 2>&1 | tee -a "$LOG"
run python3 verify/scripts/content_addressing.py --model "$MODEL" --n 40 2>&1 | tee -a "$LOG"
run python3 verify/scripts/retrieval_audit.py --model "$MODEL" --tag 128 2>&1 | tee -a "$LOG"
echo "[milestone A] done $(date '+%H:%M:%S')" | tee -a "$LOG"