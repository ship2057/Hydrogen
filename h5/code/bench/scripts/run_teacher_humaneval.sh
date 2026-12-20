#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
python3 harness/run_eval.py run --bench humaneval \
  --run-id humaneval164_teacher_qwen4-35b-a3b_nothink_greedy_v1 \
  --backend openai --base-url "$TEACHER_URL" --model "$TEACHER_MODEL" --disable-thinking \
  --max-tokens 1024 --exec-workers 8 2>&1 | tee logs/run_he_teacher_v1.log
