#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
python3 harness/run_supplement.py --run-id supp30_teacher_qwen4-35b-a3b_nothink \
  --backend openai --base-url "$TEACHER_URL" --model "$TEACHER_MODEL" --disable-thinking \
  --max-tokens 1024 2>&1 | tee logs/run_supp_teacher.log
