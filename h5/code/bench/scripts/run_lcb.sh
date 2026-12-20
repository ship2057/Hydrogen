#!/usr/bin/env bash
# Usage: ./scripts/run_lcb.sh base|teacher
source "$(dirname "$0")/env.sh"
MODE="${1:?base|teacher}"
if [ "$MODE" = "teacher" ]; then
  /ship-ai/Hydrogen/h5/code/venv/bin/python harness/run_lcb.py \
    --run-id lcb_release_v6_175_teacher_qwen4-35b-a3b_nothink_greedy_v1 \
    --backend openai --base-url "$TEACHER_URL" --model "$TEACHER_MODEL" --disable-thinking \
    --max-tokens 1024 --gen-workers 1 --exec-workers 8 2>&1 | tee logs/run_lcb_teacher_v1.log
else
  /ship-ai/Hydrogen/h5/code/venv/bin/python harness/run_lcb.py \
    --run-id lcb_release_v6_175_base_qwen2.5-coder-1.5b-instruct_greedy_v1 \
    --backend hf --model-path "$BASE_MODEL" --device cuda:0 --max-tokens 1024 \
    --exec-workers 8 2>&1 | tee logs/run_lcb_base_v1.log
fi
