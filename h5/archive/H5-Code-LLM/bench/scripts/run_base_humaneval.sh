#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
"$VENV_PY" harness/run_eval.py run --bench humaneval \
  --run-id humaneval164_base_qwen2.5-coder-1.5b-instruct_greedy_v1 \
  --backend hf --model-path "$BASE_MODEL" --device cuda:0 --max-tokens 1024 \
  --exec-workers 8 2>&1 | tee logs/run_he_base_v1.log
