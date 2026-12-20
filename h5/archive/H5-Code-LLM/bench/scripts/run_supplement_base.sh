#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
"$VENV_PY" harness/run_supplement.py --run-id supp30_base_qwen2.5-coder-1.5b-instruct \
  --backend hf --model-path "$BASE_MODEL" --device cuda:0 --max-tokens 1024 \
  2>&1 | tee logs/run_supp_base.log
