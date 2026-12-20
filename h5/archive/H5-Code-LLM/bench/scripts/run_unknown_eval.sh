#!/usr/bin/env bash
# Usage: ./scripts/run_unknown_eval.sh <tag> <input.jsonl> [hf|openai]
# Evaluates h5-code unknown_eval.jsonl with STUDENT_SYSTEM_PROMPT (non-standard data-side probe).
source "$(dirname "$0")/env.sh"
TAG="${1:?tag}"; INPUT="${2:?input jsonl}"; MODE="${3:-hf}"
if [ "$MODE" = "openai" ]; then
  python3 harness/run_h5code_unknown.py --run-id "unknown_${TAG}" --input "$INPUT" \
    --backend openai --base-url "$TEACHER_URL" --model "$TEACHER_MODEL" --disable-thinking --max-tokens 1024 \
    2>&1 | tee "logs/run_unknown_${TAG}.log"
else
  : "${CKPT:?set CKPT}"
  ADAPTER_ARG=""; if [ -n "${ADAPTER:-}" ]; then ADAPTER_ARG="--adapter-path $ADAPTER"; fi
  "$VENV_PY" harness/run_h5code_unknown.py --run-id "unknown_${TAG}" --input "$INPUT" \
    --backend hf --model-path "$CKPT" $ADAPTER_ARG --device "${DEVICE:-cuda:0}" --max-tokens 1024 \
    2>&1 | tee "logs/run_unknown_${TAG}.log"
fi
