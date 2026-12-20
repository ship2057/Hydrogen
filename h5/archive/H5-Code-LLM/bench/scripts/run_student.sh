#!/usr/bin/env bash
# Usage: CKPT=/path/to/student [ADAPTER=/path/to/adapter] ./scripts/run_student.sh <tag>
# Runs HumanEval-164, MBPP-500, and the author-held supplement with the same protocol.
source "$(dirname "$0")/env.sh"
TAG="${1:?usage: run_student.sh <tag>}"
: "${CKPT:?set CKPT to the student HF model directory}"
ADAPTER_ARG=""
if [ -n "${ADAPTER:-}" ]; then ADAPTER_ARG="--adapter-path $ADAPTER"; fi
"$VENV_PY" harness/run_eval.py run --bench humaneval --run-id "humaneval164_student_${TAG}_greedy_v1" \
  --backend hf --model-path "$CKPT" $ADAPTER_ARG --device "${DEVICE:-cuda:0}" --max-tokens 1024 \
  --exec-workers 8 2>&1 | tee "logs/run_he_student_${TAG}.log"
"$VENV_PY" harness/run_eval.py run --bench mbpp --run-id "mbpp500_student_${TAG}_greedy_v1" \
  --backend hf --model-path "$CKPT" $ADAPTER_ARG --device "${DEVICE:-cuda:0}" --max-tokens 1024 \
  --exec-workers 8 2>&1 | tee "logs/run_mbpp_student_${TAG}.log"
"$VENV_PY" harness/run_supplement.py --run-id "supp30_student_${TAG}" \
  --backend hf --model-path "$CKPT" $ADAPTER_ARG --device "${DEVICE:-cuda:0}" --max-tokens 1024 \
  2>&1 | tee "logs/run_supp_student_${TAG}.log"
python3 harness/run_eval.py summarize 2>&1 | tee logs/summarize.log
