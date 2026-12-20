#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# One-command portable pipeline for Hydrogen H5-O v3 (state -> text formatter), no /ship-ai paths.
# Usage: scripts/run_all.sh [all|data|tokenize|train|export|eval|selfcheck]
# Env: PYTHON (default python3), THREADS (default 8), STEPS (optional override), H2CLI (optional),
#      FORCE_DATA=1 / FORCE_TOKENIZER=1 / FORCE_TOKENIZE=1 / FORCE_TRAIN=1 to rebuild stages.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python3}"
THREADS="${THREADS:-8}"
MODE="${1:-all}"

stage_data() {
  if [ ! -s data/train.jsonl ] || [ "$(wc -l < data/train.jsonl)" -lt 1000000 ] || [ "${FORCE_DATA:-0}" = "1" ]; then
    echo "== build_data =="
    "$PY" scripts/build_data.py --out-dir data --n-train "${N_TRAIN:-1050000}" --n-val "${N_VAL:-4000}" --seed 20261228
  else
    echo "== data exists: $(wc -l < data/train.jsonl) train rows =="
  fi
  if [ ! -s data/tokenizer_v3.json ] || [ "${FORCE_TOKENIZER:-0}" = "1" ]; then
    echo "== train_tokenizer =="
    "$PY" scripts/train_tokenizer.py --data data/train.jsonl --out data/tokenizer_v3.json --sample-rows 40000 --vocab-size 4096 --seed 20261228
  else
    echo "== tokenizer exists: data/tokenizer_v3.json =="
  fi
  if [ ! -s data/tokenized/train_ids.npy ] || [ "${FORCE_TOKENIZE:-0}" = "1" ]; then
    echo "== tokenize_data =="
    "$PY" scripts/tokenize_data.py --data-dir data --tokenizer data/tokenizer_v3.json --out-dir data/tokenized --workers "$THREADS"
  else
    echo "== tokenized data exists =="
  fi
}

stage_train() {
  stage_data
  if [ ! -s runs/h5_o_v3/best.pt ] || [ "${FORCE_TRAIN:-0}" = "1" ]; then
    echo "== train_v3 =="
    "$PY" scripts/train_v3.py --config scripts/config_h5_o_v3.json --out runs/h5_o_v3 ${STEPS:+--steps "$STEPS"}
  else
    echo "== checkpoint exists: runs/h5_o_v3/best.pt (set FORCE_TRAIN=1 to retrain) =="
  fi
}

stage_export() {
  echo "== export_v3 =="
  "$PY" scripts/export_v3.py --ckpt runs/h5_o_v3/best.pt --tokenizer data/tokenizer_v3.json --out h5_o_v3.h2m --name h5_o_v3 --train-data data/train.jsonl
  cp -f h5_o_v3.h2m h5_o_v3_chat.h2m
  echo "== exported h5_o_v3.h2m and identical copy h5_o_v3_chat.h2m =="
}

stage_eval() {
  echo "== evaluate_v3 =="
  "$PY" scripts/evaluate_v3.py --model h5_o_v3.h2m --eval-dir data/eval --out-dir eval --backend both ${H2CLI:+--h2cli "$H2CLI"} --threads "$THREADS"
}

case "$MODE" in
  data) stage_data ;;
  tokenize) stage_data ;;
  train) stage_train; stage_export ;;
  export) stage_export ;;
  eval) stage_eval ;;
  all) stage_train; stage_export; stage_eval ;;
  *) echo "usage: $0 [all|data|train|export|eval]"; exit 2 ;;
esac
