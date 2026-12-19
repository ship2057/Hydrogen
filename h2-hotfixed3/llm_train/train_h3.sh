#!/bin/bash
# H2-hotfixed3: curriculum per pair (stage1 IR/code 1200 -> stage2 balanced 1600 via init_from)
set -e
cd /ship-ai/Hydrogen/h2-hotfixed3/llm_train
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
export HIP_VISIBLE_DEVICES=0
PAIR1=${1:-base,hc}
PAIR2=${2:-hc_rand,nomem}
run_one() {
  name=$1
  $PY train_trial.py --config configs_h3_${name}_s1.json --out runs/h3_${name}_s1 > runs/h3_${name}_s1.log 2>&1
  echo "DONE s1 $name $(date -u +%H:%M:%S)"
  $PY train_trial.py --config configs_h3_${name}_s2.json --out runs/h3_${name}_s2 > runs/h3_${name}_s2.log 2>&1
  echo "DONE s2 $name $(date -u +%H:%M:%S)"
}
run_pair() {
  local pids=()
  IFS=,; for name in $1; do run_one $name & pids+=($!); done
  for pid in "${pids[@]}"; do wait $pid || echo "WARN pid $pid rc=$?"; done
  echo "PAIR DONE $1 $(date -u +%H:%M:%S)"
}
echo "START $(date -u +%H:%M:%S)"
run_pair "$PAIR1"
run_pair "$PAIR2"
echo "ALL DONE $(date -u +%H:%M:%S)"
