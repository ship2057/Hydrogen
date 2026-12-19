#!/bin/bash
cd /ship-ai/Hydrogen/h2/llm_from_scratch
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
PREFIX=${1:-final}
STEPS=${2:-2800}
for spec in "baseline base" "hypercube hc" "random_routing hc_rand"; do
  set -- $spec
  v=$1; name=$2; tag=${PREFIX}_${name}
  echo "START $tag $(date -u +%H:%M:%S)"
  HIP_VISIBLE_DEVICES=0 $PY train.py --data-dir data_llm_final --tokenizer tokenizer_final.json --variant $v --tag $tag --steps $STEPS --batch-size 32 --lr 1e-3 --min-lr 1e-4 --warmup 250 --val-every 200 --log-every 200 --save-every 400 --seed 20261219 --out-dir checkpoints --results-dir ../results/llm > logs/${tag}.log 2>&1
  echo "DONE $tag $(date -u +%H:%M:%S) rc=$?"
done
