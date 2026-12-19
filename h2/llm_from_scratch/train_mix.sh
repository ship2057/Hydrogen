#!/bin/bash
cd /ship-ai/Hydrogen/h2/llm_from_scratch
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
for spec in "baseline mix_base" "hypercube mix_hc" "random_routing mix_rand"; do
  set -- $spec
  v=$1; tag=$2
  echo "START $tag $(date -u +%H:%M:%S)"
  HIP_VISIBLE_DEVICES=0 $PY train.py --data-dir data_llm --tokenizer tokenizer_mixed.json --variant $v --tag $tag --steps 3000 --batch-size 32 --lr 1e-3 --min-lr 1e-4 --warmup 250 --val-every 250 --log-every 500 --save-every 500 --seed 20261219 --out-dir checkpoints --results-dir ../results/llm > logs/${tag}.log 2>&1
  echo "DONE $tag $(date -u +%H:%M:%S) rc=$?"
done
