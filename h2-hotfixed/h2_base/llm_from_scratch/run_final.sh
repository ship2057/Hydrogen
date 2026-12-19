#!/bin/bash
cd /ship-ai/Hydrogen/h2/llm_from_scratch
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
PREFIX=${1:-final}
STEPSEL=${2:-best}
for spec in "base baseline" "hc hypercube" "hc_rand break_hypercube"; do
  set -- $spec
  name=$1; tag=$2
  ck=checkpoints/${PREFIX}_${name}_${STEPSEL}.pt
  out=../models/tinyllm_${name}.h2m
  echo "== EXPORT $name from $ck $(date -u +%H:%M:%S)"
  $PY export.py --ckpt $ck --tokenizer tokenizer_final.json --out $out --name tinyllm_${name} 2>&1 | tail -1
  echo "== EVAL $tag $(date -u +%H:%M:%S)"
  HIP_VISIBLE_DEVICES=0 $PY eval.py --model $out --data-dir data_llm_final --tag ${tag} --out-dir ../results/llm/eval --preds-dir ../results/llm/preds --code-eval-tasks ../data/code_eval_tasks.jsonl --batch-size 32 2>&1 | tail -4
done
