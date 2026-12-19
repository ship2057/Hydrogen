#!/bin/bash
# post-P1 execution-layer eval + renamed preds + scorecard (run after eval-agent P1 frees GPU)
set -e
cd /ship-ai/Hydrogen/h2-hotfixed3/llm_train
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
export HIP_VISIBLE_DEVICES=0
C="--data-dir data_raw --device cuda --batch-size 32 --out-dir ../results/llm/eval --preds-dir ../results/llm/preds --max-new-identity 96 --max-new-dialogue 160 --max-new-ir 256 --max-new-code 320"
mkdir -p ../results/llm/exec ../results/llm/eval ../results/llm/preds runs
date -u +%H:%M:%S
# 1) H2 hc IR on h3 data/index (for IR fallback execution layer)
$PY eval_hotfix.py --model ../h2_base/models/tinyllm_hc.h2m --tag h2_hc_plain_ir --rag off --only ir $C > runs/eval_h2_hc_plain_ir.log 2>&1 && echo "DONE h2_hc_plain_ir $(date -u +%H:%M:%S)"
# 2) renamed PH+FD preds for 4 v5 models
for n in base hc hc_rand nomem; do
  if [ "$n" = "nomem" ]; then rg=off; else rg=on; fi
  m=../models/tinyllm_hotfix3_${n}.h2m
  $PY eval_hotfix.py --model $m --eval-dir ../eval/data --files code_eval_promptheldout_renamed.jsonl,code_eval_funcdisjoint_renamed.jsonl --tag hotfix3_${n}_renamed --rag $rg $C > runs/eval_hotfix3_${n}_renamed.log 2>&1 && echo "DONE renamed $n $(date -u +%H:%M:%S)"
done
# 3) execution layer (code repair raw vs +repair on PH/FD/renamed; IR fallback)
rm -rf ../results/llm/exec; mkdir -p ../results/llm/exec
for n in base hc hc_rand nomem; do
  if [ "$n" = "nomem" ]; then tag=hotfix3_nomem_plain; else tag=hotfix3_${n}_rag; fi
  $PY eval_exec.py --data-dir data_raw --preds-dir ../results/llm/preds --tag $tag --out-dir ../results/llm/exec --ir-tag $tag --ir-fallback-tag h2_hc_plain_ir \
    --extra-sets "code_eval_promptheldout_renamed.jsonl:../eval/data:hotfix3_${n}_renamed,code_eval_funcdisjoint_renamed.jsonl:../eval/data:hotfix3_${n}_renamed" > runs/exec_${tag}.log 2>&1 && echo "DONE exec $tag $(date -u +%H:%M:%S)"
done
# 4) scorecard from official rows + exec summary
echo "[scorecard] run make_scorecard.py manually AFTER eval-agent official rows are refreshed (avoid stale hotfixed2 CSVs)"
date -u +%H:%M:%S
