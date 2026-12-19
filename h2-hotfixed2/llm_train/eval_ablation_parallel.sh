#!/bin/bash
cd /ship-ai/Hydrogen/h2-hotfixed/llm_train
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
export HIP_VISIBLE_DEVICES=0
C="--data-dir data_raw --device cuda --batch-size 32 --out-dir ../results/llm/eval --preds-dir ../results/llm/preds"
E() { tag=$1; m=$2; rag=$3; shift 3; $PY eval_hotfix.py --model $m --tag $tag --rag $rag $C "$@" > runs/eval_${tag}.log 2>&1; echo "DONE $tag $(date -u +%H:%M:%S)"; }
runA() {
  E hotfix_hc_rand_rag ../models/tinyllm_hotfix_hc_rand.h2m on
  E hotfix_base_rag_off ../models/tinyllm_hotfix_base.h2m off
  E hotfix_hc_rag_off ../models/tinyllm_hotfix_hc.h2m off
  E hotfix_hc_rag_random ../models/tinyllm_hotfix_hc.h2m random
  E hotfix_hc_rand_rag_off ../models/tinyllm_hotfix_hc_rand.h2m off
}
runB() {
  E hotfix_base_rag_random ../models/tinyllm_hotfix_base.h2m random
  E hotfix_hc_rag_summary ../models/tinyllm_hotfix_hc.h2m on --rag-index ../memory/index/h2_hotfix_rag_summary.h2mi
  E hotfix_hc_rag_broken ../models/tinyllm_hotfix_hc.h2m on --rag-index ../memory/index/h2_hotfix_rag_broken_compress.h2mi
  E h2_base_plain ../h2_base/models/tinyllm_base.h2m off
  E h2_hc_plain ../h2_base/models/tinyllm_hc.h2m off
  E h2_hc_rand_plain ../h2_base/models/tinyllm_hc_rand.h2m off
}
runA > runs/eval_groupA.log 2>&1 &
runB > runs/eval_groupB.log 2>&1 &
wait
echo ALL_EVAL_DONE $(date -u +%H:%M:%S)
