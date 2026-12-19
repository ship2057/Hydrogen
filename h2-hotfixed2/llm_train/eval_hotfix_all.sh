#!/bin/bash
# Hotfix LLM evaluation: main variants + ablations + H2 baselines (run after export)
set -e
cd /ship-ai/Hydrogen/h2-hotfixed/llm_train
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
export HIP_VISIBLE_DEVICES=0
DATA=data_raw
COMMON="--data-dir $DATA --device cuda --batch-size 32 --out-dir ../results/llm/eval --preds-dir ../results/llm/preds"
run() { tag=$1; model=$2; rag=$3; extra=$4; $PY eval_hotfix.py --model $model --tag $tag --rag $rag $COMMON $extra 2>&1 | grep -E "^\[summary\]|^\[eval\]" | tail -6; }
# main RAG variants
run hotfix_base_rag ../models/tinyllm_hotfix_base.h2m on
run hotfix_hc_rag ../models/tinyllm_hotfix_hc.h2m on
run hotfix_hc_rand_rag ../models/tinyllm_hotfix_hc_rand.h2m on
run hotfix_nomem_plain ../models/tinyllm_hotfix_nomem.h2m off
# inference-time ablations on RAG models
run hotfix_base_rag_off ../models/tinyllm_hotfix_base.h2m off
run hotfix_base_rag_random ../models/tinyllm_hotfix_base.h2m random
run hotfix_hc_rag_off ../models/tinyllm_hotfix_hc.h2m off
run hotfix_hc_rag_random ../models/tinyllm_hotfix_hc.h2m random
run hotfix_hc_rand_rag_off ../models/tinyllm_hotfix_hc_rand.h2m off
run hotfix_hc_rand_rag_random ../models/tinyllm_hotfix_hc_rand.h2m random
# summary / broken-compress indexes (memory-agent; inference-time ablations on hc)
for idx in summary broken; do
  if [ "$idx" = "summary" ]; then IX=../memory/index/h2_hotfix_rag_summary.h2mi; else IX=../memory/index/h2_hotfix_rag_broken_compress.h2mi; fi
  if [ -f "$IX" ]; then run hotfix_hc_rag_${idx} ../models/tinyllm_hotfix_hc.h2m on "--rag-index $IX"; fi
done
# H2 baseline models on the same hotfix eval sets (plain prompts, rag off)
run h2_base_plain ../h2_base/models/tinyllm_base.h2m off
run h2_hc_plain ../h2_base/models/tinyllm_hc.h2m off
run h2_hc_rand_plain ../h2_base/models/tinyllm_hc_rand.h2m off
