#!/bin/bash
# H2-hotfixed2 v4 eval: 3 parallel groups; strict rubric primary (my harness now mirrors eval_common.detect_refusal), uniform K=3/C=600
cd /ship-ai/Hydrogen/h2-hotfixed2/llm_train
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
export HIP_VISIBLE_DEVICES=0
C="--data-dir data_raw --device cuda --batch-size 32 --out-dir ../results/llm/eval --preds-dir ../results/llm/preds --max-new-identity 160 --max-new-dialogue 160 --max-new-ir 256 --max-new-code 320"
E() { tag=$1; m=$2; rag=$3; shift 3; $PY eval_hotfix.py --model $m --tag $tag --rag $rag $C "$@" > runs/eval_${tag}.log 2>&1; echo "DONE $tag $(date -u +%H:%M:%S)"; }
runA() {
  E hotfix2_base_rag ../models/tinyllm_hotfix2_base.h2m on
  E hotfix2_hc_rag ../models/tinyllm_hotfix2_hc.h2m on
  E hotfix2_hc_rand_rag ../models/tinyllm_hotfix2_hc_rand.h2m on
  E hotfix2_nomem_plain ../models/tinyllm_hotfix2_nomem.h2m off
}
runB() {
  E hotfix2_hc_rag_off ../models/tinyllm_hotfix2_hc.h2m off
  E hotfix2_hc_rag_random ../models/tinyllm_hotfix2_hc.h2m random
  E hotfix2_hc_rag_summary ../models/tinyllm_hotfix2_hc.h2m on --rag-index ../memory/index/h2_hotfixed2_rag_summary.h2mi
  E hotfix2_hc_rag_broken ../models/tinyllm_hotfix2_hc.h2m on --rag-index ../memory/index/h2_hotfixed2_rag_broken_compress.h2mi
}
runC() {
  for n in base hc hc_rand; do E hotfix2_${n}_id96 ../models/tinyllm_hotfix2_${n}.h2m on --only identity,dialogue --max-new-identity 96 --max-new-dialogue 96; done
  E hotfix2_hc_rp115 ../models/tinyllm_hotfix2_hc.h2m on --only identity,dialogue --repetition-penalty 1.15
  E hotfix2_hc_rp115_n4 ../models/tinyllm_hotfix2_hc.h2m on --only identity,dialogue --repetition-penalty 1.15 --no-repeat-ngram 4
  E hotfix2_hc_rand_rp115 ../models/tinyllm_hotfix2_hc_rand.h2m on --only identity,dialogue --repetition-penalty 1.15
  E h2_base_plain ../h2_base/models/tinyllm_base.h2m off
  E h2_hc_plain ../h2_base/models/tinyllm_hc.h2m off
  E h2_hc_rand_plain ../h2_base/models/tinyllm_hc_rand.h2m off
}
mkdir -p ../results/llm/eval ../results/llm/preds runs
runA > runs/eval_v4_groupA.log 2>&1 &
runB > runs/eval_v4_groupB.log 2>&1 &
runC > runs/eval_v4_groupC.log 2>&1 &
wait
echo ALL_V4_EVAL_DONE $(date -u +%H:%M:%S)
