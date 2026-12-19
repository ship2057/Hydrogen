#!/bin/bash
# H2-hotfixed3 eval: 4 parallel groups; strict rubric primary; uniform K=3/C=600; identity max_new=96, dialogue 160, IR 256, code 320, memory 256
cd /ship-ai/Hydrogen/h2-hotfixed3/llm_train
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
export HIP_VISIBLE_DEVICES=0
C="--data-dir data_raw --device cuda --batch-size 32 --out-dir ../results/llm/eval --preds-dir ../results/llm/preds --max-new-identity 96 --max-new-dialogue 160 --max-new-ir 256 --max-new-code 320"
E() { tag=$1; m=$2; rag=$3; shift 3; $PY eval_hotfix.py --model $m --tag $tag --rag $rag $C "$@" > runs/eval_${tag}.log 2>&1; echo "DONE $tag $(date -u +%H:%M:%S)"; }
runA() {
  E hotfix3_base_rag ../models/tinyllm_hotfix3_base.h2m on
  E hotfix3_hc_rag ../models/tinyllm_hotfix3_hc.h2m on
  E hotfix3_hc_rand_rag ../models/tinyllm_hotfix3_hc_rand.h2m on
  E hotfix3_nomem_plain ../models/tinyllm_hotfix3_nomem.h2m off
}
runB() {
  E hotfix3_hc_rag_off ../models/tinyllm_hotfix3_hc.h2m off
  E hotfix3_hc_rag_random ../models/tinyllm_hotfix3_hc.h2m random
  E hotfix3_hc_rag_summary ../models/tinyllm_hotfix3_hc.h2m on --rag-index ../memory/index/h2_hotfixed3_rag_summary.h2mi
  E hotfix3_hc_rag_broken ../models/tinyllm_hotfix3_hc.h2m on --rag-index ../memory/index/h2_hotfixed3_rag_broken_compress.h2mi
}
runC() {
  E hotfix3_hc_rp115 ../models/tinyllm_hotfix3_hc.h2m on --only identity,dialogue --repetition-penalty 1.15
  E hotfix3_base_id96 ../models/tinyllm_hotfix3_base.h2m on --only identity --max-new-identity 96
  E hotfix2_hc_rand_on_h3 ../models/tinyllm_hotfix2_hc_rand.h2m on --only identity --max-new-identity 96
  E hotfix_hc_rand_on_h3 ../models/tinyllm_hotfix_hc_rand.h2m on --only identity --max-new-identity 96
  E h2_base_plain ../h2_base/models/tinyllm_base.h2m off
  E h2_hc_plain ../h2_base/models/tinyllm_hc.h2m off
  E h2_hc_rand_plain ../h2_base/models/tinyllm_hc_rand.h2m off
}
runD() {
  for f in code_eval_promptheldout_renamed.jsonl code_eval_funcdisjoint_renamed.jsonl; do
    if [ -f ../eval/data/$f ]; then
      for n in base hc hc_rand nomem; do
        m=../models/tinyllm_hotfix3_${n}.h2m; if [ "$n" = "nomem" ]; then rg=off; else rg=on; fi
        $PY eval_hotfix.py --model $m --data-dir data_raw --eval-dir ../eval/data --files $f --tag hotfix3_${n}_renamed --rag $rg $C > runs/eval_hotfix3_${n}_renamed.log 2>&1; echo "DONE renamed $n $f $(date -u +%H:%M:%S)";
      done
    fi
  done
}
mkdir -p ../results/llm/eval ../results/llm/preds runs
runA > runs/eval_h3_groupA.log 2>&1 &
runB > runs/eval_h3_groupB.log 2>&1 &
runC > runs/eval_h3_groupC.log 2>&1 &
runD > runs/eval_h3_groupD.log 2>&1 &
wait
echo ALL_H3_EVAL_DONE $(date -u +%H:%M:%S)
