#!/bin/bash
set -u
cd /ship-ai/Hydrogen/h2-hotfixed3/verify || exit 1
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
R=/ship-ai/Hydrogen/h2-hotfixed3
date -u +"SWEEP3 START %H:%M:%S"
echo "=== 1 data ==="; python3 scripts/data_hf3_verify.py > out/data_eval_verify.log 2>&1; echo rc=$?
echo "=== 2 raw/prompt scans ==="; python3 scripts/scan_data_raw_hf3.py > out/data_raw_scan_hf3.log 2>&1; echo rc=$?; python3 scripts/scan_rag_leaks_hf3.py > out/rag_leak_scan_hf3.log 2>&1; echo rc=$?
echo "=== 3 mix/curriculum ==="; python3 scripts/mix_curriculum_hf3.py > out/mix_curriculum_hf3.log 2>&1; echo rc=$?
echo "=== 4 memory ==="; python3 scripts/memory_hf3_verify.py --results-dir $R/results/memory --index-raw $R/memory/index/h2_hotfixed3_rag_raw.h2mi --corpus-docs $R/memory/corpus/hotfixed3/train_docs.jsonl --out out/memory_rag_verify.json > out/memory_rag_verify.log 2>&1; echo rc=$?
echo "=== 5 trials ==="; python3 scripts/trial_hf3_verify.py --trials-dir $R/results/trials --out out/trial_verify_hf3.json --elites 4 > out/trial_verify_hf3.log 2>&1; echo rc=$?
echo "=== 6 models ==="
for pair in "base:runs/h3_base_s2/best.pt" "hc:runs/h3_hc_s2/best.pt" "hc_rand:runs/h3_hc_rand_s2/best.pt" "nomem:runs/h3_nomem_s2/best.pt"; do
  name=\${pair%%:*}; ck=\${pair##*:}
  $PY scripts/llm_hf3_verify.py --h2m $R/models/tinyllm_hotfix3_\${name}.h2m --ckpt $R/llm_train/\${ck} --cli $R/infer/bin/h2cli-linux-amd64 --out out/llm_verify_\${name}.json > out/llm_verify_\${name}.log 2>&1; echo \${name} rc=$?
done
echo "=== 7 eval recompute/ablations/exec ==="
[ -f scripts/final_recompute_hf3.py ] && { python3 scripts/final_recompute_hf3.py > out/final_recompute_hf3.log 2>&1; echo recompute rc=$?; }
[ -f scripts/ablations_hf3_verify.py ] && { python3 scripts/ablations_hf3_verify.py > out/ablations_hf3_verify.log 2>&1; echo abl rc=$?; }
[ -f scripts/execution_layer_hf3_verify.py ] && { python3 scripts/execution_layer_hf3_verify.py > out/execution_layer_hf3_verify.log 2>&1; echo exec rc=$?; }
[ -f scripts/balanced_hf3_verify.py ] && { python3 scripts/balanced_hf3_verify.py > out/balanced_hf3_verify.log 2>&1; echo balanced rc=$?; }
echo "=== 7b ablate/exec files check ===";
[ -f results/eval/llm_ablations_manifest.json ] && { python3 scripts/ablations_hf3_verify.py > out/ablations_hf3_verify.log 2>&1; echo abl rc=$?; }
echo "=== 8 runtime/arm64 ==="; python3 scripts/runtime_hf3_verify.py > out/runtime_arm64_verify_hf3.log 2>&1; echo rc=$?
echo "=== 9 protected ==="; python3 scripts/protected_recheck_hf3.py > out/protected_recheck.log 2>&1; echo rc=$?
echo "=== SWEEP3 DONE $(date -u +%H:%M:%S) ==="
