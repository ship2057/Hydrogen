#!/bin/bash
# H2-hotfixed2 verifier final sweep
set -u
cd /ship-ai/Hydrogen/h2-hotfixed2/verify
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
R=/ship-ai/Hydrogen/h2-hotfixed2
date -u +"SWEEP2 START %H:%M:%S"
echo "=== 1 data/containment ==="; python3 scripts/data_hf2_verify.py > out/data_eval_verify.log 2>&1; echo rc=$?
echo "=== 2 memory/RAG ==="; python3 scripts/memory_hf2_verify.py --results-dir $R/results/memory --index-raw $R/memory/index/h2_hotfixed2_rag_raw.h2mi --corpus-docs $R/memory/corpus/hotfixed2/train_docs.jsonl --out out/memory_rag_verify.json > out/memory_rag_verify.log 2>&1; echo rc=$?
echo "=== 3 trials ==="; python3 scripts/trial_hf2_verify.py --trials-dir $R/results/trials --out out/trial_verify.json > out/trial_verify.log 2>&1; echo rc=$?
echo "=== 4 models ==="
for pair in "base:runs/v4_base/best.pt" "hc:runs/v4_hc/best.pt" "hc_rand:runs/v4_hc_rand/best.pt" "nomem:runs/v4_nomem/best.pt"; do
  name=\${pair%%:*}; ck=\${pair##*:}
  $PY scripts/llm_hf2_verify.py --h2m $R/models/tinyllm_hotfix2_\${name}.h2m --ckpt $R/llm_train/\${ck} --cli $R/infer/bin/h2cli-linux-amd64 --out out/llm_verify_\${name}.json > out/llm_verify_\${name}.log 2>&1; echo \${name} rc=$?
done
echo "=== 4b rp/stop parity ==="; $PY scripts/parity_rp_stop_hf2.py --vectors $R/llm_train/parity_vectors_rp_stop_v4_hc_rand.json --out out/parity_rp_stop_v4_hf2.json > out/parity_rp_stop_v4_hf2.log 2>&1; echo rc=$?
echo "=== 4c data_raw scan ==="; python3 scripts/scan_data_raw_hf2.py > out/data_raw_scan_hf2.log 2>&1; echo rc=$?
echo "=== 4d rag leak scan ==="; python3 scripts/scan_rag_leaks_hf2.py > out/rag_leak_scan_hf2.log 2>&1; echo rc=$?
echo "=== 5 eval ==="; python3 scripts/eval_hf2_verify.py > out/eval_hf2_verify.log 2>&1; echo rc=$?
echo "=== 6 runtime/arm64 ==="; python3 scripts/runtime_hf2_verify.py > out/runtime_arm64_verify.log 2>&1; echo rc=$?
echo "=== 7 protected ==="; python3 scripts/protected_recheck_hf2.py > out/protected_recheck.log 2>&1; echo rc=$?
echo "=== SWEEP2 DONE $(date -u +%H:%M:%S) ==="
