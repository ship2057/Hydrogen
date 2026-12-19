#!/bin/bash
# H2-hotfixed verifier final sweep (run after final v3 models, eval, runtime/arm64, trials frozen)
set -u
cd /ship-ai/Hydrogen/h2-hotfixed/verify
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
R=/ship-ai/Hydrogen/h2-hotfixed
date -u +"SWEEP START %H:%M:%S"
echo "=== 1 data/eval ==="; python3 scripts/data_hotfix_verify.py > out/data_eval_verify.log 2>&1; echo rc=$?
echo "=== 2 memory/RAG ==="; python3 scripts/memory_rag_verify.py --results-dir $R/results/memory --index-raw $R/memory/index/h2_hotfix_rag_raw.h2mi --corpus-docs $R/memory/corpus/hotfixed/train_docs.jsonl --out out/memory_rag_verify.json > out/memory_rag_verify.log 2>&1; echo rc=$?
echo "=== 3 trials ==="; python3 scripts/trial_verify.py --trials-dir $R/results/trials --out out/trial_verify.json > out/trial_verify.log 2>&1; echo rc=$?
echo "=== 4 models ==="
for pair in "base:runs/final_base/best.pt" "hc:runs/final_hc/best.pt" "hc_rand:runs/final_hc_rand/best.pt" "nomem:runs/final_nomem/best.pt"; do
  name=\${pair%%:*}; ck=\${pair##*:}
  $PY scripts/llm_hotfix_verify.py --h2m $R/models/tinyllm_hotfix_\${name}.h2m --ckpt $R/llm_train/\${ck} --cli $R/infer/bin/h2cli-linux-amd64 --out out/llm_verify_\${name}.json > out/llm_verify_\${name}.log 2>&1; echo \${name} rc=$?
done
echo "=== 5 results eval ==="; python3 scripts/results_eval_verify.py > out/results_eval_verify.log 2>&1; echo rc=$?
echo "=== 6 runtime/arm64 ==="; python3 scripts/runtime_arm64_verify.py > out/runtime_arm64_verify.log 2>&1; echo rc=$?
echo "=== 7 protected ==="; python3 scripts/protected_recheck.py > out/protected_recheck.log 2>&1; echo rc=$?
echo "=== 8 hashes ==="
{
  echo "# H2-hotfixed final artifact hashes $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  for f in models/tinyllm_hotfix_base.h2m models/tinyllm_hotfix_hc.h2m models/tinyllm_hotfix_hc_rand.h2m models/tinyllm_hotfix_nomem.h2m \
           memory/index/h2_hotfix_rag_raw.h2mi memory/index/h2_hotfix_rag_summary.h2mi memory/index/h2_hotfix_rag_broken_compress.h2mi \
           memory/bin/h2mem-linux-amd64 infer/bin/h2cli-linux-amd64 infer/bin/h2cli-linux-arm64 infer/bin/h2cli-android-x86_64 infer/bin/h2cli-android-arm64 \
           infer/bin/h1cli-linux-amd64 infer/bin/h1cli-linux-arm64 \
           android/dist/hydrogen-h2-hotfixed-debug.apk \
           data/teacher_train.jsonl data/teacher_val.jsonl data/teacher_test.jsonl data/all.jsonl data/stats.json data/verify_report.json data/README.md \
           data/eval/identity_eval.jsonl data/eval/dialogue_eval.jsonl data/eval/ir_eval.jsonl data/eval/memory_eval.jsonl \
           data/code_eval/code_eval_promptheldout.jsonl data/code_eval/code_eval_funcdisjoint.jsonl data/code_train_synth.jsonl \
           llm_train/data_raw/train.jsonl llm_train/data_raw/val.jsonl llm_train/data_raw/test.jsonl llm_train/tokenizer_hotfix.json llm_train/data_raw/stats.json \
           results/trials/trials.csv results/trials/best_config.json results/trials/summary.json results/trials/README.md \
           results/memory/README.md results/memory/index_build.json results/memory/leakage_audit.json \
           results/eval/README.md results/eval/manifest.json results/eval/main.csv results/eval/identity.csv results/eval/ir.csv results/eval/code.csv \
           results/runtime/runtime_summary.csv results/runtime/parity_summary.csv results/runtime/emulator_summary.json \
           results/arm64/README.md results/arm64/runtime_summary.csv \
           README.md DESIGN_HOTFIX.md MANIFEST.json REPORT.md; do
    [ -f "$R/$f" ] && sha256sum "$R/$f" || echo "MISSING  $R/$f"
  done
  echo "## scripts hashes"
  sha256sum /ship-ai/Hydrogen/h2-hotfixed/verify/scripts/*.py | sed "s#/ship-ai/Hydrogen/h2-hotfixed/##"
} > out/final_hashes.txt 2>&1
echo "=== SWEEP DONE $(date -u +%H:%M:%S) ==="
