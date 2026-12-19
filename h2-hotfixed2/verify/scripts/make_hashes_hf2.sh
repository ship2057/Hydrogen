#!/bin/bash
cd /ship-ai/Hydrogen/h2-hotfixed2 || exit 1
{
  echo "# H2-hotfixed2 verifier final hashes $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  for f in verify/REPORT.md README.md DESIGN_HOTFIX.md MANIFEST.json REPORT.md \
    models/tinyllm_hotfix2_base.h2m models/tinyllm_hotfix2_hc.h2m models/tinyllm_hotfix2_hc_rand.h2m models/tinyllm_hotfix2_nomem.h2m results/llm/v4_models_sha256.txt results/llm/v4_checkpoints_sha256.txt llm_train/parity_vectors_rp_stop_v4_hc_rand.json \
    memory/index/h2_hotfixed2_rag_raw.h2mi memory/index/h2_hotfixed2_rag_summary.h2mi memory/index/h2_hotfixed2_rag_broken_compress.h2mi \
    memory/bin/h2mem-linux-amd64 infer/bin/h2cli-linux-amd64 infer/bin/h2cli-linux-arm64 infer/bin/h2cli-android-x86_64 infer/bin/h2cli-android-arm64 \
    infer/bin/h1cli-linux-amd64 infer/bin/h1cli-linux-arm64 \
    android/dist/hydrogen-h2-hotfix2-debug.apk \
    data/teacher_train.jsonl data/teacher_val.jsonl data/teacher_test.jsonl data/teacher/all.jsonl data/stats.json data/verify_report.json data/README.md \
    data/eval/identity_eval.jsonl data/eval/dialogue_eval.jsonl data/eval/ir_eval.jsonl data/eval/memory_eval.jsonl \
    data/code_eval/code_eval_promptheldout.jsonl data/code_eval/code_eval_funcdisjoint.jsonl data/code_eval/code_fd_train.jsonl data/code_train_synth.jsonl \
    llm_train/data_raw/train.jsonl llm_train/data_raw/val.jsonl llm_train/data_raw/test.jsonl llm_train/data_raw/stats.json llm_train/README.md llm_train/RAG_SPEC.md \
    results/llm/final_models_sha256.txt \
    results/trials/trials.csv results/trials/best_config.json results/trials/summary.json results/trials/README.md \
    results/memory/README.md results/memory/index_build.json results/memory/leakage_audit.json \
    results/eval/README.md results/eval/manifest.json results/eval/main.csv results/eval/preds/INDEX.json results/eval/identity_rows.csv results/eval/ir_rows.csv results/eval/code_rows.csv results/eval/memory_rows.csv results/eval/memory.csv results/eval/audit_no_hardcode.json results/eval/check_final.log results/eval/p0_strict_maxnew.csv results/eval/p0_strict_sweep.csv \
    results/runtime/runtime_summary.csv results/runtime/parity_summary.csv results/runtime/README.md results/runtime/emulator_summary.json results/runtime/p0_go_strict_maxnew.json results/runtime/p0_go_base_mn96_identity_rows.jsonl results/runtime/p0_go_hc_rand_mn96_identity_rows.jsonl results/runtime/rag_prompt_parity.json results/runtime/rag_golden_parity.json \
    results/arm64/README.md results/arm64/runtime_summary.csv results/arm64/orange_pi_evidence.json results/arm64/npu_check.txt; do
    [ -f "$f" ] && sha256sum "$f" || echo "MISSING  $f"
  done
  echo "## verifier scripts/out"
  sha256sum verify/scripts/*.py verify/scripts/*.sh 2>/dev/null
} > verify/out/final_hashes.txt 2>&1
