#!/bin/bash
cd /ship-ai/Hydrogen/h2-hotfixed3 || exit 1
{
  echo "# H2-hotfixed3 verifier final hashes $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  for f in verify/REPORT.md README.md DESIGN_HOTFIX3.md env/REPORT.md llm_train/README_v5.md llm_train/RAG_SPEC_v5.md llm_train/rename_vectors_hotfixed3.json llm_train/postprocess.py llm_train/eval_exec.py \
    models/tinyllm_hotfix3_base.h2m models/tinyllm_hotfix3_hc.h2m models/tinyllm_hotfix3_hc_rand.h2m models/tinyllm_hotfix3_nomem.h2m models/tinyllm_hotfix2_hc_rand.h2m results/llm/h3_models_sha256.txt results/llm/h3_checkpoints_sha256.txt \
    memory/index/h2_hotfixed3_rag_raw.h2mi memory/index/h2_hotfixed3_rag_summary.h2mi memory/index/h2_hotfixed3_rag_broken_compress.h2mi memory/index/h2_hotfixed3_rag_raw_llm.h2mi results/eval/llm_rag_ablations/h2_hotfixed3_rag_permute.h2mi results/eval/llm_rag_ablations/h2_hotfixed3_rag_sparse.h2mi memory/bin/h2mem-linux-amd64 \
    memory/corpus/hotfixed3/train_docs.jsonl memory/corpus/hotfixed3/doc_source_map.csv results/memory/README.md results/memory/index_build.json results/memory/leakage_audit.json results/memory/memory_audit_summary.json \
    infer/bin/h2cli-linux-amd64 infer/bin/h2cli-linux-arm64 infer/bin/h2cli-android-x86_64 infer/bin/h2cli-android-arm64 infer/bin/h1cli-linux-amd64 infer/bin/h1cli-linux-arm64 \
    android/dist/hydrogen-h2-hotfix3-debug.apk android/README.md \
    data/teacher_train.jsonl data/teacher_val.jsonl data/teacher_test.jsonl data/all.jsonl data/teacher/train.jsonl data/teacher/val.jsonl data/teacher/test.jsonl data/code_fd_train.jsonl data/stats.json data/verify_report.json data/containment_report.json data/README.md \
    data/eval/identity_eval.jsonl data/eval/dialogue_eval.jsonl data/eval/ir_eval.jsonl data/eval/memory_eval.jsonl data/code_eval/code_eval_promptheldout.jsonl data/code_eval/code_eval_funcdisjoint.jsonl eval/data/code_eval_promptheldout_renamed.jsonl eval/data/code_eval_funcdisjoint_renamed.jsonl eval/data/code_eval_rename_manifest.json data/code_train_synth.jsonl \
    llm_train/data_raw/train.jsonl llm_train/data_raw/val.jsonl llm_train/data_raw/test.jsonl llm_train/tokenizer_hotfix3.json llm_train/data_raw/stats.json \
    results/trials/trials.csv results/trials/best_config.json results/trials/summary.json results/trials/README.md results/trials/trials_report.md results/trials/data_version.json results/trials/archive_r2/trials_122.csv \
    results/eval/README.md results/eval/manifest.json results/eval/main.csv results/eval/identity_rows.csv results/eval/ir_rows.csv results/eval/code_rows.csv results/eval/code_by_set.csv results/eval/memory_rows.csv results/eval/image_rows.csv results/eval/image.csv results/eval/balanced_scorecard.json results/eval/balanced_scorecard.csv results/eval/llm_ablations_manifest.json results/llm/balanced_scorecard.json results/llm/balanced_scorecard.csv results/llm/exec/exec_summary.csv results/llm/exec/hotfix3_hc_rag_code_repaired_preds.jsonl results/llm/exec/hotfix3_hc_rag_ir_fallback_metrics.json results/llm/h3_data_sha256.txt results/llm/h3_index_sha256.txt results/eval/frozen_manifest.json results/eval/balanced_scorecard.json results/eval/balanced_scorecard.csv results/llm/balanced_scorecard.json results/llm/balanced_scorecard.csv results/llm/h3_llm_manifest.json results/llm/h3_docs_sha256.txt llm_train/README_v5.md llm_train/RAG_SPEC_v5.md llm_train/parity_vectors_rp_stop_v5_balanced.json results/runtime/runtime_summary.csv results/runtime/parity_summary.csv results/runtime/rag_prompt_parity.json results/runtime/rag_golden_parity.json results/runtime/rp_stop_parity.json results/runtime/code_rename_vectors.json results/eval/audit_no_hardcode.json results/eval/check_final.log results/eval/audit_no_hardcode.json results/eval/check_final.log results/eval/preds/INDEX.json \
    results/runtime/runtime_summary.csv results/runtime/README.md results/runtime/parity_summary.csv results/runtime/emulator_summary.json results/runtime/rag_prompt_parity.json results/runtime/rag_golden_parity.json \
    results/arm64/README.md results/arm64/runtime_summary.csv results/arm64/orange_pi_evidence.json results/arm64/npu_check.txt; do
    [ -f "$f" ] && sha256sum "$f" || echo "MISSING  $f"
  done
  echo "## verifier scripts"
  sha256sum verify/scripts/*.py verify/scripts/*.sh 2>/dev/null
  echo "## verifier out"
  for f in verify/out/*; do [ -f "$f" ] && [ "$(basename "$f")" != "final_hashes_hotfixed3.txt" ] && sha256sum "$f"; done
  echo "## orange pi independent outputs"
  [ -f verify/out/orange_pi_hf3_out.tgz ] && sha256sum verify/out/orange_pi_hf3_out.tgz
} > verify/out/final_hashes_hotfixed3.txt 2>&1
