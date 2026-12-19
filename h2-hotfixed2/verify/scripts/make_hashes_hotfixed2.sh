#!/bin/bash
cd /ship-ai/Hydrogen/h2-hotfixed2 || exit 1
{ echo "# H2-hotfixed2 verifier final hashes $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  for f in verify/REPORT.md README.md DESIGN_HOTFIX.md REPORT.md llm_train/README_v4.md llm_train/RAG_SPEC_v4.md llm_train/parity_vectors_rp_stop_v4_hc_rand.json llm_train/configs_v4_base.json llm_train/configs_v4_hc.json llm_train/configs_v4_hc_rand.json llm_train/configs_v4_nomem.json \
    models/tinyllm_hotfix2_base.h2m models/tinyllm_hotfix2_hc.h2m models/tinyllm_hotfix2_hc_rand.h2m models/tinyllm_hotfix2_nomem.h2m models/tinyllm_hotfix_hc_rand.h2m results/llm/v4_models_sha256.txt results/llm/v4_official_eval_summary.csv results/llm/v4_results_table.md \
    memory/index/h2_hotfixed2_rag_raw.h2mi memory/index/h2_hotfixed2_rag_summary.h2mi memory/index/h2_hotfixed2_rag_broken_compress.h2mi memory/index/h2_rag_raw.h2mi memory/bin/h2mem-linux-amd64 \
    memory/corpus/hotfixed2/train_docs.jsonl memory/corpus/hotfixed2/doc_source_map.csv results/memory/README.md results/memory/index_build.json results/memory/leakage_audit.json results/memory/guard_report.json results/memory/memory_audit_summary.json \
    infer/bin/h2cli-linux-amd64 infer/bin/h2cli-linux-arm64 infer/bin/h2cli-android-x86_64 infer/bin/h2cli-android-arm64 infer/bin/h1cli-linux-amd64 infer/bin/h1cli-linux-arm64 \
    android/dist/hydrogen-h2-hotfix2-debug.apk android/README.md \
    data/teacher_train.jsonl data/teacher_val.jsonl data/teacher_test.jsonl data/all.jsonl data/teacher/train.jsonl data/teacher/val.jsonl data/teacher/test.jsonl data/code_fd_train.jsonl data/stats.json data/verify_report.json data/containment_report.json data/README.md \
    data/eval/identity_eval.jsonl data/eval/dialogue_eval.jsonl data/eval/ir_eval.jsonl data/eval/memory_eval.jsonl data/code_eval/code_eval_promptheldout.jsonl data/code_eval/code_eval_funcdisjoint.jsonl data/code_train_synth.jsonl \
    llm_train/data_raw/train.jsonl llm_train/data_raw/val.jsonl llm_train/data_raw/test.jsonl llm_train/tokenizer_hotfix_v4.json llm_train/data_raw/stats.json \
    results/trials/trials.csv results/trials/best_config.json results/trials/summary.json results/trials/README.md results/trials/trials_report.md results/trials/data_mix_normalization.json \
    results/eval/README.md results/eval/manifest.json results/eval/main.csv results/eval/identity_rows.csv results/eval/ir_rows.csv results/eval/code_rows.csv results/eval/memory_rows.csv results/eval/audit_no_hardcode.json results/eval/check_final.log results/eval/preds/INDEX.json results/eval/p0_strict_maxnew.csv results/eval/p0_strict_sweep.csv \
    results/runtime/runtime_summary.csv results/runtime/README.md results/runtime/parity_summary.csv results/runtime/parity_summary.json results/runtime/emulator_summary.json results/runtime/p1_identity_strict.csv results/runtime/p0_identity_strict.csv results/runtime/rag_prompt_parity.json results/runtime/rag_golden_parity.json results/eval/runtime_manifest.json \
    results/runtime/p0_go_hc_rand_mn96_identity_rows.jsonl results/runtime/p0_go_base_mn96_identity_rows.jsonl results/runtime/p1_hcrand_m96_identity_rows.jsonl results/runtime/p1_base_m96_identity_rows.jsonl results/runtime/p0_hcrand_m96_identity_rows.jsonl \
    results/arm64/README.md results/arm64/runtime_summary.csv results/arm64/orange_pi_evidence.json results/arm64/npu_check.txt results/arm64/latency_rss.csv; do
    [ -f "$f" ] && sha256sum "$f" || echo "MISSING  $f"
  done
  echo "## verifier scripts"
  sha256sum verify/scripts/*.py verify/scripts/*.sh 2>/dev/null
  echo "## verifier out (json/logs, excluding this file)"
  for f in verify/out/*; do [ -f "$f" ] && [ "$(basename "$f")" != "final_hashes_hotfixed2.txt" ] && sha256sum "$f"; done
  echo "## orange pi independent outputs (tar of out_065913 + staged_sha)"
  [ -f verify/out/orange_pi_hf2_out_065913.tgz ] && sha256sum verify/out/orange_pi_hf2_out_065913.tgz
} > verify/out/final_hashes_hotfixed2.txt 2>&1