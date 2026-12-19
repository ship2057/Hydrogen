#!/bin/bash
# P1 orchestration for H2-hotfixed3 (Balanced eval + exec-layer + ablations + audit + scorecard + README + check).
set -uo pipefail
ROOT=/ship-ai/Hydrogen/h2-hotfixed3
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
cd $ROOT || exit 2
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
log "H3 P1 pre-check"
for f in models/tinyllm_hotfix3_hc.h2m models/tinyllm_hotfix3_base.h2m models/tinyllm_hotfix3_hc_rand.h2m models/tinyllm_hotfix3_nomem.h2m; do
  [ -s "$f" ] || { log "MISSING v5 model $f -> abort"; exit 3; }
done
for f in memory/index/h2_hotfixed3_rag_raw.h2mi memory/index/h2_hotfixed3_rag_summary.h2mi memory/index/h2_hotfixed3_rag_broken_compress.h2mi; do
  [ -s "$f" ] || { log "MISSING index $f -> abort"; exit 3; }
done
[ -s memory/corpus/hotfixed3/train_docs.jsonl ] || { log "MISSING hotfixed3 corpus train_docs.jsonl -> abort"; exit 3; }
[ -s data/teacher_train.jsonl ] || { log "MISSING frozen train"; exit 3; }
for f in eval/data/code_eval_promptheldout_renamed.jsonl eval/data/code_eval_funcdisjoint_renamed.jsonl; do
  [ -s "$f" ] || { log "MISSING renamed eval $f"; exit 3; }
done
log "data: train=$(wc -l < data/teacher_train.jsonl) all=$(wc -l < data/all.jsonl) train_sha=$(sha256sum data/teacher_train.jsonl | cut -c1-16)"
log "corpus: docs=$(wc -l < memory/corpus/hotfixed3/train_docs.jsonl) sha=$(sha256sum memory/corpus/hotfixed3/train_docs.jsonl | cut -c1-16)"
log "index raw sha=$(sha256sum memory/index/h2_hotfixed3_rag_raw.h2mi | cut -c1-16)"
log "v5 model shas: $(sha256sum models/tinyllm_hotfix3_*.h2m | cut -c1-12 | tr '\n' ' ')"
# 1. LLM RAG permute/sparse derived indexes (from guarded corpus)
log "building LLM RAG permute/sparse derived indexes"
$PY eval/scripts/make_llm_permute_sparse.py > results/eval/llm_ablations.log 2>&1
log "permute/sparse rc=$?"; tail -2 results/eval/llm_ablations.log
# 2. clear stale predictions (keep p0*, teacher_ref, image_preserved)
rm -f results/eval/preds/tiny_llm_*.jsonl results/eval/preds/tiny_llm_*.sig results/eval/preds/INDEX.json results/eval/preds/inputs/*.jsonl results/eval/logs/infer_tiny*.log results/eval/tasks_*.jsonl
log "starting full eval (v5 8 variants + retained v4 + H2 + teacher cached + renamed code probes)"
P3_INCLUDE_V4=${P3_INCLUDE_V4:-1} $PY eval/scripts/run_eval_hotfix.py --infer auto ${H3_VARIANTS:+--variants "$H3_VARIANTS"} > results/eval/run_p1.log 2>&1
rc=$?
log "run_eval rc=$rc"; tail -8 results/eval/run_p1.log | cut -c1-220
[ $rc -eq 0 ] || { log "run_eval FAILED"; exit 4; }
# 3. re-ingest runtime snapshot (if android updated after run_eval)
log "re-ingesting runtime snapshot"
$PY - <<'EOF'
import sys
sys.path.insert(0, 'eval/scripts')
import run_eval_hotfix as R
R.ingest_runtime('results/eval')
R.ingest_retrieval('results/eval')
EOF
# 4. audit
log "starting audit"
$PY eval/scripts/audit_no_hardcode.py > results/eval/audit_p1.log 2>&1
log "audit rc=$?"; tail -4 results/eval/audit_p1.log
# 5. scorecard + README + check_final
log "fallback router (v3 hc_rand dialogue; H2 hc IR reference)"
$PY eval/scripts/eval_fallback_router.py 2>&1 | tail -2
log "scorecard"
$PY eval/scripts/make_balanced_scorecard.py --out-dir results/eval 2>&1 | tail -4
$PY eval/scripts/apply_fallback_to_scorecard.py 2>&1 | tail -2
log "README hf3"
$PY eval/scripts/make_readme_hotfixed3.py --out-dir results/eval 2>&1 | tail -2
log "check_final_hotfixed3"
$PY eval/scripts/check_final_hotfixed3.py > results/eval/check_final.log 2>&1
log "check rc=$?"; grep -E "FINAL|FAIL" results/eval/check_final.log | head -14
log "H3 P1 DONE"
