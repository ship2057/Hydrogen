#!/bin/bash
# P1 orchestration for H2-hotfixed2 eval (run after data/index/v4 models frozen).
set -uo pipefail
ROOT=/ship-ai/Hydrogen/h2-hotfixed2
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
cd $ROOT || exit 2
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
log "P1 pre-check"
for f in models/tinyllm_hotfix2_hc.h2m models/tinyllm_hotfix2_base.h2m models/tinyllm_hotfix2_hc_rand.h2m models/tinyllm_hotfix2_nomem.h2m; do
  [ -s "$f" ] || { log "MISSING v4 model $f -> abort"; exit 3; }
done
for f in memory/index/h2_hotfixed2_rag_raw.h2mi memory/index/h2_hotfixed2_rag_summary.h2mi memory/index/h2_hotfixed2_rag_broken_compress.h2mi; do
  [ -s "$f" ] || { log "MISSING index $f -> abort"; exit 3; }
done
[ -s data/teacher_train.jsonl ] || { log "MISSING frozen train"; exit 3; }
log "data: train=$(wc -l < data/teacher_train.jsonl) all=$(wc -l < data/all.jsonl) train_sha=$(sha256sum data/teacher_train.jsonl | cut -c1-16)"
log "index raw sha=$(sha256sum memory/index/h2_hotfixed2_rag_raw.h2mi | cut -c1-16)"
log "v4 model shas: $(sha256sum models/tinyllm_hotfix2_*.h2m | cut -c1-12 | tr '\n' ' ')"
# clear stale copied round-1 preds/tasks (keep p0_*, teacher_ref, image_preserved, audit dry logs)
rm -f results/eval/preds/tiny_llm_hotfix_*.jsonl results/eval/preds/tiny_llm_hotfix_*.sig results/eval/preds/tiny_llm_v3_*.jsonl results/eval/preds/tiny_llm_v3_*.sig results/eval/preds/INDEX.json results/eval/preds/inputs/*.jsonl results/eval/logs/infer_tiny*.log results/eval/tasks_*.jsonl
log "cleared stale preds; starting full strict eval (v4 + ablations + H2 + teacher cached; P1_INCLUDE_V3=${P1_INCLUDE_V3:-0})"
P1_INCLUDE_V3=${P1_INCLUDE_V3:-0} $PY eval/scripts/run_eval_hotfix.py --infer auto > results/eval/run_p1.log 2>&1
rc=$?
log "run_eval rc=$rc"; tail -6 results/eval/run_p1.log
[ $rc -eq 0 ] || { log "run_eval FAILED"; exit 4; }
log "starting audit"
$PY eval/scripts/audit_no_hardcode.py > results/eval/audit_p1.log 2>&1
log "audit rc=$?"; tail -3 results/eval/audit_p1.log
log "README"
$PY eval/scripts/make_readme_hotfixed2.py --out-dir results/eval 2>&1 | tail -1
log "check_final"
$PY eval/scripts/check_final_hotfixed2.py > results/eval/check_final.log 2>&1
log "check rc=$?"; grep -E "FINAL|FAIL" results/eval/check_final.log | head -12
log "P1 DONE"
