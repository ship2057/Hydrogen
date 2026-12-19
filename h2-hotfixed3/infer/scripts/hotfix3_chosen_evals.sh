#!/usr/bin/env bash
# H2-hotfixed3 Balanced release runtime evals: identity on/off/nomem/ablations, dialogue, IR, code raw vs +rename (120-row sample: 60 PH + 60 FD).
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
HF="$(cd "$HERE/../.." && pwd)"
OUT="$HF/results/runtime"; EVAL="$HF/data/eval"
EV="$HERE/hotfix_eval.py"; CLI="$HF/infer/bin/h2cli-linux-amd64"
IDX="$HF/memory/index/h2_hotfixed3_rag_raw.h2mi"
IDX_SUM="$HF/memory/index/h2_hotfixed3_rag_summary.h2mi"
IDX_BRK="$HF/memory/index/h2_hotfixed3_rag_broken_compress.h2mi"
MODEL="$HF/models/tinyllm_hotfix3_balanced.h2m"
MNOMEM="$HF/models/tinyllm_hotfix3_nomem.h2m"
PY=python3; mkdir -p "$OUT/logs"
( $PY $EV --h2cli $CLI --model $MODEL --task identity --eval-file $EVAL/identity_eval.jsonl --condition rag_on --rag-index $IDX --k 3 --c 600 --max-new 96 --threads 6 --tag hotfix --out-dir $OUT > $OUT/logs/ce_id_on.log 2>&1 ) &
( $PY $EV --h2cli $CLI --model $MODEL --task identity --eval-file $EVAL/identity_eval.jsonl --condition rag_off --max-new 96 --threads 6 --tag hotfix --out-dir $OUT > $OUT/logs/ce_id_off.log 2>&1 ) &
( $PY $EV --h2cli $CLI --model $MNOMEM --task identity --eval-file $EVAL/identity_eval.jsonl --condition nomem --max-new 96 --threads 6 --tag hotfix --out-dir $OUT > $OUT/logs/ce_nomem.log 2>&1 ) &
( $PY $EV --h2cli $CLI --model $MODEL --task identity --eval-file $EVAL/identity_eval.jsonl --condition random --rag-index $IDX --k 3 --c 600 --max-new 96 --threads 3 --tag hotfix --out-dir $OUT --limit 60 > $OUT/logs/ce_random.log 2>&1 ) &
( $PY $EV --h2cli $CLI --model $MODEL --task identity --eval-file $EVAL/identity_eval.jsonl --condition summary --rag-index $IDX --rag-summary-index $IDX_SUM --k 3 --c 600 --max-new 96 --threads 3 --tag hotfix --out-dir $OUT --limit 60 > $OUT/logs/ce_summary.log 2>&1 ) &
( $PY $EV --h2cli $CLI --model $MODEL --task identity --eval-file $EVAL/identity_eval.jsonl --condition broken --rag-index $IDX --rag-broken-index $IDX_BRK --k 3 --c 600 --max-new 96 --threads 3 --tag hotfix --out-dir $OUT --limit 60 > $OUT/logs/ce_broken.log 2>&1 ) &
( $PY $EV --h2cli $CLI --model $MODEL --task ir --eval-file $EVAL/ir_eval.jsonl --condition rag_on --rag-index $IDX --k 3 --c 600 --max-new 256 --threads 6 --tag hotfix --out-dir $OUT > $OUT/logs/ce_ir.log 2>&1 ) &
( $PY $EV --h2cli $CLI --model $MODEL --task code --eval-file "$OUT/code_ph_sample60.jsonl,$OUT/code_fd_sample60.jsonl" --condition rag_on --rag-index $IDX --k 3 --c 600 --max-new 320 --threads 6 --tag hotfix --out-dir $OUT > $OUT/logs/ce_code_raw.log 2>&1 ) &
( $PY $EV --h2cli $CLI --model $MODEL --task code --eval-file "$OUT/code_ph_sample60.jsonl,$OUT/code_fd_sample60.jsonl" --condition rag_on --rag-index $IDX --k 3 --c 600 --max-new 320 --threads 6 --code-rename --tag hotfix_rename --out-dir $OUT > $OUT/logs/ce_code_rename.log 2>&1 ) &
( $PY $EV --h2cli $CLI --model $MODEL --task identity --eval-file $EVAL/dialogue_eval.jsonl --condition rag_on --rag-index $IDX --k 3 --c 600 --max-new 160 --threads 4 --tag hotfix_dialogue --out-dir $OUT --limit 60 > $OUT/logs/ce_dialogue.log 2>&1 ) &
wait
echo "CHOSEN_EVALS DONE $(date -u +%H:%M:%S)"
