#!/usr/bin/env bash
# P0: strict identity 268 with max_new=160 (hc, hc_rand) + max_new=96 control; RAG on K=3 C=600.
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
HF="$(cd "$HERE/../.." && pwd)"
OUT="$HF/results/runtime"
EVAL="$HF/data/eval"
EV="$HERE/hotfix_eval.py"
CLI="$HF/infer/bin/h2cli-linux-amd64"
IDX="$HF/memory/index/h2_hotfix_rag_raw.h2mi"
PY=python3
mkdir -p "$OUT/logs"
run() { tag="$1" model="$2" maxnew="$3"; "$PY" "$EV" --h2cli "$CLI" --model "$HF/models/$model" --task identity --eval-file "$EVAL/identity_eval.jsonl" --condition rag_on --rag-index "$IDX" --k 3 --c 600 --max-new "$maxnew" --threads 8 --tag "$tag" --out-dir "$OUT" > "$OUT/logs/$tag.log" 2>&1; echo "$tag EXIT=$?"; }
run p0_hc_m160 tinyllm_hotfix_hc.h2m 160 &
run p0_hcrand_m160 tinyllm_hotfix_hc_rand.h2m 160 &
run p0_hc_m96 tinyllm_hotfix_hc.h2m 96 &
run p0_hcrand_m96 tinyllm_hotfix_hc_rand.h2m 96 &
wait
echo "P0 ALL DONE $(date -u +%H:%M:%S)"
