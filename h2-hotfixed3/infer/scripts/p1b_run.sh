#!/usr/bin/env bash
# P1b: Go strict identity 268 @96 for v4 base & hc_rand (parallel), new index 75949175, K=3/C=600.
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
HF="$(cd "$HERE/../.." && pwd)"
OUT="$HF/results/runtime"; EVAL="$HF/data/eval"
EV="$HERE/hotfix_eval.py"; CLI="$HF/infer/bin/h2cli-linux-amd64"
IDX="$HF/memory/index/h2_hotfixed2_rag_raw.h2mi"
MBASE="$HF/models/tinyllm_hotfix2_base.h2m"; MRAND="$HF/models/tinyllm_hotfix2_hc_rand.h2m"
PY=python3; mkdir -p "$OUT/logs"
run_id() { tag="$1" model="$2" mn="$3"; "$PY" "$EV" --h2cli "$CLI" --model "$model" --task identity --eval-file "$EVAL/identity_eval.jsonl" --condition rag_on --rag-index "$IDX" --k 3 --c 600 --max-new "$mn" --threads 8 --tag "$tag" --out-dir "$OUT" > "$OUT/logs/$tag.log" 2>&1; echo "$tag rc=$? $(date -u +%H:%M:%S)"; }
run_id p1_base_m96 "$MBASE" 96 &
run_id p1_hcrand_m96 "$MRAND" 96 &
wait
cp -f "$OUT/p1_base_m96_identity_rows.jsonl" "$OUT/p0_go_base_mn96_identity_rows.jsonl"
cp -f "$OUT/p1_hcrand_m96_identity_rows.jsonl" "$OUT/p0_go_hc_rand_mn96_identity_rows.jsonl"
"$PY" "$HERE/p1_summarize.py" "$OUT" 2>&1 | tail -3
echo "P1B DONE $(date -u +%H:%M:%S)"
