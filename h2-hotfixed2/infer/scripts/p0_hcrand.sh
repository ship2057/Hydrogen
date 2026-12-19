#!/usr/bin/env bash
# Lead-directed P0: ONLY hc_rand, sequential max_new=96 then 160, threads=4, baseline index 9c46cb9e, 268 rows.
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
HF="$(cd "$HERE/../.." && pwd)"
OUT="$HF/results/runtime"; EVAL="$HF/data/eval"
EV="$HERE/hotfix_eval.py"; CLI="$HF/infer/bin/h2cli-linux-amd64"
IDX="$HF/memory/index/h2_hotfix_rag_raw.h2mi"; MODEL="$HF/models/tinyllm_hotfix_hc_rand.h2m"
PY=python3
mkdir -p "$OUT/logs"
for mn in 96 160; do
  tag="p0_hcrand_m$mn"
  t0=$(date +%s)
  "$PY" "$EV" --h2cli "$CLI" --model "$MODEL" --task identity --eval-file "$EVAL/identity_eval.jsonl" --condition rag_on --rag-index "$IDX" --k 3 --c 600 --max-new "$mn" --threads 4 --tag "$tag" --out-dir "$OUT" > "$OUT/logs/$tag.log" 2>&1
  rc=$?
  t1=$(date +%s)
  echo "$tag rc=$rc elapsed_s=$((t1-t0)) finished=$(date -u +%H:%M:%S)"
done
"$PY" "$HERE/p0_summarize.py" "$OUT" 2>&1 | tail -3
echo "P0_HCRAND DONE $(date -u +%H:%M:%S)"
