#!/usr/bin/env bash
# H2-hotfixed3 P1: Go strict identity 268 @96 for hotfixed3 variants (balanced via chosen-eval tag hotfix; base/hc/hc_rand/nomem here).
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
HF="$(cd "$HERE/../.." && pwd)"
OUT="$HF/results/runtime"; EVAL="$HF/data/eval"
EV="$HERE/hotfix_eval.py"; CLI="$HF/infer/bin/h2cli-linux-amd64"
IDX="$HF/memory/index/h2_hotfixed3_rag_raw.h2mi"
PY=python3; mkdir -p "$OUT/logs"
run_id() { tag="$1" model="$2"; "$PY" "$EV" --h2cli "$CLI" --model "$HF/models/$model" --task identity --eval-file "$EVAL/identity_eval.jsonl" --condition rag_on --rag-index "$IDX" --k 3 --c 600 --max-new 96 --threads 6 --tag "$tag" --out-dir "$OUT" > "$OUT/logs/$tag.log" 2>&1; echo "$tag rc=$? $(date -u +%H:%M:%S)"; }
run_id p1_base_m96 tinyllm_hotfix3_base.h2m &
run_id p1_hc_m96 tinyllm_hotfix3_hc.h2m &
run_id p1_hc_rand_m96 tinyllm_hotfix3_hc_rand.h2m &
run_id p1_nomem_m96 tinyllm_hotfix3_nomem.h2m &
wait
for v in base hc hc_rand nomem; do cp -f "$OUT/p1_"$v"_m96_identity_rows.jsonl" "$OUT/p0_go_"$v"_mn96_identity_rows.jsonl" 2>/dev/null || true; done
echo "P1 VARIANTS DONE $(date -u +%H:%M:%S)"
