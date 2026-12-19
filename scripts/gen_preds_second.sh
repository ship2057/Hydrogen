#!/usr/bin/env bash
# Second pass: 150-prompt (every 2nd test scene, zh) ablations + variants + full_256.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"
M128="infer_go/models/h1_128.h1m"
M256="infer_go/models/h1_256.h1m"
W="${PRED_WORKERS:-4}"
run() { # tag model ablate
  local tag="$1" model="$2" abl="$3"
  [ -f "$model" ] || { echo "SKIP $tag (missing $model)"; return; }
  python3 train_export/gen_preds.py --model "$model" --tag "$tag" --langs zh --ablate "$abl" --workers "$W" --stride 2 || echo "FAIL $tag"
}
# same-budget full checkpoint (750 steps)
run full_s750 infer_go/models/variants/h1_128_full_s750.h1m none
# inference-time interventions on full 128
for spec in "no_exec:no_exec" "random_routing:random_routing" "fixed_routing:fixed_routing" "sparse:sparse" "no_memory:no_memory" "random_retrieval:random_retrieval" "broken_compress:broken_compress" "no_pair:no_pair" "shuffled_pair:shuffled_pair" "fixed_pair:fixed_pair" "permute_memory:permute_memory"; do
  tag="${spec%%:*}"; abl="${spec##*:}"
  run "$tag" "$M128" "$abl"
done
# trained variants
run no_mem infer_go/models/variants/h1_128_no_mem.h1m none
run no_comp infer_go/models/variants/h1_128_no_comp.h1m none
run mlp_only infer_go/models/variants/h1_128_mlp_only.h1m none
run no_mem_broken_compress infer_go/models/variants/h1_128_no_mem.h1m broken_compress
run no_comp_no_memory infer_go/models/variants/h1_128_no_comp.h1m no_memory
# 256 full (all 600)
if [ -f "$M256" ]; then
  python3 train_export/gen_preds.py --model "$M256" --tag full_256 --langs zh,en --ablate none --workers "$W" || echo "FAIL full_256"
fi
echo done
