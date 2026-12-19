#!/usr/bin/env bash
# Pass B: trained variants (150 zh) + full_256 (600 zh/en).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"
W="${PRED_WORKERS:-4}"
run() { local tag="$1" model="$2" abl="$3" langs="$4" stride="$5"; [ -f "$model" ] || { echo "SKIP $tag (missing $model)"; return; }; python3 train_export/gen_preds.py --model "$model" --tag "$tag" --langs "$langs" --ablate "$abl" --workers "$W" --stride "$stride" || echo "FAIL $tag"; }
run no_mem infer_go/models/variants/h1_128_no_mem.h1m none zh 2
run no_comp infer_go/models/variants/h1_128_no_comp.h1m none zh 2
run mlp_only infer_go/models/variants/h1_128_mlp_only.h1m none zh 2
run no_mem_broken_compress infer_go/models/variants/h1_128_no_mem.h1m broken_compress zh 2
run no_comp_no_memory infer_go/models/variants/h1_128_no_comp.h1m no_memory zh 2
run full_256 infer_go/models/h1_256.h1m none zh,en 1
echo PASS_B_DONE
