#!/usr/bin/env bash
# Pass A: full_s750 + 11 inference-time ablations on 150 zh prompts (every 2nd test scene).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"
M128="infer_go/models/h1_128.h1m"
W="${PRED_WORKERS:-2}"
run() { local tag="$1" model="$2" abl="$3"; [ -f "$model" ] || { echo "SKIP $tag"; return; }; python3 train_export/gen_preds.py --model "$model" --tag "$tag" --langs zh --ablate "$abl" --workers "$W" --stride 2 || echo "FAIL $tag"; }
run full_s750 infer_go/models/variants/h1_128_full_s750.h1m none
for spec in "no_exec:no_exec" "random_routing:random_routing" "fixed_routing:fixed_routing" "sparse:sparse" "no_memory:no_memory" "random_retrieval:random_retrieval" "broken_compress:broken_compress" "no_pair:no_pair" "shuffled_pair:shuffled_pair" "fixed_pair:fixed_pair" "permute_memory:permute_memory"; do
  tag="${spec%%:*}"; abl="${spec##*:}"; run "$tag" "$M128" "$abl"
done
echo PASS_A_DONE
