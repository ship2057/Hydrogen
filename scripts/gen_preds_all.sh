#!/usr/bin/env bash
# Generate all H1 test predictions (128 full + ablations + trained variants + 256 full).
# Requires infer_go/models/{h1_128.h1m,h1_256.h1m,variants/*} and infer_go/bin/h1cli-linux-amd64.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"
M128="infer_go/models/h1_128.h1m"
M256="infer_go/models/h1_256.h1m"
W="${PRED_WORKERS:-3}"
python3 train_export/gen_preds.py --model "$M128" --tag full --langs zh,en --ablate none --workers "$W" || echo "FAIL full"
if [ -f "infer_go/models/variants/h1_128_full_s1000.h1m" ]; then
  python3 train_export/gen_preds.py --model "infer_go/models/variants/h1_128_full_s1000.h1m" --tag full_s1000 --langs zh --ablate none --workers "$W" || echo "FAIL full_s1000"
fi
for spec in "no_exec:no_exec" "random_routing:random_routing" "fixed_routing:fixed_routing" "sparse:sparse" "no_memory:no_memory" "random_retrieval:random_retrieval" "broken_compress:broken_compress" "no_pair:no_pair" "shuffled_pair:shuffled_pair" "fixed_pair:fixed_pair" "permute_memory:permute_memory"; do
  tag="${spec%%:*}"; abl="${spec##*:}"
  python3 train_export/gen_preds.py --model "$M128" --tag "$tag" --langs zh --ablate "$abl" --workers "$W" || echo "FAIL $tag"
done
for v in no_mem no_comp mlp_only; do
  if [ -f "infer_go/models/variants/h1_128_${v}.h1m" ]; then
    python3 train_export/gen_preds.py --model "infer_go/models/variants/h1_128_${v}.h1m" --tag "$v" --langs zh --ablate none --workers "$W" || echo "FAIL $v"
  fi
done
if [ -f "infer_go/models/variants/h1_128_no_mem.h1m" ]; then
  python3 train_export/gen_preds.py --model "infer_go/models/variants/h1_128_no_mem.h1m" --tag no_mem_broken_compress --langs zh --ablate broken_compress --workers "$W" || echo "FAIL no_mem_broken_compress"
fi
if [ -f "infer_go/models/variants/h1_128_no_comp.h1m" ]; then
  python3 train_export/gen_preds.py --model "infer_go/models/variants/h1_128_no_comp.h1m" --tag no_comp_no_memory --langs zh --ablate no_memory --workers "$W" || echo "FAIL no_comp_no_memory"
fi
if [ -f "$M256" ]; then
  python3 train_export/gen_preds.py --model "$M256" --tag full_256 --langs zh,en --ablate none --workers "$W" || echo "FAIL full_256"
fi
echo done
