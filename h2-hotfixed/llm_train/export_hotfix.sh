#!/bin/bash
set -e
cd /ship-ai/Hydrogen/h2-hotfixed/llm_train
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
for spec in "base base" "hc hc" "hc_rand hc_rand" "nomem nomem"; do
  set -- $spec; name=$1; src=$2
  $PY export.py --ckpt runs/final_${src}/best.pt --tokenizer tokenizer_hotfix.json --out ../models/tinyllm_hotfix_${name}.h2m --name tinyllm_hotfix_${name} 2>&1 | tail -1
done
sha256sum ../models/tinyllm_hotfix_*.h2m | tee ../results/llm/final_models_sha256.txt
