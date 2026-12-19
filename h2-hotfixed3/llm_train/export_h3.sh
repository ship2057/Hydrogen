#!/bin/bash
set -e
cd /ship-ai/Hydrogen/h2-hotfixed3/llm_train
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
for name in base hc hc_rand nomem; do
  $PY export.py --ckpt runs/h3_${name}_s2/best.pt --tokenizer tokenizer_hotfix3.json --out ../models/tinyllm_hotfix3_${name}.h2m --name tinyllm_hotfix3_${name} 2>&1 | tail -1
done
sha256sum ../models/tinyllm_hotfix3_*.h2m | tee ../results/llm/h3_models_sha256.txt
sha256sum runs/h3_*_s1/last.pt runs/h3_*_s2/best.pt | tee ../results/llm/h3_checkpoints_sha256.txt
