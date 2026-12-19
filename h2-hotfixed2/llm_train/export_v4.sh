#!/bin/bash
set -e
cd /ship-ai/Hydrogen/h2-hotfixed2/llm_train
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
for name in base hc hc_rand nomem; do
  $PY export.py --ckpt runs/v4_${name}/best.pt --tokenizer tokenizer_hotfix_v4.json --out ../models/tinyllm_hotfix2_${name}.h2m --name tinyllm_hotfix2_${name} 2>&1 | tail -1
done
sha256sum ../models/tinyllm_hotfix2_*.h2m | tee ../results/llm/v4_models_sha256.txt
