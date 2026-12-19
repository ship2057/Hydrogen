#!/bin/bash
cd /ship-ai/Hydrogen/h2-hotfixed2/verify || exit 1
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
R=/ship-ai/Hydrogen/h2-hotfixed2
for n in base hc hc_rand nomem; do
  [ -f "$R/models/tinyllm_hotfix2_${n}.h2m" ] || { echo "skip $n missing"; continue; }
  $PY scripts/llm_hf2_verify.py --h2m "$R/models/tinyllm_hotfix2_${n}.h2m" --ckpt "$R/llm_train/runs/v4_${n}/best.pt" --cli "$R/infer/bin/h2cli-linux-amd64" --out "out/llm_verify_${n}.json" > "out/llm_verify_${n}.log" 2>&1
  echo "$n rc=$? $(date -u +%H:%M:%S)"
done