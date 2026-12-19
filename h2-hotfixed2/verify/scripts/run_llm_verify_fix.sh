#!/bin/bash
cd /ship-ai/Hydrogen/h2-hotfixed2/verify || exit 1
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
R=/ship-ai/Hydrogen/h2-hotfixed2
$PY scripts/llm_hf2_verify.py --h2m "$R/models/tinyllm_hotfix2_hc_rand.h2m" --ckpt "$R/llm_train/runs/v4_hc_rand/best.pt" --cli "$R/infer/bin/h2cli-linux-amd64" --out "out/llm_verify_hc_rand.json" > "out/llm_verify_hc_rand.log" 2>&1
echo "hc_rand rc=$? $(date -u +%H:%M:%S)"
if [ ! -f out/llm_verify_nomem.json ]; then
  $PY scripts/llm_hf2_verify.py --h2m "$R/models/tinyllm_hotfix2_nomem.h2m" --ckpt "$R/llm_train/runs/v4_nomem/best.pt" --cli "$R/infer/bin/h2cli-linux-amd64" --out "out/llm_verify_nomem.json" > "out/llm_verify_nomem.log" 2>&1
  echo "nomem rc=$? $(date -u +%H:%M:%S)"
fi