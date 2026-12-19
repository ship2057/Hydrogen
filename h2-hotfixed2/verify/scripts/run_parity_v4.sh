#!/bin/bash
cd /ship-ai/Hydrogen/h2-hotfixed2/verify || exit 1
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
R=/ship-ai/Hydrogen/h2-hotfixed2
$PY scripts/parity_rp_stop_hf2.py --vectors "$R/llm_train/parity_vectors_rp_stop_v4_hc_rand.json" --out out/parity_rp_stop_v4_hf2.json > out/parity_rp_stop_v4_hf2.log 2>&1
echo "v4 rp/stop parity rc=$? $(date -u +%H:%M:%S)"