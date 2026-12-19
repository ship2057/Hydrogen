#!/bin/bash
set -e
cd /ship-ai/Hydrogen/h2/llm_from_scratch
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
sha256sum data_llm_final/train.jsonl data_llm_final/val.jsonl data_llm_final/test.jsonl tokenizer_final.json > /tmp/h_before.txt
$PY prepare_data.py --synth-dir data_synth --teacher-dir ../data --lead-fallback ../data/lead_fallback/lead_fallback.jsonl --out-dir data_llm_final --strict-guard 2>&1 | grep -E 'guard|leakage|^train |^val |^test '
sha256sum data_llm_final/train.jsonl data_llm_final/val.jsonl data_llm_final/test.jsonl tokenizer_final.json > /tmp/h_after.txt
diff /tmp/h_before.txt /tmp/h_after.txt && echo HASHES_IDENTICAL
cp data_llm_final/stats.json ../results/llm/final_data_stats.json
date -u +%H:%M:%S
cat logs/final_all.log
grep -E 'best_val|done' logs/final_base.log | tail -1
