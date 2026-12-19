#!/bin/bash
set -e
cd /ship-ai/Hydrogen/h2-hotfixed
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
rm -rf llm_train/data_mid
mkdir -p llm_train/data_mid/teacher llm_train/data_mid/code_eval llm_train/data_mid/eval llm_train/data_mid/eval_supplement llm_train/data_mid/lead_identity
cp data/teacher/train.jsonl data/teacher/val.jsonl data/teacher/test.jsonl llm_train/data_mid/teacher/
cp data/code_train_synth.jsonl llm_train/data_mid/
cp data/lead_identity/train_identity.jsonl llm_train/data_mid/lead_identity/ 2>/dev/null || true
cp data/code_eval/*.jsonl llm_train/data_mid/code_eval/ 2>/dev/null || true
cp data/eval/*.jsonl llm_train/data_mid/eval/ 2>/dev/null || true
cp eval/data/*.jsonl llm_train/data_mid/eval_supplement/ 2>/dev/null || true
cd llm_train
rm -rf data_raw_mid
$PY prepare_hotfix.py --data-root data_mid --out-dir data_raw_mid --index-dir rag_index --index-name train_mid --tokenizer tokenizer_base.json --h2mem /ship-ai/Hydrogen/h2-hotfixed/memory/bin/h2mem-linux-amd64 2>&1 | tee runs/prepare_mid.log | grep -E 'SPLITS|INDEX|DROPS|VERIFY' | cut -c1-900
$PY tokenizer.py --data data_raw_mid/train.jsonl --out tokenizer_mid.json --vocab-size 4096 2>&1 | tail -1
date -u +%H:%M:%S
