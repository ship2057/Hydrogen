#!/bin/bash
# H2-hotfixed2 v4 pipeline: freeze rebuilt data + canonical v4 index -> data_raw + tokenizer_v4 + eval prompts
set -e
cd /ship-ai/Hydrogen/h2-hotfixed2/llm_train
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
M=/ship-ai/Hydrogen/h2-hotfixed2/memory
SNAP=${1:-/ship-ai/Hydrogen/h2-hotfixed2/data}
IDX=${2:-$M/index/h2_hotfixed2_rag_raw.h2mi}
MAP=${3:-$M/corpus/hotfixed2/doc_source_map.csv}
rm -rf data_frozen
mkdir -p data_frozen/teacher data_frozen/code_eval data_frozen/eval data_frozen/eval_supplement data_frozen/lead_identity
cp $SNAP/teacher_train.jsonl data_frozen/teacher/train.jsonl
cp $SNAP/teacher_val.jsonl data_frozen/teacher/val.jsonl
cp $SNAP/teacher_test.jsonl data_frozen/teacher/test.jsonl
cp $SNAP/code_train_synth.jsonl data_frozen/ 2>/dev/null || cp ../data/code_train_synth.jsonl data_frozen/
if [ -f $SNAP/code_fd_train.jsonl ]; then cp $SNAP/code_fd_train.jsonl data_frozen/; elif [ -f ../data/code_fd_train.jsonl ]; then cp ../data/code_fd_train.jsonl data_frozen/; fi
cp $SNAP/lead_identity/train_identity.jsonl data_frozen/lead_identity/ 2>/dev/null || cp ../data/lead_identity/train_identity.jsonl data_frozen/lead_identity/ 2>/dev/null || true
cp $SNAP/code_eval/*.jsonl data_frozen/code_eval/ 2>/dev/null || cp ../data/code_eval/*.jsonl data_frozen/code_eval/
cp $SNAP/eval/*.jsonl data_frozen/eval/ 2>/dev/null || cp ../data/eval/*.jsonl data_frozen/eval/
cp $SNAP/eval_supplement/*.jsonl data_frozen/eval_supplement/ 2>/dev/null || cp ../eval/data/*.jsonl data_frozen/eval_supplement/ 2>/dev/null || true
( cd data_frozen && sha256sum teacher/*.jsonl code_train_synth.jsonl code_fd_train.jsonl lead_identity/*.jsonl eval/*.jsonl code_eval/*.jsonl eval_supplement/*.jsonl 2>/dev/null > SHA256SUMS.txt; date -u +%H:%M:%S > FROZEN_AT.txt )
sha256sum $IDX $MAP | tee runs/v4_index_sha256.txt 2>/dev/null || (mkdir -p runs; sha256sum $IDX $MAP | tee runs/v4_index_sha256.txt)
mkdir -p runs
$PY datagen.py --out-dir data_synth_hotfix --seed 20261219 2>&1 | tail -2
rm -rf data_raw
date -u +%H:%M:%S
$PY prepare_hotfix.py --data-root data_frozen --out-dir data_raw \
  --index-dir rag_index --index-name unused \
  --existing-index $IDX --existing-map $MAP \
  --h2mem $M/bin/h2mem-linux-amd64 --tokenizer tokenizer_hotfix.json \
  --synth-dir data_synth_hotfix --synth-tasks ir --max-synth-per-task 3000 \
  --short-refusal-aug --fd-name-aug 900 2>&1 | tee runs/v4_prepare.log | grep -E 'SPLITS|INDEX|DROPS|VERIFY' | cut -c1-1000
if [ ! -f tokenizer_hotfix_v4.json ] || [ "${RETRAIN_TOKENIZER:-0}" = "1" ]; then
  $PY tokenizer.py --data data_raw/train.jsonl --out tokenizer_hotfix_v4.json --vocab-size 4096 2>&1 | tail -2
else
  echo "[tokenizer] reusing existing tokenizer_hotfix_v4.json $(sha256sum tokenizer_hotfix_v4.json | cut -c1-16)"
fi
sha256sum data_raw/train.jsonl data_raw/val.jsonl data_raw/test.jsonl tokenizer_hotfix_v4.json data_raw/eval/*.jsonl | tee runs/v4_data_sha256.txt
$PY build_rag_prompts.py --data-dir data_raw --out-dir ../results/llm/rag_eval_prompts_v4 --k-identity 3 --c-identity 600 --k-ir 3 --c-ir 600 --k-code 3 --c-code 600 2>&1 | tail -8
date -u +%H:%M:%S
