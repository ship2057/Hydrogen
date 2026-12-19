#!/bin/bash
# H2-hotfixed3 pipeline: re-frozen data + canonical h3 index -> data_raw v5 + tokenizer_hotfix3 + eval prompts
set -e
cd /ship-ai/Hydrogen/h2-hotfixed3/llm_train
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
M=/ship-ai/Hydrogen/h2-hotfixed3/memory
SNAP=${1:-/ship-ai/Hydrogen/h2-hotfixed3/data}
IDX=${2:-$M/index/h2_hotfixed3_rag_raw.h2mi}
MAP=${3:-$M/corpus/hotfixed3/doc_source_map.csv}
rm -rf data_frozen
mkdir -p data_frozen/teacher data_frozen/code_eval data_frozen/eval data_frozen/eval_supplement data_frozen/lead_identity
if [ -f $SNAP/teacher_train.jsonl ]; then cp $SNAP/teacher_train.jsonl data_frozen/teacher/train.jsonl; else cp $SNAP/teacher/train.jsonl data_frozen/teacher/train.jsonl; fi
if [ -f $SNAP/teacher_val.jsonl ]; then cp $SNAP/teacher_val.jsonl data_frozen/teacher/val.jsonl; else cp $SNAP/teacher/val.jsonl data_frozen/teacher/val.jsonl; fi
if [ -f $SNAP/teacher_test.jsonl ]; then cp $SNAP/teacher_test.jsonl data_frozen/teacher/test.jsonl; else cp $SNAP/teacher/test.jsonl data_frozen/teacher/test.jsonl; fi
cp $SNAP/code_train_synth.jsonl data_frozen/ 2>/dev/null || cp ../data/code_train_synth.jsonl data_frozen/
if [ -f $SNAP/code_fd_train.jsonl ]; then cp $SNAP/code_fd_train.jsonl data_frozen/; elif [ -f ../data/code_fd_train.jsonl ]; then cp ../data/code_fd_train.jsonl data_frozen/; fi
cp $SNAP/lead_identity/train_identity.jsonl data_frozen/lead_identity/ 2>/dev/null || cp ../data/lead_identity/train_identity.jsonl data_frozen/lead_identity/ 2>/dev/null || true
cp $SNAP/code_eval/*.jsonl data_frozen/code_eval/ 2>/dev/null || cp ../data/code_eval/*.jsonl data_frozen/code_eval/
cp $SNAP/eval/*.jsonl data_frozen/eval/ 2>/dev/null || cp ../data/eval/*.jsonl data_frozen/eval/
cp $SNAP/eval_supplement/*.jsonl data_frozen/eval_supplement/ 2>/dev/null || cp ../eval/data/*.jsonl data_frozen/eval_supplement/ 2>/dev/null || true
( cd data_frozen && sha256sum teacher/*.jsonl code_train_synth.jsonl code_fd_train.jsonl lead_identity/*.jsonl eval/*.jsonl code_eval/*.jsonl eval_supplement/*.jsonl 2>/dev/null > SHA256SUMS.txt; date -u +%H:%M:%S > FROZEN_AT.txt )
mkdir -p runs ../results/llm
sha256sum $IDX $MAP $M/bin/h2mem-linux-amd64 | tee runs/h3_index_sha256.txt
$PY datagen.py --out-dir data_synth_hotfix --seed 20261219 2>&1 | tail -2
rm -rf data_raw
date -u +%H:%M:%S
$PY prepare_hotfix.py --data-root data_frozen --out-dir data_raw \
  --index-dir rag_index --index-name unused \
  --existing-index $IDX --existing-map $MAP \
  --h2mem $M/bin/h2mem-linux-amd64 --tokenizer tokenizer_hotfix_v4.json \
  --synth-dir data_synth_hotfix --synth-tasks ir --max-synth-per-task 3000 \
  --short-refusal-aug 2>&1 | tee runs/h3_prepare.log | grep -E 'SPLITS|INDEX|DROPS|VERIFY' | cut -c1-1200
$PY tokenizer.py --data data_raw/train.jsonl --out tokenizer_hotfix3.json --vocab-size 4096 2>&1 | tail -2
sha256sum data_raw/train.jsonl data_raw/val.jsonl data_raw/test.jsonl tokenizer_hotfix3.json data_raw/eval/*.jsonl | tee runs/h3_data_sha256.txt
cp data_raw/stats.json ../results/llm/h3_data_stats.json
$PY build_rag_prompts.py --data-dir data_raw --out-dir ../results/llm/rag_eval_prompts_h3 --k-identity 3 --c-identity 600 --k-ir 3 --c-ir 600 --k-code 3 --c-code 600 2>&1 | tail -8
date -u +%H:%M:%S
