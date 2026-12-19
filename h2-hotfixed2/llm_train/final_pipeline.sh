#!/bin/bash
# H2-hotfix final pipeline (run after memory snapshot/index are frozen)
set -e
cd /ship-ai/Hydrogen/h2-hotfixed/llm_train
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
M=/ship-ai/Hydrogen/h2-hotfixed/memory
SNAP=${1:-$M/corpus/snapshot_final}
rm -rf data_frozen
mkdir -p data_frozen/teacher data_frozen/code_eval data_frozen/eval data_frozen/eval_supplement
cp $SNAP/teacher_train.jsonl data_frozen/teacher/train.jsonl
cp $SNAP/teacher_val.jsonl data_frozen/teacher/val.jsonl
cp $SNAP/teacher_test.jsonl data_frozen/teacher/test.jsonl
if [ -f $SNAP/code_train_synth.jsonl ]; then cp $SNAP/code_train_synth.jsonl data_frozen/; else cp ../data/code_train_synth.jsonl data_frozen/; fi
mkdir -p data_frozen/lead_identity
if [ -f $SNAP/train_identity.jsonl ]; then cp $SNAP/train_identity.jsonl data_frozen/lead_identity/train_identity.jsonl; elif [ -f $SNAP/lead_identity/train_identity.jsonl ]; then cp $SNAP/lead_identity/train_identity.jsonl data_frozen/lead_identity/train_identity.jsonl; else cp ../data/lead_identity/train_identity.jsonl data_frozen/lead_identity/ 2>/dev/null || true; fi
cp ../data/code_eval/*.jsonl data_frozen/code_eval/ 2>/dev/null || true
cp ../data/eval/*.jsonl data_frozen/eval/ 2>/dev/null || true
cp ../eval/data/*.jsonl data_frozen/eval_supplement/ 2>/dev/null || true
( cd data_frozen && sha256sum teacher/*.jsonl code_train_synth.jsonl lead_identity/*.jsonl eval/*.jsonl code_eval/*.jsonl eval_supplement/*.jsonl > SHA256SUMS.txt; date -u +%H:%M:%S > FROZEN_AT.txt )
$PY datagen.py --out-dir data_synth_hotfix --seed 20261219 2>&1 | tail -3
rm -rf data_raw
time $PY prepare_hotfix.py --data-root data_frozen --out-dir data_raw \
  --index-dir rag_index --index-name train_final_unused \
  --existing-index $M/index/h2_hotfix_rag_raw.h2mi \
  --existing-map $M/corpus/hotfixed/doc_source_map.csv \
  --h2mem $M/bin/h2mem-linux-amd64 --tokenizer tokenizer_base.json \
  --synth-dir data_synth_hotfix --synth-tasks ir --max-synth-per-task 2500 2>&1 | tee runs/prepare_final.log | grep -E 'SPLITS|INDEX|DROPS|VERIFY' | cut -c1-900
$PY tokenizer.py --data data_raw/train.jsonl --out tokenizer_hotfix.json --vocab-size 4096 2>&1 | tail -2
sha256sum data_raw/train.jsonl data_raw/val.jsonl data_raw/test.jsonl tokenizer_hotfix.json data_raw/eval/*.jsonl | tee runs/final_data_sha256.txt
$PY build_rag_prompts.py --data-dir data_raw --out-dir ../results/llm/rag_eval_prompts --k-identity 3 --c-identity 600 --k-ir 3 --c-ir 600 --k-code 3 --c-code 600 2>&1 | tail -6
find data_raw/eval -name '*.jsonl' -exec basename {} \; | sort
date -u +%H:%M:%S
