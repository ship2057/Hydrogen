#!/bin/bash
# Freeze the hotfixed data snapshot for llm RAG training (copy only; no writes to data/)
set -e
cd /ship-ai/Hydrogen/h2-hotfixed
rm -rf llm_train/data_frozen
mkdir -p llm_train/data_frozen/teacher llm_train/data_frozen/code_eval llm_train/data_frozen/eval llm_train/data_frozen/eval_supplement
cp data/teacher/train.jsonl data/teacher/val.jsonl data/teacher/test.jsonl llm_train/data_frozen/teacher/
cp data/teacher_train.jsonl data/teacher_val.jsonl data/teacher_test.jsonl llm_train/data_frozen/ 2>/dev/null || true
cp data/code_train_synth.jsonl llm_train/data_frozen/
cp data/code_eval/*.jsonl llm_train/data_frozen/code_eval/ 2>/dev/null || true
cp data/eval/*.jsonl llm_train/data_frozen/eval/ 2>/dev/null || true
cp eval/data/*.jsonl llm_train/data_frozen/eval_supplement/ 2>/dev/null || true
cd llm_train/data_frozen && sha256sum teacher/train.jsonl teacher/val.jsonl teacher/test.jsonl code_train_synth.jsonl eval/*.jsonl code_eval/*.jsonl eval_supplement/*.jsonl > SHA256SUMS.txt
date -u +%H:%M:%S > FROZEN_AT.txt
wc -l teacher/*.jsonl code_train_synth.jsonl eval/*.jsonl code_eval/*.jsonl | tail -20
