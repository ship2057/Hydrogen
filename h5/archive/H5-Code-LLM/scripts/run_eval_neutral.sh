#!/bin/bash
cd /ship-ai/Hydrogen/h5/code
export HIP_VISIBLE_DEVICES=0
export CUDA_VISIBLE_DEVICES=0
venv/bin/python scripts/infer.py --input data/eval_code.jsonl --output results/eval_base_neutral.jsonl --model models/Qwen2.5-Coder-1.5B-Instruct --batch-size 8 --max-new-tokens 448 --system-style neutral > logs/eval_base_neutral.log 2>&1
venv/bin/python scripts/infer.py --input data/eval_code.jsonl --output results/eval_student_neutral.jsonl --model models/student-merged-v1 --batch-size 8 --max-new-tokens 448 --system-style neutral > logs/eval_student_neutral.log 2>&1
echo done > logs/eval_neutral.done
