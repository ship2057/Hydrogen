#!/bin/bash
cd /ship-ai/Hydrogen/h5/code
export HIP_VISIBLE_DEVICES=0
export CUDA_VISIBLE_DEVICES=0
exec venv/bin/python scripts/infer.py --input data/eval_pool.jsonl --output results/eval_student.jsonl --model models/student-merged-v1 --batch-size 8 --max-new-tokens 448
