#!/bin/bash
cd /ship-ai/Hydrogen/h5/code
export HIP_VISIBLE_DEVICES=0
export CUDA_VISIBLE_DEVICES=0
exec venv/bin/python scripts/infer.py --input data/eval_pool.jsonl --output results/eval_base.jsonl --model models/Qwen2.5-Coder-1.5B-Instruct --batch-size 8 --max-new-tokens 448
