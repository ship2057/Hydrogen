#!/bin/bash
cd /ship-ai/Hydrogen/h5/code
export HIP_VISIBLE_DEVICES=0
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
exec venv/bin/python scripts/train_lora.py --train data/v3/sft_v3_train.jsonl --dev data/v3/sft_v3_dev.jsonl --out models/student-lora-v3 --merged-out models/student-merged-v3 --epochs 3 --lr 1e-4 --batch-size 2 --grad-accum 8 --max-len 1152 --attn sdpa --gc --logging-steps 5
