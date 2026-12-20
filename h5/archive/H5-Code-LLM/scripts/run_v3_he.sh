#!/bin/bash
cd /ship-ai/Hydrogen/h5/code/bench
export HIP_VISIBLE_DEVICES=0
export CUDA_VISIBLE_DEVICES=0
exec ../venv/bin/python harness/run_eval.py run --bench humaneval --run-id humaneval164_student_merged_v3 --backend hf --model-path /ship-ai/Hydrogen/h5/code/models/student-merged-v3 --device cuda:0 --dtype bfloat16 --max-tokens 1024 --exec-workers 8
