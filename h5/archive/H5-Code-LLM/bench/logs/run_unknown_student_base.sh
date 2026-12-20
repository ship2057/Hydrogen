#!/usr/bin/env bash
set -uo pipefail
cd /ship-ai/Hydrogen/h5/code/bench
/ship-ai/Hydrogen/h5/code/venv/bin/python harness/run_h5code_unknown.py --run-id unknown_student_merged_v1 --input /ship-ai/Hydrogen/h5/code/data/unknown_eval.jsonl --backend hf --model-path /ship-ai/Hydrogen/h5/code/models/student-merged-v1 --device cuda:0 --max-tokens 1024 > logs/run_unknown_student.log 2>&1
echo "STUDENT_UNK_RC=$?" >> logs/run_unknown_sb.status
/ship-ai/Hydrogen/h5/code/venv/bin/python harness/run_h5code_unknown.py --run-id unknown_base_qwen2.5-coder-1.5b-instruct --input /ship-ai/Hydrogen/h5/code/data/unknown_eval.jsonl --backend hf --model-path /ship-ai/Hydrogen/h5/code/models/Qwen2.5-Coder-1.5B-Instruct --device cuda:0 --max-tokens 1024 > logs/run_unknown_base.log 2>&1
echo "BASE_UNK_RC=$?" >> logs/run_unknown_sb.status
