#!/usr/bin/env bash
set -uo pipefail
cd /ship-ai/Hydrogen/h5/code/bench
python3 harness/run_h5code_unknown.py --run-id unknown_teacher_qwen4-35b-a3b_nothink --input /ship-ai/Hydrogen/h5/code/data/unknown_eval.jsonl --backend openai --base-url http://127.0.0.1:21650/v1 --model teacher --disable-thinking --max-tokens 1024 > logs/run_unknown_teacher.log 2>&1
echo "UNK_DONE_RC=$?" >> logs/run_teacher_chain2.status
python3 harness/run_eval.py run --bench mbpp --run-id mbpp500_teacher_qwen4-35b-a3b_nothink_greedy_v1 --backend openai --base-url http://127.0.0.1:21650/v1 --model teacher --disable-thinking --max-tokens 1024 --exec-workers 8 --gen-workers 4 > logs/run_mbpp_teacher_v1.log 2>&1
echo "MBPP_DONE_RC=$?" >> logs/run_teacher_chain2.status
