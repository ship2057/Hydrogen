#!/usr/bin/env bash
set -uo pipefail
cd /ship-ai/Hydrogen/h5/code/bench
python3 harness/run_eval.py run --bench humaneval --run-id humaneval164_teacher_qwen4-35b-a3b_nothink_greedy_v1 --backend openai --base-url http://127.0.0.1:21650/v1 --model teacher --disable-thinking --max-tokens 1024 --exec-workers 8 --gen-workers 4 --resume > logs/run_he_teacher_v1.log 2>&1
echo "HE_DONE_RC=$?" >> logs/run_teacher_chain.status
python3 harness/run_eval.py run --bench mbpp --run-id mbpp500_teacher_qwen4-35b-a3b_nothink_greedy_v1 --backend openai --base-url http://127.0.0.1:21650/v1 --model teacher --disable-thinking --max-tokens 1024 --exec-workers 8 --gen-workers 4 > logs/run_mbpp_teacher_v1.log 2>&1
echo "MBPP_DONE_RC=$?" >> logs/run_teacher_chain.status
