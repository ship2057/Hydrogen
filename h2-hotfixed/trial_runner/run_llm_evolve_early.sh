#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Early-data evolution round 1 (children of elites) + summarize.
set -u
cd /ship-ai/Hydrogen/h2-hotfixed
LOG=results/trials/logs/runner_llm_evolve_early.log
./trial_runner/bin/trial_runner --configs results/trials/configs/llm_gen0.jsonl --workers 4 \
  --out results/trials --model-dir models/trials --evolve-rounds 1 --pop-size 8 --elites 4 \
  --llm-patience 4 --min-steps-llm 100 --llm-timeout-s 300 >> "$LOG" 2>&1
/ship-ai/rongqing/shared/pyenv-vllm/bin/python trial_runner/summarize_trials.py >> "$LOG" 2>&1
