#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Hotfixed-data LLM batch (8 trials: top early elites re-pointed + fixed controls), 2 workers by default.
set -u
cd /ship-ai/Hydrogen/h2-hotfixed
LOG=results/trials/logs/runner_llm_hotfix.log
./trial_runner/bin/trial_runner --configs results/trials/configs/llm_hotfix_batch.jsonl --workers ${WORKERS:-2} \
  --out results/trials --model-dir models/trials --generations 1 \
  --llm-patience 4 --min-steps-llm 100 --llm-timeout-s 300 --best-data-mix hotfixed >> "$LOG" 2>&1
/ship-ai/rongqing/shared/pyenv-vllm/bin/python trial_runner/summarize_trials.py >> "$LOG" 2>&1
