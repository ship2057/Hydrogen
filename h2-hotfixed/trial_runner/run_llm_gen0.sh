#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# LLM gen0 on data_raw_early (h2_base-derived) in 3 batches of 6; 4 workers on GPU0.
set -u
cd /ship-ai/Hydrogen/h2-hotfixed
LOG=results/trials/logs/runner_llm_gen0.log
for b in a b c; do
  echo "=== gen0 batch $b $(date -u +%H:%M:%S) ===" >> "$LOG"
  ./trial_runner/bin/trial_runner --configs results/trials/configs/llm_gen0_${b}.jsonl --workers 3 \
    --out results/trials --model-dir models/trials --generations 1 \
    --llm-patience 4 --min-steps-llm 100 --llm-timeout-s 300 >> "$LOG" 2>&1
done
echo "=== gen0 done $(date -u +%H:%M:%S) ===" >> "$LOG"
