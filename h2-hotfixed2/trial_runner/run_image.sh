#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Image-hypercube gen0 (baseline + 9 trials) + evolution round 1 (4 children) + summarize.
set -u
cd /ship-ai/Hydrogen/h2-hotfixed
LOG=results/trials/logs/runner_image.log
echo "=== image gen0 $(date -u +%H:%M:%S) ===" >> "$LOG"
./trial_runner/bin/trial_runner --configs results/trials/configs/image_gen0.jsonl --workers ${WORKERS:-2} \
  --out results/trials --model-dir models/trials --generations 1 \
  --image-patience 2 --min-steps-image 200 --image-timeout-s 420 --best-data-mix hotfixed >> "$LOG" 2>&1
echo "=== image evolve $(date -u +%H:%M:%S) ===" >> "$LOG"
./trial_runner/bin/trial_runner --configs results/trials/configs/image_gen0.jsonl --workers ${WORKERS:-2} \
  --out results/trials --model-dir models/trials --evolve-rounds 1 --pop-size 4 --elites 3 \
  --image-patience 2 --min-steps-image 200 --image-timeout-s 420 --best-data-mix hotfixed >> "$LOG" 2>&1
/ship-ai/rongqing/shared/pyenv-vllm/bin/python trial_runner/summarize_trials.py >> "$LOG" 2>&1
echo "=== image done $(date -u +%H:%M:%S) ===" >> "$LOG"
