#!/usr/bin/env bash
# Shared environment for H5 code benchmarks (run on 204, the model host).
set -euo pipefail
BENCH_DIR="${BENCH_DIR:-/ship-ai/Hydrogen/h5/code/bench}"
VENV_PY="${VENV_PY:-/ship-ai/Hydrogen/h5/code/venv/bin/python}"
BASE_MODEL="${BASE_MODEL:-/ship-ai/Hydrogen/h5/code/models/Qwen2.5-Coder-1.5B-Instruct}"
TEACHER_URL="${TEACHER_URL:-http://127.0.0.1:21650/v1}"
TEACHER_MODEL="${TEACHER_MODEL:-teacher}"
cd "$BENCH_DIR"
mkdir -p logs results/runs
