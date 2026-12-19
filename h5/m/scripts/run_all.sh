#!/usr/bin/env bash
# H5-M clean-room build + eval. Runs on host ship@192.168.2.201.
# Usage: bash run_all.sh
set -euo pipefail
ROOT="${H5M_ROOT:-/ship-ai/Hydrogen/h5/m}"
PY="${H5M_PY:-/ship-ai/venv/bin/python}"   # needs numpy (system python3 has no numpy)
cd "$ROOT/scripts"
mkdir -p "$ROOT/logs" "$ROOT/corpus" "$ROOT/index" "$ROOT/results"
echo "[$(date +%H:%M:%S)] 1/3 build corpus"
"$PY" build_corpus.py > "$ROOT/logs/build_corpus.log" 2>&1
echo "[$(date +%H:%M:%S)] 2/3 build BM25"
"$PY" build_bm25.py > "$ROOT/logs/build_bm25.log" 2>&1
echo "[$(date +%H:%M:%S)] 3/3 eval"
"$PY" eval_h5m.py > "$ROOT/logs/eval_h5m.log" 2>&1
echo "[$(date +%H:%M:%S)] done; see $ROOT/logs and $ROOT/results"
