#!/usr/bin/env bash
# H5-M v2 clean-room build + verify + eval. Runs on host ship@192.168.2.204.
# Usage: bash run_all.sh
set -euo pipefail
ROOT="${H5M2_ROOT:-/ship-ai/Hydrogen/h5/m2}"
PY="${H5M2_PY:-/ship-ai/venv/bin/python}"   # needs numpy (system python3 has no numpy)
cd "$ROOT/scripts"
mkdir -p "$ROOT/logs" "$ROOT/corpus" "$ROOT/index" "$ROOT/results"
echo "[$(date +%H:%M:%S)] 1/5 build corpus (filtered, lazy store)"
python3 build_corpus.py > "$ROOT/logs/build_corpus.log" 2>&1
echo "[$(date +%H:%M:%S)] 2/5 build BM25"
"$PY" build_bm25.py > "$ROOT/logs/build_bm25.log" 2>&1
echo "[$(date +%H:%M:%S)] 3/5 build symbol sqlite"
"$PY" build_symbol_index.py > "$ROOT/logs/build_symbol_index.log" 2>&1
echo "[$(date +%H:%M:%S)] 4/5 verify no forbidden content"
python3 verify_no_forbidden.py > "$ROOT/logs/verify_no_forbidden.log" 2>&1
echo "[$(date +%H:%M:%S)] 5/5 eval"
"$PY" eval_h5m.py > "$ROOT/logs/eval_h5m.log" 2>&1
echo "[$(date +%H:%M:%S)] done; see $ROOT/logs and $ROOT/results"