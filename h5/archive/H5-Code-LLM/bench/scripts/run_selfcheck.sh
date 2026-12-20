#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
"$VENV_PY" harness/run_eval.py selfcheck --exec-workers 8 2>&1 | tee logs/selfcheck.log
