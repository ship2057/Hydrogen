#!/usr/bin/env bash
# Independent verification entry point (verifier agent). Re-runs the audits; heavy replays are optional.
# Usage: bash verify/verify.sh [light|full]   (default: light; full adds 128/256 replays + ablations replay)
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/.." && pwd)"; cd "$ROOT"
MODE="${1:-light}"; mkdir -p verify/out/logs
run() { echo "=== $* ==="; "$@"; }
run python3 verify/scripts/check_old.py
run python3 verify/scripts/audit_data.py
run python3 verify/scripts/audit_images.py
run python3 verify/scripts/verify_model.py infer_go/models/h1_128.h1m infer_go/models/h1_256.h1m infer_go/models/variants/h1_128_full_s750.h1m infer_go/models/variants/h1_128_no_mem.h1m infer_go/models/variants/h1_128_no_comp.h1m infer_go/models/variants/h1_128_mlp_only.h1m
run python3 verify/scripts/selftest_ref.py
run python3 verify/scripts/audit_ablations.py
run python3 verify/scripts/audit_preds.py --samples 2
run python3 verify/scripts/audit_apk.py
run python3 verify/scripts/audit_android_evidence.py
run python3 verify/scripts/retrieval_audit.py --tag 128
run python3 verify/scripts/content_addressing.py --n 20
run python3 verify/scripts/cli_audit.py
if [ "$MODE" = "full" ]; then
  run python3 verify/scripts/replay.py --model infer_go/models/h1_128.h1m --prompts verify/out/prompts_open.json --tag 128_open
  run python3 verify/scripts/replay.py --model infer_go/models/h1_128.h1m --prompts verify/out/prompts_replay128.jsonl --tag 128_replay200
  run python3 verify/scripts/replay.py --model infer_go/models/h1_256.h1m --prompts verify/out/prompts_replay256.jsonl --tag 256_replay
  run python3 verify/scripts/replay_ablations.py --model128 infer_go/models/h1_128.h1m --variants "" --out-dir verify/out/replay_ablations_final
  run python3 verify/scripts/recompute_fid.py --tags full --langs zh --threads 4
  run python3 verify/scripts/recompute_clip_lpips.py
fi
echo 'verify.sh done. Raw evidence: verify/out/ ; report: verify/REPORT.md'