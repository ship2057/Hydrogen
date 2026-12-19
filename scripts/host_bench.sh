#!/usr/bin/env bash
# Host latency/memory bench for H1 (single pinned core, GOMAXPROCS=1). Shared host; record loadavg.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
OUT="$ROOT/results/latency"; mkdir -p "$OUT"
CLI="$ROOT/infer_go/bin/h1cli-linux-amd64"
M128="$ROOT/infer_go/models/h1_128.h1m"
M256="$ROOT/infer_go/models/h1_256.h1m"
run() { # tag model prompt ablate reps warmup
  local tag="$1" model="$2" prompt="$3" ablate="$4" reps="$5" warmup="$6"
  echo "[bench] $tag ..."
  taskset -c 0 env GOMAXPROCS=1 "$CLI" -model "$model" -prompt "$prompt" -ablate "$ablate" -bench -reps "$reps" -warmup "$warmup" -json > "$OUT/$tag.json" 2> "$OUT/$tag.stderr" || echo "FAIL $tag"
}
{
  echo "loadavg_start=$(cat /proc/loadavg)"
  echo "date_start=$(date -Is)"
  echo "cpu=$(lscpu | grep 'Model name' | sed 's/.*: //' | xargs) cores=$(nproc)"
} > "$OUT/env.txt"
run host_128_full "$M128" "红色圆形在蓝色背景上" none 40 5
run host_128_no_exec "$M128" "红色圆形在蓝色背景上" no_exec 40 5
run host_128_random_routing "$M128" "红色圆形在蓝色背景上" random_routing 40 5
run host_128_fixed_routing "$M128" "红色圆形在蓝色背景上" fixed_routing 40 5
run host_128_sparse "$M128" "红色圆形在蓝色背景上" sparse 40 5
run host_128_no_memory "$M128" "红色圆形在蓝色背景上" no_memory 40 5
run host_128_broken_compress "$M128" "红色圆形在蓝色背景上" broken_compress 40 5
run host_128_no_pair "$M128" "红色圆形和蓝色三角" no_pair 40 5
run host_128_random_retrieval "$M128" "红色圆形在蓝色背景上" random_retrieval 40 5
if [ -f "$M256" ]; then run host_256_full "$M256" "红色圆形在蓝色背景上" none 25 3; fi
echo "loadavg_end=$(cat /proc/loadavg)" >> "$OUT/env.txt"
echo "date_end=$(date -Is)" >> "$OUT/env.txt"
python3 "$ROOT/scripts/latency_csv.py"
