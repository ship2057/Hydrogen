#!/usr/bin/env bash
# Host Linux reference outputs for H2 APK cross-check (same h2cli source as APK's libh2cli.so).
# Env overrides: MODEL INDEX H1MODEL H2CLI H1CLI OUT
set -eo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ANDROID_DIR="$(cd "$HERE/.." && pwd)"
H2="$(cd "$ANDROID_DIR/.." && pwd)"
if [ -z "$MODEL" ]; then MODEL="$H2/models/tinyllm_hc.h2m"; fi
if [ -z "$INDEX" ]; then INDEX="$H2/memory/index/h2_index_raw.h2mi"; fi
if [ -z "$H1MODEL" ]; then H1MODEL="$H2/h1_ref/h1_128.h1m"; fi
if [ -z "$H2CLI" ]; then H2CLI="$H2/runtime/bin/h2cli-linux-amd64"; fi
if [ -z "$H1CLI" ]; then H1CLI="$H2/runtime/bin/h1cli-linux-amd64"; fi
if [ -z "$OUT" ]; then OUT="$ANDROID_DIR/test_results/host"; fi
mkdir -p "$OUT"
"$H2CLI" -llm-model "$MODEL" -prompt "你是谁" -max-new 32 -threads 2 -json > "$OUT/host_llm_nocxt.json"
"$H2CLI" -llm-model "$MODEL" -mem-index "$INDEX" -context-hits 2 -context-chars 400 -prompt "你是谁" -max-new 32 -threads 2 -json > "$OUT/host_llm.json"
"$H2CLI" -image-model "$H1MODEL" -prompt "红色圆形" -out "$OUT/host_img.png" -h1cli "$H1CLI" -json > "$OUT/host_image.json"
"$H2CLI" -llm-model "$MODEL" -mem-index "$INDEX" -context-hits 2 -context-chars 400 -prompt "请画一个红色圆形在蓝色背景上" -max-new 32 -threads 2 -image-model "$H1MODEL" -image-route auto -out "$OUT/host_auto.png" -h1cli "$H1CLI" -json > "$OUT/host_auto.json"
"$H2CLI" -llm-model "$MODEL" -mem-index "$INDEX" -context-hits 2 -context-chars 400 -prompt "In package queue, where is QueueEncodeLease defined?" -max-new 16 -threads 2 -json > "$OUT/host_mem.json"
echo "host references written to $OUT (model=$MODEL)"
