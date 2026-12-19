#!/usr/bin/env bash
# Host Linux reference outputs for H2-hotfix APK cross-check (same h2cli source as APK libh2cli.so).
# Canonical RAG: K=3 C=600, template default; model tinyllm_hotfix3_balanced.h2m; index h2_rag_raw_llm.h2mi.
# Env overrides: MODEL INDEX H1MODEL H2CLI H1CLI OUT K C
set -eo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ANDROID_DIR="$(cd "$HERE/.." && pwd)"
HF="$(cd "$ANDROID_DIR/.." && pwd)"
if [ -z "$MODEL" ]; then MODEL="$HF/models/tinyllm_hotfix3_balanced.h2m"; fi
if [ -z "$INDEX" ]; then for c in "$HF/memory/index/h2_hotfixed3_rag_raw.h2mi" "$HF/memory/index/h2_rag_raw_llm.h2mi" "$HF/memory/index/h2_rag_raw.h2mi"; do [ -f "$c" ] && INDEX="$c" && break; done; fi
if [ -z "$H1MODEL" ]; then H1MODEL="$HF/h2_base/models/h1_128.h1m"; fi
if [ -z "$H2CLI" ]; then H2CLI="$HF/infer/bin/h2cli-linux-amd64"; fi
if [ -z "$H1CLI" ]; then H1CLI="$HF/infer/bin/h1cli-linux-amd64"; fi
if [ -z "$OUT" ]; then OUT="$ANDROID_DIR/test_results/host"; fi
if [ -z "$K" ]; then K=3; fi
if [ -z "$C" ]; then C=600; fi
if [ -z "$RP" ]; then RP=1.0; fi
if [ -z "$NG" ]; then NG=0; fi
GENCTL="-repetition-penalty $RP -no-repeat-ngram $NG"
mkdir -p "$OUT"
IR_PROMPT='任务: 将意图转换为 Hypercube IR JSON
输入: 嗨，在吗
IR:
'
CODE_PROMPT='请实现函数 concat：返回两个字符串 s1 与 s2 拼接后的结果。仅输出 Python 代码，不要解释。
函数签名: def concat(s1, s2):
'
# 1. identity RAG on
"$H2CLI" -llm-model "$MODEL" -mem-index "$INDEX" -context-hits "$K" -context-chars "$C" -prompt "你是谁" -max-new 96 -threads 2 $GENCTL -json > "$OUT/host_identity_rag.json"
# 2. identity RAG off
"$H2CLI" -llm-model "$MODEL" -no-mem-context -prompt "你是谁" -max-new 96 -threads 2 $GENCTL -json > "$OUT/host_identity_norag.json"
# 3. IR (W(u)) with RAG
"$H2CLI" -llm-model "$MODEL" -mem-index "$INDEX" -context-hits "$K" -context-chars "$C" -prompt "$IR_PROMPT" -max-new 256 -threads 2 $GENCTL -json > "$OUT/host_ir.json"
# 4. code with RAG
"$H2CLI" -llm-model "$MODEL" -mem-index "$INDEX" -context-hits "$K" -context-chars "$C" -prompt "$CODE_PROMPT" -max-new 320 -threads 2 $GENCTL -code-rename -json > "$OUT/host_code.json"
# 5. H1 image dispatch
"$H2CLI" -image-model "$H1MODEL" -prompt "红色圆形" -out "$OUT/host_img.png" -h1cli "$H1CLI" -json > "$OUT/host_image.json"
# 6. LLM + H1 image auto route (RAG on)
"$H2CLI" -llm-model "$MODEL" -mem-index "$INDEX" -context-hits "$K" -context-chars "$C" -prompt "请画一个红色圆形在蓝色背景上" -max-new 64 -threads 2 $GENCTL -image-model "$H1MODEL" -image-route auto -out "$OUT/host_auto.png" -h1cli "$H1CLI" -json > "$OUT/host_auto.json"
echo "host references written to $OUT (model=$MODEL index=$INDEX K=$K C=$C)"
