#!/bin/bash
# stage final hotfixed2 artifacts to Orange Pi for independent verifier runs
set -e
R=/ship-ai/Hydrogen/h2-hotfixed2
op=HwHiAiUser@100.109.219.71
ssh -o BatchMode=yes $op 'mkdir -p /home/HwHiAiUser/h2hotfix2_verify/final /home/HwHiAiUser/h2hotfix2_verify/subsets'
scp -q $R/infer/bin/h2cli-linux-arm64 $R/infer/bin/h1cli-linux-arm64 $op:/home/HwHiAiUser/h2hotfix2_verify/final/
scp -q $R/models/tinyllm_hotfix2_*.h2m $op:/home/HwHiAiUser/h2hotfix2_verify/final/
scp -q $R/memory/index/h2_hotfixed2_rag_raw.h2mi $R/memory/index/h2_hotfixed2_rag_summary.h2mi $R/memory/index/h2_hotfixed2_rag_broken_compress.h2mi $R/memory/index/h2_hotfixed2_rag_raw_llm.h2mi $op:/home/HwHiAiUser/h2hotfix2_verify/final/ 2>/dev/null || true
scp -q $R/h2_base/models/h1_128.h1m $op:/home/HwHiAiUser/h2hotfix2_verify/final/ 2>/dev/null || true
scp -q $R/verify/work/identity_subset.jsonl $R/verify/work/ir_code_subset.jsonl $op:/home/HwHiAiUser/h2hotfix2_verify/final/ 2>/dev/null || true
ssh -o BatchMode=yes $op '/home/HwHiAiUser/h2hotfix2_verify/final/h2cli-linux-arm64 -selfcheck -json 2>&1 | head -3; uname -a; nproc'
