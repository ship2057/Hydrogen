#!/usr/bin/env bash
# Qualitative probes for H1 (accepted + failure cases). Outputs JSON/PNG under results/qualitative/.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"
OUT="results/qualitative"; mkdir -p "$OUT"
CLI="infer_go/bin/h1cli-linux-amd64"
M="infer_go/models/h1_128.h1m"
probe() { # name prompt
  local name="$1" prompt="$2"
  "$CLI" -model "$M" -prompt "$prompt" -out "$OUT/$name.png" -json -debug > "$OUT/$name.json" 2> "$OUT/$name.err" || true
}
probe accept_red_circle "红色圆形"
probe accept_synonym_red_circle "红色圆圈"
probe accept_short_cn "红圆"
probe accept_blue_bg "红色圆形在蓝色背景上"
probe accept_wordorder_bg "在蓝色背景上有一个红色圆形"
probe accept_pair "红色圆形和蓝色三角"
probe accept_pair_wordorder "左边是绿色方块右边是紫色圆环"
probe accept_two "两个蓝色星形"
probe accept_left "大红色圆形在左边"
probe accept_right "蓝色圆环在右边"
probe accept_big "大绿色方块"
probe accept_small "小黄色爱心"
probe accept_en "a red circle on a blue background"
probe accept_en_pair "red circle and blue triangle"
probe accept_en_two "two blue stars"
probe accept_en_wordorder "on green background, a red heart"
probe reject_cat "猫"
probe reject_hello "hello"
probe reject_color_only "红色"
probe reject_unknown_phrase "a photo of a cat"
probe failure_three_objects "红色圆形和蓝色三角和绿色方块"
probe failure_relation "红色圆形在蓝色背景的左边"
python3 - <<'PY'
import json, glob, os
from pathlib import Path
rows=[]
for p in sorted(glob.glob('results/qualitative/*.json')):
    name=Path(p).stem
    try: j=json.load(open(p))
    except Exception: continue
    if not j.get('ok'):
        rows.append({'name':name,'ok':False,'error':j.get('error','')[:120]}); continue
    rows.append({'name':name,'ok':True,'prompt':j.get('prompt'),'tokens':[t['text'] for t in j.get('tokens',[])],
                 'layout':j.get('layout',{}).get('name'),'retrieval_queries':j.get('retrieval',{}).get('count'),
                 'ms_generate':j.get('ms_generate'),'out':j.get('out')})
import csv
with open('results/qualitative/summary.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['name','ok','prompt','tokens','layout','retrieval_queries','ms_generate','out','error']); w.writeheader()
    for r in rows:
        r['tokens']=' '.join(r.get('tokens',[])); w.writerow(r)
print('wrote',len(rows))
PY
