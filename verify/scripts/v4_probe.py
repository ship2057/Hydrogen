#!/usr/bin/env python3
# Independent probe of read-only v4 baseline (tesseract_img/text_cond alias CLI) on H1-style prompts.
import hashlib, json, os, subprocess
ROOT = '/home/ship-2057/dsh-space/tai'
V4DIR = os.path.join(ROOT, 'tesseract_img')
CLI = os.path.join(V4DIR, 'deploy/bin/imgclitext-alias-linux-amd64')
OUT = os.path.join(ROOT, 'hydrogen_h1/verify/out')
os.makedirs(OUT, exist_ok=True)
prompts = [
    '红色圆形', '红色圆形在蓝色背景上', '两个蓝色星形', 'red circle',
    '红色圆形和蓝色三角', 'red circle on blue background', 'blue star',
    '圆', '圆环', '三角', '菱形', '加号', '十字', '六边形', '爱心', '条纹', '网格', '圆点',
    '红色圆', '蓝色方块', '绿色三角', '两个红色圆形', '红色圆形在绿色背景上',
    'a red circle', 'two blue stars', 'a green triangle on yellow background',
]
rows = []
for p in prompts:
    r = subprocess.run([CLI, '-label', p, '-json'], cwd=V4DIR, capture_output=True, text=True)
    try: d = json.loads(r.stdout)
    except Exception: d = {}
    rows.append({'prompt': p, 'returncode': r.returncode, 'ok': d.get('ok'), 'match_source': d.get('match_source'), 'canonical': d.get('canonical'), 'error_head': (d.get('error') or '')[:120]})
with open(os.path.join(OUT, 'v4_probe.json'), 'w') as f:
    json.dump({'cli': CLI, 'cli_sha256': hashlib.sha256(open(CLI,'rb').read()).hexdigest(), 'rows': rows}, f, indent=2, ensure_ascii=False)
with open(os.path.join(OUT, 'v4_probe.csv'), 'w') as f:
    f.write('prompt\treturncode\tok\tmatch_source\tcanonical\terror_head\n')
    for x in rows: f.write('\t'.join(str(x[k]) for k in ('prompt','returncode','ok','match_source','canonical','error_head')) + '\n')
rej = sum(1 for x in rows if x['returncode'] != 0 and x['ok'] is False and x['match_source'] == 'none')
print(json.dumps({'total': len(rows), 'rejected_unknown': rej, 'accepted': len(rows)-rej, 'accepted_prompts': [x['prompt'] for x in rows if x['ok']]}, ensure_ascii=False))