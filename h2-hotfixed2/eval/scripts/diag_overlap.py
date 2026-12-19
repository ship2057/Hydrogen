import json, re, sys
from pathlib import Path
sys.path.insert(0, '/ship-ai/Hydrogen/h2-hotfixed/eval/scripts')
import eval_common as C
a = json.load(open('/ship-ai/Hydrogen/h2-hotfixed/results/eval/audit_no_hardcode.json'))
for o in a['overlap']:
    if o['set'] == 'ir': print('IR overlap examples:', o.get('examples'))
rows = []
for f in ('data/teacher_train.jsonl', 'data/teacher_val.jsonl', 'data/teacher_test.jsonl', 'data/all.jsonl'):
    p = C.HOTFIX_ROOT / f
    if p.exists():
        for l in p.read_text(encoding='utf-8').splitlines():
            if l.strip(): rows.append((f, json.loads(l)))
ir = [json.loads(l) for l in (C.HOTFIX_ROOT / 'data/eval/ir_eval.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
for er in ir:
    en = C.strip_punct(er['prompt'])
    hits = [(f, t.get('id'), t.get('prompt')) for f, t in rows if C.strip_punct(t.get('prompt', '')) == en]
    if hits:
        print('EVAL', er['id'], '| prompt:', er['prompt'][:90].replace(chr(10), ' | '))
        for h in hits[:4]: print('  TRAIN', h[0], h[1], '| id:', h[1], '| prompt:', (h[2] or '')[:90].replace(chr(10), ' | '))