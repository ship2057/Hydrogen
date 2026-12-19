#!/usr/bin/env python3
"""Fix CSV best_step from authoritative worker_out/<tid>/metrics.json (or result.json) when it lags; report changes."""
import csv, json
from pathlib import Path
OUT = Path('/ship-ai/Hydrogen/h2-hotfixed2/results/trials')
rows = list(csv.DictReader(open(OUT / 'trials.csv', encoding='utf-8'))); fields = list(rows[0].keys())
changed = []
for r in rows:
    tid = r['trial_id']; ms = None
    for cand in (OUT / 'worker_out' / tid / 'metrics.json', OUT / 'worker_out' / tid / 'result.json'):
        if cand.exists():
            try:
                ms = json.load(open(cand, encoding='utf-8')); break
            except Exception:
                pass
    if not ms:
        continue
    bs = ms.get('best_step')
    if bs is None:
        continue
    bs_s = str(int(bs)) if isinstance(bs, (int, float)) and float(bs).is_integer() else str(bs)
    old = r.get('best_step', '')
    if old != bs_s:
        r['best_step'] = bs_s; changed.append((tid, old, bs_s))
with open(OUT / 'trials.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
print('[fix_best_step] changed', len(changed), changed)
