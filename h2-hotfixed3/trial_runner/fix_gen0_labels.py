#!/usr/bin/env python3
"""Fix data_mix provenance label for gen0 rows run on data_raw_early (label was fallback 'hotfixed')."""
import csv, json, glob, os
from pathlib import Path
ROOT = Path('/ship-ai/Hydrogen/h2-hotfixed')
OUT = ROOT / 'results' / 'trials'
CSV_PATH = OUT / 'trials.csv'
rows = list(csv.DictReader(open(CSV_PATH, encoding='utf-8')))
fields = list(rows[0].keys())
fixed = 0
for r in rows:
    if r['family'] != 'llm':
        continue
    cfg_path = r.get('config_path', '')
    try:
        c = json.load(open(cfg_path, encoding='utf-8'))
    except Exception:
        continue
    if 'data_raw_early' in str(c.get('data_dir', '')) or 'data_raw_early' in str(c.get('train_path', '')):
        if r.get('data_mix') != 'base':
            r['data_mix'] = 'base'
            fixed += 1
        if c.get('data_mix') != 'base':
            c['data_mix'] = 'base'
            json.dump(c, open(cfg_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
with open(CSV_PATH, 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
# also patch config JSONL files for early-data runs (so evolution children inherit 'base' + early paths)
for p in list((OUT / 'configs').glob('llm_gen0*.jsonl')):
    changed = False; out = []
    for l in open(p, encoding='utf-8'):
        if not l.strip(): continue
        c = json.loads(l)
        if 'data_raw_early' in str(c.get('data_dir', '')) and c.get('data_mix') != 'base':
            c['data_mix'] = 'base'; changed = True
        out.append(json.dumps(c, ensure_ascii=False) + '\n')
    if changed:
        open(p, 'w', encoding='utf-8').writelines(out)
print(f'[fix_labels] rows relabeled base: {fixed}; total rows {len(rows)}')
