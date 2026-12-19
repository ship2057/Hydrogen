#!/usr/bin/env python3
"""Restore canonical result configs/<trial_id>.json from worker_out/<trial_id>/config_used.json (what actually ran).
For trials with no config_used.json (image worker before this was added), leave runner config as-is but record that."""
import json, os, shutil
from pathlib import Path
import csv
ROOT = Path('/ship-ai/Hydrogen/h2-hotfixed2')
OUT = ROOT / 'results' / 'trials'
rows = list(csv.DictReader(open(OUT / 'trials.csv', encoding='utf-8'))) if (OUT / 'trials.csv').exists() else []
restored = 0; missing = 0
for r in rows:
    tid = r['trial_id']
    used = OUT / 'worker_out' / tid / 'config_used.json'
    cfg = OUT / 'configs' / (tid + '.json')
    if used.exists():
        shutil.copyfile(used, cfg)
        restored += 1
    else:
        # for image worker: out dir result path parent; config_used written by updated image_trial
        used2 = OUT / 'worker_out' / tid / 'config_used.json'
        if used2.exists():
            shutil.copyfile(used2, cfg); restored += 1
        else:
            missing += 1
print(f'[restore_configs] restored {restored} configs from config_used.json; missing {missing} (rows {len(rows)})')
