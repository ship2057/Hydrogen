#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Migrate carried 122 rows (r1/r2) into the R3 trials.csv header (append new columns blank/data_version),
rewrite paths to hotfixed3 copies (configs/logs/worker_out metadata), verify configs==config_used for old rows."""
import csv, hashlib, json, shutil
from pathlib import Path

ROOT = Path('/ship-ai/Hydrogen/h2-hotfixed3')
OUT = ROOT / 'results' / 'trials'
OLD = Path('/ship-ai/Hydrogen/h2-hotfixed2/results/trials')
MOCK_HEADER = Path('/tmp/r3_mock/out/trials.csv')


def header():
    with open(MOCK_HEADER, encoding='utf-8') as f:
        return next(csv.reader(f))


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def main():
    hdr = header()
    rows = list(csv.DictReader(open(OUT / 'archive_r2' / 'trials_122.csv', encoding='utf-8')))
    assert len(rows) == 122, len(rows)
    out = []
    mism = []
    for r in rows:
        tid = r['trial_id']
        # copy metadata worker_out (no big .pt files) from hotfixed2 if missing
        src = OLD / 'worker_out' / tid
        dst = OUT / 'worker_out' / tid
        if src.exists() and not (dst / 'config_used.json').exists():
            dst.mkdir(parents=True, exist_ok=True)
            for p in src.iterdir():
                if p.is_file() and p.suffix != '.pt' and p.name not in ('best.pt', 'last.pt', 'init.pt'):
                    shutil.copy2(p, dst / p.name)
        if (OUT / 'configs' / (tid + '.json')).exists() and (dst / 'config_used.json').exists():
            if sha(OUT / 'configs' / (tid + '.json')) != sha(dst / 'config_used.json'):
                mism.append(tid)
        nr = {k: '' for k in hdr}
        for k, v in r.items():
            if k in nr:
                nr[k] = v
        nr['data_version'] = 'hotfixed1_r1r2' if r['family'] == 'llm' else 'image_round1'
        # paths -> hotfixed3 where copied
        nr['trial_dir'] = str(dst)
        nr['config_path'] = str(OUT / 'configs' / (tid + '.json'))
        nr['log_path'] = str(OUT / 'logs' / (tid + '.log'))
        nr['result_path'] = str(dst / 'result.json')
        ck = r.get('ckpt_path', '')
        if r['family'] == 'image' and r['origin'] != 'baseline':
            newck = OUT / 'ckpts' / f'image_{tid}.pt'
            nr['ckpt_path'] = str(newck) if newck.exists() else ck
        # old LLM ckpts stay in h2-hotfixed2 (read-only); keep original path
        out.append(nr)
    with open(OUT / 'trials.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=hdr); w.writeheader(); w.writerows(out)
    print('[migrate_old_rows] rows', len(out), 'header cols', len(hdr), 'old configs!=config_used', mism)
    print('[migrate_old_rows] missing worker_out config_used:', [r['trial_id'] for r in out if not (Path(r['trial_dir']) / 'config_used.json').exists()][:10])
    print('[migrate_old_rows] data_version counts:', {v: sum(1 for r in out if r['data_version'] == v) for v in set(r['data_version'] for r in out)})


if __name__ == '__main__':
    main()
