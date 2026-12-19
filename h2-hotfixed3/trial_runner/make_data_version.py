#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Record hashes of the read-only data/tokenizer/worker used by round-2 LLM trials -> results/trials/data_version.json"""
import hashlib, json, os, time
from pathlib import Path
ROOT = Path('/ship-ai/Hydrogen/h2-hotfixed2')
OUT = ROOT / 'results' / 'trials'
DATA = Path('/ship-ai/Hydrogen/h2-hotfixed/llm_train/data_raw')
TOK = ROOT / 'llm_train' / 'tokenizer_hotfix.json'
WORKER = ROOT / 'llm_train' / 'train_trial.py'
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()
files = {}
for lbl, p in (('train.jsonl', DATA / 'train.jsonl'), ('val.jsonl', DATA / 'val.jsonl'), ('test.jsonl', DATA / 'test.jsonl'),
               ('proxy/identity.jsonl', DATA / 'proxy' / 'identity.jsonl'), ('proxy/ir.jsonl', DATA / 'proxy' / 'ir.jsonl'),
               ('proxy/code.jsonl', DATA / 'proxy' / 'code.jsonl'), ('stats.json', DATA / 'stats.json'),
               ('tokenizer_hotfix.json', TOK), ('train_trial.py', WORKER)):
    if p.exists():
        st = p.stat()
        files[lbl] = {'path': str(p), 'bytes': st.st_size, 'mtime_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(st.st_mtime)), 'sha256': sha(p)}
prev = OUT / 'data_version.json'
prev_obj = json.load(open(prev)) if prev.exists() else None
obj = {'recorded_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'data_dir': str(DATA), 'files': files}
if prev_obj:
    obj['previous_recorded_utc'] = prev_obj.get('recorded_utc')
    changed = [k for k in files if k not in prev_obj.get('files', {}) or prev_obj['files'][k]['sha256'] != files[k]['sha256']]
    obj['changed_since_previous'] = changed
json.dump(obj, open(prev, 'w'), indent=2)
print('[data_version] recorded', obj['recorded_utc'], 'changed_since_previous', obj.get('changed_since_previous'))
for k in ('train.jsonl', 'val.jsonl', 'proxy/identity.jsonl', 'tokenizer_hotfix.json', 'train_trial.py'):
    print(' ', k, files[k]['sha256'][:16], files[k]['bytes'], files[k]['mtime_utc'])
