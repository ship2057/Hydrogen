#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Record data/worker/index hashes for H2-hotfixed3 R3 trials -> results/trials/data_version.json."""
import hashlib, json, os, time
from pathlib import Path

ROOT = Path('/ship-ai/Hydrogen/h2-hotfixed3')
OUT = ROOT / 'results' / 'trials'
DATA = ROOT / 'llm_train' / 'data_raw'
TOK = ROOT / 'llm_train' / 'tokenizer_hotfix3.json'
OLD_DATA = Path('/ship-ai/Hydrogen/h2-hotfixed/llm_train/data_raw')  # hotfixed1 baseline (old 122 LLM rows)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def finfo(p):
    p = Path(p)
    if p.exists() and p.is_file():
        st = p.stat()
        return {'path': str(p), 'bytes': st.st_size, 'mtime_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(st.st_mtime)), 'sha256': sha(p)}
    return None


def main():
    files = {}
    label_map = [
        ('v5/data_raw/train.jsonl', DATA / 'train.jsonl'), ('v5/data_raw/val.jsonl', DATA / 'val.jsonl'), ('v5/data_raw/test.jsonl', DATA / 'test.jsonl'),
        ('v5/data_raw/stats.json', DATA / 'stats.json'),
        ('v5/proxy/identity.jsonl', DATA / 'proxy' / 'identity.jsonl'), ('v5/proxy/dialogue.jsonl', DATA / 'proxy' / 'dialogue.jsonl'),
        ('v5/proxy/ir.jsonl', DATA / 'proxy' / 'ir.jsonl'), ('v5/proxy/code.jsonl', DATA / 'proxy' / 'code.jsonl'),
        ('v5/proxy/memory.jsonl', DATA / 'proxy' / 'memory.jsonl'),
        ('v5/tokenizer_hotfix3.json', TOK),
        ('v5/worker_canonical_llm_train_train_trial.py', ROOT / 'llm_train' / 'train_trial.py'),
        ('r3/worker_train_trial_r3.py', ROOT / 'trial_runner' / 'worker_train_trial_r3.py'),
        ('r3/r3_bucket_proxy.py', ROOT / 'trial_runner' / 'r3_bucket_proxy.py'),
        ('r3/make_trials_r3.py', ROOT / 'trial_runner' / 'make_trials_r3.py'),
        ('r3/main.go', ROOT / 'trial_runner' / 'main.go'),
        ('r3/bin_trial_runner', ROOT / 'trial_runner' / 'bin' / 'trial_runner'),
        ('v5/index/h2_hotfixed3_rag_raw.h2mi', ROOT / 'memory' / 'index' / 'h2_hotfixed3_rag_raw.h2mi'),
        ('v5/index/h2_hotfixed3_rag_summary.h2mi', ROOT / 'memory' / 'index' / 'h2_hotfixed3_rag_summary.h2mi'),
        ('v5/corpus/doc_source_map.csv', ROOT / 'memory' / 'corpus' / 'hotfixed3' / 'doc_source_map.csv'),
        ('v5/h2mem-linux-amd64', ROOT / 'memory' / 'bin' / 'h2mem-linux-amd64'),
        ('old/hotfixed1_data_raw_train.jsonl', OLD_DATA / 'train.jsonl'),
        ('old/hotfixed1_data_raw_val.jsonl', OLD_DATA / 'val.jsonl'),
        ('old/hotfixed1_tokenizer_hotfix.json', Path('/ship-ai/Hydrogen/h2-hotfixed/llm_train/tokenizer_hotfix.json')),
    ]
    for lbl, p in label_map:
        fi = finfo(p)
        if fi:
            files[lbl] = fi
    prev = OUT / 'data_version.json'
    prev_obj = json.load(open(prev)) if prev.exists() else None
    obj = {
        'recorded_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'new_r3_llm': {'data_mix': 'v5_balanced', 'description': 'v5 balanced-mix raw pool (before task_target_frac sampling); trial configs apply task_target_frac balanced sampler (or natural/ablation variants); proxy bucket files val-derived with precomputed top-8 hits', 'data_dir': str(DATA)},
        'old_122': {'description': 'carried r1/r2 rows: 108 LLM on hotfixed1 baseline data_raw (6,108 train) + 14 image round-1 set; NOT comparable to v5_balanced', 'data_dir': str(OLD_DATA)},
        'image': {'description': '14 carried round-1 image rows unchanged; canonical H2 r2 baseline 18.2107', 'data_source': 'H2-MemHyper 128 (150 zh even test scenes)'},
        'files': files,
        'previous_recorded_utc': prev_obj.get('recorded_utc') if prev_obj else None,
    }
    json.dump(obj, open(prev, 'w'), indent=2)
    print('[data_version_r3] recorded', obj['recorded_utc'], 'files', len(files))
    for k in ('v5/data_raw/train.jsonl', 'v5/data_raw/val.jsonl', 'v5/proxy/dialogue.jsonl', 'v5/proxy/memory.jsonl', 'v5/tokenizer_hotfix3.json', 'v5/index/h2_hotfixed3_rag_raw.h2mi'):
        if k in files:
            print(' ', k, files[k]['sha256'][:16], files[k]['bytes'])


if __name__ == '__main__':
    main()
