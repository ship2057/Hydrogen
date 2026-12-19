#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Generate 100 diverse gen0 LLM trial configs for H2-hotfixed2 round 2 (v4 worker compatible).
Data: /ship-ai/Hydrogen/h2-hotfixed/llm_train/data_raw (read-only, baseline hotfixed data); tokenizer: hotfixed2 copy.
All trials: batch_size=8 x grad_accum=4 (~3.5GB/worker), max_seq=1024, 300-600 micro steps, eval_every=150,
early_stop=2, proxy_eval on (20 identity/boundary + 12 IR + 6 code val-derived rows).
Knobs: refiner T/nodes/routing/tau/entropy/balance/alpha/top-k/noise; retrieval_k/chars; identity_oversample;
refusal_oversample; task_oversample (v4-style mix ir/memory/long_context x2); lr/min_lr/wd/dropout/warmup;
steps; model_size; seed.
"""
import json, math, random, collections
from pathlib import Path

ROOT = Path('/ship-ai/Hydrogen/h2-hotfixed2')
OUT = ROOT / 'results' / 'trials' / 'configs'
OUT.mkdir(parents=True, exist_ok=True)
DATA_DIR = '/ship-ai/Hydrogen/h2-hotfixed/llm_train/data_raw'
TOK = str(ROOT / 'llm_train' / 'tokenizer_hotfix.json')
rng = random.Random(20261219)

def logu(a, b):
    return math.exp(rng.uniform(math.log(a), math.log(b)))

def pick(seq):
    return rng.choice(seq)

V4_MIX = {'ir': 2, 'memory': 2, 'long_context': 2}
BASE = dict(routing='content', refiner_steps=4, refiner_nodes=8, refiner_tau=1.0, entropy_lambda=0.01, balance_lambda=0.01,
            alpha_init=0.1, refiner_top_k=0, noise=0.0, retrieval_k=3, retrieval_chars=600, identity_oversample=2.5,
            refusal_oversample=1.0, task_oversample=dict(V4_MIX), lr=1e-3, min_lr=1e-4, weight_decay=0.1,
            dropout=0.0, warmup=60, steps=600, model_size='base', seed=20261225)
anchors = [
    dict(BASE),  # pre-registered-like reference (T4/n8/content, lr1e-3, id2.5, refusal1.0, task mix, 600 micro)
    dict(BASE, routing='none', refiner_steps=0),  # no-refiner control
    dict(BASE, routing='random'),                 # random-routing control
    dict(BASE, retrieval_k=0, retrieval_chars=0), # no-memory control
    dict(BASE, retrieval_k=8, retrieval_chars=600),
    dict(BASE, refusal_oversample=2.0, task_oversample={}),  # refusal-oversample probe
    dict(BASE, refiner_steps=0, routing='none', refusal_oversample=2.0),  # no-refiner + refusal oversample
]
rows = []
for i in range(100):
    if i < len(anchors):
        c = dict(anchors[i])
    else:
        routing = pick(['content'] * 6 + ['random'] * 2 + ['none'] * 2)
        steps = 0 if routing == 'none' else pick([2, 4, 4, 4, 6])
        k = pick([0, 2, 3, 3, 3, 4, 6, 8])
        if k == 0:
            chars = 0
        elif k <= 2:
            chars = pick([300, 450, 600])
        elif k <= 4:
            chars = pick([300, 450, 600, 600])
        else:
            chars = pick([450, 600])
        c = dict(
            routing=routing, refiner_steps=steps, refiner_nodes=pick([4, 8, 8, 16]),
            refiner_tau=round(logu(0.35, 2.5), 3),
            entropy_lambda=pick([0.0, 0.005, 0.01, 0.01, 0.02, 0.04, 0.06]),
            balance_lambda=pick([0.0, 0.005, 0.01, 0.01, 0.02, 0.04, 0.06]),
            alpha_init=round(logu(0.02, 0.5), 4),
            refiner_top_k=pick([0, 0, 0, 2, 4, 8]),
            noise=pick([0.0, 0.0, 0.0, 0.02, 0.05, 0.08]),
            retrieval_k=k, retrieval_chars=chars,
            identity_oversample=pick([1.0, 1.5, 2.0, 2.5, 2.5, 3.0, 4.0]),
            refusal_oversample=pick([1.0, 1.0, 1.0, 1.5, 2.0, 3.0]),
            task_oversample=(dict(V4_MIX) if pick([1, 1, 1, 0]) else {}),
            lr=round(logu(5e-4, 2.5e-3), 6),
            min_lr=pick([5e-5, 1e-4, 1.5e-4, 2e-4]),
            weight_decay=pick([0.02, 0.05, 0.1, 0.1, 0.15, 0.2]),
            dropout=pick([0.0, 0.0, 0.0, 0.05, 0.1, 0.15]),
            warmup=pick([30, 40, 60, 60, 80, 100, 120]),
            steps=pick([300, 300, 400, 400, 400, 500, 600]),
            model_size=pick(['base', 'base', 'base', 'small']),
            seed=pick([20261225] * 8 + [20261219, 20261220, 20261221, 20261226, 20261227]),
        )
    tid = f'llm_r2_g0_{i:03d}'
    cfg = {
        'trial_id': tid, 'tag': tid, 'family': 'llm', 'origin': 'initial', 'generation': 0,
        'data_dir': DATA_DIR, 'tokenizer': TOK, 'train_path': '', 'val_path': '',
        'data_mix': 'hotfixed', 'seed': c['seed'], 'steps': c['steps'], 'batch_size': 8, 'grad_accum': 4,
        'max_seq': 1024, 'dtype': 'bf16', 'grad_clip': 1.0, 'device': 'cuda',
        'lr': c['lr'], 'min_lr': c['min_lr'], 'warmup': c['warmup'], 'weight_decay': c['weight_decay'],
        'dropout': c['dropout'], 'eval_every': 150, 'log_every': 100, 'save_every': 0, 'early_stop': 2,
        'proxy_eval': True, 'proxy_n_identity': 20, 'proxy_n_ir': 12, 'proxy_n_code': 6, 'proxy_max_new': 40,
        'model_size': c['model_size'], 'vocab_size': 4096, 'd_model': 512, 'n_layers': 6, 'n_heads': 8, 'ffn_dim': 1408,
        'rope_theta': 10000.0, 'norm_eps': 1e-5,
        'use_refiner': (c['routing'] != 'none' and c['refiner_steps'] > 0),
        'refiner_steps': c['refiner_steps'], 'refiner_nodes': c['refiner_nodes'], 'refiner_dim': 64,
        'routing': c['routing'], 'refiner_tau': c['refiner_tau'], 'entropy_lambda': c['entropy_lambda'],
        'balance_lambda': c['balance_lambda'], 'alpha_init': c['alpha_init'], 'refiner_top_k': c['refiner_top_k'],
        'noise': c['noise'], 'retrieval_k': c['retrieval_k'], 'retrieval_chars': c['retrieval_chars'],
        'identity_oversample': c['identity_oversample'], 'refusal_oversample': c['refusal_oversample'],
        'task_oversample': c['task_oversample'],
    }
    rows.append(cfg)

path = OUT / 'llm_r2_gen0.jsonl'
with open(path, 'w', encoding='utf-8') as f:
    for c in rows:
        f.write(json.dumps(c, ensure_ascii=False) + '\n')
cov = {k: dict(collections.Counter(str(c[k]) for c in rows)) for k in
       ('routing', 'refiner_steps', 'refiner_nodes', 'refiner_top_k', 'retrieval_k', 'retrieval_chars',
        'identity_oversample', 'refusal_oversample', 'steps', 'model_size', 'seed', 'lr', 'weight_decay',
        'dropout', 'warmup', 'entropy_lambda', 'balance_lambda', 'refiner_tau', 'alpha_init', 'noise')}
cov['task_oversample_x2'] = dict(collections.Counter(('v4mix' if c['task_oversample'] else 'none') for c in rows))
json.dump({'n': len(rows), 'path': str(path), 'coverage': cov}, open(OUT / 'llm_r2_gen0_coverage.json', 'w'), indent=2)
print('[make_trials_r2] wrote', len(rows), 'configs ->', path)
for k in ('routing', 'refiner_steps', 'refiner_nodes', 'refiner_top_k', 'retrieval_k', 'steps', 'model_size', 'identity_oversample', 'refusal_oversample', 'task_oversample_x2', 'seed'):
    print(' ', k, cov[k])
