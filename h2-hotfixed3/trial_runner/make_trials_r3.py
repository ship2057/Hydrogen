#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Generate 100 gen0 LLM trial configs for H2-hotfixed3 (R3: v5 balanced data, task-bucket selection).

Data: /ship-ai/Hydrogen/h2-hotfixed3/llm_train/data_raw (v5 balanced-mix raw pool, ~9k rows) + tokenizer_hotfix3.json.
All trials: batch8 x grad_accum4, max_seq=1024, 300-600 micro steps, eval_every=150, early_stop=2 (val_loss only),
proxy_eval on -> R3 bucket proxies (identity/refusal, dialogue, IR valid+intent, code compile+unit tests, memory)
+ per-trial ablations (no_refiner, random_routing, no_rag); primary_metric = task_composite (higher better).
Search space: refiner T/nodes/routing/tau/entropy/balance/alpha/top-k/noise; k/chars; lr/min_lr/wd/dropout/warmup;
steps; model_size; seed; data regime: balanced task_target_frac (mixA/B/C, identity_short_only), natural mix
(task_target_frac {}), and ablation configs (no_refiner T0/none, random_routing, no-memory k0, task_include subsets).
"""
import json, math, random, collections
from pathlib import Path

ROOT = Path('/ship-ai/Hydrogen/h2-hotfixed3')
OUT = ROOT / 'results' / 'trials' / 'configs'
OUT.mkdir(parents=True, exist_ok=True)
DATA_DIR = str(ROOT / 'llm_train' / 'data_raw')
TOK = str(ROOT / 'llm_train' / 'tokenizer_hotfix3.json')
rng = random.Random(20261219)

def logu(a, b):
    return math.exp(rng.uniform(math.log(a), math.log(b)))

def pick(seq):
    return rng.choice(seq)

MIX_A = {'identity': 0.24, 'dialogue': 0.12, 'ir': 0.24, 'code': 0.24, 'memory': 0.12, 'long_context': 0.04}
MIX_B = {'identity': 0.20, 'dialogue': 0.15, 'ir': 0.20, 'code': 0.20, 'memory': 0.15, 'long_context': 0.10}
MIX_C = {'identity': 0.18, 'dialogue': 0.24, 'ir': 0.18, 'code': 0.18, 'memory': 0.14, 'long_context': 0.08}
MIX_CODE = {'identity': 0.15, 'dialogue': 0.10, 'ir': 0.20, 'code': 0.40, 'memory': 0.10, 'long_context': 0.05}
MIX_ID = {'identity': 0.36, 'dialogue': 0.12, 'ir': 0.20, 'code': 0.20, 'memory': 0.08, 'long_context': 0.04}
MIX_IR = {'identity': 0.18, 'dialogue': 0.12, 'ir': 0.38, 'code': 0.20, 'memory': 0.08, 'long_context': 0.04}
MIX_S2 = {'identity': 0.14, 'dialogue': 0.11, 'ir': 0.27, 'code': 0.275, 'memory': 0.125, 'long_context': 0.08}  # pre-registered Balanced s2 mix (configs_h3_*_s2.json)
MIX_LEAD = {'identity': 0.18, 'dialogue': 0.11, 'ir': 0.25, 'code': 0.26, 'memory': 0.13, 'long_context': 0.07}  # lead-confirmed pre-registered Balanced mix for R3 anchor (no nameaug, no 3.0 identity oversample)
MIX_S2 = {'identity': 0.14, 'dialogue': 0.11, 'ir': 0.27, 'code': 0.275, 'memory': 0.125, 'long_context': 0.08}  # pre-reg Balanced stage2 mix (configs_h3_*_s2.json)
V4MIX = {'ir': 2, 'memory': 2, 'long_context': 2}

def make_cfg(i, c):
    tid = f'llm_r3_g0_{i:03d}'
    balanced = bool(c.get('task_target_frac'))
    cfg = {
        'trial_id': tid, 'tag': tid, 'family': 'llm', 'origin': 'initial', 'generation': 0,
        'anchor': c.get('anchor', ''),
        'data_dir': DATA_DIR, 'tokenizer': TOK, 'train_path': '', 'val_path': '',
        'data_mix': 'v5_balanced', 'data_version': 'v5_balanced',
        'seed': c['seed'], 'steps': c['steps'], 'batch_size': 8, 'grad_accum': 4, 'max_seq': 1024,
        'dtype': 'bf16', 'grad_clip': 1.0, 'device': 'cuda',
        'lr': c['lr'], 'min_lr': c['min_lr'], 'warmup': c['warmup'], 'weight_decay': c['weight_decay'],
        'dropout': c['dropout'], 'eval_every': 150, 'log_every': 100, 'save_every': 0, 'early_stop': 2,
        'proxy_eval': True, 'proxy_n_identity': 10, 'proxy_n_dialogue': 8, 'proxy_n_ir': 10, 'proxy_n_code': 8,
        'proxy_n_memory': 8, 'proxy_max_new': 96,
        'bucket_n_identity': 10, 'bucket_n_dialogue': 8, 'bucket_n_ir': 10, 'bucket_n_code': 8, 'bucket_n_memory': 8,
        'bucket_max_new_identity': 48, 'bucket_max_new_dialogue': 48, 'bucket_max_new_ir': 80,
        'bucket_max_new_code': 96, 'bucket_max_new_memory': 64,
        'ablation_n_identity': 4, 'ablation_n_dialogue': 4, 'ablation_n_ir': 4, 'ablation_n_code': 3, 'ablation_n_memory': 3,
        'model_size': c['model_size'], 'vocab_size': 4096, 'd_model': 512, 'n_layers': 6, 'n_heads': 8, 'ffn_dim': 1408,
        'rope_theta': 10000.0, 'norm_eps': 1e-5,
        'use_refiner': (c['routing'] != 'none' and c['refiner_steps'] > 0),
        'refiner_steps': c['refiner_steps'], 'refiner_nodes': c['refiner_nodes'], 'refiner_dim': 64,
        'routing': c['routing'], 'refiner_tau': c['refiner_tau'], 'entropy_lambda': c['entropy_lambda'],
        'balance_lambda': c['balance_lambda'], 'alpha_init': c['alpha_init'], 'refiner_top_k': c['refiner_top_k'],
        'noise': c['noise'], 'retrieval_k': c['retrieval_k'], 'retrieval_chars': c['retrieval_chars'],
        'identity_oversample': c['identity_oversample'], 'refusal_oversample': c['refusal_oversample'],
        'task_oversample': c['task_oversample'],
        'task_target_frac': c['task_target_frac'], 'epoch_size': (c['steps'] * 8 if balanced else 0),
        'task_include': c.get('task_include', []), 'identity_short_only': c['identity_short_only'],
    }
    return cfg

def rand_params(regime):
    if regime == 'natural':
        id_os = pick([2.0, 2.5, 2.5, 3.0])
        ref_os = pick([1.0, 1.0, 1.5])
        tov = pick([dict(V4MIX), dict(V4MIX), {}])
        short = False
        tgt = {}
    else:
        id_os = 1.0; ref_os = 1.0; tov = {}; tgt = regime; short = (pick([1, 1, 0]) == 1)
    routing = pick(['content'] * 7 + ['random'] * 2 + ['none'])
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
    return dict(
        routing=routing, refiner_steps=steps, refiner_nodes=pick([4, 8, 8, 16]),
        refiner_tau=round(logu(0.35, 2.5), 3),
        entropy_lambda=pick([0.0, 0.005, 0.01, 0.01, 0.02, 0.04, 0.06]),
        balance_lambda=pick([0.0, 0.005, 0.01, 0.01, 0.02, 0.04, 0.06]),
        alpha_init=round(logu(0.02, 0.5), 4), refiner_top_k=pick([0, 0, 0, 2, 4, 8]),
        noise=pick([0.0, 0.0, 0.0, 0.02, 0.05, 0.08]),
        retrieval_k=k, retrieval_chars=chars,
        identity_oversample=id_os, refusal_oversample=ref_os, task_oversample=tov,
        task_target_frac=tgt, identity_short_only=short,
        lr=round(logu(5e-4, 2.5e-3), 6), min_lr=pick([5e-5, 1e-4, 1.5e-4, 2e-4]),
        weight_decay=pick([0.02, 0.05, 0.1, 0.1, 0.15, 0.2]),
        dropout=pick([0.0, 0.0, 0.0, 0.05, 0.1, 0.15]),
        warmup=pick([30, 40, 60, 60, 80, 100, 120]),
        steps=pick([300, 300, 400, 400, 400, 500, 600]),
        model_size=pick(['base', 'base', 'base', 'small']),
        seed=pick([20261225] * 8 + [20261219, 20261220, 20261221, 20261226, 20261227]),
    )

# ---- 10 designed anchors/controls/ablations ----
BAL = dict(identity_oversample=1.0, refusal_oversample=1.0, task_oversample={}, identity_short_only=True,
           lr=8e-4, min_lr=5e-5, weight_decay=0.1, dropout=0.0, warmup=100, steps=600, model_size='base', seed=20261225,
           retrieval_k=3, retrieval_chars=600, refiner_tau=1.0, entropy_lambda=0.01, balance_lambda=0.01, alpha_init=0.1,
           refiner_top_k=0, noise=0.0, refiner_nodes=8)
anchors = [
    # 0 PRE-REGISTERED Balanced reference (llm-agent: h3 stage2 configs_h3_base_s2.json, base/T0, no refiner),
    # adapted to trial budget: same task_target_frac MIX_S2, identity_short_only=True, K3/C600, lr 8e-4, min_lr 5e-5,
    # warmup 100, wd .1, seed 20261225, base; single-stage 600 micro steps b8/g4 (=150 opt), epoch_size=steps*batch=4800,
    # eval_every=150, early_stop=2 (pre-reg final is 2-stage: s1 1200 IR/code + s2 1600 balanced, bs16xga2, epoch_size 14000).
    dict(BAL, routing='content', refiner_steps=0, task_target_frac=dict(MIX_S2), anchor='prereg_h3_base_s2_adapted'),
    # 1 refiner + lead-confirmed mix variant (T4/n8/content, identity .18/dialogue .11/IR .25/code .26/memory .13/long .07)
    dict(BAL, routing='content', refiner_steps=4, task_target_frac=dict(MIX_LEAD), anchor='balanced_refiner_leadmix_adapted'),
    # 2 no_refiner control (T0/none) on balanced mixA
    dict(BAL, routing='none', refiner_steps=0, task_target_frac=dict(MIX_A), identity_short_only=False, lr=1e-3, anchor='no_refiner_control'),
    # 3 random_routing control on balanced mixA
    dict(BAL, routing='random', refiner_steps=4, task_target_frac=dict(MIX_A), identity_short_only=False, lr=1e-3, anchor='random_routing_control'),
    # 4 no-memory (k0/ch0) on balanced mixA
    dict(BAL, routing='content', refiner_steps=4, task_target_frac=dict(MIX_A), identity_short_only=False, lr=1e-3, retrieval_k=0, retrieval_chars=0, anchor='no_memory_control'),
    # 5 natural mix (no balanced sampling; v4-style oversampling), v4-like reference
    dict(BAL, routing='content', refiner_steps=4, task_target_frac={}, identity_short_only=False, identity_oversample=2.5,
         task_oversample=dict(V4MIX), lr=1e-3, anchor='natural_mix_reference'),
    # 6 balanced mixB + identity_short_only
    dict(BAL, routing='content', refiner_steps=4, task_target_frac=dict(MIX_B), lr=1e-3, anchor='balanced_mixB_shortid'),
    # 7 natural + no_refiner ablation
    dict(BAL, routing='none', refiner_steps=0, task_target_frac={}, identity_short_only=False, identity_oversample=2.5,
         task_oversample=dict(V4MIX), lr=1e-3, anchor='ablation_natural_no_refiner'),
    # 8 natural + random_routing ablation
    dict(BAL, routing='random', refiner_steps=4, task_target_frac={}, identity_short_only=False, identity_oversample=2.5,
         task_oversample=dict(V4MIX), lr=1e-3, anchor='ablation_natural_random_routing'),
    # 9 balanced mixC dialogue-heavy
    dict(BAL, routing='content', refiner_steps=4, task_target_frac=dict(MIX_C), identity_short_only=False, lr=1e-3, anchor='balanced_mixC_dialogue'),
]
rows = []
for i in range(100):
    if i < len(anchors):
        c = dict(anchors[i])
    elif i < 18:
        # explicit ablation/special matrix: 4 no_refiner, 3 random_routing, 2 no-memory, 3 task_include subsets, 3 mix_id/mix_ir
        kind = ['no_refiner', 'no_refiner', 'no_refiner', 'no_refiner', 'random_routing', 'random_routing', 'random_routing',
                'no_memory', 'no_memory', 'task_include', 'task_include', 'task_include', 'mix_id', 'mix_ir', 'balanced_id_short'][i - 10]
        reg = pick([MIX_A, MIX_B, MIX_C])
        c = rand_params(reg)
        if kind == 'no_refiner':
            c.update(routing='none', refiner_steps=0, task_target_frac=reg, identity_short_only=False)
        elif kind == 'random_routing':
            c.update(routing='random', refiner_steps=pick([2, 4]), task_target_frac=reg, identity_short_only=False)
        elif kind == 'no_memory':
            c.update(retrieval_k=0, retrieval_chars=0, task_target_frac=reg, identity_short_only=False)
        elif kind == 'task_include':
            c.update(task_target_frac={}, task_include=pick([['identity', 'dialogue'], ['ir', 'code', 'memory', 'dialogue'], ['identity', 'ir', 'code']]),
                     identity_oversample=pick([2.0, 2.5]), refusal_oversample=1.0, task_oversample=pick([dict(V4MIX), {}]))
        elif kind == 'mix_id':
            c.update(task_target_frac=dict(MIX_ID), identity_short_only=False)
        elif kind == 'mix_ir':
            c.update(task_target_frac=dict(MIX_IR), identity_short_only=False)
        elif kind == 'balanced_id_short':
            c.update(task_target_frac=reg, identity_short_only=True)
        c['steps'] = pick([400, 600])
    else:
        regime = pick(['balanced'] * 58 + ['natural'] * 27 + ['ablate'] * 15)
        if regime == 'ablate':
            kind = pick(['no_refiner', 'random_routing', 'no_memory', 'task_include', 'mix_id', 'mix_ir'])
            c = rand_params(pick([MIX_A, MIX_B, MIX_C]))
            if kind == 'no_refiner':
                c.update(routing='none', refiner_steps=0)
            elif kind == 'random_routing':
                c.update(routing='random', refiner_steps=pick([2, 4, 6]))
            elif kind == 'no_memory':
                c.update(retrieval_k=0, retrieval_chars=0)
            elif kind == 'task_include':
                c.update(task_target_frac={}, task_include=pick([['identity', 'dialogue'], ['ir', 'code', 'memory', 'dialogue'], ['identity', 'ir', 'code'], ['identity', 'dialogue', 'ir', 'code']]),
                         identity_oversample=pick([2.0, 2.5]), refusal_oversample=pick([1.0, 1.5]), task_oversample=pick([dict(V4MIX), {}]))
            elif kind == 'mix_id':
                c.update(task_target_frac=dict(MIX_ID))
            elif kind == 'mix_ir':
                c.update(task_target_frac=dict(MIX_IR))
            if not c.get('task_target_frac'):
                c['identity_short_only'] = False
        elif regime == 'natural':
            c = rand_params('natural')
        else:
            mixname = pick(['A'] * 28 + ['B'] * 14 + ['C'] * 9 + ['LEAD'] * 6 + ['CODE'] * 6 + ['ID'] * 4 + ['IR'] * 3)
            mix = {'A': MIX_A, 'B': MIX_B, 'C': MIX_C, 'LEAD': MIX_LEAD, 'CODE': MIX_CODE, 'ID': MIX_ID, 'IR': MIX_IR}[mixname]
            c = rand_params(dict(mix))
    rows.append(make_cfg(i, c))

path = OUT / 'llm_r3_gen0.jsonl'
with open(path, 'w', encoding='utf-8') as f:
    for c in rows:
        f.write(json.dumps(c, ensure_ascii=False) + '\n')
cov = {k: dict(collections.Counter(str(c[k]) for c in rows)) for k in
       ('routing', 'refiner_steps', 'refiner_nodes', 'refiner_top_k', 'retrieval_k', 'steps', 'model_size', 'seed',
        'identity_oversample', 'refusal_oversample', 'identity_short_only', 'task_include')}
cov['data_regime'] = dict(collections.Counter(
    ('balanced_' + ('A' if c['task_target_frac'] == MIX_A else 'B' if c['task_target_frac'] == MIX_B else 'C' if c['task_target_frac'] == MIX_C else 'S2' if c['task_target_frac'] == MIX_S2 else 'LEAD' if c['task_target_frac'] == MIX_LEAD else 'ID' if c['task_target_frac'] == MIX_ID else 'IR' if c['task_target_frac'] == MIX_IR else 'CODE'))
    if c['task_target_frac'] else ('natural' if not c['task_include'] else 'task_include') for c in rows))
cov['task_mix'] = dict(collections.Counter(
    ('balanced' if c['task_target_frac'] else ('task_include' if c['task_include'] else 'natural')) for c in rows))
cov['ablation_flags'] = {
    'no_refiner(T0/none)': sum(1 for c in rows if c['refiner_steps'] == 0),
    'random_routing': sum(1 for c in rows if c['routing'] == 'random'),
    'no_memory(k0)': sum(1 for c in rows if c['retrieval_k'] == 0),
    'natural_mix': sum(1 for c in rows if not c['task_target_frac'] and not c['task_include']),
    'balanced_target_mix': sum(1 for c in rows if c['task_target_frac']),
    'task_include': sum(1 for c in rows if c['task_include']),
    'identity_short_only': sum(1 for c in rows if c['identity_short_only']),
}
json.dump({'n': len(rows), 'path': str(path), 'coverage': cov}, open(OUT / 'llm_r3_gen0_coverage.json', 'w'), indent=2)
print('[make_trials_r3] wrote', len(rows), 'configs ->', path)
for k in ('data_regime', 'ablation_flags', 'routing', 'refiner_steps', 'retrieval_k', 'steps', 'model_size', 'identity_short_only'):
    print(' ', k, cov[k])
