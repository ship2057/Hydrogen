#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Generate trial config JSONL for H2-hotfixed trial_runner (LLM gen0 + image gen0).
Resolves available data/tokenizer paths (hotfixed data_raw when present, else data_raw_early)
and builds a deterministic 50/50 base+hotfixed mixed train file for the data_mix=mix trials.
Run from anywhere: python3 trial_runner/make_configs.py
"""
import argparse
import json
import os
import random
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--label", default="", help="label suffix for trial ids / output file (e.g. hf for hotfixed batch)")
ARGS = ap.parse_args()
ROOT = Path(__file__).resolve().parent.parent
LT = ROOT / 'llm_train'
OUT = ROOT / 'results' / 'trials' / 'configs'
OUT.mkdir(parents=True, exist_ok=True)
DATA_OUT = ROOT / 'results' / 'trials' / 'data'
DATA_OUT.mkdir(parents=True, exist_ok=True)

HOT_CANDIDATES = [LT / 'data_raw', LT / 'data_llm', LT / 'data_raw_hotfix']
TOK_CANDIDATES = [LT / 'tokenizer_hotfix.json', LT / 'tokenizer_final.json']
HOT_DIR = next((d for d in HOT_CANDIDATES if (d / 'train.jsonl').exists() and (d / 'val.jsonl').exists()), LT / 'data_raw')
HOT_TOK = next((t for t in TOK_CANDIDATES if t.exists()), LT / 'tokenizer_hotfix.json')
EARLY_DIR = LT / 'data_raw_early'
EARLY_TOK = LT / 'tokenizer_base.json'

hot_ready = (HOT_DIR / 'train.jsonl').exists() and (HOT_DIR / 'val.jsonl').exists() and HOT_TOK.exists()
early_ready = (EARLY_DIR / 'train.jsonl').exists() and (EARLY_DIR / 'val.jsonl').exists() and EARLY_TOK.exists()
if not hot_ready and not early_ready:
    raise SystemExit('no usable LLM data: need llm_train/data_raw (hotfixed) or llm_train/data_raw_early')

HF_DIR = HOT_DIR if hot_ready else EARLY_DIR
HF_TOK = HOT_TOK if hot_ready else EARLY_TOK
BASE_DIR = EARLY_DIR if early_ready else HF_DIR
BASE_TOK = EARLY_TOK if early_ready else HF_TOK


def build_mix():
    """50/50 deterministic mix of hotfixed train + base train (dedup by id, hotfixed preferred)."""
    if not (hot_ready and early_ready):
        return None
    hot = [json.loads(l) for l in open(HOT_DIR / 'train.jsonl', encoding='utf-8') if l.strip()]
    base = [json.loads(l) for l in open(EARLY_DIR / 'train.jsonl', encoding='utf-8') if l.strip()]
    ids = {r.get('id') for r in hot}
    extra = []
    for r in base:
        if r.get('id') in ids:
            continue
        r2 = dict(r)
        r2['id'] = str(r.get('id', 'row')) + '_base'
        extra.append(r2)
    pool = hot + extra
    rng = random.Random(1234)
    n = min(len(pool), max(len(hot), 1000))
    idx = sorted(rng.sample(range(len(pool)), n))
    mix_path = DATA_OUT / 'mix50_train.jsonl'
    with open(mix_path, 'w', encoding='utf-8') as f:
        for i in idx:
            f.write(json.dumps(pool[i], ensure_ascii=False) + '\n')
    meta = {'mix_path': str(mix_path), 'n_hot': len(hot), 'n_base_extra': len(extra), 'n_mix': n,
            'hot_dir': str(HOT_DIR), 'early_dir': str(EARLY_DIR), 'hot_ready': hot_ready}
    with open(DATA_OUT / 'mix50_meta.json', 'w') as f:
        json.dump(meta, f, indent=2)
    return mix_path


MIX_PATH = build_mix()

LLM_BASE = {
    'family': 'llm', 'data_dir': str(HF_DIR), 'tokenizer': str(HF_TOK),
    'train_path': '', 'val_path': '',
    'seed': 20261219, 'steps': 300, 'batch_size': 16, 'grad_accum': 2, 'lr': 1e-3, 'min_lr': 1e-4, 'warmup': 60,
    'weight_decay': 0.1, 'dropout': 0.0, 'grad_clip': 1.0, 'grad_accum': 2, 'dtype': 'bf16',
    'max_seq': 1024, 'eval_every': 100, 'log_every': 50, 'save_every': 0, 'early_stop': 2,
    'proxy_eval': True, 'proxy_max_new': 40, 'proxy_n_identity': 8, 'proxy_n_ir': 8, 'proxy_n_code': 4,
    'model_size': 'base', 'vocab_size': 4096, 'd_model': 512, 'n_layers': 6, 'n_heads': 8, 'ffn_dim': 1408,
    'use_refiner': True, 'refiner_steps': 4, 'refiner_nodes': 8, 'refiner_dim': 64, 'routing': 'content',
    'refiner_tau': 1.0, 'entropy_lambda': 0.01, 'balance_lambda': 0.01, 'alpha_init': 0.1,
    'refiner_top_k': 0, 'noise': 0.0,
    'retrieval_k': 3, 'retrieval_chars': 600, 'identity_oversample': 2.0, 'data_mix': 'hotfixed',
    'origin': 'initial', 'generation': 0,
}


def llm(tid, **over):
    c = dict(LLM_BASE)
    if ARGS.label:
        tid = tid + '_' + ARGS.label
    c['trial_id'] = tid
    c['tag'] = tid
    c.update(over)
    # honest data_mix label when hotfixed data is not yet available (fallback to data_raw_early)
    if c.get('data_mix') == 'hotfixed' and HF_DIR != HOT_DIR:
        c['data_mix'] = 'base'
    if c['data_mix'] == 'base':
        c['data_dir'] = str(BASE_DIR); c['tokenizer'] = str(BASE_TOK)
        c['train_path'] = ''; c['val_path'] = ''
    elif c['data_mix'] == 'mix' and MIX_PATH is not None:
        c['data_dir'] = str(HF_DIR); c['tokenizer'] = str(HF_TOK)
        c['train_path'] = str(MIX_PATH); c['val_path'] = str(HF_DIR / 'val.jsonl')
    return c


llm_cfgs = [
    # reference content-routing hypercube refiner + RAG memory
    llm('llm_t01_ref'),
    # no refiner / T=0 baseline
    llm('llm_t02_norefiner', refiner_steps=0, routing='none', use_refiner=False),
    # break-hypercube control: random routing
    llm('llm_t03_randroute', routing='random'),
    # T sweep
    llm('llm_t04_T2', refiner_steps=2),
    llm('llm_t05_T6', refiner_steps=6),
    # nodes sweep
    llm('llm_t06_n4', refiner_nodes=4),
    llm('llm_t07_n16', refiner_nodes=16),
    # sparse top-k routing
    llm('llm_t08_topk2', refiner_top_k=2),
    # noise on refiner input
    llm('llm_t09_noise05', noise=0.05),
    # routing/entropy/alpha: sharper+stronger aux
    llm('llm_t10_sharpaux', refiner_tau=0.5, entropy_lambda=0.04, balance_lambda=0.04, alpha_init=0.25),
    # softer+no aux+small alpha
    llm('llm_t11_softaux', refiner_tau=2.0, entropy_lambda=0.0, balance_lambda=0.0, alpha_init=0.05),
    # memory rich (k=8, chars=900) at default identity oversample 2.0
    llm('llm_t12_k8_chars900', retrieval_k=8, retrieval_chars=900),
    # compressed context + strong identity oversample + lower lr/dropout
    llm('llm_t13_k2_id4', retrieval_k=2, retrieval_chars=300, identity_oversample=4.0, lr=8e-4, weight_decay=0.05,
        dropout=0.05, steps=500),
    # no memory (plain prompt)
    llm('llm_t14_k0', retrieval_k=0, retrieval_chars=0, identity_oversample=2.0),
    # base-only data mix control, different seed/lr
    llm('llm_t15_base', data_mix='base', lr=5e-4, seed=20261220),
    # 50/50 base+hotfixed data mix, small model, batch16, lr1.5e-3, dropout
    llm('llm_t16_mix_small', data_mix='mix', model_size='small', lr=1.5e-3, batch_size=16, grad_accum=2, steps=500,
        weight_decay=0.05, dropout=0.05, seed=20261221, identity_oversample=1.5),
    # identity oversample lower bound + lr/wd variation (short 300-step probe)
    llm('llm_t17_id1_lr2e3', identity_oversample=1.0, lr=2e-3, weight_decay=0.05, steps=300, seed=20261222,
        refiner_tau=0.8, alpha_init=0.2),
    # alpha/tau variation with default memory
    llm('llm_t18_alpha03', alpha_init=0.3, refiner_tau=0.8, entropy_lambda=0.02, balance_lambda=0.02,
        lr=6e-4, steps=500, warmup=80, weight_decay=0.2),
]

IMAGE_BASE = {
    'family': 'image', 'origin': 'initial', 'generation': 0,
    'data_dir': '/ship-ai/Hydrogen/h2/h1_ref/data',
    'base_core': str(ROOT / 'h2_base' / 'hypercube_core'),
    'variant': 'full', 'T': 4, 'route_tau': 1.0, 'route_ent_floor': 0.55, 'route_ent_ceil': 0.85,
    'route_ent_lambda': 0.5, 'route_lb_lambda': 0.5, 'route_cell_lambda': 0.5,
    'mem_addr_key_scale': 0.08, 'mem_addr_val_scale': 0.25,
    'steps': 400, 'batch': 32, 'lr': 1e-3, 'min_lr': 5e-5, 'warmup': 50, 'weight_decay': 0.01,
    'eval_every': 100, 'max_train_items': 6000, 'seed': 20261219, 'threads': 4, 'data_mix': 'h2_128_train',
}


def img(tid, **over):
    c = dict(IMAGE_BASE)
    c['trial_id'] = tid
    c.update(over)
    return c


image_cfgs = [
    # H2 r2 baseline evaluated read-only under the same worker metrics (excluded from best selection)
    {'trial_id': 'baseline_h2_r2', 'family': 'image', 'origin': 'baseline', 'generation': 0,
     'mode': 'baseline_eval', 'ckpt': str(ROOT / 'h2_base' / 'models' / 'hypercube' / 'h2_128_full_r2_best.pt'),
     'batch': 32, 'threads': 4, 'data_dir': IMAGE_BASE['data_dir'], 'T': 4, 'variant': 'full',
     'route_tau': 1.0, 'route_ent_floor': 0.55, 'route_ent_ceil': 0.85, 'route_ent_lambda': 0.5,
     'route_lb_lambda': 0.5, 'route_cell_lambda': 0.5, 'mem_addr_key_scale': 0.08, 'mem_addr_val_scale': 0.25},
    img('img_t01_ref'),
    img('img_t02_T2', T=2),
    img('img_t03_T6', T=6, route_tau=1.5),
    img('img_t04_T0', T=0),
    img('img_t05_lowreg', route_tau=0.6, route_ent_floor=0.45, route_ent_ceil=0.80,
        route_ent_lambda=0.15, route_lb_lambda=0.15, route_cell_lambda=0.15, warmup=40),
    img('img_t06_highreg', route_tau=1.8, route_ent_floor=0.65, route_ent_ceil=0.95,
        route_ent_lambda=1.0, route_lb_lambda=1.0, route_cell_lambda=1.0),
    img('img_t07_nocomp', variant='no_comp'),
    img('img_t08_lowaddr', mem_addr_key_scale=0.03, mem_addr_val_scale=0.12),
    img('img_t09_nomem', variant='no_mem'),
]

suffix = ('_' + ARGS.label) if ARGS.label else ''
for name, cfgs in ((f'llm{suffix}_gen0.jsonl', llm_cfgs), ('image_gen0.jsonl', image_cfgs)):
    with open(OUT / name, 'w', encoding='utf-8') as f:
        for c in cfgs:
            f.write(json.dumps(c, ensure_ascii=False) + '\n')
print(f'[make_configs] hot_ready={hot_ready} early_ready={early_ready} HF_DIR={HF_DIR} HF_TOK={HF_TOK} BASE_DIR={BASE_DIR}')
print(f'[make_configs] mix_path={MIX_PATH}')
print(f'[make_configs] wrote {OUT}/llm{suffix}_gen0.jsonl ({len(llm_cfgs)}) and image_gen0.jsonl ({len(image_cfgs)})')
