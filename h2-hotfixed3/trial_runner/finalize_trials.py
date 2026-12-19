#!/usr/bin/env python3
"""Enrich best_config.json / best_llm_config.json / best_image_config.json with checkpoint paths and canonical notes."""
import csv, json, hashlib, os
from pathlib import Path
ROOT = Path('/ship-ai/Hydrogen/h2-hotfixed2')
OUT = ROOT / 'results' / 'trials'
rows = list(csv.DictReader(open(OUT / 'trials.csv', encoding='utf-8')))
by_id = {r['trial_id']: r for r in rows}

def sha(p):
    h = hashlib.sha256(); h.update(open(p, 'rb').read()); return h.hexdigest()

def enrich(entry):
    tid = entry.get('trial_id', '')
    r = by_id.get(tid, {})
    fam = entry.get('family', r.get('family', ''))
    ck = ''
    if fam == 'llm':
        cand = OUT / 'worker_out' / tid / 'best.pt'
        if cand.exists():
            ck = str(cand)
    else:
        cand = OUT / 'ckpts' / f'image_{tid}.pt'
        if cand.exists():
            ck = str(cand)
    entry['ckpt_path'] = ck
    entry['ckpt_sha256'] = sha(ck) if ck and os.path.exists(ck) else ''
    entry['config_used_path'] = str(OUT / 'worker_out' / tid / 'config_used.json')
    entry['config_path'] = r.get('config_path', entry.get('config_path', ''))
    entry['log_path'] = r.get('log_path', '')
    entry['data_mix'] = r.get('data_mix', '')
    entry['origin'] = r.get('origin', '')
    return entry

d = json.load(open(OUT / 'best_config.json'))
for fam, e in d.get('best', {}).items():
    enrich(e)
d['notes'] = {
    'round': 'H2-hotfixed2 round 2: 100 gen0 + 8 evolution (4 mutate + 4 crossover) LLM trials on baseline hotfixed data_raw (train 6108, read-only) + 14 carried image rows.',
    'canonical_image_baseline': 'H2 r2 128 (h2_base/models/hypercube/h2_128_full_r2_best.pt) PSNR 18.2107 / SSIM 0.6858 on 150 zh even scenes (baseline row, excluded from best); all 13 short-budget image trials (400 steps, 6000 prompts) are below it -> canonical image model remains H2 r2; best image trial = img_t04_T0 15.1865.',
    'best_llm': 'llm_g2_cro_0120 (crossover child of llm_r2_g0_001 x llm_r2_g0_002; best_val_loss 5.0703; effective no-refiner baseline at T=0/routing random->use_refiner false, 600 micro steps, base model, seed 20261225, id2.5, refusal1.0, task mix ir/memory/long x2). Proxy id/IR/code all 0 at this short budget (75-150 opt steps).',
    'best_initial': 'llm_r2_g0_002 (random-routing anchor) val 5.1868; reference anchor llm_r2_g0_000 (content T4/n8) 5.2757; no-refiner anchor g0_001 5.2204; k0 5.4254; k8 5.2639.',
    'proxy_note': 'At 75-150 optimizer steps IR/code proxies are ~0 for all configs; boundary/refusal proxy is non-zero mainly for refusal_oversample>=2 (g0_005 refusal2.0: id .4/bnd .8; g0_006 no-refiner+refusal2.0: id .5/bnd 1.0; refusal3.0 group mean bnd .244/id .328). No evidence the hypercube refiner beats no-refiner/random at this short budget (group mean val_loss: random 5.436, none 5.457, content 5.508).',
    'final_models': 'v4 final models use a NEW larger data_raw (train 11,480, tokenizer_hotfix_v4, index h2_hotfixed2_rag_raw.h2mi sha 75949175...), 2200 steps, bs16xga2, identity 3.0, refusal 1.0, task mix, seed20261225; pre-registered config, NOT trial-best t16/cro_0120. llm-agent chose v4 hc_rand+base as final per their eval; trial-best is reported separately and is NOT directly comparable (different data snapshot/budget).',
    'counts': 'LLM 108 rows (100 initial + 4 mutate + 4 crossover; 5 early_stopped by worker); image 14 rows (baseline H2 r2 + 9 initial + 4 mutations carried from round 1). 122 rows total, 117 completed / 5 early_stopped, 0 failed/OOM.',
    'prepause_archive': 'A pre-pause wave of 5 LLM rows (old worker sha 5ac860aa, before data freeze/config regeneration) is archived in results/trials/archive_paused_0550/ and excluded from canonical CSV; round-1 canvas archived in results/trials/archive_round1/.',
}
json.dump(d, open(OUT / 'best_config.json', 'w'), indent=2)
for fam in ('llm', 'image'):
    if fam in d.get('best', {}):
        json.dump(d['best'][fam], open(OUT / f'best_{fam}_config.json', 'w'), indent=2)
# hashes of canonical files
hashes = {}
for p in [OUT / 'trials.csv', OUT / 'best_config.json', OUT / 'data_mix_normalization.json', OUT / 'trials_report.md', OUT / 'leaderboard_llm.csv', OUT / 'leaderboard_image.csv']:
    if p.exists():
        hashes[p.name] = {'sha256': sha(p), 'bytes': p.stat().st_size}
json.dump({'trials_csv_rows': len(rows), 'hashes': hashes}, open(OUT / 'summary.json', 'w'), indent=2)
print(json.dumps({'rows': len(rows), 'best_llm': d['best'].get('llm', {}).get('trial_id'), 'best_llm_ckpt': d['best'].get('llm', {}).get('ckpt_path'), 'best_image': d['best'].get('image', {}).get('trial_id'), 'hashes': hashes}, indent=2))
