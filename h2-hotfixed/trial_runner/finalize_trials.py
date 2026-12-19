#!/usr/bin/env python3
"""Enrich best_config.json / best_llm_config.json / best_image_config.json with checkpoint paths and canonical notes."""
import csv, json, hashlib, os
from pathlib import Path
ROOT = Path('/ship-ai/Hydrogen/h2-hotfixed')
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
        cand = ROOT / 'models' / 'trials' / f'image_{tid}.pt'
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
    'canonical_image_baseline': 'H2 r2 128 (h2_base/models/hypercube/h2_128_full_r2_best.pt) PSNR 18.2107 / SSIM 0.6858 on 150 zh even scenes (baseline row, excluded from best); all 13 short-budget image trials (400 steps, 6000 prompts) are below it -> canonical image model remains H2 r2; best image trial = img_t04_T0 15.1865.',
    'best_llm_hotfixed': 'llm_t16_mix_small_ref (val_loss 3.1020 on hotfixed val, 600 opt steps). Proxy profile differs: t03_randroute_ref has best IR-valid/code/identity but worse val_loss and random routing; no single config dominates; n=20/16/10 proxy rows.',
    'best_llm_base_short': 'llm_g3_cro_0046 (crossover child, val_loss 2.600 on base-data val, base val set NOT comparable to hotfixed val).',
    'final_4_models': 'Pre-registered reference config (base/hc/hc_rand/nomem: T4/nodes8/content, lr1e-3, 1500 steps, batch16xgrad2, seed20261225, refusal_oversample=1.5, hotfixed data+canonical index), NOT trial-best t16_ref; trial best reported separately.',
    'counts': 'LLM 32 rows (18 gen0 base short + 4 refinement hotfixed + 4 hotfixed short + 4 gen1 mutations + 2 gen2 crossovers); image 14 rows (baseline + 9 initial + 4 mutations).',
    'mutation_crossover': 'Real evolved rows: LLM 4 mutations (gen2) + 2 crossovers (gen3, parents recorded); image 4 mutations (gen1). Early LLM evolution attempts killed/archived (attempts_race, attempts_race2) not in canonical CSV.',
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
