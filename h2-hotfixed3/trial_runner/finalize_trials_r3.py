#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Enrich best_config*.json + best_by_bucket for H2-hotfixed3 R3 and write summary.json with hashes."""
import hashlib, json, time
from pathlib import Path

ROOT = Path('/ship-ai/Hydrogen/h2-hotfixed3')
OUT = ROOT / 'results' / 'trials'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def finfo(p):
    p = Path(p)
    if p.exists() and p.is_file():
        return {'path': str(p), 'bytes': p.stat().st_size, 'sha256': sha(p)}
    return None


def main():
    best = json.load(open(OUT / 'best_config.json'))
    bbb = json.load(open(OUT / 'best_by_bucket.json'))
    dv = json.load(open(OUT / 'data_version.json')) if (OUT / 'data_version.json').exists() else {}
    for fam, e in best.get('best', {}).items():
        ck = e.get('ckpt_path') or ''
        if not ck and fam == 'llm' and e.get('trial_id'):
            cand = OUT / 'worker_out' / e['trial_id'] / 'best.pt'
            if cand.exists():
                ck = str(cand); e['ckpt_path'] = ck
        if ck and Path(ck).exists():
            e['ckpt'] = finfo(ck)
        cfgp = e.get('config_path') or ''
        if cfgp and Path(cfgp).exists():
            e['config'] = json.load(open(cfgp))
            e['config_sha256'] = sha(cfgp)
        e['data_version'] = 'v5_balanced' if e.get('trial_id', '').startswith('llm_r3') else ('image_round1_carried')
        e['metrics'].pop('proxy_elapsed_s', None) if isinstance(e.get('metrics'), dict) and False else None
    llm = best.get('best', {}).get('llm')
    if llm:
        bbb['best_overall_final'] = {'trial_id': llm['trial_id'], 'task_composite': llm.get('primary_metric'), 'buckets': bbb.get('best_overall', {}).get('buckets'),
                                     'val_loss': llm.get('metrics', {}).get('best_val_loss'), 'ckpt': llm.get('ckpt'),
                                     'origin': llm.get('origin', bbb.get('best_overall', {}).get('origin')), 'parents': bbb.get('best_overall', {}).get('parents')}
        bbb['trial_best_vs_prereg'] = {
            'prereg_balanced_reference': 'h3 s2 configs_h3_*_s2.json: task_target_frac {identity .14, dialogue .11, ir .27, code .275, memory .125, long .08}, identity_short_only=true, epoch_size 14000, steps 1600 bs16xga2 (after s1 1200 steps IR/code), lr 8e-4, min_lr 5e-5, warmup 100, wd .1, refiner T4/n8/content tau1 ent/bal .01 alpha .1, k3/600, seed 20261225. Trial anchor llm_r3_g0_000 = same hyperparams/sampling adapted to trial budget (600 micro steps b8/g4 = 150 opt steps, no init_from).',
            'anchor_trial': bbb.get('prereg_anchor'),
            'trial_best': bbb.get('best_overall'),
            'comparison': 'different budget from pre-reg final (trial 150 opt steps vs pre-reg 2-stage 800+600 opt steps); if trial-best differs materially from pre-reg (e.g. no refiner/random routing), llm retrains a Balanced-TrialBest; otherwise pre-reg is released. Documented in README r3.',
        }
    # notes
    best['notes'] = {
        'round': 'H2-hotfixed3 R3: carried old 122 rows (r1/r2 hotfixed1/v4 data) + 100 new gen0 + 8 evolution LLM trials on v5_balanced data (v5 raw balanced-mix pool + task_target_frac sampling) + 14 carried image rows.',
        'selection': 'R3 new LLM rows selected by primary_metric=proxy_task_composite (higher better; equal-weight mean of identity, dialogue, mean(IR valid,intent), mean(code compile,unit tests), memory acc) from worker copy trial_runner/worker_train_trial_r3.py; val_loss only for early stopping. Old r1/r2 rows keep their original primary metric and are NOT ranked with R3 rows.',
        'best_llm': (llm or {}).get('trial_id'),
        'best_llm_ckpt': (llm or {}).get('ckpt_path'),
        'best_by_bucket': {b: (bbb.get('buckets', {}).get(b) or [None])[0] for b in ('identity', 'dialogue', 'ir', 'code', 'memory')},
        'prereg_anchor': bbb.get('prereg_anchor'),
        'trial_best_vs_prereg': bbb.get('trial_best_vs_prereg'),
        'image': '14 carried round-1 image rows unchanged; canonical H2 r2 baseline 18.2107/0.6858; best trial img_t04_T0 15.1865; no image model change.',
        'data_version': 'new R3 LLM = v5_balanced (v5 data_raw + tokenizer_hotfix3.json + index h2_hotfixed3_rag_raw.h2mi); old 122 = hotfixed1/v4 data; NOT comparable. Hashes in data_version.json.',
        'provenance': 'configs/<tid>.json == worker_out/<tid>/config_used.json via restore_configs.py; per-trial bucket/ablation raw preds in worker_out/<tid>/{proxy_preds.jsonl,ablation_preds.jsonl,proxy_buckets.json}; old 122 snapshot in archive_r2/trials_122.csv + README_round2.md.',
        'unrun': 'LPIPS/CLIP/human review; held-out eval of trial configs; final Balanced-TrialBest retrain decision pending trial-best-vs-prereg comparison.',
        'hashes': {},
    }
    b, _ = (json.dumps(best, indent=2), None)
    open(OUT / 'best_config.json', 'w').write(b)
    if llm:
        open(OUT / 'best_llm_config.json', 'w').write(json.dumps({'family': 'llm', **llm, 'notes': best['notes']}, indent=2))
    im = best.get('best', {}).get('image')
    if im:
        open(OUT / 'best_image_config.json', 'w').write(json.dumps({'family': 'image', **im, 'notes': best['notes']}, indent=2))
    open(OUT / 'best_by_bucket.json', 'w').write(json.dumps(bbb, indent=2))

    files = ['trials.csv', 'best_config.json', 'best_llm_config.json', 'best_image_config.json', 'best_by_bucket.json',
             'best_configs_summary.json', 'data_mix_normalization.json', 'data_version.json', 'trials_report.md',
             'leaderboard_llm_r3.csv', 'leaderboard_llm_old_r1r2.csv', 'leaderboard_image.csv']
    hashes = {}
    for fn in files:
        fi = finfo(OUT / fn)
        if fi:
            hashes[fn] = {'sha256': fi['sha256'], 'bytes': fi['bytes']}
    if (OUT / 'README.md').exists():
        fi = finfo(OUT / 'README.md'); hashes['README.md'] = {'sha256': fi['sha256'], 'bytes': fi['bytes']}
    summ = {'frozen_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'files': hashes,
            'rows': sum(1 for _ in open(OUT / 'trials.csv')) - 1, 'shape': {'llm_old': 108, 'llm_r3': 108, 'image': 14},
            'best': {'llm': {'trial_id': llm.get('trial_id'), 'primary_metric': llm.get('primary_metric'), 'primary_metric_name': llm.get('primary_metric_name'), 'ckpt': (llm.get('ckpt') or {}).get('path') if llm else None},
                     'image': {'trial_id': im.get('trial_id'), 'primary_metric': im.get('primary_metric')} if im else None},
            'data_version': {'new_r3_llm': 'v5_balanced', 'old_llm_122': 'hotfixed1/v4 (r1/r2)', 'image': 'round1 H2 image set'}}
    open(OUT / 'summary.json', 'w').write(json.dumps(summ, indent=2))
    print('[finalize_r3] best llm', llm.get('trial_id') if llm else None, llm.get('primary_metric') if llm else None, 'buckets', {k: (v[0]['trial_id'] if v else None) for k, v in bbb.get('buckets', {}).items()})
    for k, v in hashes.items():
        if k in ('trials.csv', 'best_config.json'):
            print(' ', k, v['sha256'], v['bytes'])


if __name__ == '__main__':
    main()
