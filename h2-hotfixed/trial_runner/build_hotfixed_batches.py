#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build hotfixed-data batches from early-data trial results:
  - llm_hotfix_short.jsonl : top-4 early configs re-pointed to hotfixed data, same short budget (batch8/grad4)
  - llm_refine.jsonl       : 4 refinement configs on hotfixed data at 1200 micro-steps batch16/grad_accum2
                             (best early val_loss; best diverse T/k config; no-refiner control; random-routing control)
"""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LT = ROOT / 'llm_train'
OUT = ROOT / 'results' / 'trials'
HOT_DIR = next((d for d in (LT / 'data_raw', LT / 'data_llm', LT / 'data_raw_hotfix') if (d / 'train.jsonl').exists()), LT / 'data_raw')
HOT_TOK = next((t for t in (LT / 'tokenizer_hotfix.json', LT / 'tokenizer_final.json') if t.exists()), LT / 'tokenizer_hotfix.json')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--top', type=int, default=4)
    ap.add_argument('--refine-steps', type=int, default=1200)
    args = ap.parse_args()
    if not (HOT_DIR / 'train.jsonl').exists() or not HOT_TOK.exists():
        raise SystemExit(f'hotfixed data/tokenizer not ready: {HOT_DIR} {HOT_TOK}')
    rows = list(csv.DictReader(open(OUT / 'trials.csv', encoding='utf-8'))) if (OUT / 'trials.csv').exists() else []
    early = [r for r in rows if r['family'] == 'llm' and r['origin'] not in ('baseline', 'refinement', 'hotfixed_short')
             and r['status'] in ('completed', 'early_stopped') and r['primary_metric'] != ''
             and r.get('data_mix') in ('base', 'hotfixed', 'mix', '')]
    early.sort(key=lambda r: float(r['primary_metric']))
    print(f'[build_hotfixed] early eligible rows: {len(early)}; hot data={HOT_DIR} tok={HOT_TOK}')

    def load_cfg(r):
        try:
            return json.load(open(r['config_path'], encoding='utf-8'))
        except Exception:
            return None

    def clean(c, nid, origin):
        c = dict(c)
        for k in ('out_dir', 'model_dir', 'parents'):
            c.pop(k, None)
        c['trial_id'] = nid
        c['tag'] = nid
        c['data_mix'] = 'hotfixed'
        c['data_dir'] = str(HOT_DIR)
        c['tokenizer'] = str(HOT_TOK)
        c['train_path'] = ''
        c['val_path'] = ''
        c['origin'] = origin
        c['generation'] = 0
        c['proxy_eval'] = True
        c['proxy_n_identity'] = 20
        c['proxy_n_ir'] = 12
        c['proxy_n_code'] = 8
        c['proxy_max_new'] = 40
        c['early_stop'] = 2
        return c

    # ---------- short hotfixed batch: top-N early configs, same short budget
    short = []
    for r in early[:args.top]:
        c = load_cfg(r)
        if c is None:
            continue
        cc = clean(c, r['trial_id'] + '_hfs', 'hotfixed_short')
        cc['source_trial'] = r['trial_id']
        cc['source_val_loss'] = r['primary_metric']
        short.append(cc)
    with open(OUT / 'configs' / 'llm_hotfix_short.jsonl', 'w', encoding='utf-8') as f:
        for c in short:
            f.write(json.dumps(c, ensure_ascii=False) + '\n')

    # ---------- refinement batch (1200 micro-steps, batch16/grad2)
    picked = []
    picked_ids = set()

    def add_refine(r, reason):
        if r is None or r['trial_id'] in picked_ids:
            return False
        c = load_cfg(r)
        if c is None:
            return False
        cc = clean(c, r['trial_id'] + '_ref', 'refinement')
        cc['batch_size'] = 16
        cc['grad_accum'] = 2
        cc['steps'] = args.refine_steps
        cc['eval_every'] = 200
        cc['log_every'] = 100
        cc['warmup'] = 100
        cc['early_stop'] = 2
        cc['source_trial'] = r['trial_id']
        cc['source_val_loss'] = r['primary_metric']
        cc['refine_reason'] = reason
        picked.append(cc)
        picked_ids.add(r['trial_id'])
        return True

    # r1: best early val_loss
    add_refine(early[0] if early else None, 'best_early_val_loss')
    # r2: best early config with different T or retrieval_k (diversity)
    if picked:
        base_r = early[0]
        for r in early[1:]:
            if r['refiner_steps'] != base_r['refiner_steps'] or r['retrieval_k'] != base_r['retrieval_k'] or r['identity_oversample'] != base_r['identity_oversample']:
                add_refine(r, 'diverse_T_or_retrieval')
                break
    # r3: no-refiner baseline control (best val_loss among use_refiner false / T0)
    for r in early:
        if r['refiner_routing'] in ('none', '') or r['refiner_steps'] in ('0', '0.0', ''):
            if add_refine(r, 'no_refiner_control'):
                break
    # r4: random-routing control (break hypercube)
    for r in early:
        if r['refiner_routing'] == 'random':
            if add_refine(r, 'random_routing_control'):
                break
    # fill up to 4 with next best distinct
    for r in early:
        if len(picked) >= 4:
            break
        add_refine(r, 'next_best')
    with open(OUT / 'configs' / 'llm_refine.jsonl', 'w', encoding='utf-8') as f:
        for c in picked:
            f.write(json.dumps(c, ensure_ascii=False) + '\n')

    print(f'[build_hotfixed] short batch ({len(short)}):')
    for c in short:
        print('  ', c['trial_id'], 'from', c.get('source_trial'), 'T', c.get('refiner_steps'), 'routing', c.get('routing'),
              'k', c.get('retrieval_k'), 'steps', c.get('steps'), 'bs', c.get('batch_size'), 'grad', c.get('grad_accum'))
    print(f'[build_hotfixed] refinement batch ({len(picked)}):')
    for c in picked:
        print('  ', c['trial_id'], 'from', c.get('source_trial'), c.get('refine_reason'), 'T', c.get('refiner_steps'),
              'routing', c.get('routing'), 'nodes', c.get('refiner_nodes'), 'k', c.get('retrieval_k'), 'chars', c.get('retrieval_chars'),
              'id', c.get('identity_oversample'), 'topk', c.get('refiner_top_k'), 'tau', c.get('refiner_tau'), 'steps', c.get('steps'),
              'bs', c.get('batch_size'), 'grad', c.get('grad_accum'), 'lr', c.get('lr'), 'wd', c.get('weight_decay'), 'drop', c.get('dropout'))


if __name__ == '__main__':
    main()
