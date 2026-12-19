#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build the hotfixed-data LLM batch: top early-data elites (re-pointed to hotfixed data)
plus fixed control configs from llm_hf_gen0.jsonl. Outputs results/trials/configs/llm_hotfix_batch.jsonl."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LT = ROOT / 'llm_train'
OUT = ROOT / 'results' / 'trials'
TRIALS_CSV = OUT / 'trials.csv'
HOT_DIR = next((d for d in (LT / 'data_raw', LT / 'data_llm', LT / 'data_raw_hotfix') if (d / 'train.jsonl').exists()), LT / 'data_raw')
HOT_TOK = next((t for t in (LT / 'tokenizer_hotfix.json', LT / 'tokenizer_final.json') if t.exists()), LT / 'tokenizer_hotfix.json')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--top', type=int, default=4, help='number of top early-data configs to re-point')
    ap.add_argument('--fixed', default='llm_t01_ref_hf,llm_t02_norefiner_hf,llm_t03_randroute_hf,llm_t12_k8_chars900_hf,llm_t13_k2_id4_hf')
    ap.add_argument('--out', default=str(OUT / 'configs' / 'llm_hotfix_batch.jsonl'))
    args = ap.parse_args()
    if not (HOT_DIR / 'train.jsonl').exists() or not HOT_TOK.exists():
        raise SystemExit(f'hotfixed data/tokenizer not ready: {HOT_DIR} {HOT_TOK}')
    rows = list(csv.DictReader(open(TRIALS_CSV, encoding='utf-8'))) if TRIALS_CSV.exists() else []
    early = [r for r in rows if r['family'] == 'llm' and r['origin'] != 'baseline'
             and r['status'] in ('completed', 'early_stopped') and r['primary_metric'] != ''
             and r.get('data_mix') in ('base', 'hotfixed', 'mix', '')]
    early.sort(key=lambda r: float(r['primary_metric']))
    out = []
    seen = set()
    # 1) fixed controls from regenerated hotfixed configs
    fixed_path = OUT / 'configs' / 'llm_hf_gen0.jsonl'
    fixed_cfg = {}
    if fixed_path.exists():
        for l in open(fixed_path, encoding='utf-8'):
            if l.strip():
                c = json.loads(l)
                fixed_cfg[c['trial_id']] = c
    for tid in [x.strip() for x in args.fixed.split(',') if x.strip()]:
        if tid in fixed_cfg and tid not in seen:
            c = fixed_cfg[tid]
            c['data_mix'] = 'hotfixed'
            c['origin'] = 'initial'
            c['generation'] = 0
            out.append(c); seen.add(tid)
    # 2) top early elites re-pointed to hotfixed data
    for r in early:
        if len([o for o in out if o.get('origin') == 'initial' and o['trial_id'].endswith('_hf') and 'elite' in o.get('origin', '')]) >= 0:
            pass
        if len(out) >= len([x.strip() for x in args.fixed.split(',') if x.strip()]) + args.top:
            break
        try:
            c = json.load(open(r['config_path'], encoding='utf-8'))
        except Exception:
            continue
        nid = r['trial_id'] + '_hf'
        if nid in seen or nid in fixed_cfg:
            continue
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
        c['origin'] = 'initial'
        c['generation'] = 0
        c['elite_source_trial'] = r['trial_id']
        c['elite_source_val_loss'] = r['primary_metric']
        out.append(c); seen.add(nid)
    # memory-safe micro-batch for concurrent final training: batch8 x grad_accum4,
    # double steps/eval/log/warmup to keep the same number of optimizer steps.
    for c in out:
        if int(c.get('batch_size', 16)) > 8:
            c['steps'] = int(c.get('steps', 300)) * 2
            c['eval_every'] = int(c.get('eval_every', 100)) * 2
            c['log_every'] = int(c.get('log_every', 50)) * 2
            c['warmup'] = int(c.get('warmup', 60)) * 2
        c['batch_size'] = 8
        c['grad_accum'] = 4
    with open(args.out, 'w', encoding='utf-8') as f:
        for c in out:
            f.write(json.dumps(c, ensure_ascii=False) + '\n')
    print(f'[hotfix_batch] wrote {args.out} ({len(out)} trials); data={HOT_DIR} tok={HOT_TOK}')
    for c in out:
        print('  ', c['trial_id'], 'T', c.get('refiner_steps'), 'routing', c.get('routing'), 'nodes', c.get('refiner_nodes'),
              'k', c.get('retrieval_k'), 'chars', c.get('retrieval_chars'), 'id', c.get('identity_oversample'),
              'steps', c.get('steps'), 'model', c.get('model_size'), 'lr', c.get('lr'), 'wd', c.get('weight_decay'),
              'elite_of', c.get('elite_source_trial', ''))


if __name__ == '__main__':
    main()
