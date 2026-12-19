#!/usr/bin/env python3
"""Digest round-2 trials.csv for README tables: rankings, anchors, group means, proxies, evolution, image rows."""
import csv, json, statistics as st, collections
from pathlib import Path
OUT = Path('/ship-ai/Hydrogen/h2-hotfixed2/results/trials')
rows = list(csv.DictReader(open(OUT / 'trials.csv', encoding='utf-8')))
llm = [r for r in rows if r['family'] == 'llm' and r['origin'] != 'baseline' and r['status'] in ('completed', 'early_stopped')]
img = [r for r in rows if r['family'] == 'image']
base = [r for r in img if r['origin'] == 'baseline']
def f(r, k):
    try: return float(r.get(k, '') or 'nan')
    except Exception: return float('nan')
print('COUNTS total', len(rows), 'llm', len(llm), 'image', len(img), 'statuses', collections.Counter(r['status'] for r in rows))
print('llm origins', collections.Counter(r['origin'] for r in llm))
print('llm data_mix', collections.Counter(r['data_mix'] for r in llm))
base_rows = [r for r in llm if r['data_mix'] == 'base']
hot = [r for r in llm if r['data_mix'] == 'hotfixed']
print('data_mix counts llm: base', len(base_rows), 'hotfixed', len(hot))
def top(rs, n=15):
    rs = sorted([r for r in rs if r.get('val_loss') != ''], key=lambda r: f(r, 'val_loss'))
    for r in rs[:n]:
        print('TOP', r['trial_id'], r['origin'], 'val', round(f(r,'val_loss'),4), 'final', round(f(r,'final_val_loss'),4), 'T', r['refiner_steps'],
              'N', r['refiner_nodes'], 'R', r['refiner_routing'], 'tau', r['refiner_tau'], 'ent', r['entropy_lambda'], 'bal', r['balance_lambda'],
              'a', r['alpha_init'], 'k', r['retrieval_k'], 'ch', r['retrieval_chars'], 'id', r['identity_oversample'], 'ref', r.get('refusal_oversample',''),
              'tmix', 'Y' if r.get('task_oversample','') not in ('','{}') else 'N', 'lr', r['lr'], 'wd', r['weight_decay'], 'drop', r['dropout'],
              'steps', r['steps'], 'model', r['model_size'], 'seed', r['seed'],
              '| id', r['proxy_identity_acc'], 'bnd', r['proxy_boundary_acc'], 'irv', r['proxy_ir_valid_rate'], 'iri', r['proxy_ir_intent_acc'], 'code', r['proxy_code_compile_rate'])
print('=== TOP LLM overall'); top(llm, 20)
print('=== ANCHORS')
for r in llm:
    if int(r['trial_id'].split('_')[-1]) <= 6:
        print('ANCHOR', r['trial_id'], r['origin'], 'val', r['val_loss'], 'T', r['refiner_steps'], 'R', r['refiner_routing'], 'k', r['retrieval_k'],
              'ref', r.get('refusal_oversample',''), 'tmix', 'Y' if r.get('task_oversample','') not in ('','{}') else 'N',
              'id', r['proxy_identity_acc'], 'bnd', r['proxy_boundary_acc'], 'irv', r['proxy_ir_valid_rate'], 'iri', r['proxy_ir_intent_acc'], 'code', r['proxy_code_compile_rate'])
print('=== EVOLUTION rows')
for r in llm:
    if r['origin'] in ('mutate', 'crossover'):
        print('EVO', r['trial_id'], r['origin'], r['parents'], 'val', round(f(r,'val_loss'),4), 'T', r['refiner_steps'], 'R', r['refiner_routing'],
              'k', r['retrieval_k'], 'id', r['identity_oversample'], 'ref', r.get('refusal_oversample',''), 'steps', r['steps'], 'model', r['model_size'],
              '| id', r['proxy_identity_acc'], 'bnd', r['proxy_boundary_acc'], 'irv', r['proxy_ir_valid_rate'], 'iri', r['proxy_ir_intent_acc'], 'code', r['proxy_code_compile_rate'])
print('=== GROUP MEANS (val_loss, proxies)')
def group(rs, key):
    g = collections.defaultdict(list)
    for r in rs:
        if r.get('val_loss') != '': g[str(r.get(key, ''))].append(r)
    for k in sorted(g, key=lambda x: (len(x), x)):
        v = [f(r, 'val_loss') for r in g[k]]
        print('GRP', key, '=', k, 'n', len(v), 'val_mean', round(st.mean(v),4), 'val_median', round(st.median(v),4),
              'id', round(st.mean(f(r,'proxy_identity_acc') for r in g[k]),3), 'bnd', round(st.mean(f(r,'proxy_boundary_acc') for r in g[k]),3),
              'irv', round(st.mean(f(r,'proxy_ir_valid_rate') for r in g[k]),3), 'code', round(st.mean(f(r,'proxy_code_compile_rate') for r in g[k]),3))
for key in ('refiner_routing', 'refiner_steps', 'refiner_nodes', 'refiner_top_k', 'refusal_oversample', 'identity_oversample', 'model_size', 'steps', 'retrieval_k'):
    group(llm, key)
# task mix boolean
for r in llm: r['_tmix'] = 'Y' if r.get('task_oversample','') not in ('','{}') else 'N'
group(llm, '_tmix')
print('=== IMAGE')
for r in img:
    print('IMG', r['trial_id'], r['origin'], r['status'], round(f(r,'psnr'),3), round(f(r,'ssim'),4), 'perm', round(f(r,'permute_memory_psnr'),3), 'sparse', round(f(r,'sparse_psnr'),3), 'sid', r['sparse_identical_count'])
