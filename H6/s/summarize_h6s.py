#!/usr/bin/env python3
"""Aggregate H6-S eval groups and compare with saved H5-S v2 ring and random-graph control.
Writes results/summary_h6s.json and prints markdown tables (redirect to results/summary_h6s.md)."""
import argparse, json, os, statistics

def ms(vals):
    vals = [float(v) for v in vals]
    if len(vals) == 1: return {'mean': vals[0], 'std': 0.0, 'n': 1, 'vals': vals}
    return {'mean': statistics.mean(vals), 'std': statistics.stdev(vals), 'n': len(vals), 'vals': vals}

def _get(r, path):
    x = r
    for p in path: x = x[p]
    return x

def col(per_seed, path):
    return ms([_get(r, path) for r in per_seed])

def compute_agg(ev):
    seeds = ev['per_seed']
    return {
        'n_seeds': len(seeds), 'ckpts': ev.get('ckpts'), 'n': ev.get('n'), 'eval_seed': ev.get('eval_seed'),
        'params': seeds[0]['params'], 'state_bytes_nominal': seeds[0]['state_bytes_nominal'],
        'state_bytes_active': seeds[0]['state_bytes_active'], 'active_cells': seeds[0].get('active_cells'),
        'graph': seeds[0].get('graph'), 'counter_mode': seeds[0].get('counter_mode'),
        'counter_pos_mode': seeds[0].get('counter_pos_mode'), 'topology': seeds[0].get('topology'),
        'char_in_dist': col(seeds, ['char_count', 'in_dist_len4_20']),
        'char_len_gen_21_32': col(seeds, ['char_count', 'len_gen_21_32']),
        'char_per_len_21_32': {str(L): col(seeds, ['char_count', 'per_len_21_32', str(L)]) for L in range(21, 33)},
        'char_ablations': {m: col(seeds, ['char_count', 'ablations', m]) for m in seeds[0]['char_count']['ablations']},
        'reg_per_K': {str(K): {k: col(seeds, ['register', 'per_K', str(K), k]) for k in ('exact_all8', 'reg0')} for K in range(1, 17)},
        'reg_ablations': {f'K{K}': {m: {k: col(seeds, ['register', 'ablations', f'K{K}', m, k]) for k in ('exact_all8', 'reg0')} for m in seeds[0]['register']['ablations'][f'K{K}']} for K in (4, 8, 16)},
        'ir_per_K': {K: {k: col(seeds, ['ir', 'per_K', K, k]) for k in ('top', 'all4')} for K in seeds[0]['ir']['per_K']},
        'ir_ablations': {f'K{K}': {m: {k: col(seeds, ['ir', 'ablations', f'K{K}', m, k]) for k in ('top', 'all4')} for m in seeds[0]['ir']['ablations'][f'K{K}']} for K in (8, 16)},
        'curated_strawberry_r': [
            {'answer': _get(s, ['char_count', 'strawberry_r', 'answer']), 'verified': _get(s, ['char_count', 'strawberry_r', 'verified'])}
            for s in seeds],
        'latency_b1': seeds[0].get('latency_b1'),
    }

def pct(x):
    return '%.2f ± %.2f' % (100 * x['mean'], 100 * x['std']) if x['n'] > 1 else '%.2f' % (100 * x['mean'])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--q6', default='results/eval_h6s.json')
    ap.add_argument('--snake', default='results/eval_h6s_snake.json')
    ap.add_argument('--snake_none', default='results/eval_h6s_snake_none.json')
    ap.add_argument('--random', default='results/eval_h6s_random.json')
    ap.add_argument('--h5s', default='/ship-ai/Hydrogen/h5/s2/results/eval_h5s_v2.json')
    ap.add_argument('--out', default='results/summary_h6s.json')
    a = ap.parse_args()
    specs = [('q6_subcube', a.q6, 'H6 Q6-subcube (pos)'), ('snake_learned', a.snake, 'H6 snake33 (pos)'),
             ('snake_none', a.snake_none, 'H6 snake33 (uniform)'), ('random_7regular', a.random, 'H6 random 7-reg')]
    groups = {}
    for key, path, label in specs:
        if path and os.path.exists(path):
            ev = json.load(open(path)); groups[key] = {'label': label, **compute_agg(ev)}
    h5 = json.load(open(a.h5s)) if a.h5s and os.path.exists(a.h5s) else None
    out = {'groups': groups, 'h5s_ring_saved': ({'n_seeds': len(h5['per_seed']), 'ckpts': h5.get('ckpts'), 'n': h5.get('n'),
                                                'params': h5['per_seed'][0]['params'], 'aggregate': h5['aggregate']} if h5 else None)}
    json.dump(out, open(a.out, 'w'), indent=1)
    print('WROTE', a.out)
    cols = [(k, groups[k]['label'], groups[k]['n_seeds']) for k in ('q6_subcube', 'snake_learned', 'snake_none', 'random_7regular') if k in groups]
    hdr = '| condition | ' + ' | '.join('%s (%ds)' % (l, n) for _, l, n in cols) + (' | H5-S ring (saved, 3s) |' if h5 else ' |')
    print('\n' + hdr)
    print('|---|' + '---|' * (len(cols) + (1 if h5 else 0)))
    def row(name, getter, h5getter=None):
        cells = [getter(groups[k]) if k in groups else '-' for k, _, _ in cols]
        if h5: cells.append(h5getter(h5['aggregate']) if h5getter else '-')
        print('| %s | %s |' % (name, ' | '.join(cells)))
    h5g = h5['aggregate'] if h5 else None
    row('count_char in-dist len 4-20', lambda g: pct(g['char_in_dist']), lambda ag: pct(ag['char_in_dist']))
    row('count_char len 21-32', lambda g: pct(g['char_len_gen_21_32']), lambda ag: pct(ag['char_len_gen_21_32']))
    for K in ('4', '8', '16'):
        row('register K=%s exact all-8' % K, lambda g, K=K: pct(g['reg_per_K'][K]['exact_all8']), lambda ag, K=K: pct(ag['reg_per_K'][K]['exact_all8']))
    for K in ('8', '16'):
        row('IR K=%s top-of-stack' % K, lambda g, K=K: pct(g['ir_per_K'][K]['top']), lambda ag, K=K: pct(ag['ir_per_K'][K]['top']))
        row('IR K=%s all-4 stack' % K, lambda g, K=K: pct(g['ir_per_K'][K]['all4']), lambda ag, K=K: pct(ag['ir_per_K'][K]['all4']))
    print('\nPer-length count_char (held-out lengths 21-32, never trained):')
    print('| group | ' + ' | '.join(str(L) for L in range(21, 33)) + ' |')
    print('|---|' + '---|' * 12)
    for k, label, _ in cols:
        g = groups[k]
        print('| %s | ' % label + ' | '.join('%.1f' % (100 * g['char_per_len_21_32'][str(L)]['mean']) for L in range(21, 33)) + ' |')
    if h5:
        print('| H5-S ring | ' + ' | '.join('%.1f' % (100 * h5g['char_per_len_21_32'][str(L)]['mean']) for L in range(21, 33)) + ' |')
    if 'snake_none' in groups:
        g = groups['snake_none']
        print('\nPrimary (snake33, uniform cells) count_char ablations (%):', {k: round(100 * v['mean'], 2) for k, v in g['char_ablations'].items()})
        print('Primary register ablations exact_all8 (%):', {f'K{K}': {m: round(100 * v['exact_all8']['mean'], 2) for m, v in g['reg_ablations'][f'K{K}'].items()} for K in ('4', '8', '16')})
        print('Primary IR ablations top (%):', {f'K{K}': {m: round(100 * v['top']['mean'], 2) for m, v in g['ir_ablations'][f'K{K}'].items()} for K in ('8', '16')})
        print('Primary curated strawberry/r (per seed):', g['curated_strawberry_r'])
    if h5 and 'snake_none' in groups:
        g = groups['snake_none']
        print('\nH5-S ring saved ablations for reference:')
        print('  count_char:', {k: round(100 * v['mean'], 2) for k, v in h5g['char_ablations'].items()})
        print('  register K8 exact_all8:', {m: round(100 * v['exact_all8']['mean'], 2) for m, v in h5g['reg_ablations']['K8'].items()})
        print('  IR K8 top:', {m: round(100 * v['top']['mean'], 2) for m, v in h5g['ir_ablations']['K8'].items()})

if __name__ == '__main__':
    main()
