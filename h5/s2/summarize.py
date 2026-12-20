#!/usr/bin/env python3
"""Combine H5-S eval JSON with Transformer baseline JSONs into summary tables."""
import argparse, glob, json, statistics

def ms(vals):
    vals = [float(v) for v in vals]
    if len(vals) == 1: return {'mean': vals[0], 'std': 0.0, 'n': 1, 'vals': vals}
    return {'mean': statistics.mean(vals), 'std': statistics.stdev(vals), 'n': len(vals), 'vals': vals}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--h5s', default='results/eval_h5s_v2.json'); ap.add_argument('--tf_glob', default='results/tf_{task}_seed*.json'); ap.add_argument('--out', default='results/summary.json')
    a = ap.parse_args()
    h5 = json.load(open(a.h5s))
    tf = {}
    for task in ('char', 'reg', 'ir'):
        files = sorted(glob.glob(a.tf_glob.format(task=task)))
        rs = [json.load(open(f)) for f in files]
        if not rs: tf[task] = {'n_seeds': 0}; continue
        t = {'n_seeds': len(rs), 'params': [r.get('params') for r in rs], 'traj': [r.get('traj') for r in rs]}
        if task == 'char':
            t['in_dist_len4_20'] = ms([r['in_dist_len4_20'] for r in rs]); t['len_gen_21_32'] = ms([r['len_gen_21_32'] for r in rs])
            t['per_len_21_32'] = {str(L): ms([r['per_len_21_32'][str(L)] for r in rs]) for L in range(21, 33)}
        elif task == 'reg':
            t['per_K'] = {str(K): {k: ms([r[f'K{K}'][k] for r in rs]) for k in ('exact_all8', 'reg0')} for K in range(1, 17)}
        else:
            t['per_K'] = {str(K): {'top': ms([r[f'K{K}']['top'] for r in rs])} for K in (4, 6, 8, 10, 12, 14, 16)}
        tf[task] = t
    out = {'h5s': h5['aggregate'], 'h5s_per_seed': h5['per_seed'], 'tf': tf, 'h5s_ckpts': h5.get('ckpts'), 'n': h5.get('n'), 'eval_seed': h5.get('eval_seed')}
    json.dump(out, open(a.out, 'w'), indent=1)
    ag = h5['aggregate']
    print('H5-S v2 (%d seeds, n=%d): char in-dist %.4f±%.4f, len21-32 %.4f±%.4f; reg K4 %.4f, K8 %.4f, K16 %.4f; ir K8 %.4f, K16 %.4f' % (
        len(h5['per_seed']), h5['n'], ag['char_in_dist']['mean'], ag['char_in_dist']['std'], ag['char_len_gen_21_32']['mean'], ag['char_len_gen_21_32']['std'],
        ag['reg_per_K']['4']['exact_all8']['mean'], ag['reg_per_K']['8']['exact_all8']['mean'], ag['reg_per_K']['16']['exact_all8']['mean'],
        ag['ir_per_K']['8']['top']['mean'], ag['ir_per_K']['16']['top']['mean']))
    for task in ('char', 'reg', 'ir'):
        t = tf[task]
        if t['n_seeds'] == 0: print('TF', task, 'MISSING'); continue
        if task == 'char': print('TF char (%d seeds): in-dist %.4f±%.4f, len21-32 %.4f±%.4f' % (t['n_seeds'], t['in_dist_len4_20']['mean'], t['in_dist_len4_20']['std'], t['len_gen_21_32']['mean'], t['len_gen_21_32']['std']))
        elif task == 'reg': print('TF reg (%d seeds): K4 %.4f, K8 %.4f, K16 %.4f' % (t['n_seeds'], t['per_K']['4']['exact_all8']['mean'], t['per_K']['8']['exact_all8']['mean'], t['per_K']['16']['exact_all8']['mean']))
        else: print('TF ir (%d seeds): K8 %.4f, K16 %.4f' % (t['n_seeds'], t['per_K']['8']['top']['mean'], t['per_K']['16']['top']['mean']))
    print('WROTE', a.out)

if __name__ == '__main__':
    main()