#!/usr/bin/env python3
"""Combine per-seed eval JSONs (results/eval_h5s_v2_seed*.json) into results/eval_h5s_v2.json."""
import glob, json
import eval_h5s_v2 as E

def main():
    files = sorted(glob.glob('results/eval_h5s_v2_seed*.json'))
    per = []
    for f in files:
        r = json.load(open(f)); per.append(r['per_seed'][0])
    per.sort(key=lambda x: x['ckpt'])
    out = {'per_seed': per, 'aggregate': E.aggregate(per), 'ckpts': [p['ckpt'] for p in per], 'n': per[0]['n'], 'eval_seed': per[0]['eval_seed']}
    json.dump(out, open('results/eval_h5s_v2.json', 'w'), indent=1)
    ag = out['aggregate']
    print('combined', len(per), 'seeds:', [f.split('/')[-1] for f in files])
    print('char in-dist %.4f±%.4f len21-32 %.4f±%.4f reg K16 %.4f±%.4f ir K16 %.4f±%.4f' % (ag['char_in_dist']['mean'], ag['char_in_dist']['std'], ag['char_len_gen_21_32']['mean'], ag['char_len_gen_21_32']['std'], ag['reg_per_K']['16']['exact_all8']['mean'], ag['reg_per_K']['16']['exact_all8']['std'], ag['ir_per_K']['16']['top']['mean'], ag['ir_per_K']['16']['top']['std']))

if __name__ == '__main__':
    main()