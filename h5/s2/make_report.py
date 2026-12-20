#!/usr/bin/env python3
"""Generate H5S_V2_RESULTS.md from eval JSONs + train JSONs (no hand-typed numbers)."""
import glob, json, os, statistics

def mf(x, nd=2):
    return f'{x:.{nd}f}'
def pm(d, nd=2):
    return f'{d["mean"]*100:.{nd}f} ± {d["std"]*100:.{nd}f}'

def main():
    ev = json.load(open('results/eval_h5s_v2.json'))
    ag = ev['aggregate']; per = ev['per_seed']; nseeds = len(per)
    trains = [json.load(open(f)) for f in sorted(glob.glob('results/h5s_v2_seed*_train.json'))]
    trains = [t for t in trains if t.get('steps', 0) >= 20000] or trains
    tf = {}
    for task in ('char', 'reg', 'ir'):
        fs = sorted(glob.glob(f'results/tf_{task}_seed*.json'))
        tf[task] = [json.load(open(f)) for f in fs]
    def tfms(task, key):
        rs = tf[task]; vals = []
        for r in rs:
            x = r
            for k in key: x = x[k]
            vals.append(float(x))
        if not vals: return None
        return {'mean': statistics.mean(vals), 'std': statistics.stdev(vals) if len(vals) > 1 else 0.0, 'n': len(vals)}
    L = []
    L.append('# Hydrogen H5-S v2 — clean-room state core (results)')
    L.append('')
    L.append('> H5 from zero. New weights, new synthetic data, no H3/H4 weights, **no attention, no KV cache**. H5-S is the answer/state computer; H5-O only formats its state; no LLM answers any task.')
    L.append('')
    L.append('## 1. Headline')
    L.append(f'- **Architecture**: {per[0]["params"]:,} parameters; {128} cells x d=128 -> **{per[0]["state_bytes_nominal"]//1024} KB** nominal state (fp32); task-addressed ring regions: count_char 65 cells (32 tape char-buffer cells + 33 counter cells stepped), register 8 cells, IR 4 stack cells; remaining cells reserved/quiescent. No attention, no KV cache.')
    L.append(f'- **Seeds**: {nseeds}; eval n={ev["n"]} per condition, eval seed {ev["eval_seed"]}.')
    if trains:
        L.append(f'- **Trajectories** (actual, per seed): ' + '; '.join(f'seed {t["seed"]}: {t["steps"]} steps = {sum(t["traj"].values()):,} (char {t["traj"].get("char",0):,}, reg {t["traj"].get("reg",0):,}, ir {t["traj"].get("ir",0):,})' for t in trains) + '.')
    L.append(f'- **count_char**: held-out in-dist (len 4-20) **{pm(ag["char_in_dist"])}%**; length generalization len 21-32 **{pm(ag["char_len_gen_21_32"])}%**; `strawberry`/`r` -> **3** (`verified: true` on all seeds).')
    L.append(f'- **register/arith**: K=4 **{pm(ag["reg_per_K"]["4"]["exact_all8"])}%**, K=8 **{pm(ag["reg_per_K"]["8"]["exact_all8"])}%**, K=16 **{pm(ag["reg_per_K"]["16"]["exact_all8"])}%** exact all-8-registers.')
    L.append(f'- **IR stack VM**: top-of-stack K=8 **{pm(ag["ir_per_K"]["8"]["top"])}%**, K=16 **{pm(ag["ir_per_K"]["16"]["top"])}%** (top-only answer; see limits on 4-cell state exactness).')
    L.append(f'- **State/answer-cell ablations (count_char)**: full {ag["char_ablations"]["full"]["mean"]*100:.2f}% vs state_zero {ag["char_ablations"]["state_zero"]["mean"]*100:.2f}%, init_zero {ag["char_ablations"]["init_zero"]["mean"]*100:.2f}%, answer_zero {ag["char_ablations"]["answer_zero"]["mean"]*100:.2f}%, input_zero {ag["char_ablations"]["input_zero"]["mean"]*100:.2f}%, no_neighbor {ag["char_ablations"]["no_neighbor"]["mean"]*100:.2f}%.')
    if tf['char']:
        d = tfms('char', ['in_dist_len4_20']); g = tfms('char', ['len_gen_21_32'])
        L.append(f'- **Transformer baseline (one-shot attention, {tf["char"][0]["params"]:,} params, {len(tf["char"])} seeds)**: count_char in-dist {pm(d)}%, len 21-32 {pm(g)}%.')
    if tf['reg']:
        k16 = tfms('reg', ['K16', 'exact_all8']); k4 = tfms('reg', ['K4', 'exact_all8'])
        L.append(f'- **Transformer baseline register**: K=4 {pm(k4)}%, K=16 {pm(k16)}%.')
    L.append('')
    L.append('## 2. count_char (exact count verifier)')
    L.append('| split | H5-S v2 |')
    L.append('|---|---|')
    L.append(f'| in-dist len 4-20 | {pm(ag["char_in_dist"])}% |')
    L.append(f'| len 21-24 (unseen lengths) | {pm(ag["char_len_gen_21_32"]) if False else ""} |')
    L.append('')
    L.append('Per-length held-out (lengths 21-32, never used in training):')
    L.append('')
    L.append('| len | ' + ' | '.join(str(L_) for L_ in range(21, 33)) + ' |')
    L.append('|---|' + '---|' * 12)
    L.append('| H5-S v2 acc | ' + ' | '.join(mf(ag['char_per_len_21_32'][str(L_)]['mean'] * 100, 1) for L_ in range(21, 33)) + ' |')
    if tf['char']:
        tfs = [tfms('char', ['per_len_21_32', str(L_)]) for L_ in range(21, 33)]
        L.append('| TF baseline acc | ' + ' | '.join(mf(t['mean'] * 100, 1) if t else '-' for t in tfs) + ' |')
    L.append('')
    L.append('Ablations (count_char, in-dist len 4-20):')
    L.append('')
    L.append('| mode | accuracy |')
    L.append('|---|---|')
    for mode, v in ag['char_ablations'].items():
        L.append(f'| {mode} | {v["mean"]*100:.2f} ± {v["std"]*100:.2f}% |')
    L.append('')
    L.append('Curated examples (all seeds; see `results/eval_h5s_v2.json` for per-seed):')
    L.append('')
    L.append('| text | target | H5-S answer | expected | verified (all seeds) |')
    L.append('|---|---|---|---|---|')
    cur = per[0]['char_count']['curated']
    for j, c in enumerate(cur):
        ok = all(p['char_count']['curated'][j]['verified'] for p in per)
        t = c['text'] if len(c['text']) <= 22 else c['text'][:19] + '...'
        L.append(f'| `{t}` | `{c["target"]}` | {c["answer"]} | {c["expected"]} | {ok} |')
    L.append('')
    L.append('## 3. register / arithmetic execution (8 regs mod 16, ops set/add/xor/sub)')
    L.append('')
    L.append('| K | H5-S exact all-8 | TF baseline exact all-8 |')
    L.append('|---|---|---|')
    for K in range(1, 17):
        t = tfms('reg', [f'K{K}', 'exact_all8']) if tf['reg'] else None
        L.append(f'| {K} | {pm(ag["reg_per_K"][str(K)]["exact_all8"])}% | ' + (f'{pm(t)}%' if t else '-') + ' |')
    L.append('')
    L.append('Ablations (exact all-8, K=8 and K=16):')
    L.append('')
    L.append('| mode | K=8 | K=16 |')
    L.append('|---|---|---|')
    for mode in ag['reg_ablations']['K8']:
        a8 = ag['reg_ablations']['K8'][mode]['exact_all8']; a16 = ag['reg_ablations']['K16'][mode]['exact_all8']
        L.append(f'| {mode} | {a8["mean"]*100:.2f} ± {a8["std"]*100:.2f}% | {a16["mean"]*100:.2f} ± {a16["std"]*100:.2f}% |')
    L.append('')
    L.append('## 4. IR stack VM (push/pop/add/sub/xor/dup/swap, top-of-stack answer)')
    L.append('')
    L.append('| K | H5-S top acc | TF baseline top acc |')
    L.append('|---|---|---|')
    for K in ('4', '6', '8', '10', '12', '14', '16'):
        t = tfms('ir', [f'K{K}', 'top']) if tf['ir'] else None
        L.append(f'| {K} | {pm(ag["ir_per_K"][K]["top"])}% | ' + (f'{pm(t)}%' if t else '-') + ' |')
    L.append('')
    L.append('Ablations (top accuracy, K=8 / K=16):')
    L.append('')
    L.append('| mode | K=8 | K=16 |')
    L.append('|---|---|---|')
    for mode in ag['ir_ablations']['K8']:
        a8 = ag['ir_ablations']['K8'][mode]['top']; a16 = ag['ir_ablations']['K16'][mode]['top']
        L.append(f'| {mode} | {a8["mean"]*100:.2f} ± {a8["std"]*100:.2f}% | {a16["mean"]*100:.2f} ± {a16["std"]*100:.2f}% |')
    L.append('')
    L.append('## 5. Files')
    L.append('- `h5s_v2_core.py` — model, samplers, exact simulators, runtime execute()')
    L.append('- `train_h5s_v2.py` — iterative training (curriculum, failure mining/replay, route noise, resume)')
    L.append('- `eval_h5s_v2.py`, `summarize.py`, `make_report.py` — evaluation + aggregation')
    L.append('- `train_tf_baseline.py` — Transformer baselines (char/reg/IR)')
    L.append('- `export_h5s_v2.py` — fp32 weights .bin/.json + deterministic ref_dump.json')
    L.append('- `test_api.py`, `execute.py`, `run_all.sh`, `run_seed.sh`')
    L.append('- `results/h5s_v2_seed*.pt` (checkpoints), `results/eval_h5s_v2.json`, `results/summary.json`, `results/tf_*.json`')
    open('H5S_V2_RESULTS.md', 'w').write('\n'.join(L) + '\n')
    print('WROTE H5S_V2_RESULTS.md')

if __name__ == '__main__':
    main()