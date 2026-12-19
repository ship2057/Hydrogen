#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""R3 summarizer for H2-hotfixed3 results/trials/trials.csv.
- Carried old 122 rows (r1/r2, data_mix hotfixed/h2_128_train; primary best_val_loss/psnr) are kept and reported separately.
- New R3 LLM rows (data_mix=v5_balanced; primary_metric=task_composite, higher better) are ranked by task_composite
  recomputed from bucket columns; bucket leaders, ablation summary and best-by-bucket are written.
Outputs: trials_report.md (r3), trials_report_old_r1r2.md (copy of archive), leaderboard_llm_r3.csv, leaderboard_llm_old_r1r2.csv,
leaderboard_image.csv, best_by_bucket.json, best_configs_summary.json.
"""
import csv, json, statistics as st, collections, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRIALS = ROOT / 'results' / 'trials'
CSV_PATH = TRIALS / 'trials.csv'
BUCKETS = ['identity', 'dialogue', 'ir', 'code', 'memory']


def num(s, default=None):
    try:
        if s is None or s == '':
            return default
        return float(s)
    except Exception:
        return default


def bucket_scores(r):
    idv = num(r.get('proxy_identity_acc'))
    dlg = num(r.get('proxy_dialogue_acc'))
    irv = num(r.get('proxy_ir_valid_rate')); iri = num(r.get('proxy_ir_intent_acc'))
    ir = (irv + iri) / 2.0 if (irv is not None and iri is not None) else None
    comp_c = num(r.get('proxy_code_compile_rate')); unit = num(r.get('proxy_code_unit_rate'))
    code = (comp_c + unit) / 2.0 if (comp_c is not None and unit is not None) else comp_c
    mem = num(r.get('proxy_memory_acc'))
    b = {'identity': idv, 'dialogue': dlg, 'ir': ir, 'code': code, 'memory': mem}
    vals = [v for v in b.values() if v is not None]
    comp = (sum(vals) / len(vals)) if vals else None
    return b, comp


def prereg_proxy(r):
    """Pre-registered Balanced formula mapped onto trial bucket proxies (identity excluded):
    0.30*IR(0.4*valid+0.4*intent+0.2*semantic[field proxy]) + 0.30*Code(0.4*compile+0.6*unit_pass; PH/FD not split in proxy)
    + 0.20*Memory(0.5*retr+0.5*comp) + 0.20*Dialogue. Sensitivity/reporting only; trial primary selection remains proxy_task_composite."""
    v = num(r.get('proxy_ir_valid_rate')); i = num(r.get('proxy_ir_intent_acc')); sem = num(r.get('proxy_ir_semantic_rate'))
    ir = None if (v is None or i is None) else 0.4 * v + 0.4 * i + 0.2 * (sem if sem is not None else 0.0)
    c = num(r.get('proxy_code_compile_rate')); u = num(r.get('proxy_code_unit_rate'))
    code = None if c is None else (0.4 * c + 0.6 * (u if u is not None else c))
    ra = num(r.get('proxy_memory_retrieval_acc')); ca = num(r.get('proxy_memory_compression_acc')); ma = num(r.get('proxy_memory_acc'))
    mem = (0.5 * ra + 0.5 * ca) if (ra is not None and ca is not None) else ma
    dlg = num(r.get('proxy_dialogue_acc'))
    parts = [(0.30, ir), (0.30, code), (0.20, mem), (0.20, dlg)]
    if any(x is None for _, x in parts):
        avail = [(w, x) for w, x in parts if x is not None]
        return (sum(w * x for w, x in avail) / sum(w for w, _ in avail)) if avail else None
    return sum(w * x for w, x in parts)


def md_table(headers, rows):
    out = ['| ' + ' | '.join(headers) + ' |', '|' + '|'.join(['---'] * len(headers)) + '|']
    for row in rows:
        out.append('| ' + ' | '.join(str(x if x is not None else '').replace('|', '/') for x in row) + ' |')
    return '\n'.join(out)


def fmt(x, nd=4):
    return '' if x is None else (f'{x:.{nd}f}')


def main():
    rows = list(csv.DictReader(open(CSV_PATH, encoding='utf-8')))
    for r in rows:
        r['_b'], r['_comp'] = bucket_scores(r)
        r['_prereg'] = prereg_proxy(r)
    new = [r for r in rows if r['family'] == 'llm' and r.get('data_mix') == 'v5_balanced']
    old = [r for r in rows if r['family'] == 'llm' and r.get('data_mix') != 'v5_balanced']
    img = [r for r in rows if r['family'] == 'image']
    img_base = [r for r in img if r['origin'] == 'baseline']
    img_trials = [r for r in img if r['origin'] != 'baseline']
    okstatus = ('completed', 'early_stopped')
    new_ok = [r for r in new if r['status'] in okstatus and r['_comp'] is not None]
    new_ok.sort(key=lambda r: -r['_comp'])
    new_prereg = [r for r in new_ok if r['_prereg'] is not None]
    new_prereg.sort(key=lambda r: -r['_prereg'])
    old_ok = [r for r in old if r['status'] in okstatus]
    old_ok.sort(key=lambda r: num(r.get('val_loss'), 1e9))
    img_trials.sort(key=lambda r: -(num(r.get('psnr'), 0) or 0))

    # recompute consistency
    maxdiff = 0.0
    for r in new_ok:
        dec = num(r.get('proxy_task_composite'))
        if dec is not None and r['_comp'] is not None:
            maxdiff = max(maxdiff, abs(dec - r['_comp']))
    # leaders
    best = new_ok[0] if new_ok else None
    best_initial = next((r for r in new_ok if r['origin'] == 'initial'), None)
    best_evo = next((r for r in new_ok if r['origin'] in ('mutate', 'crossover')), None)
    leaders = {}
    for b in BUCKETS:
        cand = [r for r in new_ok if r['_b'][b] is not None]
        cand.sort(key=lambda r: (-(r['_b'][b] or 0), -(r['_comp'] or 0)))
        leaders[b] = [{'trial_id': r['trial_id'], 'origin': r['origin'], 'score': r['_b'][b], 'composite': r['_comp'],
                       'status': r['status'], 'rank_comp': new_ok.index(r) + 1} for r in cand[:5]]
    anchor = next((r for r in new_ok if r['trial_id'] == 'llm_r3_g0_000'), None)

    # ablation summary
    abl = {}
    for mode in ('no_refiner', 'random_routing', 'no_rag'):
        vals = [num(r.get(f'ablation_{mode}_delta')) for r in new_ok]
        vals = [v for v in vals if v is not None]
        abl[mode] = {'n': len(vals), 'mean_delta': (st.mean(vals) if vals else None),
                     'median_delta': (st.median(vals) if vals else None),
                     'n_positive': sum(1 for v in vals if v > 1e-9), 'n_zero': sum(1 for v in vals if abs(v) <= 1e-9),
                     'n_negative': sum(1 for v in vals if v < -1e-9)}
    # config-level ablation group means
    def grp(keyfn, label):
        g = collections.defaultdict(list)
        for r in new_ok:
            g[keyfn(r)].append(r)
        out = []
        for k in sorted(g):
            rs = g[k]
            out.append([label, k, len(rs), fmt(st.mean(x['_comp'] for x in rs)), fmt(st.mean(x['_b']['identity'] or 0 for x in rs), 3),
                        fmt(st.mean(x['_b']['dialogue'] or 0 for x in rs), 3), fmt(st.mean(x['_b']['ir'] or 0 for x in rs), 3),
                        fmt(st.mean(x['_b']['code'] or 0 for x in rs), 3), fmt(st.mean(x['_b']['memory'] or 0 for x in rs), 3),
                        fmt(st.mean(num(x.get('val_loss'), 0) or 0 for x in rs), 4)])
        return out
    groups = []
    groups += grp(lambda r: r.get('refiner_routing', ''), 'routing')
    groups += grp(lambda r: r.get('refiner_steps', ''), 'T')
    groups += grp(lambda r: 'balanced' if r.get('task_target_frac') not in ('', '{}', None) else ('task_include' if r.get('task_include') not in ('', '[]', None) else 'natural'), 'data_mix_policy')
    groups += grp(lambda r: 'short' if r.get('identity_short_only') == 'true' else 'full', 'identity_short_only')
    groups += grp(lambda r: r.get('model_size', ''), 'model')
    groups += grp(lambda r: r.get('steps', ''), 'steps')

    out = ['# H2-hotfixed3 R3 trial report (auto-generated from trials.csv; no fabricated rows)', '']
    out.append(f'- total rows: {len(rows)} = carried old {len(old)} LLM + {len(img)} image (r1/r2) + **new R3 {len(new)} LLM (v5_balanced)**')
    stc = collections.Counter(r['status'] for r in rows)
    out.append(f'- status counts: {dict(stc)}')
    out.append(f'- new R3: {len(new_ok)}/{len(new)} ranked by task_composite; composite = equal-weight mean of identity, dialogue, mean(IR valid,intent), mean(code compile,unit), memory acc; max |recomputed - CSV proxy_task_composite| = {maxdiff:.6g}')
    out.append('- old 122 rows (hotfixed1/v4 data; r2 round) are NOT comparable to v5_balanced rows; ranked separately below. Image rows carried unchanged (canonical H2 r2).')
    out.append('')

    out.append('## R3 NEW LLM trials on v5_balanced data (ranked by task_composite, higher is better; val_loss is early-stop only)')
    out.append('')
    hdr = ['rank', 'trial_id', 'gen', 'origin', 'status', 'task_comp', 'id', 'dialogue', 'ir', 'code', 'mem', 'val_loss',
           'routing', 'T', 'nodes', 'topk', 'k', 'id_ov', 'ref_ov', 'mix', 'id_short', 'model', 'lr', 'steps',
           'abl_no_ref', 'abl_rand', 'abl_no_rag', 'd_ref', 'd_rand', 'd_rag', 'params', 'elapsed_s', 'rss_mb', 'parents']
    table = []
    for i, r in enumerate(new_ok, 1):
        mix = 'bal' if r.get('task_target_frac') not in ('', '{}', None) else ('include' if r.get('task_include') not in ('', '[]', None) else 'natural')
        table.append([i, r['trial_id'], r.get('generation', ''), r['origin'], r['status'], fmt(r['_comp']), fmt(r['_b']['identity'], 3), fmt(r['_b']['dialogue'], 3),
                      fmt(r['_b']['ir'], 3), fmt(r['_b']['code'], 3), fmt(r['_b']['memory'], 3), fmt(num(r.get('val_loss')), 4),
                      r.get('refiner_routing', ''), r.get('refiner_steps', ''), r.get('refiner_nodes', ''), r.get('refiner_top_k', ''),
                      r.get('retrieval_k', ''), r.get('identity_oversample', ''), r.get('refusal_oversample', ''), mix,
                      r.get('identity_short_only', ''), r.get('model_size', ''), r.get('lr', ''), r.get('steps', ''),
                      fmt(num(r.get('proxy_ablation_no_refiner_composite')), 3), fmt(num(r.get('proxy_ablation_random_routing_composite')), 3),
                      fmt(num(r.get('proxy_ablation_no_rag_composite')), 3), fmt(num(r.get('ablation_no_refiner_delta')), 3),
                      fmt(num(r.get('ablation_random_routing_delta')), 3), fmt(num(r.get('ablation_no_rag_delta')), 3),
                      r.get('params', ''), r.get('elapsed_s', ''), r.get('rss_peak_mb', ''), r.get('parents', '')])
    out.append(md_table(hdr, table) if table else '(no R3 rows yet)')
    out.append('')

    out.append('## Best by task bucket (R3 new rows; top-5 per bucket; rank = overall composite rank)')
    out.append('')
    for b in BUCKETS:
        out.append(f'### {b}')
        out.append(md_table(['rank_in_bucket', 'trial_id', 'origin', 'status', 'bucket_score', 'composite', 'overall_rank'],
                            [[i, x['trial_id'], x['origin'], x['status'], fmt(x['score'], 4), fmt(x['composite'], 4), x['rank_comp']] for i, x in enumerate(leaders[b], 1)]))
        out.append('')
    out.append('### Best overall / initial / evolved / pre-reg anchor')
    out.append('')
    for lbl, r in (('best_overall', best), ('best_initial', best_initial), ('best_evolved', best_evo), ('prereg_anchor_g0_000', anchor)):
        if r is None:
            out.append(f'- {lbl}: (none)')
        else:
            out.append(f"- {lbl}: **{r['trial_id']}** origin={r['origin']} status={r['status']} task_composite={fmt(r['_comp'])} buckets(id/dlg/ir/code/mem)={fmt(r['_b']['identity'],3)}/{fmt(r['_b']['dialogue'],3)}/{fmt(r['_b']['ir'],3)}/{fmt(r['_b']['code'],3)}/{fmt(r['_b']['memory'],3)} val_loss={fmt(num(r.get('val_loss')),4)} rank={new_ok.index(r)+1}")
    out.append('')
    out.append('### Pre-registered Balanced weighted formula mapped onto trial proxies (identity excluded; reporting/sensitivity)')
    out.append('')
    out.append('- formula: 0.30*IR_score + 0.30*Code_score + 0.20*Memory_score + 0.20*Dialogue; IR_score=0.4*valid+0.4*intent+0.2*semantic(proxy for field_acc); Code_score=0.4*compile+0.6*unit_pass (PH/FD not split in proxy); Memory_score=0.5*retrieval+0.5*compression; Dialogue=proxy heuristic. Identity excluded.')
    out.append('- note: trial primary selection/elites use proxy_task_composite (equal-weight 5 buckets); this pre-reg-weighted proxy is reported for the trial-best-vs-pre-reg comparison; official pre-reg numbers come from eval on the held-out eval sets (not trial proxies).')
    out.append('')
    out.append(md_table(['rank', 'trial_id', 'origin', 'prereg_proxy_comp', 'task_comp', 'id', 'dialogue', 'ir', 'code', 'mem', 'val_loss', 'status'],
                        [[i, r['trial_id'], r['origin'], fmt(r['_prereg']), fmt(r['_comp']), fmt(r['_b']['identity'], 3), fmt(r['_b']['dialogue'], 3),
                          fmt(r['_b']['ir'], 3), fmt(r['_b']['code'], 3), fmt(r['_b']['memory'], 3), fmt(num(r.get('val_loss')), 4), r['status']] for i, r in enumerate(new_prereg[:15], 1)]))
    out.append('')
    out.append(f"- pre-reg-weighted proxy leaders: overall **{new_prereg[0]['trial_id']}** ({fmt(new_prereg[0]['_prereg'])}) ; initial **{next((r['trial_id'] for r in new_prereg if r['origin']=='initial'), None)}** ; evolved **{next((r['trial_id'] for r in new_prereg if r['origin'] in ('mutate','crossover')), None)}** ; anchor g0_000 rank {next((i+1 for i,r in enumerate(new_prereg) if r['trial_id']=='llm_r3_g0_000'), None)} ({fmt(next((r['_prereg'] for r in new_prereg if r['trial_id']=='llm_r3_g0_000'), None))})")
    out.append('')
    out.append('### Ablation deltas (full - ablated; positive = ablation hurts; across all R3 rows with ablations)')
    out.append('')
    out.append(md_table(['mode', 'n', 'mean_delta', 'median_delta', 'n_positive', 'n_zero', 'n_negative'],
                        [[m, abl[m]['n'], fmt(abl[m]['mean_delta'], 4), fmt(abl[m]['median_delta'], 4), abl[m]['n_positive'], abl[m]['n_zero'], abl[m]['n_negative']] for m in abl]))
    out.append('')
    out.append('### Group means by config knob (R3 new rows)')
    out.append('')
    out.append(md_table(['knob', 'value', 'n', 'task_comp', 'id', 'dialogue', 'ir', 'code', 'mem', 'val_loss'], groups))
    out.append('')

    out.append('## Carried OLD LLM trials (122-row r2 round: hotfixed1 data for r1/r2; NOT comparable to v5_balanced; ranked by val_loss, reported for archive)')
    out.append('')
    out.append(f'- old LLM rows: {len(old_ok)} ({dict(collections.Counter(r["origin"] for r in old_ok))}); old image rows: {len(img)} carried (baseline H2 r2 + 9 initial + 4 mutations).')
    out.append('- old best by val_loss (r1/r2; different data): ' + (f"**{old_ok[0]['trial_id']}** val_loss={fmt(num(old_ok[0].get('val_loss')))}" if old_ok else '(none)'))
    out.append('')

    out.append('## Image-hypercube trials (carried from round 1; 150 zh even test scenes; baseline H2 r2 canonical 18.2107/0.6858)')
    out.append('')
    out.append(md_table(['rank', 'trial_id', 'origin', 'status', 'psnr', 'ssim', 'permute_psnr', 'sparse_psnr', 'sparse_id'],
                        [['base' if r in img_base else i, r['trial_id'], r['origin'], r['status'], fmt(num(r.get('psnr')), 4), fmt(num(r.get('ssim')), 4),
                          fmt(num(r.get('permute_memory_psnr')), 3), fmt(num(r.get('sparse_psnr')), 3), r.get('sparse_identical_count', '')]
                         for i, r in enumerate(img_base + img_trials, 1)]))
    out.append('')
    (TRIALS / 'trials_report.md').write_text('\n'.join(out), encoding='utf-8')

    # leaderboards
    def write_csv(path, rs, cols):
        with open(path, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f); w.writerow(cols)
            for i, r in enumerate(rs, 1):
                w.writerow([i] + [r.get(c, '') for c in cols[1:]])
    cols_new = ['rank', 'trial_id', 'generation', 'origin', 'status', 'primary_metric_name', 'primary_metric', 'higher_is_better',
                'proxy_task_composite', 'proxy_prereg_weighted_composite', 'proxy_identity_acc', 'proxy_dialogue_acc', 'proxy_ir_valid_rate', 'proxy_ir_intent_acc',
                'proxy_code_compile_rate', 'proxy_code_unit_rate', 'proxy_memory_acc', 'proxy_ablation_no_refiner_composite',
                'proxy_ablation_random_routing_composite', 'proxy_ablation_no_rag_composite', 'ablation_no_refiner_delta',
                'ablation_random_routing_delta', 'ablation_no_rag_delta', 'val_loss', 'final_val_loss', 'refiner_steps',
                'refiner_nodes', 'refiner_routing', 'refiner_tau', 'entropy_lambda', 'balance_lambda', 'alpha_init', 'refiner_top_k',
                'noise', 'retrieval_k', 'retrieval_chars', 'identity_oversample', 'refusal_oversample', 'task_oversample',
                'task_target_frac', 'task_include', 'epoch_size', 'identity_short_only', 'data_mix', 'data_version',
                'model_size', 'lr', 'min_lr', 'weight_decay', 'dropout', 'warmup', 'batch_size', 'grad_accum', 'steps', 'seed',
                'parents', 'params', 'elapsed_s', 'rss_peak_mb', 'best_step', 'ckpt_path', 'config_path', 'log_path', 'notes']
    for r in new_ok:
        r['proxy_prereg_weighted_composite'] = r['_prereg']
    write_csv(TRIALS / 'leaderboard_llm_r3.csv', new_ok, cols_new)
    cols_old = ['rank', 'trial_id', 'generation', 'origin', 'status', 'primary_metric_name', 'primary_metric', 'higher_is_better', 'val_loss',
                'final_val_loss', 'proxy_identity_acc', 'proxy_boundary_acc', 'proxy_ir_valid_rate', 'proxy_ir_intent_acc',
                'proxy_code_compile_rate', 'refiner_steps', 'refiner_nodes', 'refiner_routing', 'retrieval_k', 'retrieval_chars',
                'identity_oversample', 'refusal_oversample', 'data_mix', 'data_version', 'model_size', 'lr', 'steps', 'seed',
                'parents', 'elapsed_s', 'best_step', 'ckpt_path', 'config_path', 'log_path', 'notes']
    write_csv(TRIALS / 'leaderboard_llm_old_r1r2.csv', old_ok, cols_old)
    cols_img = ['rank', 'trial_id', 'generation', 'origin', 'status', 'primary_metric_name', 'primary_metric', 'psnr', 'ssim',
                'permute_memory_psnr', 'sparse_psnr', 'sparse_identical_count', 'random_routing_psnr', 'fixed_routing_psnr',
                'no_exec_psnr', 'no_memory_psnr', 'refiner_steps', 'refiner_tau', 'variant', 'lr', 'steps', 'seed', 'elapsed_s', 'ckpt_path', 'config_path', 'log_path']
    write_csv(TRIALS / 'leaderboard_image.csv', img_base + img_trials, cols_img)

    best_by_bucket = {
        'formula': 'equal-weight mean over present buckets: identity=proxy_identity_acc; dialogue=proxy_dialogue_acc; ir=mean(proxy_ir_valid_rate,proxy_ir_intent_acc); code=mean(proxy_code_compile_rate,proxy_code_unit_rate) (compile if unit None); memory=proxy_memory_acc',
        'selection': 'highest proxy_task_composite among completed/early_stopped v5_balanced rows; val_loss only early stop; old 122 rows and image excluded from R3 ranking',
        'data_version': 'v5_balanced',
        'buckets': leaders,
        'best_overall': None if not best else {'trial_id': best['trial_id'], 'origin': best['origin'], 'task_composite': best['_comp'], 'buckets': best['_b'], 'val_loss': num(best.get('val_loss')), 'status': best['status']},
        'best_initial': None if not best_initial else {'trial_id': best_initial['trial_id'], 'task_composite': best_initial['_comp'], 'buckets': best_initial['_b']},
        'best_evolved': None if not best_evo else {'trial_id': best_evo['trial_id'], 'origin': best_evo['origin'], 'task_composite': best_evo['_comp'], 'buckets': best_evo['_b'], 'parents': best_evo.get('parents')},
        'prereg_anchor': None if not anchor else {'trial_id': anchor['trial_id'], 'task_composite': anchor['_comp'], 'buckets': anchor['_b'], 'rank': new_ok.index(anchor) + 1, 'val_loss': num(anchor.get('val_loss'))},
        'prereg_weighted_proxy': {
            'formula': '0.30*IR_score+0.30*Code_score+0.20*Memory_score+0.20*Dialogue (identity excluded; proxy mapping: IR=0.4valid+0.4intent+0.2semantic; Code=0.4compile+0.6unit; Memory=0.5retr+0.5comp; Dialogue=acc)',
            'leaders_top10': [{'trial_id': r['trial_id'], 'origin': r['origin'], 'prereg_proxy': r['_prereg'], 'task_composite': r['_comp']} for r in new_prereg[:10]],
            'best_overall': None if not new_prereg else {'trial_id': new_prereg[0]['trial_id'], 'origin': new_prereg[0]['origin'], 'prereg_proxy': new_prereg[0]['_prereg'], 'task_composite': new_prereg[0]['_comp']},
            'best_evolved': next(({'trial_id': r['trial_id'], 'origin': r['origin'], 'prereg_proxy': r['_prereg'], 'task_composite': r['_comp']} for r in new_prereg if r['origin'] in ('mutate', 'crossover')), None),
            'anchor_g0_000': next(({'trial_id': r['trial_id'], 'prereg_proxy': r['_prereg'], 'task_composite': r['_comp'], 'rank': i+1} for i, r in enumerate(new_prereg) if r['trial_id'] == 'llm_r3_g0_000'), None),
        },
        'ablation_summary': abl,
    }
    json.dump(best_by_bucket, open(TRIALS / 'best_by_bucket.json', 'w'), indent=2)
    summary = {
        'n_total': len(rows), 'n_old_llm': len(old), 'n_new_llm': len(new), 'n_new_ranked': len(new_ok), 'n_image': len(img),
        'statuses': dict(stc), 'composite_recompute_maxdiff': maxdiff,
        'best_r3': best_by_bucket['best_overall'], 'best_by_bucket': leaders,
        'prereg_weighted_proxy': best_by_bucket['prereg_weighted_proxy'],
        'old_best_by_val_loss': None if not old_ok else {'trial_id': old_ok[0]['trial_id'], 'val_loss': num(old_ok[0].get('val_loss'))},
        'image_baseline': None if not img_base else {'trial_id': img_base[0]['trial_id'], 'psnr': num(img_base[0].get('psnr')), 'ssim': num(img_base[0].get('ssim'))},
        'image_best_trial': None if not img_trials else {'trial_id': img_trials[0]['trial_id'], 'psnr': num(img_trials[0].get('psnr'))},
    }
    json.dump(summary, open(TRIALS / 'best_configs_summary.json', 'w'), indent=2)
    print('[summarize_r3] wrote trials_report.md; old_llm=%d new_llm=%d ranked=%d image=%d; best=%s comp=%s; recompute_maxdiff=%.2g' % (
        len(old), len(new), len(new_ok), len(img), best['trial_id'] if best else None, fmt(best['_comp']) if best else None, maxdiff))


if __name__ == '__main__':
    main()
