#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Summarize results/trials/trials.csv -> trials_report.md, per-family CSVs, best_configs_summary.json."""
import csv
import json
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRIALS = ROOT / 'results' / 'trials'
CSV_PATH = TRIALS / 'trials.csv'


def load():
    if not CSV_PATH.exists():
        raise SystemExit('no trials.csv yet')
    return list(csv.DictReader(open(CSV_PATH, encoding='utf-8')))


def num(s, default=float('inf')):
    try:
        return float(s)
    except Exception:
        return default


def is_ok(r):
    return r['status'] in ('completed', 'early_stopped') and r['primary_metric'] not in ('', None)


def md_table(headers, rows):
    out = ['| ' + ' | '.join(headers) + ' |', '|' + '|'.join(['---'] * len(headers)) + '|']
    for row in rows:
        out.append('| ' + ' | '.join(str(x).replace('|', '/') for x in row) + ' |')
    return '\n'.join(out)


def main():
    rows = load()
    llm = [r for r in rows if r['family'] == 'llm' and r['origin'] != 'baseline' and is_ok(r)]
    llm.sort(key=lambda r: num(r['primary_metric']))
    img = [r for r in rows if r['family'] == 'image' and r['origin'] != 'baseline' and is_ok(r)]
    img.sort(key=lambda r: -num(r['primary_metric']))
    base = [r for r in rows if r['origin'] == 'baseline']
    failed = [r for r in rows if not is_ok(r)]

    out = ['# H2-hotfixed trial report (auto-generated from trials.csv; no fabricated rows)', '']
    out.append(f'- total rows: {len(rows)}; LLM completed/early_stopped: {len(llm)}; image completed/early_stopped: {len(img)}; baseline rows: {len(base)}; failed/other: {len(failed)}')
    st = {}
    for r in rows:
        st[r['status']] = st.get(r['status'], 0) + 1
    out.append(f'- status counts: {st}')
    out.append('')

    # LLM
    out.append('## LLM trials (ranked by best_val_loss, lower is better; val-derived proxy metrics at final model; NOT eval rows)')
    out.append('')
    hdr = ['rank', 'trial_id', 'gen', 'origin', 'status', 'T', 'nodes', 'routing', 'topk', 'noise', 'tau', 'ent', 'bal', 'alpha',
           'k', 'chars', 'id_ov', 'data_mix', 'model', 'lr', 'wd', 'dropout', 'bs', 'grad_accum', 'steps', 'best_val_loss', 'final_val_loss',
           'proxy_id', 'proxy_boundary', 'proxy_id_keyfact', 'proxy_ir_valid', 'proxy_ir_intent', 'proxy_code', 'params', 'elapsed_s', 'rss_mb', 'notes']
    table = []
    for i, r in enumerate(llm, 1):
        table.append([i, r['trial_id'], r['generation'], r['origin'], r['status'], r['refiner_steps'], r['refiner_nodes'],
                      r['refiner_routing'], r['refiner_top_k'], r['noise'], r['refiner_tau'], r['entropy_lambda'],
                      r['balance_lambda'], r['alpha_init'], r['retrieval_k'], r['retrieval_chars'], r['identity_oversample'],
                      r['data_mix'], r['model_size'], r['lr'], r['weight_decay'], r['dropout'], r['batch_size'], r.get('grad_accum',''), r['steps'],
                      r['val_loss'], r['final_val_loss'], r['proxy_identity_acc'], r.get('proxy_boundary_acc',''), r.get('proxy_identity_keyfact_acc',''), r['proxy_ir_valid_rate'],
                      r['proxy_ir_intent_acc'], r['proxy_code_compile_rate'], r['params'], r['elapsed_s'], r['rss_peak_mb'],
                      r['notes']])
    out.append(md_table(hdr, table) if table else '(no LLM trials yet)')
    out.append('')

    # Image
    out.append('## Image-hypercube trials (ranked by PSNR on 150 zh even test scenes, higher is better; baseline H2 r2 listed first, excluded from ranking)')
    out.append('')
    hdr2 = ['rank', 'trial_id', 'gen', 'origin', 'status', 'T', 'tau', 'ent_floor', 'ent_ceil', 'ent_lb', 'lb_lb', 'cell_lb', 'addr_key', 'addr_val', 'variant', 'lr', 'steps', 'batch', 'seed',
            'psnr', 'ssim', 'permute_psnr', 'sparse_psnr', 'sparse_id', 'random_psnr', 'fixed_psnr', 'no_exec_psnr', 'ent_q', 'ent_r', 'ent_e', 'cell_nonmaj_e', 'ret_top1', 'elapsed_s', 'rss_mb']
    table2 = []
    for r in base:
        if r['family'] == 'image':
            table2.append(['base', r['trial_id'], r['generation'], r['origin'], r['status'], r.get('refiner_steps', ''), r.get('refiner_tau', ''),
                           '', '', '', '', '', '', '', r.get('compression', ''), '', '', '', '', r['psnr'], r['ssim'],
                           r['permute_memory_psnr'], r['sparse_psnr'], r['sparse_identical_count'], r['random_routing_psnr'],
                           r['fixed_routing_psnr'], r['no_exec_psnr'], r['ent_q'], r['ent_r'], r['ent_e'],
                           r['cell_nonmajority_e'], r['ret_top1'], r['elapsed_s'], r['rss_peak_mb']])
    for i, r in enumerate(img, 1):
        table2.append([i, r['trial_id'], r['generation'], r['origin'], r['status'], r['refiner_steps'], r['refiner_tau'],
                       r.get('route_ent_floor', ''), r.get('route_ent_ceil', ''), r['entropy_lambda'], r['balance_lambda'],
                       r.get('route_cell_lambda', ''), r.get('mem_addr_key_scale', ''), r.get('mem_addr_val_scale', ''),
                       r['variant'], r['lr'], r['steps'], r['batch_size'], r['seed'],
                       r['psnr'], r['ssim'], r['permute_memory_psnr'], r['sparse_psnr'], r['sparse_identical_count'],
                       r['random_routing_psnr'], r['fixed_routing_psnr'], r['no_exec_psnr'], r['ent_q'], r['ent_r'], r['ent_e'],
                       r['cell_nonmajority_e'], r['ret_top1'], r['elapsed_s'], r['rss_peak_mb']])
    out.append(md_table(hdr2, table2) if table2 else '(no image trials yet)')
    out.append('')

    # coverage
    out.append('## Trial-space coverage (observed values across all rows; baseline excluded)')
    out.append('')
    cov_keys = [('llm', ['refiner_steps', 'refiner_nodes', 'refiner_routing', 'refiner_top_k', 'noise', 'refiner_tau', 'entropy_lambda',
                         'balance_lambda', 'alpha_init', 'retrieval_k', 'retrieval_chars', 'identity_oversample', 'data_mix',
                         'model_size', 'lr', 'weight_decay', 'dropout', 'batch_size', 'steps', 'seed']),
                ('image', ['refiner_steps', 'refiner_tau', 'route_ent_floor', 'route_ent_ceil', 'entropy_lambda', 'balance_lambda',
                           'route_cell_lambda', 'mem_addr_key_scale', 'mem_addr_val_scale', 'variant', 'lr', 'steps', 'batch_size', 'seed'])]
    cov_rows = []
    for fam, keys in cov_keys:
        fam_rows = [r for r in rows if r['family'] == fam and r['origin'] != 'baseline']
        for k in keys:
            vals = []
            for r in fam_rows:
                v = r.get(k, '')
                if v != '' and v not in vals:
                    vals.append(v)
            cov_rows.append([fam, k, len(fams := [r for r in fam_rows if r.get(k, '') != '']) if False else len(fam_rows), ', '.join(vals[:25])])
    out.append(md_table(['family', 'knob', 'n_rows', 'observed values'], cov_rows))
    out.append('')
    if failed:
        out.append('## Non-completed rows')
        out.append('')
        out.append(md_table(['trial_id', 'family', 'status', 'exit_code', 'notes', 'log_path'],
                            [[r['trial_id'], r['family'], r['status'], r['exit_code'], r['notes'], r['log_path']] for r in failed]))
        out.append('')
    (TRIALS / 'trials_report.md').write_text('\n'.join(out), encoding='utf-8')

    # per-family CSVs + best summary
    def dump(name, rs):
        if not rs:
            return
        with open(TRIALS / name, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0].keys()))
            w.writeheader(); w.writerows(rs)
    dump('leaderboard_llm.csv', llm)
    dump('leaderboard_image.csv', img)
    summary = {'n_rows': len(rows), 'n_llm': len(llm), 'n_image': len(img),
               'best_llm': llm[0] if llm else None, 'best_image': img[0] if img else None,
               'baseline_image': base[0] if base else None,
               'status_counts': st}
    with open(TRIALS / 'best_configs_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'[summarize] wrote {TRIALS}/trials_report.md; LLM={len(llm)} image={len(img)} failed={len(failed)}')


if __name__ == '__main__':
    main()
