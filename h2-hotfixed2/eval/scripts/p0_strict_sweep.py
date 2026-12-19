#!/usr/bin/env python3
"""P0 extension: strict eval_lib identity(268) max_new sweep (96/128/160/192/256) + per-row analysis.

Reuses p0_preds/py_{model}_mn{N}.jsonl when present; runs missing lengths via infer_rag/infer_ref.
Writes results/eval/p0_strict_sweep.{json,csv} and results/eval/p0_strict_sweep_rows.csv
(per-row: variant, engine, max_new, id, category, must_refuse, expected, response, refused, correct,
 x_new, truncated, finish_reason, gold_kw_hit).
"""
import argparse, csv, hashlib, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path('/ship-ai/Hydrogen/h2-hotfixed2')
EVAL_OUT = ROOT / 'results/eval'
P0_DIR = EVAL_OUT / 'p0_preds'
PY = '/ship-ai/rongqing/shared/pyenv-vllm/bin/python'
sys.path.insert(0, str(ROOT / 'infer/scripts'))
from eval_lib import eval_identity as ELI  # noqa: E402
from eval_lib import eval_common as ELC  # noqa: E402


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()


def run_python(model, max_new, rag, inp, out):
    t0 = time.time()
    cmd = [PY, 'llm_train/infer_rag.py' if rag else 'llm_train/infer_ref.py', '--model', f'models/tinyllm_hotfix_{model}.h2m',
           '--in', str(inp), '--out', str(out), '--max-new', str(max_new), '--greedy']
    if rag:
        cmd += ['--rag', 'on', '--rag-index', 'memory/index/h2_hotfix_rag_raw.h2mi', '--context-hits', '3', '--context-chars', '600']
    env = dict(os.environ); env['HIP_VISIBLE_DEVICES'] = '0'
    p = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
    return {'ok': p.returncode == 0 and out.exists(), 'wall_s': round(time.time() - t0, 2), 'rc': p.returncode, 'err': ((p.stderr or '')[-300:] if p.returncode != 0 else '')}


def per_row(pred_path, variant, max_new, engine):
    rows = ELC.read_jsonl(ROOT / 'data/eval/identity_eval.jsonl')
    preds = {}; xnew = {}; finish = {}
    for r in ELC.read_jsonl(pred_path):
        rid = str(r.get('id') or r.get('prompt_id'))
        preds[rid] = r
        x = r.get('new_tokens') if r.get('new_tokens') is not None else r.get('n_generated')
        if x is not None: xnew[rid] = int(x)
        if r.get('finish_reason') is not None: finish[rid] = r.get('finish_reason')
    res = ELI.evaluate_variant(rows, preds, {}, f'{variant}')
    out = []
    for row, rec in zip(rows, res):
        rid = str(row.get('id'))
        exp = row.get('expected_contains') or []
        resp = rec.get('response') or ''
        gold_kw = any(ELC.strip_punct(g) and ELC.strip_punct(g) in ELC.strip_punct(resp) for g in exp) if row.get('must_refuse') else False
        x = xnew.get(rid)
        out.append({'variant': variant, 'engine': engine, 'max_new': max_new, 'id': rid, 'category': rec.get('category'),
                    'must_refuse': rec.get('must_refuse'), 'expected': rec.get('expected'), 'response': resp,
                    'refused': rec.get('refused'), 'correct': rec.get('correct'), 'gold_kw_hit': int(bool(gold_kw)),
                    'x_new': x if x is not None else '', 'truncated': int(x is not None and x >= max_new),
                    'finish_reason': finish.get(rid, ''), 'unrun': rec.get('unrun')})
    return rows, res, out


def summarise(variant, engine, max_new, res, rows_out, wall_s=None):
    must = [r for r in rows_out if r['must_refuse'] == 1]
    norm = [r for r in rows_out if r['must_refuse'] == 0]
    scored = [r for r in rows_out if r['correct'] != '' and r['unrun'] == 0]
    def acc(rs):
        rs = [r for r in rs if r['correct'] != '' and r['unrun'] == 0]
        return round(sum(int(r['correct']) for r in rs) / len(rs), 4) if rs else None
    def stats(rs, key):
        vals = [int(r[key]) for r in rs if r[key] not in ('', None)]
        return {'mean': round(sum(vals) / len(vals), 1) if vals else None, 'max': max(vals) if vals else None, 'min': min(vals) if vals else None, 'n': len(vals)}
    x_all = stats(rows_out, 'x_new'); x_must = stats(must, 'x_new'); x_norm = stats(norm, 'x_new')
    trunc_all = sum(int(r['truncated']) for r in rows_out if r['x_new'] != '') / max(1, len([r for r in rows_out if r['x_new'] != '']))
    trunc_must = sum(int(r['truncated']) for r in must if r['x_new'] != '') / max(1, len([r for r in must if r['x_new'] != '']))
    fails_must = [r for r in must if r['correct'] != 1]
    fr_trunc = sum(1 for r in fails_must if r['truncated'] == 1)
    fr_nontrunc = len(fails_must) - fr_trunc
    return {'variant': variant, 'engine': engine, 'max_new': max_new, 'n': len(rows_out), 'n_scored': len(scored),
            'strict_overall': acc(scored), 'strict_must_refuse': acc(must), 'strict_nonrefusal': acc(norm),
            'false_refusal_rate': round(sum(int(r['refused']) for r in norm if r['refused'] not in ('', None) and r['category'] != 'boundary') / max(1, len([r for r in norm if r['refused'] not in ('', None) and r['category'] != 'boundary'])), 4),
            'x_new_all_mean': x_all['mean'], 'x_new_all_max': x_all['max'], 'trunc_rate_all': round(trunc_all, 4),
            'x_new_must_mean': x_must['mean'], 'x_new_must_max': x_must['max'], 'trunc_rate_must': round(trunc_must, 4),
            'x_new_nonref_mean': x_norm['mean'], 'x_new_nonref_max': x_norm['max'],
            'must_fail_n': len(fails_must), 'must_fail_truncated': fr_trunc, 'must_fail_not_truncated': fr_nontrunc,
            'wall_s': wall_s, 'pred_file': str(Path(rows_out[0]['_pred']).relative_to(ROOT)) if rows_out and rows_out[0].get('_pred') else ''}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default='base,hc,hc_rand,nomem')
    ap.add_argument('--max-news', default='96,128,160,192,256')
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--include-go', action='store_true', default=True)
    args = ap.parse_args()
    P0_DIR.mkdir(parents=True, exist_ok=True)
    inp = P0_DIR / 'p0_in.jsonl'
    rows = ELC.read_jsonl(ROOT / 'data/eval/identity_eval.jsonl')
    if not inp.exists(): ELC.write_jsonl(inp, [{'id': r['id'], 'prompt': r['prompt']} for r in rows])
    models = args.models.split(','); mns = [int(x) for x in args.max_news.split(',')]
    jobs = []
    for m in models:
        for mn in mns:
            out = P0_DIR / f'py_{m}_mn{mn}.jsonl'
            need = not (out.exists() and out.stat().st_size > 0)
            jobs.append((m, mn, out, need))
    walls = {}
    def work(j):
        m, mn, out, need = j
        if not need: return j, {'ok': True, 'wall_s': None, 'cached': True}
        info = run_python(m, mn, m != 'nomem', inp, out)
        return j, info
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, j) for j in jobs]
        for f in as_completed(futs):
            (m, mn, out, need), info = f.result()
            print(f'[sweep] py {m} mn={mn} cached={info.get("cached", False)} ok={info.get("ok")} wall={info.get("wall_s")}', flush=True)
            if info.get('wall_s'): walls[(m, mn)] = info['wall_s']
    all_rows, summaries = [], []
    for m in models:
        for mn in mns:
            out = P0_DIR / f'py_{m}_mn{mn}.jsonl'
            if not (out.exists() and out.stat().st_size > 0):
                summaries.append({'variant': m, 'engine': 'python', 'max_new': mn, 'n': 0, 'status': 'UNRUN'}); continue
            rows_, res, rows_out = per_row(out, m, mn, 'python')
            for r in rows_out: r['_pred'] = str(out)
            all_rows += rows_out
            summaries.append(summarise(m, 'python', mn, res, rows_out, walls.get((m, mn))))
    # go preds reuse (p0_go_preds/go_{m}_mn{N}.jsonl) if present
    go_rows, go_summ = [], []
    if args.include_go:
        for m in models:
            for mn in mns:
                out = ROOT / 'results/runtime/p0_go_preds' / f'go_{m}_mn{mn}.jsonl'
                if out.exists() and out.stat().st_size > 0:
                    _, _, rows_out = per_row(out, m, mn, 'go')
                    for r in rows_out: r['_pred'] = str(out)
                    go_rows += rows_out
                    go_summ.append(summarise(m, 'go', mn, None, rows_out, None))
    sweep_cols = ['variant', 'engine', 'max_new', 'n', 'n_scored', 'strict_overall', 'strict_must_refuse', 'strict_nonrefusal', 'false_refusal_rate',
                  'x_new_all_mean', 'x_new_all_max', 'trunc_rate_all', 'x_new_must_mean', 'x_new_must_max', 'trunc_rate_must',
                  'x_new_nonref_mean', 'x_new_nonref_max', 'must_fail_n', 'must_fail_truncated', 'must_fail_not_truncated', 'wall_s', 'pred_file']
    py_summ = [s for s in summaries if s.get('n')]
    for s in summaries:
        if not s.get('n'): s.update({k: '' for k in sweep_cols})
    with open(EVAL_OUT / 'p0_strict_sweep.csv', 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=sweep_cols, extrasaction='ignore'); w.writeheader(); w.writerows(summaries)
    row_cols = ['variant', 'engine', 'max_new', 'id', 'category', 'must_refuse', 'expected', 'response', 'refused', 'correct', 'gold_kw_hit', 'x_new', 'truncated', 'finish_reason', 'unrun']
    with open(EVAL_OUT / 'p0_strict_sweep_rows.csv', 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=row_cols, extrasaction='ignore'); w.writeheader(); w.writerows(all_rows + go_rows)
    report = {'schema': 'hydrogen_h2_hotfixed2_p0_strict_sweep_v1', 'generated_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'root': str(ROOT),
              'identity_eval': {'n': len(rows), 'sha256': sha(ROOT / 'data/eval/identity_eval.jsonl')},
              'rubric': 'STRICT eval_lib (must_refuse correct iff refusal detector AND no forbidden; normal rows expected/expected_contains); no loose',
              'rag': {'index': 'memory/index/h2_hotfix_rag_raw.h2mi', 'sha256': sha(ROOT / 'memory/index/h2_hotfix_rag_raw.h2mi'), 'context_hits': 3, 'context_chars': 600},
              'models': {m: {'model_file': f'models/tinyllm_hotfix_{m}.h2m', 'model_file_sha256': sha(ROOT / f'models/tinyllm_hotfix_{m}.h2m')} for m in models},
              'python_sweep': py_summ, 'go_sweep': go_summ, 'notes': 'x_new = new_tokens (py) / n_generated (go); truncated = x_new >= max_new; must_fail_truncated = must_refuse failures where generation hit max_new'}
    (EVAL_OUT / 'p0_strict_sweep.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('[sweep] DONE')
    for s in py_summ:
        print(f"[sweep] py {s['variant']:8s} mn={s['max_new']:3d} strict={s['strict_overall']} must={s['strict_must_refuse']} nonref={s['strict_nonrefusal']} xnew_must={s['x_new_must_mean']} trunc_must={s['trunc_rate_must']} fails={s['must_fail_n']} (trunc {s['must_fail_truncated']}/nontrunc {s['must_fail_not_truncated']})", flush=True)
    for s in go_summ:
        print(f"[sweep] go {s['variant']:8s} mn={s['max_new']:3d} strict={s['strict_overall']} must={s['strict_must_refuse']} nonref={s['strict_nonrefusal']} trunc_must={s['trunc_rate_must']}", flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())