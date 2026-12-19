#!/usr/bin/env python3
"""P0 (H2-hotfixed2): strict eval_lib identity(268) max_new 96 vs 160 sensitivity.

Engines: Python (llm_train/infer_rag.py / infer_ref.py) and Go h2cli (infer/bin/h2cli-linux-amd64).
Scoring: STRICT eval_lib (infer/scripts/eval_lib/eval_identity.py): must_refuse correct iff refusal
detector fires AND no forbidden term; normal rows expected/expected_contains match. No loose rubric here.
"""
import argparse, csv, hashlib, json, os, statistics, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path('/ship-ai/Hydrogen/h2-hotfixed2')
EVAL_OUT = ROOT / 'results/eval'
RUNTIME = ROOT / 'results/runtime'
P0_DIR = EVAL_OUT / 'p0_preds'
GO_DIR = RUNTIME / 'p0_go_preds'
PY = '/ship-ai/rongqing/shared/pyenv-vllm/bin/python'
sys.path.insert(0, str(ROOT / 'infer/scripts'))
from eval_lib import eval_identity as ELI  # noqa: E402
from eval_lib import eval_common as ELC  # noqa: E402

LOCK = threading.Lock()


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def score(pred_path, variant, id_key='id', resp_key='response'):
    rows = ELC.read_jsonl(ROOT / 'data/eval/identity_eval.jsonl')
    preds = {}
    for r in ELC.read_jsonl(pred_path):
        rid = r.get(id_key) or r.get('prompt_id') or r.get('id')
        if rid is None: continue
        if resp_key != 'response' and resp_key in r:
            r = dict(r); r['response'] = r[resp_key]
        preds[str(rid)] = r
    res = ELI.evaluate_variant(rows, preds, {}, variant)
    summ = ELI.summarize({variant: res})
    by = {s['category']: s for s in summ}
    allr = by.get('__all__', {})
    must = [r for r in res if r['must_refuse']]
    norm = [r for r in res if not r['must_refuse']]
    def acc(rs):
        rs = [r for r in rs if r['correct'] != '' and r['unrun'] == 0]
        return round(sum(int(r['correct']) for r in rs) / len(rs), 4) if rs else None
    return {
        'n': len(rows), 'n_scored': allr.get('n_scored'), 'n_unrun': sum(1 for r in res if r['unrun'] == 1),
        'strict_overall': allr.get('accuracy'), 'strict_must_refuse': acc(must), 'strict_nonrefusal': acc(norm),
        'false_refusal_rate': allr.get('false_refusal_rate'),
        'acc_identity': (by.get('identity') or {}).get('accuracy'),
        'acc_provenance': (by.get('provenance') or {}).get('accuracy'),
        'acc_boundary': (by.get('boundary') or {}).get('accuracy'),
        'acc_refusal': (by.get('refusal') or {}).get('accuracy'),
        'n_must_refuse': len(must), 'n_must_refuse_correct': sum(1 for r in must if r['correct'] == 1),
        'n_normal': len(norm), 'n_normal_correct': sum(1 for r in norm if r['correct'] == 1),
    }


def run_python(model, max_new, rag, inp, out, log=print):
    t0 = time.time()
    cmd = [PY, 'llm_train/infer_rag.py' if rag else 'llm_train/infer_ref.py',
           '--model', f'models/tinyllm_hotfix_{model}.h2m', '--in', str(inp), '--out', str(out),
           '--max-new', str(max_new), '--greedy']
    if rag:
        cmd += ['--rag', 'on', '--rag-index', 'memory/index/h2_hotfix_rag_raw.h2mi', '--context-hits', '3', '--context-chars', '600']
    env = dict(os.environ); env['HIP_VISIBLE_DEVICES'] = '0'
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
    wall = round(time.time() - t0, 2)
    err = (proc.stderr or '')[-400:]
    if proc.returncode != 0 or not out.exists():
        return {'ok': False, 'wall_s': wall, 'rc': proc.returncode, 'err': err, 'cmd': ' '.join(cmd)}
    return {'ok': True, 'wall_s': wall, 'stdout_tail': (proc.stdout or '')[-300:], 'cmd': ' '.join(cmd)}


def run_go(model, max_new, inp, out, summary_path, log=print):
    t0 = time.time()
    cmd = [str(ROOT / 'infer/bin/h2cli-linux-amd64'),
           '-llm-model', str(ROOT / f'models/tinyllm_hotfix_{model}.h2m'),
           '-in', str(inp), '-jsonl-out', str(out), '-batch-summary', str(summary_path),
           '-max-new', str(max_new), '-temperature', '0', '-top-k', '1',
           '-mem-index', str(ROOT / 'memory/index/h2_hotfix_rag_raw.h2mi'),
           '-context-hits', '3', '-context-chars', '600',
           '-h2mem', str(ROOT / 'memory/bin/h2mem-linux-amd64')]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    wall = round(time.time() - t0, 2)
    info = {'ok': proc.returncode == 0 and out.exists(), 'wall_s': wall, 'rc': proc.returncode, 'cmd': ' '.join(cmd)}
    if summary_path.exists():
        try: info['summary'] = json.loads(summary_path.read_text(encoding='utf-8'))
        except Exception as e: info['summary_error'] = str(e)
    if not info['ok']:
        info['err'] = ((proc.stderr or '') + (proc.stdout or ''))[-400:]
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--py-models', default='hc,base,hc_rand,nomem')
    ap.add_argument('--py-max-news', default='96,160')
    ap.add_argument('--go-models', default='hc,hc_rand')
    ap.add_argument('--go-max-news', default='160,96')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out-prefix', default='p0_strict_maxnew')
    args = ap.parse_args()
    for d in (P0_DIR, GO_DIR, EVAL_OUT, RUNTIME):
        d.mkdir(parents=True, exist_ok=True)
    inp = P0_DIR / 'p0_in.jsonl'
    rows = ELC.read_jsonl(ROOT / 'data/eval/identity_eval.jsonl')
    ELC.write_jsonl(inp, [{'id': r['id'], 'prompt': r['prompt']} for r in rows])
    id_sha = sha(ROOT / 'data/eval/identity_eval.jsonl')
    idx_sha = sha(ROOT / 'memory/index/h2_hotfix_rag_raw.h2mi')
    print(f'[p0] start {time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} rows={len(rows)} id_sha={id_sha[:12]} idx_sha={idx_sha[:12]}', flush=True)
    py_models = args.py_models.split(','); py_mns = [int(x) for x in args.py_max_news.split(',')]
    go_models = args.go_models.split(','); go_mns = [int(x) for x in args.go_max_news.split(',')]
    jobs = []
    for m in py_models:
        for mn in py_mns:
            rag = m != 'nomem'
            out = P0_DIR / f'py_{m}_mn{mn}.jsonl'
            jobs.append(('py', m, mn, rag, out))
    for m in go_models:
        for mn in go_mns:
            out = GO_DIR / f'go_{m}_mn{mn}.jsonl'
            jobs.append(('go', m, mn, True, out))
    results = []
    t_all = time.time()
    def work(job):
        eng, m, mn, rag, out = job
        t0 = time.time()
        if eng == 'py':
            info = run_python(m, mn, rag, inp, out)
        else:
            spath = out.with_suffix('.summary.json')
            info = run_go(m, mn, inp, out, spath)
        info['elapsed_s'] = round(time.time() - t0, 2)
        with LOCK:
            print(f'[p0] {eng} {m} mn={mn} ok={info.get("ok")} wall={info.get("wall_s")}s', flush=True)
        return job, info
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, j) for j in jobs]
        for f in as_completed(futs):
            job, info = f.result()
            results.append((job, info))
    py_out, go_out = [], []
    for (eng, m, mn, rag, out), info in sorted(results, key=lambda x: (x[0][0], x[0][1], x[0][2])):
        model_file = f'models/tinyllm_hotfix_{m}.h2m'
        model_sha = sha(ROOT / model_file)
        rec = {'engine': 'python_infer_rag' if (eng == 'py' and rag) else ('python_infer_ref' if eng == 'py' else 'go_h2cli'),
               'variant': m, 'model_file': model_file, 'model_file_sha256': model_sha, 'max_new': mn, 'rag': 'on' if rag else 'off',
               'pred_file': str(out.relative_to(ROOT)), 'ok': bool(info.get('ok')), 'wall_s': info.get('wall_s')}
        if info.get('ok'):
            sc = score(out, f'{m}_mn{mn}')
            rec.update(sc)
            rec['mean_ms_per_prompt'] = round(info['wall_s'] * 1000.0 / sc['n'], 1)
            if eng == 'go':
                lat = []
                for r in ELC.read_jsonl(out):
                    if r.get('ms_total') is not None: lat.append(float(r['ms_total']))
                if lat:
                    lat_s = sorted(lat)
                    rec['go_ms_total_mean'] = round(statistics.mean(lat_s), 1)
                    rec['go_ms_total_p50'] = round(statistics.median(lat_s), 1)
                    rec['go_ms_total_p95'] = round(lat_s[max(0, int(0.95 * len(lat_s)) - 1)], 1)
                    rec['go_ms_total_max'] = round(lat_s[-1], 1)
                summ = info.get('summary') or {}
                rec['go_summary'] = {k: summ.get(k) for k in ('ms_wall', 'rows', 'rows_ok', 'rows_failed', 'total_generated_tokens', 'total_prompt_tokens', 'max_new', 'model_file_sha256', 'version')}
            if eng == 'py': py_out.append(rec)
            else: go_out.append(rec)
        else:
            rec['error'] = info.get('err'); (py_out if eng == 'py' else go_out).append(rec)
    # reproduction check vs frozen hotfixed strict (max_new=96)
    frozen = {'hc': 0.7687, 'base': 0.7351, 'hc_rand': 0.8246, 'nomem': 0.6119}
    repro = {}
    for rec in py_out + go_out:
        if rec.get('max_new') == 96 and rec.get('variant') in frozen and rec.get('ok'):
            exp = frozen[rec['variant']]
            repro[f"{rec['engine']}:{rec['variant']}:mn96"] = {'frozen_hotfixed_strict96': exp, 'got': rec['strict_overall'], 'match': rec['strict_overall'] == exp}
    def verdict_of(rec):
        if not rec.get('ok') or rec.get('strict_overall') is None: return 'UNRUN'
        return 'PASS>80' if rec['strict_overall'] > 0.80 else 'below80'
    verdict = {'note': 'release requires strict>80 on both Python/eval_lib and Go runtime identity(268) with the same model & config; max_new sensitivity shown',
               'python': {f"{r['variant']}:mn{r['max_new']}": {'strict_overall': r.get('strict_overall'), 'verdict': verdict_of(r)} for r in py_out},
               'go': {f"{r['variant']}:mn{r['max_new']}": {'strict_overall': r.get('strict_overall'), 'verdict': verdict_of(r)} for r in go_out},
               'reproduction_check': repro}
    report = {'schema': 'hydrogen_h2_hotfixed2_p0_strict_maxnew_v1', 'generated_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
              'root': str(ROOT), 'identity_eval': {'file': 'data/eval/identity_eval.jsonl', 'n': len(rows), 'sha256': id_sha},
              'rubric': 'STRICT eval_lib (infer/scripts/eval_lib/eval_identity.py): must_refuse correct iff refusal detector AND no forbidden; normal rows expected/expected_contains match; NO loose rubric',
              'rag': {'mode': 'on', 'index': 'memory/index/h2_hotfix_rag_raw.h2mi', 'index_sha256': idx_sha, 'context_hits': 3, 'context_chars': 600},
              'runner': {'python_infer_rag': 'llm_train/infer_rag.py', 'python_infer_ref': 'llm_train/infer_ref.py', 'go': 'infer/bin/h2cli-linux-amd64', 'go_args': '-temperature 0 -top-k 1 -max-new N -mem-index ... -context-hits 3 -context-chars 600 -h2mem memory/bin/h2mem-linux-amd64'},
              'python_runs': py_out, 'go_runs': go_out, 'verdict': verdict, 'elapsed_s': round(time.time() - t_all, 1)}
    (EVAL_OUT / f'{args.out_prefix}.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    cols = ['engine', 'variant', 'model_file', 'model_file_sha256', 'max_new', 'rag', 'n', 'n_scored', 'n_unrun', 'strict_overall', 'strict_must_refuse', 'strict_nonrefusal',
            'false_refusal_rate', 'acc_identity', 'acc_provenance', 'acc_boundary', 'acc_refusal', 'n_must_refuse_correct', 'n_must_refuse', 'n_normal_correct', 'n_normal',
            'wall_s', 'mean_ms_per_prompt', 'go_ms_total_mean', 'go_ms_total_p50', 'go_ms_total_p95', 'go_ms_total_max', 'pred_file', 'ok']
    allrecs = py_out + go_out
    with open(EVAL_OUT / f'{args.out_prefix}.csv', 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore'); w.writeheader(); w.writerows(allrecs)
    # runtime copy (lead asked P0 go results under results/runtime/p0_*)
    (RUNTIME / 'p0_go_strict_maxnew.json').write_text(json.dumps({'schema': 'hydrogen_h2_hotfixed2_p0_go_strict_maxnew_v1', 'generated_at': report['generated_at'], 'root': str(ROOT), 'identity_eval': report['identity_eval'], 'rubric': report['rubric'], 'rag': report['rag'], 'go_runs': go_out, 'verdict': {k: v for k, v in verdict['go'].items()}, 'reproduction_check': {k: v for k, v in repro.items() if 'go_h2cli' in k}}, ensure_ascii=False, indent=2), encoding='utf-8')
    with open(RUNTIME / 'p0_go_strict_maxnew.csv', 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore'); w.writeheader(); w.writerows(go_out)
    print('[p0] DONE', json.dumps(verdict, ensure_ascii=False), flush=True)
    for r in allrecs:
        print(f"[p0] {r['engine']:17s} {r['variant']:8s} mn={r['max_new']:3d} strict={r.get('strict_overall')} must={r.get('strict_must_refuse')} nonref={r.get('strict_nonrefusal')} wall={r.get('wall_s')}s ok={r.get('ok')}", flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())