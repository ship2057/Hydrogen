#!/usr/bin/env python3
"""H2 code evaluation: IR -> short Python function / completion / patch.

Task rows (data/code_eval_tasks.jsonl): {id, kind: function|completion|patch, entrypoint, signature, prompt,
  tests: [{args:[...], expected: ...}], test_code, reference_solution, teacher_response, split, ...}

Per candidate response:
  * code extraction: fenced ```python``` blocks (joined); else raw text; if raw fails to compile,
    fallback to the block starting at the first top-level def/import (recorded as extraction_method)
  * compile_ok: python -m py_compile in an isolated temp dir
  * unit tests: each test = call entrypoint(*args, **kwargs) and compare to expected
    (numbers compared with 1e-6 tolerance; lists/dicts/strings structurally); OR `test_code`
    executed as a script with the candidate prepended (exit code 0 = pass).
  * executed in isolated subprocess with CPU/memory rlimits and timeout; no network use by tasks.

Metrics: compile rate, unit-test pass rate (all tests pass / tasks with runnable tests),
mean tests passed, by-kind breakdown; hypercube break check (tiny_llm_no_exec must drop vs
tiny_llm_hypercube); teacher_qwen4 reference and reference_solution oracle (test validation).
"""
import argparse, json, os, re, resource, subprocess, sys, tempfile, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C

TASK_CANDIDATES = [
    'data/code_eval_tasks.jsonl', 'data/eval/code_eval_tasks.jsonl', 'data/eval/code_eval.jsonl',
    'data/code_eval.jsonl', 'data/code_eval_tasks_test.jsonl',
]
COMPILE_TIMEOUT = 25
RUN_TIMEOUT = 20


def find_tasks(explicit=None):
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = C.H2_ROOT / p
        return p if p.exists() else None
    for cand in TASK_CANDIDATES:
        p = C.H2_ROOT / cand
        if p.exists() and p.stat().st_size > 0:
            return p
    return None


def _limit_resources():
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (8, 9))
    except Exception:  # noqa: BLE001
        pass
    try:
        resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    except Exception:  # noqa: BLE001
        pass
    try:
        os.setsid()
    except Exception:  # noqa: BLE001
        pass


def extract_code(response, entrypoint=None):
    """Return (code, method). Prefers fenced python blocks; falls back to raw/def-block."""
    s = (response or '').strip()
    if not s:
        return '', 'empty'
    fences = re.findall(r'```(?:python|py)?\s*(.*?)```', s, flags=re.S | re.I)
    blocks = [f.strip('\n') for f in fences if f.strip()]
    if blocks:
        return '\n\n'.join(blocks) + '\n', 'fenced'
    return s + '\n', 'raw'


def _salvage_code(response, entrypoint=None):
    """Fallback when raw text does not compile: take from first top-level def/import line."""
    s = (response or '').strip()
    if entrypoint:
        m = re.search(r'(?m)^((?:async )?def\s+' + re.escape(entrypoint) + r'\b.*)', s)
        if m:
            return s[m.start():] + '\n', 'def_block'
    m = re.search(r'(?m)^((?:async )?def\s+\w+\b|class\s+\w+\b|import\s+\w+|from\s+\w+\s+import\b)', s)
    if m:
        return s[m.start():] + '\n', 'code_from_text'
    return None, None


TOP_DEF_RE = re.compile(r'(?m)^(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(')


def exec_rename_repair(code, row, entrypoint):
    """Execution-layer code repair (diagnostic, separate from raw model output):
    (a) rename_def: if code defines exactly one top-level function under a different name, rename it to entrypoint;
    (b) wrap_body: if code has no top-level def (body-only response), prepend the prompt signature and indent body.
    Returns (repaired_code, method, detail) or (None, '', reason)."""
    code = code or ''
    if not entrypoint:
        return None, '', 'no entrypoint'
    defs = TOP_DEF_RE.findall(code)
    uniq = []
    for d in defs:
        if d not in uniq:
            uniq.append(d)
    has_ep = bool(re.search(r'(?m)^(?:async\s+)?def\s+' + re.escape(entrypoint) + r'\s*\(', code))
    if (not has_ep) and len(uniq) == 1 and uniq[0] != entrypoint:
        nm = uniq[0]
        rep = re.sub(r'(?<![A-Za-z0-9_])' + re.escape(nm) + r'(?![A-Za-z0-9_])', entrypoint, code)
        return rep, 'rename_def', nm + '->' + entrypoint
    if len(uniq) == 0:
        sig = (row.get('signature') or '').strip()
        m = re.search(r'def\s+([A-Za-z_]\w*)\s*\(', sig)
        if m and m.group(1) == entrypoint:
            body = code.strip('\n')
            if body:
                body_lines = ['    ' + ln if ln.strip() else '' for ln in body.splitlines()]
                rep = sig + '\n' + '\n'.join(body_lines) + '\n'
                return rep, 'wrap_body', 'wrapped body-only response with prompt signature'
    return None, '', 'no single wrong-name def / not body-only'


def _num_eq(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) == bool(b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1e-6
    return None


def _compare(out, exp):
    if isinstance(out, bool) or isinstance(exp, bool):
        return bool(out) == bool(exp)
    if isinstance(out, (int, float)) and isinstance(exp, (int, float)):
        return abs(float(out) - float(exp)) <= 1e-6
    if isinstance(out, (list, tuple)) and isinstance(exp, (list, tuple)):
        return len(out) == len(exp) and all(_compare(x, y) for x, y in zip(out, exp))
    if isinstance(out, dict) and isinstance(exp, dict):
        return set(out.keys()) == set(exp.keys()) and all(_compare(out[k], exp[k]) for k in out)
    if isinstance(out, float) and isinstance(exp, int):
        return abs(out - exp) <= 1e-6
    if isinstance(out, int) and isinstance(exp, float):
        return abs(out - exp) <= 1e-6
    return out == exp


RUNNER_TESTS = r'''
import json, sys, importlib.util, traceback
sys.path.insert(0, '.')
def main():
    entry = sys.argv[1] if len(sys.argv) > 1 else ''
    tests = json.load(open('tests.json', encoding='utf-8'))
    try:
        spec = importlib.util.spec_from_file_location('sol', 'sol.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except Exception as e:
        print(json.dumps({'import_error': f'{type(e).__name__}: {e}', 'results': []}))
        return
    fn = getattr(mod, entry, None) if entry else None
    results = []
    for t in tests:
        rec = {'ok': False, 'error': '', 'got': None, 'expected': t.get('expected', t.get('output', t.get('result')))}
        args = t.get('args', t.get('input', []))
        kwargs = t.get('kwargs') or {}
        if isinstance(args, dict) and not kwargs:
            kwargs = args; args = []
        try:
            if fn is None:
                raise AttributeError(f'entrypoint not found: {entry!r}')
            out = fn(*args, **kwargs)
            exp = rec['expected']
            def cmp(a, b):
                if isinstance(a, bool) or isinstance(b, bool): return bool(a) == bool(b)
                if isinstance(a, (int, float)) and isinstance(b, (int, float)): return abs(float(a) - float(b)) <= 1e-6
                if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)): return len(a) == len(b) and all(cmp(x, y) for x, y in zip(a, b))
                if isinstance(a, dict) and isinstance(b, dict): return set(a.keys()) == set(b.keys()) and all(cmp(a[k], b[k]) for k in a)
                return a == b
            rec['ok'] = bool(cmp(out, exp))
            try:
                rec['got'] = repr(out)[:200]
            except Exception:
                rec['got'] = '<unrepr>'
        except Exception as e:
            rec['error'] = f'{type(e).__name__}: {e}'[:200]
        results.append(rec)
    print(json.dumps({'import_error': '', 'results': results}))
main()
'''

TEST_CODE_WRAPPER = r'''
import sys, traceback
try:
    exec(compile(open('candidate.py', encoding='utf-8').read(), 'candidate.py', 'exec'), globals())
    exec(compile(open('test_code.py', encoding='utf-8').read(), 'test_code.py', 'exec'), globals())
    print('__H2_TEST_CODE_DONE__')
except SystemExit as e:
    if e.code in (0, None):
        print('__H2_TEST_CODE_DONE__')
    else:
        raise
'''


def run_candidate(code, row, work_root, entrypoint=None, timeout_run=RUN_TIMEOUT):
    """Compile + run tests for one candidate code string. Returns dict."""
    out = {'compile_ok': 0, 'compile_error': '', 'tests_total': 0, 'tests_passed': 0, 'unit_pass': '',
           'task_pass': '', 'import_error': '', 'test_mode': 'none', 'first_error': ''}
    if not code or not code.strip():
        out['compile_error'] = 'empty code'; return out
    tmp = Path(tempfile.mkdtemp(prefix='h2code_', dir=str(work_root)))
    try:
        sol = tmp / 'sol.py'
        sol.write_text(code, encoding='utf-8')
        try:
            r = subprocess.run([sys.executable, '-m', 'py_compile', str(sol)], cwd=str(tmp),
                               capture_output=True, text=True, timeout=COMPILE_TIMEOUT)
            out['compile_ok'] = int(r.returncode == 0)
            if r.returncode != 0:
                out['compile_error'] = (r.stderr or r.stdout or '')[-400:]
                return out
        except subprocess.TimeoutExpired:
            out['compile_error'] = 'compile timeout'; return out
        tests = row.get('tests')
        test_code = row.get('test_code') or row.get('tests_code') or row.get('unit_test_code')
        # prefer explicit tests list; else test_code
        if isinstance(tests, list) and len(tests) > 0:
            out['test_mode'] = 'tests'
            out['tests_total'] = len(tests)
            (tmp / 'tests.json').write_text(json.dumps(tests, ensure_ascii=False), encoding='utf-8')
            (tmp / 'runner.py').write_text(RUNNER_TESTS, encoding='utf-8')
            ep = entrypoint or row.get('entrypoint') or row.get('entry_point') or row.get('function') or ''
            try:
                r = subprocess.run([sys.executable, 'runner.py', str(ep)], cwd=str(tmp), capture_output=True,
                                   text=True, timeout=timeout_run, preexec_fn=_limit_resources)
                lines = [ln for ln in (r.stdout or '').strip().splitlines() if ln.strip().startswith('{')]
                if lines:
                    res = json.loads(lines[-1])
                    out['import_error'] = res.get('import_error', '')
                    rs = res.get('results', [])
                    out['tests_passed'] = sum(1 for x in rs if x.get('ok'))
                    errs = [x.get('error') for x in rs if x.get('error')]
                    if errs:
                        out['first_error'] = errs[0][:200]
                    if out['import_error']:
                        out['first_error'] = out['import_error'][:200]
                else:
                    out['first_error'] = ((r.stderr or r.stdout or '')[-300:])
                out['unit_pass'] = int(out['tests_passed'] == out['tests_total'] and out['tests_total'] > 0)
                out['task_pass'] = out['unit_pass']
            except subprocess.TimeoutExpired:
                out['first_error'] = 'tests timeout'
                out['unit_pass'] = 0; out['task_pass'] = 0
        elif isinstance(test_code, str) and test_code.strip():
            out['test_mode'] = 'test_code'
            out['tests_total'] = 1
            (tmp / 'candidate.py').write_text(code, encoding='utf-8')
            (tmp / 'test_code.py').write_text(test_code, encoding='utf-8')
            (tmp / 'wrapper.py').write_text(TEST_CODE_WRAPPER, encoding='utf-8')
            try:
                r = subprocess.run([sys.executable, 'wrapper.py'], cwd=str(tmp), capture_output=True, text=True,
                                   timeout=timeout_run, preexec_fn=_limit_resources)
                ok = (r.returncode == 0) and ('__H2_TEST_CODE_DONE__' in (r.stdout or ''))
                out['tests_passed'] = 1 if ok else 0
                out['unit_pass'] = int(ok); out['task_pass'] = int(ok)
                if not ok:
                    out['first_error'] = ((r.stderr or r.stdout or '')[-300:])
            except subprocess.TimeoutExpired:
                out['first_error'] = 'test_code timeout'
                out['unit_pass'] = 0; out['task_pass'] = 0
        else:
            out['test_mode'] = 'none'
            out['unit_pass'] = ''; out['task_pass'] = ''
        return out
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


def evaluate_variant(rows, preds_by_id, variant, work_root, gold_from_row=False):
    import os as _os
    from concurrent.futures import ThreadPoolExecutor
    workers = max(1, int(_os.environ.get('EVAL_CODE_WORKERS', '8')))
    def _one(row):
        rid = str(row.get('id'))
        entrypoint = row.get('entrypoint') or row.get('entry_point') or row.get('function') or ''
        if gold_from_row:
            code = row.get('reference_solution') or ''
            extract_method = 'reference_solution'
            response = code
            pred_row = None
        else:
            pred_row = preds_by_id.get(rid)
            if pred_row is None:
                return {'variant': variant, 'id': rid, 'kind': row.get('kind', ''), 'code_set': row.get('code_set', ''), 'prompt': C.prompt_of(row),
                        'response': '', 'extraction_method': '', 'code_chars': 0, 'compile_ok': '', 'compile_error': '',
                        'test_mode': '', 'tests_total': '', 'tests_passed': '', 'unit_pass': '', 'task_pass': '',
                        'first_error': '', 'unrun': 1, 'error': 'no prediction for id'}
            response = C.response_of(pred_row)
            code, extract_method = extract_code(response, entrypoint)
        res = run_candidate(code, row, work_root, entrypoint=entrypoint)
        if (not res['compile_ok']) and (not gold_from_row) and extract_method in ('raw', 'fenced'):
            salv, smethod = _salvage_code(response, entrypoint)
            if salv:
                res2 = run_candidate(salv, row, work_root, entrypoint=entrypoint)
                if res2['compile_ok']:
                    res = res2; code = salv; extract_method = smethod
        rec = {'variant': variant, 'id': rid, 'kind': row.get('kind', ''), 'code_set': row.get('code_set', ''), 'prompt': C.prompt_of(row)[:500],
               'response': response[:2000], 'extraction_method': extract_method, 'code_chars': len(code or ''),
               'unrun': 0, 'error': ''}
        rec.update(res)
        exec_info = {'exec_rename_applied': 0, 'exec_rename_method': '', 'exec_rename_detail': '', 'exec_rename_compile_ok': '',
                     'exec_rename_task_pass': '', 'exec_rename_tests_passed': '', 'exec_rename_tests_total': '', 'exec_rename_first_error': ''}
        if (not gold_from_row) and (res.get('compile_ok') != 1 or res.get('task_pass') != 1):
            rep, method, detail = exec_rename_repair(code, row, entrypoint)
            if rep is not None:
                res_e = run_candidate(rep, row, work_root, entrypoint=entrypoint)
                exec_info.update({'exec_rename_applied': 1, 'exec_rename_method': method, 'exec_rename_detail': detail,
                                  'exec_rename_compile_ok': res_e.get('compile_ok', ''), 'exec_rename_task_pass': res_e.get('task_pass', ''),
                                  'exec_rename_tests_passed': res_e.get('tests_passed', ''), 'exec_rename_tests_total': res_e.get('tests_total', ''),
                                  'exec_rename_first_error': res_e.get('first_error', '')})
        rec.update(exec_info)
        return rec
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(_one, rows))
    return [_one(r) for r in rows]

def summarize(rows_by_variant, order=('tiny_llm', 'tiny_llm_hypercube', 'tiny_llm_no_exec', 'teacher_qwen4')):
    summary = []
    base = {}
    for v, rows in rows_by_variant.items():
        scored = [r for r in rows if r.get('unrun') == 0 and r.get('compile_ok') not in ('', None)]
        compile_ok = [r for r in scored if int(r['compile_ok']) == 1]
        test_rows = [r for r in scored if r.get('test_mode') in ('tests', 'test_code') and r.get('task_pass') not in ('', None)]
        passed = [r for r in test_rows if int(r['task_pass']) == 1]
        compile_rate = C.r4(len(compile_ok) / len(scored)) if scored else None
        test_rate = C.r4(len(passed) / len(test_rows)) if test_rows else None
        mean_tp = C.r4(sum(int(r['tests_passed']) for r in test_rows) / len(test_rows)) if test_rows else None
        total_tests = sum(int(r['tests_total']) for r in test_rows) if test_rows else 0
        total_passed = sum(int(r['tests_passed']) for r in test_rows) if test_rows else 0
        exec_pass = [r for r in test_rows if int(r['task_pass']) == 1 or str(r.get('exec_rename_task_pass')) == '1']
        exec_rescued = [r for r in test_rows if int(r['task_pass']) != 1 and str(r.get('exec_rename_task_pass')) == '1']
        exec_compile_rescued = [r for r in scored if int(r['compile_ok']) == 0 and str(r.get('exec_rename_compile_ok')) == '1']
        row = {'variant': v, 'n': len(rows), 'n_scored': len(scored), 'n_unrun': sum(1 for r in rows if r.get('unrun') == 1),
               'n_compile_ok': len(compile_ok), 'compile_rate': compile_rate,
               'exec_rename_pass_rate': C.r4(len(exec_pass) / len(test_rows)) if test_rows else None,
               'exec_rename_rescued_n': len(exec_rescued), 'exec_rename_compile_rescued_n': len(exec_compile_rescued),
               'pass_all_rate': C.r4(len(passed) / len(scored)) if scored else None,
               'n_with_tests': len(test_rows), 'test_pass_rate': test_rate,
               'mean_tests_passed': mean_tp, 'tests_passed_total': total_passed, 'tests_total': total_tests,
               'unit_test_acc_micro': C.r4(total_passed / total_tests) if total_tests else None,
               'n_no_code': sum(1 for r in scored if int(r['compile_ok']) == 0),
               'status': 'ok' if scored else 'UNRUN', 'note': ''}
        base[v] = row
        summary.append(row)
    # same-budget deltas vs tiny_llm_hypercube
    hub = base.get('tiny_llm_hypercube', {})
    for row in summary:
        v = row['variant']
        for f in ('test_pass_rate', 'compile_rate'):
            if hub.get(f) is not None and row.get(f) is not None:
                row[f'delta_{f}_vs_hypercube'] = C.r4(row[f] - hub[f])
            else:
                row[f'delta_{f}_vs_hypercube'] = None
    ne_key = 'tiny_llm_hc_rand' if 'tiny_llm_hc_rand' in base else ('tiny_llm_no_exec' if 'tiny_llm_no_exec' in base else None)
    if ne_key and 'tiny_llm_hypercube' in base:
        h = base['tiny_llm_hypercube']; ne = base[ne_key]
        drop = None; dropc = None
        if h.get('test_pass_rate') is not None and ne.get('test_pass_rate') is not None:
            drop = C.r4(h['test_pass_rate'] - ne['test_pass_rate'])
        if h.get('compile_rate') is not None and ne.get('compile_rate') is not None:
            dropc = C.r4(h['compile_rate'] - ne['compile_rate'])
        # break-hypercube PASS = drop on either metric (test-pass can be at a 0% floor for tiny models)
        drops = int((drop is not None and drop > 0) or (dropc is not None and dropc > 0))
        for row in summary:
            if row['variant'] == ne_key:
                row['break_hypercube_test_drop'] = drop
                row['break_hypercube_compile_drop'] = dropc
                row['break_hypercube_drops'] = drops
    return summary


def by_kind(rows_by_variant):
    out = []
    for v, rows in rows_by_variant.items():
        kinds = sorted({str(r.get('kind', '')) for r in rows})
        for k in kinds:
            sub = [r for r in rows if str(r.get('kind', '')) == k and r.get('unrun') == 0 and r.get('compile_ok') not in ('', None)]
            if not sub:
                continue
            tr = [r for r in sub if r.get('test_mode') in ('tests', 'test_code') and r.get('task_pass') not in ('', None)]
            out.append({'variant': v, 'kind': k, 'n': len(sub),
                        'compile_rate': C.r4(sum(int(r['compile_ok']) for r in sub) / len(sub)),
                        'test_pass_rate': C.r4(sum(int(r['task_pass']) for r in tr) / len(tr)) if tr else None,
                        'n_with_tests': len(tr)})
    return out


def run(variants, preds_by_variant, rows, out_dir, log=print, extra_gold=True):
    C.ensure_dirs()
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    work_root = Path(tempfile.mkdtemp(prefix='h2_code_eval_', dir='/tmp'))
    rows_by_variant = {}
    for v in variants:
        t0 = time.time()
        rows_by_variant[v] = evaluate_variant(rows, preds_by_variant.get(v, {}), v, work_root)
        log(f'[code] {v}: {len(rows_by_variant[v])} rows in {time.time()-t0:.1f}s')
    if extra_gold:
        # oracle reference solution (validates tests) and teacher response (if embedded/preds)
        rows_by_variant['reference_solution'] = evaluate_variant(rows, {}, 'reference_solution', work_root, gold_from_row=True)
        if 'teacher_qwen4' not in rows_by_variant:
            teacher_preds = preds_by_variant.get('teacher_qwen4')
            if teacher_preds:
                rows_by_variant['teacher_qwen4'] = evaluate_variant(rows, teacher_preds, 'teacher_qwen4', work_root)
    cols = ['variant', 'id', 'kind', 'code_set', 'prompt', 'response', 'extraction_method', 'code_chars', 'compile_ok',
            'compile_error', 'test_mode', 'tests_total', 'tests_passed', 'unit_pass', 'task_pass', 'first_error',
            'unrun', 'error', 'exec_rename_applied', 'exec_rename_method', 'exec_rename_detail', 'exec_rename_compile_ok',
            'exec_rename_task_pass', 'exec_rename_tests_passed', 'exec_rename_tests_total', 'exec_rename_first_error']
    all_rows = [r for v in variants if v in rows_by_variant for r in rows_by_variant[v]]
    if extra_gold and 'reference_solution' in rows_by_variant:
        all_rows += rows_by_variant['reference_solution']
    if extra_gold and 'teacher_qwen4' in rows_by_variant and 'teacher_qwen4' not in variants:
        all_rows += rows_by_variant['teacher_qwen4']
    # de-duplicate by (variant, id) defensively
    seen = set(); dedup = []
    for r in all_rows:
        k = (r.get('variant'), r.get('id'))
        if k in seen:
            continue
        seen.add(k); dedup.append(r)
    all_rows = dedup
    C.write_csv(out_dir / 'code_rows.csv', cols, all_rows)
    summary = summarize(rows_by_variant)
    scols = ['variant', 'n', 'n_scored', 'n_unrun', 'n_compile_ok', 'compile_rate', 'n_with_tests', 'test_pass_rate',
             'mean_tests_passed', 'tests_passed_total', 'tests_total', 'unit_test_acc_micro', 'n_no_code', 'status', 'note',
             'exec_rename_pass_rate', 'exec_rename_rescued_n', 'exec_rename_compile_rescued_n', 'pass_all_rate',
             'delta_test_pass_rate_vs_hypercube', 'delta_compile_rate_vs_hypercube',
             'break_hypercube_test_drop', 'break_hypercube_drops', 'break_hypercube_compile_drop']
    C.write_csv(out_dir / 'code.csv', scols, summary)
    C.write_csv(out_dir / 'code_by_kind.csv', ['variant', 'kind', 'n', 'compile_rate', 'test_pass_rate', 'n_with_tests'], by_kind(rows_by_variant))
    for s in summary:
        log(f"[code] {s['variant']}: n={s['n']} compile={s['compile_rate']} test_pass={s['test_pass_rate']} tests={s['tests_passed_total']}/{s['tests_total']} status={s['status']}")
    import shutil
    shutil.rmtree(work_root, ignore_errors=True)
    return summary, all_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', default=None)
    ap.add_argument('--preds-dir', default=str(C.LLM_PREDS))
    ap.add_argument('--out-dir', default=str(C.EVAL_OUT))
    ap.add_argument('--variants', default='tiny_llm,tiny_llm_hypercube,tiny_llm_hc_rand,teacher_qwen4')
    args = ap.parse_args()
    tasks = find_tasks(args.tasks)
    if tasks is None:
        print('[code] UNRUN: no code eval task file found (candidates: ' + ', '.join(TASK_CANDIDATES) + ')')
        C.write_csv(Path(args.out_dir) / 'code.csv', ['variant', 'n', 'status'], [{'variant': v, 'n': 0, 'status': 'UNRUN'} for v in args.variants.split(',')])
        return 0
    rows = C.read_jsonl(tasks)
    vmap = {'tiny_llm': 'baseline', 'tiny_llm_hypercube': 'hypercube', 'tiny_llm_hc_rand': 'break_hypercube'}
    variants = [v for v in args.variants.split(',') if v]
    preds_dir = Path(args.preds_dir)
    preds_by_variant = {}
    for v in variants:
        if v == 'teacher_qwen4':
            continue
        for cand in (preds_dir / f'{v}.jsonl', preds_dir / f'{vmap.get(v, v)}.jsonl'):
            if cand.exists() and cand.stat().st_size > 0:
                preds_by_variant[v] = {str(r.get('id')): r for r in C.read_jsonl(cand)}
                break
        if v not in preds_by_variant:
            preds_by_variant[v] = {}
    if 'teacher_qwen4' in variants:
        tp = {str(r.get('id')): r for r in C.read_jsonl(C.TEACHER_REF_DIR / 'code.jsonl')}
        if not tp:
            tp = {str(r['id']): {'id': str(r['id']), 'response': r.get('teacher_response') or ''} for r in rows if r.get('teacher_response')}
        preds_by_variant['teacher_qwen4'] = tp
    run(variants, preds_by_variant, rows, args.out_dir)
    return 0


if __name__ == '__main__':
    sys.exit(main())