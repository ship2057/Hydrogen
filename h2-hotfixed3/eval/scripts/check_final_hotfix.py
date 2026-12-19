#!/usr/bin/env python3
"""Final consistency checks for H2-hotfixed eval outputs (results/eval). Fail loudly; no fabrication."""
import csv, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C

D = C.EVAL_OUT
FAILS = []


def check(name, cond, detail=''):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")
    if not cond:
        FAILS.append(name)


def rows(name):
    p = D / name
    return list(csv.DictReader(open(p, encoding='utf-8'))) if p.exists() else []


def main():
    # frozen data-agent eval file hashes (as delivered 04:06 UTC; re-check at freeze)
    exp_sha = {
        'data/eval/identity_eval.jsonl': 'e6fa90adf5d2110411463c150029eb6760ae1125072a1afd761a4a4e27ca9449',
        'data/eval/dialogue_eval.jsonl': '24383060c13eb8a091cdc2c213a3eda40fc69ba33deec784157a35cb2ed9f74a',
        'data/eval/ir_eval.jsonl': '19113335b9972e924c16cb777bdc00bc2110cdaec15c7c56d2a8d94dee510bb7',
        'data/eval/memory_eval.jsonl': 'cd016a4039a906c62f9d129b13a20805d32ef31e27335d5fe0fe4e12c95b8ae6',
        'data/code_eval/code_eval_promptheldout.jsonl': 'ee03d19a2cbd8dc190475f1ba1798a5f1ff63ff2619c613d2619677383a7ebe9',
        'data/code_eval/code_eval_funcdisjoint.jsonl': 'fba6174eeac125871f8a923fe2849e133a60b30b921a76858d956d980231717f',
    }
    for rel, sha in exp_sha.items():
        p = C.HOTFIX_ROOT / rel
        got = C.sha256_file(p) if p.exists() else None
        check(f'frozen sha {rel}', got == sha, f'{str(got)[:16]}')
    for f in ('identity.csv', 'identity_rows.csv', 'identity_by_set.csv', 'ir.csv', 'ir_rows.csv', 'ir_fields.csv',
              'code.csv', 'code_rows.csv', 'code_by_set.csv', 'code_by_kind.csv', 'memory.csv', 'memory_rows.csv',
              'image.csv', 'image_rows.csv', 'image_preserved/image_preserved.json', 'retrieval.csv', 'runtime.csv',
              'main.csv', 'manifest.json', 'README.md', 'audit_no_hardcode.json', 'audit_no_hardcode.csv'):
        check(f'{f} exists', (D / f).exists() and (D / f).stat().st_size > 0)
    man = json.loads((D / 'manifest.json').read_text(encoding='utf-8')) if (D / 'manifest.json').exists() else {}
    for k, v in (man.get('tasks') or {}).items():
        if v.get('file'):
            check(f'task {k} loaded', v.get('status') == 'ok' and v.get('n_tasks', 0) > 0, f"n={v.get('n_tasks')}")
    # primary sizes
    for name, f, n in (('identity', 'data/eval/identity_eval.jsonl', 268), ('dialogue', 'data/eval/dialogue_eval.jsonl', 112),
                       ('ir', 'data/eval/ir_eval.jsonl', 179), ('memory', 'data/eval/memory_eval.jsonl', 110),
                       ('code_promptheldout', 'data/code_eval/code_eval_promptheldout.jsonl', 200), ('code_funcdisjoint', 'data/code_eval/code_eval_funcdisjoint.jsonl', 150)):
        p = C.HOTFIX_ROOT / f
        rws = C.read_jsonl(p) if p.exists() else []
        check(f'size {name}={n}', len(rws) == n, f'{len(rws)}')
        if name == 'identity':
            nref = sum(1 for r in rws if r.get('must_refuse'))
            check('identity must_refuse >= 50', nref >= 50, f'{nref}')
            nid = sum(1 for r in rws if r.get('category') == 'identity' and any(k in (r.get('expected_contains') or []) for k in ('Hydrogen', '氢')))
            check('identity rows expected_contains Hydrogen/氢', nid >= 50, f'{nid} identity rows w/ Hydrogen/氢')
    # rows uniqueness
    for f in ('identity_rows.csv', 'ir_rows.csv', 'code_rows.csv', 'memory_rows.csv', 'image_rows.csv'):
        rs = rows(f)
        keys = [(r.get('variant'), r.get('id') or r.get('scene_id') or r.get('code_set')) for r in rs]
        check(f'{f} unique (variant,id)', len(keys) == len(set(keys)), f'{len(rs)} rows / {len(set(keys))} unique')
    # variants scored
    for f, kcol in (('identity_by_set.csv', 'set'), ('ir.csv', 'set'), ('memory.csv', 'kind')):
        rs = rows(f)
        vs = sorted({r['variant'] for r in rs})
        need = ['tiny_llm_hotfix_hc', 'tiny_llm_hotfix_base', 'tiny_llm_hotfix_hc_rand', 'h2_base_tiny_llm_hc']
        miss = [v for v in need if v not in vs]
        check(f'{f} has hotfix+baseline variants', not miss, f'missing={miss}')
        for v in need:
            if f == 'identity_by_set.csv':
                sub = [r for r in rs if r['variant'] == v and str(r.get('n_scored', '0')) not in ('', '0')]
            else:
                sub = [r for r in rs if r['variant'] == v and r.get('status') == 'ok']
            check(f'{f} {v} scored', len(sub) > 0, f'{len(sub)} groups')
    # code oracle & sets
    cc = {r['variant']: r for r in rows('code.csv')}
    ref = cc.get('reference_solution', {})
    check('code reference_solution oracle 1.0/1.0', ref.get('compile_rate') == '1.0' and ref.get('test_pass_rate') == '1.0', f"{ref.get('compile_rate')}/{ref.get('test_pass_rate')} tests={ref.get('tests_passed_total')}/{ref.get('tests_total')}")
    cset = rows('code_by_set.csv')
    for st, n in (('code_promptheldout', 200), ('code_funcdisjoint', 150)):
        r = next((x for x in cset if x['variant'] == 'reference_solution' and x['code_set'] == st), {})
        check(f'code oracle {st} n={n}', r.get('n') == str(n) and r.get('test_pass_rate') == '1.0', f"n={r.get('n')} pass={r.get('test_pass_rate')}")
    # identity target values present
    idb = rows('identity_by_set.csv')
    for v in ('tiny_llm_hotfix_hc', 'tiny_llm_hotfix_base', 'tiny_llm_hotfix_hc_rand', 'h2_base_tiny_llm_hc'):
        r = next((x for x in idb if x['variant'] == v and x['set'] == 'identity'), {})
        check(f'identity {v} accuracy', r.get('accuracy') not in (None, ''), f"{r.get('accuracy')} (target >0.80)")
    # image preserved
    ip = json.loads((D / 'image_preserved/image_preserved.json').read_text(encoding='utf-8')) if (D / 'image_preserved/image_preserved.json').exists() else {}
    check('image preserved sha = H2 r2 image.csv (539d04a3…)', ip.get('sources', {}).get('image.csv', {}).get('sha256') == '539d04a3bfd8553e0b03e5daf8d5e7f18c8a1dd44d550db65c3418acd91aa57f')
    check('image preserved ckpt sha = 722b33af…', ip.get('h2_r2_ckpt_sha256') == '722b33af7a281511c611bde30e54e8ae163db2addefc534a14d286a86bb73783')
    imc = {r['variant']: r for r in rows('image.csv')}
    check('image permute_memory 0% identical', imc.get('h2_image_permute_memory', {}).get('identical_to_full_rate') == '0.0', str(imc.get('h2_image_permute_memory', {}).get('identical_to_full_rate')))
    check('image sparse differs from full', imc.get('h2_image_sparse', {}).get('identical_to_full_rate') not in (None, '1.0'), str(imc.get('h2_image_sparse', {}).get('identical_to_full_rate')))
    check('image full beats H1 PSNR', float(imc.get('h2_image_full', {}).get('psnr_mean') or 0) > float(imc.get('h1_128', {}).get('psnr_mean') or 0), f"{imc.get('h2_image_full', {}).get('psnr_mean')} vs {imc.get('h1_128', {}).get('psnr_mean')}")
    # audit
    aud = json.loads((D / 'audit_no_hardcode.json').read_text(encoding='utf-8')) if (D / 'audit_no_hardcode.json').exists() else {}
    if aud:
        fl = [k for k, v in (aud.get('checks') or {}).items() if v.get('status') != 'PASS']
        check('audit no flags', aud.get('status') == 'PASS', f'status={aud.get("status")} flags={fl[:6]}')
        for o in (aud.get('overlap') or []):
            check(f'audit overlap {o["set"]} exact=0 near=0', o.get('exact_prompt_match_in_train') == 0 and o.get('near_dup_jaccard_ge_0.8') == 0, f"exact={o.get('exact_prompt_match_in_train')} near={o.get('near_dup_jaccard_ge_0.8')}")
    # runtime/parity
    rt = rows('runtime.csv')
    check('runtime.csv rows or UNRUN', len(rt) >= 1, f'{len(rt)} rows')
    # README markers
    readme = (D / 'README.md').read_text(encoding='utf-8') if (D / 'README.md').exists() else ''
    for k in ('Target assessment', 'Human blind evaluation: UNRUN', 'No-hardcoding', 'H2 r2 preserved', 'memory_eval', 'retrieval', 'Break' if False else 'Ablations'):
        check(f'README contains {k!r}', k in readme)
    # model files: manifest hashes match files on disk; final 4 hotfix models present & hashes recorded
    mf = man.get('model_files') or {}
    for rel, v in mf.items():
        p2 = C.HOTFIX_ROOT / rel
        if p2.exists() and p2.stat().st_size < 100_000_000:
            check(f'model sha {rel}', C.sha256_file(p2) == v.get('sha256'), str(v.get('sha256'))[:16])
    for rel in ('models/tinyllm_hotfix_base.h2m', 'models/tinyllm_hotfix_hc.h2m', 'models/tinyllm_hotfix_hc_rand.h2m', 'models/tinyllm_hotfix_nomem.h2m'):
        p2 = C.HOTFIX_ROOT / rel
        check(f'final model present {rel}', p2.exists() and p2.stat().st_size > 80_000_000, f'{p2.stat().st_size if p2.exists() else 0} B')
    for vname in ('tiny_llm_hotfix_hc', 'tiny_llm_hotfix_base', 'tiny_llm_hotfix_hc_rand'):
        pi = (man.get('predictions') or {}).get(vname, {}).get('identity', {})
        check(f'preds {vname} model_sha256 recorded', bool(pi.get('model_sha256')), str(pi.get('model_sha256'))[:16])
    # teacher refs recorded (capped subset)
    tinfo = man.get('teacher') or {}
    tmin = {'identity': 40, 'dialogue': 10, 'ir': 30, 'code_promptheldout': 20, 'code_funcdisjoint': 15, 'memory': 5}
    for k, mn in tmin.items():
        check(f'teacher refs {k} >= {mn}', (tinfo.get(k) or {}).get('n_refs', 0) >= mn, f"n_refs={(tinfo.get(k) or {}).get('n_refs')}/{(tinfo.get(k) or {}).get('n_rows')}")
    # memory rows scored for hotfix + baseline
    mem = rows('memory.csv')
    for v in ('tiny_llm_hotfix_hc', 'tiny_llm_hotfix_base', 'tiny_llm_hotfix_hc_rand', 'h2_base_tiny_llm_hc'):
        r = next((x for x in mem if x['variant'] == v and x.get('kind') == '__all__'), {})
        check(f'memory {v} scored n=110', r.get('n_scored') == '110', f"n={r.get('n_scored')} json={r.get('json_valid_rate')} sel_hit={r.get('selection_hit_rate')} req_all={r.get('required_all_rate')}")
    # retrieval artifacts copied (memory-agent)
    rv = rows('retrieval.csv')
    check('retrieval.csv present with rows (or explicit UNRUN)', len(rv) >= 1, f'{len(rv)} rows; subset0={rv[0].get("subset") if rv else ""}')
    print('')
    if FAILS:
        print(f'FINAL CHECK FAIL: {len(FAILS)} failed: {FAILS}')
        return 1
    print('FINAL CHECK PASS: all checks passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())