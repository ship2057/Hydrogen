#!/usr/bin/env python3
"""Final consistency checks for H2-hotfixed2 eval outputs (data-driven; fail loudly, no fabrication)."""
import csv, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C

D = C.EVAL_OUT
FAILS = []


def check(name, cond, detail=''):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")
    if not cond: FAILS.append(name)


def rows(name):
    p = D / name
    return list(csv.DictReader(open(p, encoding='utf-8'))) if p.exists() else []


def main():
    for f in ('identity.csv', 'identity_rows.csv', 'identity_by_set.csv', 'ir.csv', 'ir_rows.csv', 'ir_fields.csv',
              'code.csv', 'code_rows.csv', 'code_by_set.csv', 'code_by_kind.csv', 'memory.csv', 'memory_rows.csv',
              'image.csv', 'image_rows.csv', 'image_preserved/image_preserved.json', 'retrieval.csv', 'retrieval_accuracy.csv',
              'retrieval_ablations_rag.csv', 'runtime.csv', 'main.csv', 'manifest.json', 'README.md',
              'audit_no_hardcode.json', 'audit_no_hardcode.csv', 'p0_strict_maxnew.json', 'p0_strict_maxnew.csv',
              'p0_strict_sweep.csv', 'p0_strict_sweep_rows.csv', 'balanced_scorecard.json', 'balanced_scorecard.csv', 'llm_ablations_manifest.json',
              '../../eval/data/code_eval_promptheldout_renamed.jsonl', '../../eval/data/code_eval_funcdisjoint_renamed.jsonl'):
        check(f'{f} exists', (D / f).exists() and (D / f).stat().st_size > 0)
    man = json.loads((D / 'manifest.json').read_text(encoding='utf-8')) if (D / 'manifest.json').exists() else {}
    tasks = man.get('tasks') or {}
    for k, v in tasks.items():
        if v.get('file'):
            check(f'task {k} loaded', v.get('status') == 'ok' and v.get('n_tasks', 0) > 0, f"n={v.get('n_tasks')}")
            p = Path(v['file'])
            check(f'task {k} sha matches manifest', p.exists() and C.sha256_file(p) == v.get('sha256'), str(v.get('sha256'))[:16])
    # primary set requirements (sizes/SHAs are whatever data-agent froze; check minimums & structure)
    def load(name):
        p = C.EVAL_DATA_DIR / name
        return C.read_jsonl(p) if p.exists() else []
    idr = load('identity_eval.jsonl'); dlg = load('dialogue_eval.jsonl'); irr = load('ir_eval.jsonl'); mem = load('memory_eval.jsonl')
    cph = load('../code_eval/code_eval_promptheldout.jsonl') if False else (C.read_jsonl(C.CODE_EVAL_DIR / 'code_eval_promptheldout.jsonl') if (C.CODE_EVAL_DIR / 'code_eval_promptheldout.jsonl').exists() else [])
    cfd = C.read_jsonl(C.CODE_EVAL_DIR / 'code_eval_funcdisjoint.jsonl') if (C.CODE_EVAL_DIR / 'code_eval_funcdisjoint.jsonl').exists() else []
    check('identity_eval >=200', len(idr) >= 200, f'{len(idr)}')
    nref = sum(1 for r in idr if r.get('must_refuse'))
    check('identity must_refuse >=50', nref >= 50, f'{nref}')
    nid = sum(1 for r in idr if r.get('category') == 'identity' and any(k in (r.get('expected_contains') or []) for k in ('Hydrogen', '氢')))
    check('identity rows expected_contains Hydrogen/氢', nid >= 50, f'{nid}')
    check('dialogue_eval >=100', len(dlg) >= 100, f'{len(dlg)}')
    check('ir_eval >=100', len(irr) >= 100, f'{len(irr)}')
    check('ir prompts W(u)-wrapped', all(str(r.get('prompt', '')).startswith('任务:') and 'IR:' in str(r.get('prompt', '')) for r in irr), f'{len(irr)}')
    check('memory_eval >=100', len(mem) >= 100, f'{len(mem)} kinds={sorted({r.get("kind") for r in mem})}')
    check('code_promptheldout >=150', len(cph) >= 150, f'{len(cph)}')
    check('code_funcdisjoint >=100', len(cfd) >= 100, f'{len(cfd)}')
    # rows uniqueness
    for f in ('identity_rows.csv', 'ir_rows.csv', 'code_rows.csv', 'memory_rows.csv', 'image_rows.csv'):
        rs = rows(f)
        keys = [(r.get('variant'), r.get('id') or r.get('scene_id') or r.get('code_set')) for r in rs]
        check(f'{f} unique (variant,id)', len(keys) == len(set(keys)), f'{len(rs)} rows / {len(set(keys))} unique')
    # variants scored
    need = ['tiny_llm_hotfix_hc', 'tiny_llm_hotfix_base', 'tiny_llm_hotfix_hc_rand', 'h2_base_tiny_llm_hc']
    for f in ('identity_by_set.csv', 'ir.csv', 'memory.csv'):
        rs = rows(f)
        vs = sorted({r['variant'] for r in rs})
        miss = [v for v in need if v not in vs]
        check(f'{f} has hotfix+baseline variants', not miss, f'missing={miss}')
        for v in need:
            if f == 'identity_by_set.csv':
                sub = [r for r in rs if r['variant'] == v and str(r.get('n_scored', '0')) not in ('', '0')]
            else:
                sub = [r for r in rs if r['variant'] == v and r.get('status') == 'ok']
            check(f'{f} {v} scored', len(sub) > 0, f'{len(sub)} groups')
    # strict vs loose consistency: strict accuracy == mean correct; loose == mean correct_loose
    irows = rows('identity_rows.csv')
    ib = rows('identity_by_set.csv')
    for v in [x for x in need] + ['tiny_llm_hotfix_hc_rag_off', 'tiny_llm_hotfix_hc_random_retrieval', 'tiny_llm_hotfix_hc_summary_compress', 'tiny_llm_hotfix_hc_broken_compress', 'tiny_llm_hotfix_nomem']:
        sub = [r for r in irows if r['variant'] == v and r.get('set') == 'identity' and r.get('correct') not in ('', None) and r.get('unrun') == '0']
        if not sub: continue
        st = round(sum(int(r['correct']) for r in sub) / len(sub), 4)
        lo = round(sum(int(r['correct_loose']) for r in sub) / len(sub), 4) if 'correct_loose' in sub[0] else None
        rr = next((r for r in ib if r['variant'] == v and r.get('set') == 'identity'), {})
        check(f'identity strict consistency {v}', rr.get('accuracy') == str(st) or float(rr.get('accuracy') or -1) == st, f"rows={st} csv={rr.get('accuracy')}")
        if lo is not None:
            check(f'identity loose consistency {v}', rr.get('accuracy_loose') == str(lo) or float(rr.get('accuracy_loose') or -1) == lo, f"rows={lo} csv={rr.get('accuracy_loose')}")
    # code oracle
    cc = {r['variant']: r for r in rows('code.csv')}
    ref = cc.get('reference_solution', {})
    check('code reference_solution oracle 1.0/1.0', ref.get('compile_rate') == '1.0' and ref.get('test_pass_rate') == '1.0', f"{ref.get('compile_rate')}/{ref.get('test_pass_rate')} tests={ref.get('tests_passed_total')}/{ref.get('tests_total')}")
    cset = rows('code_by_set.csv')
    cphr = C.read_jsonl(C.HF_EVAL_DATA / 'code_eval_promptheldout_renamed.jsonl') if (C.HF_EVAL_DATA / 'code_eval_promptheldout_renamed.jsonl').exists() else []
    cfdr = C.read_jsonl(C.HF_EVAL_DATA / 'code_eval_funcdisjoint_renamed.jsonl') if (C.HF_EVAL_DATA / 'code_eval_funcdisjoint_renamed.jsonl').exists() else []
    for st, n in (('code_promptheldout', len(cph)), ('code_funcdisjoint', len(cfd)), ('code_promptheldout_renamed', len(cphr)), ('code_funcdisjoint_renamed', len(cfdr))):
        r = next((x for x in cset if x['variant'] == 'reference_solution' and x['code_set'] == st), {})
        check(f'code oracle {st} n={n}', r.get('n') == str(n) and r.get('test_pass_rate') == '1.0', f"n={r.get('n')} pass={r.get('test_pass_rate')}")
        check(f'code set {st} present separately', any(x['code_set'] == st for x in cset), '')
    # memory rows scored for hotfix + baseline
    mr = rows('memory_rows.csv')
    for v in ('tiny_llm_hotfix_hc', 'tiny_llm_hotfix_base', 'tiny_llm_hotfix_hc_rand', 'h2_base_tiny_llm_hc'):
        sub = [r for r in mr if r['variant'] == v and r.get('unrun') == '0']
        check(f'memory {v} scored n>=100', len(sub) >= 100, f'{len(sub)}')
    kinds = sorted({r.get('kind') for r in mr})
    check('memory reports retrieval & compression', any('retrieval' in str(k) for k in kinds) and any('compression' in str(k) for k in kinds), f'kinds={kinds}')
    # teacher refs (cap 120)
    tinfo = man.get('teacher') or {}
    tot = sum((v.get('n_refs') or 0) for v in tinfo.values())
    check('teacher refs recorded total>0 & <=120', 0 < tot <= 120, f'total={tot} per_task={ {k: v.get("n_refs") for k, v in tinfo.items()} }')
    for k in ('identity', 'ir', 'code_promptheldout', 'code_funcdisjoint'):
        check(f'teacher refs {k} > 0', (tinfo.get(k) or {}).get('n_refs', 0) > 0, f"{(tinfo.get(k) or {}).get('n_refs')}")
    # model files & hashes
    mf = man.get('model_files') or {}
    for rel, v in mf.items():
        p2 = C.HOTFIX_ROOT / rel
        if p2.exists() and p2.stat().st_size < 100_000_000:
            check(f'model sha {rel}', C.sha256_file(p2) == v.get('sha256'), str(v.get('sha256'))[:16])
    for rel in ('models/tinyllm_hotfix_base.h2m', 'models/tinyllm_hotfix_hc.h2m', 'models/tinyllm_hotfix_hc_rand.h2m', 'models/tinyllm_hotfix_nomem.h2m'):
        p2 = C.HOTFIX_ROOT / rel
        check(f'model present {rel}', p2.exists() and p2.stat().st_size > 80_000_000, f'{p2.stat().st_size if p2.exists() else 0} B')
    for rel in ('models/tinyllm_hotfix3_base.h2m', 'models/tinyllm_hotfix3_hc.h2m', 'models/tinyllm_hotfix3_hc_rand.h2m', 'models/tinyllm_hotfix3_nomem.h2m'):
        p2 = C.HOTFIX_ROOT / rel
        check(f'v5 balanced model present {rel}', p2.exists() and p2.stat().st_size > 80_000_000, f'{p2.stat().st_size if p2.exists() else 0} B')
    import re as _re
    v4_models = sorted({(v.get('model') or '') for v in (man.get('variant_specs') or []) if str(v.get('model', '')).startswith('models/tinyllm_hotfix2_')})
    for rel in v4_models:
        p2 = C.HOTFIX_ROOT / rel
        check(f'v4 model present {rel}', p2.exists() and p2.stat().st_size > 80_000_000, f'{p2.stat().st_size if p2.exists() else 0} B')
    check('retained v4 models present (identity-target)', len(v4_models) > 0, f'{v4_models}')
    # execution-layer + renamed probes + balanced scorecard checks
    cro = rows('code_rows.csv')
    check('code_rows has exec_rename columns', bool(cro) and all(k in cro[0] for k in ('exec_rename_applied', 'exec_rename_method', 'exec_rename_task_pass')), 'execution-layer diagnostic columns present')
    check('code_by_set has pass_all & exec metrics', bool(cset) and all(k in cset[0] for k in ('pass_all_rate', 'pass_all_rate_exec_rename', 'exec_rename_rescued_n')), 'pass-all + exec-rename metrics present')
    for st in ('code_promptheldout_renamed', 'code_funcdisjoint_renamed'):
        check(f'renamed code set {st} scored for hotfix variants', any(x['code_set'] == st and x['variant'] == 'tiny_llm_hotfix_hc' and str(x.get('n', '0')) not in ('', '0') for x in cset), '')
    ibr = rows('identity_by_set.csv')
    check('v4 retained identity scored separately', any(x['variant'] == 'tiny_llm_v4_hc_rand' and x.get('set') == 'identity' and str(x.get('n_scored', '0')) not in ('', '0') for x in ibr), 'tiny_llm_v4_hc_rand identity rows present')
    scp = D / 'balanced_scorecard.json'
    sc = json.loads(scp.read_text(encoding='utf-8')) if scp.exists() else {}
    check('scorecard thresholds recorded', bool(sc.get('thresholds')), str(list((sc.get('thresholds') or {}).keys()))[:120])
    check('scorecard suggested balanced main recorded', bool(sc.get('suggested_balanced_main')), str(sc.get('suggested_balanced_main')))
    v5rows = [r for r in (sc.get('variants') or []) if r.get('group') == 'balanced_candidate']
    check('scorecard has v5 balanced candidates (base/hc/hc_rand; nomem excluded)', len(v5rows) == 3 and not any(v.get('variant') == 'tiny_llm_hotfix_nomem' for v in v5rows), f'{len(v5rows)}')
    check('scorecard rules_agree (pre-reg == lead-bucket)', bool(sc.get('rules_agree')), str(sc.get('rules_agree')))
    check('scorecard selected == hc (corrected pass_all/memory)', sc.get('suggested_balanced_main') == 'tiny_llm_hotfix_hc', str(sc.get('suggested_balanced_main')))
    check('scorecard pass_all fixed (PH pass_all_rate>0.9)', all(float(r.get('code_ph_pass_all') or 0) > 0.9 for r in v5rows), str([r.get('code_ph_pass_all') for r in v5rows]))
    check('scorecard has ablations rows', len(sc.get('ablations') or []) >= 4, f"{len(sc.get('ablations') or [])}")
    la = D / 'llm_ablations_manifest.json'
    if la.exists():
        lm = json.loads(la.read_text(encoding='utf-8'))
        check('LLM RAG permute/sparse containment pass', bool((lm.get('containment') or {}).get('pass')), str((lm.get('containment') or {}).get('eval_prompt_or_id_hits')))
        check('LLM RAG permute/sparse indexes built', bool((lm.get('permute_memory') or {}).get('index', {}).get('sha256')) and bool((lm.get('sparse') or {}).get('index', {}).get('sha256')), 'permute+sparse')
    for vname in ('tiny_llm_hotfix_hc', 'tiny_llm_hotfix_base', 'tiny_llm_hotfix_hc_rand'):
        pi = (man.get('predictions') or {}).get(vname, {}).get('identity', {})
        check(f'preds {vname} model_sha256 recorded', bool(pi.get('model_sha256')), str(pi.get('model_sha256'))[:16])
    idx = json.loads((D / 'preds/INDEX.json').read_text(encoding='utf-8')) if (D / 'preds/INDEX.json').exists() else {}
    check('preds/INDEX.json present', bool(idx.get('preds')), f"{len(idx.get('preds') or {})} variants")
    # balanced copy = chosen variant model (sha must match)
    _mp = sc.get('suggested_balanced_main') or sc.get('selected_balanced_main')
    _model = next((v.get('model') for v in (man.get('variant_specs') or []) if v.get('name') == _mp), None)
    _exp = (man.get('model_files') or {}).get(_model, {}).get('sha256') if _model else None
    _bc = C.HOTFIX_ROOT / 'models/tinyllm_hotfix3_balanced.h2m'
    check('balanced copy exists & sha == chosen variant', bool(_bc.exists() and _exp and C.sha256_file(_bc) == _exp), f'chosen={_mp} model={_model} exp={str(_exp)[:16]} copy={str(C.sha256_file(_bc))[:16] if _bc.exists() else None}')
    # image preserved
    ip = json.loads((D / 'image_preserved/image_preserved.json').read_text(encoding='utf-8')) if (D / 'image_preserved/image_preserved.json').exists() else {}
    check('image preserved sha = H2 r2 image.csv (539d04a3…)', ip.get('sources', {}).get('image.csv', {}).get('sha256') == '539d04a3bfd8553e0b03e5daf8d5e7f18c8a1dd44d550db65c3418acd91aa57f')
    ck = ip.get('h2_r2_ckpt_sha256')
    check('image preserved ckpt sha = 722b33af…', ck == '722b33af7a281511c611bde30e54e8ae163db2addefc534a14d286a86bb73783', f'sha={str(ck)[:16]} source={ip.get("h2_r2_ckpt_source", "")}')
    imc = {r['variant']: r for r in rows('image.csv')}
    check('image permute_memory 0% identical', imc.get('h2_image_permute_memory', {}).get('identical_to_full_rate') == '0.0', str(imc.get('h2_image_permute_memory', {}).get('identical_to_full_rate')))
    check('image sparse differs from full', imc.get('h2_image_sparse', {}).get('identical_to_full_rate') not in (None, '1.0'), str(imc.get('h2_image_sparse', {}).get('identical_to_full_rate')))
    check('image full beats H1 PSNR', float(imc.get('h2_image_full', {}).get('psnr_mean') or 0) > float(imc.get('h1_128', {}).get('psnr_mean') or 0), f"{imc.get('h2_image_full', {}).get('psnr_mean')} vs {imc.get('h1_128', {}).get('psnr_mean')}")
    # audit
    aud = json.loads((D / 'audit_no_hardcode.json').read_text(encoding='utf-8')) if (D / 'audit_no_hardcode.json').exists() else {}
    if aud:
        fl = [k for k, v in (aud.get('checks') or {}).items() if v.get('status') != 'PASS']
        check('audit no flags', aud.get('status') == 'PASS', f'status={aud.get("status")} flags={fl[:8]}')
        for o in (aud.get('overlap') or []):
            check(f'audit overlap {o["set"]} exact=0 near=0', o.get('exact_prompt_match_in_train') == 0 and o.get('near_dup_jaccard_ge_0.8') == 0, f"exact={o.get('exact_prompt_match_in_train')} near={o.get('near_dup_jaccard_ge_0.8')}")
        for k, v in (aud.get('model_scan') or {}).items():
            check(f'audit model scan {k} 0 hits', v.get('eval_prompt_byte_hits', 0) == 0 and v.get('eval_id_byte_hits', 0) == 0, str(v)[:100])
        fin = {k: v for k, v in (aud.get('index_scan') or {}).items() if v.get('is_final_hotfix_index')}
        check('audit final index present', len(fin) >= 1, f'{list(fin)}')
        for k, v in fin.items():
            check(f'audit final index {k} full-prompt/ids 0', v.get('eval_full_prompt_byte_hits', 0) == 0 and v.get('eval_id_byte_hits', 0) == 0, str({kk: v.get(kk) for kk in ('eval_full_prompt_byte_hits', 'eval_id_byte_hits', 'eval_ir_core_utterance_substring_hits')}))
    # P0 files
    p0 = json.loads((D / 'p0_strict_maxnew.json').read_text(encoding='utf-8')) if (D / 'p0_strict_maxnew.json').exists() else {}
    py = {f"{r['variant']}:mn{r['max_new']}": r for r in p0.get('python_runs', [])}
    for m in ('base', 'hc', 'hc_rand'):
        a96 = py.get(f'{m}:mn96', {}).get('strict_overall'); a160 = py.get(f'{m}:mn160', {}).get('strict_overall')
        check(f'P0 {m} strict 96 & 160 recorded', a96 is not None and a160 is not None, f'96={a96} 160={a160}')
        check(f'P0 {m} truncation analysis present', f'{m}:mn96' in py and 'x_new_must_mean' in rows('p0_strict_sweep.csv')[0] if rows('p0_strict_sweep.csv') else False, '')
    check('P0 Go runtime reference recorded', bool((p0.get('round1_go_runtime_reference') or {}).get('runs')), f"{len((p0.get('round1_go_runtime_reference') or {}).get('runs') or {})} rows")
    # runtime
    rt = rows('runtime.csv')
    check('runtime.csv rows or UNRUN', len(rt) >= 1, f'{len(rt)} rows')
    # README markers
    readme = (D / 'README.md').read_text(encoding='utf-8') if (D / 'README.md').exists() else ''
    for k in ('Target assessment', 'Human blind evaluation: UNRUN', 'No-hardcoding', 'H2 r2 preserved', 'memory_eval', 'retrieval', 'P0', 'STRICT',
              'Balanced', 'execution-layer', 'Hypercube', 'image-only', 'v4 retained', 'P0 retained'):
        check(f'README contains {k!r}', k in readme)
    print('')
    if FAILS:
        print(f'FINAL CHECK FAIL: {len(FAILS)} failed: {FAILS}')
        return 1
    print('FINAL CHECK PASS: all checks passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())