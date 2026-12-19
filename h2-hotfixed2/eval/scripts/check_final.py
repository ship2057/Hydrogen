#!/usr/bin/env python3
"""Final consistency checks for H2 eval outputs (results/eval). Fail loudly; no fabrication."""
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
    expected_sha = {
        'data/eval/identity_eval.jsonl': 'd3131daeff2f85cb5b45b189d948e888d39d531c404b372ab64486d230530952',
        'data/eval/ir_eval.jsonl': '61a6c7c3d6a3b7befb977aa914467b0397f14b43b9f853b7fd2e8717daf63837',
        'data/code_eval_tasks.jsonl': '4788afbda94baf04d441671bbddde30d74a3f0a6ea2795efb2d707ae0fdf50ee',
    }
    for rel, sha in expected_sha.items():
        p = C.H2_ROOT / rel
        got = C.sha256_file(p) if p.exists() else None
        check(f'frozen sha {rel}', got == sha, f'{str(got)[:16]}')
    man = json.loads((D / 'manifest.json').read_text(encoding='utf-8')) if (D / 'manifest.json').exists() else {}
    check('manifest present', bool(man))
    for f in ('identity.csv', 'identity_rows.csv', 'ir.csv', 'ir_rows.csv', 'ir_fields.csv', 'code.csv', 'code_rows.csv', 'code_by_kind.csv', 'image.csv', 'image_rows.csv', 'main.csv', 'retrieval.csv', 'retrieval_verified.csv', 'retrieval_accuracy.csv', 'retrieval_latency.csv', 'retrieval_compression.csv', 'runtime.csv', 'README.md'):
        check(f'{f} exists', (D / f).exists() and (D / f).stat().st_size > 0)
    # predictions sources: own inference for 3 tiny variants
    preds = man.get('predictions', {})
    for v in ('tiny_llm', 'tiny_llm_hypercube', 'tiny_llm_hc_rand'):
        for task in ('identity', 'ir', 'code'):
            pi = (preds.get(v) or {}).get(task) or {}
            check(f'preds {v}/{task}', pi.get('source') in ('own_inference', 'own_inference_cached') and pi.get('n_preds', 0) > 0, f"{pi.get('source')} n={pi.get('n_preds')}")
    # rows uniqueness
    for f in ('code_rows.csv', 'identity_rows.csv', 'ir_rows.csv', 'image_rows.csv'):
        rs = rows(f)
        keys = [(r.get('variant'), r.get('id') or r.get('scene_id')) for r in rs]
        check(f'{f} unique (variant,id)', len(keys) == len(set(keys)), f'{len(rs)} rows / {len(set(keys))} unique')
    # code summary
    cc = {r['variant']: r for r in rows('code.csv')}
    for v in ('tiny_llm', 'tiny_llm_hypercube', 'tiny_llm_hc_rand'):
        r = cc.get(v) or {}
        check(f'code {v} scored', r.get('status') == 'ok' and r.get('n_scored') == '120', f"n={r.get('n_scored')} compile={r.get('compile_rate')} test={r.get('test_pass_rate')}")
    hub, ne = cc.get('tiny_llm_hypercube', {}), cc.get('tiny_llm_hc_rand', {})
    check('code break-hypercube drops (test or compile)', ne.get('break_hypercube_drops') == '1' or float(ne.get('break_hypercube_compile_drop') or 0) > 0, f"drop_test={ne.get('break_hypercube_test_drop')} drop_compile={ne.get('break_hypercube_compile_drop')}")
    check('code reference_solution oracle 1.0', cc.get('reference_solution', {}).get('test_pass_rate') == '1.0', str(cc.get('reference_solution', {}).get('test_pass_rate')))
    teach = cc.get('teacher_qwen4', {})
    check('code teacher_qwen4 n_scored=120', teach.get('n_scored') == '120', f"n={teach.get('n_scored')} test={teach.get('test_pass_rate')}")
    # identity summary
    idc = {r['variant']: r for r in rows('identity.csv') if r.get('category') == '__all__'}
    for v in ('tiny_llm', 'tiny_llm_hypercube', 'tiny_llm_hc_rand', 'teacher_qwen4'):
        r = idc.get(v) or {}
        check(f'identity {v} scored 29', r.get('status') == 'ok' and r.get('n_scored') == '29', f"acc={r.get('accuracy')} refusal={r.get('refusal_rate')} false_ref={r.get('false_refusal_rate')}")
    # IR summary
    irc = {r['variant']: r for r in rows('ir.csv')}
    for v in ('tiny_llm', 'tiny_llm_hypercube', 'tiny_llm_hc_rand', 'teacher_qwen4'):
        r = irc.get(v) or {}
        check(f'ir {v} scored 50', r.get('status') == 'ok' and r.get('n_scored') == '50', f"json={r.get('valid_json_rate')} schema={r.get('schema_valid_rate')} intent={r.get('intent_acc')} field={r.get('field_acc_micro')}")
    # image summary
    imc = {r['variant']: r for r in rows('image.csv')}
    n_img = len(imc)
    check('image variants >= 21', n_img >= 21, f'{n_img} variants')
    for v in ('h2_image_full', 'h1_128'):
        r = imc.get(v) or {}
        check(f'image {v} n=150 full metrics', r.get('n') == '150' and all(r.get(k) not in (None, '') for k in ('psnr_mean', 'ssim_mean', 'lpips_mean', 'clip_cos_mean', 'clipscore_mean')), f"PSNR={r.get('psnr_mean')} LPIPS={r.get('lpips_mean')} CLIPcos={r.get('clip_cos_mean')}")
    h1 = imc.get('h1_128', {})
    check('image H1 baseline matches H1 full_sub150', h1.get('psnr_mean') == '18.144' and h1.get('ssim_mean') == '0.6811' and h1.get('lpips_mean') == '0.4482', f"{h1.get('psnr_mean')}/{h1.get('ssim_mean')}/{h1.get('lpips_mean')}")
    for v in ('h2_image_permute_memory', 'h2_image_sparse'):
        r = imc.get(v) or {}
        check(f'image {v} not byte-identical to full', r.get('identical_to_full_rate') not in (None, '1.0'), f"ident={r.get('identical_to_full_rate')}")
    disp = rows('image_dispatch_check.csv')
    check('image_dispatch_check 150/150 sha equal', any(r.get('metric') == 'png_sha_equal_to_h1_baseline' and r.get('value') == '150' and r.get('n') == '150' for r in disp))
    # retrieval
    rman = json.loads((D / 'retrieval_manifest.json').read_text(encoding='utf-8')) if (D / 'retrieval_manifest.json').exists() else {}
    ck = (rman.get('checks') or {}).get('verified_vs_reported', [])
    bad = [c for c in ck if c.get('status') == 'MISMATCH']
    check('retrieval no mismatches', len(bad) == 0, f"checks={len(ck)} mismatches={len(bad)} n_queries={(rman.get('checks') or {}).get('n_queries')}")
    check('retrieval n_queries=5200', (rman.get('checks') or {}).get('n_queries') == 5200)
    rv = rows('retrieval_verified.csv')
    prim = [r for r in rv if r.get('runtime') == 'go_inprocess' and r.get('index') == 'raw' and r.get('mode') == 'auto' and r.get('query_type') == 'ALL']
    pm = {r['subset']: r for r in prim}
    check('retrieval synthetic ALL 47.86/72.14/57.72', pm.get('synthetic_1m', {}).get('hit1') == '0.4786' and pm.get('synthetic_1m', {}).get('hit5') == '0.7214' and pm.get('synthetic_1m', {}).get('mrr') == '0.5772', str(pm.get('synthetic_1m')))
    check('retrieval data_agent ALL 91.0/97.0/94.0', pm.get('data_agent_1m', {}).get('hit1') == '0.91' and pm.get('data_agent_1m', {}).get('hit5') == '0.97' and pm.get('data_agent_1m', {}).get('mrr') == '0.94', str(pm.get('data_agent_1m')))
    # runtime / parity
    rt = rows('runtime.csv')
    check('runtime has host_cli/model/search/emulator rows', len(rt) >= 8, f'{len(rt)} rows')
    par = rows('parity_final.csv') or rows('parity.csv')
    models_p = [r.get('model', '') for r in par]
    check('parity has >=3 final model rows (base/hc/hc_rand)', len(par) >= 3 and any('tinyllm_base.h2m' == m for m in models_p), f'{len(par)} rows: {models_p}')
    check('parity all PASS 100% argmax/ids/gen', all(r.get('status') == 'PASS' and r.get('argmax_match_pct') == '100.0' and r.get('prompt_ids_exact_pct') == '100.0' and r.get('gen_exact_pct') == '100.0' for r in par), str([(r.get('model'), r.get('status')) for r in par]))
    # UNRUN / README
    readme = (D / 'README.md').read_text(encoding='utf-8') if (D / 'README.md').exists() else ''
    for k in ('Human blind evaluation: UNRUN', 'Per-query-type accuracy', 'identical to full', 'Break-hypercube check', 'Teacher_qwen4 code coverage', 'H1-128 baseline', 'h2cli', 'r1 provisional image preds'):
        check(f'README contains {k!r}', k in readme)
    check('no duplicate teacher rows', len(rows('code_rows.csv')) == len({(r['variant'], r['id']) for r in rows('code_rows.csv')}))
    print('')
    if FAILS:
        print(f'FINAL CHECK FAIL: {len(FAILS)} failed: {FAILS}')
        return 1
    print('FINAL CHECK PASS: all checks passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())