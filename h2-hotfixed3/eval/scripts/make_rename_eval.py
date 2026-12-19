#!/usr/bin/env python3
"""Generate prompt-renamed code eval sets (fresh entrypoints *_x) for execution-layer rename evaluation.

Reads data/code_eval/code_eval_{promptheldout,funcdisjoint}.jsonl, writes
eval/data/code_eval_{promptheldout,funcdisjoint}_renamed.jsonl with: new entrypoint <old>_x,
prompt/signature/test_code/reference_solution renamed (tests args/expected unchanged), id <old>-rn.
Verifies oracle reference_solution compiles + passes all tests in renamed rows.
"""
import argparse, json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C
import eval_code as EC


def rename_tokens(text, old, new):
    if not isinstance(text, str) or not text:
        return text
    return re.sub(r'(?<![A-Za-z0-9_])' + re.escape(old) + r'(?![A-Za-z0-9_])', new, text)


def rename_row(row, used_entrypoints, all_entrypoints):
    old = row.get('entrypoint') or row.get('entry_point') or ''
    assert old, f'missing entrypoint in {row.get("id")}'
    new = old + '_x'
    while new in all_entrypoints or new in used_entrypoints:
        new += '_x'
    out = json.loads(json.dumps(row, ensure_ascii=False))
    out['id'] = str(row.get('id')) + '-rn'
    out['entrypoint'] = new
    out['prompt'] = rename_tokens(row.get('prompt', ''), old, new)
    if isinstance(out.get('signature'), str):
        out['signature'] = rename_tokens(out['signature'], old, new)
    if isinstance(out.get('test_code'), str):
        out['test_code'] = rename_tokens(out['test_code'], old, new)
    if isinstance(out.get('tests_code'), str):
        out['tests_code'] = rename_tokens(out['tests_code'], old, new)
    if isinstance(out.get('reference_solution'), str):
        out['reference_solution'] = rename_tokens(out['reference_solution'], old, new)
    if isinstance(out.get('teacher_response'), str):
        out['teacher_response'] = rename_tokens(out['teacher_response'], old, new)
    if isinstance(out.get('reference'), str):
        out['reference'] = rename_tokens(out['reference'], old, new)
    meta = out.get('meta') if isinstance(out.get('meta'), dict) else {}
    meta['rename_from'] = old
    meta['rename_to'] = new
    out['meta'] = meta
    # checks: new name present in prompt/signature/ref; old name absent from prompt/signature/test_code (unless substring of another identifier)
    assert re.search(r'(?<![A-Za-z0-9_])' + re.escape(new) + r'(?![A-Za-z0-9_])', out.get('prompt', '')), f'new name missing in prompt {out["id"]}'
    if isinstance(out.get('signature'), str):
        assert new in out['signature'], f'new name missing in signature {out["id"]}'
    if isinstance(out.get('reference_solution'), str):
        assert re.search(r'(?m)^(?:async\s+)?def\s+' + re.escape(new) + r'\s*\(', out['reference_solution']), f'reference def not renamed {out["id"]}'
    assert not re.search(r'(?<![A-Za-z0-9_])' + re.escape(old) + r'(?![A-Za-z0-9_])', out.get('prompt', '')), f'old name still in prompt {out["id"]}'
    used_entrypoints.add(new)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default=str(C.HF_EVAL_DATA))
    args = ap.parse_args()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    sets = [('promptheldout', C.CODE_EVAL_DIR / 'code_eval_promptheldout.jsonl'), ('funcdisjoint', C.CODE_EVAL_DIR / 'code_eval_funcdisjoint.jsonl')]
    orig = {name: C.read_jsonl(p) for name, p in sets}
    all_eps = set()
    for rows in orig.values():
        for r in rows:
            all_eps.add(r.get('entrypoint'))
    manifest = {'generated_at': C.now(), 'rule': 'entrypoint -> entrypoint_x; prompt/signature/test_code/reference_solution renamed; tests args/expected unchanged; ids add -rn', 'sets': {}}
    for name, p in sets:
        rows = orig[name]
        used = set()
        out_rows = [rename_row(r, used, all_eps) for r in rows]
        # old entrypoint should not appear in renamed docs (except as substring of new name if old is prefix -> old_x contains old as prefix; token-boundary old not present)
        out = out_dir / f'code_eval_{name}_renamed.jsonl'
        C.write_jsonl(out, out_rows)
        # oracle verification (reference_solution renamed)
        import tempfile
        wr = Path(tempfile.mkdtemp(prefix='rename_oracle_', dir='/tmp'))
        res_rows = EC.evaluate_variant(out_rows, {}, 'reference_solution', wr, gold_from_row=True)
        bad = [r for r in res_rows if r.get('compile_ok') != 1 or r.get('task_pass') != 1]
        n_tests = sum(int(r.get('tests_total') or 0) for r in res_rows); n_passed = sum(int(r.get('tests_passed') or 0) for r in res_rows)
        manifest['sets'][name] = {'n': len(out_rows), 'file': str(out), 'sha256': C.sha256_file(out), 'oracle_tasks_ok': len(res_rows) - len(bad), 'oracle_tasks_total': len(res_rows), 'oracle_tests_passed': n_passed, 'oracle_tests_total': n_tests, 'bad_ids': [r['id'] for r in bad][:10], 'renamed_entrypoints_sample': [r['entrypoint'] for r in out_rows[:5]]}
        print(f'[rename] {name}: n={len(out_rows)} oracle_ok={len(res_rows)-len(bad)}/{len(res_rows)} tests={n_passed}/{n_tests} sha={manifest["sets"][name]["sha256"][:16]}')
        import shutil; shutil.rmtree(wr, ignore_errors=True)
    (out_dir / 'code_eval_rename_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print('wrote', out_dir / 'code_eval_rename_manifest.json')
    return 0 if all(v['oracle_tasks_ok'] == v['oracle_tasks_total'] for v in manifest['sets'].values()) else 1


if __name__ == '__main__':
    sys.exit(main())