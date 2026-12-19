#!/usr/bin/env python3
"""H2 IR task evaluation: valid JSON / schema / intent / field accuracy vs expected & teacher reference.

Canonical IR v0 (lead/llm-agent/data-agent):
  {"ir":"h2.ir.v0","intent":"<intent>","steps":[{"op":"<op>","args":{...}}],
   "output":{"type":"str|int|list|dict","desc":"..."}}
Task row (data/eval/ir_eval.jsonl): {id, prompt, schema_name:'h2.ir.v0', expected:{intent,steps,output},
  reference (teacher JSON string/object), lang, split}

Per-row metrics:
  * valid_json: response contains a parseable JSON object
  * schema_valid: canonical IR v0 shape (intent str; steps list of {op:str, args:dict};
    output {type, desc}); 'ir' tag checked when expected/reference carries it
  * intent_ok: predicted intent equals expected intent (normalised)
  * ops_ok: step op sequence equals expected sequence
  * field accuracy (micro): over flattened leaves of expected: intent, steps[i].op,
    steps[i].args.<key>, output.type, output.desc (desc exact is also reported separately
    together with desc token F1), plus output.type/ops/intent sub-accuracies
  * exact_ir: schema_valid and all expected leaves match
  * reference agreement: intent/ops/args/output.type vs teacher reference (when available)
"""
import argparse, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C

TASK_CANDIDATES = [
    'data/eval/ir_eval.jsonl', 'data/eval/ir.jsonl', 'data/eval/ir_tasks.jsonl',
    'data/eval_tasks/ir_eval.jsonl', 'data/ir_eval.jsonl',
]
ALLOWED_OUTPUT_TYPES = {'str', 'int', 'float', 'bool', 'list', 'dict', 'null', 'none', 'number', 'string', 'array', 'object'}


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


def _obj(v):
    if isinstance(v, dict):
        return v
    if isinstance(v, str) and v.strip():
        o, _ = C.extract_json(v)
        return o if isinstance(o, dict) else None
    return None


def norm_eq(a, b):
    """Structural equality with tolerant normalisation (strings case/punct-insensitive; numbers)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) == bool(b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1e-6
    if isinstance(a, str) and isinstance(b, str):
        return C.strip_punct(a) == C.strip_punct(b) or C.norm_text(a) == C.norm_text(b)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(norm_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a.keys()) == set(b.keys()) and all(norm_eq(a[k], b[k]) for k in a)
    return a == b


def flatten_ir(obj, prefix=''):
    """Flatten an IR object to leaf fields: intent, steps[i].op, steps[i].args.<k>, output.type, output.desc."""
    out = {}
    if not isinstance(obj, dict):
        return out
    for k in ('ir', 'intent', 'intent_type', 'goal'):
        if k in obj and not isinstance(obj[k], (dict, list)):
            out[k] = obj[k]
    steps = obj.get('steps')
    if isinstance(steps, list):
        out['n_steps'] = len(steps)
        for i, st in enumerate(steps):
            if isinstance(st, dict):
                if 'op' in st:
                    out[f'steps[{i}].op'] = st['op']
                args = st.get('args')
                if isinstance(args, dict):
                    for ak, av in args.items():
                        out[f'steps[{i}].args.{ak}'] = av
                elif args is not None:
                    out[f'steps[{i}].args'] = args
            else:
                out[f'steps[{i}]'] = st
    for k in ('output', 'result', 'output_type'):
        if k not in obj:
            continue
        v = obj[k]
        if isinstance(v, dict):
            if 'type' in v:
                out['output.type'] = v['type']
            if 'desc' in v and isinstance(v['desc'], str) and v['desc'].strip():
                out['output.desc'] = v['desc']
            for ak, av in v.items():
                if ak not in ('type', 'desc'):
                    out[f'output.{ak}'] = av
        elif k == 'output_type':
            out['output.type'] = v
        else:
            out['output.type'] = v
    return out


def schema_check(obj, expected=None, ref=None):
    """Return (ok, errors, notes) for canonical IR v0."""
    errs = []
    if not isinstance(obj, dict):
        return False, ['not a JSON object'], []
    if not isinstance(obj.get('intent'), str) or not obj.get('intent').strip():
        errs.append('missing/empty intent (str)')
    steps = obj.get('steps')
    if not isinstance(steps, list):
        errs.append('missing steps (list)')
    else:
        for i, st in enumerate(steps):
            if not isinstance(st, dict):
                errs.append(f'steps[{i}] not object'); continue
            if not isinstance(st.get('op'), str) or not st.get('op').strip():
                errs.append(f'steps[{i}].op missing/not str')
            if not isinstance(st.get('args'), dict):
                errs.append(f'steps[{i}].args missing/not object')
    out = obj.get('output')
    if not isinstance(out, dict):
        errs.append('missing output (object)')
    else:
        t = out.get('type')
        if not isinstance(t, str) or not t.strip():
            errs.append('output.type missing/not str')
        elif t.strip().lower() not in ALLOWED_OUTPUT_TYPES:
            errs.append(f'output.type not in allowed set: {t!r}')
        if not isinstance(out.get('desc'), str):
            errs.append('output.desc missing/not str')
    notes = []
    # ir tag: required if expected/reference carries one
    want_ir = None
    for src in (expected, ref):
        if isinstance(src, dict) and src.get('ir'):
            want_ir = src.get('ir'); break
    if want_ir is not None:
        if obj.get('ir') != want_ir:
            errs.append(f"ir tag expected {want_ir!r}, got {obj.get('ir')!r}")
    elif 'ir' in obj:
        if obj.get('ir') != 'h2.ir.v0':
            errs.append(f"ir tag must be 'h2.ir.v0', got {obj.get('ir')!r}")
    else:
        notes.append('ir tag absent (allowed when expected/reference also omits it)')
    return (len(errs) == 0), errs, notes


def compare_fields(pred_flat, ref_flat):
    """Return per-field list [{field, ok, pred, ref}] over ref_flat keys (excluding n_steps)."""
    out = []
    for f, rv in ref_flat.items():
        if f == 'n_steps':
            continue
        pv = pred_flat.get(f)
        out.append({'field': f, 'ok': bool(norm_eq(pv, rv)), 'pred': pv, 'ref': rv})
    return out


def token_f1(a, b):
    ta = re.findall(r'[a-z0-9_]+|[\u4e00-\u9fff]', C.norm_text(a))
    tb = re.findall(r'[a-z0-9_]+|[\u4e00-\u9fff]', C.norm_text(b))
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    from collections import Counter
    ca, cb = Counter(ta), Counter(tb)
    inter = sum((ca & cb).values())
    if inter == 0:
        return 0.0
    p = inter / sum(ca.values()); r = inter / sum(cb.values())
    return 2 * p * r / (p + r)


def evaluate_variant(rows, preds_by_id, refs_by_id, variant):
    out = []
    for row in rows:
        rid = str(row.get('id'))
        expected = _obj(row.get('expected')) or _obj(row.get('expected_ir')) or _obj(row.get('target'))
        ref = None
        ref_row = refs_by_id.get(rid)
        if ref_row is not None:
            ref = _obj(C.response_of(ref_row))
        if ref is None and row.get('reference') is not None:
            ref = _obj(row.get('reference'))
        pred_row = preds_by_id.get(rid)
        if pred_row is None:
            out.append({'variant': variant, 'id': rid, 'prompt': C.prompt_of(row), 'response': '', 'valid_json': '',
                        'schema_valid': '', 'schema_errors': '', 'intent_pred': '', 'intent_expected': '', 'intent_ok': '',
                        'ops_pred': '', 'ops_expected': '', 'ops_ok': '', 'output_type_pred': '', 'output_type_ok': '',
                        'desc_exact': '', 'desc_token_f1': '', 'fields_total': '', 'fields_ok': '', 'field_acc': '',
                        'exact_ir': '', 'unrun': 1, 'error': 'no prediction for id', 'ref_available': int(ref is not None),
                        'ref_intent_ok': '', 'ref_field_acc': '', 'ref_exact': '', 'basis': ('expected' if expected else ('reference' if ref else 'none'))})
            continue
        resp = C.response_of(pred_row)
        obj, jerr = C.extract_json(resp)
        valid = isinstance(obj, dict)
        if not valid:
            prim = expected if expected is not None else ref
            pflat = flatten_ir(prim) if isinstance(prim, dict) else {}
            nf = len([k for k in pflat if k not in ('output.desc', 'n_steps')])
            out.append({'variant': variant, 'id': rid, 'prompt': C.prompt_of(row), 'response': resp[:2000], 'valid_json': 0,
                        'schema_valid': 0, 'schema_errors': jerr, 'intent_pred': '', 'intent_expected': pflat.get('intent', ''),
                        'intent_ok': 0 if (nf or pflat.get('intent')) else '', 'ops_pred': '',
                        'ops_expected': '|'.join(str(pflat.get(f'steps[{i}].op')) for i in range(int(pflat.get('n_steps', 0) or 0))),
                        'ops_ok': 0 if (pflat.get('n_steps') is not None or any(k.startswith('steps[') for k in pflat)) else '',
                        'output_type_pred': '', 'output_type_ok': 0 if 'output.type' in pflat else '', 'desc_exact': '', 'desc_token_f1': '',
                        'fields_total': nf if nf else '', 'fields_ok': 0 if nf else '', 'field_acc': 0.0 if nf else '', 'exact_ir': 0 if (nf or pflat) else '',
                        'unrun': 0, 'error': jerr,
                        'ref_available': int(ref is not None), 'ref_intent_ok': '', 'ref_field_acc': '', 'ref_exact': '',
                        'basis': ('expected' if expected else ('reference' if ref else 'none')), '_fields': []})
            continue
        sch_ok, sch_errs, sch_notes = schema_check(obj, expected, ref)
        pred_flat = flatten_ir(obj)
        field_detail = []
        # primary comparison basis: expected if available, else reference
        basis = 'expected' if expected is not None else ('reference' if ref is not None else 'none')
        prim = expected if expected is not None else ref
        prim_flat = flatten_ir(prim) if isinstance(prim, dict) else {}
        intent_ok = ''; ops_ok = ''; out_type_ok = ''; fields_total = ''; fields_ok = ''; field_acc = ''; exact_ir = ''
        desc_exact = ''; desc_f1 = ''
        if prim_flat:
            intent_ok = int(norm_eq(pred_flat.get('intent'), prim_flat.get('intent')))
            if 'output.type' in prim_flat:
                out_type_ok = int(norm_eq(pred_flat.get('output.type'), prim_flat.get('output.type')))
            if 'n_steps' in prim_flat or any(k.startswith('steps[') for k in prim_flat):
                p_ops = [pred_flat.get(f'steps[{i}].op') for i in range(int(pred_flat.get('n_steps', 0) or 0))]
                r_ops = [prim_flat.get(f'steps[{i}].op') for i in range(int(prim_flat.get('n_steps', 0) or 0))]
                ops_ok = int(len(p_ops) == len(r_ops) and all(norm_eq(a, b) for a, b in zip(p_ops, r_ops)))
            pf = compare_fields(pred_flat, prim_flat)
            field_detail = pf
            nondesc = [x for x in pf if x['field'] != 'output.desc']
            fields_total = len(nondesc)
            fields_ok = sum(1 for x in nondesc if x['ok'])
            field_acc = C.r4(fields_ok / fields_total) if fields_total else None
            exact_ir = int(sch_ok and fields_ok == fields_total)
            # desc: compare to expected desc if non-empty; else to teacher reference desc (placeholder '' in expected)
            desc_src = prim_flat.get('output.desc')
            if desc_src is None and isinstance(ref, dict):
                desc_ref = (ref.get('output') or {}).get('desc') if isinstance(ref.get('output'), dict) else None
                if isinstance(desc_ref, str) and desc_ref.strip():
                    desc_src = desc_ref
            if desc_src is not None:
                desc_exact = int(norm_eq(pred_flat.get('output.desc'), desc_src))
                desc_f1 = C.r4(token_f1(str(pred_flat.get('output.desc') or ''), str(desc_src)))
        ref_intent_ok = ''; ref_field_acc = ''; ref_exact = ''
        if ref is not None:
            rflat = flatten_ir(ref)
            if rflat:
                ref_intent_ok = int(norm_eq(pred_flat.get('intent'), rflat.get('intent')))
                rpf = compare_fields(pred_flat, rflat)
                rnd = [x for x in rpf if x['field'] != 'output.desc']
                ref_field_acc = C.r4(sum(1 for x in rnd if x['ok']) / len(rnd)) if rnd else None
                ref_exact = int(sum(1 for x in rnd if x['ok']) == len(rnd))
        p_ops_s = '|'.join(str(pred_flat.get(f'steps[{i}].op')) for i in range(int(pred_flat.get('n_steps', 0) or 0)))
        e_ops_s = '|'.join(str(prim_flat.get(f'steps[{i}].op')) for i in range(int(prim_flat.get('n_steps', 0) or 0))) if prim_flat else ''
        out.append({'variant': variant, 'id': rid, 'prompt': C.prompt_of(row), 'response': resp[:2000], 'valid_json': 1,
                    'schema_valid': int(sch_ok), 'schema_errors': '; '.join(sch_errs + sch_notes)[:300],
                    'intent_pred': pred_flat.get('intent', ''), 'intent_expected': prim_flat.get('intent', '') if prim_flat else '',
                    'intent_ok': intent_ok, 'ops_pred': p_ops_s, 'ops_expected': e_ops_s, 'ops_ok': ops_ok,
                    'output_type_pred': pred_flat.get('output.type', ''), 'output_type_ok': out_type_ok,
                    'desc_exact': desc_exact, 'desc_token_f1': desc_f1,
                    'fields_total': fields_total, 'fields_ok': fields_ok, 'field_acc': field_acc,
                    'exact_ir': exact_ir, 'unrun': 0, 'error': '', 'ref_available': int(ref is not None),
                    'ref_intent_ok': ref_intent_ok, 'ref_field_acc': ref_field_acc, 'ref_exact': ref_exact, 'basis': basis,
                    '_fields': field_detail})
    return out


def _acc(rows, field):
    vals = [int(r[field]) for r in rows if r.get(field) not in (None, '')]
    return C.r4(sum(vals) / len(vals)) if vals else None


def summarize(rows_by_variant):
    summary = []
    for variant, rows in rows_by_variant.items():
        n = len(rows)
        unrun = sum(1 for r in rows if r.get('unrun') == 1)
        scored = [r for r in rows if r.get('unrun') == 0]
        exp_scored = [r for r in scored if r.get('basis') == 'expected']
        ref_scored = [r for r in scored if r.get('ref_available') == 1 and r.get('ref_field_acc') not in (None, '')]
        def m(rs, f):
            vals = [int(r[f]) for r in rs if r.get(f) not in (None, '')]
            return C.r4(sum(vals) / len(vals)) if vals else None
        f_total = sum(int(r['fields_total']) for r in scored if r.get('fields_total') not in ('', None))
        f_ok = sum(int(r['fields_ok']) for r in scored if r.get('fields_ok') not in ('', None))
        summary.append({
            'variant': variant, 'n': n, 'n_scored': len(scored), 'n_unrun': unrun,
            'basis_expected_n': len(exp_scored), 'basis_reference_n': len(scored) - len(exp_scored),
            'valid_json_rate': m(scored, 'valid_json'), 'schema_valid_rate': m(scored, 'schema_valid'),
            'intent_acc': m(scored, 'intent_ok'), 'ops_acc': m(scored, 'ops_ok'),
            'output_type_acc': m(scored, 'output_type_ok'),
            'field_acc_micro': C.r4(f_ok / f_total) if f_total else None, 'fields_ok': f_ok, 'fields_total': f_total,
            'exact_ir_acc': m(scored, 'exact_ir'),
            'desc_exact_acc': m([r for r in scored if r.get('desc_exact') not in ('', None)], 'desc_exact'),
            'desc_token_f1_mean': C.r4(sum(float(r['desc_token_f1']) for r in scored if r.get('desc_token_f1') not in ('', None)) / len([r for r in scored if r.get('desc_token_f1') not in ('', None)])) if any(r.get('desc_token_f1') not in ('', None) for r in scored) else None,
            'ref_available_n': len(ref_scored), 'ref_intent_agreement': m(ref_scored, 'ref_intent_ok'),
            'ref_field_acc': C.r4(sum(float(r['ref_field_acc']) for r in ref_scored if r.get('ref_field_acc') not in ('', None)) / len([r for r in ref_scored if r.get('ref_field_acc') not in ('', None)])) if any(r.get('ref_field_acc') not in ('', None) for r in ref_scored) else None,
            'ref_exact_acc': m(ref_scored, 'ref_exact'),
            'status': 'ok' if scored else 'UNRUN',
        })
    return summary


def field_breakdown(rows_by_variant):
    """Per-field accuracy (variant x field) vs primary basis (expected, else reference)."""
    out = []
    for variant, rows in rows_by_variant.items():
        stats = {}
        for r in rows:
            if r.get('unrun') == 1:
                continue
            for f in (r.get('_fields') or []):
                name = f['field']
                if name == 'output.desc':
                    continue
                st = stats.setdefault(name, [0, 0])
                st[0] += 1
                st[1] += int(bool(f['ok']))
        for name in sorted(stats):
            n, ok = stats[name]
            out.append({'variant': variant, 'field': name, 'n': n, 'n_ok': ok, 'acc': C.r4(ok / n) if n else None})
    return out


def run(variants, preds_by_variant, refs_by_id, tasks_path, out_dir, log=print):
    C.ensure_dirs()
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rows = C.read_jsonl(tasks_path)
    log(f'[ir] tasks={tasks_path} n={len(rows)} variants={list(preds_by_variant.keys())}')
    rows_by_variant = {}
    for v in variants:
        rows_by_variant[v] = evaluate_variant(rows, preds_by_variant.get(v, {}), refs_by_id, v)
    rcols = ['variant', 'id', 'prompt', 'response', 'valid_json', 'schema_valid', 'schema_errors', 'intent_pred',
             'intent_expected', 'intent_ok', 'ops_pred', 'ops_expected', 'ops_ok', 'output_type_pred', 'output_type_ok',
             'desc_exact', 'desc_token_f1', 'fields_total', 'fields_ok', 'field_acc', 'exact_ir', 'unrun', 'error',
             'ref_available', 'ref_intent_ok', 'ref_field_acc', 'ref_exact', 'basis']
    all_rows = [r for v in variants for r in rows_by_variant[v]]
    C.write_csv(out_dir / 'ir_rows.csv', rcols, all_rows)
    summary = summarize(rows_by_variant)
    scols = ['variant', 'n', 'n_scored', 'n_unrun', 'basis_expected_n', 'basis_reference_n', 'valid_json_rate',
             'schema_valid_rate', 'intent_acc', 'ops_acc', 'output_type_acc', 'field_acc_micro', 'fields_ok', 'fields_total',
             'exact_ir_acc', 'desc_exact_acc', 'desc_token_f1_mean', 'ref_available_n', 'ref_intent_agreement',
             'ref_field_acc', 'ref_exact_acc', 'status']
    C.write_csv(out_dir / 'ir.csv', scols, summary)
    C.write_csv(out_dir / 'ir_fields.csv', ['variant', 'field', 'n', 'n_ok', 'acc'], field_breakdown(rows_by_variant))
    for s in summary:
        log(f"[ir] {s['variant']}: n={s['n']} valid_json={s['valid_json_rate']} schema={s['schema_valid_rate']} intent={s['intent_acc']} field={s['field_acc_micro']} exact={s['exact_ir_acc']} ref_field={s['ref_field_acc']} status={s['status']}")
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
        print('[ir] UNRUN: no IR eval task file found')
        C.write_csv(Path(args.out_dir) / 'ir.csv', ['variant', 'n', 'status'], [{'variant': v, 'n': 0, 'status': 'UNRUN'} for v in args.variants.split(',')])
        return 0
    vmap = {'tiny_llm': 'baseline', 'tiny_llm_hypercube': 'hypercube', 'tiny_llm_hc_rand': 'break_hypercube'}
    variants = [v for v in args.variants.split(',') if v]
    preds_dir = Path(args.preds_dir)
    preds_by_variant = {}
    refs = {}
    for v in variants:
        if v == 'teacher_qwen4':
            continue
        for cand in (preds_dir / f'{v}.jsonl', preds_dir / f'{vmap.get(v, v)}.jsonl'):
            if cand.exists() and cand.stat().st_size > 0:
                preds_by_variant[v] = {str(r.get('id')): r for r in C.read_jsonl(cand)}
                break
        if v not in preds_by_variant:
            preds_by_variant[v] = {}
    # teacher refs: embedded in task rows (`reference`) or results/eval/teacher_ref/ir.jsonl
    for r in C.read_jsonl(C.TEACHER_REF_DIR / 'ir.jsonl'):
        refs[str(r.get('id'))] = r
    if 'teacher_qwen4' in variants:
        preds_by_variant['teacher_qwen4'] = refs if refs else {}
    run(variants, preds_by_variant, refs, tasks, args.out_dir)
    return 0


if __name__ == '__main__':
    sys.exit(main())