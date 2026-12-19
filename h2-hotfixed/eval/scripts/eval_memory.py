#!/usr/bin/env python3
"""Memory/RAG eval for H2-hotfixed: data/eval/memory_eval.jsonl (kind retrieval|compression).

retrieval rows: prompt contains memory entries + question; model must output JSON {"selected":[ids],"answer":...};
  metrics: valid_json, selection_exact (set(selected)==set(gold_ids)), selection_hit (gold subset of selected),
  precision, answer_contains_all / coverage (gold answer tokens present in `answer`).
compression rows: prompt asks for an extractive summary keeping IDs/numbers; metrics: required_tokens_all / coverage.
"""
import argparse, csv, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C


def norm(s):
    return C.strip_punct(str(s or ''))


def contains_any(hay, needles):
    h = norm(hay)
    return [n for n in needles if norm(n) and norm(n) in h]


def eval_rows(rows, preds_by_id, variant):
    out = []
    for r in rows:
        rid = str(r.get('id')); kind = r.get('kind', '')
        pr = preds_by_id.get(rid)
        rec = {'variant': variant, 'id': rid, 'kind': kind, 'prompt': (r.get('prompt') or '')[:300], 'response': '', 'valid_json': '',
               'selected': '', 'selection_exact': '', 'selection_hit': '', 'precision': '', 'answer_contains_all': '',
               'answer_coverage': '', 'required_all': '', 'required_coverage': '', 'missing': '', 'unrun': 0, 'error': ''}
        if pr is None:
            rec['unrun'] = 1; rec['error'] = 'no prediction'; out.append(rec); continue
        resp = C.response_of(pr)
        rec['response'] = resp[:1500]
        if kind == 'retrieval':
            obj, jerr = C.extract_json(resp)
            if not isinstance(obj, dict):
                rec.update({'valid_json': 0, 'selection_exact': 0, 'selection_hit': 0, 'precision': 0.0, 'answer_contains_all': 0, 'answer_coverage': 0.0, 'error': jerr})
                out.append(rec); continue
            sel = obj.get('selected')
            sel = sel if isinstance(sel, list) else []
            sel = [str(x) for x in sel]
            gold = [str(x) for x in (r.get('gold_ids') or [])]
            ans = str(obj.get('answer', ''))
            inter = len(set(sel) & set(gold))
            rec['valid_json'] = 1; rec['selected'] = '|'.join(sel)
            rec['selection_exact'] = int(set(sel) == set(gold))
            rec['selection_hit'] = int(len(gold) > 0 and set(gold).issubset(set(sel)))
            rec['precision'] = round(inter / len(sel), 4) if sel else 0.0
            need = r.get('answer_contains') or []
            got = contains_any(ans, need)
            rec['answer_contains_all'] = int(len(got) == len(need)) if need else ''
            rec['answer_coverage'] = round(len(got) / len(need), 4) if need else ''
            rec['missing'] = '|'.join([n for n in need if n not in got])[:120]
        else:  # compression
            need = r.get('required_tokens') or r.get('answer_contains') or []
            got = contains_any(resp, need)
            rec['required_all'] = int(len(got) == len(need)) if need else ''
            rec['required_coverage'] = round(len(got) / len(need), 4) if need else ''
            rec['missing'] = '|'.join([n for n in need if n not in got])[:120]
        out.append(rec)
    return out


def summarize(rows, variants):
    out = []
    for v in variants:
        vr = [r for r in rows if r['variant'] == v]
        for kind in ('retrieval', 'compression', '__all__'):
            sub = vr if kind == '__all__' else [r for r in vr if r['kind'] == kind]
            sc = [r for r in sub if r.get('unrun') == 0]
            if not sub:
                continue
            def rate(f, rs=None):
                rs = sc if rs is None else rs
                vals = [int(r[f]) for r in rs if r.get(f) not in ('', None)]
                return round(sum(vals) / len(vals), 4) if vals else None
            def meanf(f, rs=None):
                rs = sc if rs is None else rs
                vals = [float(r[f]) for r in rs if r.get(f) not in ('', None)]
                return round(sum(vals) / len(vals), 4) if vals else None
            out.append({'variant': v, 'kind': kind, 'n': len(sub), 'n_scored': len(sc),
                        'json_valid_rate': rate('valid_json', [r for r in sc if r['kind'] == 'retrieval']) if kind in ('retrieval', '__all__') else None,
                        'selection_exact_rate': rate('selection_exact'), 'selection_hit_rate': rate('selection_hit'), 'precision_mean': meanf('precision'),
                        'answer_all_rate': rate('answer_contains_all'), 'answer_coverage_mean': meanf('answer_coverage'),
                        'required_all_rate': rate('required_all'), 'required_coverage_mean': meanf('required_coverage'),
                        'status': 'ok' if sc else 'UNRUN'})
    return out


def run(variants, preds_by_variant, rows, out_dir, log=print):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for v in variants:
        all_rows += eval_rows(rows, preds_by_variant.get(v, {}), v)
    cols = ['variant', 'id', 'kind', 'prompt', 'response', 'valid_json', 'selected', 'selection_exact', 'selection_hit', 'precision',
            'answer_contains_all', 'answer_coverage', 'required_all', 'required_coverage', 'missing', 'unrun', 'error']
    C.write_csv(out_dir / 'memory_rows.csv', cols, all_rows)
    summary = summarize(all_rows, variants)
    scols = ['variant', 'kind', 'n', 'n_scored', 'json_valid_rate', 'selection_exact_rate', 'selection_hit_rate', 'precision_mean',
             'answer_all_rate', 'answer_coverage_mean', 'required_all_rate', 'required_coverage_mean', 'status']
    C.write_csv(out_dir / 'memory.csv', scols, summary)
    for s in summary:
        if s['kind'] == '__all__':
            log(f"[memory] {s['variant']}: n={s['n']} json={s['json_valid_rate']} sel_exact={s['selection_exact_rate']} sel_hit={s['selection_hit_rate']} answer_all={s['answer_all_rate']} req_all={s['required_all_rate']} status={s['status']}")
    return summary, all_rows


if __name__ == '__main__':
    print('module: use run() from eval orchestrator')