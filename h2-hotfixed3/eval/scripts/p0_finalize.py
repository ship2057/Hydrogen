#!/usr/bin/env python3
"""Finalize P0 (H2-hotfixed2): score existing Python max_new 96/160 preds strict (eval_lib), mark Go paused, add round-1 Go runtime reference (max_new=64) rescored strictly with eval_lib."""
import csv, json, shutil, sys, time
from pathlib import Path
ROOT = Path('/ship-ai/Hydrogen/h2-hotfixed2')
EV = ROOT / 'results/eval'; RT = ROOT / 'results/runtime'
sys.path.insert(0, str(ROOT / 'infer/scripts'))
from eval_lib import eval_identity as ELI, eval_common as ELC

# move aborted partial go preds
gp = RT / 'p0_go_preds'; ab = gp / 'aborted_partial'; ab.mkdir(parents=True, exist_ok=True)
moved = []
for p in sorted(gp.glob('go_*.jsonl')) + sorted(gp.glob('go_*.summary.json')):
    if p.is_file():
        dst = ab / p.name; shutil.move(str(p), str(dst)); moved.append(p.name)
print('moved partial go files:', moved)

rep = json.loads((EV / 'p0_strict_maxnew.json').read_text(encoding='utf-8'))
for r in rep['go_runs']:
    r['ok'] = False; r['status'] = 'PAUSED/UNRUN'; r['error'] = 'Go h2cli run aborted mid-batch by lead pause (05:49Z, teacher data bottleneck); partial rows moved to results/runtime/p0_go_preds/aborted_partial/; to be rerun after 06:20Z'
rep['go_status'] = 'PAUSED (lead: no heavy h2cli until after data freeze ~06:20Z); Python strict@96/160 complete'

# round-1 Go runtime reference (max_new=64) rescored strictly with eval_lib from raw rows
r1 = {}
rows_file = RT / 'hotfix_identity_rows.jsonl'
if rows_file.exists():
    raw = ELC.read_jsonl(rows_file)
    ev = json.loads((RT / 'eval_summary.json').read_text(encoding='utf-8'))
    conds = ev.get('conditions', {})
    tasks = ELC.read_jsonl(ROOT / 'data/eval/identity_eval.jsonl')
    byv = {}
    for r in raw: byv.setdefault(r.get('variant'), []).append(r)
    mapping = {'identity_rag_on': ('hotfix_rag_on', 'tinyllm_hotfix_hc.h2m'), 'identity_rag_off': ('hotfix_rag_off', 'tinyllm_hotfix_hc.h2m'), 'identity_nomem': ('hotfix_nomem', 'tinyllm_hotfix_nomem.h2m'), 'identity_random': ('hotfix_random', 'tinyllm_hotfix_hc.h2m'), 'identity_summary': ('hotfix_summary', 'tinyllm_hotfix_hc.h2m'), 'identity_broken': ('hotfix_broken', 'tinyllm_hotfix_hc.h2m')}
    for cname, (vname, mfile) in mapping.items():
        prs = byv.get(vname) or []
        if not prs: continue
        preds = {str(x['id']): x for x in prs}
        res = ELI.evaluate_variant(tasks, preds, {}, cname)
        summ = ELI.summarize({cname: res})
        allr = next((s for s in summ if s['category'] == '__all__'), {})
        must = [x for x in res if x['must_refuse']]; norm = [x for x in res if not x['must_refuse']]
        def acc(rs):
            rs = [x for x in rs if x['correct'] != '' and x['unrun'] == 0]
            return round(sum(int(x['correct']) for x in rs) / len(rs), 4) if rs else None
        cinfo = conds.get(cname, {})
        r1[cname] = {'engine': 'go_h2cli', 'variant': vname, 'model_file': f'models/{mfile}', 'max_new': cinfo.get('max_new'), 'rag_on': cinfo.get('rag_on'),
                     'n_rows': len(prs), 'strict_overall': allr.get('accuracy'), 'strict_must_refuse': acc(must), 'strict_nonrefusal': acc(norm),
                     'reported_round1_accuracy': cinfo.get('accuracy'), 'rescore_matches_round1': allr.get('accuracy') == cinfo.get('accuracy'),
                     'wall_ms_total': cinfo.get('wall_ms_total'), 'mean_wall_ms_per_prompt': round(cinfo.get('wall_ms_total', 0) / max(1, len(prs)), 1) if cinfo.get('wall_ms_total') else None}
rep['round1_go_runtime_reference'] = {'note': 'round-1 frozen Go h2cli runtime identity rows in results/runtime (max_new=64, threads=8); independently rescored here with strict eval_lib', 'runs': r1}

# rewrite csv
cols = ['engine', 'variant', 'model_file', 'model_file_sha256', 'max_new', 'rag', 'n', 'n_scored', 'n_unrun', 'strict_overall', 'strict_must_refuse', 'strict_nonrefusal',
        'false_refusal_rate', 'acc_identity', 'acc_provenance', 'acc_boundary', 'acc_refusal', 'n_must_refuse_correct', 'n_must_refuse', 'n_normal_correct', 'n_normal',
        'wall_s', 'mean_ms_per_prompt', 'go_ms_total_mean', 'go_ms_total_p50', 'go_ms_total_p95', 'go_ms_total_max', 'pred_file', 'ok', 'status', 'error']
allrecs = rep['python_runs'] + rep['go_runs']
with open(EV / 'p0_strict_maxnew.csv', 'w', encoding='utf-8', newline='') as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore'); w.writeheader(); w.writerows(allrecs)
# runtime P0 files
rt_rep = {'schema': 'hydrogen_h2_hotfixed2_p0_go_strict_maxnew_v1', 'generated_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
          'status': 'PAUSED/UNRUN for new max_new 96/160 Go runs (lead pause 05:49Z; partial rows aborted_partial/); round-1 Go runtime reference rescored strictly below (max_new=64)',
          'go_runs_paused': rep['go_runs'], 'round1_go_runtime_reference': rep['round1_go_runtime_reference']}
(RT / 'p0_go_strict_maxnew.json').write_text(json.dumps(rt_rep, ensure_ascii=False, indent=2), encoding='utf-8')
with open(RT / 'p0_go_strict_maxnew.csv', 'w', encoding='utf-8', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['condition', 'variant', 'model_file', 'max_new', 'rag_on', 'n_rows', 'strict_overall', 'strict_must_refuse', 'strict_nonrefusal', 'reported_round1_accuracy', 'rescore_matches_round1', 'wall_ms_total', 'mean_wall_ms_per_prompt'], extrasaction='ignore'); w.writeheader(); w.writerows(r1.values())
rep['go_runs_summary'] = {'status': 'PAUSED/UNRUN', 'partial_rows_dir': 'results/runtime/p0_go_preds/aborted_partial/'}
(EV / 'p0_strict_maxnew.json').write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding='utf-8')
print('P0 finalized. round1 go rescore:', json.dumps({k: (v['strict_overall'], v['reported_round1_accuracy'], v['rescore_matches_round1'], v['max_new']) for k, v in r1.items()}, ensure_ascii=False))
for r in rep['python_runs']:
    print(f"PY {r['variant']:8s} mn={r['max_new']:3d} strict={r['strict_overall']} must={r['strict_must_refuse']} nonref={r['strict_nonrefusal']} wall={r['wall_s']}s")