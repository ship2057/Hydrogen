#!/usr/bin/env python3
"""Balanced-scorecard for H2-hotfixed3: per-bucket thresholds + selection rules (lead authoritative; llm pre-registered reported in parallel)."""
import argparse, csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C


THRESH = {
    'dialogue': 'dialogue_overall >= 0.75 (n=112, inclusive)',
    'ir': 'ir_valid >= 0.92 AND ir_intent >= 0.65 (n=179, both inclusive)',
    'code_ph': 'compile > 0.50 AND pass_all > 0.10 (n=200; pass_all = #tasks with ALL tests passing / 200, i.e. >20/200; tested_pass also reported)',
    'fd': 'pass_all > 0 (primary = exec-renamed pass_all over n=150, i.e. >=1 task all-pass; raw pass_all also reported; prompt-renamed probes supplement)',
    'memory': 'memory_any > 0 where memory_any = max(json_valid_rate, selection_hit_rate, answer_all_rate, required_all_rate) from memory.csv __all__ (json/selection/answer over retrieval n=55; required_all over compression n=55; n=110 total)',
    'identity': 'SEPARATE — excluded from Balanced selection; v4 hc_rand 0cfd5fe1 retained identity-target (frozen 87.69 strict + Go 87.69); Balanced own identity reported separately, no 87 claim',
}


def rows(D, n):
    p = D / n
    return list(csv.DictReader(open(p, encoding='utf-8'))) if p.exists() else []


def fnum(x):
    try:
        return float(x) if x not in ('', None) else None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default=str(C.EVAL_OUT))
    args = ap.parse_args()
    D = Path(args.out_dir)
    man = json.loads((D / 'manifest.json').read_text(encoding='utf-8')) if (D / 'manifest.json').exists() else {}
    ib = rows(D, 'identity_by_set.csv'); irc = rows(D, 'ir.csv'); cset = rows(D, 'code_by_set.csv'); mem = rows(D, 'memory.csv')
    specs = man.get('variant_specs') or []
    v5 = [v['name'] for v in specs if str(v.get('model', '')).startswith('models/tinyllm_hotfix3_') and v.get('group') == 'hotfix']
    retained = [v['name'] for v in specs if v.get('group') == 'identity_retained']
    ablations = [v['name'] for v in specs if v.get('group') == 'ablation']
    h2b = [v['name'] for v in specs if v.get('group') == 'h2_baseline']
    def g(pairs, v, **kw):
        for r in pairs:
            if r.get('variant') == v and all(str(r.get(k, '')) == str(val) for k, val in kw.items()): return r
        return {}
    cand = []
    for v in v5 + retained + h2b:
        ident = g(ib, v, set='identity'); dlg = g(ib, v, set='dialogue'); ir = g(irc, v, set='ir')
        ph = g(cset, v, code_set='code_promptheldout'); fd = g(cset, v, code_set='code_funcdisjoint')
        phr = g(cset, v, code_set='code_promptheldout_renamed'); fdr = g(cset, v, code_set='code_funcdisjoint_renamed')
        m = g(mem, v, kind='__all__'); mret = g(mem, v, kind_raw='retrieval'); mcomp = g(mem, v, kind_raw='compression')
        rec = {
            'variant': v, 'group': 'balanced_candidate' if v in v5 else ('identity_retained_v4' if v in retained else 'h2_baseline'),
            'identity_strict': fnum(ident.get('accuracy')), 'identity_loose': fnum(ident.get('accuracy_loose')), 'identity_must_refuse': fnum(ident.get('refusal_rate')),
            'identity_paraphrase': fnum(g(ib, v, set='identity_paraphrase').get('accuracy')), 'identity_perturb': fnum(g(ib, v, set='identity_perturb').get('accuracy')),
            'dialogue': fnum(dlg.get('accuracy')), 'dialogue_paraphrase': fnum(g(ib, v, set='dialogue_paraphrase').get('accuracy')),
            'ir_valid': fnum(ir.get('valid_json_rate')), 'ir_intent': fnum(ir.get('intent_acc')), 'ir_field': fnum(ir.get('field_acc_micro')),
            'code_ph_compile': fnum(ph.get('compile_rate')), 'code_ph_pass_all': fnum(ph.get('pass_all_rate')), 'code_ph_tested_pass': fnum(ph.get('test_pass_rate')), 'code_ph_unit_micro': fnum(ph.get('unit_test_acc_micro')),
            'code_ph_renamed_compile': fnum(phr.get('compile_rate')), 'code_ph_renamed_pass_all': fnum(phr.get('pass_all_rate')),
            'code_ph_exec_pass_all': fnum(ph.get('pass_all_rate_exec_rename')), 'code_ph_exec_rescued_n': fnum(ph.get('exec_rename_rescued_n')),
            'code_fd_raw_compile': fnum(fd.get('compile_rate')), 'code_fd_raw_pass_all': fnum(fd.get('pass_all_rate')), 'code_fd_raw_tested_pass': fnum(fd.get('test_pass_rate')),
            'code_fd_exec_compile': fnum(fd.get('compile_rate')), 'code_fd_exec_pass_all': fnum(fd.get('pass_all_rate_exec_rename')), 'code_fd_exec_rescued_n': fnum(fd.get('exec_rename_rescued_n')),
            'code_fd_renamed_raw_pass_all': fnum(fdr.get('pass_all_rate')), 'code_fd_renamed_exec_pass_all': fnum(fdr.get('pass_all_rate_exec_rename')),
            'memory_json_valid': fnum(m.get('json_valid_rate')), 'memory_selection_exact': fnum(m.get('selection_exact_rate')), 'memory_selection_hit': fnum(m.get('selection_hit_rate')),
            'memory_answer_all': fnum(m.get('answer_all_rate')), 'memory_required_all': fnum(m.get('required_all_rate')), 'memory_required_coverage': fnum(m.get('required_coverage_mean')),
            'memory_retrieval_answer_all': fnum(mret.get('answer_all_rate')), 'memory_compression_required_all': fnum(mcomp.get('required_all_rate')),
        }
        rec['memory_any'] = max([x for x in (rec['memory_json_valid'], rec['memory_selection_hit'], rec['memory_answer_all'], rec['memory_required_all']) if x is not None], default=0.0)
        rec['dialogue_pass_ge75'] = bool(rec['dialogue'] is not None and rec['dialogue'] >= 0.75)
        rec['ir_pass_ge92_ge65'] = bool(rec['ir_valid'] is not None and rec['ir_valid'] >= 0.92 and rec['ir_intent'] is not None and rec['ir_intent'] >= 0.65)
        rec['code_ph_pass_gt50_gt10'] = bool(rec['code_ph_compile'] is not None and rec['code_ph_compile'] > 0.50 and rec['code_ph_pass_all'] is not None and rec['code_ph_pass_all'] > 0.10)
        rec['fd_pass_gt0_exec'] = bool(rec['code_fd_exec_pass_all'] is not None and rec['code_fd_exec_pass_all'] > 0)
        rec['fd_pass_gt0_raw'] = bool(rec['code_fd_raw_pass_all'] is not None and rec['code_fd_raw_pass_all'] > 0)
        rec['memory_pass_gt0'] = bool(rec['memory_any'] > 0)
        # lead authoritative rule: (1) buckets_passed, (2) complex_composite = mean(IR_valid, IR_intent, PH_pass_all, dialogue, memory_any)
        comp_parts = [rec['ir_valid'], rec['ir_intent'], rec['code_ph_pass_all'], rec['dialogue'], rec['memory_any']]
        if all(x is not None for x in comp_parts):
            rec['complex_composite'] = round(sum(comp_parts) / 5.0, 6)
        else:
            rec['complex_composite'] = None
        # llm pre-registered composite (parallel sensitivity only): 0.30*IR + 0.30*Code + 0.20*Memory + 0.20*Dialogue
        ir_score = None
        if None not in (rec['ir_valid'], rec['ir_intent'], rec['ir_field']):
            ir_score = round(0.4 * rec['ir_valid'] + 0.4 * rec['ir_intent'] + 0.2 * rec['ir_field'], 6)
        def code_score(fdpass):
            if None in (rec['code_ph_compile'], rec['code_ph_pass_all'], fdpass): return None
            return round(0.4 * rec['code_ph_compile'] + 0.3 * rec['code_ph_pass_all'] + 0.3 * fdpass, 6)
        mem_score = None
        if None not in (rec['memory_retrieval_answer_all'], rec['memory_compression_required_all']):
            mem_score = round(0.5 * rec['memory_retrieval_answer_all'] + 0.5 * rec['memory_compression_required_all'], 6)
        def llm_comp(cs):
            if None in (ir_score, cs, mem_score, rec['dialogue']): return None
            return round(0.30 * ir_score + 0.30 * cs + 0.20 * mem_score + 0.20 * rec['dialogue'], 6)
        rec['llm_ir_score'] = ir_score; rec['llm_code_score_raw'] = code_score(rec['code_fd_raw_pass_all']); rec['llm_code_score_exec'] = code_score(rec['code_fd_exec_pass_all']); rec['llm_memory_score'] = mem_score
        rec['llm_prereg_composite_raw'] = llm_comp(rec['llm_code_score_raw']); rec['llm_prereg_composite_exec'] = llm_comp(rec['llm_code_score_exec'])
        if rec['group'] == 'balanced_candidate':
            rec['balanced_buckets_passed'] = sum(int(rec[k]) for k in ('dialogue_pass_ge75', 'ir_pass_ge92_ge65', 'code_ph_pass_gt50_gt10', 'fd_pass_gt0_exec', 'memory_pass_gt0'))
            rec['balanced_pass_all5'] = bool(rec['balanced_buckets_passed'] == 5)
        cand.append(rec)
    v5rows = [r for r in cand if r['group'] == 'balanced_candidate']
    order_idx = {'tiny_llm_hotfix_base': 0, 'tiny_llm_hotfix_hc': 1, 'tiny_llm_hotfix_hc_rand': 2, 'tiny_llm_hotfix_nomem': 3}
    def _neg(x, d=-1.0):
        return d if x is None else -float(x)
    # AUTHORITATIVE (lead resolution 07:46Z): llm-agent 07:40Z pre-registered weighted formula; raw code used for selection
    auth_rank = sorted(v5rows, key=lambda r: (_neg(r.get('llm_prereg_composite_raw')), _neg(r.get('llm_ir_score')), _neg(r.get('llm_code_score_raw')), _neg(r.get('dialogue')), order_idx.get(r['variant'], 9)))
    auth_rank_exec = sorted(v5rows, key=lambda r: (_neg(r.get('llm_prereg_composite_exec')), _neg(r.get('llm_ir_score')), _neg(r.get('llm_code_score_exec')), _neg(r.get('dialogue')), order_idx.get(r['variant'], 9)))
    # SENSITIVITY ONLY (lead 07:43Z bucket-first rule)
    sens_rank = sorted(v5rows, key=lambda r: (r.get('balanced_buckets_passed') or 0, r.get('complex_composite') if r.get('complex_composite') is not None else -1, r['variant']), reverse=True)
    auth_main = auth_rank[0]['variant'] if auth_rank else None
    auth_main_exec = auth_rank_exec[0]['variant'] if auth_rank_exec else None
    sens_main = sens_rank[0]['variant'] if sens_rank else None
    for i, r in enumerate(auth_rank): r['authoritative_rank'] = i + 1; r['composite_raw'] = r.get('llm_prereg_composite_raw'); r['composite_exec'] = r.get('llm_prereg_composite_exec')
    for i, r in enumerate(sens_rank): r['sensitivity_rank_lead_bucket'] = i + 1
    lead_rank = sens_rank; llm_rank = auth_rank; llm_rank_exec = auth_rank_exec
    abl = []
    for v in ablations:
        ident = g(ib, v, set='identity'); dlg = g(ib, v, set='dialogue'); ir = g(irc, v, set='ir')
        ph = g(cset, v, code_set='code_promptheldout'); fd = g(cset, v, code_set='code_funcdisjoint'); m = g(mem, v, kind='__all__')
        abl.append({'variant': v, 'identity_strict': fnum(ident.get('accuracy')), 'identity_must_refuse': fnum(ident.get('refusal_rate')), 'dialogue': fnum(dlg.get('accuracy')),
                    'ir_valid': fnum(ir.get('valid_json_rate')), 'ir_intent': fnum(ir.get('intent_acc')), 'code_ph_compile': fnum(ph.get('compile_rate')),
                    'code_ph_pass_all': fnum(ph.get('pass_all_rate')), 'code_fd_exec_pass_all': fnum(fd.get('pass_all_rate_exec_rename')),
                    'memory_json_valid': fnum(m.get('json_valid_rate')), 'memory_required_all': fnum(m.get('required_all_rate'))})
    out = {'schema': 'hydrogen_h2_hotfixed3_balanced_scorecard_v1', 'generated_at': C.now(),
           'thresholds': THRESH,
           'selection_rule_authoritative': {'source': 'lead resolution 07:46Z + 08:50Z candidate clarification: llm-agent 07:40Z pre-registered weighted formula is AUTHORITATIVE; lead 07:43Z bucket-first rule is sensitivity only',
                                            'rule': 'identity excluded; among v5 {base,hc,hc_rand,nomem}: composite_raw = 0.30*IR_score + 0.30*Code_score + 0.20*Memory_score + 0.20*Dialogue_score; IR_score=0.4*valid_json+0.4*intent+0.2*field_acc_micro; Code_score=0.4*PH_compile+0.3*PH_pass_all+0.3*FD_pass_all (raw); Memory_score=0.5*retrieval_answer_all+0.5*compression_required_all; Dialogue=dialogue_acc(112); tie-break composite, IR, Code, Dialogue, order base,hc,hc_rand,nomem; +exec composite reported separately and NEVER used for selection',
                                            'candidates': ['tiny_llm_hotfix_base', 'tiny_llm_hotfix_hc', 'tiny_llm_hotfix_hc_rand'], 'nomem_excluded': 'tiny_llm_hotfix_nomem = no-memory ablation only; excluded from Balanced release selection by design (Balanced requires RAG/memory); reported as ablation even though its proxy score can be high',
                                            'selected': auth_main, 'selected_if_exec_composite': auth_main_exec, 'exec_would_change_selection': bool(auth_main_exec != auth_main)},
           'rule_history': ['candidates initially described as {base,hc,hc_rand,nomem} in earlier messages', 'lead 08:50Z before official scorecard: Balanced release candidates = v5 base/hc/hc_rand (RAG-on); nomem = no-memory ablation only, excluded from release selection (Balanced requires RAG/memory); pre-reg formula unchanged', 'SCORING BUG found and fixed 09:07Z before freeze: code_by_set.pass_all_rate was 0.0 for tests-list rows due to string/int compare (task_pass 1-str vs int 1) while test_pass_rate and n_pass_all were correct (PH 197/200=0.985 base/hc, 199/200=0.995 hc_rand); code_by_set regenerated from code_rows and run_eval fixed. With PH pass_all=test_pass_rate (0.985 base/hc, 0.995 hc_rand), FD raw pass_all=0, and Memory_score=0 (RAG-on all 0, defined not None): composite hc 0.6101 > base 0.5970 > hc_rand 0.5901 -> Balanced = hc 08c9401a; lead-bucket sensitivity also hc; rules_agree=true. Earlier 09:05Z scorecard (base vs hc) was computed on buggy PH pass_all=0 and Memory_score None/unrankable and is SUPERSEDED; no rule change - only bug fix (lead 09:07Z directive).'],
           'rules_agree': bool(auth_main == sens_main),
           'authoritative_ranking': [(r['variant'], r.get('composite_raw')) for r in auth_rank],
           'authoritative_ranking_exec_fd': [(r['variant'], r.get('composite_exec')) for r in auth_rank_exec],
           'lead_bucket_sensitivity_ranking': [(r['variant'], r.get('balanced_buckets_passed'), r.get('complex_composite')) for r in sens_rank],
           'suggested_balanced_main': auth_main, 'selected_balanced_main': auth_main,
           'suggested_balanced_main_lead_bucket_sensitivity': sens_main, 'suggested_balanced_main_llm_formula': auth_main,
           'variants': cand, 'ablations': abl}
    (D / 'balanced_scorecard.json').write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    cols = ['variant', 'group', 'identity_strict', 'identity_loose', 'identity_must_refuse', 'identity_paraphrase', 'identity_perturb', 'dialogue', 'dialogue_paraphrase',
            'ir_valid', 'ir_intent', 'ir_field', 'code_ph_compile', 'code_ph_pass_all', 'code_ph_tested_pass', 'code_ph_unit_micro', 'code_ph_renamed_compile', 'code_ph_renamed_pass_all',
            'code_fd_raw_compile', 'code_fd_raw_pass_all', 'code_fd_raw_tested_pass', 'code_fd_exec_pass_all', 'code_fd_exec_rescued_n', 'code_fd_renamed_raw_pass_all', 'code_fd_renamed_exec_pass_all',
            'code_ph_exec_pass_all', 'code_ph_exec_rescued_n', 'memory_json_valid', 'memory_selection_exact', 'memory_selection_hit', 'memory_answer_all', 'memory_required_all', 'memory_required_coverage', 'memory_any',
            'memory_retrieval_answer_all', 'memory_compression_required_all', 'llm_ir_score', 'llm_code_score_raw', 'llm_code_score_exec', 'llm_memory_score', 'llm_prereg_composite_raw', 'llm_prereg_composite_exec',
            'dialogue_pass_ge75', 'ir_pass_ge92_ge65', 'code_ph_pass_gt50_gt10', 'fd_pass_gt0_exec', 'fd_pass_gt0_raw', 'memory_pass_gt0', 'balanced_buckets_passed', 'balanced_pass_all5', 'complex_composite', 'composite_raw', 'composite_exec', 'authoritative_rank', 'sensitivity_rank_lead_bucket']
    with open(D / 'balanced_scorecard.csv', 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore'); w.writeheader(); w.writerows(cand)
    print('[scorecard] AUTHORITATIVE pre-reg formula ranking:', out['authoritative_ranking'], '| selected:', auth_main, '| exec would change:', out['selection_rule_authoritative']['exec_would_change_selection'])
    print('[scorecard] lead-bucket sensitivity ranking:', out['lead_bucket_sensitivity_ranking'], '| selected:', sens_main, '| rules agree:', out['rules_agree'])
    return 0


if __name__ == '__main__':
    sys.exit(main())