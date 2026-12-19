import csv
# ---- official summary files ----
rows_id = list(csv.DictReader(open('/ship-ai/Hydrogen/h2-hotfixed2/results/eval/identity.csv')))
rows_ir = list(csv.DictReader(open('/ship-ai/Hydrogen/h2-hotfixed2/results/eval/ir.csv')))
rows_cb = list(csv.DictReader(open('/ship-ai/Hydrogen/h2-hotfixed2/results/eval/code_by_set.csv')))
rows_mem = list(csv.DictReader(open('/ship-ai/Hydrogen/h2-hotfixed2/results/eval/memory.csv')))
want = ['tiny_llm_hotfix_base','tiny_llm_hotfix_hc','tiny_llm_hotfix_hc_rand','tiny_llm_hotfix_nomem',
        'tiny_llm_hotfix_hc_rag_off','tiny_llm_hotfix_hc_random_retrieval','tiny_llm_hotfix_hc_summary_compress','tiny_llm_hotfix_hc_broken_compress',
        'h2_base_tiny_llm','h2_base_tiny_llm_hc','h2_base_tiny_llm_hc_rand']
out = []
for r in rows_id:
    if r['variant'] in want and r['category']=='__all__' and r['set'] in ('identity','identity_paraphrase','identity_perturb','dialogue','dialogue_paraphrase'):
        out.append({'eval':'eval-agent-official','variant':r['variant'],'track':'identity_dialogue','set':r['set'],'n':r['n'],
                    'metric':'accuracy','value':r['accuracy'],'normal':r['normal_accuracy'],'refusal':r['refusal_rate'],'source':'results/eval/identity.csv'})
for r in rows_ir:
    if r['variant'] in want and r['set']=='ir':
        for m in ('valid_json_rate','schema_valid_rate','intent_acc','ops_acc','field_acc_micro','exact_ir_acc'):
            out.append({'eval':'eval-agent-official','variant':r['variant'],'track':'ir','set':'ir','n':r['n'],'metric':m,'value':r[m],
                        'normal':'','refusal':'','source':'results/eval/ir.csv'})
for r in rows_cb:
    if r['variant'] in want and r['code_set'] in ('code_promptheldout','code_funcdisjoint','code_paraphrase'):
        for m,src in (('compile_rate','compile_rate'),('n_with_tests','n_with_tests'),('test_pass_rate','test_pass_rate'),('unit_test_acc_micro','unit_test_acc_micro'),('tests_passed_total','tests_passed_total'),('tests_total','tests_total')):
            out.append({'eval':'eval-agent-official','variant':r['variant'],'track':'code','set':r['code_set'],'n':r['n'],'metric':m,'value':r[src],
                        'normal':'','refusal':'','source':'results/eval/code_by_set.csv'})
for r in rows_mem:
    if r['variant'] in want and r['kind']=='__all__':
        for m in ('json_valid_rate','selection_exact_rate','selection_hit_rate','answer_all_rate','answer_coverage_mean','required_all_rate','required_coverage_mean'):
            out.append({'eval':'eval-agent-official','variant':r['variant'],'track':'memory','set':'memory','n':r['n'],'metric':m,'value':r[m],
                        'normal':'','refusal':'','source':'results/eval/memory.csv'})
fields=['eval','variant','track','set','n','metric','value','normal','refusal','source']
with open('../results/llm/v4_official_eval_summary.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(out)
print('official rows',len(out))
