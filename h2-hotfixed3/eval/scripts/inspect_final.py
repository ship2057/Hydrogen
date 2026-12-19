import csv, json
from pathlib import Path
R = Path('/ship-ai/Hydrogen/h2-hotfixed/results/eval')
def rd(n): return list(csv.DictReader(open(R/n, encoding='utf-8')))
print('== identity_by_set selected sets')
for r in rd('identity_by_set.csv'):
    if r['set'] in ('identity','dialogue','identity_paraphrase','dialogue_paraphrase','identity_perturb'):
        print(r['variant'].ljust(34), r['set'].ljust(20), 'n=', r['n'], 'acc=', r['accuracy'], 'refusal=', r['refusal_rate'], 'false=', r['false_refusal_rate'])
print('== IR primary')
for r in rd('ir.csv'):
    if r['set'] == 'ir': print(r['variant'].ljust(34), 'n=', r['n_scored'], 'json=', r['valid_json_rate'], 'intent=', r['intent_acc'], 'field=', r['field_acc_micro'], 'exact=', r['exact_ir_acc'])
print('== code.csv')
for r in rd('code.csv'):
    print(r['variant'].ljust(30), 'n=', r['n_scored'], 'compile=', r['compile_rate'], 'test=', r['test_pass_rate'], 'micro=', r['unit_test_acc_micro'], 'tests=', r['tests_passed_total'], '/', r['tests_total'])
print('== code_by_set')
for r in rd('code_by_set.csv'):
    if r['variant'].startswith('tiny_llm_hotfix') or r['variant'] in ('h2_base_tiny_llm_hc','reference_solution'):
        print(r['variant'].ljust(30), r['code_set'].ljust(20), 'n=', r['n'], 'compile=', r['compile_rate'], 'test=', r['test_pass_rate'])
print('== memory __all__')
for r in rd('memory.csv'):
    if r['kind'] == '__all__': print(r['variant'].ljust(34), 'n=', r['n_scored'], 'json=', r['json_valid_rate'], 'sel_exact=', r['selection_exact_rate'], 'sel_hit=', r['selection_hit_rate'], 'ans_all=', r['answer_all_rate'], 'req_all=', r['required_all_rate'])
print('== rows model sha sample')
for f, vs in (('identity_rows.csv', ('tiny_llm_hotfix_base','tiny_llm_hotfix_hc','tiny_llm_hotfix_hc_rand','tiny_llm_hotfix_nomem','h2_base_tiny_llm')),):
    for v in vs:
        r = next((x for x in rd(f) if x['variant'] == v), None)
        print(f, v, (r or {}).get('model_file_sha256'))
pi = json.load(open(R/'preds/INDEX.json', encoding='utf-8'))
print('== preds INDEX variants:', list(pi['preds'].keys()))
print('base preds sha:', {t: pi['preds']['tiny_llm_hotfix_base'][t]['model_file_sha256'][:16] for t in list(pi['preds']['tiny_llm_hotfix_base'])[:3]})
print('== run log tail:', open(R/'run_final3.log', encoding='utf-8').read().splitlines()[-3:])
print('== manifest tracks:', {k: v.get('status') for k, v in json.load(open(R/'manifest.json', encoding='utf-8')).get('tracks', {}).items()})