import csv, json, sys
from pathlib import Path
sys.path.insert(0, '/ship-ai/Hydrogen/h2-hotfixed3/eval/scripts')
import eval_common as C
D = C.EVAL_OUT
rows = list(csv.DictReader(open(D / 'code_rows.csv', encoding='utf-8')))
crows = rows
names = []
for r in crows:
    v = r['variant']
    if v not in names and v != 'reference_solution': names.append(v)
out_rows = []
for v in names + ['reference_solution']:
    for st in sorted({r.get('code_set','') for r in crows}):
        sub = [r for r in crows if r['variant'] == v and r.get('code_set','') == st and r.get('unrun') == '0' and r.get('compile_ok') not in ('', None)]
        if not sub: continue
        tr = [r for r in sub if r.get('test_mode') in ('tests', 'test_code') and r.get('task_pass') not in ('', None)]
        exec_pass = [r for r in tr if int(r.get('task_pass') or 0) == 1 or str(r.get('exec_rename_task_pass')) == '1']
        exec_rescued = [r for r in tr if int(r.get('task_pass') or 0) != 1 and str(r.get('exec_rename_task_pass')) == '1']
        n_pass_all = sum(1 for r in sub if str(r.get('task_pass')) == '1')
        n_pass_all_exec = sum(1 for r in sub if str(r.get('task_pass')) == '1' or str(r.get('exec_rename_task_pass')) == '1')
        out_rows.append({'variant': v, 'code_set': st, 'n': len(sub),
                         'compile_rate': C.r4(sum(int(r['compile_ok']) for r in sub) / len(sub)),
                         'test_pass_rate': C.r4(sum(int(r['task_pass']) for r in tr) / len(tr)) if tr else None,
                         'unit_test_acc_micro': C.r4(sum(int(r['tests_passed']) for r in tr) / max(1, sum(int(r['tests_total']) for r in tr))) if tr else None,
                         'tests_passed_total': sum(int(r['tests_passed']) for r in tr), 'tests_total': sum(int(r['tests_total']) for r in tr),
                         'exec_rename_pass_rate': C.r4(len(exec_pass) / len(tr)) if tr else None,
                         'exec_rename_rescued_n': len(exec_rescued),
                         'pass_all_rate': C.r4(n_pass_all / len(sub)) if sub else None,
                         'pass_all_rate_exec_rename': C.r4(n_pass_all_exec / len(sub)) if sub else None,
                         'n_pass_all': n_pass_all, 'n_pass_all_exec_rename': n_pass_all_exec, 'n_with_tests': len(tr)})
cols = ['variant', 'code_set', 'n', 'compile_rate', 'test_pass_rate', 'unit_test_acc_micro', 'tests_passed_total', 'tests_total', 'exec_rename_pass_rate', 'exec_rename_rescued_n', 'pass_all_rate', 'pass_all_rate_exec_rename', 'n_pass_all', 'n_pass_all_exec_rename', 'n_with_tests']
with open(D / 'code_by_set.csv', 'w', encoding='utf-8', newline='') as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(out_rows)
print('fixed code_by_set rows:', len(out_rows))
for r in out_rows:
    if r['variant'] in ('tiny_llm_hotfix_hc', 'tiny_llm_hotfix_base', 'tiny_llm_hotfix_hc_rand') and r['code_set'] in ('code_promptheldout', 'code_funcdisjoint'):
        print(r['variant'], r['code_set'], 'compile', r['compile_rate'], 'pass_all', r['pass_all_rate'], 'exec_pass_all', r['pass_all_rate_exec_rename'], 'tested_pass', r['test_pass_rate'])
    if r['variant'] == 'reference_solution': print('ORACLE', r['code_set'], r['n'], r['compile_rate'], r['pass_all_rate'])