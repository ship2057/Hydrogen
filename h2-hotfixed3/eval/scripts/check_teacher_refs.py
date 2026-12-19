import sys, json
from pathlib import Path
sys.path.insert(0, '/ship-ai/Hydrogen/h2-hotfixed/eval/scripts')
import eval_common as C, eval_identity as EI, eval_ir as EIR, eval_code as EC
out = Path('/tmp/teacher_probe'); out.mkdir(exist_ok=True)
# identity
rows = C.read_jsonl(C.EVAL_DATA_DIR/'identity_eval.jsonl')
for r in rows: r['set'] = 'identity'
refs = {str(x['id']): x for x in C.read_jsonl(C.TEACHER_REF_DIR/'identity.jsonl')}
sub = [r for r in rows if str(r['id']) in refs]
for r in sub: r['set'] = 'identity'
C.write_jsonl(out/'id_tasks.jsonl', sub)
summ, _ = EI.run(['teacher'], {'teacher': refs}, refs, out/'id_tasks.jsonl', out, log=lambda *a, **k: None)
for s in summ: print('ID', s['category'], s['n_scored'], s['accuracy'], 'refusal', s['refusal_rate'], 'false', s['false_refusal_rate'])
# IR
rows = C.read_jsonl(C.EVAL_DATA_DIR/'ir_eval.jsonl')
for r in rows: r['set'] = 'ir'
refs = {str(x['id']): x for x in C.read_jsonl(C.TEACHER_REF_DIR/'ir.jsonl')}
sub = [r for r in rows if str(r['id']) in refs]
C.write_jsonl(out/'ir_tasks.jsonl', sub)
summ, _ = EIR.run(['teacher'], {'teacher': refs}, refs, out/'ir_tasks.jsonl', out, log=lambda *a, **k: None)
for s in summ: print('IR', s['n_scored'], 'json', s['valid_json_rate'], 'schema', s['schema_valid_rate'], 'intent', s['intent_acc'], 'ops', s['ops_acc'], 'field', s['field_acc_micro'], 'exact', s['exact_ir_acc'])
# code
rows = []
for name in ('code_promptheldout', 'code_funcdisjoint'):
    for r in C.read_jsonl(C.CODE_EVAL_DIR/f'code_eval_{name}.jsonl'.replace('code_eval_code_', 'code_eval_')):
        r['code_set'] = 'code_' + name.split('_', 1)[1] if False else ('code_promptheldout' if name == 'code_promptheldout' else 'code_funcdisjoint')
        rows.append(r)
refs = {}
for name in ('code_promptheldout', 'code_funcdisjoint'):
    refs.update({str(x['id']): x for x in C.read_jsonl(C.TEACHER_REF_DIR/f'{name}.jsonl')})
sub = [r for r in rows if str(r['id']) in refs]
C.write_jsonl(out/'code_tasks.jsonl', sub)
summ, _ = EC.run(['teacher'], {'teacher': refs}, sub, out, log=lambda *a, **k: None)
for s in summ: print('CODE', s['variant'], s['n_scored'], 'compile', s['compile_rate'], 'pass', s['test_pass_rate'], 'tests', s['tests_passed_total'], '/', s['tests_total'])