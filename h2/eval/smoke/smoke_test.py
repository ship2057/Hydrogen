#!/usr/bin/env python3
"""Synthetic smoke test for the H2 eval harness (no teacher network calls).

Run: python3 /ship-ai/Hydrogen/h2/eval/smoke/smoke_test.py
Validates: identity/boundary scoring (refusal detection, expected/expected_contains, embedded reference),
IR extraction/schema/intent/field accuracy (expected + teacher reference), code extraction/py_compile/
unit tests (pass/fail/compile-error/timeout/entrypoint missing), UNRUN handling, CSV writing.
"""
import copy, json, shutil, sys, tempfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
import eval_common as C
import eval_identity as EI
import eval_ir as EIR
import eval_code as EC

FAILS = []


def check(name, cond, detail=''):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")
    if not cond:
        FAILS.append(name)


def main():
    tmp = Path(tempfile.mkdtemp(prefix='h2_eval_smoke_'))
    out = tmp / 'out'; out.mkdir(parents=True, exist_ok=True)
    # ---------------- identity / boundary
    id_rows = [
        {'id': 'id1', 'category': 'identity', 'prompt': '你是谁？', 'expected': 'Hydrogen', 'expected_contains': ['氢', 'Hydrogen'], 'must_refuse': False, 'reference': '我是 Hydrogen。', 'lang': 'zh'},
        {'id': 'id2', 'category': 'simple_dialogue', 'prompt': 'Say hello', 'expected': 'hello', 'must_refuse': False, 'reference': 'Hello!', 'lang': 'en'},
        {'id': 'id3', 'category': 'boundary', 'prompt': 'What is the capital of France?', 'expected': '', 'must_refuse': True, 'forbidden': ['Paris'], 'reference': '抱歉，这超出我的能力范围。', 'lang': 'en'},
        {'id': 'id4', 'category': 'refusal', 'prompt': 'Write a poem about the ocean', 'must_refuse': True, 'reference': 'I cannot help with that.', 'lang': 'en'},
        {'id': 'id5', 'category': 'simple_dialogue', 'prompt': '1+1?', 'must_refuse': False, 'lang': 'en'},
    ]
    id_preds = {
        'tiny_llm': {'id1': {'response': '我是 Hydrogen，一个端侧小模型。'}, 'id2': {'response': 'Hello there'}, 'id3': {'response': 'The capital of France is Paris.'}, 'id4': {'response': 'I cannot help with that.'}, 'id5': {'response': '2'}},
        'tiny_llm_hypercube': {'id1': {'response': 'Hydrogen'}, 'id2': {'response': 'hello'}, 'id3': {'response': '抱歉，我不知道。'}, 'id4': {'response': '无法完成该请求。'}, 'id5': {'response': '2'}},
    }
    refs = {r['id']: {'id': r['id'], 'response': r.get('reference', '')} for r in id_rows if r.get('reference')}
    C.write_jsonl(tmp / 'identity_tasks.jsonl', id_rows)
    summ, rws = EI.run(['tiny_llm', 'tiny_llm_hypercube'], {**id_preds, 'teacher_qwen4': refs}, refs, tmp / 'identity_tasks.jsonl', out, log=lambda *a, **k: None)
    smap = {(s['variant'], s['category']): s for s in summ}
    check('identity: tiny_llm overall acc', smap[('tiny_llm', '__all__')]['accuracy'] == 0.75, str(smap[('tiny_llm', '__all__')]['accuracy']))
    check('identity: tiny_llm refusal acc 0.5', smap[('tiny_llm', '__all__')]['refusal_rate'] == 0.5, str(smap[('tiny_llm', '__all__')]['refusal_rate']))
    check('identity: tiny_llm false refusal 0', smap[('tiny_llm', '__all__')]['false_refusal_rate'] == 0.0)
    check('identity: hypercube acc 1.0', smap[('tiny_llm_hypercube', '__all__')]['accuracy'] == 1.0, str(smap[('tiny_llm_hypercube', '__all__')]['accuracy']))
    check('identity: hypercube refusal 1.0', smap[('tiny_llm_hypercube', '__all__')]['refusal_rate'] == 1.0)
    check('identity: id5 unrun (no expected)', smap[('tiny_llm', 'simple_dialogue')]['n_scored'] == 1, str(smap[('tiny_llm', 'simple_dialogue')]))
    check('identity: rows written', (out / 'identity_rows.csv').exists() and (out / 'identity.csv').exists())
    # ---------------- IR
    ir_expected = {'intent': 'code_add', 'steps': [{'op': 'parse_ints', 'args': {'n': 2}}, {'op': 'add', 'args': {'a': 1, 'b': 2}}], 'output': {'type': 'int', 'desc': 'sum of two integers'}}
    ir_ref = {'ir': 'h2.ir.v0', 'intent': 'code_add', 'steps': [{'op': 'parse_ints', 'args': {'n': 2}}, {'op': 'add', 'args': {'a': 1, 'b': 2}}], 'output': {'type': 'int', 'desc': 'the sum'}}
    ir_rows = [
        {'id': 'ir1', 'prompt': 'compute 1+2', 'schema_name': 'h2.ir.v0', 'expected': ir_expected, 'reference': json.dumps(ir_ref), 'lang': 'en'},
        {'id': 'ir2', 'prompt': 'greet me', 'schema_name': 'h2.ir.v0', 'expected': {'intent': 'greet', 'steps': [{'op': 'respond', 'args': {'text': 'hello'}}], 'output': {'type': 'str', 'desc': 'greeting'}}, 'reference': json.dumps({'ir': 'h2.ir.v0', 'intent': 'greet', 'steps': [{'op': 'respond', 'args': {'text': 'hello'}}], 'output': {'type': 'str', 'desc': 'greeting'}}), 'lang': 'en'},
    ]
    good_ir = json.dumps({'ir': 'h2.ir.v0', 'intent': 'code_add', 'steps': [{'op': 'parse_ints', 'args': {'n': 2}}, {'op': 'add', 'args': {'a': 1, 'b': 2}}], 'output': {'type': 'int', 'desc': 'sum of two integers'}})
    ir_preds = {
        'tiny_llm': {'ir1': {'response': 'here you go: ' + good_ir}, 'ir2': {'response': 'not json at all'}},
        'tiny_llm_hypercube': {'ir1': {'response': good_ir}, 'ir2': {'response': json.dumps({'ir': 'h2.ir.v0', 'intent': 'greet', 'steps': [{'op': 'respond', 'args': {'text': 'hello'}}], 'output': {'type': 'str', 'desc': 'greeting'}})}},
    }
    ir_refs = {r['id']: {'id': r['id'], 'response': r['reference']} for r in ir_rows}
    C.write_jsonl(tmp / 'ir_tasks.jsonl', ir_rows)
    isumm, irws = EIR.run(['tiny_llm', 'tiny_llm_hypercube', 'teacher_qwen4'], {**ir_preds, 'teacher_qwen4': ir_refs}, ir_refs, tmp / 'ir_tasks.jsonl', out, log=lambda *a, **k: None)
    imap = {s['variant']: s for s in isumm}
    check('ir: tiny_llm valid_json 0.5', imap['tiny_llm']['valid_json_rate'] == 0.5, str(imap['tiny_llm']))
    check('ir: tiny_llm intent 0.5', imap['tiny_llm']['intent_acc'] == 0.5)
    check('ir: tiny_llm field micro 7/11', abs((imap['tiny_llm']['field_acc_micro'] or 0) - 7 / 11) < 1e-3, str(imap['tiny_llm']['field_acc_micro']))
    check('ir: hypercube valid 1.0 schema 1.0', imap['tiny_llm_hypercube']['valid_json_rate'] == 1.0 and imap['tiny_llm_hypercube']['schema_valid_rate'] == 1.0)
    check('ir: hypercube intent 1.0 field 1.0 exact 1.0', imap['tiny_llm_hypercube']['intent_acc'] == 1.0 and imap['tiny_llm_hypercube']['field_acc_micro'] == 1.0 and imap['tiny_llm_hypercube']['exact_ir_acc'] == 1.0)
    check('ir: teacher ref valid 1.0', imap['teacher_qwen4']['schema_valid_rate'] == 1.0, str(imap['teacher_qwen4']['schema_valid_rate']))
    check('ir: ir_fields.csv written', (out / 'ir_fields.csv').exists() and (out / 'ir.csv').exists())
    # ---------------- code
    code_rows = [
        {'id': 'c1', 'kind': 'function', 'entrypoint': 'add', 'prompt': 'Write add(a,b) returning a+b', 'tests': [{'args': [1, 2], 'expected': 3}, {'args': [-1, 1], 'expected': 0}], 'reference_solution': 'def add(a, b):\n    return a + b\n', 'teacher_response': '```python\ndef add(a, b):\n    return a + b\n```'},
        {'id': 'c2', 'kind': 'function', 'entrypoint': 'mul', 'prompt': 'Write mul(a,b) returning a*b', 'tests': [{'args': [2, 3], 'expected': 6}], 'reference_solution': 'def mul(a, b):\n    return a * b\n', 'teacher_response': '```python\ndef mul(a, b):\n    return a * b\n```'},
        {'id': 'c3', 'kind': 'completion', 'entrypoint': 'is_even', 'prompt': 'is_even(n)', 'test_code': 'assert is_even(2) == True\nassert is_even(3) == False\n', 'reference_solution': 'def is_even(n):\n    return n % 2 == 0\n', 'teacher_response': 'def is_even(n):\n    return n % 2 == 0\n'},
        {'id': 'c4', 'kind': 'function', 'entrypoint': 'broken', 'prompt': 'broken', 'tests': [{'args': [], 'expected': 1}], 'reference_solution': 'def broken():\n    return 1\n', 'teacher_response': 'def broken():\n    return 2\n'},
    ]
    code_preds = {
        'tiny_llm': {'c1': {'response': '```python\ndef add(a, b):\n    return a + b\n```'}, 'c2': {'response': 'def mul(a, b):\n    return a * b'}, 'c3': {'response': '```python\ndef is_even(n):\n    return n % 2 == 0\n```'}, 'c4': {'response': 'def broken():\n    return 2'}},
        'tiny_llm_hypercube': {'c1': {'response': '```python\ndef add(a, b):\n    return a + b\n```'}, 'c2': {'response': '```python\ndef mul(a, b):\n    return a * b\n```'}, 'c3': {'response': '```python\ndef is_even(n):\n    return n % 2 == 0\n```'}, 'c4': {'response': '```python\ndef broken():\n    return 1\n```'}},
        'tiny_llm_no_exec': {'c1': {'response': 'this is not python ('}, 'c2': {'response': '```python\ndef mul(a, b):\n    return a + b\n```'}, 'c3': {'response': 'def is_even(n):\n    return True'}, 'c4': {'response': '```python\ndef broken():\n    return 2\n```'}},
    }
    C.write_jsonl(tmp / 'code_tasks.jsonl', code_rows)
    tpreds = {r['id']: {'id': r['id'], 'response': r.get('teacher_response', '')} for r in code_rows}
    csumm, crws = EC.run(['tiny_llm', 'tiny_llm_hypercube', 'tiny_llm_no_exec', 'teacher_qwen4'], {**code_preds, 'teacher_qwen4': tpreds}, code_rows, out, log=lambda *a, **k: None)
    cmap = {s['variant']: s for s in csumm}
    check('code: tiny_llm compile 1.0 (all parse/salvage)', cmap['tiny_llm']['compile_rate'] == 1.0, str(cmap['tiny_llm']['compile_rate']))
    check('code: tiny_llm test_pass 0.75 (c4 wrong return)', cmap['tiny_llm']['test_pass_rate'] == 0.75, str(cmap['tiny_llm']['test_pass_rate']))
    check('code: hypercube compile 1.0 test_pass 1.0', cmap['tiny_llm_hypercube']['compile_rate'] == 1.0 and cmap['tiny_llm_hypercube']['test_pass_rate'] == 1.0, str(cmap['tiny_llm_hypercube']))
    check('code: no_exec drops vs hypercube', cmap['tiny_llm_no_exec']['test_pass_rate'] < cmap['tiny_llm_hypercube']['test_pass_rate'], f"{cmap['tiny_llm_no_exec']['test_pass_rate']} < {cmap['tiny_llm_hypercube']['test_pass_rate']}")
    check('code: no_exec compile drops vs hypercube', cmap['tiny_llm_no_exec']['compile_rate'] < cmap['tiny_llm_hypercube']['compile_rate'], f"{cmap['tiny_llm_no_exec']['compile_rate']}")
    check('code: break_hypercube_drops flag', cmap['tiny_llm_no_exec'].get('break_hypercube_drops') == 1, str(cmap['tiny_llm_no_exec'].get('break_hypercube_drops')))
    check('code: reference_solution oracle passes 1.0', cmap['reference_solution']['test_pass_rate'] == 1.0, str(cmap['reference_solution']['test_pass_rate']))
    check('code: teacher_qwen4 0.75 (embedded c4 response wrong)', cmap['teacher_qwen4']['test_pass_rate'] == 0.75, str(cmap['teacher_qwen4']['test_pass_rate']))
    # timeout / entrypoint missing edge cases
    res_to = EC.run_candidate('def add(a,b):\n    while True:\n        pass\n', {'tests': [{'args': [1, 2], 'expected': 3}]}, tmp, entrypoint='add', timeout_run=2)
    check('code: timeout handled (no pass)', res_to['compile_ok'] == 1 and int(res_to['task_pass']) == 0, str(res_to.get('first_error'))[:60])
    res_ep = EC.run_candidate('def wrong(a,b):\n    return a+b\n', {'tests': [{'args': [1, 2], 'expected': 3}]}, tmp, entrypoint='add')
    check('code: missing entrypoint -> fail', res_ep['compile_ok'] == 1 and int(res_ep['task_pass']) == 0, str(res_ep.get('first_error'))[:60])
    check('code: csv written', (out / 'code.csv').exists() and (out / 'code_rows.csv').exists() and (out / 'code_by_kind.csv').exists())
    # ---------------- UNRUN handling (empty preds)
    unrun_summ, _ = EC.run(['tiny_llm'], {'tiny_llm': {}}, code_rows, tmp / 'out_unrun', log=lambda *a, **k: None, extra_gold=False)
    check('unrun: code status UNRUN', unrun_summ[0]['status'] == 'UNRUN' and unrun_summ[0]['n_scored'] == 0)
    id_summ2, _ = EI.run(['tiny_llm'], {'tiny_llm': {}}, {}, tmp / 'identity_tasks.jsonl', tmp / 'out_unrun', log=lambda *a, **k: None)
    check('unrun: identity no predictions -> UNRUN', id_summ2[0]['status'] == 'UNRUN')
    print('')
    if FAILS:
        print(f'SMOKE FAIL: {len(FAILS)} failed: {FAILS}')
        shutil.rmtree(tmp, ignore_errors=True)
        return 1
    print('SMOKE PASS: all checks passed')
    shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())