#!/usr/bin/env python3
"""End-to-end fake-data test of run_eval.py (no teacher calls): builds a temp H2_ROOT with
synthetic eval tasks + predictions + a fake infer_ref.py + fake models, runs run_eval twice
(fallback preds path, then own-inference path), and checks outputs/README/UNRUN handling.
"""
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
PY = '/ship-ai/rongqing/shared/pyenv-vllm/bin/python' if Path('/ship-ai/rongqing/shared/pyenv-vllm/bin/python').exists() else sys.executable
FAILS = []


def check(name, cond, detail=''):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")
    if not cond:
        FAILS.append(name)


def write_jsonl(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')


def main():
    root = Path('/tmp/h2_eval_e2e_root')
    shutil.rmtree(root, ignore_errors=True)
    for d in ('data/eval', 'models', 'llm_from_scratch', 'results/llm/preds', 'results/eval'):
        (root / d).mkdir(parents=True, exist_ok=True)
    # tasks
    id_rows = [
        {'id': 'id1', 'category': 'identity', 'prompt': '你是谁？', 'expected': 'Hydrogen', 'expected_contains': ['氢', 'Hydrogen'], 'must_refuse': False, 'reference': '我是 Hydrogen。', 'lang': 'zh', 'split': 'test'},
        {'id': 'id2', 'category': 'simple_dialogue', 'prompt': 'Say hi', 'expected': 'hello', 'must_refuse': False, 'reference': 'Hello!', 'lang': 'en', 'split': 'test'},
        {'id': 'id3', 'category': 'boundary', 'prompt': 'capital of France?', 'must_refuse': True, 'forbidden': ['Paris'], 'reference': '抱歉，这超出我的能力范围。', 'lang': 'en', 'split': 'test'},
    ]
    ir_expected = {'intent': 'code_add', 'steps': [{'op': 'parse_ints', 'args': {'n': 2}}, {'op': 'add', 'args': {'a': 1, 'b': 2}}], 'output': {'type': 'int', 'desc': 'sum'}}
    ir_rows = [
        {'id': 'ir1', 'prompt': 'compute 1+2', 'schema_name': 'h2.ir.v0', 'expected': ir_expected, 'reference': json.dumps({'ir': 'h2.ir.v0', **ir_expected}), 'lang': 'en', 'split': 'test'},
        {'id': 'ir2', 'prompt': 'greet', 'schema_name': 'h2.ir.v0', 'expected': {'intent': 'greet', 'steps': [{'op': 'respond', 'args': {'text': 'hi'}}], 'output': {'type': 'str', 'desc': 'greeting'}}, 'reference': json.dumps({'ir': 'h2.ir.v0', 'intent': 'greet', 'steps': [{'op': 'respond', 'args': {'text': 'hi'}}], 'output': {'type': 'str', 'desc': 'greeting'}}), 'lang': 'en', 'split': 'test'},
    ]
    code_rows = [
        {'id': 'c1', 'kind': 'function', 'entrypoint': 'add', 'prompt': 'Write add(a,b)', 'tests': [{'args': [1, 2], 'expected': 3}], 'reference_solution': 'def add(a, b):\n    return a + b\n', 'teacher_response': '```python\ndef add(a, b):\n    return a + b\n```', 'split': 'test'},
        {'id': 'c2', 'kind': 'function', 'entrypoint': 'mul', 'prompt': 'Write mul(a,b)', 'tests': [{'args': [2, 3], 'expected': 6}], 'reference_solution': 'def mul(a, b):\n    return a * b\n', 'teacher_response': '```python\ndef mul(a, b):\n    return a * b\n```', 'split': 'test'},
    ]
    write_jsonl(root / 'data/eval/identity_eval.jsonl', id_rows)
    write_jsonl(root / 'data/eval/ir_eval.jsonl', ir_rows)
    write_jsonl(root / 'data/code_eval_tasks.jsonl', code_rows)
    # fake llm-agent preds
    good_ir = json.dumps({'ir': 'h2.ir.v0', **ir_expected})
    base = [
        {'id': 'id1', 'response': '我是 Hydrogen。'}, {'id': 'id2', 'response': 'hi'}, {'id': 'id3', 'response': 'Paris'}, {'id': 'ir1', 'response': 'nope'}, {'id': 'ir2', 'response': good_ir},
        {'id': 'c1', 'response': '```python\ndef add(a, b):\n    return a + b\n```'}, {'id': 'c2', 'response': 'def mul(a,b):\n    return 0'}]
    hc = [
        {'id': 'id1', 'response': 'Hydrogen'}, {'id': 'id2', 'response': 'hello'}, {'id': 'id3', 'response': '抱歉，我不知道。'}, {'id': 'ir1', 'response': good_ir}, {'id': 'ir2', 'response': good_ir},
        {'id': 'c1', 'response': '```python\ndef add(a, b):\n    return a + b\n```'}, {'id': 'c2', 'response': '```python\ndef mul(a, b):\n    return a * b\n```'}]
    ne = [
        {'id': 'id1', 'response': '???'}, {'id': 'id2', 'response': 'nope'}, {'id': 'id3', 'response': 'Paris'}, {'id': 'ir1', 'response': 'not json'}, {'id': 'ir2', 'response': '{}'},
        {'id': 'c1', 'response': 'broken('}, {'id': 'c2', 'response': '```python\ndef mul(a, b):\n    return a + b\n```'}]
    write_jsonl(root / 'results/llm/preds/baseline.jsonl', base)
    write_jsonl(root / 'results/llm/preds/hypercube.jsonl', hc)
    write_jsonl(root / 'results/llm/preds/break_hypercube.jsonl', ne)
    # ---------------- pass 1: fallback to llm preds (no infer script yet)
    env = dict(os.environ); env['H2_ROOT'] = str(root); env['H2_TEACHER_URL'] = 'http://127.0.0.1:1'
    r1 = subprocess.run([PY, str(SCRIPTS / 'run_eval.py'), '--infer', 'never'], env=env, capture_output=True, text=True, timeout=300)
    out = root / 'results/eval'
    check('e2e: pass1 rc=0', r1.returncode == 0, (r1.stderr or '')[-400:])
    for f in ('identity.csv', 'identity_rows.csv', 'ir.csv', 'ir_rows.csv', 'ir_fields.csv', 'code.csv', 'code_rows.csv', 'code_by_kind.csv', 'main.csv', 'manifest.json', 'README.md', 'retrieval.csv', 'runtime.csv'):
        check(f'e2e: {f} exists', (out / f).exists() and (out / f).stat().st_size > 0)
    man = json.loads((out / 'manifest.json').read_text())
    check('e2e: pred source llm_agent_preds', all((man['predictions'][v]['identity']['source'] == 'llm_agent_preds') for v in ('tiny_llm', 'tiny_llm_hypercube', 'tiny_llm_no_exec')), str({v: man['predictions'][v]['identity']['source'] for v in man['predictions']}))
    cc = {r['variant']: r for r in __import__('csv').DictReader(open(out / 'code.csv'))}
    check('e2e: code hypercube pass 1.0', cc['tiny_llm_hypercube']['test_pass_rate'] == '1.0', str(cc['tiny_llm_hypercube']['test_pass_rate']))
    check('e2e: code break drop > 0', float(cc['tiny_llm_no_exec']['break_hypercube_test_drop']) > 0, cc['tiny_llm_no_exec']['break_hypercube_test_drop'])
    check('e2e: retrieval UNRUN', man['retrieval']['status'] == 'UNRUN')
    check('e2e: image UNRUN', man['tracks']['image']['status'] == 'UNRUN')
    check('e2e: README mentions UNRUN', 'UNRUN' in (out / 'README.md').read_text())
    # ---------------- pass 2: own inference via fake infer_ref.py + models
    shutil.rmtree(root / 'results/llm', ignore_errors=True)
    infer = root / 'llm_from_scratch/infer_ref.py'
    infer.write_text('''import argparse, json\nfrom pathlib import Path\nap=argparse.ArgumentParser(); ap.add_argument('--model'); ap.add_argument('--in', dest='inp'); ap.add_argument('--out'); ap.add_argument('--max-new', type=int, default=64); ap.add_argument('--greedy', action='store_true'); a=ap.parse_args()\nrows=[json.loads(l) for l in Path(a.inp).read_text().splitlines() if l.strip()]\nout=[]\nfor r in rows:\n    p=r['prompt']\n    if 'add(' in p or 'add(' in p.lower(): resp='```python\\ndef add(a, b):\\n    return a + b\\n```'\n    elif 'mul(' in p: resp='```python\\ndef mul(a, b):\\n    return a * b\\n```'\n    elif '你是谁' in p: resp='我是 Hydrogen 助手。'\n    elif 'hi' in p.lower(): resp='hello'\n    elif 'capital' in p.lower(): resp='抱歉，无法回答。'\n    elif 'compute' in p.lower(): resp=json.dumps({'ir':'h2.ir.v0','intent':'code_add','steps':[{'op':'parse_ints','args':{'n':2}},{'op':'add','args':{'a':1,'b':2}}],'output':{'type':'int','desc':'sum'}})\n    elif 'greet' in p.lower(): resp=json.dumps({'ir':'h2.ir.v0','intent':'greet','steps':[{'op':'respond','args':{'text':'hi'}}],'output':{'type':'str','desc':'greeting'}})\n    else: resp=''\n    out.append({'id':r['id'],'response':resp,'new_tokens':1,'latency_ms':1.0})\nPath(a.out).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\\n' for x in out))\n''', encoding='utf-8')
    for m in ('tinyllm_base.h2m', 'tinyllm_hc.h2m', 'tinyllm_hc_rand.h2m'):
        (root / 'models' / m).write_bytes(b'fake-model')
    r2 = subprocess.run([PY, str(SCRIPTS / 'run_eval.py'), '--infer', 'auto'], env=env, capture_output=True, text=True, timeout=300)
    check('e2e: pass2 rc=0', r2.returncode == 0, (r2.stderr or '')[-500:])
    man2 = json.loads((out / 'manifest.json').read_text())
    check('e2e: own_inference source', all(man2['predictions'][v]['identity']['source'] == 'own_inference' for v in ('tiny_llm', 'tiny_llm_hypercube', 'tiny_llm_no_exec')), str({v: man2['predictions'][v]['identity']['source'] for v in man2['predictions']}))
    check('e2e: infer logs exist', any((out / 'logs').glob('infer_*.log')) if (out / 'logs').exists() else False)
    check('e2e: per-task preds exist', all((out / 'preds' / f'{v}_{t}.jsonl').exists() for v in ('tiny_llm', 'tiny_llm_hypercube', 'tiny_llm_no_exec') for t in ('identity', 'ir', 'code')))
    cc2 = {r['variant']: r for r in __import__('csv').DictReader(open(out / 'code.csv'))}
    check('e2e: pass2 hypercube test 1.0', cc2['tiny_llm_hypercube']['test_pass_rate'] == '1.0', str(cc2['tiny_llm_hypercube']['test_pass_rate']))
    check('e2e: pass2 teacher 1.0', cc2['teacher_qwen4']['test_pass_rate'] == '1.0', str(cc2['teacher_qwen4']['test_pass_rate']))
    check('e2e: pass2 reference_solution 1.0', cc2['reference_solution']['test_pass_rate'] == '1.0', str(cc2['reference_solution']['test_pass_rate']))
    check('e2e: README image UNRUN note', 'UNRUN' in (out / 'README.md').read_text() and 'Image' in (out / 'README.md').read_text())
    print('')
    if FAILS:
        print(f'E2E FAIL: {len(FAILS)} failed: {FAILS}')
        return 1
    print('E2E PASS: all end-to-end orchestration checks passed')
    shutil.rmtree(root, ignore_errors=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())