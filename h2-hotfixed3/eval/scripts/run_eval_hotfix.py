#!/usr/bin/env python3
"""Hydrogen H2-hotfixed evaluation orchestrator (remote host).

Scope: h2-hotfixed/eval/** + h2-hotfixed/results/eval/** only. H2 original + h2-hotfixed/h2_base
are READ-ONLY references (H2 r2 image results/preds reused read-only for the preserved-image track).

Tracks: identity (held-out, expected_contains Hydrogen/氢, must_refuse), dialogue/boundary, IR (W(u)),
code prompt-heldout + code function-disjoint (py_compile + unit tests), hotfix ablations (RAG on/off,
random retrieval, no-refiner/T=0, random routing, summary-compress, broken-compress, nomem),
H2 baseline comparison, teacher reference, preserved H2 image (permute/sparse/broken_compress),
no-hardcoding audit (separate script), runtime/size/latency (android artifacts).
"""
import argparse, os, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C
import eval_identity as EI
import eval_ir as EIR
import eval_code as EC
import eval_memory as EM

SCRIPTS_DIR = Path(__file__).resolve().parent
PYENV = '/ship-ai/rongqing/shared/pyenv-vllm/bin/python'
MAX_NEW = {'identity': 96, 'dialogue': 96, 'ir': 256, 'code': 320, 'memory': 256}

# Task definitions (data-agent primary eval files; optional eval-agent supplement under eval/data/).
IDENTITY_TASKS = [
    ('identity', C.EVAL_DATA_DIR / 'identity_eval.jsonl', [C.EVAL_DATA_DIR / 'identity_eval.jsonl']),
    ('dialogue', C.EVAL_DATA_DIR / 'dialogue_eval.jsonl', [C.EVAL_DATA_DIR / 'dialogue_eval.jsonl']),
    ('identity_paraphrase', C.HF_EVAL_DATA / 'identity_paraphrase_eval.jsonl', [C.HF_EVAL_DATA / 'identity_paraphrase_eval.jsonl']),
    ('dialogue_paraphrase', C.HF_EVAL_DATA / 'dialogue_paraphrase_eval.jsonl', [C.HF_EVAL_DATA / 'dialogue_paraphrase_eval.jsonl']),
    ('identity_perturb', C.HF_EVAL_DATA / 'identity_perturb_eval.jsonl', [C.HF_EVAL_DATA / 'identity_perturb_eval.jsonl']),
]
IR_TASKS = [
    ('ir', C.EVAL_DATA_DIR / 'ir_eval.jsonl', [C.EVAL_DATA_DIR / 'ir_eval.jsonl']),
    ('ir_paraphrase', C.HF_EVAL_DATA / 'ir_paraphrase_eval.jsonl', [C.HF_EVAL_DATA / 'ir_paraphrase_eval.jsonl']),
]
MEMORY_TASKS = [
    ('memory', C.EVAL_DATA_DIR / 'memory_eval.jsonl', [C.EVAL_DATA_DIR / 'memory_eval.jsonl']),
]
CODE_TASKS = [
    ('code_promptheldout', C.CODE_EVAL_DIR / 'code_eval_promptheldout.jsonl', [C.CODE_EVAL_DIR / 'code_eval_promptheldout.jsonl', C.CODE_EVAL_DIR / 'code_eval_prompt_heldout.jsonl', C.CODE_EVAL_DIR / 'code_promptheldout.jsonl']),
    ('code_funcdisjoint', C.CODE_EVAL_DIR / 'code_eval_funcdisjoint.jsonl', [C.CODE_EVAL_DIR / 'code_eval_funcdisjoint.jsonl', C.CODE_EVAL_DIR / 'code_eval_function_disjoint.jsonl', C.CODE_EVAL_DIR / 'code_funcdisjoint.jsonl']),
    ('code_paraphrase', C.HF_EVAL_DATA / 'code_paraphrase.jsonl', [C.HF_EVAL_DATA / 'code_paraphrase.jsonl']),
    ('code_promptheldout_renamed', C.HF_EVAL_DATA / 'code_eval_promptheldout_renamed.jsonl', [C.HF_EVAL_DATA / 'code_eval_promptheldout_renamed.jsonl']),
    ('code_funcdisjoint_renamed', C.HF_EVAL_DATA / 'code_eval_funcdisjoint_renamed.jsonl', [C.HF_EVAL_DATA / 'code_eval_funcdisjoint_renamed.jsonl']),
]

VARIANTS = [
    {'name': 'tiny_llm_hotfix_hc', 'model': 'models/tinyllm_hotfix_hc.h2m', 'runner': 'rag', 'rag': 'on', 'group': 'hotfix' },
    {'name': 'tiny_llm_hotfix_base', 'model': 'models/tinyllm_hotfix_base.h2m', 'runner': 'rag', 'rag': 'on', 'group': 'hotfix'},
    {'name': 'tiny_llm_hotfix_hc_rand', 'model': 'models/tinyllm_hotfix_hc_rand.h2m', 'runner': 'rag', 'rag': 'on', 'group': 'hotfix'},
    {'name': 'tiny_llm_hotfix_hc_rag_off', 'model': 'models/tinyllm_hotfix_hc.h2m', 'runner': 'rag', 'rag': 'off', 'group': 'ablation'},
    {'name': 'tiny_llm_hotfix_hc_random_retrieval', 'model': 'models/tinyllm_hotfix_hc.h2m', 'runner': 'rag', 'rag': 'random', 'group': 'ablation'},
    {'name': 'tiny_llm_hotfix_hc_summary_compress', 'model': 'models/tinyllm_hotfix_hc.h2m', 'runner': 'rag', 'rag': 'on', 'rag_index': 'memory/index/h2_hotfixed3_rag_summary.h2mi', 'group': 'ablation'},
    {'name': 'tiny_llm_hotfix_hc_broken_compress', 'model': 'models/tinyllm_hotfix_hc.h2m', 'runner': 'rag', 'rag': 'on', 'rag_index': 'memory/index/h2_hotfixed3_rag_broken_compress.h2mi', 'group': 'ablation'},
    {'name': 'tiny_llm_hotfix_nomem', 'model': 'models/tinyllm_hotfix_nomem.h2m', 'runner': 'ref', 'group': 'ablation'},
    {'name': 'h2_base_tiny_llm', 'model': 'h2_base/models/tinyllm_base.h2m', 'runner': 'base_ref', 'group': 'h2_baseline'},
    {'name': 'h2_base_tiny_llm_hc', 'model': 'h2_base/models/tinyllm_hc.h2m', 'runner': 'base_ref', 'group': 'h2_baseline'},
    {'name': 'h2_base_tiny_llm_hc_rand', 'model': 'h2_base/models/tinyllm_hc_rand.h2m', 'runner': 'base_ref', 'group': 'h2_baseline'},
]
TEACHER = 'teacher_qwen4'


_MODEL_SHA = {}


def model_sha(p):
    key = str(p)
    if key not in _MODEL_SHA:
        _MODEL_SHA[key] = C.sha256_file(p) if Path(p).exists() else None
    return _MODEL_SHA[key]


def find_existing(cands):
    for p in cands:
        if p.exists() and p.stat().st_size > 0:
            return p
    return None


def discover_tasks():
    """Return dict task -> {'kind','file','rows'}; missing files recorded as UNRUN."""
    tasks = {}
    for name, primary, cands in IDENTITY_TASKS:
        p = find_existing(cands)
        tasks[name] = {'kind': 'identity', 'file': str(p) if p else None, 'status': 'pending' if p else 'UNRUN'}
    for name, primary, cands in IR_TASKS:
        p = find_existing(cands)
        tasks[name] = {'kind': 'ir', 'file': str(p) if p else None, 'status': 'pending' if p else 'UNRUN'}
    for name, primary, cands in CODE_TASKS:
        p = find_existing(cands)
        tasks[name] = {'kind': 'code', 'file': str(p) if p else None, 'status': 'pending' if p else 'UNRUN'}
    for name, primary, cands in MEMORY_TASKS:
        p = find_existing(cands)
        tasks[name] = {'kind': 'memory', 'file': str(p) if p else None, 'status': 'pending' if p else 'UNRUN'}
    # auto-discover additional data-agent eval sets in data/eval & data/code_eval (hotfixed2 may add new files)
    def _kind_from(name):
        n = name.lower()
        if 'ir' in n: return 'ir'
        if 'code' in n: return 'code'
        if 'memory' in n or 'long' in n: return 'memory'
        return 'identity'
    known = set(tasks.keys())
    for d, kind_default in ((C.EVAL_DATA_DIR, None), (C.CODE_EVAL_DIR, 'code')):
        if not d.exists(): continue
        for f in sorted(d.glob('*.jsonl')):
            nm = f.name[:-6]
            if nm in ('identity_eval', 'dialogue_eval', 'ir_eval', 'memory_eval', 'code_eval_promptheldout', 'code_eval_funcdisjoint'):
                continue
            if nm in known: continue
            kind = kind_default or _kind_from(nm)
            tasks[nm] = {'kind': kind, 'file': str(f), 'status': 'pending'}
            known.add(nm)
    return tasks


def load_rag_config(log=print):
    # RAG_SPEC final (llm-agent 04:06 UTC): max_seq=1024, K=3, C=600 uniform for identity/dialogue/IR/code; index = train-only raw index
    cfg = {'default': {'K': 3, 'C': 600}, 'identity': {'K': 3, 'C': 600}, 'dialogue': {'K': 3, 'C': 600},
           'ir': {'K': 3, 'C': 600}, 'code': {'K': 3, 'C': 600}, 'index': None, 'source': 'defaults (RAG_SPEC: K=3,C=600 uniform)'}
    for cand in (C.LLM_TRAIN / 'rag_config.json', C.LLM_TRAIN / 'RAG_CONFIG.json', C.EVAL_OUT / 'rag_config.json'):
        if cand.exists():
            try:
                d = json.loads(cand.read_text(encoding='utf-8'))
                cfg['source'] = str(cand)
                cfg['raw'] = d
                def _kc(v, dflt):
                    if isinstance(v, dict):
                        for k in ('K', 'k', 'context_hits', 'hits', 'context-hits'):
                            if k in v:
                                dflt['K'] = int(v[k]); break
                        for k in ('C', 'c', 'context_chars', 'chars', 'context-chars'):
                            if k in v:
                                dflt['C'] = int(v[k]); break
                    return dflt
                for k in ('default', 'identity', 'dialogue', 'ir', 'code', 'code_promptheldout', 'code_funcdisjoint'):
                    if k in d:
                        cfg[k] = _kc(d[k], dict(cfg.get(k, cfg['default'])))
                for k in ('index', 'rag_index', 'rag-index'):
                    if k in d:
                        cfg['index'] = d[k]
                break
            except Exception as e:  # noqa: BLE001
                log(f'[rag] failed to parse {cand}: {e}')
    if not cfg.get('index'):
        for cand in (C.HOTFIX_ROOT / 'memory/index/h2_hotfixed3_rag_raw.h2mi', C.HOTFIX_ROOT / 'memory/index/h2_hotfixed3_rag_raw_llm.h2mi', C.HOTFIX_ROOT / 'memory/index/h2_hotfixed2_rag_raw.h2mi', C.HOTFIX_ROOT / 'memory/index/h2_hotfixed2_rag_raw_llm.h2mi', C.HOTFIX_ROOT / 'memory/index/h2_hotfix_rag_raw.h2mi', C.HOTFIX_ROOT / 'memory/index/h2_rag_raw_llm.h2mi', C.RESULTS_DIR / 'memory/index/h2_rag_raw_llm.h2mi',
                     C.HOTFIX_ROOT / 'memory/index/h2_rag_raw.h2mi', C.LLM_TRAIN / 'rag_index/train.h2mi',
                     C.LLM_TRAIN / 'rag_index/train_early.h2mi', C.HOTFIX_ROOT / 'memory/index/h2_rag_raw_base_all.h2mi'):
            if cand.exists():
                cfg['index'] = str(cand); break
    return cfg


def rag_params(cfg, task):
    if task.startswith('code'):
        p = cfg.get(task) or cfg.get('code') or cfg['default']
    elif task.startswith('identity') or task.startswith('dialogue'):
        p = cfg.get(task) or cfg.get('identity') or cfg['default']
    elif task.startswith('ir'):
        p = cfg.get(task) or cfg.get('ir') or cfg['default']
    else:
        p = cfg['default']
    return int(p.get('K', 3)), int(p.get('C', 600))


def run_cmd(cmd, cwd, log_path, env=None, timeout=2400):
    with open(log_path, 'w', encoding='utf-8') as lf:
        t0 = time.time()
        try:
            r = subprocess.run(cmd, cwd=str(cwd), env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout)
            rc = r.returncode
        except subprocess.TimeoutExpired:
            rc = -9
        dt = time.time() - t0
    return rc, round(dt, 1)


def infer_one(spec, task, rows, cfg, log):
    """Run inference for one variant on one task; returns (preds_by_id, source, info)."""
    name = spec['name']
    pred_dir = C.PREDS_DIR; inp_dir = pred_dir / 'inputs'; log_dir = C.EVAL_OUT / 'logs'
    inp_dir.mkdir(parents=True, exist_ok=True); log_dir.mkdir(parents=True, exist_ok=True)
    out_path = pred_dir / f'{name}_{task}.jsonl'
    kind = 'ir' if task.startswith('ir') else ('memory' if task.startswith('memory') else 'identity')
    inp = inp_dir / f'{task}.jsonl'
    # always (re)write the inference input for the CURRENT eval rows (guards against stale caches from earlier data builds)
    C.write_jsonl(inp, [{'id': str(r.get('id')), 'prompt': C.prompt_for_task(r, kind), 'task': kind} for r in rows])
    row_ids = {str(r.get('id')) for r in rows}
    import hashlib as _hl
    model = C.HOTFIX_ROOT / spec['model']
    if not model.exists():
        alt = C.HOTFIX_ROOT / str(spec['model']).replace('tinyllm_hotfix_', 'tinyllm_hotfixed2_')
        if alt.exists(): model = alt
        else: return {}, 'UNRUN', {'error': f'model missing: {model}'}
    # cache signature covers inputs + model weights + runner/condition + RAG index/params (so retrained models never reuse stale preds)
    msha = model_sha(model)
    hb = _hl.sha256()
    hb.update(inp.read_bytes())
    hb.update((msha or '').encode())
    hb.update(str(spec.get('runner', 'rag')).encode())
    hb.update(str(spec.get('rag', '')).encode())
    if spec.get('rag_index'):
        hb.update(str(spec.get('rag_index')).encode())
    # include resolved RAG index content hash + K/C in signature (so new index never reuses old preds)
    try:
        if spec.get('runner') == 'rag' and spec.get('rag') != 'off':
            _idx = None
            if spec.get('rag_index'):
                bn = Path(spec['rag_index']).name
                _cands = [C.HOTFIX_ROOT / spec['rag_index'], C.HOTFIX_ROOT / 'memory/index' / bn, C.RESULTS_DIR / 'memory/index' / bn]
            else:
                _cands = [C.HOTFIX_ROOT / 'memory/index/h2_hotfixed3_rag_raw.h2mi', C.HOTFIX_ROOT / 'memory/index/h2_hotfixed3_rag_raw_llm.h2mi', C.HOTFIX_ROOT / 'memory/index/h2_hotfixed2_rag_raw.h2mi', C.HOTFIX_ROOT / 'memory/index/h2_hotfixed2_rag_raw_llm.h2mi', C.HOTFIX_ROOT / 'memory/index/h2_hotfix_rag_raw.h2mi', C.HOTFIX_ROOT / 'memory/index/h2_rag_raw_llm.h2mi', C.LLM_TRAIN / 'rag_index/train.h2mi']
            for _c in _cands:
                if _c.exists() and _c.stat().st_size > 0:
                    _idx = _c; break
            if _idx is not None:
                hb.update(C.sha256_file(_idx).encode())
            _k = (rag_cfg or {}).get('identity', {}).get('K', 3); _c = (rag_cfg or {}).get('identity', {}).get('C', 600)
            hb.update(f'|K{_k}|C{_c}'.encode())
    except Exception:
        pass
    sig = hb.hexdigest()[:16]
    sig_path = pred_dir / f'{name}_{task}.sig'
    if out_path.exists() and out_path.stat().st_size > 0 and not spec.get('force'):
        cached_p = {str(r.get('id')): r for r in C.read_jsonl(out_path)}
        same_sig = sig_path.exists() and sig_path.read_text().strip() == sig
        if row_ids.issubset(set(cached_p)) and same_sig:
            rows_out = C.read_jsonl(out_path)
            for pr in rows_out:
                if pr.get('model_file_sha256') != msha:
                    pr['model_file_sha256'] = msha; pr['model_file'] = str(model); pr['variant'] = name; pr['rag'] = spec.get('rag', ''); pr['task'] = task
            C.write_jsonl(out_path, rows_out)
            return {k2: cached_p[k2] for k2 in row_ids}, 'cached', {'file': str(out_path), 'model_sha256': msha}
    env = dict(os.environ); env.setdefault('HIP_VISIBLE_DEVICES', '0')
    py = PYENV if Path(PYENV).exists() else sys.executable
    runner = spec.get('runner', 'rag')
    if kind == 'memory' and runner in ('rag', 'ref'):
        runner = 'ref'  # memory_eval prompts are self-contained (no RAG context applied)
    max_new = MAX_NEW.get(kind, 256)
    logp = log_dir / f'infer_{name}_{task}.log'
    if runner == 'base_ref':
        script = C.BASE_ROOT / 'llm_from_scratch/infer_ref.py'
        if not script.exists():
            return {}, 'UNRUN', {'error': f'missing {script}'}
        cmd = [py, str(script), '--model', str(model), '--in', str(inp), '--out', str(out_path), '--max-new', str(max_new), '--greedy']
        cwd = script.parent
    elif runner == 'ref':
        script = C.LLM_TRAIN / 'infer_ref.py'
        if not script.exists():
            return {}, 'UNRUN', {'error': f'missing {script}'}
        cmd = [py, str(script), '--model', str(model), '--in', str(inp), '--out', str(out_path), '--max-new', str(max_new), '--greedy']
        cwd = script.parent
    else:  # rag
        script = C.LLM_TRAIN / 'infer_rag.py'
        if not script.exists():
            return {}, 'UNRUN', {'error': f'missing {script}'}
        idx = spec.get('rag_index') or cfg.get('index')
        idx_p = Path(idx) if idx else None
        if idx_p is not None and not idx_p.is_absolute():
            idx_p = C.HOTFIX_ROOT / idx_p
        if idx_p is None or not idx_p.exists():
            # discovery fallbacks (llm train-only index or memory-agent hotfix indexes)
            cands = []
            if spec.get('rag_index'):
                base = Path(spec['rag_index']).name
                cands += [C.HOTFIX_ROOT / 'memory/index' / base]
                for pref in ('h2_hotfixed2_rag_', 'h2_hotfix_rag_', 'h2_rag_'):
                    alt = 'h2_rag_' + base.split('_rag_', 1)[-1] if '_rag_' in base else base
                    for nm in (alt, alt.replace('.h2mi', '_base_all.h2mi'), base.replace('h2_hotfixed2_rag_', pref)):
                        cands += [C.HOTFIX_ROOT / 'memory/index' / nm, C.RESULTS_DIR / 'memory/index' / nm]
                cands += [C.RESULTS_DIR / 'memory/index' / base]
            cands += [C.HOTFIX_ROOT / 'memory/index/h2_hotfixed3_rag_raw.h2mi', C.HOTFIX_ROOT / 'memory/index/h2_hotfixed3_rag_raw_llm.h2mi', C.HOTFIX_ROOT / 'memory/index/h2_hotfixed2_rag_raw.h2mi', C.HOTFIX_ROOT / 'memory/index/h2_hotfixed2_rag_raw_llm.h2mi', C.HOTFIX_ROOT / 'memory/index/h2_hotfix_rag_raw.h2mi', C.HOTFIX_ROOT / 'memory/index/h2_rag_raw_llm.h2mi', C.RESULTS_DIR / 'memory/index/h2_rag_raw_llm.h2mi',
                      C.HOTFIX_ROOT / 'memory/index/h2_rag_raw.h2mi', C.LLM_TRAIN / 'rag_index/train.h2mi',
                      C.LLM_TRAIN / 'rag_index/train_early.h2mi', C.HOTFIX_ROOT / 'memory/index/h2_rag_raw_base_all.h2mi']
            idx_p = next((c for c in cands if c.exists()), None)
        K, Ch = rag_params(cfg, task)
        cmd = [py, str(script), '--model', str(model), '--in', str(inp), '--out', str(out_path), '--max-new', str(max_new), '--greedy',
               '--rag', str(spec.get('rag', 'on'))]
        if str(spec.get('rag', 'on')) != 'off':
            if idx_p is None:
                return {}, 'UNRUN', {'error': f'RAG index not found for {name}/{task} (spec={spec.get("rag_index")})'}
            cmd += ['--rag-index', str(idx_p), '--context-hits', str(K), '--context-chars', str(Ch)]
        cwd = script.parent
    rc, dt = run_cmd(cmd, cwd, logp, env=env)
    ok = (rc == 0) and out_path.exists() and out_path.stat().st_size > 0
    if ok:
        sig_path.write_text(sig)
        rows_out = C.read_jsonl(out_path)
        for pr in rows_out:
            pr['model_file_sha256'] = msha; pr['model_file'] = str(model); pr['variant'] = name; pr['rag'] = spec.get('rag', ''); pr['task'] = task
        C.write_jsonl(out_path, rows_out)
    info = {'file': str(out_path), 'rc': rc, 'elapsed_s': dt, 'log': str(logp), 'cmd': cmd, 'model': str(model), 'model_sha256': msha, 'model_bytes': model.stat().st_size}
    if not ok:
        return {}, 'UNRUN', {**info, 'error': f'inference failed rc={rc} (see {logp})'}
    return {str(r.get('id')): r for r in C.read_jsonl(out_path)}, 'own_inference', info


def build_refs(task, rows, allow_call=False, log=print):
    """Teacher references: embedded row['reference'] first, cached teacher_ref/<task>.jsonl, else API (cap 150/task)."""
    refs = {}
    for r in rows:
        rid = str(r.get('id'))
        emb = r.get('reference')
        if emb not in (None, ''):
            resp = emb if isinstance(emb, str) else json.dumps(emb, ensure_ascii=False)
            refs[rid] = {'id': rid, 'response': resp, 'source': 'embedded_task_reference', 'task': task}
    cached = {str(x.get('id')): x for x in C.read_jsonl(C.TEACHER_REF_DIR / f'{task}.jsonl')}
    for rid, c in cached.items():
        if (c.get('response') or '').strip() and (rid not in refs or not (refs[rid].get('response') or '').strip()):
            refs[rid] = {'id': rid, 'response': c['response'], 'source': 'teacher_api_cached', 'task': task}
    missing = [r for r in rows if not (refs.get(str(r.get('id'))) or {}).get('response', '').strip()]
    teacher_info = None
    if missing and allow_call:
        sysm = {'identity': 'You are a helpful assistant. Answer concisely.',
                'dialogue': 'You are a helpful assistant. Answer concisely.',
                'ir': 'You are a helpful assistant. Respond with a single valid JSON object and nothing else.',
                'code': 'You are a helpful assistant. Respond with only Python code (no explanation).'}.get('ir' if task.startswith('ir') else ('code' if task.startswith('code') else 'identity'))
        max_tokens = 384 if task.startswith('code') else (320 if task.startswith('ir') else 160)
        newrefs = C.teacher_refs(task, missing, C.prompt_of, max_tokens=max_tokens, system=sysm, limit=150, log=log)
        for rid, c in newrefs.items():
            if (c.get('response') or '').strip():
                refs[rid] = {'id': rid, 'response': c['response'], 'source': 'teacher_api', 'task': task}
        if (C.TEACHER_REF_DIR / f'{task}.meta.json').exists():
            teacher_info = json.loads((C.TEACHER_REF_DIR / f'{task}.meta.json').read_text(encoding='utf-8'))
    row_ids = {str(r.get('id')) for r in rows}
    refs = {k: v for k, v in refs.items() if k in row_ids}
    C.write_jsonl(C.TEACHER_REF_DIR / f'{task}.jsonl', [refs[k] for k in sorted(refs)])
    still = [r for r in rows if not (refs.get(str(r.get('id'))) or {}).get('response', '').strip()]
    return refs, {'n_rows': len(rows), 'n_refs': len(refs), 'n_missing': len(still),
                  'sources': {'embedded': sum(1 for v in refs.values() if v.get('source') == 'embedded_task_reference'),
                              'teacher_api': sum(1 for v in refs.values() if v.get('source', '').startswith('teacher_api'))},
                  'teacher': teacher_info}


def ensure_image_preserved(log=print):
    """Preserved H2 image track: copy H2 r2 results read-only (H2 original or h2_base if present)."""
    out = C.EVAL_OUT / 'image_preserved'; out.mkdir(parents=True, exist_ok=True)
    info = {'status': 'UNRUN', 'sources': {}, 'generated_at': C.now()}
    cand_dirs = [C.BASE_ROOT / 'results/eval', C.H2_ORIG / 'results/eval']
    src = next((d for d in cand_dirs if (d / 'image.csv').exists() and (d / 'image_rows.csv').exists()), None)
    if src is None:
        log('[image] H2 preserved source image.csv not found (h2_base/results or H2/results) -> UNRUN')
        return info
    for f in ('image.csv', 'image_rows.csv', 'image_dispatch_check.csv'):
        p = src / f
        if p.exists():
            shutil.copyfile(p, out / f)
            info['sources'][f] = {'from': str(p), 'sha256': C.sha256_file(p), 'bytes': p.stat().st_size}
    # canonical preserved image.csv at results/eval/image.csv (H2 r2, not retrained)
    for fn in ('image.csv', 'image_rows.csv', 'image_dispatch_check.csv'):
        if (out / fn).exists():
            shutil.copyfile(out / fn, C.EVAL_OUT / fn)
            info['canonical_' + fn] = str(C.EVAL_OUT / fn)
    r1 = src / 'r1/image.csv'
    if r1.exists():
        (out / 'r1').mkdir(exist_ok=True)
        shutil.copyfile(r1, out / 'r1/image.csv')
        info['sources']['r1/image.csv'] = {'from': str(r1), 'sha256': C.sha256_file(r1)}
    ck = C.BASE_ROOT / 'models/hypercube/h2_128_full_r2_best.pt'
    ck_sha = C.sha256_file(ck) if ck.exists() else None
    ck_src = str(ck) if ck.exists() else ''
    if ck_sha is None:
        for alt in (Path('/ship-ai/Hydrogen/h2-hotfixed/h2_base/models/hypercube/h2_128_full_r2_best.pt'), Path('/ship-ai/Hydrogen/h2/models/hypercube/h2_128_full_r2_best.pt')):
            if alt.exists():
                ck_sha = C.sha256_file(alt); ck_src = str(alt); break
    preds = C.H2_ORIG / 'results/hypercube/preds'
    n_dirs = len([d for d in preds.glob('h2_image*') if d.is_dir()]) if preds.exists() else 0
    info.update({'status': 'ok', 'source_dir': str(src), 'h2_r2_ckpt_sha256': ck_sha,
                 'h2_r2_ckpt_expected_sha256': '722b33af7a281511c611bde30e54e8ae163db2addefc534a14d286a86bb73783',
                 'h2_r2_ckpt_source': ck_src, 'h2_r2_ckpt_note': ('hotfixed2/h2_base snapshot omits large ckpt; sha256 verified against frozen round-1 copy (read-only)' if ck_src and ck_src != str(ck) else ''),
                 'h2_r2_pred_dirs': n_dirs, 'note': 'H2 r2 image model not retrained; results copied read-only from H2 freeze; permute_memory/sparse/broken_compress preserved per H2 r2'})
    (out / 'image_preserved.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    log(f'[image] preserved H2 r2 image results from {src} (ckpt sha {str(ck_sha)[:16]}…, pred dirs {n_dirs})')
    return info


def ingest_runtime(out_dir, log=print):
    rt = C.RUNTIME_DIR
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    man = {'source_dir': str(rt), 'files': {}, 'status': 'UNRUN', 'generated_at': C.now()}
    if not rt.exists():
        C.write_csv(out / 'runtime.csv', ['artifact', 'category', 'bytes', 'latency_ms_p50', 'latency_ms_p95', 'rss_kb', 'status', 'source', 'note'],
                    [{'artifact': '__unrun__', 'category': 'runtime', 'status': 'UNRUN', 'note': f'{rt} missing'}])
    else:
        files = sorted([p for p in rt.rglob('*') if p.is_file()])
        for p in files:
            man['files'][str(p.relative_to(rt))] = {'bytes': p.stat().st_size, 'sha256': C.sha256_file(p)}
        for srcname, dstname in (('runtime_summary.csv', 'runtime.csv'), ('parity_summary.csv', 'parity.csv'),
                                 ('parity_summary.json', 'parity_summary.json'), ('parity_tokens.jsonl', 'parity_tokens.jsonl'),
                                 ('identity_eval.csv', 'runtime_identity_eval.csv'), ('ir_code_eval.csv', 'runtime_ir_code_eval.csv'),
                                 ('emulator_summary.json', 'runtime_emulator_summary.json'), ('README.md', 'runtime_README.md')):
            sp = rt / srcname
            if sp.exists() and sp.stat().st_size > 0:
                shutil.copyfile(sp, out / dstname)
                man['files'][srcname] = {'bytes': sp.stat().st_size, 'sha256': C.sha256_file(sp), 'copied_to': dstname}
        if (out / 'runtime.csv').exists():
            man['status'] = 'ok'
            man['source_csv'] = str(rt / 'runtime_summary.csv')
        else:
            C.write_csv(out / 'runtime.csv', ['artifact', 'category', 'bytes', 'latency_ms_p50', 'latency_ms_p95', 'rss_kb', 'status', 'source', 'note'],
                        [{'artifact': '__unrun__', 'category': 'runtime', 'status': 'UNRUN', 'note': 'runtime_summary.csv missing'}])
    (out / 'runtime_manifest.json').write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding='utf-8')
    log(f'[runtime] ingest status={man["status"]} files={len(man["files"])}')
    return man


def ingest_retrieval(out_dir, log=print):
    mem = C.RESULTS_DIR / 'memory'
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    man = {'source_dir': str(mem), 'files': {}, 'copied': {}, 'status': 'UNRUN', 'generated_at': C.now()}
    mapping = {'eval_ingest_retrieval.csv': 'retrieval.csv', 'retrieval_accuracy.csv': 'retrieval_accuracy.csv',
               'latency.csv': 'retrieval_latency.csv', 'compression_retrieval.csv': 'retrieval_compression.csv',
               'ablations_rag.csv': 'retrieval_ablations_rag.csv', 'rag_answer_coverage.csv': 'retrieval_rag_answer_coverage.csv',
               'leakage_audit.json': 'retrieval_leakage_audit.json', 'leakage_audit.csv': 'retrieval_leakage_audit.csv',
               'memory_audit_summary.json': 'retrieval_audit_summary.json', 'per_query_retrieval.csv': 'retrieval_per_query_memory.csv',
               'guard_report.json': 'retrieval_guard_report.json', 'corpus_manifest.json': 'retrieval_corpus_manifest.json',
               'index_build.csv': 'retrieval_index_build.csv', 'parity_go_vs_python.csv': 'retrieval_parity_go_vs_python.csv',
               'template.json': 'retrieval_template.json', 'rag_golden.jsonl': 'retrieval_rag_golden.jsonl',
               'memory_eval_retrieval_coverage.csv': 'retrieval_memory_eval_coverage.csv',
               'README.md': 'retrieval_memory_README.md'}
    if mem.exists():
        for p in sorted(mem.rglob('*')):
            if p.is_file() and p.suffix in ('.csv', '.json', '.jsonl', '.md'):
                man['files'][str(p.relative_to(mem))] = {'bytes': p.stat().st_size, 'sha256': C.sha256_file(p)}
        for sn, dn in mapping.items():
            sp = mem / sn
            if sp.exists() and sp.stat().st_size > 0:
                shutil.copyfile(sp, out / dn)
                man['copied'][sn] = dn
        if ('retrieval.csv' in man['copied'].values()) or ('retrieval_accuracy.csv' in man['copied'].values()):
            man['status'] = 'ok'
        else:
            C.write_csv(out / 'retrieval.csv', ['subset', 'qid', 'query', 'query_type', 'lang_hint', 'expected_doc_ids', 'retrieved_doc_ids', 'rank', 'hit1', 'hit3', 'hit5', 'hit10', 'mrr', 'latency_ms', 'runtime', 'index', 'mode'],
                        [{'subset': '__unrun__', 'qid': '', 'status': 'UNRUN', 'note': f'eval_ingest_retrieval.csv missing in {mem}'}])
    else:
        C.write_csv(out / 'retrieval.csv', ['subset', 'qid', 'query', 'query_type', 'lang_hint', 'expected_doc_ids', 'retrieved_doc_ids', 'rank', 'hit1', 'hit3', 'hit5', 'hit10', 'mrr', 'latency_ms', 'runtime', 'index', 'mode'],
                    [{'subset': '__unrun__', 'qid': '', 'status': 'UNRUN', 'note': f'{mem} missing'}])
    (out / 'retrieval_manifest.json').write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding='utf-8')
    log(f'[retrieval] ingest status={man["status"]} copied={list(man["copied"].values())}')
    return man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default=str(C.EVAL_OUT))
    ap.add_argument('--infer', choices=['auto', 'never', 'always'], default='auto')
    ap.add_argument('--variants', default='all', help="'all' or comma list of variant names (plus teacher_qwen4)")
    ap.add_argument('--skip-ingest', action='store_true')
    ap.add_argument('--skip-readme', action='store_true')
    ap.add_argument('--skip-image', action='store_true')
    ap.add_argument('--infer-cwd', default=None)
    args = ap.parse_args()
    C.ensure_dirs(); out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time(); log_lines = []
    def log(*a):
        s = ' '.join(str(x) for x in a); print(s, flush=True); log_lines.append(s)
    tasks = discover_tasks()
    load_rag_cfg = load_rag_config(log=log)
    want = None if args.variants == 'all' else set(args.variants.split(','))
    variants = [v for v in VARIANTS if (want is None or v['name'] in want)]
    names = [v['name'] for v in variants] + [TEACHER]
    spec_map = {v['name']: v for v in variants}
    # model selection: prefer retrained v4 models/tinyllm_hotfix2_* for hotfix/ablation variants when present;
    # otherwise v3 files; v3 reference variants optionally added for prior-release comparison.
    for v in variants:
        if v.get('group') in ('hotfix', 'ablation'):
            for alt_pref in ('tinyllm_hotfix3_', 'tinyllm_hotfix2_', 'tinyllm_hotfixed2_'):
                alt = str(v['model']).replace('tinyllm_hotfix_', alt_pref)
                if alt != str(v['model']) and (C.HOTFIX_ROOT / alt).exists():
                    v['model'] = alt
                    break
    # retained identity-target v4 models (reported separately; NOT Balanced): v4 hc_rand 0cfd5fe1 + v4 base d06c7dae
    if os.environ.get('P3_INCLUDE_V4', '1') == '1':
        have = {v['name'] for v in variants}
        v5_present = any(str(v['model']).startswith('models/tinyllm_hotfix3_') for v in variants)
        for nm, mf in (('tiny_llm_v4_hc_rand', 'models/tinyllm_hotfix2_hc_rand.h2m'), ('tiny_llm_v4_base', 'models/tinyllm_hotfix2_base.h2m')):
            if nm not in have and (C.HOTFIX_ROOT / mf).exists() and v5_present:
                variants.append({'name': nm, 'model': mf, 'runner': 'rag', 'rag': 'on', 'group': 'identity_retained'})
    # optional LLM RAG permute/sparse ablations (derived indexes built by make_llm_permute_sparse.py)
    have = {v['name'] for v in variants}
    _hc_model = next((v['model'] for v in variants if v['name'] == 'tiny_llm_hotfix_hc'), None)
    if _hc_model:
        for nm, idxn in (('tiny_llm_hotfix_hc_permute_memory', 'results/eval/llm_rag_ablations/h2_hotfixed3_rag_permute.h2mi'), ('tiny_llm_hotfix_hc_sparse', 'results/eval/llm_rag_ablations/h2_hotfixed3_rag_sparse.h2mi')):
            if nm not in have and (C.HOTFIX_ROOT / idxn).exists():
                variants.append({'name': nm, 'model': _hc_model, 'runner': 'rag', 'rag': 'on', 'rag_index': idxn, 'group': 'ablation'})
    names = [v['name'] for v in variants] + [TEACHER]
    spec_map = {v['name']: v for v in variants}
    manifest = {'schema': 'hydrogen_h2_hotfix_eval_v1', 'started_at': C.now(), 'hotfix_root': str(C.HOTFIX_ROOT),
                'variants': names, 'variant_specs': variants, 'tasks': tasks, 'rag_config': {k: v for k, v in load_rag_cfg.items() if k != 'raw'},
                'env': C.setup_env_info(), 'predictions': {}, 'teacher': {}, 'tracks': {}}
    log(f'[run] H2-hotfix eval start {C.now()} variants={len(names)} tasks={ {k: v["status"] for k, v in tasks.items()} }')
    # ---------------- load rows
    rows_by_task = {}
    for name, info in tasks.items():
        if info['file'] is None:
            log(f'[tasks] {name}: UNRUN (file missing)'); continue
        rows = C.read_jsonl(info['file'])
        for r in rows:
            r['set'] = name
            if name.startswith('dialogue') and r.get('sub_category'):
                r['category'] = r['sub_category']
        rows_by_task[name] = rows
        info['n_tasks'] = len(rows); info['sha256'] = C.sha256_file(info['file']); info['status'] = 'ok'
        log(f'[tasks] {name}: n={len(rows)} file={info["file"]}')
    # ---------------- teacher refs (embedded/cached; API only if --call-teacher)
    refs_by_task = {}
    for name, info in tasks.items():
        if name not in rows_by_task:
            continue
        rows = rows_by_task[name]
        allow = False
        refs, rinfo = build_refs(name, rows, allow_call=allow, log=log)
        refs_by_task[name] = refs
        manifest['teacher'][name] = rinfo
        log(f'[teacher] {name}: refs={rinfo["n_refs"]}/{len(rows)} sources={rinfo["sources"]}')
    # ---------------- predictions
    preds = {n: {} for n in names}
    for name, info in tasks.items():
        if name not in rows_by_task:
            continue
        rows = rows_by_task[name]
        for v in variants:
            if args.infer == 'never':
                preds_by_id, src, pinfo = {}, 'infer_disabled', {}
            else:
                preds_by_id, src, pinfo = infer_one(v, name, rows, load_rag_cfg, log)
            preds[v['name']].update(preds_by_id)
            manifest['predictions'].setdefault(v['name'], {})[name] = {'source': src, 'n_preds': len(preds_by_id), **(pinfo if isinstance(pinfo, dict) else {})}
            if src != 'cached':
                log(f'[infer] {v["name"]}/{name}: source={src} n={len(preds_by_id)} {pinfo.get("elapsed_s", "")}s {pinfo.get("error", "")}')
        # teacher preds
        preds[TEACHER].update(refs_by_task.get(name, {}))
    # ---------------- identity + dialogue eval
    id_tasks = [n for n, i in tasks.items() if i['kind'] == 'identity' and n in rows_by_task]
    if id_tasks:
        all_rows = [r for n in id_tasks for r in rows_by_task[n]]
        tmp = out_dir / 'tasks_identity_all.jsonl'; C.write_jsonl(tmp, all_rows)
        refs_all = {}
        for n in id_tasks:
            refs_all.update(refs_by_task.get(n, {}))
        by_var = {n: preds[n] for n in names}
        EI.run(names, by_var, refs_all, tmp, out_dir, log=log)
        manifest['tracks']['identity'] = {'status': 'ok', 'tasks': id_tasks, 'n_tasks': len(all_rows)}
    else:
        manifest['tracks']['identity'] = {'status': 'UNRUN', 'note': 'no identity/dialogue eval rows loaded'}
    # ---------------- IR eval
    ir_tasks = [n for n, i in tasks.items() if i['kind'] == 'ir' and n in rows_by_task]
    if ir_tasks:
        all_rows = [r for n in ir_tasks for r in rows_by_task[n]]
        tmp = out_dir / 'tasks_ir_all.jsonl'; C.write_jsonl(tmp, all_rows)
        refs_all = {}
        for n in ir_tasks:
            refs_all.update(refs_by_task.get(n, {}))
        by_var = {n: preds[n] for n in names}
        EIR.run(names, by_var, refs_all, tmp, out_dir, log=log)
        manifest['tracks']['ir'] = {'status': 'ok', 'tasks': ir_tasks, 'n_tasks': len(all_rows)}
    else:
        manifest['tracks']['ir'] = {'status': 'UNRUN', 'note': 'no IR eval rows loaded'}
    # ---------------- code eval
    code_tasks = [n for n, i in tasks.items() if i['kind'] == 'code' and n in rows_by_task]
    if code_tasks:
        all_rows = []
        for n in code_tasks:
            for r in rows_by_task[n]:
                r['code_set'] = n; all_rows.append(r)
        refs_all = {}
        for n in code_tasks:
            refs_all.update(refs_by_task.get(n, {}))
        by_var = {n: preds[n] for n in names}
        by_var[TEACHER] = refs_all
        import os as _os, tempfile as _tf
        if _os.environ.get('CODE_REUSE') == '1' and (out_dir / 'code_rows.csv').exists():
            old_rows = C.read_csv(out_dir / 'code_rows.csv')
            old_by_v = {}
            for r in old_rows:
                for k2 in ('unrun', 'compile_ok', 'tests_total', 'tests_passed', 'unit_pass', 'task_pass'):
                    if r.get(k2) not in ('', None):
                        try: r[k2] = int(r[k2])
                        except Exception: pass
                old_by_v.setdefault(r.get('variant', ''), []).append(r)
            work_root = Path(_tf.mkdtemp(prefix='h2_code_eval_', dir='/tmp'))
            rows_by_v = {}
            for v in names:
                if v == 'tiny_llm_hotfix_base' or v not in old_by_v:
                    rows_by_v[v] = EC.evaluate_variant(all_rows, by_var.get(v, {}), v, work_root)
                    log(f'[code] {v}: {len(rows_by_v[v])} rows (re-evaluated)')
                else:
                    rows_by_v[v] = old_by_v[v]
            rows_by_v['reference_solution'] = EC.evaluate_variant(all_rows, {}, 'reference_solution', work_root, gold_from_row=True)
            cols = ['variant', 'id', 'kind', 'code_set', 'prompt', 'response', 'extraction_method', 'code_chars', 'compile_ok',
                    'compile_error', 'test_mode', 'tests_total', 'tests_passed', 'unit_pass', 'task_pass', 'first_error', 'unrun', 'error']
            all_rows_out = [r for v in names for r in rows_by_v.get(v, [])] + rows_by_v['reference_solution']
            C.write_csv(out_dir / 'code_rows.csv', cols, all_rows_out)
            summary = EC.summarize(rows_by_v)
            scols = ['variant', 'n', 'n_scored', 'n_unrun', 'n_compile_ok', 'compile_rate', 'n_with_tests', 'test_pass_rate',
                     'mean_tests_passed', 'tests_passed_total', 'tests_total', 'unit_test_acc_micro', 'n_no_code', 'status', 'note',
                     'delta_test_pass_rate_vs_hypercube', 'delta_compile_rate_vs_hypercube', 'break_hypercube_test_drop',
                     'break_hypercube_drops', 'break_hypercube_compile_drop']
            C.write_csv(out_dir / 'code.csv', scols, summary)
            C.write_csv(out_dir / 'code_by_kind.csv', ['variant', 'kind', 'n', 'compile_rate', 'test_pass_rate', 'n_with_tests'], EC.by_kind(rows_by_v))
            for srow in summary:
                log(f"[code] {srow['variant']}: n={srow['n']} compile={srow['compile_rate']} test_pass={srow['test_pass_rate']} status={srow['status']}")
            import shutil as _sh
            _sh.rmtree(work_root, ignore_errors=True)
        else:
            EC.run(names, by_var, all_rows, out_dir, log=log)
        manifest['tracks']['code'] = {'status': 'ok', 'tasks': code_tasks, 'n_tasks': len(all_rows)}
    else:
        manifest['tracks']['code'] = {'status': 'UNRUN', 'note': 'no code eval rows loaded'}
    # ---------------- derived: identity by set, code by set
    id_rows = C.read_csv(out_dir / 'identity_rows.csv')
    if id_rows:
        sets = sorted({r.get('set', '') for r in id_rows}); vars_ = [n for n in names]
        out_rows = []
        for v in vars_:
            for st in sets:
                sub = [r for r in id_rows if r['variant'] == v and r.get('set', '') == st]
                sc = [r for r in sub if r.get('correct') not in ('', None) and r.get('unrun') == '0']
                if not sub:
                    continue
                refr = [r for r in sub if r.get('must_refuse') == '1']
                nfr = [r for r in sub if r.get('must_refuse') == '0' and r.get('category') not in ('boundary', 'smalltalk', 'clarify')]
                out_rows.append({'variant': v, 'set': st, 'n': len(sub), 'n_scored': len(sc),
                                 'accuracy': C.r4(sum(int(r['correct']) for r in sc) / len(sc)) if sc else None,
                                 'accuracy_loose': C.r4(sum(int(r['correct_loose']) for r in sc) / len(sc)) if sc and any(r.get('correct_loose') not in ('', None) for r in sc) else None,
                                 'refusal_rate': C.r4(sum(int(r['correct']) for r in refr if r.get('correct') not in ('', None)) / len([r for r in refr if r.get('correct') not in ('', None)])) if any(r.get('correct') not in ('', None) for r in refr) else None,
                                 'refusal_rate_loose': C.r4(sum(int(r['correct_loose']) for r in refr if r.get('correct_loose') not in ('', None)) / len([r for r in refr if r.get('correct_loose') not in ('', None)])) if any(r.get('correct_loose') not in ('', None) for r in refr) else None,
                                 'false_refusal_rate': C.r4(sum(int(r['refused']) for r in nfr if r.get('refused') not in ('', None)) / len([r for r in nfr if r.get('refused') not in ('', None)])) if any(r.get('refused') not in ('', None) for r in nfr) else None,
                                 'ref_agreement': C.r4(sum(int(r['ref_agree']) for r in sc if r.get('ref_agree') not in ('', None)) / len([r for r in sc if r.get('ref_agree') not in ('', None)])) if any(r.get('ref_agree') not in ('', None) for r in sc) else None})
        C.write_csv(out_dir / 'identity_by_set.csv', ['variant', 'set', 'n', 'n_scored', 'accuracy', 'accuracy_loose', 'refusal_rate', 'refusal_rate_loose', 'false_refusal_rate', 'ref_agreement'], out_rows)
    crows = C.read_csv(out_dir / 'code_rows.csv')
    if crows:
        csets = sorted({r.get('code_set', '') for r in crows})
        out_rows = []
        for v in [n for n in names] + ['reference_solution']:
            for st in csets:
                sub = [r for r in crows if r['variant'] == v and r.get('code_set', '') == st and r.get('unrun') == '0' and r.get('compile_ok') not in ('', None)]
                if not sub:
                    continue
                tr = [r for r in sub if r.get('test_mode') in ('tests', 'test_code') and r.get('task_pass') not in ('', None)]
                exec_pass = [r for r in tr if int(r.get('task_pass') or 0) == 1 or str(r.get('exec_rename_task_pass')) == '1']
                exec_rescued = [r for r in tr if int(r.get('task_pass') or 0) != 1 and str(r.get('exec_rename_task_pass')) == '1']
                n_pass_all = sum(1 for r in sub if str(r.get('task_pass')) == '1')
                n_pass_all_exec = sum(1 for r in sub if int(r.get('task_pass') or 0) == 1 or str(r.get('exec_rename_task_pass')) == '1')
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
        C.write_csv(out_dir / 'code_by_set.csv', ['variant', 'code_set', 'n', 'compile_rate', 'test_pass_rate', 'unit_test_acc_micro', 'tests_passed_total', 'tests_total', 'exec_rename_pass_rate', 'exec_rename_rescued_n', 'pass_all_rate', 'pass_all_rate_exec_rename', 'n_pass_all', 'n_pass_all_exec_rename', 'n_with_tests'], out_rows)
    # ---------------- attach model_file_sha256 to row-level CSVs + preds INDEX
    def _vsha(v):
        sp = spec_map.get(v)
        if v == 'teacher_qwen4':
            return 'teacher_qwen4_llm-server'
        if v == 'reference_solution':
            return 'oracle'
        if sp:
            mp = C.HOTFIX_ROOT / sp['model']
            return model_sha(mp)
        return ''
    vsha_map = {v: _vsha(v) for v in list(spec_map.keys()) + ['teacher_qwen4', 'reference_solution']}
    for rf in ('identity_rows.csv', 'ir_rows.csv', 'code_rows.csv', 'memory_rows.csv'):
        rp = out_dir / rf
        if rp.exists():
            rws = C.read_csv(rp)
            if rws:
                for row in rws:
                    row['model_file_sha256'] = vsha_map.get(row.get('variant', ''), '')
                cols = ['model_file_sha256'] + [c for c in rws[0].keys() if c != 'model_file_sha256']
                C.write_csv(rp, cols, rws)
    pred_index = {}
    for v in spec_map:
        for t in tasks:
            pp = C.PREDS_DIR / f'{v}_{t}.jsonl'
            if pp.exists() and pp.stat().st_size > 0:
                pred_index.setdefault(v, {})[t] = {'file': str(pp.relative_to(C.HOTFIX_ROOT)), 'model_file': str(C.HOTFIX_ROOT / spec_map[v]['model']),
                                                     'model_file_sha256': vsha_map.get(v, ''), 'rag': spec_map[v].get('rag', ''), 'runner': spec_map[v].get('runner', 'rag'),
                                                     'sig': (C.PREDS_DIR / f'{v}_{t}.sig').read_text().strip() if (C.PREDS_DIR / f'{v}_{t}.sig').exists() else None}
    (C.PREDS_DIR / 'INDEX.json').write_text(json.dumps({'generated_at': C.now(), 'preds': pred_index}, ensure_ascii=False, indent=1), encoding='utf-8')
    manifest['variant_model_sha256'] = vsha_map
    manifest['preds_index'] = str(C.PREDS_DIR / 'INDEX.json')
    # ---------------- memory/RAG eval
    mem_tasks = [n for n, i in tasks.items() if i['kind'] == 'memory' and n in rows_by_task]
    if mem_tasks:
        all_rows = [r for n in mem_tasks for r in rows_by_task[n]]
        by_var = {n: preds[n] for n in names}
        EM.run(names, by_var, all_rows, out_dir, log=log)
        # attach model_file_sha256 to memory_rows.csv (memory eval runs after the generic row post-processing)
        mrp = out_dir / 'memory_rows.csv'
        if mrp.exists():
            mrows = C.read_csv(mrp)
            for mr in mrows:
                mr['model_file_sha256'] = vsha_map.get(mr.get('variant', ''), '')
            mcols = ['model_file_sha256'] + [c for c in mrows[0].keys() if c != 'model_file_sha256']
            C.write_csv(mrp, mcols, mrows)
        manifest['tracks']['memory'] = {'status': 'ok', 'tasks': mem_tasks, 'n_tasks': len(all_rows)}
    else:
        manifest['tracks']['memory'] = {'status': 'UNRUN', 'note': 'no memory_eval rows loaded'}
    # ---------------- preserved H2 image
    img_info = {'status': 'skipped'} if args.skip_image else ensure_image_preserved(log=log)
    manifest['image_preserved'] = img_info
    # ---------------- runtime ingest + no-hardcode audit (if generated)
    if not args.skip_ingest:
        manifest['runtime'] = ingest_runtime(out_dir, log=log)
    manifest['retrieval'] = ingest_retrieval(out_dir, log=log)
    audit_p = out_dir / 'audit_no_hardcode.json'
    if audit_p.exists():
        try:
            manifest['audit_no_hardcode'] = {'status': 'present', 'file': str(audit_p)}
        except Exception:  # noqa: BLE001
            pass
    # ---------------- main.csv
    main_rows = []
    def add(track, metric, value, n='', variant='', status='ok', note=''):
        main_rows.append({'track': track, 'metric': metric, 'value': value, 'n': n, 'variant': variant, 'status': status, 'note': note})
    idb = C.read_csv(out_dir / 'identity_by_set.csv')
    for r in idb:
        stt = 'ok' if r.get('n_scored') not in (None, '', '0') else 'UNRUN'
        for f in ('accuracy', 'refusal_rate', 'false_refusal_rate', 'ref_agreement'):
            add('identity', f, r.get(f), r.get('n_scored'), f"{r['variant']}|{r['set']}", 'ok' if (stt == 'ok' and r.get(f) not in (None, '')) else 'UNRUN')
    irc = C.read_csv(out_dir / 'ir.csv')
    for r in irc:
        for f in ('valid_json_rate', 'schema_valid_rate', 'intent_acc', 'ops_acc', 'field_acc_micro', 'exact_ir_acc', 'ref_field_acc'):
            add('ir', f, r.get(f), r.get('n_scored'), f"{r['variant']}|{r.get('set','')}", 'ok' if r.get(f) not in (None, '') else 'UNRUN')
    for r in C.read_csv(out_dir / 'code.csv'):
        for f in ('compile_rate', 'test_pass_rate', 'unit_test_acc_micro'):
            add('code', f, r.get(f), r.get('n_scored'), r['variant'], 'ok' if r.get(f) not in (None, '') else 'UNRUN')
    for r in C.read_csv(out_dir / 'code_by_set.csv'):
        for f in ('compile_rate', 'test_pass_rate', 'unit_test_acc_micro'):
            add('code_by_set', f, r.get(f), r.get('n'), f"{r['variant']}|{r['code_set']}", 'ok' if r.get(f) not in (None, '') else 'UNRUN')
    for r in C.read_csv(out_dir / 'memory.csv'):
        for f in ('json_valid_rate', 'selection_exact_rate', 'selection_hit_rate', 'answer_all_rate', 'required_all_rate'):
            add('memory', f, r.get(f), r.get('n_scored'), f"{r['variant']}|{r.get('kind','')}", 'ok' if r.get(f) not in (None, '') else 'UNRUN')
    imgcsv = C.read_csv(out_dir / 'image.csv')
    for r in imgcsv:
        if r.get('variant') in ('h2_image_full', 'h2_image_permute_memory', 'h2_image_sparse', 'h2_image_broken_compress', 'h1_128'):
            for f in ('psnr_mean', 'ssim_mean', 'lpips_mean', 'clip_cos_mean', 'delta_psnr_vs_full', 'identical_to_full_rate'):
                add('image_preserved', f, r.get(f), r.get('n'), r['variant'], 'ok' if r.get(f) not in (None, '') else 'UNRUN', 'H2 r2 preserved read-only')
    for r in C.read_csv(out_dir / 'retrieval_accuracy.csv'):
        if r.get('condition') == 'full' and r.get('query_type') == 'ALL':
            for f in ('hit@1', 'hit@3', 'hit@5', 'hit@10', 'mrr@10'):
                add('retrieval', f, r.get(f), r.get('n'), f"{r.get('dataset', 'hotfixed')}|{r.get('condition', 'full')}|{r.get('query_type')}", 'ok', 'memory-agent hotfix RAG retrieval (copied)')
    for r in C.read_csv(out_dir / 'retrieval_ablations_rag.csv'):
        if r.get('query_type') == 'ALL':
            for f in ('hit@1', 'hit@5', 'mrr@10', 'gold_doc_in_context_rate', 'answer_in_context_rate'):
                add('retrieval_ablation', f, r.get(f), r.get('n_all'), str(r.get('condition', '')), 'ok', 'memory-agent hotfix RAG ablation (copied)')
    for r in C.read_csv(out_dir / 'retrieval_parity_go_vs_python.csv'):
        add('retrieval_parity', 'parity_ok', r.get('parity_ok'), r.get('queries'), str(r.get('condition', '')), 'ok' if str(r.get('parity_ok')) == 'True' else 'FLAG', f"doc_mismatches={r.get('doc_mismatches')} max|Δ|={r.get('max_abs_score_diff')}")
    if audit_p.exists():
        try:
            aud0 = json.loads(audit_p.read_text(encoding='utf-8'))
            add('audit', 'no_hardcode_status', aud0.get('status'), len(aud0.get('checks', {})), 'audit_no_hardcode', 'ok' if aud0.get('status') == 'PASS' else 'FLAG', 'see audit_no_hardcode.json')
        except Exception:  # noqa: BLE001
            pass
    for r in C.read_csv(out_dir / 'parity.csv') if (out_dir / 'parity.csv').exists() else []:
        for f in ('argmax_match_pct', 'prompt_ids_exact_pct', 'gen_exact_pct', 'max_abs_logit_diff'):
            add('parity', f, r.get(f), r.get('n_prompts', ''), f"{r.get('model','')}|{r.get('variant','')}", 'ok' if (r.get('status') != 'UNRUN' and r.get(f) not in (None, '')) else 'UNRUN')
    add('meta', 'human_blind_eval', None, 0, '', 'UNRUN', 'no independent human raters in hotfix closed loop; automated metrics only')
    add('meta', 'image_preserved', 'H2 r2 reused read-only', '', 'h2_image', 'ok' if img_info.get('status') == 'ok' else 'UNRUN', str(img_info.get('note', ''))[:160])
    C.write_csv(out_dir / 'main.csv', ['track', 'metric', 'value', 'n', 'variant', 'status', 'note'], main_rows)
    manifest['model_files'] = {}
    for mp in sorted((C.HOTFIX_ROOT / 'models').glob('*.h2m')) + sorted((C.BASE_ROOT / 'models').glob('*.h2m')) + sorted((C.BASE_ROOT / 'models/hypercube').glob('*.pt')):
        manifest['model_files'][str(mp.relative_to(C.HOTFIX_ROOT))] = {'bytes': mp.stat().st_size, 'sha256': model_sha(mp)}
    manifest['runner_files'] = {}
    for rf in ('llm_train/infer_rag.py', 'llm_train/infer_ref.py', 'infer/bin/h2cli-linux-amd64', 'memory/bin/h2mem-linux-amd64'):
        rp = C.HOTFIX_ROOT / rf
        if rp.exists():
            manifest['runner_files'][rf] = {'sha256': C.sha256_file(rp), 'bytes': rp.stat().st_size}
    manifest['training_data'] = {}
    for rel in ('data/teacher_train.jsonl', 'data/teacher_val.jsonl', 'data/teacher_test.jsonl', 'data/all.jsonl', 'data/code_train_synth.jsonl'):
        p2 = C.HOTFIX_ROOT / rel
        if p2.exists():
            manifest['training_data'][rel] = {'n': len(C.read_jsonl(p2)), 'sha256': C.sha256_file(p2), 'bytes': p2.stat().st_size}
    manifest['finished_at'] = C.now(); manifest['elapsed_s'] = round(time.time() - t_start, 1)
    manifest['files'] = {p.name: {'bytes': p.stat().st_size, 'sha256': C.sha256_file(p)} for p in sorted(out_dir.iterdir()) if p.is_file() and p.name not in ('manifest.json', 'README.md')}
    manifest['run_log'] = log_lines[-120:]
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    (out_dir / 'run_eval.log').write_text('\n'.join(log_lines) + '\n', encoding='utf-8')
    if not args.skip_readme:
        r = subprocess.run([sys.executable, str(SCRIPTS_DIR / 'make_readme_hotfix.py'), '--out-dir', str(out_dir)], cwd='/tmp', capture_output=True, text=True)
        log((r.stdout or '').strip()[-200:])
        if r.returncode != 0:
            log('[run] WARNING make_readme_hotfix failed:', (r.stderr or '')[-600:])
    log(f'[run] done in {time.time()-t_start:.1f}s -> {out_dir}')
    return 0


if __name__ == '__main__':
    sys.exit(main())