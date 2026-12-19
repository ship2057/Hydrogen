#!/usr/bin/env python3
"""Hydrogen H2 evaluation orchestrator (remote host).

Runs: identity/boundary, IR, code (py_compile + unit tests), ingests retrieval (memory-agent)
and runtime (android-agent) artifacts, reads image CSVs produced locally (H2-vs-H1 on 150 zh
evens), writes results/eval/*.csv + manifest.json + README.md.

Predictions:
  * preferred: run llm-agent's infer_ref.py on the exact eval prompts for each .h2m variant
    (tiny_llm -> tinyllm_base.h2m, tiny_llm_hypercube -> tinyllm_hc.h2m, tiny_llm_no_exec ->
    tinyllm_hc_rand.h2m); outputs results/eval/preds/<variant>_<task>.jsonl (+ combined).
  * fallback: existing prediction JSONLs at results/eval/preds/<variant>.jsonl or
    results/llm/preds/{baseline,hypercube,break_hypercube}.jsonl (recorded in manifest).
  * teacher_qwen4: embedded task-row `reference` / `teacher_response` (data-agent teacher run),
    else teacher API call for missing ids (<=150/task; read-only; never used for training).

Usage: python3 eval/scripts/run_eval.py [--infer auto|never|always] [--call-teacher]
"""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C
import eval_identity as EI
import eval_ir as EIR
import eval_code as EC
import eval_ingest as EIN

# canonical variant -> candidate llm-agent prediction names
PRED_ALIASES = {
    'tiny_llm': ['tiny_llm', 'baseline', 'tinyllm_base', 'tiny_llm_base'],
    'tiny_llm_hypercube': ['tiny_llm_hypercube', 'hypercube', 'tinyllm_hc', 'tiny_llm_hc'],
    'tiny_llm_hc_rand': ['tiny_llm_hc_rand', 'break_hypercube', 'tiny_llm_no_exec', 'no_exec', 'tinyllm_hc_rand'],
}
MODEL_ALIASES = {
    'tiny_llm': ['tinyllm_base.h2m', 'tinyllm_baseline.h2m', 'base.h2m', 'tiny_llm.h2m'],
    'tiny_llm_hypercube': ['tinyllm_hc.h2m', 'tinyllm_hypercube.h2m', 'hc.h2m', 'tiny_llm_hypercube.h2m'],
    'tiny_llm_hc_rand': ['tinyllm_hc_rand.h2m', 'tinyllm_no_exec.h2m', 'tinyllm_hc_break.h2m', 'break_hypercube.h2m'],
}
INFER_SCRIPTS = ['llm_from_scratch/infer_ref.py', 'llm_from_scratch/infer.py', 'llm_from_scratch/infer_eval.py']
MAX_NEW = {'identity': 96, 'ir': 256, 'code': 320}
SCRIPTS_DIR = Path(__file__).resolve().parent


def find_model(variant):
    for base in (C.MODELS_DIR, C.H2_ROOT / 'models' / 'llm', C.H2_ROOT / 'llm_from_scratch' / 'models'):
        for name in MODEL_ALIASES.get(variant, []):
            p = base / name
            if p.exists() and p.stat().st_size > 0:
                return p
    return None


def find_infer_script(explicit=None):
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = C.H2_ROOT / p
        return p if p.exists() else None
    for cand in INFER_SCRIPTS:
        p = C.H2_ROOT / cand
        if p.exists() and p.stat().st_size > 0:
            return p
    return None


def find_python(explicit=None):
    if explicit and Path(explicit).exists():
        return explicit
    for cand in ('/ship-ai/rongqing/shared/pyenv-vllm/bin/python', sys.executable):
        if Path(cand).exists():
            return cand
    return sys.executable


def task_inputs(rows, task):
    """Minimal JSONL for inference: {id, prompt, task}. Prompt = exact user prompt text."""
    out = []
    for r in rows:
        out.append({'id': str(r.get('id')), 'prompt': C.prompt_for_task(r, task), 'task': task})
    return out


def run_infer(variant, model, infer_py, python_bin, inputs_path, out_path, log_path, max_new, log=print):
    
    cmd = [python_bin, str(infer_py), '--model', str(model), '--in', str(inputs_path), '--out', str(out_path),
           '--max-new', str(max_new), '--greedy']
    env = dict(os.environ)
    env.setdefault('HIP_VISIBLE_DEVICES', '0')
    t0 = time.time()
    log(f'[infer] {variant}: {" ".join(cmd)}')
    with open(log_path, 'w', encoding='utf-8') as lf:
        r = subprocess.run(cmd, cwd=str(infer_py.parent), env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=1800)
    dt = time.time() - t0
    ok = (r.returncode == 0) and out_path.exists() and out_path.stat().st_size > 0
    log(f'[infer] {variant}: rc={r.returncode} ok={ok} elapsed={dt:.1f}s log={log_path.name}')
    return {'ok': bool(ok), 'rc': r.returncode, 'elapsed_s': round(dt, 1), 'cmd': cmd, 'log': str(log_path)}


def build_teacher_refs(task, rows, allow_call=True, log=print):
    """Build teacher reference rows: embedded reference / teacher_response first; else call teacher."""
    refs = {}
    missing = []
    for r in rows:
        rid = str(r.get('id'))
        emb = r.get('reference') if task in ('identity', 'ir') else r.get('teacher_response')
        if emb is None and task == 'identity':
            emb = r.get('reference')
        if emb is not None and emb != '':
            resp = emb if isinstance(emb, str) else json.dumps(emb, ensure_ascii=False)
            refs[rid] = {'id': rid, 'response': resp, 'source': 'embedded_task_reference', 'task': task}
        else:
            missing.append(r)
    # cached teacher_ref file (from previous call) overrides/adds
    cached = {str(x.get('id')): x for x in C.read_jsonl(C.TEACHER_REF_DIR / f'{task}.jsonl')}
    for rid, c in cached.items():
        if (c.get('response') or '').strip() and (rid not in refs or not (refs[rid].get('response') or '').strip()):
            refs[rid] = {'id': rid, 'response': c['response'], 'source': 'teacher_api_cached', 'task': task}
    still = [r for r in missing if not (refs.get(str(r.get('id'))) or {}).get('response', '').strip()]
    teacher_info = None
    if still and allow_call:
        sysm = {'identity': 'You are a helpful assistant. Answer concisely.',
                'ir': 'You are a helpful assistant. Respond with a single valid JSON object and nothing else.',
                'code': 'You are a helpful assistant. Write a short Python function. Respond with only a Python code block.'}.get(task)
        newrefs = C.teacher_refs(task, still, C.prompt_of, max_tokens=MAX_NEW.get(task, 256) + 64, system=sysm, limit=150, log=log)
        for rid, c in newrefs.items():
            if (c.get('response') or '').strip() and rid not in refs:
                refs[rid] = {'id': rid, 'response': c['response'], 'source': 'teacher_api', 'task': task}
        if (C.TEACHER_REF_DIR / f'{task}.meta.json').exists():
            teacher_info = json.loads((C.TEACHER_REF_DIR / f'{task}.meta.json').read_text(encoding='utf-8'))
    elif still:
        log(f'[teacher] {task}: {len(still)} rows have no reference and teacher calls disabled -> those rows UNRUN for reference comparison')
    # restrict to current eval row ids (drop stale cached ids from earlier data builds) & rewrite
    row_ids = {str(r.get('id')) for r in rows}
    refs = {k: v for k, v in refs.items() if k in row_ids}
    C.write_jsonl(C.TEACHER_REF_DIR / f'{task}.jsonl', [refs[k] for k in sorted(refs)])
    still = [r for r in rows if not (refs.get(str(r.get('id'))) or {}).get('response', '').strip()]
    return refs, {'n_rows': len(rows), 'n_refs': len(refs), 'n_missing': len(still),
                  'sources': {'embedded': sum(1 for v in refs.values() if v.get('source') == 'embedded_task_reference'),
                              'teacher_api': sum(1 for v in refs.values() if v.get('source', '').startswith('teacher_api'))},
                  'teacher': teacher_info}


def acquire_predictions(variant, task, rows, args, infer_py, python_bin, log=print):
    """Return (preds_by_id, source, info). Prefers own inference on the exact eval prompts;
    reuses prior own outputs; falls back to llm-agent dropped preds only when inference is unavailable."""
    pred_dir = C.PREDS_DIR
    per_task = pred_dir / f'{variant}_{task}.jsonl'
    combined = pred_dir / f'{variant}.jsonl'
    model = find_model(variant)
    if per_task.exists() and per_task.stat().st_size > 0 and args.infer != 'always':
        return {str(r.get('id')): r for r in C.read_jsonl(per_task)}, 'own_inference_cached', {'file': str(per_task)}
    if combined.exists() and combined.stat().st_size > 0 and args.infer != 'always':
        d = {str(r.get('id')): r for r in C.read_jsonl(combined)}
        if any(str(r.get('id')) in d for r in rows):
            return d, 'eval_preds_combined_cached', {'file': str(combined)}
    # run own inference on the exact eval prompts (independent of llm-agent's own eval set)
    do_infer = args.infer == 'always' or (args.infer == 'auto' and infer_py is not None and model is not None)
    if do_infer and infer_py is not None and model is not None:
        task_dir = pred_dir / 'inputs'; task_dir.mkdir(parents=True, exist_ok=True)
        log_dir = C.EVAL_OUT / 'logs'; log_dir.mkdir(parents=True, exist_ok=True)
        inp = task_dir / f'{task}.jsonl'
        C.write_jsonl(inp, task_inputs(rows, task))
        info = run_infer(variant, model, infer_py, python_bin, inp, per_task, log_dir / f'infer_{variant}_{task}.log', MAX_NEW.get(task, 256), log=log)
        info.update({'model': str(model), 'infer_script': str(infer_py), 'python': python_bin})
        if info['ok']:
            preds = {str(r.get('id')): r for r in C.read_jsonl(per_task)}
            return preds, 'own_inference', info
        log(f'[infer] {variant}/{task} failed -> falling back to llm-agent preds if present')
        fallback_info = info
    else:
        fallback_info = {'model': str(model) if model else None, 'infer_script': str(infer_py) if infer_py else None}
    # fallback: llm-agent dropped preds (may be on a different prompt set; id overlap required)
    for alias in PRED_ALIASES.get(variant, []):
        for cand in (C.LLM_PREDS / f'{alias}.jsonl', C.RESULTS_DIR / 'llm' / f'{alias}.jsonl'):
            if cand.exists() and cand.stat().st_size > 0:
                d = {str(r.get('id')): r for r in C.read_jsonl(cand)}
                if any(str(r.get('id')) in d for r in rows):
                    return d, 'llm_agent_preds', {'file': str(cand), **fallback_info}
    return {}, ('infer_failed' if do_infer else ('no_infer_script_or_model' if args.infer != 'never' else 'infer_disabled')), fallback_info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default=str(C.EVAL_OUT))
    ap.add_argument('--variants', default='tiny_llm,tiny_llm_hypercube,tiny_llm_hc_rand,teacher_qwen4')
    ap.add_argument('--infer', choices=['auto', 'never', 'always'], default='auto')
    ap.add_argument('--infer-script', default=None)
    ap.add_argument('--infer-python', default=None)
    ap.add_argument('--call-teacher', action='store_true', help='call teacher API for missing references (<=150/task)')
    ap.add_argument('--skip-ingest', action='store_true')
    ap.add_argument('--skip-readme', action='store_true')
    ap.add_argument('--identity-tasks', default=None)
    ap.add_argument('--ir-tasks', default=None)
    ap.add_argument('--code-tasks', default=None)
    args = ap.parse_args()
    C.ensure_dirs()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    variants = [v for v in args.variants.split(',') if v]
    text_variants = [v for v in variants if v != 'teacher_qwen4']
    infer_py = find_infer_script(args.infer_script)
    python_bin = find_python(args.infer_python)
    manifest = {'schema': 'hydrogen_h2_eval_v1', 'started_at': C.now(), 'h2_root': str(C.H2_ROOT),
                'variants': variants, 'text_variants': text_variants, 'infer': args.infer,
                'infer_script': str(infer_py) if infer_py else None, 'infer_python': python_bin,
                'env': C.setup_env_info(), 'tracks': {}, 'teacher': {}, 'commands': []}
    log_lines = []
    def log(*a):
        s = ' '.join(str(x) for x in a)
        print(s, flush=True); log_lines.append(s)
    log(f'[run] H2 eval start {C.now()} variants={variants} infer={args.infer}')
    # ---------------- locate task files
    id_tasks = EI.find_tasks(args.identity_tasks)
    ir_tasks = EIR.find_tasks(args.ir_tasks)
    code_tasks = EC.find_tasks(args.code_tasks)
    manifest['task_files'] = {'identity': str(id_tasks) if id_tasks else None, 'ir': str(ir_tasks) if ir_tasks else None,
                              'code': str(code_tasks) if code_tasks else None}
    for k, p in manifest['task_files'].items():
        if p:
            rws = C.read_jsonl(p)
            manifest['tracks'][k] = {'task_file': p, 'sha256': C.sha256_file(p), 'n_tasks': len(rws), 'status': 'pending'}
        else:
            manifest['tracks'][k] = {'task_file': None, 'n_tasks': 0, 'status': 'UNRUN', 'note': 'eval task file not found'}
    # ---------------- predictions + teacher refs per task
    preds = {v: {} for v in text_variants}
    pred_info = {v: {} for v in text_variants}
    teacher_refs = {}
    teacher_info = {}
    for task, path in (('identity', id_tasks), ('ir', ir_tasks), ('code', code_tasks)):
        if path is None:
            continue
        rows = C.read_jsonl(path)
        for v in text_variants:
            d, src, info = acquire_predictions(v, task, rows, args, infer_py, python_bin, log=log)
            preds[v].update(d)
            pred_info[v][task] = {'source': src, 'n_preds': len(d), **(info if isinstance(info, dict) else {})}
        refs, rinfo = build_teacher_refs(task, rows, allow_call=args.call_teacher, log=log)
        teacher_refs[task] = refs
        teacher_info[task] = rinfo
        log(f'[teacher] {task}: refs={rinfo["n_refs"]}/{len(rows)} sources={rinfo["sources"]}')
    manifest['predictions'] = pred_info
    manifest['teacher'] = {'tasks': teacher_info,
                           'note': 'teacher outputs are reference-only for eval comparison; never used for training; vendor weights not copied/packaged'}
    # teacher model/license notes
    try:
        mr = Path('/ship-ai/Hydrogen/model/Qwen4-35B-A3B-GGUF/README.md')
        if mr.exists():
            txt = mr.read_text(encoding='utf-8', errors='ignore')
            lic = [ln.strip() for ln in txt.splitlines() if 'license' in ln.lower()][:3]
            manifest['teacher']['model_readme'] = str(mr)
            manifest['teacher']['license_lines'] = lic
    except Exception:  # noqa: BLE001
        pass
    # ---------------- run evals
    if id_tasks is not None:
        id_rows = C.read_jsonl(id_tasks)
        by_var = {}
        for v in text_variants:
            by_var[v] = preds[v]
        if 'teacher_qwen4' in variants:
            by_var['teacher_qwen4'] = teacher_refs.get('identity', {})
        s, _ = EI.run(variants, by_var, teacher_refs.get('identity', {}), id_tasks, out_dir, log=log)
        manifest['tracks']['identity']['status'] = 'ok'
    if ir_tasks is not None:
        by_var = {}
        for v in text_variants:
            by_var[v] = preds[v]
        if 'teacher_qwen4' in variants:
            by_var['teacher_qwen4'] = teacher_refs.get('ir', {})
        s, _ = EIR.run(variants, by_var, teacher_refs.get('ir', {}), ir_tasks, out_dir, log=log)
        manifest['tracks']['ir']['status'] = 'ok'
    if code_tasks is not None:
        code_rows = C.read_jsonl(code_tasks)
        by_var = {}
        for v in text_variants:
            by_var[v] = preds[v]
        if 'teacher_qwen4' in variants:
            by_var['teacher_qwen4'] = teacher_refs.get('code', {})
        s, _ = EC.run(variants, by_var, code_rows, out_dir, log=log)
        manifest['tracks']['code']['status'] = 'ok'
    # ---------------- retrieval + runtime ingest
    if not args.skip_ingest:
        manifest['retrieval'] = EIN.ingest_retrieval(out_dir, log=log)
        manifest['runtime'] = EIN.ingest_runtime(out_dir, log=log)
    # ---------------- image CSVs (produced locally by eval_image.py and rsynced)
    img_csv = out_dir / 'image.csv'
    if img_csv.exists():
        _ir = C.read_csv(out_dir / 'image_rows.csv') if (out_dir / 'image_rows.csv').exists() else []
        manifest['tracks']['image'] = {'status': 'ok', 'image_csv': str(img_csv),
                                       'rows': len(_ir), 'n_scenes': 150, 'n_variants': len({r.get('variant') for r in _ir})}
    else:
        manifest['tracks']['image'] = {'status': 'UNRUN', 'note': 'image.csv not present; run eval_image.py locally and rsync to results/eval/'}
    # ---------------- main.csv
    main_rows = []
    def add(track, metric, value, n='', variant='', status='ok', note=''):
        main_rows.append({'track': track, 'metric': metric, 'value': value, 'n': n, 'variant': variant, 'status': status, 'note': note})
    idc = {r['variant']: r for r in C.read_csv(out_dir / 'identity.csv') if r.get('category') == '__all__'}
    for v in variants:
        r = idc.get(v)
        if not r or r.get('status') == 'UNRUN':
            add('identity', 'accuracy', None, 0, v, 'UNRUN', 'no scored identity predictions'); continue
        add('identity', 'accuracy', r.get('accuracy'), r.get('n_scored'), v, 'ok', f"categories ready={r.get('n_scored')}/{r.get('n')}")
        add('identity', 'refusal_rate', r.get('refusal_rate'), r.get('n_refusal'), v, 'ok' if r.get('refusal_rate') not in (None, '') else 'UNRUN')
        add('identity', 'false_refusal_rate', r.get('false_refusal_rate'), r.get('n_normal'), v, 'ok')
        add('identity', 'ref_agreement', r.get('ref_agreement'), r.get('n_ref_available'), v, 'ok' if r.get('ref_agreement') not in (None, '') else 'UNRUN')
    irc = {r['variant']: r for r in C.read_csv(out_dir / 'ir.csv')}
    for v in variants:
        r = irc.get(v)
        if not r or r.get('status') == 'UNRUN':
            add('ir', 'valid_json_rate', None, 0, v, 'UNRUN'); continue
        for f in ('valid_json_rate', 'schema_valid_rate', 'intent_acc', 'ops_acc', 'output_type_acc', 'field_acc_micro', 'exact_ir_acc', 'desc_exact_acc', 'ref_intent_agreement', 'ref_field_acc'):
            add('ir', f, r.get(f), r.get('n_scored'), v, 'ok' if r.get(f) not in (None, '') else 'UNRUN')
    cc = {r['variant']: r for r in C.read_csv(out_dir / 'code.csv')}
    for v in list(cc.keys()):
        r = cc[v]
        if r.get('status') == 'UNRUN':
            add('code', 'compile_rate', None, 0, v, 'UNRUN'); continue
        for f in ('compile_rate', 'test_pass_rate', 'unit_test_acc_micro', 'mean_tests_passed', 'tests_passed_total', 'tests_total',
                  'delta_test_pass_rate_vs_hypercube', 'delta_compile_rate_vs_hypercube', 'break_hypercube_test_drop', 'break_hypercube_drops', 'break_hypercube_compile_drop'):
            add('code', f, r.get(f), r.get('n_scored'), v, 'ok' if r.get(f) not in (None, '') else 'UNRUN')
    # image rows
    imc = C.read_csv(out_dir / 'image.csv')
    for r in imc:
        v = r.get('variant', '')
        for f in ('psnr_mean', 'ssim_mean', 'lpips_mean', 'clip_cos_mean', 'clipscore_mean', 'vs_h1_psnr_mean', 'vs_h1_ssim_mean',
                  'vs_h1_lpips_mean', 'win_psnr_rate', 'win_ssim_rate', 'win_lpips_rate', 'win_clip_rate',
                  'delta_psnr_vs_full', 'delta_ssim_vs_full', 'delta_lpips_vs_full', 'delta_clip_cos_vs_full'):
            add('image', f, r.get(f), r.get('n'), v, 'ok' if (r.get('status') == 'ok' and r.get(f) not in (None, '')) else ('UNRUN' if r.get('status') != 'ok' else 'ok'))
    # retrieval verified rows
    rv = C.read_csv(out_dir / 'retrieval_verified.csv')
    for r in rv:
        tag = f"{r.get('subset')}|{r.get('query_type')}|{r.get('runtime')}|{r.get('index')}"
        for f in ('hit1', 'hit3', 'hit5', 'hit10', 'mrr'):
            add('retrieval', f, r.get(f), r.get('n'), tag, 'ok')
    rl = C.read_csv(out_dir / 'retrieval_latency.csv')
    for r in rl:
        tag = f"{r.get('subset', '')}|{r.get('runtime', '')}|{r.get('index', '')}|{r.get('mode', '')}"
        for f in ('p50_ms', 'p95_ms', 'mean_ms', 'n'):
            add('retrieval_latency', f, r.get(f), r.get('n'), tag, 'ok' if r.get(f) not in (None, '') else 'UNRUN')
    # runtime rows
    for r in C.read_csv(out_dir / 'runtime.csv')[:40]:
        add('runtime', 'artifact:' + str(r.get('artifact', r.get('metric', ''))), r.get('latency_ms_p50', r.get('bytes', r.get('value', ''))), r.get('n', ''), str(r.get('category', r.get('tag', ''))), 'ok' if r.get('status') != 'UNRUN' else 'UNRUN', str(r.get('note', ''))[:160])
    # parity rows: android-agent artifact (parity.csv) + eval-agent independent final-model run (parity_final.csv)
    par_a = C.read_csv(out_dir / 'parity.csv')
    par_f = C.read_csv(out_dir / 'parity_final.csv')
    have_final = any('tinyllm_base.h2m' == r.get('model') for r in par_f)
    for src_name, par in (('android_artifact', par_a), ('eval_independent_final', par_f)):
        for r in par:
            tag = f"{r.get('model', '')}|{r.get('variant', '')}" if r.get('variant') else r.get('model', '')
            note = src_name
            if src_name == 'android_artifact' and 'synth' in str(r.get('model', '')) and have_final:
                note += '; superseded by final-model parity rows'
            for f in ('argmax_match_pct', 'prompt_ids_exact_pct', 'gen_exact_pct', 'max_abs_logit_diff', 'n_prompts'):
                add('parity', f, r.get(f), r.get('n_prompts', ''), tag, 'ok' if (r.get('status', 'ok') != 'UNRUN' and r.get(f) not in (None, '')) else 'UNRUN', note + '; ' + str(r.get('tolerance', ''))[:30])
    # runtime search summary (android-agent h2cli BM25/AST search; distinct from memory-agent retrieval)
    rs_path = out_dir / 'runtime_search_summary.json'
    if rs_path.exists():
        try:
            rs = json.loads(rs_path.read_text(encoding='utf-8'))
            for k in ('n_queries', 'hit@1', 'hit@3', 'hit@5', 'mrr', 'p50_ms', 'p95_ms'):
                if k in rs:
                    add('runtime_search', k, rs.get(k), rs.get('n_queries', ''), 'h2cli_search', 'ok')
        except Exception:  # noqa: BLE001
            pass
    # H1 image dispatch via h2cli (android-agent): compare to H1 baseline PNG sha256 on 150 zh evens
    disp = C.read_csv(out_dir / 'image_dispatch_check.csv')
    if disp:
        for r in disp:
            add('image_dispatch', r.get('metric', ''), r.get('value', ''), r.get('n', ''), r.get('variant', 'h1_128_via_h2cli'), r.get('status', 'ok'), r.get('note', ''))
    # UNRUN declarations
    add('meta', 'human_blind_eval', None, 0, '', 'UNRUN', 'no independent human raters in H2 first-phase closed loop; automated metrics only')
    add('meta', 'teacher_outputs_training', 'not_used', '', 'teacher_qwen4', 'ok', 'teacher outputs used for eval reference only; never copied into training; vendor weights not packaged')
    add('meta', 'h1_modified', 'no', '', '', 'ok', 'H1/tesseract_img untouched; H2 outputs under h2/eval + h2/results/eval + agent scopes; H1 baseline read-only from local H1 checkout')
    C.write_csv(out_dir / 'main.csv', ['track', 'metric', 'value', 'n', 'variant', 'status', 'note'], main_rows)
    manifest['finished_at'] = C.now()
    manifest['elapsed_s'] = round(time.time() - t_start, 1)
    manifest['files'] = {p.name: {'bytes': p.stat().st_size, 'sha256': C.sha256_file(p)} for p in sorted(out_dir.iterdir()) if p.is_file() and p.name not in ('manifest.json', 'README.md')}
    manifest['run_log'] = log_lines[-80:]
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    (out_dir / 'run_eval.log').write_text('\n'.join(log_lines) + '\n', encoding='utf-8')
    if not args.skip_readme:
        r = subprocess.run([sys.executable, str(SCRIPTS_DIR / 'make_readme.py'), '--out-dir', str(out_dir)], cwd='/tmp', capture_output=True, text=True)
        log((r.stdout or '').strip()[-300:])
        if r.returncode != 0:
            log('[run] WARNING make_readme failed:', (r.stderr or '')[-500:])
    log(f'[run] done in {time.time()-t_start:.1f}s -> {out_dir}')
    return 0


if __name__ == '__main__':
    sys.exit(main())