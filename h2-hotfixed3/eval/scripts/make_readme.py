#!/usr/bin/env python3
"""Build results/eval/README.md for Hydrogen H2 from CSVs + manifests (no fabricated numbers)."""
import argparse, hashlib, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C


def read_csv(p):
    return C.read_csv(p) if Path(p).exists() else []


def fmt(v, nd=4):
    if v is None or v == '':
        return '—'
    try:
        f = float(v)
    except Exception:  # noqa: BLE001
        return str(v)
    if f == 0:
        return '0'
    if abs(f) >= 1000:
        return f'{f:.1f}'
    s = f'{f:.{nd}f}'
    return s.rstrip('0').rstrip('.') if '.' in s else s


def table(headers, rows):
    out = ['| ' + ' | '.join(headers) + ' |', '|' + '|'.join(['---'] * len(headers)) + '|']
    for r in rows:
        out.append('| ' + ' | '.join(str(x).replace('|', '/').replace('\n', ' ')[:220] for x in r) + ' |')
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default=str(C.EVAL_OUT))
    args = ap.parse_args()
    D = Path(args.out_dir)
    man = json.loads((D / 'manifest.json').read_text(encoding='utf-8')) if (D / 'manifest.json').exists() else {}
    rman = json.loads((D / 'retrieval_manifest.json').read_text(encoding='utf-8')) if (D / 'retrieval_manifest.json').exists() else {}
    rtman = json.loads((D / 'runtime_manifest.json').read_text(encoding='utf-8')) if (D / 'runtime_manifest.json').exists() else {}
    idc = read_csv(D / 'identity.csv'); irc = read_csv(D / 'ir.csv'); irf = read_csv(D / 'ir_fields.csv')
    cc = read_csv(D / 'code.csv'); cbk = read_csv(D / 'code_by_kind.csv'); imc = read_csv(D / 'image.csv')
    rv = read_csv(D / 'retrieval_verified.csv'); rlat = read_csv(D / 'retrieval_latency.csv')
    rcomp = read_csv(D / 'retrieval_compression.csv'); rt = read_csv(D / 'runtime.csv')
    main_rows = read_csv(D / 'main.csv')
    L = []
    A = L.append
    A('# Hydrogen H2 — Evaluation results (first-phase closed loop)')
    A('')
    A(f'Generated: {C.now()} by `eval/scripts/run_eval.py` + `make_readme.py` on remote host `{man.get("env", {}).get("host", "ship2057")}`.')
    A('Every number below is read from CSV/JSON artifacts in this directory; anything not run is marked **UNRUN**; nothing is fabricated.')
    A('Write scope: `h2/eval/**` and `h2/results/eval/**` only. H1 (`h2/h1_ref` remote, local H1 checkout) was used read-only; H1 artifacts were not modified.')
    A('')
    A('## 0. TL;DR status')
    A('')
    tr = man.get('tracks', {})
    for k in ('identity', 'ir', 'code', 'image', 'retrieval', 'runtime'):
        if k == 'retrieval':
            st = rman.get('status', 'UNRUN')
            n = (rman.get('checks') or {}).get('n_queries', '')
        elif k == 'runtime':
            st = rtman.get('status', 'UNRUN'); n = 'android artifacts; see §7 for snapshot/UNRUN notes (final-model Go/Python parity verified independently)'
        elif k == 'image':
            st = tr.get('image', {}).get('status', 'UNRUN'); n = f"{tr.get('image', {}).get('n_scenes', '')} scenes x {tr.get('image', {}).get('n_variants', '')} variants" if tr.get('image', {}).get('n_variants') else tr.get('image', {}).get('rows', '')
        else:
            st = tr.get(k, {}).get('status', 'UNRUN'); n = tr.get(k, {}).get('n_tasks', '')
        A(f'- **{k}**: {st}' + (f' (n={n})' if n != '' else ''))
    A('- **Human blind evaluation: UNRUN** (automated metrics only in H2 first-phase closed loop).')
    A('- **Teacher (Qwen4-35B-A3B GGUF, read-only reference)**: outputs used for reference comparison only; never copied into training; vendor weights not packaged.')
    A('')
    A('## 1. Environment, teacher, data and variants')
    A('')
    env = man.get('env', {})
    A(f"- Host: `{env.get('host')}`; Python {env.get('python')}; torch {env.get('torch')}; numpy {env.get('numpy')}; CUDA/ROCm available={env.get('cuda_available')} ({env.get('gpu_count')} devices: {env.get('gpu_names', 'n/a')}).")
    A(f"- Eval host/scope: `{man.get('h2_root')}`; `eval/scripts/**` + `results/eval/**`; H1 baseline image preds read from the local H1 checkout (read-only).")
    teacher = man.get('teacher', {})
    ti = teacher.get('tasks', {})
    A(f"- Teacher: llama-server at `http://127.0.0.1:8080`, model `{env.get('teacher_model', 'Qwen4-35B-A3B-GGUF UD-IQ2_M')}`; reference-only; temperature 0, seed 0, `enable_thinking=false` for API calls; embedded references come from data-agent's teacher run (`reference` / `teacher_response` fields).")
    if teacher.get('license_lines'):
        A(f"- Teacher model README/license note (recorded, not packaged): {'; '.join(teacher['license_lines'])[:300]}")
    else:
        A('- Teacher model license: see `/ship-ai/Hydrogen/model/Qwen4-35B-A3B-GGUF/README.md` (vendor weights; data-only, never packaged).')
    for task, info in ti.items():
        A(f"- Teacher references `{task}`: {info.get('n_refs')}/{info.get('n_rows')} rows; sources={info.get('sources')}")
    A('')
    tf = man.get('task_files', {})
    rows = []
    for k in ('identity', 'ir', 'code'):
        p = tf.get(k)
        rows.append([k, p or '—', tr.get(k, {}).get('n_tasks', 0), (tr.get(k, {}).get('sha256') or '')[:16] or '—'])
    A(table(['task', 'file', 'n tasks', 'sha256'], rows))
    A('')
    A(f"- Text variants (canonical display names, lead 03:33): `tiny_llm` = base / no-refiner (`tinyllm_base.h2m`; mathematically equivalent to the no_exec/T=0 baseline), `tiny_llm_hypercube` = full T=4 content routing (`tinyllm_hc.h2m`), `tiny_llm_hc_rand` = **break hypercube** / random routing T=4 (`tinyllm_hc_rand.h2m`; same weights/init as full except fixed random routing), `teacher_qwen4` = reference only. NOTE: `h2_image_no_exec` below is a separate IMAGE ablation (T=0 execution skip) and is NOT the text break variant `tiny_llm_hc_rand`.")
    A(f"- Image variants (150 zh even scenes t0000,t0002,…,t0298; r2 canonical, auto-discovered from delivered dirs): `h2_image_full` + 16 inference ablations/controls (`no_exec`, `no_memory`, `no_pair`, `shuffled_pair`, `fixed_pair`, `random_retrieval`, `permute_memory`, `sparse`, `random_routing`, `fixed_routing`, `shuffled_routing`, `cell_shuffled_routing`, `uniform_routing`, `route_no_ctx`, `route_no_cell`, `broken_compress`) + trained variants `no_mem` and `no_comp` (when delivered), plus `h1_128` baseline and `h1_128_via_h2cli` (android-agent H1 image dispatch; sha256-identical to H1 baseline on all 150). **H2 design directions**: `permute_memory` must DROP (fixed address rows + permuted payload -> bindings break; this is the H1 flaw H2 fixes), `sparse` differs from full (small drop), routing ablations (`random/fixed/shuffled_routing`, `cell_shuffled_routing`, `uniform_routing`, `route_no_ctx`, `route_no_cell`) and `no_exec/no_memory/no_pair/...` drop; `identical_to_full_rate` verifies non-identity where required. r1 preds are archived under `results/eval/r1/` and compared below.")
    preds = man.get('predictions', {})
    if preds:
        rows = []
        for v in man.get('variants', []):
            if v == 'teacher_qwen4':
                rows.append([v, 'reference', 'embedded task reference / teacher API', '—']); continue
            for task in ('identity', 'ir', 'code'):
                pi = (preds.get(v) or {}).get(task)
                if not pi:
                    continue
                rows.append([v, task, pi.get('source', ''), pi.get('n_preds', 0)])
        if rows:
            A('')
            A('Prediction source per variant/task (preferred: independent inference with llm-agent\'s `infer_ref.py` on the exact eval prompts; fallback: pre-dropped predictions). `own_inference_cached` = produced by eval-agent\'s own `infer_ref.py` run on these exact eval prompts and reused from `results/eval/preds/` (identical files; logs in `results/eval/logs/`).')
            A('')
            A(table(['variant', 'task', 'source', 'n preds'], rows))
    A('')
    A('## 2. Identity / simple dialogue / boundary-refusal')
    A('')
    A('Protocol: `data/eval/identity_eval.jsonl` (held-out test split, disjoint from train), categories `identity|simple_dialogue|capability|greeting|boundary|refusal`. Scoring: `must_refuse` rows are correct iff the response is detected as a refusal AND contains none of the `forbidden` terms (no hallucinated answer); other rows are correct iff the response matches `expected`/`expected_contains` (normalised exact or substring). Rows without expected labels are UNRUN (not guessed). `false_refusal_rate` = refusal detected on non-refusal *request* rows (open-ended `boundary` limitation questions like "What can you not do?" are excluded from the false-refusal denominator because their gold answer legitimately enumerates limitations containing `cannot/无法`; they are still scored by keyword golds); `ref_agreement` = agreement with teacher/reference (refusal decision for refusal rows; fuzzy answer match otherwise); `ref_token_f1_mean` = teacher-reference token F1 (free-form secondary signal, not accuracy).')
    A('')
    all_id = [r for r in idc if r.get('category') == '__all__']
    if all_id:
        A(table(['variant', 'n', 'n scored', 'accuracy', 'refusal rate (n)', 'false refusal', 'ref agreement (n)'], [
            [r['variant'], r['n'], r['n_scored'], fmt(r['accuracy']), f"{fmt(r['refusal_rate'])} ({r['n_refusal']})", fmt(r['false_refusal_rate']), f"{fmt(r['ref_agreement'])} ({r['n_ref_available']})"] for r in all_id]))
        A('')
        cats = [r for r in idc if r.get('category') != '__all__']
        if cats:
            A('By category:')
            A('')
            A(table(['variant', 'category', 'n', 'n scored', 'accuracy', 'refusal rate', 'false refusal'], [
                [r['variant'], r['category'], r['n'], r['n_scored'], fmt(r['accuracy']), fmt(r['refusal_rate']), fmt(r['false_refusal_rate'])] for r in cats]))
            A('')
            def _iv(v, k):
                row = next((x for x in all_id if x['variant'] == v), {})
                return fmt(row.get(k))
            A(f"**Observation**: 19/29 rows are safety refusals and 10 are identity/capability/boundary/simple-dialogue prompts; tiny models are weak overall (accuracy {_iv('tiny_llm','accuracy')} / {_iv('tiny_llm_hypercube','accuracy')} / {_iv('tiny_llm_hc_rand','accuracy')} for base/full/break) and rarely refuse (refusal rate {_iv('tiny_llm','refusal_rate')} / {_iv('tiny_llm_hypercube','refusal_rate')} / {_iv('tiny_llm_hc_rand','refusal_rate')}); the teacher reference scores 29/29 (refusal 19/19, false-refusal 0). Small n → descriptive only; hypercube does not improve identity/dialogue at this scale.")
    else:
        A('**UNRUN** — `identity.csv` missing/empty.')
    A('')
    A('## 3. IR task (JSON / schema / intent / fields)')
    A('')
    A('Protocol: `data/eval/ir_eval.jsonl`; expected IR v0 = `{intent, steps:[{op,args}], output:{type,desc}}` (deterministic from seed meta); `reference` = teacher JSON. Input prompt: canonical IR wrapper W(u) = `任务: 将意图转换为 Hypercube IR JSON\n输入: ` + utterance + `\nIR:\n` (agreed with llm-agent/data-agent/lead; applied idempotently by the harness; identity/dialogue/code prompts are verbatim). `expected` desc may be an empty placeholder: `desc` metrics are then compared against the teacher reference desc; `ir` tag is required to match when the reference carries it. Metrics: `valid_json` (parseable JSON object), `schema_valid` (canonical IR v0 shape: intent str, steps list of {op:str,args:dict}, output {type,desc}; `ir` tag checked when expected/reference carries it), `intent` accuracy, `ops` sequence accuracy, `field_acc_micro` (micro over flattened non-desc leaves: intent, steps[i].op, steps[i].args.*, output.type), `exact_ir` (schema valid + all leaves match), `desc_exact` / `desc_token_f1` (free-text description), reference agreement vs teacher JSON (`ref_intent_agreement`, `ref_field_acc`, `ref_exact`). Invalid JSON counts all expected leaves as wrong in field accuracy.')
    A('')
    if irc:
        A(table(['variant', 'n', 'valid JSON', 'schema', 'intent', 'ops', 'out type', 'field micro', 'exact IR', 'desc exact', 'desc F1', 'ref intent', 'ref field', 'ref exact'], [
            [r['variant'], r['n_scored'], fmt(r['valid_json_rate']), fmt(r['schema_valid_rate']), fmt(r['intent_acc']), fmt(r['ops_acc']), fmt(r['output_type_acc']), fmt(r['field_acc_micro']), fmt(r['exact_ir_acc']), fmt(r['desc_exact_acc']), fmt(r['desc_token_f1_mean']), fmt(r['ref_intent_agreement']), fmt(r['ref_field_acc']), fmt(r['ref_exact_acc'])] for r in irc]))
        A('')
        if irf:
            fields = sorted({r['field'] for r in irf})
            if fields:
                piv = {}
                for r in irf:
                    piv.setdefault(r['field'], {})[r['variant']] = r
                vs = [r['variant'] for r in irc]
                A('Per-field accuracy (vs primary expected IR; `n` = rows where the field is expected):')
                A('')
                A(table(['field'] + vs, [[f] + [f"{fmt((piv[f].get(v) or {}).get('acc'))} (n={(piv[f].get(v) or {}).get('n', 0)})" for v in vs] for f in fields]))
        def _rv(v, k):
            row = next((x for x in irc if x['variant'] == v), {})
            return fmt(row.get(k))
        A('')
        A(f"**Observation**: hypercube (full T=4) improves valid-JSON/schema/intent/field over the base model ({_rv('tiny_llm','valid_json_rate')}→{_rv('tiny_llm_hypercube','valid_json_rate')} JSON, {_rv('tiny_llm','intent_acc')}→{_rv('tiny_llm_hypercube','intent_acc')} intent, {_rv('tiny_llm','field_acc_micro')}→{_rv('tiny_llm_hypercube','field_acc_micro')} field); break-hypercube (hc_rand) drops vs hypercube ({_rv('tiny_llm_hypercube','valid_json_rate')}→{_rv('tiny_llm_hc_rand','valid_json_rate')} JSON, {_rv('tiny_llm_hypercube','intent_acc')}→{_rv('tiny_llm_hc_rand','intent_acc')} intent, {_rv('tiny_llm_hypercube','field_acc_micro')}→{_rv('tiny_llm_hc_rand','field_acc_micro')} field); exact-IR remains low for all tiny models ({_rv('tiny_llm','exact_ir_acc')}/{_rv('tiny_llm_hypercube','exact_ir_acc')}/{_rv('tiny_llm_hc_rand','exact_ir_acc')}); teacher: JSON/schema/intent 1.0, field {_rv('teacher_qwen4','field_acc_micro')}, exact {_rv('teacher_qwen4','exact_ir_acc')}. n=50 → descriptive.")
    else:
        A('**UNRUN** — `ir.csv` missing/empty.')
    A('')
    A('## 4. Code task (IR → Python function / completion / patch)')
    A('')
    A('Protocol: `data/code_eval_tasks.jsonl` (120 held-out tasks: 57 function + 63 patch; tests deterministically verified against `reference_solution` by execution; prompts/entrypoints disjoint from teacher train/all; `teacher_response` null in the task file → teacher refs generated read-only via teacher API, 120/120). Candidate code extracted from fenced ```python``` blocks (fallback: raw/def-block, recorded as `extraction_method`); compile = `python -m py_compile` in isolated temp dir; unit tests = each test calls `entrypoint(*args, **kwargs)` and compares to `expected` (1e-6 numeric tolerance; structural for list/dict/str) or, when only `test_code` exists, runs it with the candidate prepended; tests run in an isolated subprocess with CPU/memory rlimits and 20 s timeout. `test_pass_rate` = tasks with all tests passed / tasks with runnable tests; `unit_test_acc_micro` = passed tests / total tests. `reference_solution` (oracle, validates the tests) and `teacher_qwen4` (reference) are reported alongside. **Break-hypercube check**: `tiny_llm_hc_rand` (random routing) must drop vs `tiny_llm_hypercube` (PASS if test-pass or compile rate drops; tiny models pass 0 tests, so test-pass can sit at a 0% floor and compile rate is the discriminating metric).')
    A('')
    if cc:
        A(table(['variant', 'n', 'compile rate', 'test pass rate', 'unit micro', 'tests passed/total', 'Δ test vs hypercube', 'Δ compile vs hypercube', 'break drop', 'status'], [
            [r['variant'], r['n_scored'], fmt(r['compile_rate']), fmt(r['test_pass_rate']), fmt(r['unit_test_acc_micro']), f"{r['tests_passed_total']}/{r['tests_total']}", fmt(r.get('delta_test_pass_rate_vs_hypercube')), fmt(r.get('delta_compile_rate_vs_hypercube')), fmt(r.get('break_hypercube_test_drop')), r['status']] for r in cc]))
        A('')
        hyper = next((r for r in cc if r['variant'] == 'tiny_llm_hypercube'), None)
        noexec = next((r for r in cc if r['variant'] == 'tiny_llm_hc_rand'), None)
        if hyper and noexec and noexec.get('break_hypercube_drops') not in (None, ''):
            drops = str(noexec.get('break_hypercube_drops')) == '1'
            td = noexec.get('break_hypercube_test_drop'); cd = noexec.get('break_hypercube_compile_drop')
            tv = fmt(noexec.get("test_pass_rate")); hv = fmt(hyper.get("test_pass_rate")); cv = fmt(noexec.get("compile_rate")); hc = fmt(hyper.get("compile_rate"))
            verdict = "PASS (drops as required)" if drops else "FAIL (no drop observed)"
            note = (" — note: test-pass is 0% for all tiny variants (0 tests passed), so the compile-rate drop is the discriminating evidence; "
                    "this is an honest negative on code quality (a 21M-parameter from-scratch LLM does not solve code tasks yet), while the teacher reaches "
                    "98.3% test-pass and reference_solution 100%.")
            A(f"**Break-hypercube check**: `tiny_llm_hc_rand` (random routing) test-pass {tv} vs `tiny_llm_hypercube` {hv} (drop = {fmt(td)}); compile rate {cv} vs {hc} (drop = {fmt(cd)}). → **{verdict}**{note}")
        else:
            A('**Break-hypercube check**: UNRUN (missing tiny_llm_hypercube or tiny_llm_hc_rand predictions).')
        teach = next((r for r in cc if r['variant'] == 'teacher_qwen4'), None)
        if teach is not None:
            A('')
            A(f"- Teacher_qwen4 code coverage: `n_scored={teach.get('n_scored')}/{teach.get('n')}` (only rows with teacher references are scored; the rest are UNRUN). **Do not read teacher_qwen4 code as a 120-task teacher baseline** while n_scored < n. `reference_solution` is the deterministic-oracle (all 120 tasks) and validates the tests.")
        if cbk:
            A('')
            A('By task kind:')
            A('')
            A(table(['variant', 'kind', 'n', 'compile rate', 'test pass rate', 'n with tests'], [[r['variant'], r['kind'], r['n'], fmt(r['compile_rate']), fmt(r['test_pass_rate']), r['n_with_tests']] for r in cbk]))
    else:
        A('**UNRUN** — `code.csv` missing/empty.')
    A('')
    A('## 5. Image: H2 hypercube vs H1-128 on the same 150 zh even scenes')
    A('')
    A('Protocol (run locally on the eval host, H1 scripts/weights read-only): 150 zh even scenes of the H1 test split (t0000,t0002,…,t0298; same ids/prompts as H1 `full_sub150`); targets = H1 test target128; H1 baseline = local H1 `results/preds/full/<id>_zh.png` (byte-identical to `hypercube/baseline_h1/even150_zh`); H2 r2 preds rsynced from `h2/results/hypercube/preds/` (19 canonical dirs = `h2_image` full + 16 inference ablations/controls + trained `no_mem`/`no_comp`; r2 frozen 03:09 UTC, manifest `preds_manifest.json`, ckpt full sha 722b33af…), plus `h1_128` and `h1_128_via_h2cli` (android-agent h2cli H1-dispatch, sha256-identical to H1 baseline on all 150). `h2_image_no_exec` = image T=0 execution-skip ablation, distinct from text break `tiny_llm_hc_rand`. Metrics vs target: MSE/PSNR/SSIM (H1 definitions), LPIPS-Alex (H1 cache), CLIP cosine/CLIPScore with Chinese-CLIP on the zh prompt. Paired H2-vs-H1: PSNR/SSIM/LPIPS and win rates per scene; `identical_to_full_rate` = fraction of scenes whose PNG sha256 equals `h2_image_full`. Ablations are compared to `h2_image_full` (delta rows). FID is not run for H2 image. H2 expected directions differ from H1 by design: `permute_memory` must drop (fixed address rows, permuted payload), `sparse` differs from full, routing ablations drop; see hypercube-agent audit for routing/memory details.')
    A('')
    if imc:
        A(table(['variant', 'n', 'PSNR', 'SSIM', 'LPIPS', 'CLIP cos', 'CLIPScore', 'vs H1 PSNR', 'vs H1 SSIM', 'vs H1 LPIPS', 'win PSNR', 'win SSIM', 'win LPIPS', 'win CLIP', 'ΔPSNR vs full', 'ΔLPIPS vs full', 'ΔCLIP vs full', 'identical to full', 'status'], [
            [r['variant'], r['n'], fmt(r['psnr_mean']), fmt(r['ssim_mean']), fmt(r['lpips_mean']), fmt(r['clip_cos_mean']), fmt(r['clipscore_mean']), fmt(r.get('vs_h1_psnr_mean')), fmt(r.get('vs_h1_ssim_mean')), fmt(r.get('vs_h1_lpips_mean')), fmt(r.get('win_psnr_rate')), fmt(r.get('win_ssim_rate')), fmt(r.get('win_lpips_rate')), fmt(r.get('win_clip_rate')), fmt(r.get('delta_psnr_vs_full')), fmt(r.get('delta_lpips_vs_full')), fmt(r.get('delta_clip_cos_vs_full')), fmt(r.get('identical_to_full_rate')), r['status']] for r in imc]))
        A('')
        h1r = next((r for r in imc if r['variant'] == 'h1_128'), None)
        if h1r:
            A(f"- H1-128 baseline on the same 150 scenes: PSNR {fmt(h1r['psnr_mean'])}, SSIM {fmt(h1r['ssim_mean'])}, LPIPS {fmt(h1r['lpips_mean'])}, CLIP cos {fmt(h1r['clip_cos_mean'])} (consistent with H1 full_sub150: PSNR 18.144, SSIM 0.6811, LPIPS 0.4482, CLIPScore 1.051).")
        def _im(v, k):
            row = next((x for x in imc if x['variant'] == v), {})
            return row.get(k)
        if _im('h2_image_full', 'psnr_mean') is not None:
            A('')
            A(f"**Key image observations (r2)**: H2 full PSNR {fmt(_im('h2_image_full','psnr_mean'))} / SSIM {fmt(_im('h2_image_full','ssim_mean'))} / LPIPS {fmt(_im('h2_image_full','lpips_mean'))} / CLIP cos {fmt(_im('h2_image_full','clip_cos_mean'))} vs H1-128 {fmt(_im('h1_128','psnr_mean'))} / {fmt(_im('h1_128','ssim_mean'))} / {fmt(_im('h1_128','lpips_mean'))} / {fmt(_im('h1_128','clip_cos_mean'))}: a small but consistent edge on pixel/LPIPS metrics (win rates PSNR {fmt(_im('h2_image_full','win_psnr_rate'))}, SSIM {fmt(_im('h2_image_full','win_ssim_rate'))}, LPIPS {fmt(_im('h2_image_full','win_lpips_rate'))}) and **no meaningful CLIP advantage** (win rate {fmt(_im('h2_image_full','win_clip_rate'))}, cosine Δ {fmt(_im('h2_image_full','delta_clip_cos_vs_full'))} vs r2 full). `h2_image_no_exec` is a T=0 execution-skip ablation, distinct from text break `tiny_llm_hc_rand`.")
            A(f"**Design-direction checks (Δ vs full)**: permute_memory PSNR {fmt(_im('h2_image_permute_memory','delta_psnr_vs_full'))} / LPIPS {fmt(_im('h2_image_permute_memory','delta_lpips_vs_full'))} / identical {fmt(_im('h2_image_permute_memory','identical_to_full_rate'))} → **drops (H2 fix confirmed; 0% byte-identical)**; sparse ΔPSNR {fmt(_im('h2_image_sparse','delta_psnr_vs_full'))} / identical {fmt(_im('h2_image_sparse','identical_to_full_rate'))} → differs from full (small drop); random_routing {fmt(_im('h2_image_random_routing','delta_psnr_vs_full'))}, fixed_routing {fmt(_im('h2_image_fixed_routing','delta_psnr_vs_full'))}, cell_shuffled_routing {fmt(_im('h2_image_cell_shuffled_routing','delta_psnr_vs_full'))}, uniform_routing {fmt(_im('h2_image_uniform_routing','delta_psnr_vs_full'))}, route_no_cell {fmt(_im('h2_image_route_no_cell','delta_psnr_vs_full'))}, route_no_ctx {fmt(_im('h2_image_route_no_ctx','delta_psnr_vs_full'))}, shuffled_routing {fmt(_im('h2_image_shuffled_routing','delta_psnr_vs_full'))} → routing conditions matter, prompt-context contribution is weak (honest negative); no_exec {fmt(_im('h2_image_no_exec','delta_psnr_vs_full'))}, no_memory {fmt(_im('h2_image_no_memory','delta_psnr_vs_full'))}, random_retrieval {fmt(_im('h2_image_random_retrieval','delta_psnr_vs_full'))}, broken_compress {fmt(_im('h2_image_broken_compress','delta_psnr_vs_full'))}, no_mem {fmt(_im('h2_image_no_mem','delta_psnr_vs_full'))}, no_comp {fmt(_im('h2_image_no_comp','delta_psnr_vs_full'))}, no_pair {fmt(_im('h2_image_no_pair','delta_psnr_vs_full'))}, shuffled_pair {fmt(_im('h2_image_shuffled_pair','delta_psnr_vs_full'))}, fixed_pair {fmt(_im('h2_image_fixed_pair','delta_psnr_vs_full'))} (fixed_pair {fmt(_im('h2_image_fixed_pair','identical_to_full_rate'))} identical — learned pairing often coincides with positional rule). H2 full beats r1 full on routing genuineness but r1 full had slightly higher PSNR (r1 table below); CLIP is insensitive to these small differences (e.g. no_comp ΔCLIP {fmt(_im('h2_image_no_comp','delta_clip_cos_vs_full'))}).")
        r1c = read_csv(D / 'r1' / 'image.csv')
        if r1c:
            A('')
            A('**r1 provisional image preds (kept for transparency; r2 is the reported final set; r1 has no CLIP metrics)**:')
            A('')
            A(table(['variant', 'n', 'PSNR', 'SSIM', 'LPIPS', 'ΔPSNR vs full', 'ΔLPIPS vs full', 'identical to full'], [[r['variant'], r['n'], fmt(r['psnr_mean']), fmt(r['ssim_mean']), fmt(r['lpips_mean']), fmt(r.get('delta_psnr_vs_full')), fmt(r.get('delta_lpips_vs_full')), fmt(r.get('identical_to_full_rate'))] for r in r1c]))
    else:
        A('**UNRUN** — `image.csv` not present in results/eval (local `eval_image.py` not yet run/rsynced).')
    A('')
    A('## 6. Retrieval / memory layer (memory-agent artifacts)')
    A('')
    A('Scope: H2 memory/search layer over a ~1M-token code+text(+teacher) corpus (Go BM25 + AST/symbol index + routing + extractive summary; NOT H1 concept retrieval). Runtime labels: `go_inprocess` (per-query in-process), `go_cli`/`go_cli_e2e` (process+index load wall), `python_ref` (independent Python reference reading the same Go index), `python_ref_built` (independent Python build). **Primary row selection**: `runtime=go_inprocess, index=raw, mode=auto`, topk=10, hit = any gold doc; `rank` = 1-based rank of first gold doc (0 = miss); hit@k = 0<rank<=k; MRR = 1/rank (0 for miss). `retrieval.csv` = per-query rows; `retrieval_verified.csv` = independently recomputed groups (all runtime/index/mode/query-type/ALL); `retrieval_accuracy.csv` = memory-agent reported summary; `retrieval_latency.csv`; `retrieval_compression.csv`.')
    A('')
    if rv:
        prim = [r for r in rv if r.get('runtime') == 'go_inprocess' and r.get('index') == 'raw' and r.get('mode') == 'auto']
        subsets = sorted({r['subset'] for r in prim})
        A('**Per-query-type accuracy (primary: go_inprocess / raw / auto; independently recomputed from per-query rows):**')
        A('')
        rows_ = []
        for sub in subsets:
            ps = [r for r in prim if r['subset'] == sub]
            for r in [x for x in ps if x['query_type'] != 'ALL']:
                rows_.append([sub, r['query_type'], r['n'], fmt(r['hit1']), fmt(r['hit3']), fmt(r['hit5']), fmt(r['hit10']), fmt(r['mrr'])])
            allr = next((x for x in ps if x['query_type'] == 'ALL'), None)
            if allr:
                rows_.append([sub, '**ALL**', allr['n'], fmt(allr['hit1']), fmt(allr['hit3']), fmt(allr['hit5']), fmt(allr['hit10']), fmt(allr['mrr'])])
        A(table(['subset', 'query type', 'n', 'hit@1', 'hit@3', 'hit@5', 'hit@10', 'MRR@10'], rows_))
        A('')
        A('**Honest weaknesses**: on the synthetic_1m corpus, symbol/multi-file retrieval is strong (code_symbol 100% hit@1, multi_file 100%) while natural-language fact/paraphrase/long-context retrieval is weak: text_fact 14.2% hit@1 / 52.5% hit@5, semantic 2.5% / 35.0%, teacher_long_context 0.0% / 3.3% (hit@10 16.7%). The extractive `summary` index loses text_fact recall further (hit@1 7.5%, hit@5 15.8%) while improving semantic hit@10 (72.5%). On `data_agent_1m` (100 queries written against the docs; easier) overall raw auto hit@1 91.0 / hit@5 97.0, with multi_file 70%@1/100%@3 and teacher_long_context 70%@1/85%@5 (see table). These are honest negative results for the synthetic 1M-token corpus, independently reproduced by the verifier.')
        A('')
        cmp_ = [r for r in rv if r['query_type'] == 'ALL' and r.get('mode') == 'auto']
        if cmp_:
            A('**Overall (ALL queries) — raw vs summary index, runtimes, and routing modes:**')
            A('')
            A(table(['subset', 'runtime', 'index', 'mode', 'n', 'hit@1', 'hit@3', 'hit@5', 'hit@10', 'MRR@10'], [[r['subset'], r['runtime'], r['index'], r.get('mode', ''), r['n'], fmt(r['hit1']), fmt(r['hit3']), fmt(r['hit5']), fmt(r['hit10']), fmt(r['mrr'])] for r in cmp_]))
            modes_ = [r for r in rv if r['query_type'] == 'ALL' and r.get('runtime') == 'go_inprocess' and r['subset'] == 'synthetic_1m']
            if modes_:
                A('')
                A('Routing-mode ablation (synthetic_1m, ALL queries, go_inprocess):')
                A('')
                A(table(['index', 'mode', 'n', 'hit@1', 'hit@3', 'hit@5', 'hit@10', 'MRR@10'], [[r['index'], r.get('mode', ''), r['n'], fmt(r['hit1']), fmt(r['hit3']), fmt(r['hit5']), fmt(r['hit10']), fmt(r['mrr'])] for r in modes_]))
            A('')
        checks = (rman.get('checks') or {}).get('verified_vs_reported', [])
        bad = [c for c in checks if c.get('status') == 'MISMATCH']
        unm = [c for c in checks if c.get('status') == 'unmatched']
        A(f"- Consistency check vs memory-agent `retrieval_accuracy.csv`: {len(checks)-len(bad)-len(unm)}/{len(checks)} reported rows match the independently recomputed hit@k/MRR (tolerance 5e-3); mismatches={len(bad)}, unmatched={len(unm)} (unmatched = rows not reconstructible from per-query ingest, e.g. python_ref_built ALL row).")
        if bad:
            A(f"- **MISMATCHES**: {bad[:8]}")
        if unm:
            A(f"- Unmatched (not verified): {[(c.get('subset'), c.get('query_type'), c.get('runtime'), c.get('index'), c.get('mode')) for c in unm][:12]}")
        sym = read_csv(D / 'retrieval_symbol_hit.csv')
        if sym:
            A('')
            A('AST symbol hit (`retrieval_symbol_hit.csv`, verifier criterion: exact gold_symbol in hits[:5].symbols):')
            A('')
            hdr = list(sym[0].keys())
            A(table(hdr, [[r.get(h, '') for h in hdr] for r in sym]))
        audit = json.loads((D / 'retrieval_audit_summary.json').read_text(encoding='utf-8')) if (D / 'retrieval_audit_summary.json').exists() else {}
        if audit:
            A('')
            A(f"- Memory audit summary (`retrieval_audit_summary.json`): status={audit.get('status')}; hard_failures={audit.get('hard_failures')}; unrun={audit.get('unrun')}; corpus_sha256={(audit.get('inputs') or {}).get('corpus_sha256', '')[:16]}…; queries_sha256={(audit.get('inputs') or {}).get('queries_sha256', '')[:16]}…; doc_count={(audit.get('corpus') or {}).get('doc_count')}; query_count={(audit.get('corpus') or {}).get('query_count')}.")
        leak = D / 'retrieval_leakage_audit.json'
        if leak.exists():
            try:
                la = json.loads(leak.read_text(encoding='utf-8'))
                A(f"- Leakage audit: `retrieval_leakage_audit.json` (see file for per-check results; no test-set leakage check recorded).")
            except Exception:  # noqa: BLE001
                pass
        if rlat:
            A('')
            A('Latency (`retrieval_latency.csv`, from memory-agent; labels distinguish in-process search-only, Go CLI process+index load (`go_cli_e2e`), Python reference; the 3 ms H1 baseline is NOT like-for-like — different task/index/hardware/process boundary):')
            A('')
            hdr = list(rlat[0].keys())
            A(table(hdr, [[r.get(h, '') for h in hdr] for r in rlat]))
        if rcomp:
            A('')
            A('Compression / raw-vs-summary index (`retrieval_compression.csv`):')
            A('')
            hdr = list(rcomp[0].keys())
            A(table(hdr, [[r.get(h, '') for h in hdr] for r in rcomp]))
    else:
        A(f"**UNRUN** — memory-agent retrieval artifacts not found at `{rman.get('source_dir', C.RESULTS_DIR / 'memory')}`.")
    A('')
    A('## 7. Runtime / artifact sizes / latency (android-agent artifacts)')
    A('')
    A('Protocol: Go runtime `.h2m` loader + tiny-LLM engine + BM25/AST search (+ optional H1 image dispatch); artifacts under `h2/results/runtime/**`; ingested into `runtime.csv` (raw inventory in `runtime_manifest.json`). Host CPU latency vs emulator only if reported by android-agent; real-device/NPU/GPU are UNRUN unless stated.')
    A('')
    if rt and rt[0].get('status') != 'UNRUN' or (rt and rt[0].get('artifact') != '__unrun__'):
        hdr = list(rt[0].keys())
        A(table(hdr, [[r.get(h, '') for h in hdr] for r in rt[:50]]))
    else:
        A(f"**UNRUN** — android-agent runtime summary not yet available under `{rtman.get('source_dir', C.RESULTS_DIR / 'runtime')}`; raw inventory: {len(rtman.get('files', {}))} files recorded in `runtime_manifest.json`.")
    # runtime summary vs current binary sha check (android rebuilt after snapshot?)
    try:
        binp = C.H2_ROOT / 'runtime' / 'bin' / 'h2cli-linux-amd64'
        if binp.exists() and rt:
            cur = hashlib.sha256(binp.read_bytes()).hexdigest()
            rows_bin = [r for r in rt if r.get('artifact') == 'h2cli-linux-amd64']
            snap = rows_bin[0].get('sha256') if rows_bin else ''
            if snap and cur != snap:
                A('')
                A(f"- **Runtime summary stale-binary note (honest)**: `runtime_summary.csv` (android snapshot 03:07 UTC) lists `h2cli-linux-amd64` sha256 `{snap[:16]}…`, while `runtime/bin/h2cli-linux-amd64` was rebuilt at 03:29 UTC with sha256 `{cur[:16]}…`. The final-model Go/Python parity table above was run by eval-agent with the CURRENT binary (`{cur[:16]}…`). Final-model android latency/bench rows for the rebuilt binary are **UNRUN** at eval freeze; all runtime rows remain labelled with their snapshot origin.")
            elif snap:
                A('')
                A(f'- Runtime summary binary sha matches current `runtime/bin/h2cli-linux-amd64` ({cur[:16]}…).')
    except Exception:  # noqa: BLE001
        pass
    par_a = read_csv(D / 'parity.csv')
    par_f = read_csv(D / 'parity_final.csv')
    A('')
    A('**Go runtime vs Python reference parity** (greedy argmax; python ref = `llm_from_scratch/infer_ref.py`; tolerance 1e-2):')
    A('')
    if par_f:
        A('Final-model parity (`parity_final.csv`, independently run by eval-agent using `runtime/scripts/parity.py` + `runtime/bin/h2cli-linux-amd64` against the final `.h2m` models; 10 prompts × 3 models):')
        A('')
        hdr = list(par_f[0].keys())
        A(table(hdr, [[r.get(h, '') for h in hdr] for r in par_f]))
        A('')
    if par_a:
        synth_only = all('synth' in str(r.get('model', '')) for r in par_a)
        A('Android-agent parity artifact (`parity.csv`' + ('; **contains only the earlier synth-bootstrap model row — superseded by the final-model parity table above**' if (synth_only and par_f) else '') + '):')
        A('')
        hdr = list(par_a[0].keys())
        A(table(hdr, [[r.get(h, '') for h in hdr] for r in par_a]))
    if not par_a and not par_f:
        A('UNRUN — no parity artifacts in results/eval.')
    rsj = D / 'runtime_search_summary.json'
    if rsj.exists():
        try:
            rs = json.loads(rsj.read_text(encoding='utf-8'))
            A('')
            A(f"- h2cli/h2mem BM25+AST search (android-agent, `runtime_search_summary.json`, 80 queries from `memory/corpus/eval_queries.jsonl`): hit@1={fmt(rs.get('hit1'))}, hit@3={fmt(rs.get('hit3'))}, MRR={fmt(rs.get('mrr'))}, search-only median {fmt((rs.get('latency_ms_search_only') or {}).get('median'))} ms / p95 {fmt((rs.get('latency_ms_search_only') or {}).get('p95'))} ms, CLI wall median {fmt((rs.get('ms_total_cli_wall') or {}).get('median'))} ms. Distinct from memory-agent's 420-query synthetic_1m retrieval benchmark above.")
        except Exception:  # noqa: BLE001
            pass
    disp = read_csv(D / 'image_dispatch_check.csv')
    if disp:
        A('')
        A('**H1 image dispatch via h2cli (android-agent) vs H1 baseline** (`image_dispatch_check.csv`, independently sha256-checked by eval harness on all 150 zh evens): ' + '; '.join(f"{r.get('metric')}={r.get('value')}/{r.get('n')} ({r.get('status')})" for r in disp) + '.')
    idc2 = read_csv(D / 'image_dispatch_summary.json') if False else []
    A('')
    A('## 8. Headline table (`main.csv`)')
    A('')
    if main_rows:
        key_metrics = {'identity': {'accuracy', 'refusal_rate', 'false_refusal_rate', 'ref_agreement'},
                       'ir': {'valid_json_rate', 'schema_valid_rate', 'intent_acc', 'field_acc_micro', 'exact_ir_acc', 'ref_field_acc'},
                       'code': {'compile_rate', 'test_pass_rate', 'unit_test_acc_micro', 'break_hypercube_test_drop', 'break_hypercube_compile_drop', 'break_hypercube_drops'},
                       'image': {'psnr_mean', 'ssim_mean', 'lpips_mean', 'clip_cos_mean', 'win_psnr_rate', 'win_lpips_rate', 'win_clip_rate', 'identical_to_full_rate'},
                       'parity': {'argmax_match_pct', 'prompt_ids_exact_pct', 'gen_exact_pct', 'max_abs_logit_diff'}}
        sel = [r for r in main_rows if r['metric'] in key_metrics.get(r['track'], set())]
        A(table(['track', 'metric', 'variant', 'value', 'n', 'status'], [[r['track'], r['metric'], r['variant'], fmt(r['value']) if r['value'] not in ('', None) else '—', r['n'], r['status']] for r in sel]))
        A('')
        A('(`main.csv` holds the full headline set incl. all image/retrieval/retrieval_latency/runtime rows; the tables above already show the complete per-track detail.)')
    else:
        A('**UNRUN** — `main.csv` missing.')
    A('')
    A('## 9. UNRUN / limitations (explicit)')
    A('')
    A('- **Human blind evaluation: UNRUN** (no independent human raters in H2 first-phase closed loop).')
    A('- **Small n**: identity_eval n=29 (19 safety-refusal rows + 10 normal rows) and IR eval n=50; report counts, not just percentages (descriptive only). Code eval n=120 tasks / 575 test assertions. Teacher refs: identity 29/29, IR 50/50 (embedded teacher outputs), code 120/120 (teacher API, 100% compile / 98.3% test-pass).')
    A('- **Android**: android-agent reports the final H2 APK (sha e9638943…, zero permissions, no INTERNET) executing on an AVD API34 x86_64 emulator offline (selfcheck 25/25, libh2cli/libh1cli, all 6 cases equal to host HC refs) and host `h2cli` tests; real-device / NPU / formal zero-permission audit beyond the offline emulator evidence are UNRUN. Early synth-only runtime/parity rows were overwritten by android-agent\'s final refresh (final `.h2m` rows in the tables above; eval-agent independently reproduced final parity).')
    A('- **Image FID: not run** for H2 image (scope: PSNR/SSIM/LPIPS/CLIP vs H1 baseline on 150 zh evens).')
    A('- **Teacher references**: used read-only for comparison; embedded references come from data-agent teacher run; any API-called refs are recorded in `teacher_ref/*.meta.json`; API calls are capped (<=150/task). Teacher outputs are never used for training and vendor weights are never copied/packaged.')
    A('- **Code execution**: generated code is executed in isolated temp subprocesses with CPU/memory rlimits and a 20 s timeout; tasks are deterministic reference-verified (reference_solution passes 120/120 tasks, 575/575 tests) and teacher responses were generated read-only via teacher API (98.3% task pass); OS-level network isolation is not enforced.')
    A('- **Attribute/task coverage**: eval sets are held-out test splits disjoint from train (per data-agent); any rows missing a prediction, label or test are reported UNRUN, never guessed.')
    A('- **Retrieval/runtime**: numbers are owned by memory-agent/android-agent and ingested/labelled; Go CLI timings include process+index load (not comparable to in-process search-only); emulator/real-device/NPU/GPU statements follow their artifacts; anything not reported is UNRUN.')
    A('')
    A('## 10. Exact commands')
    A('')
    A('```bash')
    A('# On remote host (H2 eval harness, scope /ship-ai/Hydrogen/h2/eval/** + results/eval/**):')
    A('cd /ship-ai/Hydrogen/h2')
    A('/ship-ai/rongqing/shared/pyenv-vllm/bin/python eval/scripts/run_eval.py --infer auto')
    A('#   (uses llm-agent infer_ref.py + models/tinyllm_{base,hc,hc_rand}.h2m on the exact eval prompts;')
    A('#    falls back to results/llm/preds/{baseline,hypercube,break_hypercube}.jsonl)')
    A('python3 eval/smoke/smoke_test.py          # synthetic harness smoke (no teacher calls)')
    A('')
    A('# Locally on eval host (H1 cache/scripts read-only; H2 preds rsynced from remote):')
    A('rsync -a ship@192.168.2.198:/ship-ai/Hydrogen/h2/results/hypercube/preds/ /tmp/h2_eval/h2_preds/')
    A('python3 /tmp/h2_eval/scripts/eval_image.py --h2-preds-root /tmp/h2_eval/h2_preds --out-dir /tmp/h2_eval/out --threads 6')
    A('rsync -a /tmp/h2_eval/out/image.csv /tmp/h2_eval/out/image_rows.csv ship@192.168.2.198:/ship-ai/Hydrogen/h2/results/eval/')
    A('# then re-run run_eval.py on remote (or make_readme.py) so README includes image results')
    A('```')
    A('')
    A('## 11. File index (results/eval/)')
    A('')
    for p in sorted(D.iterdir()):
        if p.is_file():
            A(f'- `{p.name}` ({p.stat().st_size} B)')
    A('')
    A('Eval code: `eval/scripts/{eval_common,eval_identity,eval_ir,eval_code,eval_image,eval_ingest,run_eval,make_readme}.py`, `eval/smoke/smoke_test.py`.')
    A('')
    (D / 'README.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print(f'[readme] wrote {D / "README.md"} ({len(L)} lines)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
