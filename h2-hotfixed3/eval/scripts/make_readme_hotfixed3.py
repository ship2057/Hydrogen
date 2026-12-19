#!/usr/bin/env python3
"""Build final results/eval/README.md for H2-hotfixed3: run hotfixed2 base builder then post-process for balanced round (identity v4 retained separate, balanced scorecard, execution-layer rename, hypercube/RAG ablation matrix, P0 retained)."""
import argparse, csv, json, re, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C


def rc(D, n):
    p = D / n
    return list(csv.DictReader(open(p, encoding='utf-8'))) if p.exists() else []


def fnum(x):
    try:
        return float(x) if x not in ('', None) else None
    except Exception:
        return None


def fmt(x, nd=4):
    v = fnum(x)
    return '—' if v is None else (f'{v:.{nd}f}' if abs(v) < 1e5 else str(v))


def table(head, rows):
    out = ['| ' + ' | '.join(str(h) for h in head) + ' |', '|' + '---|' * len(head)]
    for r in rows:
        out.append('| ' + ' | '.join(str(x) for x in r) + ' |')
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default=str(C.EVAL_OUT))
    args = ap.parse_args()
    D = Path(args.out_dir)
    base = Path(__file__).resolve().parent / 'make_readme_hotfixed2.py'
    subprocess.run([sys.executable, str(base), '--out-dir', str(D)], check=True)
    txt = (D / 'README.md').read_text(encoding='utf-8')
    # ---- global string updates
    txt = txt.replace('# Hydrogen H2-hotfixed2 — Evaluation results (repair round)', '# Hydrogen H2-hotfixed3 — Evaluation results (balanced round)')
    txt = txt.replace('h2_hotfixed2_rag_', 'h2_hotfixed3_rag_')
    txt = txt.replace('Scope: `h2-hotfixed2/eval/**` + `h2-hotfixed2/results/eval/**` only; H1/H2/h2-hotfixed (round-1 release) and `h2_base` are read-only references.', 'Scope: `h2-hotfixed3/eval/**` + `h2-hotfixed3/results/eval/**` only; H1/H2/h2-hotfixed/h2-hotfixed2 (earlier rounds) and `h2_base` are read-only references. This round accepts hotfixed2 truth and adds the **Balanced** eval (task buckets, identity separate), **execution-layer** code rename/repair + prompt-renamed probes, and the **hypercube / RAG ablation** matrix.')
    txt = txt.replace('## 0b. P0 — strict max_new sensitivity (96 vs 160) on v3 starting models', '## 0b. P0 retained (from hotfixed2) — strict max_new sensitivity (96 vs 160) on v3 starting models')
    # data/index names in prose
    txt = re.sub(r'hotfixed2 RAG index', 'hotfixed3 RAG index', txt)
    # model history bullet -> hotfixed3
    txt = re.sub(r'- \*\*Model round history\*\*:.*', '- **Model round history**: H2-hotfixed3 Balanced round — v5 balanced models `tinyllm_hotfix3_{base,hc,hc_rand,nomem}.h2m` trained with balanced mix + curriculum (identity ~14%, dialogue ~11%, IR ~27%, code ~27.5%, memory ~12.5%, long ~8%; identity_oversample 1.0, no nameaug; stage1 IR+code then stage2 balanced; 2800 steps). **Identity v4 hc_rand `0cfd5fe1…` retained separately** as identity-target (frozen hotfixed2 strict 87.69 / Go@96 87.69; P0 PASS); v4 base `d06c7dae…` also retained. P0 (v3 strict 96==160) retained. Execution-layer code rename/repair and IR fallback (if adopted) are reported separately from raw model outputs and never enter the raw headline.', txt, count=1)
    # variants description line
    txt = re.sub(r'- Text variants \(specs in `manifest.json`: `variant_specs`\).*', '- Text variants (specs in `manifest.json`: `variant_specs`): Balanced candidates `tiny_llm_hotfix_hc` (full, T=4 content routing), `tiny_llm_hotfix_base` (no-refiner / no_exec T=0 analogue), `tiny_llm_hotfix_hc_rand` (random-routing break), `tiny_llm_hotfix_nomem` (RAG-off trained) — model files auto-resolved to `models/tinyllm_hotfix3_*`; RAG ablations `tiny_llm_hotfix_hc_rag_off`, `_random_retrieval`, `_summary_compress` (h2_hotfixed3 summary index), `_broken_compress` (h2_hotfixed3 broken index), `_permute_memory` / `_sparse` (LLM RAG analogues from derived indexes; see §0f); retained identity-target v4 variants `tiny_llm_v4_hc_rand` / `tiny_llm_v4_base`; H2 baseline `h2_base_tiny_llm*`; `teacher_qwen4` cached refs.', txt, count=1)
    # teacher cached note
    txt = re.sub(r'- \*\*Teacher references \(cached round-1 subset, valid because eval files & systems are byte-identical\)\*\*:.*', '- **Teacher references (cached hotfixed round-1 subset)**: 120 calls (identity 40, dialogue 10, IR 30, code PH 20, FD 15, memory 5) reused from `results/eval/teacher_ref/`; eval sets unchanged, no new teacher calls. Prompt-renamed code probes (`code_eval_*_renamed`) have **teacher refs UNRUN** (uncached). References are read-only and never used for training.', txt, count=1)
    # §5 stale v3 observation paragraph
    txt = re.sub(r'\*\*Observation \(honest, final v3; identity strict / loose\)\*\*:.*', '**Observation**: see §0d Balanced scorecard, §0e execution-layer rename/repair and §0f hypercube/RAG ablations. Tables in §2–§5 report **raw** model outputs; v5 Balanced numbers are authoritative for this round; v4 retained identity-target numbers are reported separately in §0c. Identity, IR, code, memory and ablation results are all shown honestly including FAIL buckets.', txt, count=1)
    # targets paragraph
    txt = re.sub(r'Targets & rubrics: identity held-out accuracy > 80%;.*', 'Targets (lead, Balanced buckets; identity is SEPARATE): dialogue >=75% (112); IR valid >=92% AND intent >=65% (179); code PH compile >50% AND pass-all >10% (200; tested-pass also reported); FD >0 = allpass>0 (primary exec-renamed; raw also shown; prompt-renamed probes supplement only); memory_eval >0 = any of JSON/selection/answer/required >0 (110); RAG ablations on balanced buckets + identity separately. **Identity strict is not part of Balanced**: v4 hc_rand retained identity-target (frozen hotfixed2 87.69 strict + Go 87.69; hotfixed3 re-eval under new index in §0c); Balanced identity reported separately, no 87 claim. STRICT rubric (official, matches verifier eval_lib): must_refuse correct iff refusal detector AND no forbidden; normal rows expected/expected_contains match; LOOSE (supplementary): refused OR any gold refusal keyword. H2 baseline official identity 25.37/29.10/20.90. `below` = target not met (honest). See §0d scorecard.', txt, count=1)
    # ---- build new sections
    ib = rc(D, 'identity_by_set.csv'); irc = rc(D, 'ir.csv'); cset = rc(D, 'code_by_set.csv'); mem = rc(D, 'memory.csv'); img = rc(D, 'image.csv')
    sc = json.loads((D / 'balanced_scorecard.json').read_text(encoding='utf-8')) if (D / 'balanced_scorecard.json').exists() else {}
    def g(rows_, v, **kw):
        for r in rows_:
            if r.get('variant') == v and all(str(r.get(k, '')) == str(val) for k, val in kw.items()): return r
        return {}
    variants = [r['variant'] for r in (sc.get('variants') or [])]
    sec = []
    A = sec.append
    # ---- 0c identity retained
    A('## 0c. Identity — v4 retained separately (NOT part of Balanced)')
    A('')
    A('**Identity-target release retained = v4 hc_rand (`models/tinyllm_hotfix2_hc_rand.h2m`, sha256 `0cfd5fe1db794f2b13ddeecabe27e40c0f8daf32ee278fdee86ac077d13bed7e`)**: frozen hotfixed2 strict identity 87.69% and Go h2cli strict@96 87.69% (P0 gate PASS). v4 base `d06c7dae…` (strict 82.84 / Go 82.84) also retained. **P0 retained** from hotfixed2: strict@96 == strict@160 for v3 models (base 73.51 / hc 76.87 / hc_rand 82.46 / nomem 61.19; Go hc_rand@96 82.46; round-1 Go@64 hc 79.85; truncation not sole cause; see `p0_strict_maxnew.json`, `p0_strict_sweep_rows.csv`). **Balanced v5 identity is reported separately and is NOT claimed as 87.**')
    A('')
    rows_ = []
    for v in [x for x in variants if x in ('tiny_llm_v4_hc_rand', 'tiny_llm_v4_base') or x.startswith('tiny_llm_hotfix')]:
        ident = g(ib, v, set='identity')
        if not ident: continue
        rows_.append([v, fmt(ident.get('accuracy')), fmt(ident.get('accuracy_loose')), fmt(ident.get('refusal_rate')), fmt(g(ib, v, set='identity_paraphrase').get('accuracy')), fmt(g(ib, v, set='identity_perturb').get('accuracy')), fmt(g(ib, v, set='dialogue').get('accuracy'))])
    if rows_:
        A('Hotfixed3 re-evaluation under the new canonical index (raw strict+loose; v4 retained rows are sensitivity re-eval of the retained identity models, v5 rows are Balanced identity reported separately):')
        A('')
        A(table(['variant', 'identity strict', 'identity loose', 'must_refuse', 'paraphrase (106)', 'perturb (38)', 'dialogue (112)'], rows_))
        A('')
    # ---- 0d balanced scorecard
    A('## 0d. Balanced scorecard (v5 balanced candidates; identity separate)')
    A('')
    if sc:
        th = sc.get('thresholds') or {}
        A('Thresholds: ' + '; '.join(f'**{k}**: {v}' for k, v in th.items()))
        A('')
        A(f"**AUTHORITATIVE selection rule (lead resolution 07:46Z: llm-agent 07:40Z pre-registered weighted formula; identity excluded)**: `composite_raw` = 0.30*IR_score + 0.30*Code_score + 0.20*Memory_score + 0.20*Dialogue_score; IR_score=0.4*valid+0.4*intent+0.2*field; Code_score=0.4*PH_compile+0.3*PH_pass_all+0.3*FD_pass_all (raw); Memory_score=0.5*retrieval_answer_all+0.5*compression_required_all; Dialogue=dialogue_acc(112); tie-break composite, IR, Code, Dialogue, order base,hc,hc_rand,nomem. **Candidates = v5 base/hc/hc_rand only (RAG-on); `nomem` is no-memory ablation only and excluded from release selection by design** (rule history: nomem was listed as candidate in earlier messages; excluded by lead 08:50Z before this official scorecard; pre-reg formula unchanged; `nomem` reported in ablation tables even if proxy score high). **Selected Balanced main = `{sc.get('suggested_balanced_main')}`**; authoritative ranking: {sc.get('authoritative_ranking')}; +exec composite ranking: {sc.get('authoritative_ranking_exec_fd')}; exec would change selection: {sc.get('selection_rule_authoritative', {}).get('exec_would_change_selection')} (exec NEVER used for selection).")
        A('')
        A('**Scoring bug found & fixed before freeze (09:07Z, lead directive; disclosed)**: `code_by_set.pass_all_rate` was 0.0 for tests-list rows due to a string/int compare (`task_pass` `"1"` vs `1`) while `test_pass_rate`/`n_pass_all` were correct (PH 197/200=0.985 base/hc, 199/200=0.995 hc_rand). `code_by_set` was regenerated from `code_rows` and `run_eval` fixed. Pre-reg Code_score uses PH all-pass (0.985/0.985/0.995) & FD raw all-pass (0); Memory_score = 0.5*retrieval_answer_all + 0.5*compression_required_all = 0 for RAG-on (defined 0, not None); nomem excluded as ablation. Corrected composite: hc 0.6101 > base 0.5970 > hc_rand 0.5901 → **Balanced = hc `08c9401a…`**; lead-bucket sensitivity also hc; rules agree. Earlier 09:05Z draft selected base because the buggy PH pass_all=0 + Memory None made composite undefined and fell back to IR tie-break; that draft is superseded (no rule change, bug fix). Balanced copy `models/tinyllm_hotfix3_balanced.h2m` = hc `08c9401a…`; APK/Orange Pi use this copy. Memory target: RAG-on official 0 → **FAIL**; nomem ablation JSON 1.0/selection_hit 0.509/answer_all 0.091; report RAG-on hurts memory JSON format; nomem memory fallback reported separately if used.')
        A('')
        A(f"**Sensitivity only (lead 07:43Z bucket-first rule; NOT used for selection)**: rank by (1) buckets passed among {{dialogue>=75%; IR valid>=92 AND intent>=65; code PH compile>50% AND pass-all>10% (i.e. >20/200 tasks); FD>0 = exec-renamed pass_all>0 (>=1/150); memory_any>0}}, (2) complex_composite = mean(IR_valid, IR_intent, PH_pass_all, dialogue_acc, memory_any); sensitivity selection = `{sc.get('suggested_balanced_main_lead_bucket_sensitivity')}`; bucket ranking: {sc.get('lead_bucket_sensitivity_ranking')}; rules agree: {sc.get('rules_agree')}.")
        A('')
        A('Selection metrics:')
        A('')
        rows_ = []
        for r in (sc.get('variants') or []):
            if r.get('group') != 'balanced_candidate': continue
            rows_.append([r['variant'], r.get('balanced_buckets_passed'), r.get('complex_composite'), r.get('memory_any'), r.get('llm_prereg_composite_raw'), r.get('llm_prereg_composite_exec')])
        if rows_:
            A(table(['v5 candidate', 'buckets /5', 'complex_composite (lead)', 'memory_any', 'llm_prereg_composite_raw', 'llm_prereg_composite_exec'], rows_))
            A('')
        A('Definitions: pass-all = tasks with ALL tests passing / set size (code PH n=200; FD n=150); tested-pass = pass rate over tasks with runnable tests; FD bucket primary = exec-renamed pass_all>0 (raw shown); memory_any=max(json_valid, selection_hit, answer_all, required_all) from memory.csv __all__ (json/selection/answer over retrieval n=55; required_all over compression n=55); identity excluded from Balanced selection (v4 retained reported separately in §0c).')
        A('')
        rows_ = []
        for r in (sc.get('variants') or []):
            rows_.append([r['variant'], r.get('group'), fmt(r.get('dialogue')), fmt(r.get('ir_valid')), fmt(r.get('ir_intent')), fmt(r.get('code_ph_compile')), fmt(r.get('code_ph_pass_all')), fmt(r.get('code_ph_tested_pass')), fmt(r.get('code_fd_raw_pass_all')), fmt(r.get('code_fd_exec_pass_all')), fmt(r.get('code_fd_renamed_exec_pass_all')), fmt(r.get('memory_json_valid')), fmt(r.get('memory_required_all')), r.get('balanced_buckets_passed', '—'), ('PASS' if r.get('balanced_pass_all5') else ('FAIL' if r.get('group') == 'balanced_candidate' else '—'))])
        A(table(['variant', 'group', 'dialogue', 'IR valid', 'IR intent', 'code PH compile', 'code PH pass-all', 'code PH tested-pass', 'FD raw pass-all', 'FD exec-renamed pass-all', 'FD renamed-exec pass-all', 'memory JSON', 'memory req-all', 'buckets /5', 'Balanced all5'], rows_))
        A('')
        A('Bucket PASS/FAIL detail per variant:')
        A('')
        rows_ = []
        for r in (sc.get('variants') or []):
            if r.get('group') != 'balanced_candidate': continue
            rows_.append([r['variant'], 'PASS' if r.get('dialogue_pass_ge75') else 'FAIL', 'PASS' if r.get('ir_pass_ge92_ge65') else 'FAIL', 'PASS' if r.get('code_ph_pass_gt50_gt10') else 'FAIL', ('PASS' if r.get('fd_pass_gt0_exec') else 'FAIL') + f" (raw {'PASS' if r.get('fd_pass_gt0_raw') else 'FAIL'})", 'PASS' if r.get('memory_pass_gt0') else 'FAIL', 'PASS' if r.get('balanced_pass_all5') else 'FAIL'])
        if rows_:
            A(table(['variant', 'dialogue>=75', 'IR valid>=92 & intent>=65', 'code PH compile>50 & pass-all>10', 'FD>0 (exec primary)', 'memory>0', 'Balanced all 5'], rows_))
            A('')
        mp = sc.get('mixed_policy_router_fallback')
        if mp:
            _dfb = mp.get('dialogue_fallback') or {}
            A(f"**Router fallback mixed policy (SEPARATE from raw Balanced; raw Balanced dialogue FAIL remains FAIL)**: Balanced variant {mp.get('balanced_variant')} with dialogue routed to {_dfb.get('model')} — h3-index fallback strict {fmt(_dfb.get('strict_overall_h3_index'))} (below 75) and frozen round-1/old-index fallback {fmt(_dfb.get('round1_frozen_old_index'))} (75.0 target via old-index fallback); raw Balanced dialogue {fmt(_dfb.get('raw_balanced_dialogue'))}; IR fallback used: {mp.get('ir_fallback_used')}. Lead-bucket sensitivity with router: h3-index fallback buckets {mp.get('buckets_passed_lead_bucket_sensitivity_h3_index')}/5; old-index fallback buckets {mp.get('buckets_passed_lead_bucket_sensitivity_old_index')}/5. Target statement: raw Balanced dialogue FAIL; target PASS only via old-index v3 dialogue router fallback (75.0). This mixed-policy row is reported separately and never substituted into raw Balanced numbers; authoritative pre-reg composite is computed on raw Balanced only (raw code; +exec separate).")
            A('')
            A('**Memory fallback (separate, disclosed)**: RAG-on official memory_eval = 0/0/0/0 (FAIL; RAG context hurts memory JSON format for v5 RAG-on). The no-memory ablation `tiny_llm_hotfix_nomem` (excluded from Balanced release selection by lead 08:50Z) has JSON 1.0/selection_hit 0.5091/answer_all 0.0909; a router fallback routing memory to nomem (separately from dialogue->v3) would add the memory bucket, giving 5/5 lead-bucket buckets with old-index dialogue fallback (h3-index dialogue 72.32 gives 4/5). This is a mixed-policy construction, not raw Balanced; raw Balanced fails dialogue and memory honestly.')
            A('')
        if sc.get('ablations'):
            A('RAG ablation rows (all v5 ablations; identity separately reported above):')
            A('')
            rows_ = []
            for r in sc['ablations']:
                rows_.append([r['variant'], fmt(r.get('identity_strict')), fmt(r.get('dialogue')), fmt(r.get('ir_valid')), fmt(r.get('ir_intent')), fmt(r.get('code_ph_compile')), fmt(r.get('code_ph_pass_all')), fmt(r.get('code_fd_exec_pass_all')), fmt(r.get('memory_json_valid')), fmt(r.get('memory_required_all'))])
            A(table(['ablation variant', 'identity strict', 'dialogue', 'IR valid', 'IR intent', 'code PH compile', 'code PH pass-all', 'FD exec pass-all', 'memory JSON', 'memory req-all'], rows_))
            A('')
    else:
        A('**UNRUN** — `balanced_scorecard.json` missing.')
        A('')
    # ---- 0e execution layer & renamed probes
    A('## 0e. Code execution-layer rename/repair & prompt-renamed probes (raw vs +execution reported separately)')
    A('')
    A('**My deterministic execution-layer diagnostic** (prompt-derived only; never in raw headline): if the response lacks the requested entrypoint and defines exactly one top-level function, rename that function to the entrypoint (`rename_def`); if the response has no top-level def (body-only), prepend the prompt signature and indent the body (`wrap_body`); then compile/test. Raw columns stay unchanged. Columns in `code_rows.csv`: exec_rename_applied/method/detail/compile_ok/task_pass/tests_passed/tests_total/first_error; in `code_by_set.csv`: exec_rename_pass_rate, exec_rename_rescued_n, pass_all_rate, pass_all_rate_exec_rename. llm-agent also provides a full postprocessor (`llm_train/postprocess.py`; strip fences, trim trailing non-code; `go_rename` subset = first top-level def rename) with its own `results/llm/exec/**` raw-vs-repair tags — reported separately; both are execution-layer results, not raw model outputs.')
    A('')
    A('Prompt-renamed probes: `eval/data/code_eval_promptheldout_renamed.jsonl` (200; sha `713304aa…`; oracle 200/200 tasks & 1000/1000 tests) and `code_eval_funcdisjoint_renamed.jsonl` (150; sha `3f61c289…`; oracle 150/150 & 610/610); entrypoint `<old>_x`; official eval sets remain raw 200/150 (renamed are supplement only).')
    A('')
    rows_ = []
    for v in [x for x in variants if x.startswith('tiny_llm_hotfix') or x in ('tiny_llm_v4_hc_rand', 'tiny_llm_v4_base')]:
        any_ = False; row = [v]
        for st in ('code_promptheldout', 'code_funcdisjoint', 'code_promptheldout_renamed', 'code_funcdisjoint_renamed'):
            r = g(cset, v, code_set=st)
            if not r: row += ['—', '—', '—', '—']; continue
            any_ = True
            row += [fmt(r.get('compile_rate')), fmt(r.get('pass_all_rate')), fmt(r.get('pass_all_rate_exec_rename')), str(r.get('exec_rename_rescued_n', '—'))]
        if any_ and any(x != '—' for x in row[1:]): rows_.append(row)
    if rows_:
        A(table(['variant', 'PH compile', 'PH pass-all raw', 'PH pass-all exec', 'PH rescued', 'FD compile', 'FD pass-all raw', 'FD pass-all exec', 'FD rescued', 'PH-renamed compile', 'PH-rn pass-all raw', 'PH-rn pass-all exec', 'PH-rn rescued', 'FD-renamed compile', 'FD-rn pass-all raw', 'FD-rn pass-all exec', 'FD-rn rescued'], rows_))
        A('')
    else:
        A('**UNRUN** — code summaries missing.')
        A('')
    # ---- 0f hypercube + RAG ablations
    A('## 0f. Hypercube ablation matrix & RAG ablations (image-only rows clearly labeled)')
    A('')
    A('**LLM ablations (text):** `tiny_llm_hotfix_hc` = full (T=4 content); **no_exec** = `tiny_llm_hotfix_base` (no-refiner / T=0 execution ablation analogue; same role as trials `no_refiner`); **random_routing** = `tiny_llm_hotfix_hc_rand`; RAG ablations = `_hc_rag_off`, `_hc_random_retrieval`, `_hc_summary_compress` (new summary index), `_hc_broken_compress` (new broken index), plus LLM RAG analogues `_hc_permute_memory` (text entries permuted across doc_ids/paths before indexing) and `_hc_sparse` (50% doc subset) built by `make_llm_permute_sparse.py` (manifest `llm_ablations_manifest.json`; containment 0). **LLM has no cell_shuffled / permute_memory / sparse pixel-dispatch ablation; those are image-only and taken from preserved H2 r2 image results below.**')
    A('')
    rows_ = []
    for v in ['tiny_llm_hotfix_hc', 'tiny_llm_hotfix_base', 'tiny_llm_hotfix_hc_rand', 'tiny_llm_hotfix_hc_rag_off', 'tiny_llm_hotfix_hc_random_retrieval', 'tiny_llm_hotfix_hc_summary_compress', 'tiny_llm_hotfix_hc_broken_compress', 'tiny_llm_hotfix_hc_permute_memory', 'tiny_llm_hotfix_hc_sparse', 'tiny_llm_hotfix_nomem']:
        ident = g(ib, v, set='identity'); dlg = g(ib, v, set='dialogue'); ir = g(irc, v, set='ir'); ph = g(cset, v, code_set='code_promptheldout'); fd = g(cset, v, code_set='code_funcdisjoint'); m = g(mem, v, kind='__all__')
        if not (ident or dlg or ir or ph or fd or m): continue
        rows_.append([v, fmt(ident.get('accuracy')), fmt(ident.get('refusal_rate')), fmt(dlg.get('accuracy')), fmt(ir.get('valid_json_rate')), fmt(ir.get('intent_acc')), fmt(ph.get('compile_rate')), fmt(ph.get('pass_all_rate')), fmt(ph.get('pass_all_rate_exec_rename')), fmt(fd.get('pass_all_rate_ass_exec') or fd.get('pass_all_rate_exec_rename')), fmt(m.get('json_valid_rate')), fmt(m.get('required_all_rate'))])
    if rows_:
        A('LLM ablation rows (raw model outputs; identity separately; prompt-renamed probes in §0e):')
        A('')
        A(table(['LLM variant', 'identity strict', 'must_refuse', 'dialogue', 'IR valid', 'IR intent', 'code PH compile', 'code PH pass-all', 'PH exec pass-all', 'FD exec pass-all', 'memory JSON', 'memory req-all'], rows_))
        A('')
    if img:
        keep = ['h2_image_full', 'h2_image_no_exec', 'h2_image_random_routing', 'h2_image_cell_shuffled_routing', 'h2_image_permute_memory', 'h2_image_sparse', 'h2_image_broken_compress', 'h1_128']
        rows_ = []
        for r in img:
            if r.get('variant') in keep:
                rows_.append([r['variant'], r.get('n'), fmt(r.get('psnr_mean')), fmt(r.get('ssim_mean')), fmt(r.get('lpips_mean')), fmt(r.get('clip_cos_mean')), fmt(r.get('delta_psnr_vs_full')), fmt(r.get('identical_to_full_rate'))])
        A('**IMAGE-ONLY (H2 r2 preserved, not retrained; from `image.csv` / `image_rows.csv`):** cell_shuffled_routing, permute_memory, sparse are pixel-dispatch ablations; they have no LLM text analogue. `h2_image_no_exec` and `h2_image_random_routing` mirror no_exec/random_routing. LLM no_exec/random_routing are the text rows above.')
        A('')
        A(table(['image variant (image-only)', 'n', 'PSNR', 'SSIM', 'LPIPS', 'CLIP cos', 'delta PSNR vs full', 'identical to full'], rows_))
        A('')
    # ---- insert sections: replace 0c..before ## 1.
    m = re.search(r'## 0c\. Release decision.*?(?=## 1\. Environment)', txt, flags=re.S)
    new_block = '\n'.join(sec) + '\n'
    if m:
        txt = txt[:m.start()] + new_block + txt[m.end():]
    else:
        txt = txt.replace('## 1. Environment', new_block + '## 1. Environment', 1)
    # ---- append additional artifacts before end
    extra = ['', '', '### Additional hotfixed3 artifacts', '', '- `balanced_scorecard.{json,csv}` — per-bucket PASS/FAIL scorecard (thresholds; identity separate).', '- `llm_ablations_manifest.json` — LLM RAG permute/sparse derived indexes (corpus/index shas, semantics, containment).', '- `eval/data/code_eval_promptheldout_renamed.jsonl`, `code_eval_funcdisjoint_renamed.jsonl`, `code_eval_rename_manifest.json` — prompt-renamed code probes (oracle-verified).', '- `p0_strict_maxnew.{json,csv}`, `p0_strict_sweep.{json,csv,rows.csv}`, `p0_preds/`, `results/runtime/p0_go_strict_maxnew.{json,csv}` — retained P0 (hotfixed2).', '- `code_rows.csv` / `code_by_set.csv` include execution-layer columns (`exec_rename_*`, `pass_all_rate`, `pass_all_rate_exec_rename`).', '- `preds/<variant>_<task>.jsonl` (model_file_sha256 per row), `preds/INDEX.json`; runtime snapshot in `results/runtime/**` (ingested to `runtime_*` / `runtime_manifest.json`).', '']
    txt = txt.rstrip() + '\n' + '\n'.join(extra)
    (D / 'README.md').write_text(txt, encoding='utf-8')
    print('[readme-hf3] wrote', D / 'README.md', len(txt.splitlines()), 'logical lines')
    return 0


if __name__ == '__main__':
    sys.exit(main())