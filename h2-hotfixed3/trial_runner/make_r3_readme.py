#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Generate R3 README sections (Results + Honest notes) from trials.csv/best_by_bucket/summary and patch README.md markers."""
import csv, json, statistics as st, collections, time
from pathlib import Path
ROOT = Path('/ship-ai/Hydrogen/h2-hotfixed3'); OUT = ROOT / 'results' / 'trials'


def num(x, d=None):
    try:
        return float(x) if x not in (None, '') else d
    except Exception:
        return d


def fmt(x, nd=4):
    return '' if x is None else f'{x:.{nd}f}'


def main():
    rows = list(csv.DictReader(open(OUT / 'trials.csv', encoding='utf-8')))
    new = [r for r in rows if r['family'] == 'llm' and r.get('data_mix') == 'v5_balanced']
    new = [r for r in new if r['status'] in ('completed', 'early_stopped')]
    old = [r for r in rows if r['family'] == 'llm' and r.get('data_mix') != 'v5_balanced']
    img = [r for r in rows if r['family'] == 'image']
    for r in new:
        r['_comp'] = num(r.get('proxy_task_composite'), 0.0)
        r['_prereg'] = num(r.get('proxy_prereg_weighted_composite'))
    new.sort(key=lambda r: -(r['_comp'] or 0))
    def prereg(r):
        v = num(r.get('proxy_ir_valid_rate')); i = num(r.get('proxy_ir_intent_acc')); sem = num(r.get('proxy_ir_semantic_rate'))
        ir = None if (v is None or i is None) else 0.4 * v + 0.4 * i + 0.2 * (sem if sem is not None else 0.0)
        c = num(r.get('proxy_code_compile_rate')); u = num(r.get('proxy_code_unit_rate'))
        code = None if c is None else (0.4 * c + 0.6 * (u if u is not None else c))
        ra = num(r.get('proxy_memory_retrieval_acc')); ca = num(r.get('proxy_memory_compression_acc')); ma = num(r.get('proxy_memory_acc'))
        mem = (0.5 * ra + 0.5 * ca) if (ra is not None and ca is not None) else ma
        dlg = num(r.get('proxy_dialogue_acc'))
        parts = [(0.30, ir), (0.30, code), (0.20, mem), (0.20, dlg)]
        if any(x is None for _, x in parts):
            avail = [(w, x) for w, x in parts if x is not None]
            return (sum(w * x for w, x in avail) / sum(w for w, _ in avail)) if avail else None
        return sum(w * x for w, x in parts)
    for r in new:
        r['_prereg'] = prereg(r)
    new_pr = [r for r in new if r.get('_prereg') is not None]
    new_pr.sort(key=lambda r: -(r['_prereg'] or 0))
    bbb = json.load(open(OUT / 'best_by_bucket.json'))
    summ = json.load(open(OUT / 'summary.json'))
    dv = json.load(open(OUT / 'data_version.json'))
    def bscore(r, k):
        if k == 'identity': return num(r.get('proxy_identity_acc'))
        if k == 'dialogue': return num(r.get('proxy_dialogue_acc'))
        if k == 'ir':
            v, i = num(r.get('proxy_ir_valid_rate')), num(r.get('proxy_ir_intent_acc'))
            return None if (v is None or i is None) else (v + i) / 2
        if k == 'code':
            c, u = num(r.get('proxy_code_compile_rate')), num(r.get('proxy_code_unit_rate'))
            return None if c is None else ((c + u) / 2 if u is not None else c)
        if k == 'memory': return num(r.get('proxy_memory_acc'))
    stc = collections.Counter(r['status'] for r in rows)
    orig = collections.Counter(r['origin'] for r in new)
    gen = collections.Counter(r['generation'] for r in new)
    evo = [r for r in new if r['origin'] in ('mutate', 'crossover')]
    L = []
    L.append('### 6.1 Counts / hashes / data versions')
    L.append('')
    L.append(f"- canonical rows: **{len(rows)}** = carried old **{len(old)}** LLM (r1/r2, hotfixed1 data) + **{len(img)}** image (round-1 carried; baseline H2 r2 + 9 initial + 4 mutate) + **new R3 {len(new)}** LLM on v5_balanced (origins {dict(orig)}, gens {dict(gen)}). Statuses: {dict(stc)}; 0 failed, 0 OOM, 0 runner-killed.")
    L.append(f"- R3 selection: primary_metric=task_composite (higher better); composite recompute max diff from bucket columns = {summ.get('composite_recompute_maxdiff')}; old rows not ranked with R3 rows (different data/primary metric); image unchanged.")
    L.append(f"- frozen hashes (summary.json): trials.csv {summ['files']['trials.csv']['sha256']} ({summ['files']['trials.csv']['bytes']} B); best_config.json {summ['files']['best_config.json']['sha256']}; README {summ['files'].get('README.md',{}).get('sha256','')}; data_version.json {summ['files']['data_version.json']['sha256']}.")
    L.append(f"- data: new R3 = v5_balanced: data_raw train sha {(dv['files'].get('v5/data_raw/train.jsonl') or {}).get('sha256','')[:16]}..., val {(dv['files'].get('v5/data_raw/val.jsonl') or {}).get('sha256','')[:12]}..., tokenizer_hotfix3 {(dv['files'].get('v5/tokenizer_hotfix3.json') or {}).get('sha256','')[:16]}..., index {(dv['files'].get('v5/index/h2_hotfixed3_rag_raw.h2mi') or {}).get('sha256','')[:16]}...; canonical worker {(dv['files'].get('v5/worker_canonical_llm_train_train_trial.py') or {}).get('sha256','')[:16]}...; worker copy {(dv['files'].get('r3/worker_train_trial_r3.py') or {}).get('sha256','')[:16]}...; bucket module {(dv['files'].get('r3/r3_bucket_proxy.py') or {}).get('sha256','')[:16]}.... Old 122 = hotfixed1 baseline data_raw 6,108 (NOT comparable); image = round-1 H2 data.")
    L.append('')
    L.append('### 6.2 Best by task composite (R3 new rows; val_loss only for early stopping)')
    L.append('')
    if new:
        b = new[0]
        L.append(f"- **best overall (task_composite)**: {b['trial_id']} origin={b['origin']} status={b['status']} **(comp {fmt(b['_comp'])})** buckets id/dlg/ir/code/mem = {fmt(bscore(b,'identity'),3)}/{fmt(bscore(b,'dialogue'),3)}/{fmt(bscore(b,'ir'),3)}/{fmt(bscore(b,'code'),3)}/{fmt(bscore(b,'memory'),3)}; val_loss={fmt(num(b.get('val_loss')),4)}; ckpt worker_out/{b['trial_id']}/best.pt; config configs/{b['trial_id']}.json; parents={b.get('parents','') or '-'}.")
        bi = next((r for r in new if r['origin'] == 'initial'), None)
        be = next((r for r in new if r['origin'] in ('mutate', 'crossover')), None)
        L.append(f"- best initial: **{bi['trial_id']}** comp {fmt(bi['_comp'])}; best evolved: " + (('**' + be['trial_id'] + '** comp ' + fmt(be['_comp']) + ' origin ' + be['origin'] + ' parents ' + str(be.get('parents'))) if be else '(no evolution rows - skipped due to pause/contention; see notes)') + '.')
        a0 = next((r for r in new if r['trial_id'] == 'llm_r3_g0_000'), None); a1 = next((r for r in new if r['trial_id'] == 'llm_r3_g0_001'), None)
        L.append('- pre-reg anchor g0_000 (base T0, mix 14/11/27/27.5/12.5/8): ' + (f"comp {fmt(a0['_comp'])}, rank {new.index(a0)+1} (prereg_proxy {fmt(a0.get('_prereg'))}, rank {new_pr.index(a0)+1}), buckets {fmt(bscore(a0,'identity'),3)}/{fmt(bscore(a0,'dialogue'),3)}/{fmt(bscore(a0,'ir'),3)}/{fmt(bscore(a0,'code'),3)}/{fmt(bscore(a0,'memory'),3)}, val_loss {fmt(num(a0.get('val_loss')),3)}" if a0 else 'NOT RUN') + '; sensitivity g0_001 (refiner leadmix 18/11/25/26/13/7): ' + (f"comp {fmt(a1['_comp'])}, rank {new.index(a1)+1}" if a1 else 'NOT RUN') + '.')
    L.append('')
    L.append('| rank | trial | origin | status | comp | id | dlg | ir | code | mem | val_loss | routing | T | k | mix | idS | model | steps | lr | abl_no_ref | abl_rand | abl_no_rag |')
    L.append('|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|---|---:|---:|---:|---:|---:|')
    for i, r in enumerate(new[:20], 1):
        mix = 'bal' if r.get('task_target_frac') not in ('', '{}', None) else ('incl' if r.get('task_include') not in ('', '[]', None) else 'nat')
        L.append(f"| {i} | {r['trial_id']} | {r['origin']} | {r['status']} | {fmt(r['_comp'])} | {fmt(bscore(r,'identity'),3)} | {fmt(bscore(r,'dialogue'),3)} | {fmt(bscore(r,'ir'),3)} | {fmt(bscore(r,'code'),3)} | {fmt(bscore(r,'memory'),3)} | {fmt(num(r.get('val_loss')),4)} | {r.get('refiner_routing','')} | {r.get('refiner_steps','')} | {r.get('retrieval_k','')} | {mix} | {r.get('identity_short_only','')} | {r.get('model_size','')} | {r.get('steps','')} | {r.get('lr','')} | {fmt(num(r.get('proxy_ablation_no_refiner_composite')),3)} | {fmt(num(r.get('proxy_ablation_random_routing_composite')),3)} | {fmt(num(r.get('proxy_ablation_no_rag_composite')),3)} |")
    L.append('')
    L.append('### 6.3 Pre-registered Balanced weighted formula mapped onto trial proxies (identity excluded; reporting/sensitivity, NOT trial primary selection)')
    L.append('')
    L.append('Formula: 0.30*IR(0.4*valid+0.4*intent+0.2*semantic[field proxy]) + 0.30*Code(0.4*compile+0.6*unit_pass; PH/FD not split in proxy) + 0.20*Memory(0.5*retr_answer+0.5*comp_required) + 0.20*Dialogue(proxy heuristic). Official pre-reg numbers come from official eval sets on the 4 pre-reg v5 variants, not from these proxies.')
    L.append('')
    L.append('| rank | trial | origin | prereg_proxy | task_comp | id | dlg | ir | code | mem | val_loss |')
    L.append('|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for i, r in enumerate(new_pr[:12], 1):
        L.append(f"| {i} | {r['trial_id']} | {r['origin']} | {fmt(r['_prereg'])} | {fmt(r['_comp'])} | {fmt(bscore(r,'identity'),3)} | {fmt(bscore(r,'dialogue'),3)} | {fmt(bscore(r,'ir'),3)} | {fmt(bscore(r,'code'),3)} | {fmt(bscore(r,'memory'),3)} | {fmt(num(r.get('val_loss')),4)} |")
    L.append('')
    L.append('### 6.4 Per-bucket leaders (top-3 each; rank = overall composite rank)')
    L.append('')
    for bk in ('identity', 'dialogue', 'ir', 'code', 'memory'):
        cand = [r for r in new if bscore(r, bk) is not None]
        cand.sort(key=lambda r: (-(bscore(r, bk) or 0), -(r['_comp'] or 0)))
        L.append(f"- **{bk}**: " + '; '.join(f"{i+1}. {r['trial_id']} ({fmt(bscore(r,bk),3)}, comp {fmt(r['_comp'],3)}, rank {new.index(r)+1})" for i, r in enumerate(cand[:3])))
    L.append('')
    L.append('### 6.5 Ablations and config-level comparisons')
    L.append('')
    for mode in ('no_refiner', 'random_routing', 'no_rag'):
        vals = [num(r.get(f'ablation_{mode}_delta')) for r in new]; vals = [v for v in vals if v is not None]
        if vals:
            L.append(f"- {mode}: n={len(vals)}, mean delta={fmt(st.mean(vals),4)}, median={fmt(st.median(vals),4)}, positive={sum(1 for v in vals if v>1e-9)}, zero={sum(1 for v in vals if abs(v)<=1e-9)}, negative={sum(1 for v in vals if v<-1e-9)} (delta = full - ablated; positive = ablation hurts).")
    def grp(name, fn):
        g = collections.defaultdict(list)
        for r in new:
            g[fn(r)].append(r)
        parts = []
        for k in sorted(g):
            rs = g[k]
            parts.append(f"{k}: n={len(rs)} comp={fmt(st.mean(r['_comp'] for r in rs),3)} id={fmt(st.mean(bscore(r,'identity') or 0 for r in rs),3)} dlg={fmt(st.mean(bscore(r,'dialogue') or 0 for r in rs),3)} ir={fmt(st.mean(bscore(r,'ir') or 0 for r in rs),3)} code={fmt(st.mean(bscore(r,'code') or 0 for r in rs),3)} mem={fmt(st.mean(bscore(r,'memory') or 0 for r in rs),3)}")
        L.append(f"- **{name}**: " + ' | '.join(parts))
    grp('routing', lambda r: r.get('refiner_routing', ''))
    grp('T', lambda r: r.get('refiner_steps', ''))
    grp('data policy', lambda r: 'balanced' if r.get('task_target_frac') not in ('', '{}', None) else ('task_include' if r.get('task_include') not in ('', '[]', None) else 'natural'))
    grp('identity_short_only', lambda r: r.get('identity_short_only', ''))
    grp('model', lambda r: r.get('model_size', ''))
    grp('steps', lambda r: r.get('steps', ''))
    L.append('')
    L.append('### 6.6 Evolution, old 122 rows, image')
    L.append('')
    L.append(f"- evolution: {len(evo)} rows ({dict(collections.Counter(r['origin'] for r in evo))}). " + ('Skipped in R3 due to eval-pause/contention and freeze cutoff (gen0 prioritized; lead cut rule: skip evo if late).' if not evo else 'Parents recorded in CSV; elites top-4 of new rows by task_composite; inherited task_target_frac/identity_short_only; steps space 300-600.'))
    L.append('- **Official Balanced selection (eval-agent/lead scope; trials do not choose Balanced)**: eval-agent frozen scorecard (09:09Z; results/eval/frozen_manifest.json fd499201...; scorecard 5e0dc429...) chose Balanced=hc 08c9401a; lead 09:05Z note said base (pre-reg) with hc as sensitivity -- lead final call governs, both disclosed. Trial-best llm_r3_g0_056 (proxy task_composite 0.2850, ckpt results/trials/worker_out/llm_r3_g0_056/best.pt) is reported separately, was NOT used for Balanced, and official held-out eval of llm_r3_g0_056 is UNRUN; trial-best-vs-pre-reg comparison uses the pre-reg weighted proxy in 6.3 plus official eval of pre-reg models.')
    L.append(f"- old 122 rows: 108 LLM (hotfixed1 data; see leaderboard_llm_old_r1r2.csv) + 14 image rows (baseline H2 r2 18.2107/0.6858; best trial img_t04_T0 15.1865); carried unchanged except documented path remap vs archive_r2/trials_122.csv.")
    L.append('')
    notes = [
        '### 7.1 What is established',
        '- R3 carries old 122 rows and adds new LLM rows on v5_balanced data selected by a val-derived **task-bucket composite** (identity/refusal, dialogue, IR valid+intent, code compile+unit tests, memory required tokens), not val loss; 3 per-trial inference ablations (no_refiner = LLM no_exec, random_routing, no_rag) with raw pred rows saved for independent recompute.',
        '- At the short trial budget (300-600 micro steps = 75-150 optimizer steps; batch8xgrad4) the proxy task composite discriminates configs; the **no_rag ablation is clearly harmful** (mean delta positive) -> RAG/memory retrieval matters; no_refiner/random_routing ablations show ~zero/negative mean deltas -> no evidence the hypercube refiner beats no-refiner at this budget (consistent with round 2 and v5 pre-reg finding).',
        '- Trial-best is a short-budget screening result on proxies; the pre-registered Balanced choice uses official eval sets and weighted formula on the 4 pre-reg v5 2-stage models (base/hc/hc_rand/nomem; eval-agent authoritative). Trial-best is reported separately; trial-best-vs-pre-reg must use the pre-reg weighted formula mapped onto proxies (6.3) plus official eval of any retrained config (UNRUN unless lead/llm commissions Balanced-TrialBest).',
        '- Pre-reg anchor g0_000 (base T0, stage2 mix 14/11/27/27.5/12.5/8, identity_short_only, lr8e-4, single-stage 600 micro; documented deviation from 2-stage pre-reg) and sensitivity anchor g0_001 (refiner + leadmix 18/11/25/26/13/7) are inside the 100; any gap between anchors and trial-best reflects budget/single-stage/sampling sensitivity and proxy-vs-official metric differences.',
        '### 7.2 Caveats / UNRUN',
        '- Proxies are val-derived and small-n (identity 10, dialogue 8, IR 10, code 8, memory 8; ablation subsets 4/4/4/3/3); dialogue scoring is a reference-overlap heuristic (no LLM judge); code unit tests run in-process with timeout; IR field accuracy is approximated by ops/semantic; code PH/FD split is absent in proxy (unit pass rate used combined). Composite is an equal-weight mean of 5 bucket scores (identity included) for trial selection; the pre-reg-weighted proxy (identity excluded) is reported separately.',
        '- All R3 LLM rows are short-budget (75-150 opt steps) on v5 raw pool with task_target_frac sampling (or natural/ablation variants); they are not comparable to old 122 rows (hotfixed1 data) or to pre-reg v5 final models (2-stage 2800 opt steps, bs16xga2). No held-out eval of any trial config was run (UNRUN); LPIPS/CLIP/human review UNRUN.',
        '- Per-trial ablations are inference-time approximations: no_refiner disables refiner at generation; random_routing toggles refiner routing to random (only when a refiner exists; baseline/no-refiner configs have delta 0); no_rag passes plain prompts (k=0 configs have delta 0).',
        '- ckpt_path for R3 LLM rows was populated post-run from worker_out/<tid>/best.pt (worker writes best_checkpoint; runner maps ckpt_path only when present); old LLM rows keep original blank ckpt_path (ckpts read-only in h2-hotfixed2). Provenance: configs/<tid>.json == worker_out/<tid>/config_used.json (restore_configs); raw bucket rows in worker_out/<tid>/{proxy_preds,ablation_preds,proxy_buckets}.json; old 122 snapshot archive_r2/trials_122.csv + README_round2.md; partial paused dirs archived under archive_paused_r3_*; worker copy built from canonical train_trial.py (llm_train untouched); data/tokenizer/index hashes in data_version.json; old LLM ckpts remain read-only in h2-hotfixed2 (paths kept), image ckpts copied to results/trials/ckpts.',
        '- No fabricated rows: every R3 row comes from a real worker process; early_stopped rows stopped by worker early_stop=2 on val loss (val loss only early-stops; selection is composite). OOM=0; pause/resume cycles documented (eval P1 GPU priority at 08:31-08:37; archive_paused_r3_* contain only partial killed runs, not canonical rows).',
    ]
    res = '\n'.join(L) + '\n'
    nt = '\n'.join(notes) + '\n'
    p = OUT / 'README.md'
    s = open(p, encoding='utf-8').read()
    if '<!-- R3_RESULTS -->' in s:
        s = s.replace('<!-- R3_RESULTS -->', res)
    else:
        a = s.index('## 6. Results'); b = s.index('## 7. Honest notes')
        s = s[:a] + '## 6. Results\n\n' + res + '\n' + s[b:]
    if '<!-- R3_NOTES -->' in s:
        s = s.replace('<!-- R3_NOTES -->', nt)
    else:
        a = s.index('## 7. Honest notes')
        s = s[:a] + '## 7. Honest notes / UNRUN\n\n' + nt
    open(p, 'w', encoding='utf-8').write(s)
    print('[make_r3_readme] wrote README.md', len(s), 'rows', len(rows), 'new', len(new), 'evo', len(evo))


if __name__ == '__main__':
    main()
