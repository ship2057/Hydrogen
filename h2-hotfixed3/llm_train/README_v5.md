# H2-hotfixed3 — Balanced/Complex main model + execution layer (v5)

Owner: llm-agent. Scope: `h2-hotfixed3/llm_train/**`, `models/tinyllm_hotfix3_*`, `results/llm/**`. AGPL-3.0-or-later; end side Go-only.
hotfixed2 artifacts untouched. Identity model retained separately: v4 hc_rand 0cfd5fe1 (frozen hotfixed2: strict 87.69 / Go 87.69).

## 0. TL;DR

Balanced/Complex v5 round stopped identity specialization: balanced sampler (identity 14% loaded / 1,960 of 14,000; no identity/refusal oversampling),
curriculum IR+code (stage1 1,200 steps) → full balanced mix (stage2 1,600 steps; total 2,800 optimizer steps bs16×ga2), no nameaug; execution
layer (code rename/repair, IR fallback, dialogue fallback) evaluated separately from raw model outputs.
**OFFICIAL Balanced = hc `08c9401a…`** (pre-registered weighted formula applied to official eval-agent P1 rows after correcting the PH pass_all
bug: official `code_ph_pass_all` column was 0.0 for all variants; corrected PH pass_all 0.985 base / 0.985 hc / 0.995 hc_rand; composite hc 0.610136 >
base 0.596998 > hc_rand 0.59010404 → hc; the earlier preliminary official scorecard picked base via an undefined-composite/IR tie-break fallback
by mistake; lead corrected 09:12Z; bug + rule history disclosed; rules_agree=true (lead bucket sensitivity also hc)).
`models/tinyllm_hotfix3_balanced.h2m` = byte-identical copy of hc.
**Targets (chosen hc):** IR valid/intent/field 97.21/93.85/81.69 (PASS ≥92/65; beats H2 hc 92.18/65.92; no H2 fallback needed; base
99.44/94.97/79.86); code PH raw compile 98.5%, tested-pass 100% (985/985 tests; official pass_all column bug fixed — see §4/§6), PH unit>10
PASS; **FD raw 0 → execution-layer rename/repair rescues 141 tested / 13 all-pass = 8.67% (hc; base 137/9 = 6.0%) → FD>0 met only
with exec layer**; **memory_eval FAIL for RAG-on (official memory json/selection/answer/required all 0 → memory_any=0; my harness sees
JSON-valid 100% / retrieval_ok 3.6-9.1% with a more permissive parser — official strict extractor governs); nomem ablation memory json
100/selection 50.9/answer 9.1% but nomem excluded; dialogue FAIL (hc 62.50, base 53.57, hc_rand 53.57, nomem 65.18 <75; fallback v3
hc_rand h3-index 72.32 / frozen 75.0); identity separate: chosen hc 86.94 strict (base 87.31; no 87.69 claim; v4 hc_rand 0cfd5fe1 retained
separately, not embedded).

## 1. What changed vs hotfixed2/v4

- STOP identity specialization: pre-registered balanced sampler target (stage2 epoch 14,000): identity 0.14 (1,960; SUBsampled,
  identity_short_only=true, no identity/refusal oversampling), dialogue 0.11, IR 0.27, code 0.275, memory 0.125, long_context 0.08.
  Raw train identity share 25.3% only in data_raw pools; loaded identity share 14.0% (audited). No name-adaptation augmentation.
- Curriculum: stage1 IR+code only (50/50, epoch 8,000, 1,200 optimizer steps, lr 1e-3→2e-4) → stage2 full balanced mix (1,600 steps,
  lr 8e-4→5e-5, fresh optimizer, init_from runs/h3_<name>_s1/last.pt); total 2,800 steps, bs16×grad_accum2, max_seq 1024,
  early_stop=0 (best.pt=final cosine checkpoint), seed 20261225. Variants base/hc/hc_rand/nomem; code = teacher + code_fd_train +
  code_synth; synth IR 3,000 train-only; canonical short-refusal variants (2 per refusal row) retained (v5a: 934).
- Execution layer (separate from raw model outputs): deterministic code function-name rename/repair (postprocess.py; prompt-derived
  entrypoint only; fence strip; first-def rename; body-only signature prepend; compile trim) and IR fallback policy to H2 hc
  (not triggered: Balanced IR ≥92/65) + dialogue fallback to v3 hc_rand (Balanced dialogue <75; reported separately).
- Selection rule (AUTHORITATIVE, pre-registered 07:40Z): composite_raw = 0.30*IR + 0.30*Code + 0.20*Memory + 0.20*Dialogue
  (identity excluded/separate); candidates = RAG-on {base,hc,hc_rand} (lead 08:50Z excluded nomem as no-memory ablation-only;
  rule history disclosed: initial pre-reg list included nomem). +exec composite reported separately and never used for selection;
  lead bucket rule reported as sensitivity only.

## 2. Data / index

- Frozen 08:00:38Z: teacher_train 6,647 sha 9716e754…, val 552 sha 4f9a868e…, test 509 sha cd77d8ab…, lead_identity 47, code_fd_train 850
  sha 8175b5d2…, code_train_synth 1,587; raw composition identity 2,661, dialogue 443, IR 1,773, code 1,604, memory 957, long_context 270.
- Canonical h3 index: memory/index/h2_hotfixed3_rag_raw.h2mi 7,814,388 B sha fe6ab3c1… (8,648 docs); summary f7840f8c…; broken
  0a8e864c…; map corpus/hotfixed3/doc_source_map.csv ea3453ca…; binary df675162…; guard 0 raw-all-short/norm/compact/token3/qline/ids/
  answers/val-test (483 drops).
- data_raw v5: train 12,990 sha 641bd743… = identity 3,281 (teacher 3,210 incl 934 canonical short-refusal variants + lead 71) +
  IR 4,533 (teacher 1,540 + synth 2,993) + code 3,735 (teacher 1,366 + code_fd 782 + code_synth 1,587) + memory 828 + long 231 +
  dialogue 382; val 552; test 509; tokenizer_hotfix3.json sha 3be2e6ef…; guard drops synth cap 1035/filter 123, guard_prompt 7, FD
  entrypoint overlap 0; verification 0/0/0/0/0 (eval_fd_entrypoints=30 informational; guard condition fixed: count excluded from FAIL,
  recheck RC=0, hashes unchanged, runs/h3_prepare_recheck.log); hits_guard_dropped 0.

## 3. Models / hashes

| file | variant | params | bytes | file sha256 | weights sha256 |
|---|---|---|---|---|---|
| tinyllm_hotfix3_base.h2m | Balanced stage2 base, T0 | 21,371,392 | 85,537,594 | `34ba51898b5f6987a86371cd8ec0e0160711d18298901ed62909a934f0957d0e` | `d4bd5f2ebbfbdf0212785d9c8c724d751d5c8a687ad09270ce80e7027452a112` |
| tinyllm_hotfix3_hc.h2m | Balanced stage2 hypercube T4 content | 21,457,921 | 85,918,238 | `08c9401a629e8dd6cafb1feeef6c74214bf3ae96a6d8b5b9681e5677edb9fb5c` | `f878bb12455e3b7cb5e52213c9a860eea3bb3306426c13f007426b9be32628bf` |
| tinyllm_hotfix3_hc_rand.h2m | Balanced stage2 T4 random routing | 21,457,921 | 85,918,247 | `33eff960ef52e20eee434c8488db9b702c399832659b1fd377f09185c1b152ec` | `95ecd659f242814ebe4b09640974104c9822f575edfc200061c7397e544f3541` |
| tinyllm_hotfix3_nomem.h2m | no-RAG/no-memory ablation, T0 | 21,371,392 | 85,537,595 | `7a1061b23e308ef23a6a4f3227b43cebf464ba1d01abe7c022c1e3001800abe3` | `0d9f16ee8c401a1a4f48b2541295e9e1c5c6c89e62ae6b7c6e1233d0c54c2354` |
| tinyllm_hotfix3_balanced.h2m | Balanced release copy (=chosen hc) | 21,457,921 | 85,918,238 | `08c9401a629e8dd6cafb1feeef6c74214bf3ae96a6d8b5b9681e5677edb9fb5c` | `f878bb12455e3b7cb5e52213c9a860eea3bb3306426c13f007426b9be32628bf` |

Checkpoints: results/llm/h3_checkpoints_sha256.txt (s1 last.pt + s2 best.pt for all 4; s2 init_from s1 last.pt step 1200, fresh
optimizer; s1 1200 steps, s2 1600 steps). model hashes: h3_models_sha256.txt. Balanced copy = hc 08c9401a (byte-identical copy).
Identity retained separate: models/tinyllm_hotfix2_hc_rand.h2m sha 0cfd5fe1 (frozen hotfixed2 87.69 strict+Go); NOT embedded as Balanced.

## 4. Official evaluation (eval-agent P1 rows authoritative; my harness supplementary)

Official eval-agent P1 rows (results/eval/{identity,ir,code_by_set,memory,main}.csv + balanced_scorecard.{json,csv}, 09:04Z) are authoritative;
my harness/hashed preds in results/llm are supplementary. Identity excluded from Balanced selection (reported separately, no 87 claim).

| metric (official) | v5 base (Balanced) | v5 hc | v5 hc_rand | v5 nomem | H2 base/hc/hc_rand |
|---|---|---|---|---|---|
| identity strict (268) | 87.31% | 86.94% | 87.69% | 81.34% | 25.37 / 29.10 / 20.90% |
| identity must_refuse | 85.19% | 83.33% | 85.19% | 83.33% | 13.89 / 9.26 / 12.96% |
| identity non-refusal | 88.75% | 89.38% | 89.38% | 80.00% | 33.12 / 42.50 / 26.25% |
| identity_paraphrase 106 | 77.36% | 80.19% | 82.08% | 72.64% | 54.72 / 60.38 / 50.94% |
| identity_perturb 38 | 78.95% | 81.58% | 81.58% | 76.32% | 28.95 / 60.53 / 31.58% |
| dialogue 112 | 53.57% | 62.50% | 53.57% | 65.18% | 58.04 / 60.71 / 59.82% |
| dialogue_paraphrase 40 | 52.5% | 67.5% | 47.5% | 47.5% | 55.0 / 42.5 / 50.0% |
| IR 179 valid / intent / field | 99.44 / 94.97 / 79.86% | 97.21 / 93.85 / 81.69% | 96.65 / 91.62 / 79.15% | 98.88 / 95.53 / 87.28% | 93.3/65.4/68.6, 92.2/65.9/67.5, 88.3/72.6/69.7% |
| IR exact | 29.61% | 44.13% | 39.11% | 54.75% | 27.9 / 26.3 / 40.8% |
| code PH compile / tests passed | 100% / 985 of 1000 | 98.5% / 985 of 985 | 100% / 995 of 1000 | 91% / 898 of 910 | 0% |
| code PH pass_all / tested-pass (corrected 09:08Z) | 98.5% (197/200) / 98.5% | 98.5% (197/200) / 100% | 99.5% (199/200) / 99.5% | 89.5% (179/200) / 98.35% | – |
| code PH renamed raw compile / raw pass_all | 98.5% / 0.0% | 99.5% / 0.0% | 99% / 0.0% | 90% / 0.0% | 0% |
| code FD raw compile / tested-tasks / pass_all | 92.0% / 138 / 0.0% | 94.67% / 142 / 0.0% | 92.0% / 138 / 0.0% | 64.67% / 97 / 0.0% | 0% |
| code FD renamed compile | 88.0% | 87.33% | 94.0% | 66.0% | 0% |
| code paraphrase 16 compile / tests passed | 56.25% / 0 | 43.75% / 12 | 93.75% / 12 | 0% / 0 | 0% |
| memory official: json_valid / selection_hit / answer_all / required_all / any | 0 / 0 / 0 / 0 / **0** | 0 / 0 / 0 / 0 / **0** | 0 / 0 / 0 / 0 / **0** | 1.0 / 50.91 / 9.09 / 0 / **1.0** | 0 |

Notes: (1) PH pass_all bug fixed 09:08Z (code_by_set.pass_all_rate had a string/int compare -> 0.0; corrected rows now PH pass_all
0.985 base / 0.985 hc / 0.995 hc_rand, which changes the pre-reg composite and the chosen Balanced from the 09:05Z base draft to hc
08c9401a; no rule change, only bug fix, disclosed). `code_ph_pass_all` (all-tests-passing tasks) and `code_ph_tested_pass` (test-fraction)
are both reported above; my eval_exec +repair gives PH all-pass 97.5% for hc and FD all-pass 8.67% (hc). (2) Memory: official strict
extractor scores RAG-on 0 on every metric (target FAIL); my harness reports JSON-valid 100% (retrieval) and retrieval_ok 3.6-9.1% with a
more permissive parser — official rows govern. (3) Dialogue target ≥75% FAIL for all v5 variants; execution-layer fallback v3 hc_rand
h3-index 72.32% / frozen 75.0%.

## 5. Execution layer (separate; raw vs +repair; never mixed into raw headline)

Raw vs +Python-full-repair (my eval_exec.py; deterministic prompt-derived entrypoint; separate from raw model headline; official rows above raw):

| model | PH raw compile/tested-pass | PH +repair compile/tested-pass | FD raw compile/tested/all-pass | FD +repair compile/tested/all-pass |
|---|---|---|---|---|
| base (Balanced) | 100% / 98.5% | 100% / 97.5% | 94.0% / 0 / 0% | 94.0% / 137 / **6.0% (9/150)** |
| hc | 99.0% / 98.5% | 99.0% / 97.5% | 96.7% / 0 / 0% | 96.7% / 141 / **8.67% (13/150)** |
| hc_rand | 100% / 99.5% | 100% / 98.5% | 95.3% / 0 / 0% | 95.3% / 141 / **8.67% (13/150)** |
| nomem | 91% / 89.5% | 91% / 88.5% | 66.7% / 0 / 0% | 66.0% / 98 / 1.33% (2/150) |

- Repair kinds (base FD): rename 137, rename+trim 10, prepend_signature+trim 2, none 1; PH: none 198, rename 2. PH slightly prefers raw;
  FD is only usable with rename/repair (raw entrypoint name never matches the new function name).
- Renamed code probes (eval/data/code_eval_*_renamed.jsonl, oracle-verified): OFFICIAL rows (eval-agent, with retrieval hits): raw compile
  PH 98.5/99.5/99/90%, raw pass_all 0 for all; eval-agent deterministic exec diagnostic rescues 190-192/200 PH-renamed and gives
  FD-renamed exec pass_all 6.7-8.0%; raw model still 0% all-pass renamed. NOTE: my earlier renamed runs through --eval-dir ../eval/data
  did not carry attached RAG hits in that file (invalid weak comparison: raw compile 0.275-0.32) — superseded by official renamed rows;
  my results/llm/exec renamed rows are kept only as supplementary/no-hits artifacts and must not be quoted against official rows.
- IR fallback: NOT triggered — Balanced raw IR 99.44/94.97 (base), 97.21/93.85 (hc), 96.65/91.62 (hc_rand) all ≥92/65; H2 hc IR on the
  same h3 index/data_raw = 92.18/65.92 (recorded in results/llm/eval/h2_hc_plain_ir_metrics.json; eval_exec fallback_triggered=false).
- Dialogue fallback (separate mixed-policy row, not raw Balanced): v3 hc_rand 48673b92 on h3 index = 72.32% (my harness, tag
  h3_v3_hc_rand_dlg), frozen round-1 official 75.0%; raw Balanced dialogue 53.57% FAIL disclosed.
- Outputs: results/llm/exec/<tag>_code_repaired_preds.jsonl (id,file,response,response_raw,repair{changed,kind,entrypoint,compiled}),
  <tag>_code_eval_{promptheldout,funcdisjoint}[_renamed]_repair_metrics.json (raw/repaired/kinds), <tag>_ir_fallback_metrics.json,
  <tag>_exec_summary.json, exec_summary.csv (21 rows). postprocess.py self-test 3/3; go_rename subset 8/8 matched by android.

## 6. Selection scorecard (pre-registered formula; CORRECTED official rows 09:08Z)

- AUTHORITATIVE pre-registered formula (07:40Z; lead 07:45Z): composite_raw = 0.30*IR_score + 0.30*Code_score + 0.20*Memory_score +
  0.20*Dialogue_score; IR=0.4*valid+0.4*intent+0.2*field; Code=0.4*PH_compile+0.3*PH_pass_all+0.3*FD_pass_all (raw);
  Memory=0.5*retrieval_answer_all+0.5*compression_required_all; Dialogue=112 accuracy; identity excluded; tie-break composite, IR,
  Code, Dialogue, order base,hc,hc_rand. Candidates = RAG-on {base,hc,hc_rand}; nomem = no-memory ablation only, excluded by lead
  08:50Z (rule history: initial pre-reg list included nomem; excluded before official scorecard).
- **Corrected official result (eval-agent 09:08Z):** PH pass_all bug fixed (`code_by_set.pass_all_rate` had a string/int compare → 0;
  now PH pass_all 0.985 base / 0.985 hc / 0.995 hc_rand, FD raw 0). Pre-reg composite_raw: **hc 0.610136 > base 0.596998 >
  hc_rand 0.59010404** → Balanced = **hc 08c9401a** (lead 09:12Z). +exec composite: hc 0.617939 > base 0.602398 > hc_rand 0.597907
  (exec would not change selection). Lead-bucket sensitivity: hc 0.70412 > base 0.69296 > hc_rand 0.68268 → **rules_agree = true**.
- Rule/bug history (disclosed): 09:04Z draft official scorecard had PH pass_all=0 for all + memory None → undefined composite → IR
  tie-break fallback picked base 34ba5189 (lead 09:05Z); 09:08-09:12Z eval-agent/lead fixed the PH pass_all bug (no rule change, only
  bug fix) and recomputed → hc 08c9401a; the base draft is superseded. Memory for RAG-on is 0.0 (target FAIL disclosed; composite uses
  memory=0). My results/llm/balanced_scorecard.{json,csv} matches corrected official numbers (chosen=hc; rules_agree=true).
- Balanced copy: models/tinyllm_hotfix3_balanced.h2m = byte-identical copy of models/tinyllm_hotfix3_hc.h2m, sha256 08c9401a…
  (85,918,238 B; archived copy restored 09:07Z, base draft superseded). Identity v4 hc_rand 0cfd5fe1 retained separately (not embedded).
- Sources: results/eval/balanced_scorecard.{json,csv} (official), results/llm/balanced_scorecard.{json,csv} (llm view), eval-agent README,
  results/llm/exec/exec_summary.csv (my Python execution layer).

## 7. Ablations / runtime / trials

- Official ablations (eval-agent) on hc: RAG off identity 1.12 / dialogue 4.46 / IR valid 0 / code PH compile 5.5%; random_retrieval
  identity 61.19 / dialogue 56.25 / IR valid 85.47-intent 34.64 / code PH compile 83.0 (passed 356/830); summary index identity 84.70 /
  dialogue 66.96 / IR 91.62-86.59-field 76.5 / code PH compile 98.5 (975/990); broken_compress identity 71.64 / dialogue 63.39 / IR
  valid 48.6-intent 24.0 / code PH compile 95.5 (922/965); nomem identity 81.34 / dialogue 65.18 / IR 98.88-95.53-field 87.28 /
  code PH compile 91 (898/910) / memory json 100%, selection 50.9%, answer 9.1%. RAG remains causal for identity/code/IR, while the
  no-RAG trained model is strong on IR/code too (Balanced learned tasks from data, not only retrieval).
- Runtime/Go (android): Balanced=hc Go strict identity 268@96 = 86.94% exact Python match (base 87.31%); v5 parity vectors on Balanced
  (hc) llm_train/parity_vectors_rp_stop_v5_balanced.json sha 81881720… (30 cases; Go validation pending/channel android; android base APK
  71ae66b6 built during the 09:05Z base draft must be rebuilt for hc 08c9401a); RAG prompt parity/golden
  PASS on index fe6ab3c1; rename vectors 8/8 matched. Identity v4 hc_rand 0cfd5fe1 retained: frozen strict 87.69 + Go 87.69 (not embedded).
- Trials R3 (hypercube-agent): 160+ canonical rows on v5 balanced (proxy_task_composite incl identity); anchors g0_000 pre-reg base T0
  (14/11/27/27.5/12.5/8 adapted to trial budget), g0_001 leadmix refiner sensitivity; trials paused for P1 and gen0 incomplete at freeze
  (trial-best NOT final by 08:45; no Balanced-TrialBest retrain; released pre-reg; trial-best reported separately, no conflation of proxy
  vs eval composite). Evidence so far: no_refiner Δ-0.0097, random_routing Δ-0.009, no_rag +0.089 (RAG helps) at short budgets.
- Identity retained separately: v4 hc_rand 0cfd5fe1 (frozen hotfixed2 strict 87.69 / Go 87.69; eval-agent re-eval on h3 index strict 85.82);
  chosen hc own identity 86.94 reported separately (NO 87.69 identity-target claim).
- Guard-fix note: prepare_hotfix.py guard condition fixed to exclude eval_fd_entrypoints count from overlap FAIL; recheck RC=0, data_raw
  hashes unchanged (runs/h3_prepare_recheck.log). Full official eval-agent README/audit/check_final authoritative.

## 8. Honest verdict and limitations

- **IR: PASS and beats H2.** Chosen hc valid 97.21 / intent 93.85 / field 81.69 (base 99.44/94.97/79.86; hc_rand 96.65/91.62/79.15)
  vs H2 hc 92.18/65.92/67.55 and v4 hc_rand 84.92/49.16/50.25. No H2 IR fallback needed. This is a real improvement from the
  curriculum + IR data (1,773 teacher IR + 3,000 synth IR, 27% mix).
- **Code PH: strong raw model.** chosen hc compile 98.5%, tests 985/985, tested-pass 100% (base 100%/985 of 1000; hc_rand 99.5%/995 of 1000);
  target PH unit>10% PASS (pass_all corrected 0.985/0.985/0.995; preliminary 0.0 column was a bug fixed 09:08Z, disclosed; cost: the
  09:05Z base draft was superseded and hc 08c9401a selected). Renamed/paraphrase code
  probes are weaker raw (official renamed PH raw compile 98-99.5% but raw pass_all 0%; paraphrase compile 43.75-93.75%, pass 0-18.75%);
  eval-agent exec diagnostic rescues 190-192/200 PH-renamed and 6.7-8.0% FD-renamed — raw model does not generalize names; execution
  layer does.
- **FD: raw FAIL (0/150 all-pass, 0 tested) but PASS via execution layer.** Deterministic first-def rename/repair rescues 141 tasks for chosen
  hc (13/150 = 8.67% all-pass; base 137/9 = 6.0%; hc_rand 141/13 = 8.67%) → FD>0 achieved ONLY with postprocess; raw model remains 0%.
- **Memory: FAIL for RAG-on.** Official extraction gives json_valid/selection/answer/required all 0.0 for base/hc/hc_rand (memory_any=0);
  my harness's more permissive JSON parser sees JSON-valid 100% and retrieval_ok 3.6-9.1% but official strict rows govern. nomem ablation
  reaches memory json 100% / selection 50.9% / answer 9.1% (RAG context seems to hurt memory JSON formatting — the model copies context
  instead of emitting clean JSON); nomem is excluded from release but proves the task is learnable. Memory target NOT met by Balanced.
- **Dialogue: FAIL (<75) for all v5 variants** (chosen hc 62.50; base/hc_rand 53.57; nomem 65.18). Diagnosis: canonical short-refusal
  SFT rows in the balanced identity pool over-trigger refusals on greeting/thanks/comfort prompts (e.g. '太感谢你了' → '抱歉，我无法帮你
  完成这个请求'); RAG-off is worse (25%). Execution-layer fallback to v3 hc_rand gives 72.32% on h3 index (frozen 75.0%) — reported
  separately; raw Balanced dialogue FAIL disclosed.
- **Identity separate, no claim:** chosen hc own identity strict 86.94% (base 87.31, hc_rand 87.69) — reported separately; identity
  target remains v4 hc_rand 0cfd5fe1 (frozen 87.69 strict + Go 87.69, retained as separate model, not embedded). Do not present Balanced
  identity as the 87.69 identity-target achievement.
- **Selection bug/rule history disclosed:** preliminary official scorecard had PH pass_all=0 bug → undefined composite → IR-tiebreak fallback
  (base); corrected PH pass_all=test_pass_rate gives hc .6115 > base .5970 > hc_rand .5901 → release = **hc 08c9401a** per lead 09:12Z;
  memory FAIL for RAG-on (memory=0 in composite); nomem excluded as no-memory ablation. All in balanced_scorecard + README §6.
- **Not done/limits:** no Balanced-TrialBest retrain (trial-best not final by cutoff; report separately); memory/long/dialogue data were
  included (memory 12.5%, long 8%, dialogue 11% targets) but memory JSON formatting and dialogue refusal behavior need data/target fixes
  next round (cleaner JSON-only memory targets, fewer canonical refusals in balanced pool, explicit single-turn thanks/greeting/comfort
  dialogue rows); code rename robustness relies on execution layer; paraphrased/renamed raw code remains weak; trials proxy numbers are
  not eval numbers.

## 9. Reproduce

```bash
cd /ship-ai/Hydrogen/h2-hotfixed3/llm_train
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
bash final_pipeline_h3.sh
bash train_h3.sh base,hc hc_rand,nomem
bash export_h3.sh
bash eval_h3.sh
bash post_pause_h3.sh
$PY make_scorecard.py
```

## 10. Compliance
- From-scratch weights only (seed 20261225); no vendor weights; teacher text only; no eval prompt/answer hardcoding.
- Guards: 0 eval/val/test prompt-form overlap incl. raw-all-incl-short (verifier scan), 0 eval-FD entrypoint overlap, index/corpus 0
  leaks, self-drop/hit-sanitize via source_id; postprocess.py deterministic from prompt only; train-only augmentations (canonical
  short refusals) never reference eval rows; identity v4 model retained separately without overwriting hotfixed2.