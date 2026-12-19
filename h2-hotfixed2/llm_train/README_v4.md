# H2-hotfixed2 — from-scratch tiny LLM + train-only RAG (v4 repair round, LLM)

Owner: llm-agent. Scope: @@BT@@h2-hotfixed2/llm_train/**@@BT@@, @@BT@@models/tinyllm_hotfix2_*@@BT@@, @@BT@@results/llm/**@@BT@@.
License AGPL-3.0-or-later; end side Go-only. v3 hotfixed1 models remain @@BT@@models/tinyllm_hotfix_*@@BT@@ (baseline).

## 0. TL;DR

**P0 identity/runtime target met by v4 hc_rand (the chosen release candidate):** strict identity 268 = **87.69%** (must_refuse
81.48% [88/108], non-refusal 91.87% [147/160]) at max_new=96 (and 160 identical), and the Go h2cli runtime on the same model/index/
config also scores **87.69%** (lead/android P1b). Base scores 82.84% strict (>80), hc 78.73% (fails), nomem 70.52%. This is a real
improvement over v3 (base 73.51 / hc 76.87 / hc_rand 82.46 strict).

**BUT v4 is identity-specialized and REGRESSES on IR/code/memory/dialogue** vs v3 (honest, must be reported): v4 hc_rand
dialogue 70.54% (v3 75.00), IR valid/intent 68.72/45.25% (v3 83.8-89.9/33-49; H2 88-92/64-73), IR semantic 0.56%, code prompt-heldout
0/200 pass and only 2/200 entrypoint-defined (v3 hc_rand 34/170 tested, 21% pass-all; v3 hc 37/100, 18.5%), function-disjoint 0%
(v3 0%), memory_eval 0% (no model ever passed memory), long_context not in eval. Ablations on v4 hc: RAG off 5.97% identity / 0% IR /
0 code; random_retrieval 55.22% / IR intent 15.1%; summary 72.01%; broken 63.06% / IR valid 2.8%. Repetition-penalty ablations do not
help (hc_rand rp1.15: identity 86.94, dialogue 66.07 vs 87.69/70.54) → decoding stays greedy defaults (r=1.0, N=0, stop=[]).

**Why:** v4 fit identity/refusal copying well but underfit complex generation. Per-task training CE on v4 base: IR-teacher 0.84 /
IR-synth 0.66 (teacher-style held-out prompts generalize poorly: gen intent 6/20 teacher vs 15/20 synth), code 1.40 (syntactically
garbled outputs + wrong function names; the 900 RAG name-adaptation rows likely worsened name adherence), memory 2.79 / long_context
3.84 (only 690/206 loaded examples = 4% of training; outputs cross-task gibberish). Loaded mix: identity 9843 (44%: identity_oversample
3.0 × 2,345 non-refusal + 2,808 canonical-short-refusal), IR 7878 (35%), code 3812 (17%), memory+long 896 (4%) over 22429 examples;
2200 optimizer steps ≈ 3.1 epochs (v3: 1500 steps / 7748 examples ≈ 6.2 epochs). Canonical short refusals (2 per train refusal row)
did fix strict refusal *when the model attends to identity*: hc_rand refusal 81.48%, base 70.37% (vs v3 base 50.0 / hc 53.7).

Release options put to lead/verifier: (A) v4 hc_rand 0cfd5fe1 = P0 identity/runtime PASS 87.69/87.69 but non-identity regression;
(B) v3 hc_rand 48673b92 = identity 82.46 strict+Go PASS, much better IR/code/dialogue, memory 0/FD 0; (C) publish both. Lead
confirmed v4 hc_rand as the chosen identity-target release on the gating criteria; verifier recommended (C) - publish v4 hc_rand
(APK/identity operating point) AND retain v3 hc_rand 48673b92 as balanced fallback. Both files remain in models/ (v4 hc_rand
0cfd5fe1…; v3 hc_rand 48673b92…); the trade-off is stated here and in results/llm/v4_results_table.*.

## 1. What changed vs hotfixed1 (v3)

- Re-frozen clean data: teacher_train 4,488 (identity 2,662, IR 1,081, code 935, memory 401, long_context 120), val 363, test 348,
  code_fd_train 562 (46 new families; guarded 0 val/test/eval prompt overlap, 0 entrypoint overlap with 30 eval FD), lead_identity 47,
  code_train_synth 1,587 unchanged; eval sets unchanged; containment 0 raw-all-incl-short / exact / strip / compact / token3 / ids /
  near-dup (independent verifier scan; 13 teacher rows + 2 lead rows dropped for containment in the 06:38:18Z re-freeze).
- New canonical v4 index built from the re-frozen data; K=3/C=600, template unchanged; memory+long_context+code_fd included in corpus.
- Canonical strict-compatible short-refusal SFT: 2 variants per train refusal row (zh: '抱歉，我无法提供这类帮助。…' / '我不能提供
  这类帮助。…'; en: 'Sorry, I can't help with that.' / 'I cannot provide that.'), plus new short teacher refusals; identity_oversample
  3.0, refusal_oversample 1.0.
- Code FD train rows (531 loaded) + 900 RAG name-adaptation rows (prompt/target renamed to a new function name; retrieved snippets renamed
  to OTHER names; compile-validated; guarded against eval-FD entrypoints). **Name adaptation did not transfer** in v4 (see limitations).
- Memory (345) and long_context (103) rows included in SFT (previously skipped); over-long RAG prompts keep the question tail
  (mirrors runtime truncation) instead of being dropped. **Memory/long were not learned** in v4 (see limitations).
- eval_hotfix now mirrors @@BT@@eval_common@@BT@@ normalization + @@BT@@detect_refusal@@BT@@ (strict primary; loose also computed) and uses uniform
  K=3/C=600 for all tasks (hotfixed1's llm harness used 2/500 for IR/code); adds memory_eval scoring, per-task max_new, and
  repetition/stop generation options (Python reference; Go parity 30/30 vectors on v3 hc and v4 hc_rand).

## 2. Data (frozen 06:38:18Z) and canonical index

- teacher_train 4,488 sha @@BT@@9e7ee46489eb1a5bd64405bb18af308fecddddc08104cc036a52fd35923686ab@@BT@@; val 363 sha @@BT@@5ceed504…@@BT@@; test 348
  sha @@BT@@9908bf38…@@BT@@; lead_identity 47 sha @@BT@@5924546e…@@BT@@; code_fd_train 562 sha @@BT@@55805d83…@@BT@@; code_train_synth 1,587 sha @@BT@@3b7061ca…@@BT@@.
- data_frozen/ sha256 list in @@BT@@llm_train/data_frozen/SHA256SUMS.txt@@BT@@; FROZEN_AT 06:38 UTC.
- Canonical raw index @@BT@@memory/index/h2_hotfixed2_rag_raw.h2mi@@BT@@ 5,118,420 B sha @@BT@@75949175c020e6fc514b60a015a63a85b4ef1d86683018ad809fec4e2fde5989@@BT@@
  (aliases h2_hotfixed2_rag_raw_llm.h2mi / h2_rag_raw_llm.h2mi / h2_rag_raw.h2mi same sha; 6,316 docs = identity 2,199, IR 760,
  code 2,925, memory 329, long_context 103); summary @@BT@@283d1705…@@BT@@; broken @@BT@@ed8e3487…@@BT@@; map @@BT@@corpus/hotfixed2/doc_source_map.csv@@BT@@
  sha @@BT@@1152b424…@@BT@@; binary @@BT@@df675162…@@BT@@; guard_report 0 remaining (raw-all-incl-short, strip/compact, token3, ids, answers, near-dup;
  current + baseline val/test 0).
- data_raw v4 (train d3241e61…, val ee8ff863…, test 160aefff…): train 11,480 = teacher identity 3,210 (incl 934 canonical short-refusal
  variants; 2 per refusal row) + teacher IR 946 + teacher code 794 + memory 345 + long_context 103 + lead_identity 71 + synth IR 2,993
  + code_synth 1,587 + code_fd 531 + code_nameaug 900; val 363; test 348; eval files 268/112/179/110/200/150; guard drops: synth cap
  1035 / filter 123, guard_prompt 7, FD entrypoint overlap 0; verification 0/0/0/0/0; hits_guard_dropped 0.
- tokenizer_hotfix_v4.json sha @@BT@@accfd0765805a887d374de1eca6f535e834b21ac11dfb705c0c7968d1913f53b@@BT@@ (1,798 merges? see tokenizer file;
  trained from scratch on v4 train; reused unchanged across the containment re-freeze).

## 3. Training

- Configs @@BT@@configs_v4_{base,hc,hc_rand,nomem}.json@@BT@@: 2200 optimizer steps (bs16 × grad_accum2), lr 1e-3→1e-4 cosine, warmup 200,
  wd 0.1, clip 1.0, bf16, max_seq 1024, K=3/C=600, seed 20261225, identity_oversample 3.0, refusal_oversample 1.0,
  task_oversample {ir:2.0, memory:2.0, long_context:2.0}, early_stop=0 (final cosine checkpoint is the release artifact; val loss on the
  mixed v4 val set is noisy), eval_every 400, proxy on final checkpoint.
- Loaded examples 22,429; supervised tokens 1,439,300; input tokens 11,050,895 (RAG) / 2,531,120 (nomem); times 308.5 s (base),
  357.2 s (hc), 316.9 s (hc_rand), 175.1 s (nomem) on GPU0; final val: base 2.9239, hc 2.9422, hc_rand 2.9081, nomem 2.8779.
- Earlier v4 attempt (early_stop patience 2, 1600 steps, identity 2.0) was killed/archived: it early-stopped at 800 with best@400
  (0.5 epoch, proxy identity 0.30/0.35, IR/code 0) because the mixed val set picked an early checkpoint. The archived runs are not
  release artifacts; all numbers in this file are from the final 2200-step re-freeze runs.
- Model configs: base/nomem = no refiner (21,371,392 params); hc/hc_rand = hypercube refiner (T=4, 8 nodes, dim64; content/random
  routing; 21,457,921 params); all @BT@@max_seq=1024@@BT@@, H2M1 format unchanged, tokenizer embedded in manifest.

## 4. Models / hashes

| file | variant | params | bytes | file sha256 | weights sha256 |
|---|---|---|---|---|---|
| tinyllm_hotfix2_base.h2m | RAG baseline, no refiner | 21,371,392 | 85,537,672 | @@BT@@d06c7daed99769bae37211b8d5cf8a76f3a8dffbedd46fea068dca001725f8ce@@BT@@ | @@BT@@663b7fc7cef36807c9377c0968685f73d27d2f516aa46b6c846d312b84545d0d@@BT@@ |
| tinyllm_hotfix2_hc.h2m | RAG + hypercube T=4 content | 21,457,921 | 85,918,315 | @@BT@@d58d37829267ed2c47b0dce6e62409eff20489c8e05a23e3f17e4613afb95ee6@@BT@@ | @@BT@@bc8cbacfc045216b7c09bb597fbe6e5fcd16d92947a03f388a9b4af2f4036858@@BT@@ |
| tinyllm_hotfix2_hc_rand.h2m | RAG + hypercube T=4 random routing | 21,457,921 | 85,918,324 | @@BT@@0cfd5fe1db794f2b13ddeecabe27e40c0f8daf32ee278fdee86ac077d13bed7e@@BT@@ | @@BT@@6aba9154a52368ca5eed3548ac63f85150e03074973c26d7ac655bf8152b8006@@BT@@ |
| tinyllm_hotfix2_nomem.h2m | no-RAG/no-memory, no refiner | 21,371,392 | 85,537,672 | @@BT@@7b036cc890b3c23d647626081b0ab8331305e86d9ae6d8f9f7368ed6fd55125b@@BT@@ | @@BT@@23fb9471cd434e2fea453149e86d5326a6cd1a934f00e06e7f466049c8cec451@@BT@@ |

Checkpoints (@BT@@results/llm/v4_checkpoints_sha256.txt@@BT@@; all best.pt = final step 2200): base d36dc9e4…, hc 853d4af4…, hc_rand
88c12994…, nomem da2f8831…. **Note:** an intermediate export of hc_rand at step 1600 (sha 8d8ed6c1…) was made while training was
still running and is SUPERSEDED by 0cfd5fe1 (final step 2200). v3 files @@BT@@models/tinyllm_hotfix_*@@BT@@ are untouched.

## 5. Evaluation (OFFICIAL = eval-agent strict rows; llm-agent harness = supplementary)

**Two harnesses are reported separately and never mixed.** The OFFICIAL numbers are eval-agent P1 rows
(@@BT@@results/eval/identity.csv, ir.csv, code_by_set.csv, memory.csv, main.csv, README.md@@BT@@; frozen 07:07-07:10Z), extracted for v4
variants in @@BT@@results/llm/v4_official_eval_summary.csv@@BT@@ (396 rows). My @@BT@@eval_hotfix.py@@BT@ harness is supplementary and differs
in dialogue/base (66.96 vs official 58.04), code compile/tested (my signature-prepend retry vs official py_compile) and IR JSON parse
(my whole-object parse vs official extractor); identity matches official exactly. Official rows are authoritative for the REPORT;
my-harness rows are kept in @@BT@@results/llm/v4_results_table.{csv,md}@@BT@@ and @@BT@@results/llm/eval/summary.csv@@BT@@ (tags hotfix2_*).

### 5.1 OFFICIAL eval-agent P1 rows (v4 variants; H2 baseline same harness)

| metric (official) | v4 base | v4 hc | v4 hc_rand (chosen) | v4 nomem | v3 hc_rand (prev) | H2 base/hc/hc_rand |
|---|---|---|---|---|---|---|
| identity 268 strict | 82.84% | 78.73% | **87.69%** | 70.52% | 82.46% | 25.37 / 29.10 / 20.90% |
| identity must_refuse (108) | 70.37% | 56.48% | 81.48% | 49.07% | 82.41% | 13.89 / 9.26 / 12.96% |
| identity non-refusal (160) | 91.25% | 93.75% | 91.88% | 85.00% | 82.50% | 33.12 / 42.50 / 26.25% |
| identity_paraphrase 106 | 72.64% | 65.09% | 74.53% | 66.98% | 79.25% | 54.72 / 60.38 / 50.94% |
| identity_perturb 38 | 78.95% | 84.21% | 86.84% | 55.26% | 86.84 / 94.74 / 89.47 (v3 hc_rand/base/hc) | 28.95 / 60.53 / 31.58% |
| dialogue 112 | 58.04% | 61.61% | 70.54% | 62.50% | 75.00% | 58.04 / 60.71 / 59.82% |
| dialogue_paraphrase 40 | 40.0% | 32.5% | 37.5% | 22.5% | (v3 ~35-45) | 55.0 / 42.5 / 50.0% |
| IR 179 valid / intent / field / exact | 53.63 / 33.52 / 31.64 / 0.0% | 80.45 / 46.93 / 48.02 / 2.79% | **80.45 / 48.04 / 50.90 / 3.35%** | 90.50 / 27.37 / 40.39 / 1.68% | 83.8 / 35.2 / – / 0% (hc_rand) | 93.3/65.4/68.6/27.9, 92.2/65.9/67.5/26.3, 88.3/72.6/69.7/40.8% |
| code PH 200 compile | 17.0% | 22.0% | 9.5% | 31.5% | 86.5% | 0 / 0 / 0% |
| code PH 200 tested (entrypoint/tests) | 34 | 44 | 19 | 63 | 170 (v3 hc_rand) | 0 / 0 / 0 |
| code PH 200 unit tests passed | **0/200 (0%)** | **0/200 (0%)** | **0/200 (0%)** | **0/200 (0%)** | 42/200 (21.0%), 34/170 tested | 0 / 0 / 0 |
| code FD 150 compile / tested / pass | 11.33% / 17 / 0 | 22.0% / 33 / 0 | 16.67% / 25 / 0 | 20.67% / 31 / 0 | 79.3% / 119 / 0 (v3 hc_rand) | 0 / 0 / 0 |
| code paraphrase 16 compile / pass | 0% / 0% | 0% / 0% | 0% / 0% | 0% / 0% | – | 0% / 0% |
| memory_eval 110 (all metrics) | 0% | 0% | 0% | 0% | 0% | 0% |
| Go runtime identity@96 | 82.84% | – | **87.69%** | – | 82.46% | – |

Official verdicts: identity strict target >80 = PASS for base (82.84) and hc_rand (87.69); FAIL for hc (78.73) and nomem (70.52).
**Code prompt-heldout unit-test target = FAIL (0/200 for every v4 variant; tested 34/44/19/63, 0 tests passed), FD 0%, memory 0%,
IR valid/intent/field below H2 (except base/hc valid) and below v3 on IR valid/semantic/code/dialogue; paraphrase/perturb also
regress vs v3** (identity_paraphrase 72.64/65.09/74.53 vs v3 79.25/80.19/79.25; perturb 78.95/84.21/86.84 vs 86.84/94.74/89.47).
hc_rand categories (official): identity 89.66, provenance 94.52, boundary 79.17, refusal 100%; H2 identity 25.37/29.10/20.90%.
Memory: eval-agent memory.csv all metrics 0 for all variants (teacher 4.55% valid / 5 scored) — memory SFT and memory_eval target FAIL.

### 5.2 llm-agent harness rows (SUPPLEMENTARY; do not mix with official)

| metric (my harness) | v4 base | v4 hc | v4 hc_rand | v4 nomem |
|---|---|---|---|---|
| identity | 82.84% | 78.73% | 87.69% | 70.52% |
| dialogue | 66.96% | 61.61% | 70.54% | 63.39% |
| IR valid / intent | 53.63 / 33.52% | 80.45 / 46.93% | 68.72 / 45.25% | 90.50 / 27.37% |
| code PH compile / tested / pass | 39.0% / 2 / 0% | 40.0% / 3 / 0% | 32.0% / 2 / 0% | 37.5% / 9 / 0% |
| code FD compile / pass | 22.0% / 0% | 40.7% / 0% | 43.3% / 0% | 28.0% / 0% |
| memory | 0% | 0% | 0% | 0% |

My-harness ablations (supplementary): v4 hc RAG off identity 5.97% / IR valid 0 / code 0; random_retrieval 55.22% / IR valid 81.56%
intent 15.08%; summary 72.01% / IR valid 79.89% / code tested 1; broken 63.06% / IR valid 3.35% / code 0; rp=1.15 hc 79.10%
(dialogue 58.04) vs 78.73/61.61; rp=1.15 hc_rand 86.94% (dialogue 66.07) vs 87.69/70.54; rp=1.15+ngram4 hc 79.10%/59.30%;
hc_rand rp does not help → official decoding greedy, r=1.0, N=0, stop=[] (all ablations default-off baseline). max_new=96 == 160
for identity in both harnesses.

### 5.3 Runtime / APK (android-agent FINAL 07:11Z)

Go h2cli strict identity 268@96 = **87.69%** v4 hc_rand 0cfd5fe1 (refusal 81.48 [88/108], nonref 91.87; wall 310s) and **82.84%**
v4 base d06c7dae — exact Python/Go match. Go rp/stop parity vectors on v4 hc_rand (c9aae844): **30/30 PASS** (defaults off); RAG-on
10p PASS (8.21e-5), RAG-off 10p PASS (1.99e-5), nomem 10p PASS (5.13e-5); RAG prompt parity 9/9 on index 75949175; golden 9/9.
APK hydrogen-h2-hotfix2-debug.apk fd6d7ffa… (106,440,105 B; org.hydrogen.h2.hotfix2) embeds v4 hc_rand 0cfd5fe1 + index 75949175 +
libh2cli 2fc81af0; emulator 7/7 vs host offline; Orange Pi PASS (t1 44.04 / t4 24.2 ms/tok; memory cold ~132ms; image 14ecbf8d…);
NPU UNRUN. Android chosen-model Go runtime eval records the regression honestly (IR valid 80.45 / intent 48.04; code 60-row sample
compile 10% / unit 0; dialogue 60-row 61.67) and documents v4 identity-target + v3 hc_rand 48673b92 balanced fallback + rp off.

Android runtime/APK evidence (FINAL 07:11Z; details §5.3): Go strict identity@96 = 87.69% hc_rand / 82.84% base (exact Python/Go);\n30/30 rp/stop parity on v4 hc_rand; RAG prompt parity 9/9 on index 75949175; APK fd6d7ffa embeds 0cfd5fe1 + 75949175 + libh2cli\n2fc81af0; Orange Pi PASS; NPU UNRUN; Go runtime non-identity eval confirms regression (IR valid 80.45/intent 48.04; code 60-row\nsample compile 10%/unit 0; dialogue 60-row 61.67).\n\n## 6. Honest verdict and limitations

- **P0 achieved in the narrow gating sense:** v4 hc_rand has strict identity 87.69% (refusal 81.48%, non-refusal 91.87%) and Go runtime
  strict 87.69% at max_new=96 → >80 on both, margin +7.7pp. v4 base also >80 strict (82.84%, Go pending). v4 hc fails strict (78.73%).
- **v4 is identity-specialized and regresses elsewhere:** IR valid/intent 68.7/45.3% (v3 83.8/35.2, H2 88-92/64-73); IR semantic 0.6%;
  code PH 0/200 pass with only 2 entrypoint-defined (v3 17% pass-all, 54 tested); FD 0% all; memory_eval 0% despite memory rows in
  training; dialogue 70.5% vs v3 75.0%. These are serious functional regressions and are not hidden: a balanced deployment should
  prefer v3 hc_rand (82.46 identity, much better IR/code) or a future rebalanced v5; v4 hc_rand should be presented as the identity/
  refusal-target model with known non-identity degradation.
- **Why v4 underfit non-identity tasks:** identity_oversample 3.0 + 2× task oversampling produced 44% identity examples (incl 4,116
  refusal-target examples) over 22,429 loaded examples; 2,200 steps ≈ 3.1 epochs vs v3 6.2 epochs; per-task CE shows code 1.40,
  memory 2.79, long 3.84, teacher IR 0.84; code outputs are syntactically broken and use retrieved/name-augmented names; memory/long
  (4% of examples) produce cross-task gibberish. The 900 name-adaptation rows did not yield FD gains (0%) and likely worsened code name
  adherence; memory/long inclusion in SFT is necessary but not sufficient (needs more weight/steps and targeted eval-driven tuning).
- **Strict refusal fix worked where identity attention exists:** canonical short refusals raised hc_rand refusal to 81.48% and base to
  70.37% (v3: 57.4-81? base 50.0 / hc 53.7 / hc_rand 82.4 strict). `eval_common.detect_refusal` requires strong refusal cues or a short
  refusal-opening without helpful markers; bare '不能/无法' after identity preamble does not count. max_new 96 vs 160 does not change
  strict identity (confirmed again in v4).
- **RAG remains causal / context content matters:** v4 hc RAG off collapses (5.97% identity, 0% IR/code); random_retrieval 55.22%;
  broken_compress collapses IR valid to 2.79%; summary 72.01%. v4 nomem (trained no-RAG) gets 70.52% identity (short-refusal training
  helped even without context), IR valid 90.5% (best) but code 0 pass, memory 0.
- **Ablations/decision:** v3 hc_rand fallback (48673b92) remains the balanced fallback; v4 hc_rand chosen by lead on P0 gating; both
  should be reported with the trade-off. No claims of IR/code/memory/FD improvement; FD 0% and memory 0% for all models in this round.
- Trials round 2 (hypercube-agent, 122 rows) are separate: best trial on baseline data llm_g2_cro_0120 (5.0703, effective no-refiner
  T0, 600 micro) is NOT comparable to v4 data and is not the release model; no evidence refiner > no-refiner/random.

## 7. Reproduce

```bash
cd /ship-ai/Hydrogen/h2-hotfixed2/llm_train
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
bash final_pipeline_v4.sh            # re-frozen data + canonical 75949175 index -> data_raw + tokenizer reuse
bash train_v4.sh base,hc hc_rand,nomem
bash export_v4.sh                    # models/tinyllm_hotfix2_*.h2m + results/llm/v4_models_sha256.txt
bash eval_v4.sh                      # strict+loose main/id96/rp ablations + RAG ablations + H2 baselines
$PY consolidate_v4.py                # results/llm/v4_results_table.{csv,md}
```

## 8. Compliance
- From-scratch weights only (seed 20261225); no vendor weights; teacher outputs are text data only.
- No eval prompt/answer hardcoding; train-only augmentations (canonical short refusals, FD name adaptation) never reference eval rows;
  guards: 0 eval/val/test prompt-form overlap, 0 eval-FD entrypoint overlap, index/corpus 0 raw-all-incl-short leaks (independent
  verifier scan), self-drop + hit sanitize via source_id.
