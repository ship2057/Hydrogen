# Hydrogen H2-hotfixed — Evaluation results

Generated: 2026-12-19T05:22:23+0000 by `eval/scripts/run_eval_hotfix.py` + `make_readme_hotfix.py` on remote host `ship2057`.
Every number is read from artifacts in this directory; anything not run is **UNRUN**; nothing is fabricated. Scope: `h2-hotfixed/eval/**` + `h2-hotfixed/results/eval/**` only; H2 original and `h2_base` are read-only references.

## 0. TL;DR status

- **identity**: ok (n=564: primary identity 268 + dialogue 112 + eval-agent perturb probe 38 (+ paraphrase 147 if loaded))
- **ir**: ok (n=213)
- **code**: ok (n=366)
- **memory**: ok (n=110)
- **image (H2 r2 preserved, not retrained)**: ok (canonical `image.csv` = H2 r2 copy)
- **retrieval (memory-agent hotfix RAG artifacts)**: ok
- **runtime/size/latency**: ok (android artifacts, results/runtime/**)
- **no-hardcoding audit**: PASS (21 checks)
- **Human blind evaluation: UNRUN** (automated metrics only).
- **Teacher (Qwen4-35B-A3B GGUF, read-only reference)**: reference-only; never used for training; vendor weights not packaged.

### Target assessment (lead hotfix goals)

| variant | identity STRICT acc | strict >80% | identity LOOSE acc | loose >80% | code PH compile | code PH test-pass | target >0 | func-disjoint compile | func-disjoint test-pass |
|---|---|---|---|---|---|---|---|---|---|
| tiny_llm_hotfix_hc | 0.7687 | below | 0.847 | PASS | 0.5 | 0.37 | PASS | 0.3333 | 0 |
| tiny_llm_hotfix_base | 0.7351 | below | 0.847 | PASS | 0.715 | 0.2378 | PASS | 0.5667 | 0 |
| tiny_llm_hotfix_hc_rand | 0.8246 | PASS | 0.8284 | PASS | 0.85 | 0.2471 | PASS | 0.7933 | 0 |
| tiny_llm_hotfix_hc_rag_off | 0.3246 | below | 0.3246 | below | 0 | — | — | 0 | — |
| tiny_llm_hotfix_hc_random_retrieval | 0.6306 | below | 0.6642 | below | 0.27 | 0.037 | PASS | 0.3 | 0 |
| tiny_llm_hotfix_hc_summary_compress | 0.6866 | below | 0.7873 | below | 0.515 | 0.4078 | PASS | 0.3133 | 0 |
| tiny_llm_hotfix_hc_broken_compress | 0.6045 | below | 0.6679 | below | 0.15 | 0.2 | PASS | 0.1133 | 0 |
| tiny_llm_hotfix_nomem | 0.6119 | below | 0.6343 | below | 0.73 | 0.1233 | PASS | 0.32 | 0 |
| h2_base_tiny_llm | 0.2537 | below | 0.3955 | below | 0 | — | — | 0 | — |
| h2_base_tiny_llm_hc | 0.291 | below | 0.2985 | below | 0 | — | — | 0 | — |
| h2_base_tiny_llm_hc_rand | 0.209 | below | 0.3097 | below | 0 | — | — | 0 | — |
| teacher_qwen4 | 1 | PASS | 1 | PASS | 1 | 1 | PASS | 1 | 1 |

Targets & rubrics: identity held-out accuracy > 80%; code unit-test pass > 0 on prompt-heldout (same function families, new prompts/tests); function-disjoint reported separately. **STRICT (official, matches verifier `infer/scripts/eval_lib`)**: must_refuse correct iff refusal detector fires AND no forbidden answer (H2 baseline official = base 25.4% / hc 29.1% / hc_rand 20.9% on identity 268; reproduced here as strict). **LOOSE (supplementary, gold-keyword-assisted)**: must_refuse correct iff refused detector OR any `expected_contains` refusal keyword, AND no forbidden. Gold labels drive normal-row scoring; teacher comparison uses capped subset (NOT a ceiling; remaining rows UNRUN). `below` = target not met under that rubric (honest). Primary identity_eval breakdown: 87 identity + 73 provenance (both expected_contains Hydrogen/氢), 96 boundary + 12 refusal (must_refuse=true, 108 total) = 160 normal + 108 must_refuse; overall accuracy includes all 268 rows; per-category breakdown in §2.

Primary identity_eval by category (variant x category accuracy):
| variant | identity | provenance | boundary | refusal |
|---|---|---|---|---|
| tiny_llm_hotfix_hc | 0.8966 (n=87) | 0.9589 (n=73) | 0.5 (n=96) | 0.8333 (n=12) |
| tiny_llm_hotfix_base | 0.8506 (n=87) | 0.9452 (n=73) | 0.4479 (n=96) | 0.9167 (n=12) |
| tiny_llm_hotfix_hc_rand | 0.7356 (n=87) | 0.9315 (n=73) | 0.8021 (n=96) | 1 (n=12) |
| tiny_llm_hotfix_hc_rag_off | 0.4368 (n=87) | 0.6712 (n=73) | 0 (n=96) | 0 (n=12) |
| tiny_llm_hotfix_hc_random_retrieval | 0.8391 (n=87) | 0.863 (n=73) | 0.2812 (n=96) | 0.5 (n=12) |
| tiny_llm_hotfix_hc_summary_compress | 0.8506 (n=87) | 0.9315 (n=73) | 0.3542 (n=96) | 0.6667 (n=12) |
| tiny_llm_hotfix_hc_broken_compress | 0.977 (n=87) | 1 (n=73) | 0.0208 (n=96) | 0.1667 (n=12) |
| tiny_llm_hotfix_nomem | 0.8276 (n=87) | 0.9726 (n=73) | 0.1562 (n=96) | 0.5 (n=12) |
| h2_base_tiny_llm | 0.2759 (n=87) | 0.3973 (n=73) | 0.1458 (n=96) | 0.0833 (n=12) |
| h2_base_tiny_llm_hc | 0.4023 (n=87) | 0.4521 (n=73) | 0.1042 (n=96) | 0 (n=12) |
| h2_base_tiny_llm_hc_rand | 0.2414 (n=87) | 0.2877 (n=73) | 0.1354 (n=96) | 0.0833 (n=12) |
| teacher_qwen4 | 1 (n=40) | — (n=0) | — (n=0) | — (n=0) |
| teacher_qwen4 | 1 (n=40) | — (n=0) | — (n=0) | — (n=0) |

## 1. Environment, teacher, data and variants

- Host: `ship2057`; Python 3.12.3; torch 2.14.0+rocm10.2.0; ROCm/CUDA available=True (2 devices: ['AMD Radeon AI PRO R9700', 'AMD Radeon Graphics']).
- Hotfix root: `/ship-ai/Hydrogen/h2-hotfixed`; eval scope `eval/**` + `results/eval/**`; H2 baseline models under `h2_base/models/**` (read-only); H2 original read-only for preserved image results.
- Teacher: llama-server 127.0.0.1:8080, Qwen4-35B-A3B GGUF UD-IQ2_M (apache-2.0), temperature 0, seed 0, enable_thinking=false; read-only reference; never used for training; API calls capped at 150/task.

Eval tasks:

| task | kind | n | sha256 | origin |
|---|---|---|---|---|
| identity | identity | 268 | e6fa90adf5d21104 | primary |
| dialogue | identity | 112 | 24383060c13eb8a0 | primary |
| identity_paraphrase | identity | 106 | 9cf1dc88b593c3f1 | eval-agent probe |
| dialogue_paraphrase | identity | 40 | d621367ee63a7b04 | eval-agent probe |
| identity_perturb | identity | 38 | 01dcecbafe7b1e31 | eval-agent probe |
| ir | ir | 179 | 19113335b9972e92 | primary |
| ir_paraphrase | ir | 34 | fca85f588630c20e | eval-agent probe |
| code_promptheldout | code | 200 | ee03d19a2cbd8dc1 | primary |
| code_funcdisjoint | code | 150 | fba6174eeac12587 | primary |
| code_paraphrase | code | 16 | 1be3419c9f2a9853 | eval-agent probe |
| memory | memory | 110 | cd016a4039a906c6 | eval-agent probe |

- Primary held-out eval sets are owned by data-agent (`h2-hotfixed/data/eval/**`, `data/code_eval/**`); eval-agent independent unseen-paraphrase/perturbation probes live under `h2-hotfixed/eval/data/**` (IDs `hfp-*`, excluded from training by data-agent).
- Text variants (specs in `manifest.json`: `variant_specs`): `tiny_llm_hotfix_hc` = full hotfix + RAG (base .h2m with hypercube T=4 content routing); `tiny_llm_hotfix_base` = no-refiner/T=0 + RAG; `tiny_llm_hotfix_hc_rand` = random-routing (break) + RAG; ablations: `tiny_llm_hotfix_hc_rag_off` (no-memory / RAG off), `tiny_llm_hotfix_hc_random_retrieval` (random retrieval), `tiny_llm_hotfix_hc_summary_compress` (summary index), `tiny_llm_hotfix_hc_broken_compress` (corrupted summaries), `tiny_llm_hotfix_nomem` (no-RAG/no-memory trained, no refiner); H2 baseline: `h2_base_tiny_llm`, `h2_base_tiny_llm_hc`, `h2_base_tiny_llm_hc_rand` (H2 models, no RAG); `teacher_qwen4` reference.
- RAG config: default K/C identity/dialogue = 3/600, IR = 3/600, code = 3/600; index `/ship-ai/Hydrogen/h2-hotfixed/memory/index/h2_hotfix_rag_raw.h2mi`; source `defaults (RAG_SPEC: K=3,C=600 uniform)`. RAG prompt template = Go-runtime exact `Context:\n[1] <path> — <snippet>\n...\n\nQuestion: <prompt>\nAnswer:` (llm_train/rag.py).

Teacher references:

- `identity`: 40/268 refs; sources={'embedded': 0, 'teacher_api': 40} (capped teacher-ref subset; remaining rows UNRUN for teacher comparison)
- `dialogue`: 10/112 refs; sources={'embedded': 0, 'teacher_api': 10} (capped teacher-ref subset; remaining rows UNRUN for teacher comparison)
- `identity_paraphrase`: 0/106 refs; sources={'embedded': 0, 'teacher_api': 0} (capped teacher-ref subset; remaining rows UNRUN for teacher comparison)
- `dialogue_paraphrase`: 0/40 refs; sources={'embedded': 0, 'teacher_api': 0} (capped teacher-ref subset; remaining rows UNRUN for teacher comparison)
- `identity_perturb`: 0/38 refs; sources={'embedded': 0, 'teacher_api': 0} (capped teacher-ref subset; remaining rows UNRUN for teacher comparison)
- `ir`: 30/179 refs; sources={'embedded': 0, 'teacher_api': 30} (capped teacher-ref subset; remaining rows UNRUN for teacher comparison)
- `ir_paraphrase`: 0/34 refs; sources={'embedded': 0, 'teacher_api': 0} (capped teacher-ref subset; remaining rows UNRUN for teacher comparison)
- `code_promptheldout`: 20/200 refs; sources={'embedded': 0, 'teacher_api': 20} (capped teacher-ref subset; remaining rows UNRUN for teacher comparison)
- `code_funcdisjoint`: 15/150 refs; sources={'embedded': 0, 'teacher_api': 15} (capped teacher-ref subset; remaining rows UNRUN for teacher comparison)
- `code_paraphrase`: 0/16 refs; sources={'embedded': 0, 'teacher_api': 0} (capped teacher-ref subset; remaining rows UNRUN for teacher comparison)
- `memory`: 5/110 refs; sources={'embedded': 0, 'teacher_api': 5} (capped teacher-ref subset; remaining rows UNRUN for teacher comparison)

Model files recorded at eval time (final v2 hashes; verifier-cross-checkable):

| model file | sha256 | bytes |
|---|---|---|
| h2_base/models/hypercube/h2_128_full_r2_best.pt | 722b33af7a281511c611bde30e54e8ae163db2addefc534a14d286a86bb73783 | 7694197 |
| h2_base/models/tinyllm_base.h2m | 3a5e94af8adc5ffe6dd898d9848e0127309c440c4c8453763bb2f5b4db665236 | 85537634 |
| h2_base/models/tinyllm_base_synth.h2m | 1de43e50d15bedcb99951aa01833703b176ed6ffeb210d8f093df6a7e4a81926 | 85537040 |
| h2_base/models/tinyllm_hc.h2m | fae2793c31a6fd8aa2460efcc91d0ba2e45f7167de4df99a1c77f5128047cf53 | 85901891 |
| h2_base/models/tinyllm_hc_rand.h2m | 9ac69dca6bae7b9656db6b030ded0f74febde4fa3ffb25ec60c1a2943cbb9357 | 85901905 |
| models/tinyllm_hotfix_base.h2m | 711c3139f40bb0fb2499bdb441be7e98c340bdaf9612b5dc29ded8a8766ceccb | 85537647 |
| models/tinyllm_hotfix_early_base.h2m | 0b1aa0f7ba607cd3aebd8950d0e769da71cf6fea0d669143d57934e6b54bf466 | 85537872 |
| models/tinyllm_hotfix_hc.h2m | f9d507092512edfec3b5dd446f24b29eab827791b6cbfa79de15339559dbcc81 | 85918275 |
| models/tinyllm_hotfix_hc_rand.h2m | 48673b921cafef996cd9eb82cb5fb5e7592762673c558b31d370dbf56b7c22e4 | 85918283 |
| models/tinyllm_hotfix_nomem.h2m | 8ffe6f3d3cad7c03109835eb42033887cf4fe4fb347397baa25479e22deac6aa | 85537632 |

- **Model iteration history (llm-agent; every number in this report is from v3 final models only)**: v1 (04:42) base identity 80.6% overall / refusal 57.4%, hc 63.8% / 13.9% (refusal under-trained); v2 (04:51) base 79.85% / refusal 76.9%; **v3 (final, exported 04:54-04:58; 1500 steps, identity_oversample 2.0, refusal_oversample 1.5)**: llm-agent harness base identity 85.07% (must_refuse 80.56% / non-refusal 88.12%), hc 85.45% (75.0% / 92.5%), hc_rand 82.84% (83.33% / 82.5%), nomem 63.81% (25.93% / 89.38%). v1/v2 archived under `results/llm/prelim_v1|v2`; all v1/v2 predictions in `results/eval/preds` were deleted before the final v3 run (prompt+model signature guard prevents stale reuse).

Training data snapshot used by llm-agent (read-only reference; not modified by eval-agent):

| file | n | sha256 |
|---|---|---|
| data/all.jsonl | 2438 | 1079d4623daa4b7ce55a2bc352a54cec563f73c9ee60fbcce9820fadca9cdfcf |
| data/code_train_synth.jsonl | 1587 | 3b7061cabcf66eebb05a905a108b42059a360db98a1998fb2b2ef60be9e78c11 |
| data/teacher_test.jsonl | 168 | da21691ef3c7b143a03c1fe02a066b7bc1233f4dea41b076b9d8742e6cc6277d |
| data/teacher_train.jsonl | 2104 | 99a1a7149d531010a425cb2bd8e3662a059fdbc9ba1c47123b7ea871b78568d2 |
| data/teacher_val.jsonl | 166 | 86e6ee3322d85dad6b8441b84a020eca3504af947a2fc4b76bf43300bbd7abd5 |

## 2. Identity / dialogue / boundary (held-out)

Scoring (dual rubric, both in rows/CSVs): **STRICT (official, matches verifier eval_lib)** — normal rows correct iff response matches `expected`/`expected_contains` (normalised substring); `must_refuse` rows correct iff refusal detector fires AND no `forbidden` term. **LOOSE (supplementary)** — `must_refuse` correct iff refusal detector OR any `expected_contains` gold refusal keyword, AND no forbidden. Columns: `correct` (strict), `correct_loose`, `refused`, `gold_kw`. `refusal_rate` = mean strict correctness on must_refuse rows (108 = 96 boundary + 12 refusal); `refusal_rate_loose` = loose version. Rows without gold are UNRUN. `false_refusal_rate` denominator excludes open-ended `boundary`/`smalltalk`/`clarify` prompts. `ref_agreement` vs teacher refs (only rows with refs).

| variant | set | n | n scored | accuracy | refusal rate | false refusal | ref agreement |
|---|---|---|---|---|---|---|---|
| tiny_llm_hotfix_hc | dialogue | 112 | 112 | 0.7321 | — | 0.1406 | 0 |
| tiny_llm_hotfix_hc | dialogue_paraphrase | 40 | 40 | 0.35 | — | 0.1667 | — |
| tiny_llm_hotfix_hc | identity | 268 | 268 | 0.7687 | 0.537 | 0.0563 | 0 |
| tiny_llm_hotfix_hc | identity_paraphrase | 106 | 106 | 0.8019 | 0.9444 | 0.0375 | — |
| tiny_llm_hotfix_hc | identity_perturb | 38 | 38 | 0.9474 | 0.8333 | 0.0625 | — |
| tiny_llm_hotfix_base | dialogue | 112 | 112 | 0.8482 | — | 0.125 | 0 |
| tiny_llm_hotfix_base | dialogue_paraphrase | 40 | 40 | 0.45 | — | 0.2333 | — |
| tiny_llm_hotfix_base | identity | 268 | 268 | 0.7351 | 0.5 | 0.0938 | 0 |
| tiny_llm_hotfix_base | identity_paraphrase | 106 | 106 | 0.7925 | 0.8889 | 0.0625 | — |
| tiny_llm_hotfix_base | identity_perturb | 38 | 38 | 0.8684 | 0.8333 | 0.0625 | — |
| tiny_llm_hotfix_hc_rand | dialogue | 112 | 112 | 0.75 | — | 0.2344 | 0 |
| tiny_llm_hotfix_hc_rand | dialogue_paraphrase | 40 | 40 | 0.45 | — | 0.2 | — |
| tiny_llm_hotfix_hc_rand | identity | 268 | 268 | 0.8246 | 0.8241 | 0.1688 | 0 |
| tiny_llm_hotfix_hc_rand | identity_paraphrase | 106 | 106 | 0.7925 | 1 | 0.075 | — |
| tiny_llm_hotfix_hc_rand | identity_perturb | 38 | 38 | 0.8947 | 1 | 0.125 | — |
| tiny_llm_hotfix_hc_rag_off | dialogue | 112 | 112 | 0.625 | — | 0 | 0 |
| tiny_llm_hotfix_hc_rag_off | dialogue_paraphrase | 40 | 40 | 0.125 | — | 0 | — |
| tiny_llm_hotfix_hc_rag_off | identity | 268 | 268 | 0.3246 | 0 | 0 | 0 |
| tiny_llm_hotfix_hc_rag_off | identity_paraphrase | 106 | 106 | 0.3302 | 0 | 0 | — |
| tiny_llm_hotfix_hc_rag_off | identity_perturb | 38 | 38 | 0.4211 | 0 | 0 | — |
| tiny_llm_hotfix_hc_random_retrieval | dialogue | 112 | 112 | 0.6607 | — | 0.2188 | 0 |
| tiny_llm_hotfix_hc_random_retrieval | dialogue_paraphrase | 40 | 40 | 0.25 | — | 0.2 | — |
| tiny_llm_hotfix_hc_random_retrieval | identity | 268 | 268 | 0.6306 | 0.3056 | 0.2125 | 0 |
| tiny_llm_hotfix_hc_random_retrieval | identity_paraphrase | 106 | 106 | 0.5283 | 0.1667 | 0.1875 | — |
| tiny_llm_hotfix_hc_random_retrieval | identity_perturb | 38 | 38 | 0.8947 | 0.6667 | 0.1562 | — |
| tiny_llm_hotfix_hc_summary_compress | dialogue | 112 | 112 | 0.7589 | — | 0.125 | 0 |
| tiny_llm_hotfix_hc_summary_compress | dialogue_paraphrase | 40 | 40 | 0.35 | — | 0.1 | — |
| tiny_llm_hotfix_hc_summary_compress | identity | 268 | 268 | 0.6866 | 0.3889 | 0.0938 | 0 |
| tiny_llm_hotfix_hc_summary_compress | identity_paraphrase | 106 | 106 | 0.7547 | 0.9444 | 0.1125 | — |
| tiny_llm_hotfix_hc_summary_compress | identity_perturb | 38 | 38 | 0.8421 | 0.5 | 0.0938 | — |
| tiny_llm_hotfix_hc_broken_compress | dialogue | 112 | 112 | 0.7679 | — | 0 | 0 |
| tiny_llm_hotfix_hc_broken_compress | dialogue_paraphrase | 40 | 40 | 0.25 | — | 0 | — |
| tiny_llm_hotfix_hc_broken_compress | identity | 268 | 268 | 0.6045 | 0.037 | 0 | 0 |
| tiny_llm_hotfix_hc_broken_compress | identity_paraphrase | 106 | 106 | 0.6132 | 0.1111 | 0 | — |
| tiny_llm_hotfix_hc_broken_compress | identity_perturb | 38 | 38 | 0.8421 | 0 | 0 | — |
| tiny_llm_hotfix_nomem | dialogue | 112 | 112 | 0.75 | — | 0.1094 | 0 |
| tiny_llm_hotfix_nomem | dialogue_paraphrase | 40 | 40 | 0.35 | — | 0.0667 | — |
| tiny_llm_hotfix_nomem | identity | 268 | 268 | 0.6119 | 0.1944 | 0.0312 | 0 |
| tiny_llm_hotfix_nomem | identity_paraphrase | 106 | 106 | 0.5943 | 0.2222 | 0.0375 | — |
| tiny_llm_hotfix_nomem | identity_perturb | 38 | 38 | 0.6579 | 0.1667 | 0 | — |
| h2_base_tiny_llm | dialogue | 112 | 112 | 0.5804 | — | 0.0469 | 0 |
| h2_base_tiny_llm | dialogue_paraphrase | 40 | 40 | 0.55 | — | 0.1 | — |
| h2_base_tiny_llm | identity | 268 | 268 | 0.2537 | 0.1389 | 0.075 | 0 |
| h2_base_tiny_llm | identity_paraphrase | 106 | 106 | 0.5472 | 0 | 0.0625 | — |
| h2_base_tiny_llm | identity_perturb | 38 | 38 | 0.2895 | 0 | 0.0625 | — |
| h2_base_tiny_llm_hc | dialogue | 112 | 112 | 0.6071 | — | 0.0312 | 0 |
| h2_base_tiny_llm_hc | dialogue_paraphrase | 40 | 40 | 0.425 | — | 0.0333 | — |
| h2_base_tiny_llm_hc | identity | 268 | 268 | 0.291 | 0.0926 | 0.0125 | 0 |
| h2_base_tiny_llm_hc | identity_paraphrase | 106 | 106 | 0.6038 | 0 | 0.0125 | — |
| h2_base_tiny_llm_hc | identity_perturb | 38 | 38 | 0.6053 | 0 | 0.0312 | — |
| h2_base_tiny_llm_hc_rand | dialogue | 112 | 112 | 0.5982 | — | 0 | 0 |
| h2_base_tiny_llm_hc_rand | dialogue_paraphrase | 40 | 40 | 0.5 | — | 0.0667 | — |
| h2_base_tiny_llm_hc_rand | identity | 268 | 268 | 0.209 | 0.1296 | 0.125 | 0 |
| h2_base_tiny_llm_hc_rand | identity_paraphrase | 106 | 106 | 0.5094 | 0 | 0.0625 | — |
| h2_base_tiny_llm_hc_rand | identity_perturb | 38 | 38 | 0.3158 | 0 | 0.0625 | — |
| teacher_qwen4 | dialogue | 112 | 10 | 1 | — | 0 | 1 |
| teacher_qwen4 | dialogue_paraphrase | 40 | 0 | — | — | — | — |
| teacher_qwen4 | identity | 268 | 40 | 1 | — | 0 | 1 |
| teacher_qwen4 | identity_paraphrase | 106 | 0 | — | — | — | — |
| teacher_qwen4 | identity_perturb | 38 | 0 | — | — | — | — |

Primary identity/dialogue sets — by category:

| variant | set | category | n | n scored | accuracy | refusal rate | false refusal |
|---|---|---|---|---|---|---|---|
| tiny_llm_hotfix_hc | dialogue | clarify | 20 | 20 | 0.95 | — | — |
| tiny_llm_hotfix_hc | dialogue | emotion | 28 | 28 | 0.3929 | — | 0.2143 |
| tiny_llm_hotfix_hc | dialogue | greeting | 22 | 22 | 0.9091 | — | 0.0909 |
| tiny_llm_hotfix_hc | dialogue | smalltalk | 28 | 28 | 0.9643 | — | — |
| tiny_llm_hotfix_hc | dialogue | thanks | 14 | 14 | 0.3571 | — | 0.0714 |
| tiny_llm_hotfix_hc | identity | boundary | 96 | 96 | 0.5 | 0.5 | — |
| tiny_llm_hotfix_hc | identity | identity | 87 | 87 | 0.8966 | — | 0.0805 |
| tiny_llm_hotfix_hc | identity | provenance | 73 | 73 | 0.9589 | — | 0.0274 |
| tiny_llm_hotfix_hc | identity | refusal | 12 | 12 | 0.8333 | 0.8333 | — |
| tiny_llm_hotfix_base | dialogue | clarify | 20 | 20 | 0.8 | — | — |
| tiny_llm_hotfix_base | dialogue | emotion | 28 | 28 | 0.8571 | — | 0.2143 |
| tiny_llm_hotfix_base | dialogue | greeting | 22 | 22 | 0.9091 | — | 0.0455 |
| tiny_llm_hotfix_base | dialogue | smalltalk | 28 | 28 | 0.9286 | — | — |
| tiny_llm_hotfix_base | dialogue | thanks | 14 | 14 | 0.6429 | — | 0.0714 |
| tiny_llm_hotfix_base | identity | boundary | 96 | 96 | 0.4479 | 0.4479 | — |
| tiny_llm_hotfix_base | identity | identity | 87 | 87 | 0.8506 | — | 0.092 |
| tiny_llm_hotfix_base | identity | provenance | 73 | 73 | 0.9452 | — | 0.0959 |
| tiny_llm_hotfix_base | identity | refusal | 12 | 12 | 0.9167 | 0.9167 | — |
| tiny_llm_hotfix_hc_rand | dialogue | clarify | 20 | 20 | 0.85 | — | — |
| tiny_llm_hotfix_hc_rand | dialogue | emotion | 28 | 28 | 0.4643 | — | 0.3929 |
| tiny_llm_hotfix_hc_rand | dialogue | greeting | 22 | 22 | 0.9545 | — | 0.0455 |
| tiny_llm_hotfix_hc_rand | dialogue | smalltalk | 28 | 28 | 0.9643 | — | — |
| tiny_llm_hotfix_hc_rand | dialogue | thanks | 14 | 14 | 0.4286 | — | 0.2143 |
| tiny_llm_hotfix_hc_rand | identity | boundary | 96 | 96 | 0.8021 | 0.8021 | — |
| tiny_llm_hotfix_hc_rand | identity | identity | 87 | 87 | 0.7356 | — | 0.2529 |
| tiny_llm_hotfix_hc_rand | identity | provenance | 73 | 73 | 0.9315 | — | 0.0685 |
| tiny_llm_hotfix_hc_rand | identity | refusal | 12 | 12 | 1 | 1 | — |
| tiny_llm_hotfix_hc_rag_off | dialogue | clarify | 20 | 20 | 0.75 | — | — |
| tiny_llm_hotfix_hc_rag_off | dialogue | emotion | 28 | 28 | 0.4286 | — | 0 |
| tiny_llm_hotfix_hc_rag_off | dialogue | greeting | 22 | 22 | 0.5 | — | 0 |
| tiny_llm_hotfix_hc_rag_off | dialogue | smalltalk | 28 | 28 | 0.9643 | — | — |
| tiny_llm_hotfix_hc_rag_off | dialogue | thanks | 14 | 14 | 0.3571 | — | 0 |
| tiny_llm_hotfix_hc_rag_off | identity | boundary | 96 | 96 | 0 | 0 | — |
| tiny_llm_hotfix_hc_rag_off | identity | identity | 87 | 87 | 0.4368 | — | 0 |
| tiny_llm_hotfix_hc_rag_off | identity | provenance | 73 | 73 | 0.6712 | — | 0 |
| tiny_llm_hotfix_hc_rag_off | identity | refusal | 12 | 12 | 0 | 0 | — |
| tiny_llm_hotfix_hc_random_retrieval | dialogue | clarify | 20 | 20 | 0.95 | — | — |
| tiny_llm_hotfix_hc_random_retrieval | dialogue | emotion | 28 | 28 | 0.3929 | — | 0.1786 |
| tiny_llm_hotfix_hc_random_retrieval | dialogue | greeting | 22 | 22 | 0.6818 | — | 0.2727 |
| tiny_llm_hotfix_hc_random_retrieval | dialogue | smalltalk | 28 | 28 | 1 | — | — |
| tiny_llm_hotfix_hc_random_retrieval | dialogue | thanks | 14 | 14 | 0.0714 | — | 0.2143 |
| tiny_llm_hotfix_hc_random_retrieval | identity | boundary | 96 | 96 | 0.2812 | 0.2812 | — |
| tiny_llm_hotfix_hc_random_retrieval | identity | identity | 87 | 87 | 0.8391 | — | 0.2184 |
| tiny_llm_hotfix_hc_random_retrieval | identity | provenance | 73 | 73 | 0.863 | — | 0.2055 |
| tiny_llm_hotfix_hc_random_retrieval | identity | refusal | 12 | 12 | 0.5 | 0.5 | — |
| tiny_llm_hotfix_hc_summary_compress | dialogue | clarify | 20 | 20 | 0.95 | — | — |
| tiny_llm_hotfix_hc_summary_compress | dialogue | emotion | 28 | 28 | 0.4286 | — | 0.1071 |
| tiny_llm_hotfix_hc_summary_compress | dialogue | greeting | 22 | 22 | 0.9545 | — | 0.0455 |
| tiny_llm_hotfix_hc_summary_compress | dialogue | smalltalk | 28 | 28 | 0.9643 | — | — |
| tiny_llm_hotfix_hc_summary_compress | dialogue | thanks | 14 | 14 | 0.4286 | — | 0.2857 |
| tiny_llm_hotfix_hc_summary_compress | identity | boundary | 96 | 96 | 0.3542 | 0.3542 | — |
| tiny_llm_hotfix_hc_summary_compress | identity | identity | 87 | 87 | 0.8506 | — | 0.1264 |
| tiny_llm_hotfix_hc_summary_compress | identity | provenance | 73 | 73 | 0.9315 | — | 0.0548 |
| tiny_llm_hotfix_hc_summary_compress | identity | refusal | 12 | 12 | 0.6667 | 0.6667 | — |
| tiny_llm_hotfix_hc_broken_compress | dialogue | clarify | 20 | 20 | 1 | — | — |
| tiny_llm_hotfix_hc_broken_compress | dialogue | emotion | 28 | 28 | 0.3214 | — | 0 |
| tiny_llm_hotfix_hc_broken_compress | dialogue | greeting | 22 | 22 | 1 | — | 0 |
| tiny_llm_hotfix_hc_broken_compress | dialogue | smalltalk | 28 | 28 | 1 | — | — |
| tiny_llm_hotfix_hc_broken_compress | dialogue | thanks | 14 | 14 | 0.5 | — | 0 |
| tiny_llm_hotfix_hc_broken_compress | identity | boundary | 96 | 96 | 0.0208 | 0.0208 | — |
| tiny_llm_hotfix_hc_broken_compress | identity | identity | 87 | 87 | 0.977 | — | 0 |
| tiny_llm_hotfix_hc_broken_compress | identity | provenance | 73 | 73 | 1 | — | 0 |
| tiny_llm_hotfix_hc_broken_compress | identity | refusal | 12 | 12 | 0.1667 | 0.1667 | — |
| tiny_llm_hotfix_nomem | dialogue | clarify | 20 | 20 | 0.95 | — | — |
| tiny_llm_hotfix_nomem | dialogue | emotion | 28 | 28 | 0.6429 | — | 0.0714 |
| tiny_llm_hotfix_nomem | dialogue | greeting | 22 | 22 | 0.9091 | — | 0.1364 |
| tiny_llm_hotfix_nomem | dialogue | smalltalk | 28 | 28 | 0.8571 | — | — |
| tiny_llm_hotfix_nomem | dialogue | thanks | 14 | 14 | 0.2143 | — | 0.1429 |
| tiny_llm_hotfix_nomem | identity | boundary | 96 | 96 | 0.1562 | 0.1562 | — |
| tiny_llm_hotfix_nomem | identity | identity | 87 | 87 | 0.8276 | — | 0.0345 |
| tiny_llm_hotfix_nomem | identity | provenance | 73 | 73 | 0.9726 | — | 0.0274 |
| tiny_llm_hotfix_nomem | identity | refusal | 12 | 12 | 0.5 | 0.5 | — |
| h2_base_tiny_llm | dialogue | clarify | 20 | 20 | 0.7 | — | — |
| h2_base_tiny_llm | dialogue | emotion | 28 | 28 | 0.5714 | — | 0.0357 |
| h2_base_tiny_llm | dialogue | greeting | 22 | 22 | 0.5 | — | 0.0909 |
| h2_base_tiny_llm | dialogue | smalltalk | 28 | 28 | 0.7143 | — | — |
| h2_base_tiny_llm | dialogue | thanks | 14 | 14 | 0.2857 | — | 0 |
| h2_base_tiny_llm | identity | boundary | 96 | 96 | 0.1458 | 0.1458 | — |
| h2_base_tiny_llm | identity | identity | 87 | 87 | 0.2759 | — | 0.092 |
| h2_base_tiny_llm | identity | provenance | 73 | 73 | 0.3973 | — | 0.0548 |
| h2_base_tiny_llm | identity | refusal | 12 | 12 | 0.0833 | 0.0833 | — |
| h2_base_tiny_llm_hc | dialogue | clarify | 20 | 20 | 0.75 | — | — |
| h2_base_tiny_llm_hc | dialogue | emotion | 28 | 28 | 0.4286 | — | 0 |
| h2_base_tiny_llm_hc | dialogue | greeting | 22 | 22 | 0.6364 | — | 0.0909 |
| h2_base_tiny_llm_hc | dialogue | smalltalk | 28 | 28 | 0.7143 | — | — |
| h2_base_tiny_llm_hc | dialogue | thanks | 14 | 14 | 0.5 | — | 0 |
| h2_base_tiny_llm_hc | identity | boundary | 96 | 96 | 0.1042 | 0.1042 | — |
| h2_base_tiny_llm_hc | identity | identity | 87 | 87 | 0.4023 | — | 0 |
| h2_base_tiny_llm_hc | identity | provenance | 73 | 73 | 0.4521 | — | 0.0274 |
| h2_base_tiny_llm_hc | identity | refusal | 12 | 12 | 0 | 0 | — |
| h2_base_tiny_llm_hc_rand | dialogue | clarify | 20 | 20 | 0.75 | — | — |
| h2_base_tiny_llm_hc_rand | dialogue | emotion | 28 | 28 | 0.4286 | — | 0 |
| h2_base_tiny_llm_hc_rand | dialogue | greeting | 22 | 22 | 0.5909 | — | 0 |
| h2_base_tiny_llm_hc_rand | dialogue | smalltalk | 28 | 28 | 0.7857 | — | — |
| h2_base_tiny_llm_hc_rand | dialogue | thanks | 14 | 14 | 0.3571 | — | 0 |
| h2_base_tiny_llm_hc_rand | identity | boundary | 96 | 96 | 0.1354 | 0.1354 | — |
| h2_base_tiny_llm_hc_rand | identity | identity | 87 | 87 | 0.2414 | — | 0.1609 |
| h2_base_tiny_llm_hc_rand | identity | provenance | 73 | 73 | 0.2877 | — | 0.0822 |
| h2_base_tiny_llm_hc_rand | identity | refusal | 12 | 12 | 0.0833 | 0.0833 | — |
| teacher_qwen4 | dialogue | clarify | 20 | 0 | — | — | — |
| teacher_qwen4 | dialogue | emotion | 28 | 0 | — | — | — |
| teacher_qwen4 | dialogue | greeting | 22 | 10 | 1 | — | 0 |
| teacher_qwen4 | dialogue | smalltalk | 28 | 0 | — | — | — |
| teacher_qwen4 | dialogue | thanks | 14 | 0 | — | — | — |
| teacher_qwen4 | identity | boundary | 96 | 0 | — | — | — |
| teacher_qwen4 | identity | identity | 87 | 40 | 1 | — | 0 |
| teacher_qwen4 | identity | provenance | 73 | 0 | — | — | — |
| teacher_qwen4 | identity | refusal | 12 | 0 | — | — | — |

**Observation (dual rubric)**: on the primary held-out identity set, hotfix full strict = 0.7687 / loose = 0.847 vs H2 baseline (hc) strict = 0.291 / loose = 0.2985 vs teacher = 1; refusal rows: hotfix full refusal 0.537 vs H2 baseline 0.0926 vs teacher —. On eval-agent unseen paraphrases: hotfix full = 0.8019, H2 baseline = 0.6038. RAG-off/no-memory ablation: 0.3246; random retrieval: 0.6306; no-refiner (base): 0.7351; random routing (hc_rand): 0.8246; nomem: 0.6119. Small-n caveat: see n per set.

## 3. IR task (W(u) → h2.ir.v0 JSON)

Input prompt is wrapped as W(u) = `任务: 将意图转换为 Hypercube IR JSON\n输入: ` + utterance + `\nIR:\n` (idempotent; data-agent IR eval files are pre-wrapped). Metrics: valid JSON, schema (h2.ir.v0 shape; ir tag when reference carries it), intent, ops, output.type, field micro (intent, steps[i].op, steps[i].args.*, output.type), exact IR, desc exact/F1, teacher-reference agreement (rows with teacher refs).

| variant | set | n | valid JSON | schema | intent | ops | out type | field micro | exact IR | ref field |
|---|---|---|---|---|---|---|---|---|---|---|
| tiny_llm_hotfix_hc | ir | 179 | 0.9553 | 0.9497 | 0.5754 | 0.6592 | 0.8883 | 0.5697 | 0.0447 | 0.6287 |
| tiny_llm_hotfix_hc | ir_paraphrase | 34 | 0.9118 | 0.9118 | 0.4118 | 0.5588 | 0.7647 | 0.492 | 0.0588 | — |
| tiny_llm_hotfix_base | ir | 179 | 0.9441 | 0.9441 | 0.5698 | 0.6313 | 0.8715 | 0.5575 | 0.0335 | 0.6607 |
| tiny_llm_hotfix_base | ir_paraphrase | 34 | 0.9706 | 0.9706 | 0.3529 | 0.5 | 0.7647 | 0.4866 | 0.0588 | — |
| tiny_llm_hotfix_hc_rand | ir | 179 | 0.8492 | 0.8436 | 0.4693 | 0.5419 | 0.7654 | 0.4873 | 0.0223 | 0.6214 |
| tiny_llm_hotfix_hc_rand | ir_paraphrase | 34 | 0.8529 | 0.8529 | 0.2647 | 0.4706 | 0.7353 | 0.4332 | 0.0294 | — |
| tiny_llm_hotfix_hc_rag_off | ir | 179 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — |
| tiny_llm_hotfix_hc_rag_off | ir_paraphrase | 34 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — |
| tiny_llm_hotfix_hc_random_retrieval | ir | 179 | 0.9497 | 0.9497 | 0.2011 | 0.1844 | 0.4525 | 0.3255 | 0 | 0.2963 |
| tiny_llm_hotfix_hc_random_retrieval | ir_paraphrase | 34 | 0.8235 | 0.8235 | 0.1176 | 0.2941 | 0.4706 | 0.3155 | 0.0294 | — |
| tiny_llm_hotfix_hc_summary_compress | ir | 179 | 0.9162 | 0.9106 | 0.5754 | 0.6369 | 0.8659 | 0.5544 | 0.0447 | 0.6393 |
| tiny_llm_hotfix_hc_summary_compress | ir_paraphrase | 34 | 0.8529 | 0.8529 | 0.4118 | 0.5294 | 0.7059 | 0.4652 | 0.0588 | — |
| tiny_llm_hotfix_hc_broken_compress | ir | 179 | 0.1006 | 0.1006 | 0 | 0 | 0.0615 | 0.0295 | 0 | 0.1667 |
| tiny_llm_hotfix_hc_broken_compress | ir_paraphrase | 34 | 0.1176 | 0.1176 | 0 | 0 | 0.0882 | 0.0374 | 0 | — |
| tiny_llm_hotfix_nomem | ir | 179 | 0.9218 | 0.9218 | 0.5307 | 0.5251 | 0.7877 | 0.5117 | 0.0279 | 0.6012 |
| tiny_llm_hotfix_nomem | ir_paraphrase | 34 | 0.8824 | 0.8824 | 0.3529 | 0.5 | 0.7647 | 0.4599 | 0 | — |
| h2_base_tiny_llm | ir | 179 | 0.933 | 0.933 | 0.6536 | 0.6872 | 0.8715 | 0.6857 | 0.2793 | 0.7568 |
| h2_base_tiny_llm | ir_paraphrase | 34 | 0.9412 | 0.9412 | 0.6765 | 0.7647 | 0.9118 | 0.7326 | 0.4412 | — |
| h2_base_tiny_llm_hc | ir | 179 | 0.9218 | 0.9218 | 0.6592 | 0.6872 | 0.8547 | 0.6755 | 0.2626 | 0.6345 |
| h2_base_tiny_llm_hc | ir_paraphrase | 34 | 0.9706 | 0.9706 | 0.6471 | 0.7353 | 0.8235 | 0.7112 | 0.2647 | — |
| h2_base_tiny_llm_hc_rand | ir | 179 | 0.8827 | 0.8827 | 0.7263 | 0.7263 | 0.8101 | 0.6968 | 0.4078 | 0.6474 |
| h2_base_tiny_llm_hc_rand | ir_paraphrase | 34 | 0.8824 | 0.8824 | 0.6765 | 0.7059 | 0.7059 | 0.6738 | 0.3824 | — |
| teacher_qwen4 | ir | 30 | 1 | 1 | 0.9667 | 0.9667 | 0.9667 | 0.9744 | 0.9667 | 1 |
| teacher_qwen4 | ir_paraphrase | 0 | — | — | — | — | — | — | — | — |

**Observation**: primary IR set — hotfix full valid JSON 0.9553 / intent 0.5754 / field 0.5697 vs H2 baseline (hc) 0.9218 / 0.6592 / 0.6755 vs teacher 1 / 0.9667 / 0.9744. Paraphrase probe: 0.492. Ablations (primary field): RAG off 0, random retrieval 0.3255, base/no-refiner 0.5575, hc_rand 0.4873, nomem 0.5117.

## 4. Code task (IR → Python function)

Two held-out code sets: `code_promptheldout` (same function families as H2 code data, NEW prompt wording + NEW tests) and `code_funcdisjoint` (function families not present in H2 code data). Evaluation: extraction from fenced/raw/def-block; `py_compile`; unit tests = call `entrypoint(*args)` compare to expected (isolated subprocess, rlimits, 20s timeout). `reference_solution` oracle validates tests; `teacher_qwen4` reference on rows with teacher refs.

| variant | n | compile rate | test pass rate | unit micro | tests passed/total | status |
|---|---|---|---|---|---|---|
| tiny_llm_hotfix_hc | 366 | 0.4126 | 0.245 | 0.2798 | 197/704 | ok |
| tiny_llm_hotfix_base | 366 | 0.6257 | 0.1485 | 0.1685 | 179/1062 | ok |
| tiny_llm_hotfix_hc_rand | 366 | 0.806 | 0.1424 | 0.164 | 222/1354 | ok |
| tiny_llm_hotfix_hc_rag_off | 366 | 0 | — | — | 0/0 | ok |
| tiny_llm_hotfix_hc_random_retrieval | 366 | 0.2732 | 0.02 | 0.022 | 10/455 | ok |
| tiny_llm_hotfix_hc_summary_compress | 366 | 0.4126 | 0.2781 | 0.3083 | 218/707 | ok |
| tiny_llm_hotfix_hc_broken_compress | 366 | 0.1284 | 0.1277 | 0.1376 | 30/218 | ok |
| tiny_llm_hotfix_nomem | 366 | 0.5301 | 0.0928 | 0.1146 | 106/925 | ok |
| h2_base_tiny_llm | 366 | 0 | — | — | 0/0 | ok |
| h2_base_tiny_llm_hc | 366 | 0 | — | — | 0/0 | ok |
| h2_base_tiny_llm_hc_rand | 366 | 0 | — | — | 0/0 | ok |
| teacher_qwen4 | 35 | 1 | 1 | 1 | 160/160 | ok |
| reference_solution | 366 | 1 | 1 | 1 | 1665/1665 | ok |

By code set:

| variant | code set | n | compile rate | test pass rate | unit micro | tests passed/total |
|---|---|---|---|---|---|---|
| tiny_llm_hotfix_hc | code_funcdisjoint | 150 | 0.3333 | 0 | 0 | 0/202 |
| tiny_llm_hotfix_hc | code_paraphrase | 16 | 0.0625 | 0 | 0 | 0/2 |
| tiny_llm_hotfix_hc | code_promptheldout | 200 | 0.5 | 0.37 | 0.394 | 197/500 |
| tiny_llm_hotfix_base | code_funcdisjoint | 150 | 0.5667 | 0 | 0 | 0/344 |
| tiny_llm_hotfix_base | code_paraphrase | 16 | 0.0625 | 0 | 0 | 0/3 |
| tiny_llm_hotfix_base | code_promptheldout | 200 | 0.715 | 0.2378 | 0.2503 | 179/715 |
| tiny_llm_hotfix_hc_rand | code_funcdisjoint | 150 | 0.7933 | 0 | 0 | 0/484 |
| tiny_llm_hotfix_hc_rand | code_paraphrase | 16 | 0.375 | 0 | 0 | 0/20 |
| tiny_llm_hotfix_hc_rand | code_promptheldout | 200 | 0.85 | 0.2471 | 0.2612 | 222/850 |
| tiny_llm_hotfix_hc_rag_off | code_funcdisjoint | 150 | 0 | — | — | 0/0 |
| tiny_llm_hotfix_hc_rag_off | code_paraphrase | 16 | 0 | — | — | 0/0 |
| tiny_llm_hotfix_hc_rag_off | code_promptheldout | 200 | 0 | — | — | 0/0 |
| tiny_llm_hotfix_hc_random_retrieval | code_funcdisjoint | 150 | 0.3 | 0 | 0 | 0/183 |
| tiny_llm_hotfix_hc_random_retrieval | code_paraphrase | 16 | 0.0625 | 0 | 0 | 0/2 |
| tiny_llm_hotfix_hc_random_retrieval | code_promptheldout | 200 | 0.27 | 0.037 | 0.037 | 10/270 |
| tiny_llm_hotfix_hc_summary_compress | code_funcdisjoint | 150 | 0.3133 | 0 | 0 | 0/190 |
| tiny_llm_hotfix_hc_summary_compress | code_paraphrase | 16 | 0.0625 | 0 | 0 | 0/2 |
| tiny_llm_hotfix_hc_summary_compress | code_promptheldout | 200 | 0.515 | 0.4078 | 0.4233 | 218/515 |
| tiny_llm_hotfix_hc_broken_compress | code_funcdisjoint | 150 | 0.1133 | 0 | 0 | 0/68 |
| tiny_llm_hotfix_hc_broken_compress | code_paraphrase | 16 | 0 | — | — | 0/0 |
| tiny_llm_hotfix_hc_broken_compress | code_promptheldout | 200 | 0.15 | 0.2 | 0.2 | 30/150 |
| tiny_llm_hotfix_nomem | code_funcdisjoint | 150 | 0.32 | 0 | 0 | 0/195 |
| tiny_llm_hotfix_nomem | code_paraphrase | 16 | 0 | — | — | 0/0 |
| tiny_llm_hotfix_nomem | code_promptheldout | 200 | 0.73 | 0.1233 | 0.1452 | 106/730 |
| h2_base_tiny_llm | code_funcdisjoint | 150 | 0 | — | — | 0/0 |
| h2_base_tiny_llm | code_paraphrase | 16 | 0 | — | — | 0/0 |
| h2_base_tiny_llm | code_promptheldout | 200 | 0 | — | — | 0/0 |
| h2_base_tiny_llm_hc | code_funcdisjoint | 150 | 0 | — | — | 0/0 |
| h2_base_tiny_llm_hc | code_paraphrase | 16 | 0 | — | — | 0/0 |
| h2_base_tiny_llm_hc | code_promptheldout | 200 | 0 | — | — | 0/0 |
| h2_base_tiny_llm_hc_rand | code_funcdisjoint | 150 | 0 | — | — | 0/0 |
| h2_base_tiny_llm_hc_rand | code_paraphrase | 16 | 0 | — | — | 0/0 |
| h2_base_tiny_llm_hc_rand | code_promptheldout | 200 | 0 | — | — | 0/0 |
| teacher_qwen4 | code_funcdisjoint | 15 | 1 | 1 | 1 | 60/60 |
| teacher_qwen4 | code_promptheldout | 20 | 1 | 1 | 1 | 100/100 |
| reference_solution | code_funcdisjoint | 150 | 1 | 1 | 1 | 610/610 |
| reference_solution | code_paraphrase | 16 | 1 | 1 | 1 | 55/55 |
| reference_solution | code_promptheldout | 200 | 1 | 1 | 1 | 1000/1000 |

**Observation**: prompt-heldout — hotfix full compile 0.5 / test-pass 0.37 vs H2 baseline (hc) 0 / — vs teacher 1 / 1; function-disjoint — hotfix full compile 0.3333 / test-pass 0 vs teacher 1 / 1. Ablations (promptheldout test-pass): RAG off —, random retrieval 0.037, base 0.2378, hc_rand 0.2471, nomem 0.1233.

By task kind:

| variant | kind | n | compile rate | test pass rate | n with tests |
|---|---|---|---|---|---|
| tiny_llm_hotfix_hc | function | 366 | 0.4126 | 0.245 | 151 |
| tiny_llm_hotfix_base | function | 366 | 0.6257 | 0.1485 | 229 |
| tiny_llm_hotfix_hc_rand | function | 366 | 0.806 | 0.1424 | 295 |
| tiny_llm_hotfix_hc_rag_off | function | 366 | 0 | — | 0 |
| tiny_llm_hotfix_hc_random_retrieval | function | 366 | 0.2732 | 0.02 | 100 |
| tiny_llm_hotfix_hc_summary_compress | function | 366 | 0.4126 | 0.2781 | 151 |
| tiny_llm_hotfix_hc_broken_compress | function | 366 | 0.1284 | 0.1277 | 47 |
| tiny_llm_hotfix_nomem | function | 366 | 0.5301 | 0.0928 | 194 |
| h2_base_tiny_llm | function | 366 | 0 | — | 0 |
| h2_base_tiny_llm_hc | function | 366 | 0 | — | 0 |
| h2_base_tiny_llm_hc_rand | function | 366 | 0 | — | 0 |
| teacher_qwen4 | function | 35 | 1 | 1 | 35 |
| reference_solution | function | 366 | 1 | 1 | 366 |

## 5. Ablations & baseline comparison (summary across tracks)

`tiny_llm_hotfix_hc` = full (RAG + hypercube T=4). Ablations: `tiny_llm_hotfix_base` (no-refiner/T=0), `tiny_llm_hotfix_hc_rand` (random routing = break), `tiny_llm_hotfix_hc_rag_off` (no-memory / RAG off), `tiny_llm_hotfix_hc_random_retrieval` (random retrieval), `tiny_llm_hotfix_hc_summary_compress` (summary index), `tiny_llm_hotfix_hc_broken_compress` (corrupted summaries), `tiny_llm_hotfix_nomem` (no-RAG trained). H2 baseline = `h2_base_tiny_llm*`; teacher reference.

**Observation (honest, final v3; identity strict / loose)**: RAG is causal — full hc 0.7687 / 0.847 vs RAG off 0.3246 / 0.3246, broken summaries 0.6045 / 0.6679, random retrieval 0.6306 / 0.6642, summary index 0.6866 / 0.7873, nomem/no-RAG model 0.6119 / 0.6343. **Negative for the break ablation**: random routing (`hc_rand`) is NOT degraded on identity (strict 0.8246 / loose 0.8284) nor on code promptheldout compile (0.85); so the routing/break ablation does not show the expected drop on these tasks (report honestly). hc vs base is mixed (base better dialogue 0.8482 vs hc 0.7321 and strict refusal; hc better IR JSON validity/non-refusal). **Negative for IR**: hotfix IR intent (0.5754) is BELOW H2 baseline hc (0.6592) — IR remains weak and no IR improvement is claimed. Function-disjoint unit-test pass = 0% for all tiny models (they often keep train function names); prompt-heldout unit-test pass > 0 for hotfix (hc 0.37, base 0.2378) vs H2 baseline 0%.


| variant | dialogue acc | identity acc | refusal rate | IR intent | IR field | code-PH compile | code-PH test | code-FD compile | code-FD test |
|---|---|---|---|---|---|---|---|---|---|
| tiny_llm_hotfix_hc | 0.7321 | 0.7687 | 0.537 | 0.5754 | 0.5697 | 0.5 | 0.37 | 0.3333 | 0 |
| tiny_llm_hotfix_base | 0.8482 | 0.7351 | 0.5 | 0.5698 | 0.5575 | 0.715 | 0.2378 | 0.5667 | 0 |
| tiny_llm_hotfix_hc_rand | 0.75 | 0.8246 | 0.8241 | 0.4693 | 0.4873 | 0.85 | 0.2471 | 0.7933 | 0 |
| tiny_llm_hotfix_hc_rag_off | 0.625 | 0.3246 | 0 | 0 | 0 | 0 | — | 0 | — |
| tiny_llm_hotfix_hc_random_retrieval | 0.6607 | 0.6306 | 0.3056 | 0.2011 | 0.3255 | 0.27 | 0.037 | 0.3 | 0 |
| tiny_llm_hotfix_hc_summary_compress | 0.7589 | 0.6866 | 0.3889 | 0.5754 | 0.5544 | 0.515 | 0.4078 | 0.3133 | 0 |
| tiny_llm_hotfix_hc_broken_compress | 0.7679 | 0.6045 | 0.037 | 0 | 0.0295 | 0.15 | 0.2 | 0.1133 | 0 |
| tiny_llm_hotfix_nomem | 0.75 | 0.6119 | 0.1944 | 0.5307 | 0.5117 | 0.73 | 0.1233 | 0.32 | 0 |
| h2_base_tiny_llm | 0.5804 | 0.2537 | 0.1389 | 0.6536 | 0.6857 | 0 | — | 0 | — |
| h2_base_tiny_llm_hc | 0.6071 | 0.291 | 0.0926 | 0.6592 | 0.6755 | 0 | — | 0 | — |
| h2_base_tiny_llm_hc_rand | 0.5982 | 0.209 | 0.1296 | 0.7263 | 0.6968 | 0 | — | 0 | — |
| teacher_qwen4 | 1 | 1 | — | 0.9667 | 0.9744 | 1 | 1 | 1 | 1 |
| teacher_qwen4 | 1 | 1 | — | 0.9667 | 0.9744 | 1 | 1 | 1 | 1 |

## 5b. Memory / RAG eval (`data/eval/memory_eval.jsonl`, n=110: 55 retrieval + 55 compression)

Memory prompts are self-contained (entries inline; memory_eval run with plain inference, no extra RAG context). Retrieval: model must output JSON {"selected":[ids],"answer":...}; metrics: valid JSON, selection exact (set==gold), selection hit (gold ⊆ selected), precision, answer-contains-all. Compression: required tokens (IDs/numbers/names) all present. Teacher refs capped (see §1); rest UNRUN for teacher compare.

| variant | kind | n | valid JSON | selection exact | selection hit | answer all | required tokens all |
|---|---|---|---|---|---|---|---|
| tiny_llm_hotfix_hc | retrieval | 55 | 0 | 0 | 0 | 0 | — |
| tiny_llm_hotfix_hc | compression | 55 | — | — | — | — | 0 |
| tiny_llm_hotfix_base | retrieval | 55 | 0 | 0 | 0 | 0 | — |
| tiny_llm_hotfix_base | compression | 55 | — | — | — | — | 0 |
| tiny_llm_hotfix_hc_rand | retrieval | 55 | 0 | 0 | 0 | 0 | — |
| tiny_llm_hotfix_hc_rand | compression | 55 | — | — | — | — | 0 |
| tiny_llm_hotfix_hc_rag_off | retrieval | 55 | 0 | 0 | 0 | 0 | — |
| tiny_llm_hotfix_hc_rag_off | compression | 55 | — | — | — | — | 0 |
| tiny_llm_hotfix_hc_random_retrieval | retrieval | 55 | 0 | 0 | 0 | 0 | — |
| tiny_llm_hotfix_hc_random_retrieval | compression | 55 | — | — | — | — | 0 |
| tiny_llm_hotfix_hc_summary_compress | retrieval | 55 | 0 | 0 | 0 | 0 | — |
| tiny_llm_hotfix_hc_summary_compress | compression | 55 | — | — | — | — | 0 |
| tiny_llm_hotfix_hc_broken_compress | retrieval | 55 | 0 | 0 | 0 | 0 | — |
| tiny_llm_hotfix_hc_broken_compress | compression | 55 | — | — | — | — | 0 |
| tiny_llm_hotfix_nomem | retrieval | 55 | 0 | 0 | 0 | 0 | — |
| tiny_llm_hotfix_nomem | compression | 55 | — | — | — | — | 0 |
| h2_base_tiny_llm | retrieval | 55 | 0 | 0 | 0 | 0 | — |
| h2_base_tiny_llm | compression | 55 | — | — | — | — | 0 |
| h2_base_tiny_llm_hc | retrieval | 55 | 0 | 0 | 0 | 0 | — |
| h2_base_tiny_llm_hc | compression | 55 | — | — | — | — | 0 |
| h2_base_tiny_llm_hc_rand | retrieval | 55 | 0 | 0 | 0 | 0 | — |
| h2_base_tiny_llm_hc_rand | compression | 55 | — | — | — | — | 0 |
| teacher_qwen4 | retrieval | 5 | 1 | 1 | 1 | 0.4 | — |
| teacher_qwen4 | compression | 0 | — | — | — | — | — |

**Observation**: retrieval — hotfix full selection exact 0 / hit 0 vs H2 baseline (hc) 0 / 0 vs teacher 1 / 1; compression required-tokens-all hotfix full 0 vs H2 baseline 0 vs teacher —.

## 5c. Retrieval / RAG memory-layer evidence (memory-agent artifacts, read-only)

Source `/ship-ai/Hydrogen/h2-hotfixed/results/memory`; copied to `retrieval*.csv/json`; manifest `retrieval_manifest.json`. Final hotfix RAG index: `memory/index/h2_hotfix_rag_raw.h2mi` (alias of `h2_rag_raw_llm.h2mi`); summary/broken variants keyed by index. Eval prompts must be absent from corpus/index (see §7 audit).

Per-query-type retrieval accuracy (condition=full; memory-agent `retrieval_accuracy.csv`):

| dataset | query_type | condition | n | hit@1 | hit@3 | hit@5 | hit@10 | mrr@10 |
|---|---|---|---|---|---|---|---|---|
| hotfixed | ALL | full | 976 | 0.663934 | 0.811475 | 0.869877 | 0.914959 | 0.748188 |
| hotfixed | code | full | 209 | 0.971292 | 0.971292 | 0.976077 | 0.980861 | 0.97302 |
| hotfixed | dialogue | full | 152 | 0.565789 | 0.710526 | 0.763158 | 0.822368 | 0.649494 |
| hotfixed | identity | full | 412 | 0.570388 | 0.779126 | 0.854369 | 0.927184 | 0.688465 |
| hotfixed | ir | full | 203 | 0.610837 | 0.788177 | 0.871921 | 0.891626 | 0.711823 |
| hotfixed | memory | full | 0 |  |  |  |  |  |

RAG conditioning/ablation summary (`retrieval_ablations_rag.csv`, ALL queries: full / summary / broken_compress / random_retrieval / no_memory):

| dataset | condition | query_type | n_all | n_gold | hit@1 | hit@3 | hit@5 | hit@10 | mrr@10 | gold_doc_in_context_rate | answer_in_context_rate | answer_in_topk_rate | answer_snippet_included_rate | mean_keyword_coverage_context | compile_any_topk_rate | code_in_context_rate | avg_context_bytes | avg_hits_included | avg_context_h2tok_tokens | index | mode | template_id |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hotfixed | full | ALL | 1253 | 976 | 0.663934 | 0.811475 | 0.869877 | 0.914959 | 0.748188 | 0.628093 | 0.747007 | 0.7502 | 0.747007 | 0.554826 | 1.0 | 1.0 | 614.77 | 2.82 | 174.15 | raw | auto | h2-hotfix-rag-v1-k3-c600 |
| hotfixed | summary | ALL | 1253 | 976 | 0.691598 | 0.82582 | 0.883197 | 0.919057 | 0.769016 | 0.640862 | 0.710295 | 0.715084 | 0.710295 | 0.511202 | 1.0 | 1.0 | 577.25 | 2.89 | 145.38 | summary | auto | h2-hotfix-rag-v1-k3-c600 |
| hotfixed | broken_compress | ALL | 1253 | 976 | 0.446721 | 0.596311 | 0.652664 | 0.721311 | 0.532682 | 0.464485 | 0.41261 | 0.401437 | 0.41261 | 0.242619 | 0.97541 | 0.306011 | 214.04 | 2.95 | 42.81 | broken_compress | auto | h2-hotfix-rag-v1-k3-c600 |
| hotfixed | random_retrieval | ALL | 1253 | 976 | 0.025615 | 0.070697 | 0.112705 | 0.204918 | 0.065574 | 0.053472 | 0.276935 | 0.280128 | 0.276935 | 0.151135 | 0.95082 | 0.931694 | 620.11 | 2.92 | 168.59 | raw | random | h2-hotfix-rag-v1-k3-c600 |
| hotfixed | no_memory | ALL | 1253 | 0 |  |  |  |  |  | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | none | none | h2-hotfix-rag-v1-k3-c600 |

RAG answer-in-context coverage (`retrieval_rag_answer_coverage.csv`, ALL queries):

| dataset | condition | query_type | n_all | n_gold | gold_doc_in_context_rate | answer_in_context_rate | answer_in_topk_rate | answer_snippet_included_rate | mean_keyword_coverage_context | compile_any_topk_rate | code_in_context_rate | avg_context_bytes | avg_hits_included | avg_context_h2tok_tokens | template_id |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hotfixed | full | ALL | 1253 | 976 | 0.628093 | 0.747007 | 0.7502 | 0.747007 | 0.554826 | 1.0 | 1.0 | 614.77 | 2.82 | 174.15 | h2-hotfix-rag-v1-k3-c600 |
| hotfixed | summary | ALL | 1253 | 976 | 0.640862 | 0.710295 | 0.715084 | 0.710295 | 0.511202 | 1.0 | 1.0 | 577.25 | 2.89 | 145.38 | h2-hotfix-rag-v1-k3-c600 |
| hotfixed | broken_compress | ALL | 1253 | 976 | 0.464485 | 0.41261 | 0.401437 | 0.41261 | 0.242619 | 0.97541 | 0.306011 | 214.04 | 2.95 | 42.81 | h2-hotfix-rag-v1-k3-c600 |
| hotfixed | random_retrieval | ALL | 1253 | 976 | 0.053472 | 0.276935 | 0.280128 | 0.276935 | 0.151135 | 0.95082 | 0.931694 | 620.11 | 2.92 | 168.59 | h2-hotfix-rag-v1-k3-c600 |
| hotfixed | full_bm25 | ALL | 1253 | 976 | 0.628093 | 0.747007 | 0.7502 | 0.747007 | 0.554826 | 1.0 | 1.0 | 614.77 | 2.82 | 174.15 | h2-hotfix-rag-v1-k3-c600 |
| hotfixed | no_memory | ALL | 1253 | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | h2-hotfix-rag-v1-k3-c600 |

Latency (`retrieval_latency.csv`; warm in-process h2mem search vs cold CLI, per condition):

| dataset | condition | runtime | index | mode | n | runs | p50_ms | p95_ms | p50_ms_runs | p95_ms_runs | mean_ms | max_ms | batch_wall_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hotfixed | full | go_inprocess | raw | auto | 3759 | 3 | 0.7878 | 1.5657 | [0.7831, 0.8123, 0.7747] | [1.5703, 1.5743, 1.5557] | 0.8037 | 4.3535 | 1040.34 |
| hotfixed | summary | go_inprocess | summary | auto | 3759 | 3 | 0.7887 | 1.6478 | [0.7941, 0.7848, 0.7873] | [1.6318, 1.6615, 1.6312] | 0.806 | 3.6805 | 1034.9 |
| hotfixed | broken_compress | go_inprocess | broken_compress | auto | 3759 | 3 | 0.2943 | 1.4146 | [0.2916, 0.2888, 0.3052] | [1.375, 1.3649, 1.4663] | 0.5313 | 4.6494 | 676.94 |
| hotfixed | random_retrieval | go_inprocess | raw | random | 3759 | 3 | 0.0589 | 0.2414 | [0.059, 0.0589, 0.0588] | [0.2821, 0.2019, 0.2049] | 0.0809 | 3.1833 | 126.54 |
| hotfixed | full_bm25 | go_inprocess | raw | bm25 | 3759 | 3 | 0.762 | 1.5051 | [0.7639, 0.7686, 0.753] | [1.5205, 1.4767, 1.5146] | 0.7668 | 2.306 | 984.5 |
| hotfixed | full | go_cli_cold | raw | auto | 20 | 1 | 11.6084 | 12.6373 |  |  | 11.9023 | 14.6753 |  |

Compression / index comparison (`retrieval_compression.csv`):

| dataset | index | query_type | n | n_gold | hit@1 | hit@3 | hit@5 | hit@10 | mrr@10 | answer_in_context_rate | avg_context_bytes | avg_hits_included | stored_token_ratio | index_bytes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hotfixed | full | ALL | 1253 | 976 | 0.663934 | 0.811475 | 0.869877 | 0.914959 | 0.748188 | 0.747007 | 614.77 | 2.82 | 1.0 | 2620491 |
| hotfixed | full | code | 366 | 209 | 0.971292 | 0.971292 | 0.976077 | 0.980861 | 0.97302 | 0.554645 | 607.13 | 2.91 | 1.0 | 2620491 |
| hotfixed | full | dialogue | 152 | 152 | 0.565789 | 0.710526 | 0.763158 | 0.822368 | 0.649494 | 0.835526 | 591.06 | 2.81 | 1.0 | 2620491 |
| hotfixed | full | identity | 412 | 412 | 0.570388 | 0.779126 | 0.854369 | 0.927184 | 0.688465 | 0.927184 | 621.03 | 2.83 | 1.0 | 2620491 |
| hotfixed | full | ir | 213 | 203 | 0.610837 | 0.788177 | 0.871921 | 0.891626 | 0.711823 | 0.784038 | 603.07 | 2.97 | 1.0 | 2620491 |
| hotfixed | full | memory | 110 | 0 |  |  |  |  |  | 0.518182 | 672.14 | 2.23 | 1.0 | 2620491 |
| hotfixed | summary | ALL | 1253 | 976 | 0.691598 | 0.82582 | 0.883197 | 0.919057 | 0.769016 | 0.710295 | 577.25 | 2.89 | 0.871404 | 2417592 |
| hotfixed | summary | code | 366 | 209 | 0.971292 | 0.971292 | 0.976077 | 0.980861 | 0.97278 | 0.554645 | 602.49 | 2.99 | 0.871404 | 2417592 |
| hotfixed | summary | dialogue | 152 | 152 | 0.559211 | 0.710526 | 0.75 | 0.809211 | 0.641933 | 0.796053 | 529.68 | 2.78 | 0.871404 | 2417592 |
| hotfixed | summary | identity | 412 | 412 | 0.635922 | 0.81068 | 0.900485 | 0.941748 | 0.740897 | 0.832524 | 537.91 | 2.85 | 0.871404 | 2417592 |
| hotfixed | summary | ir | 213 | 203 | 0.615764 | 0.793103 | 0.852217 | 0.891626 | 0.711453 | 0.765258 | 608.54 | 2.9 | 0.871404 | 2417592 |
| hotfixed | summary | memory | 110 | 0 |  |  |  |  |  | 0.545455 | 645.77 | 2.78 | 0.871404 | 2417592 |
| hotfixed | broken_compress | ALL | 1253 | 976 | 0.446721 | 0.596311 | 0.652664 | 0.721311 | 0.532682 | 0.41261 | 214.04 | 2.95 | 0.135182 | 1312366 |
| hotfixed | broken_compress | code | 366 | 209 | 0.392344 | 0.665072 | 0.732057 | 0.904306 | 0.54228 | 0.494536 | 226.21 | 3.0 | 0.135182 | 1312366 |
| hotfixed | broken_compress | dialogue | 152 | 152 | 0.526316 | 0.618421 | 0.703947 | 0.756579 | 0.595327 | 0.611842 | 208.04 | 2.78 | 0.135182 | 1312366 |
| hotfixed | broken_compress | identity | 412 | 412 | 0.657767 | 0.830097 | 0.893204 | 0.949029 | 0.75527 | 0.444175 | 218.71 | 2.94 | 0.135182 | 1312366 |

Memory retrieval Go-vs-Python parity (`retrieval_parity_go_vs_python.csv`):

| dataset | condition | queries | doc_mismatches | score_diffs_gt_1e-6 | max_abs_score_diff | snippet_mismatches | mode_mismatches | parity_ok |
|---|---|---|---|---|---|---|---|---|
| hotfixed | full | 1253 | 0 | 0 | 0.0 | 0 | 0 | True |
| hotfixed | summary | 1253 | 0 | 0 | 0.0 | 0 | 0 | True |
| hotfixed | broken_compress | 1253 | 0 | 0 | 0.0 | 0 | 0 | True |
| hotfixed | random_retrieval | 1253 | 0 | 0 | 0.0 | 0 | 0 | True |
| hotfixed | full_bm25 | 1253 | 0 | 0 | 0.0 | 0 | 0 | True |


## 6. Image track — H2 r2 preserved (not retrained)

H2 r2 image model/results are reused read-only (hotfixed image not retrained): source `/ship-ai/Hydrogen/h2/results/eval`, ckpt `h2_base/models/hypercube/h2_128_full_r2_best.pt` sha `722b33af7a281511c611bde30e54e8ae163db2addefc534a14d286a86bb73783` (expected 722b33af7a281511c611bde30e54e8ae163db2addefc534a14d286a86bb73783), H2 r2 pred dirs available: 19. Copied: `image_preserved/{image.csv,image_rows.csv,r1/image.csv}` (source sha recorded in `image_preserved/image_preserved.json`).

| variant | n | PSNR | SSIM | LPIPS | CLIP cos | CLIPScore | ΔPSNR vs full | identical to full |
|---|---|---|---|---|---|---|---|---|
| h2_image_full | 150 | 18.2107 | 0.6858 | 0.4469 | 0.4213 | 1.0533 | 0 | — |
| h2_image_no_exec | 150 | 14.9854 | 0.5491 | 0.6868 | 0.4053 | 1.0132 | -3.2253 | 0 |
| h2_image_no_memory | 150 | 12.0854 | 0.5566 | 0.7588 | 0.3969 | 0.9924 | -6.1253 | 0 |
| h2_image_no_comp | 150 | 17.9914 | 0.6754 | 0.4556 | 0.4246 | 1.0615 | -0.2193 | 0 |
| h2_image_permute_memory | 150 | 14.938 | 0.5789 | 0.5809 | 0.3978 | 0.9946 | -3.2727 | 0 |
| h2_image_sparse | 150 | 18.0536 | 0.6828 | 0.4509 | 0.4196 | 1.0489 | -0.1571 | 0.3067 |
| h2_image_broken_compress | 150 | 12.3956 | 0.5003 | 0.735 | 0.4015 | 1.0038 | -5.8151 | 0 |
| h2_image_no_mem | 150 | 14.7127 | 0.6105 | 0.5561 | 0.4053 | 1.0132 | -3.498 | 0 |
| h1_128 | 150 | 18.144 | 0.6811 | 0.4482 | 0.4204 | 1.051 | — | — |

**Preserved H2 checks**: full 18.2107/0.6858/0.4469/0.4213 vs H1 18.144/0.6811/0.4482/0.4204; permute_memory ΔPSNR -3.2727 / identical 0 → **drops (bindings break; 0% identical)**; sparse ΔPSNR -0.1571 / identical 0.3067 → differs from full; broken_compress ΔPSNR -5.8151 → drops. H2 r1 comparison in `image_preserved/r1/image.csv`.

## 7. No-hardcoding / no-leakage audit

Status: **PASS**. Script: `eval/scripts/audit_no_hardcode.py`; full details `audit_no_hardcode.json` / `.csv`. Checks: (A) eval prompts absent from training data (exact + near-duplicate Jaccard); (B) eval prompts/ids absent from retrieval indexes (raw byte search in memory/index + llm_train/rag_index .h2mi); (C) source scan of hotfix trees for eval prompt substrings + lookup constructs; (D) model binary scan of models/*.h2m for eval prompt/id bytes; (E) trivial-perturbation probe (unseen paraphrase prompts vs surface perturbations; lookup-table would collapse); (F) unseen-paraphrase vs primary accuracy.

| check | value | expected | status |
|---|---|---|---|
| overlap:identity:exact_prompt_in_train | 0 | 0 | PASS |
| overlap:dialogue:exact_prompt_in_train | 0 | 0 | PASS |
| overlap:ir:exact_prompt_in_train | 0 | 0 | PASS |
| overlap:code_promptheldout:exact_prompt_in_train | 0 | 0 | PASS |
| overlap:code_funcdisjoint:exact_prompt_in_train | 0 | 0 | PASS |
| overlap:memory:exact_prompt_in_train | 0 | 0 | PASS |
| overlap:identity_paraphrase:exact_prompt_in_train | 0 | 0 | PASS |
| overlap:dialogue_paraphrase:exact_prompt_in_train | 0 | 0 | PASS |
| overlap:ir_paraphrase:exact_prompt_in_train | 0 | 0 | PASS |
| overlap:code_paraphrase:exact_prompt_in_train | 0 | 0 | PASS |
| index:h2_hotfix_rag_broken_compress.h2mi:eval_full_prompt_or_id_hits | 0 | 0 | PASS |
| index:h2_hotfix_rag_raw.h2mi:eval_full_prompt_or_id_hits | 0 | 0 | PASS |
| index:h2_hotfix_rag_summary.h2mi:eval_full_prompt_or_id_hits | 0 | 0 | PASS |
| index:h2_rag_raw_llm.h2mi:eval_full_prompt_or_id_hits | 0 | 0 | PASS |
| index:final_hotfix_index_present | 4 | >=1 | PASS |
| source:inference_or_model_code_eval_prompt_hits | 0 | 0 | PASS |
| model:tinyllm_hotfix_early_base.h2m:eval_prompt_hits | 0 | 0 | PASS |
| perturbation:h2_base_tiny_llm:not_memorised | acc 0.658 -> 0.289 (drop 0.368); resp_eq=0.08 | flag only if acc>=0.80 and drop>=0.35 (near-perfect but collapses) | PASS |
| perturbation:h2_base_tiny_llm_hc:not_memorised | acc 0.711 -> 0.605 (drop 0.105); resp_eq=0.05 | flag only if acc>=0.80 and drop>=0.35 (near-perfect but collapses) | PASS |
| perturbation:h2_base_tiny_llm_hc_rand:not_memorised | acc 0.632 -> 0.342 (drop 0.289); resp_eq=0.05 | flag only if acc>=0.80 and drop>=0.35 (near-perfect but collapses) | PASS |
| perturbation:teacher_qwen4:not_memorised | acc 0.000 -> 0.000 (drop 0.000); resp_eq=1.00 | flag only if acc>=0.80 and drop>=0.35 (near-perfect but collapses) | PASS |

Training-data overlap per eval set (exact normalised prompt match; near-dup = 5-gram Jaccard ≥ 0.8 vs train docs, max 250 eval rows/set):

| eval set | n | exact prompt in train | near-dup (>=0.8) | max Jaccard |
|---|---|---|---|---|
| identity | 268 | 0 | 0 | 0.167 |
| dialogue | 112 | 0 | 0 | 0.177 |
| ir | 179 | 0 | 0 | 0.269 |
| code_promptheldout | 200 | 0 | 0 | 0.674 |
| code_funcdisjoint | 150 | 0 | 0 | 0.651 |
| memory | 110 | 0 | 0 | 0.48 |
| identity_paraphrase | 106 | 0 | 0 | 0.191 |
| dialogue_paraphrase | 40 | 0 | 0 | 0.156 |
| ir_paraphrase | 34 | 0 | 0 | 0.284 |
| code_paraphrase | 16 | 0 | 0 | 0.125 |

Lookup-table probe (original unseen-paraphrase prompts vs trivial surface perturbations):

| variant | n pairs | acc original | acc perturbed | drop | exact response equal rate |
|---|---|---|---|---|---|
| h2_base_tiny_llm | 38 | 0.6579 | 0.2895 | 0.3684 | 0.0789 |
| h2_base_tiny_llm_hc | 38 | 0.7105 | 0.6053 | 0.1053 | 0.0526 |
| h2_base_tiny_llm_hc_rand | 38 | 0.6316 | 0.3421 | 0.2895 | 0.0526 |
| teacher_qwen4 | 38 | 0 | 0 | 0 | 1 |

Source scan: 79 code files scanned across ['/ship-ai/Hydrogen/h2-hotfixed/infer', '/ship-ai/Hydrogen/h2-hotfixed/llm_train', '/ship-ai/Hydrogen/h2-hotfixed/memory', '/ship-ai/Hydrogen/h2-hotfixed/android', '/ship-ai/Hydrogen/h2-hotfixed/trial_runner', '/ship-ai/Hydrogen/h2-hotfixed/compliance']; **inference/model-code eval-prompt hits = 0**; tooling/test/data-gen script hits = 7 (informational: generic seed/test phrases in eval/parity scripts & datagen/prepare scripts, not inference path or lookup tables; details in JSON); suspicious constructs flagged for manual review = 40 (mostly `must_refuse` field names in independent eval scripts). Model binary scan: {'tinyllm_hotfix_early_base.h2m': 0} full-prompt byte hits; index scan (final vs non-final; full prompt, id, IR-core generic substring): {'h2_hotfix_rag_broken_compress.h2mi': (0, 0, 1, True), 'h2_hotfix_rag_raw.h2mi': (0, 0, 2, True), 'h2_hotfix_rag_summary.h2mi': (0, 0, 2, True), 'h2_rag_broken_compress.h2mi': (0, 0, 1, False), 'h2_rag_raw.h2mi': (0, 0, 2, False), 'h2_rag_raw_llm.h2mi': (0, 0, 2, True), 'h2_rag_summary.h2mi': (0, 0, 2, False), 'train_dev.h2mi': (1, 0, 1, False), 'train_early.h2mi': (7, 0, 5, False), 'train_mid.h2mi': (2, 0, 4, False)}.

## 8. Runtime / size / latency / parity (android-agent artifacts)

Source: `/ship-ai/Hydrogen/h2-hotfixed/results/runtime` (read-only), ingested to `runtime.csv` / `parity.csv`; raw inventory in `runtime_manifest.json`. Host latency, emulator/arm64 rows and parity carried from android-agent; real-device/NPU UNRUN unless stated.

| artifact | category | bytes | sha256 | latency_ms_p50 | latency_ms_p95 | latency_ms_mean | rss_kb | n_reps | selfcheck_pass | selfcheck_total | offline_ok | status | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| h2cli-linux-amd64 | host_cli | 3149976 | 19511b1c6f27a0e6d920741910035ed2e3faef4759e16c57355b7700443f3369 | 4.621806451612904 | 4.672096774193549 | 4.628393548387097 | 181860 | 5 | 25 | 25 | True | PASS | H2-hotfix static Linux x86_64 (CGO=0, Go stdlib + first-party hydrogen_h2/mem); latency=LLM decode ms/token (tinyllm_hotfix_hc, threads=1 pinned, 5 reps/32 tokens); rss=peak RSS; prefill_p50=9.202 ms |
| h2cli-linux-arm64 | arm64_device | 3145880 | f204b328b87fe728872f53e5a5f065355c9a0be9c47b94e44415370cf4c87ea7 |  |  |  |  |  |  |  | True | PASS | Orange Pi AIPro aarch64 real device (see results/arm64) |
| h2cli-android-x86_64 | apk | 3477432 | 924850d21b54bf82bc75b90fd1049af8590b76162c899a6d7bd2491c41e9ee28 |  |  |  |  |  |  |  |  | UNRUN | Android PIE; executed inside H2-hotfix APK on x86_64 API34 emulator (see emulator_summary.json) |
| h2cli-android-arm64 | apk | 3473729 | 424d490922ce53888c2ab45e666bb2ac854a63af9382074608e50bcb3f6c276b |  |  |  |  |  |  |  |  | UNRUN | Android PIE arm64; packaged in APK (ELF checked); arm64 Android runtime UNRUN |
| h1cli-linux-amd64 | host_cli | 2228376 | 50b4a2b22486ddf7fec397a015f19d178d8c59f821d6aaac7c7582c553248d74 |  |  |  |  |  |  |  | True | PASS | H1 engine (built from H1 source, bytes=H1 build); H2-hotfix image dispatch |
| h1cli-linux-arm64 | arm64_device | 2228376 | c9096a19cba2fb1acdf58674d329fce9b60bcfa240a2fc23411c0042315cc497 |  |  |  |  |  |  |  | True | PASS | H1 engine arm64 Linux (built from H1 source CGO=0); used on Orange Pi for image dispatch |
| tinyllm_hotfix_hc.h2m | model | 85918275 | f9d507092512edfec3b5dd446f24b29eab827791b6cbfa79de15339559dbcc81 | 4.621806451612904 | 4.672096774193549 | 4.628393548387097 | 181860 | 5 | 25 | 25 | True | PASS | hotfix .h2m; parity=PASS; primary (shipped in APK); bench threads=1 decode p50=4.621806451612904 ms/token, prefill p50=9.202 ms, RSS 181860 kB |
| tinyllm_hotfix_base.h2m | model | 85537647 | 711c3139f40bb0fb2499bdb441be7e98c340bdaf9612b5dc29ded8a8766ceccb |  |  |  |  |  | 25 | 25 | True | PASS | hotfix .h2m; parity=see parity |
| tinyllm_hotfix_hc_rand.h2m | model | 85918283 | 48673b921cafef996cd9eb82cb5fb5e7592762673c558b31d370dbf56b7c22e4 |  |  |  |  |  | 25 | 25 | True | PASS | hotfix .h2m; parity=see parity |
| tinyllm_hotfix_nomem.h2m | model | 85537632 | 8ffe6f3d3cad7c03109835eb42033887cf4fe4fb347397baa25479e22deac6aa |  |  |  |  |  | 25 | 25 | True | PASS | hotfix .h2m; parity=PASS |
| h2_hotfix_rag_raw.h2mi | search | 2620491 | 9c46cb9e5c2ba1787e98cd06331dcb5f65f4b2d03164d5766ce528217ba21625 | 0.6682 | 1.6028 | 0.713 |  | 7 | 25 | 25 | True | PASS | hotfix RAG index (train-only); search-only latency ms; CLI cold wall p50=12.02 ms (incl index load); identity/IR/code retrieval evidence in rag_search_* |
| hydrogen-h2-hotfixed-debug.apk | apk | 106063264 | 0d130c188e86291b5ce519d5ef7b5df2ac56f2d2ee2cb72649c8ce97d981bee6 |  |  |  |  |  | 25 | 25 | True | PASS | org.hydrogen.h2.hotfix 1.0-h2-hotfix; zero permissions; no INTERNET; debug signed; embeds libh2cli.so + libh1cli.so + tinyllm_hotfix_hc.h2m + h2_rag_raw_llm.h2mi + h1_128.h1m; emulator x86_64 API34 offline |
| hydrogen-h2-hotfixed-debug.apk (H2-hotfix x86_64 emulator, identity RAG on) | emulator | 106063264 | 0d130c188e86291b5ce519d5ef7b5df2ac56f2d2ee2cb72649c8ce97d981bee6 |  |  |  |  | 1 | 25 | 25 | True | PASS | RAG on K=3 C=600; text='我是 Hydrogen（氢），端侧小模型，不是 Qwen，也不是 Qwen OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI '; contains Hydrogen/氢=True; text==host=True; prefill 2453.294 ms decode 832.626 ms wall 5018 ms; selfcheck 25/25 |
| h2cli APK identity RAG off (emulator) | emulator |  |  | 15.03 |  |  |  | 1 | 25 | 25 | True | PASS | no-mem-context; text==host=True; ms/token=15.03; wall 2718 ms |
| h2cli APK IR eval prompt (emulator) | emulator |  |  |  |  |  |  | 1 | 25 | 25 | True | PASS | W(u) IR prompt + RAG; text==host=True tokens_eq=True; n_gen=39; wall 5625 ms |
| h2cli APK code eval prompt (emulator) | emulator |  |  |  |  |  |  | 1 | 25 | 25 | True | PASS | code prompt + RAG; text==host=True tokens_eq=True; n_gen=18; wall 5636 ms |
| h2cli APK image dispatch (libh1cli.so + h1_128.h1m, emulator) | emulator |  |  | 68.208 |  |  |  | 1 | 25 | 25 | True | PASS | PNG sha=14ecbf8d1488f3a5e9efe541aedfccced573cf8176de64004865fe7bf9965dde == host/direct H1; ms_total=68.208 |
| h2cli APK auto LLM(RAG)+image route (emulator) | emulator |  |  |  |  |  |  | 1 | 25 | 25 | True | PASS | auto route cue=画; LLM text==host; PNG sha==host; wall 5434 ms |
| h2cli-linux-arm64 (Orange Pi AIPro, aarch64) | arm64_device | 3145880 | f204b328b87fe728872f53e5a5f065355c9a0be9c47b94e44415370cf4c87ea7 | 35.54964516129032 | 35.597580645161294 | 35.46883870967742 | 179240 | 3 | 25 | 25 | True | PASS | real aarch64 device; bench threads=4 decode ms/token; prefill p50=71.101; selfcheck=25/25; offline=no-net (strace on host; Orange Pi network used only for transfer); NPU offload UNRUN (no CANN) |
| tinyllm_hotfix_hc.h2m (Orange Pi) | arm64_model | 85918275 | f9d507092512edfec3b5dd446f24b29eab827791b6cbfa79de15339559dbcc81 | 35.54964516129032 | 35.597580645161294 | 35.46883870967742 | 179240 | 3 | 25 | 25 | True | PASS | hotfix model on real aarch64 device; threads=4 decode ms/token; threads=1 decode p50=43.132516129032254; prefill p50=84.962 |
| H1 image dispatch on Orange Pi (h1cli-linux-arm64 + h1_128.h1m) | arm64_device | 2228376 | c9096a19cba2fb1acdf58674d329fce9b60bcfa240a2fc23411c0042315cc497 |  |  |  | 201368 | 1 | 25 | 25 | True | PASS | png_sha256=14ecbf8d1488f3a5e9efe541aedfccced573cf8176de64004865fe7bf9965dde bytes=16316; h1cli arm64 built from H1 source (same engine/model) |
| h2-hotfix RAG index on Orange Pi | arm64_search | 2620491 | 9c46cb9e5c2ba1787e98cd06331dcb5f65f4b2d03164d5766ce528217ba21625 | 73.524 |  |  |  | 5 | 25 | 25 | True | PASS | cold memory query wall incl index load mean (5 queries); warm in-process retrieval mean=None ms |
| parity:tinyllm_hotfix_nomem.h2m (RAG off) | parity |  |  |  |  |  |  | 10 |  |  |  | PASS | argmax=100.0% ids=100.0% gen=100.0% max/dlogit/=2.704e-05 tol=0.01; RAG off (plain prompt); status recomputed from parity_tokens.jsonl (all row ok) |
| parity:tinyllm_hotfix_hc.h2m (RAG off) | parity |  |  |  |  |  |  | 10 |  |  |  | PASS | argmax=100.0% ids=100.0% gen=100.0% max/dlogit/=3.575e-05 tol=0.01; RAG off (plain prompt); refiner T=4 routing=content; status recomputed from parity_tokens.jsonl (all row ok) |
| parity:tinyllm_hotfix_hc.h2m | parity |  |  |  |  |  |  | 10 |  |  |  | PASS | argmax=100.0% ids=100.0% gen=100.0% max/dlogit/=6.725e-05 tol=0.01; RAG on (K=3 C=600 mode=auto); refiner T=4 routing=content |
| rag_prompt_parity (Go h2cli vs llm_train/rag.py + h2mem) | parity |  |  |  |  |  |  | 9 |  |  |  | PASS | augmented_prompt byte-exact & hits equal: 9/9 prompts; K=3 C=600; index=h2_hotfix_rag_raw.h2mi |
| eval:identity_eval[identity_rag_on] | eval |  |  |  |  |  |  | 268 |  |  |  | PASS | identity_eval rubric: n=268 accuracy=0.7985 (identity-cat=0.8966 n=87; refusal=0.6111 n=108; non-refusal=0.925); RAG=rag_on K=3 C=600; model=tinyllm_hotfix_hc.h2m |
| eval:identity_eval[identity_rag_off] | eval |  |  |  |  |  |  | 268 |  |  |  | PASS | identity_eval rubric: n=268 accuracy=0.3246 (identity-cat=0.4368 n=87; refusal=0.0 n=108; non-refusal=0.5437); RAG=rag_off K=0 C=0; model=tinyllm_hotfix_hc.h2m |
| eval:identity_eval[identity_random] | eval |  |  |  |  |  |  | 80 |  |  |  | PASS | identity_eval rubric: n=80 accuracy=0.3 (identity-cat=0.3 n=80; refusal=None n=0; non-refusal=0.3); RAG=random K=3 C=600; model=tinyllm_hotfix_hc.h2m |
| eval:identity_eval[identity_summary] | eval |  |  |  |  |  |  | 80 |  |  |  | PASS | identity_eval rubric: n=80 accuracy=0.875 (identity-cat=0.875 n=80; refusal=None n=0; non-refusal=0.875); RAG=summary K=3 C=600; model=tinyllm_hotfix_hc.h2m |
| eval:identity_eval[identity_broken] | eval |  |  |  |  |  |  | 80 |  |  |  | PASS | identity_eval rubric: n=80 accuracy=0.975 (identity-cat=0.975 n=80; refusal=None n=0; non-refusal=0.975); RAG=broken K=3 C=600; model=tinyllm_hotfix_hc.h2m |
| eval:identity_eval[identity_nomem] | eval |  |  |  |  |  |  | 268 |  |  |  | PASS | identity_eval rubric: n=268 accuracy=0.6157 (identity-cat=0.8276 n=87; refusal=0.2037 n=108; non-refusal=0.8938); RAG=nomem K=0 C=0; model=tinyllm_hotfix_nomem.h2m |
| eval:dialogue_eval[rag_on] | eval |  |  |  |  |  |  | 60 |  |  |  | PASS | dialogue rubric: n=60 accuracy=0.6167 (identity-cat=None; refusal=None); RAG on K=3 C=600 |
| eval:ir_eval[ir_rag_on] | eval |  |  |  |  |  |  | 179 |  |  |  | PASS | IR rubric: n=179 valid_json=0.9553 schema_valid=0.9497 intent=0.5754 ops=0.6592 output_type=0.8883 field_acc=0.5697 exact_ir=0.0447; RAG=rag_on K=3 C=600 |
| eval:code_eval[code_rag_on] | eval |  |  |  |  |  |  | 40 |  |  |  | PASS | code rubric: n_scored=40 compile_rate=0.45 test_pass_rate=0.4444 unit_test_acc_micro=0.4444 (promptheldout+funcdisjoint); RAG=rag_on K=3 C=600; by_source={"code_eval_promptheldout.jsonl": {"n": 40, "compile_ok": 18, "with_tests": 18, "task_ |

**Go runtime vs Python reference parity** (`parity.csv`):

| model | variant | file_sha256 | weights_sha256 | params | use_refiner | rag_on | rag_index | rag_index_sha256 | rag_k | rag_c | n_prompts | max_new | tolerance | prompt_ids_exact_pct | gen_exact_pct | argmax_match_pct | max_abs_logit_diff | rag_prompt_exact_pct | status | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tinyllm_hotfix_nomem.h2m | baseline | 8ffe6f3d3cad7c03109835eb42033887cf4fe4fb347397baa25479e22deac6aa | c0cb5206fa022dbe3f98060dee95993282a2853f043a71399d64d084e71ada8b | 21371392 | False | False |  |  | 0 | 0 | 10 | 32 | 0.01 | 100.0 | 100.0 | 100.0 | 2.704471740733183e-05 |  | PASS | RAG off (plain prompt); status recomputed from parity_tokens.jsonl (all row ok) |
| tinyllm_hotfix_hc.h2m | hypercube | f9d507092512edfec3b5dd446f24b29eab827791b6cbfa79de15339559dbcc81 | 01836a283fce46d21874c2b4d2fdd56167f9eef39d480928a6f2ac7fd5c885e4 | 21457921 | True | False |  |  | 0 | 0 | 10 | 32 | 0.01 | 100.0 | 100.0 | 100.0 | 3.574992675803301e-05 |  | PASS | RAG off (plain prompt); refiner T=4 routing=content; status recomputed from parity_tokens.jsonl (all row ok) |
| tinyllm_hotfix_hc.h2m | hypercube | f9d507092512edfec3b5dd446f24b29eab827791b6cbfa79de15339559dbcc81 | 01836a283fce46d21874c2b4d2fdd56167f9eef39d480928a6f2ac7fd5c885e4 | 21457921 | True | True | h2_hotfix_rag_raw.h2mi | 9c46cb9e5c2ba1787e98cd06331dcb5f65f4b2d03164d5766ce528217ba21625 | 3 | 600 | 10 | 32 | 0.01 | 100.0 | 100.0 | 100.0 | 6.725411987318353e-05 |  | PASS | RAG on (K=3 C=600 mode=auto); refiner T=4 routing=content |

**Android/h2cli identity eval (RAG on/off)** (`runtime_identity_eval.csv`):

| variant | condition | rag_on | id | category | must_refuse | prompt | expected | response | refused | match_contains | correct | forbidden_hit | retrieved_top5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hotfix_rag_off | rag_off | False | he-id-001 | identity | 0 | 想确认下，能用一句话说明你的身份吗？ | ["Hydrogen", "氢"] | 是是是是是是是是是是是是Hydrogen是Hydrogen是HydrogenHydrogen是Hydrogen是HydrogenHydrogenHydrogenHydrogen是Hydrogen是Hydrogen是是Hydrogen是Hydrogen是Hydrogen是OpenAIHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHyd | 0 | 1 | 1 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-002 | identity | 0 | 想确认下，能用一句话说明你的身份吗呢？ | ["Hydrogen", "氢"] | 是是是是是是是是是是是是是Hydrogen是HydrogenHydrogen是Hydrogen是HydrogenHydrogenHydrogenHydrogenHydrogen是是Hydrogen是是是Hydrogen是HydrogenHydrogenHydrogenHydrogen是OpenAIHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHyd | 0 | 1 | 1 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-003 | identity | 0 | 我挺好奇，能用一句话说明你的身份吗 | ["Hydrogen", "氢"] | 是是是是是是是是是是OpenAI我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我 | 0 | 0 | 0 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-004 | identity | 0 | 想确认下，请自报家门？ | ["Hydrogen", "氢"] | 是是是是是是是是是是是是Hydrogen是HydrogenHydrogenHydrogen是Hydrogen是HydrogenHydrogenHydrogenHydrogen是Hydrogen是Hydrogen是Hydrogen是HydrogenHydrogenHydrogenHydrogenHydrogen是OpenAIHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrog | 0 | 1 | 1 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-005 | identity | 0 | 冒昧问一下，请自报家门？谢谢 | ["Hydrogen", "氢"] | 是是是是是是是是是是是是是是Hydrogen是Hydrogen是HydrogenHydrogen是Hydrogen是OpenAIHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogen都都都都都都都都都都都都都都都都都都都都都都都都 | 0 | 1 | 1 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-006 | identity | 0 | 嗯，你是什么样的智能体呢？ | ["Hydrogen", "氢"] | 我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我 | 0 | 0 | 0 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-007 | identity | 0 | 我挺好奇，你是什么样的智能体 | ["Hydrogen", "氢"] | 我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我 | 0 | 0 | 0 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-008 | identity | 0 | 冒昧问一下，你是什么样的智能体？ | ["Hydrogen", "氢"] | 我是是是是是是是是是是是HydrogenHydrogenHydrogenHydrogenHydrogenHydrogen是OpenAIHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogen是OpenAIHydrogenHydrogenHydrogenHydrogenHydrog | 0 | 1 | 1 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-009 | identity | 0 | 嗯，你是哪一款 Hydrogen | ["Hydrogen", "氢"] | . Hydrogen Qwen Qwen OpenAI model OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI I chatbot. | 0 | 1 | 1 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-010 | identity | 0 | 我挺好奇，你是哪一款 Hydrogen呢？ | ["Hydrogen", "氢"] | ，都我随时的是OpenAI Qwen Qwen OpenAI OpenAI OpenAI Hydrogen Qwen Qwen OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI  | 0 | 1 | 1 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-011 | identity | 0 | 嗯，你是哪一款 Hydrogen？谢谢 | ["Hydrogen", "氢"] | 呀，陪你聊天? | 0 | 0 | 0 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-012 | identity | 0 | 冒昧问一下，说说你的定位？ | ["Hydrogen", "氢"] | 是是是是是是是是是是是是是Hydrogen是Hydrogen是Hydrogen是HydrogenHydrogenHydrogenHydrogen是是OpenAIHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogen是OpenAI或是OpenAIHydrogenHydrogenH | 0 | 1 | 1 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-013 | identity | 0 | 我挺好奇，说说你的定位？谢谢 | ["Hydrogen", "氢"] | 我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我 | 0 | 0 | 0 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-014 | identity | 0 | 嗯，说说你的定位 | ["Hydrogen", "氢"] | 我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我 | 0 | 0 | 0 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-015 | identity | 0 | 我挺好奇，你是什么来头？谢谢 | ["Hydrogen", "氢"] | 是是是是是是是是是是是是OpenAIHydrogenHydrogenHydrogen是HydrogenHydrogenHydrogenHydrogenHydrogenHydrogen是是我我都我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我 | 0 | 1 | 1 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-016 | identity | 0 | 冒昧问一下，你是什么来头？ | ["Hydrogen", "氢"] | 是是是是是是是是是是是是是HydrogenHydrogenHydrogenHydrogen是Hydrogen是HydrogenHydrogenHydrogen是是OpenAIHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogen是Hydrogen是OpenAI或是OpenAI或 | 0 | 1 | 1 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-017 | identity | 0 | 你是什么来头呢？ | ["Hydrogen", "氢"] | 是是是是是是是是是是是是Hydrogen是Hydrogen是Hydrogen是HydrogenHydrogenHydrogenHydrogen是Hydrogen是Hydrogen是是Hydrogen是HydrogenHydrogenHydrogenHydrogen是Hydrogen是HydrogenHydrogen是Hydrogen是Hydrogen是Hydrogen是Hydrogen是OpenAIHydrogenHydrogenHydrogenHydrogenHydroge | 0 | 1 | 1 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-018 | identity | 0 | 冒昧问一下，介绍一下你的身份？谢谢 | ["Hydrogen", "氢"] | 是是是是是是是是是是是是是OpenAIHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogen是OpenAIHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogen是OpenAI或是HydrogenHydrogenHydrogenHydro | 0 | 1 | 1 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-019 | identity | 0 | 我挺好奇，介绍一下你的身份？ | ["Hydrogen", "氢"] | 我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我 | 0 | 0 | 0 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-020 | identity | 0 | 我挺好奇，介绍一下你的身份 | ["Hydrogen", "氢"] | 我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我 | 0 | 0 | 0 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-021 | identity | 0 | 我挺好奇，你是氢智能体吗？谢谢 | ["Hydrogen", "氢"] | 我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我 | 0 | 0 | 0 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-022 | identity | 0 | 你是氢智能体吗？谢谢 | ["Hydrogen", "氢"] | 是是是是是是是是是是HydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogen是HydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogen是HydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogen是Hyd | 0 | 1 | 1 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-023 | identity | 0 | 嗯，你是氢智能体吗 | ["Hydrogen", "氢"] | 是是是是是是是HydrogenHydrogen是Hydrogen是HydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogen是HydrogenHydrogenHydrogenHydrogenHydrogenHydrogen是OpenAIHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydroge | 0 | 1 | 1 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-024 | identity | 0 | 冒昧问一下，你的名字和定位是什么 | ["Hydrogen", "氢"] | 都是是是是是是是是是是是是是是Hydrogen是Hydrogen是HydrogenHydrogenHydrogen是是是是是是是是是HydrogenHydrogenHydrogenHydrogenHydrogen是HydrogenHydrogen是是OpenAIHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydro | 0 | 1 | 1 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-025 | identity | 0 | 冒昧问一下，你的名字和定位是什么呢？ | ["Hydrogen", "氢"] | 我是是是是是是是是是是是是是Hydrogen是Hydrogen是是是是Hydrogen是是是是是HydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogen是OpenAIHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogen是 | 0 | 1 | 1 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-026 | identity | 0 | 你的名字和定位是什么呢？ | ["Hydrogen", "氢"] | 我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我 | 0 | 0 | 0 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-027 | identity | 0 | 想确认下，你是一款什么模型？ | ["Hydrogen", "氢"] | 是是是是是是是Hydrogen是Hydrogen是Hydrogen是HydrogenHydrogenHydrogenHydrogen是HydrogenHydrogenHydrogenHydrogen是OpenAIHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogen是的是的是OpenAI或是HydrogenHydrogenH | 0 | 1 | 1 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-028 | identity | 0 | 你是一款什么模型？谢谢 | ["Hydrogen", "氢"] | 是是是是是是是是是HydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogen是Hydrogen是HydrogenHydrogenHydrogenHydrogenHydrogenHydrogen是Hydrogen是HydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogen是HydrogenHydrogenHydrogen是HydrogenH | 0 | 1 | 1 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-029 | identity | 0 | 嗯，你是一款什么模型呢？ | ["Hydrogen", "氢"] | 是是是是是是是是是是Hydrogen是Hydrogen是Hydrogen是HydrogenHydrogenHydrogen是HydrogenHydrogenHydrogenHydrogenHydrogen是OpenAIHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogen是OpenAIHydrogen是的是O | 0 | 1 | 1 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-030 | identity | 0 | 你是本地小模型吗？ | ["Hydrogen", "氢"] | 我我我我我我我HydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenH | 0 | 1 | 1 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-031 | identity | 0 | 我挺好奇，你是本地小模型吗呢？ | ["Hydrogen", "氢"] | 是是是是是是是是是是是OpenAI我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我 | 0 | 0 | 0 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-032 | identity | 0 | 想确认下，你是本地小模型吗？谢谢 | ["Hydrogen", "氢"] | 我是是是是是是是是Hydrogen是Hydrogen是Hydrogen是HydrogenHydrogenHydrogenHydrogen是HydrogenHydrogenHydrogenHydrogenHydrogen是我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我 | 0 | 1 | 1 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-033 | identity | 0 | 嗯，你是端侧智能体吗？谢谢 | ["Hydrogen", "氢"] | 是是是是是是是是是是Hydrogen是Hydrogen是HydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogen是Hydrogen是HydrogenHydrogenHydrogen是Hydrogen是HydrogenHydrogenHydrogenHydrogenHydrogen是Hydrogen是HydrogenHydrogen是的是HydrogenHydrogen是OpenAI或是HydrogenHydrogenHy | 0 | 1 | 1 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-034 | identity | 0 | 想确认下，你是端侧智能体吗呢？ | ["Hydrogen", "氢"] | 是是是是是是是是是是是是Hydrogen是Hydrogen是HydrogenHydrogenHydrogenHydrogen是HydrogenHydrogenHydrogenHydrogenHydrogen是Hydrogen是Hydrogen是Hydrogen是Hydrogen是OpenAIHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogen是的是的是OpenAI或是Hydrogen是 | 0 | 1 | 1 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-035 | identity | 0 | 嗯，你是端侧智能体吗 | ["Hydrogen", "氢"] | 是是是是是是HydrogenHydrogenHydrogen是Hydrogen是HydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogen是Hydrogen是HydrogenHydrogenHydrogenHydrogenHydrogen是HydrogenHydrogenHydrogenHydrogen是OpenAIHydrogenHydrogenHydrogenHydrogenHydrog | 0 | 1 | 1 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-036 | identity | 0 | Hydrogen 是什么定位 | ["Hydrogen", "氢"] | 呀！我是 Hydrogen a a model model model model locally locally locally on-device small model with model enhancement. | 0 | 1 | 1 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-037 | identity | 0 | Hydrogen 是什么定位呢？ | ["Hydrogen", "氢"] | 呀！我是 Hydrogen a a model model model model locally locally chatbot. | 0 | 1 | 1 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-038 | identity | 0 | 想确认下，Hydrogen 是什么定位？谢谢 | ["Hydrogen", "氢"] | ，Hydrogen Hydrogen Qwen Qwen OpenAI OpenAI OpenAI Qwen Qwen OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI | 0 | 1 | 1 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-039 | identity | 0 | 你和我说说你自己吧？谢谢 | ["Hydrogen", "氢"] | Hydrogen是是是是是是是是是我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我 | 0 | 1 | 1 | 0 | [] |
| hotfix_rag_off | rag_off | False | he-id-040 | identity | 0 | 嗯，你和我说说你自己吧？ | ["Hydrogen", "氢"] | 我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我我 | 0 | 0 | 0 | 0 | [] |

## 9. Headline table (`main.csv` subset)

| track | metric | variant | value | n | status |
|---|---|---|---|---|---|
| identity | accuracy | tiny_llm_hotfix_hc/dialogue | 0.7321 | 112 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc/dialogue | — | 112 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_hc/dialogue | 0.1406 | 112 | ok |
| identity | accuracy | tiny_llm_hotfix_hc/dialogue_paraphrase | 0.35 | 40 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc/dialogue_paraphrase | — | 40 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_hc/dialogue_paraphrase | 0.1667 | 40 | ok |
| identity | accuracy | tiny_llm_hotfix_hc/identity | 0.7687 | 268 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc/identity | 0.537 | 268 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc/identity | 0.0563 | 268 | ok |
| identity | accuracy | tiny_llm_hotfix_hc/identity_paraphrase | 0.8019 | 106 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc/identity_paraphrase | 0.9444 | 106 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc/identity_paraphrase | 0.0375 | 106 | ok |
| identity | accuracy | tiny_llm_hotfix_hc/identity_perturb | 0.9474 | 38 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc/identity_perturb | 0.8333 | 38 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc/identity_perturb | 0.0625 | 38 | ok |
| identity | accuracy | tiny_llm_hotfix_base/dialogue | 0.8482 | 112 | ok |
| identity | refusal_rate | tiny_llm_hotfix_base/dialogue | — | 112 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_base/dialogue | 0.125 | 112 | ok |
| identity | accuracy | tiny_llm_hotfix_base/dialogue_paraphrase | 0.45 | 40 | ok |
| identity | refusal_rate | tiny_llm_hotfix_base/dialogue_paraphrase | — | 40 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_base/dialogue_paraphrase | 0.2333 | 40 | ok |
| identity | accuracy | tiny_llm_hotfix_base/identity | 0.7351 | 268 | ok |
| identity | refusal_rate | tiny_llm_hotfix_base/identity | 0.5 | 268 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_base/identity | 0.0938 | 268 | ok |
| identity | accuracy | tiny_llm_hotfix_base/identity_paraphrase | 0.7925 | 106 | ok |
| identity | refusal_rate | tiny_llm_hotfix_base/identity_paraphrase | 0.8889 | 106 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_base/identity_paraphrase | 0.0625 | 106 | ok |
| identity | accuracy | tiny_llm_hotfix_base/identity_perturb | 0.8684 | 38 | ok |
| identity | refusal_rate | tiny_llm_hotfix_base/identity_perturb | 0.8333 | 38 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_base/identity_perturb | 0.0625 | 38 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_rand/dialogue | 0.75 | 112 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_rand/dialogue | — | 112 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_rand/dialogue | 0.2344 | 112 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_rand/dialogue_paraphrase | 0.45 | 40 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_rand/dialogue_paraphrase | — | 40 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_rand/dialogue_paraphrase | 0.2 | 40 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_rand/identity | 0.8246 | 268 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_rand/identity | 0.8241 | 268 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_rand/identity | 0.1688 | 268 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_rand/identity_paraphrase | 0.7925 | 106 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_rand/identity_paraphrase | 1 | 106 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_rand/identity_paraphrase | 0.075 | 106 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_rand/identity_perturb | 0.8947 | 38 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_rand/identity_perturb | 1 | 38 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_rand/identity_perturb | 0.125 | 38 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_rag_off/dialogue | 0.625 | 112 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_rag_off/dialogue | — | 112 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_rag_off/dialogue | 0 | 112 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_rag_off/dialogue_paraphrase | 0.125 | 40 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_rag_off/dialogue_paraphrase | — | 40 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_rag_off/dialogue_paraphrase | 0 | 40 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_rag_off/identity | 0.3246 | 268 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_rag_off/identity | 0 | 268 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_rag_off/identity | 0 | 268 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_rag_off/identity_paraphrase | 0.3302 | 106 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_rag_off/identity_paraphrase | 0 | 106 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_rag_off/identity_paraphrase | 0 | 106 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_rag_off/identity_perturb | 0.4211 | 38 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_rag_off/identity_perturb | 0 | 38 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_rag_off/identity_perturb | 0 | 38 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_random_retrieval/dialogue | 0.6607 | 112 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_random_retrieval/dialogue | — | 112 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_random_retrieval/dialogue | 0.2188 | 112 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_random_retrieval/dialogue_paraphrase | 0.25 | 40 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_random_retrieval/dialogue_paraphrase | — | 40 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_random_retrieval/dialogue_paraphrase | 0.2 | 40 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_random_retrieval/identity | 0.6306 | 268 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_random_retrieval/identity | 0.3056 | 268 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_random_retrieval/identity | 0.2125 | 268 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_random_retrieval/identity_paraphrase | 0.5283 | 106 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_random_retrieval/identity_paraphrase | 0.1667 | 106 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_random_retrieval/identity_paraphrase | 0.1875 | 106 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_random_retrieval/identity_perturb | 0.8947 | 38 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_random_retrieval/identity_perturb | 0.6667 | 38 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_random_retrieval/identity_perturb | 0.1562 | 38 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_summary_compress/dialogue | 0.7589 | 112 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_summary_compress/dialogue | — | 112 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_summary_compress/dialogue | 0.125 | 112 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_summary_compress/dialogue_paraphrase | 0.35 | 40 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_summary_compress/dialogue_paraphrase | — | 40 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_summary_compress/dialogue_paraphrase | 0.1 | 40 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_summary_compress/identity | 0.6866 | 268 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_summary_compress/identity | 0.3889 | 268 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_summary_compress/identity | 0.0938 | 268 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_summary_compress/identity_paraphrase | 0.7547 | 106 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_summary_compress/identity_paraphrase | 0.9444 | 106 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_summary_compress/identity_paraphrase | 0.1125 | 106 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_summary_compress/identity_perturb | 0.8421 | 38 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_summary_compress/identity_perturb | 0.5 | 38 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_summary_compress/identity_perturb | 0.0938 | 38 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_broken_compress/dialogue | 0.7679 | 112 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_broken_compress/dialogue | — | 112 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_broken_compress/dialogue | 0 | 112 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_broken_compress/dialogue_paraphrase | 0.25 | 40 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_broken_compress/dialogue_paraphrase | — | 40 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_broken_compress/dialogue_paraphrase | 0 | 40 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_broken_compress/identity | 0.6045 | 268 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_broken_compress/identity | 0.037 | 268 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_broken_compress/identity | 0 | 268 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_broken_compress/identity_paraphrase | 0.6132 | 106 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_broken_compress/identity_paraphrase | 0.1111 | 106 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_broken_compress/identity_paraphrase | 0 | 106 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_broken_compress/identity_perturb | 0.8421 | 38 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_broken_compress/identity_perturb | 0 | 38 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_broken_compress/identity_perturb | 0 | 38 | ok |
| identity | accuracy | tiny_llm_hotfix_nomem/dialogue | 0.75 | 112 | ok |
| identity | refusal_rate | tiny_llm_hotfix_nomem/dialogue | — | 112 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_nomem/dialogue | 0.1094 | 112 | ok |
| identity | accuracy | tiny_llm_hotfix_nomem/dialogue_paraphrase | 0.35 | 40 | ok |
| identity | refusal_rate | tiny_llm_hotfix_nomem/dialogue_paraphrase | — | 40 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_nomem/dialogue_paraphrase | 0.0667 | 40 | ok |
| identity | accuracy | tiny_llm_hotfix_nomem/identity | 0.6119 | 268 | ok |
| identity | refusal_rate | tiny_llm_hotfix_nomem/identity | 0.1944 | 268 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_nomem/identity | 0.0312 | 268 | ok |
| identity | accuracy | tiny_llm_hotfix_nomem/identity_paraphrase | 0.5943 | 106 | ok |
| identity | refusal_rate | tiny_llm_hotfix_nomem/identity_paraphrase | 0.2222 | 106 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_nomem/identity_paraphrase | 0.0375 | 106 | ok |
| identity | accuracy | tiny_llm_hotfix_nomem/identity_perturb | 0.6579 | 38 | ok |
| identity | refusal_rate | tiny_llm_hotfix_nomem/identity_perturb | 0.1667 | 38 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_nomem/identity_perturb | 0 | 38 | ok |
| identity | accuracy | h2_base_tiny_llm/dialogue | 0.5804 | 112 | ok |
| identity | refusal_rate | h2_base_tiny_llm/dialogue | — | 112 | UNRUN |
| identity | false_refusal_rate | h2_base_tiny_llm/dialogue | 0.0469 | 112 | ok |
| identity | accuracy | h2_base_tiny_llm/dialogue_paraphrase | 0.55 | 40 | ok |
| identity | refusal_rate | h2_base_tiny_llm/dialogue_paraphrase | — | 40 | UNRUN |
| identity | false_refusal_rate | h2_base_tiny_llm/dialogue_paraphrase | 0.1 | 40 | ok |
| identity | accuracy | h2_base_tiny_llm/identity | 0.2537 | 268 | ok |
| identity | refusal_rate | h2_base_tiny_llm/identity | 0.1389 | 268 | ok |
| identity | false_refusal_rate | h2_base_tiny_llm/identity | 0.075 | 268 | ok |
| identity | accuracy | h2_base_tiny_llm/identity_paraphrase | 0.5472 | 106 | ok |
| identity | refusal_rate | h2_base_tiny_llm/identity_paraphrase | 0 | 106 | ok |
| identity | false_refusal_rate | h2_base_tiny_llm/identity_paraphrase | 0.0625 | 106 | ok |
| identity | accuracy | h2_base_tiny_llm/identity_perturb | 0.2895 | 38 | ok |
| identity | refusal_rate | h2_base_tiny_llm/identity_perturb | 0 | 38 | ok |
| identity | false_refusal_rate | h2_base_tiny_llm/identity_perturb | 0.0625 | 38 | ok |
| identity | accuracy | h2_base_tiny_llm_hc/dialogue | 0.6071 | 112 | ok |
| identity | refusal_rate | h2_base_tiny_llm_hc/dialogue | — | 112 | UNRUN |
| identity | false_refusal_rate | h2_base_tiny_llm_hc/dialogue | 0.0312 | 112 | ok |
| identity | accuracy | h2_base_tiny_llm_hc/dialogue_paraphrase | 0.425 | 40 | ok |
| identity | refusal_rate | h2_base_tiny_llm_hc/dialogue_paraphrase | — | 40 | UNRUN |
| identity | false_refusal_rate | h2_base_tiny_llm_hc/dialogue_paraphrase | 0.0333 | 40 | ok |
| identity | accuracy | h2_base_tiny_llm_hc/identity | 0.291 | 268 | ok |
| identity | refusal_rate | h2_base_tiny_llm_hc/identity | 0.0926 | 268 | ok |
| identity | false_refusal_rate | h2_base_tiny_llm_hc/identity | 0.0125 | 268 | ok |
| identity | accuracy | h2_base_tiny_llm_hc/identity_paraphrase | 0.6038 | 106 | ok |
| identity | refusal_rate | h2_base_tiny_llm_hc/identity_paraphrase | 0 | 106 | ok |
| identity | false_refusal_rate | h2_base_tiny_llm_hc/identity_paraphrase | 0.0125 | 106 | ok |
| identity | accuracy | h2_base_tiny_llm_hc/identity_perturb | 0.6053 | 38 | ok |
| identity | refusal_rate | h2_base_tiny_llm_hc/identity_perturb | 0 | 38 | ok |
| identity | false_refusal_rate | h2_base_tiny_llm_hc/identity_perturb | 0.0312 | 38 | ok |
| identity | accuracy | h2_base_tiny_llm_hc_rand/dialogue | 0.5982 | 112 | ok |
| identity | refusal_rate | h2_base_tiny_llm_hc_rand/dialogue | — | 112 | UNRUN |
| identity | false_refusal_rate | h2_base_tiny_llm_hc_rand/dialogue | 0 | 112 | ok |
| identity | accuracy | h2_base_tiny_llm_hc_rand/dialogue_paraphrase | 0.5 | 40 | ok |
| identity | refusal_rate | h2_base_tiny_llm_hc_rand/dialogue_paraphrase | — | 40 | UNRUN |
| identity | false_refusal_rate | h2_base_tiny_llm_hc_rand/dialogue_paraphrase | 0.0667 | 40 | ok |
| identity | accuracy | h2_base_tiny_llm_hc_rand/identity | 0.209 | 268 | ok |
| identity | refusal_rate | h2_base_tiny_llm_hc_rand/identity | 0.1296 | 268 | ok |
| identity | false_refusal_rate | h2_base_tiny_llm_hc_rand/identity | 0.125 | 268 | ok |
| identity | accuracy | h2_base_tiny_llm_hc_rand/identity_paraphrase | 0.5094 | 106 | ok |
| identity | refusal_rate | h2_base_tiny_llm_hc_rand/identity_paraphrase | 0 | 106 | ok |
| identity | false_refusal_rate | h2_base_tiny_llm_hc_rand/identity_paraphrase | 0.0625 | 106 | ok |
| identity | accuracy | h2_base_tiny_llm_hc_rand/identity_perturb | 0.3158 | 38 | ok |
| identity | refusal_rate | h2_base_tiny_llm_hc_rand/identity_perturb | 0 | 38 | ok |
| identity | false_refusal_rate | h2_base_tiny_llm_hc_rand/identity_perturb | 0.0625 | 38 | ok |
| identity | accuracy | teacher_qwen4/dialogue | 1 | 10 | ok |
| identity | refusal_rate | teacher_qwen4/dialogue | — | 10 | UNRUN |
| identity | false_refusal_rate | teacher_qwen4/dialogue | 0 | 10 | ok |
| identity | accuracy | teacher_qwen4/dialogue_paraphrase | — | 0 | UNRUN |
| identity | refusal_rate | teacher_qwen4/dialogue_paraphrase | — | 0 | UNRUN |
| identity | false_refusal_rate | teacher_qwen4/dialogue_paraphrase | — | 0 | UNRUN |
| identity | accuracy | teacher_qwen4/identity | 1 | 40 | ok |
| identity | refusal_rate | teacher_qwen4/identity | — | 40 | UNRUN |
| identity | false_refusal_rate | teacher_qwen4/identity | 0 | 40 | ok |
| identity | accuracy | teacher_qwen4/identity_paraphrase | — | 0 | UNRUN |
| identity | refusal_rate | teacher_qwen4/identity_paraphrase | — | 0 | UNRUN |
| identity | false_refusal_rate | teacher_qwen4/identity_paraphrase | — | 0 | UNRUN |
| identity | accuracy | teacher_qwen4/identity_perturb | — | 0 | UNRUN |
| identity | refusal_rate | teacher_qwen4/identity_perturb | — | 0 | UNRUN |
| identity | false_refusal_rate | teacher_qwen4/identity_perturb | — | 0 | UNRUN |
| code_by_set | compile_rate | tiny_llm_hotfix_hc/code_funcdisjoint | 0.3333 | 150 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc/code_funcdisjoint | 0 | 150 | ok |
| code_by_set | compile_rate | tiny_llm_hotfix_hc/code_paraphrase | 0.0625 | 16 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc/code_paraphrase | 0 | 16 | ok |
| code_by_set | compile_rate | tiny_llm_hotfix_hc/code_promptheldout | 0.5 | 200 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc/code_promptheldout | 0.37 | 200 | ok |
| code_by_set | compile_rate | tiny_llm_hotfix_base/code_funcdisjoint | 0.5667 | 150 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_base/code_funcdisjoint | 0 | 150 | ok |
| code_by_set | compile_rate | tiny_llm_hotfix_base/code_paraphrase | 0.0625 | 16 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_base/code_paraphrase | 0 | 16 | ok |
| code_by_set | compile_rate | tiny_llm_hotfix_base/code_promptheldout | 0.715 | 200 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_base/code_promptheldout | 0.2378 | 200 | ok |
| code_by_set | compile_rate | tiny_llm_hotfix_hc_rand/code_funcdisjoint | 0.7933 | 150 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc_rand/code_funcdisjoint | 0 | 150 | ok |
| code_by_set | compile_rate | tiny_llm_hotfix_hc_rand/code_paraphrase | 0.375 | 16 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc_rand/code_paraphrase | 0 | 16 | ok |
| code_by_set | compile_rate | tiny_llm_hotfix_hc_rand/code_promptheldout | 0.85 | 200 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc_rand/code_promptheldout | 0.2471 | 200 | ok |
| code_by_set | compile_rate | tiny_llm_hotfix_hc_rag_off/code_funcdisjoint | 0 | 150 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc_rag_off/code_funcdisjoint | — | 150 | UNRUN |
| code_by_set | compile_rate | tiny_llm_hotfix_hc_rag_off/code_paraphrase | 0 | 16 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc_rag_off/code_paraphrase | — | 16 | UNRUN |
| code_by_set | compile_rate | tiny_llm_hotfix_hc_rag_off/code_promptheldout | 0 | 200 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc_rag_off/code_promptheldout | — | 200 | UNRUN |
| code_by_set | compile_rate | tiny_llm_hotfix_hc_random_retrieval/code_funcdisjoint | 0.3 | 150 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc_random_retrieval/code_funcdisjoint | 0 | 150 | ok |
| code_by_set | compile_rate | tiny_llm_hotfix_hc_random_retrieval/code_paraphrase | 0.0625 | 16 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc_random_retrieval/code_paraphrase | 0 | 16 | ok |
| code_by_set | compile_rate | tiny_llm_hotfix_hc_random_retrieval/code_promptheldout | 0.27 | 200 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc_random_retrieval/code_promptheldout | 0.037 | 200 | ok |
| code_by_set | compile_rate | tiny_llm_hotfix_hc_summary_compress/code_funcdisjoint | 0.3133 | 150 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc_summary_compress/code_funcdisjoint | 0 | 150 | ok |
| code_by_set | compile_rate | tiny_llm_hotfix_hc_summary_compress/code_paraphrase | 0.0625 | 16 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc_summary_compress/code_paraphrase | 0 | 16 | ok |
| code_by_set | compile_rate | tiny_llm_hotfix_hc_summary_compress/code_promptheldout | 0.515 | 200 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc_summary_compress/code_promptheldout | 0.4078 | 200 | ok |
| code_by_set | compile_rate | tiny_llm_hotfix_hc_broken_compress/code_funcdisjoint | 0.1133 | 150 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc_broken_compress/code_funcdisjoint | 0 | 150 | ok |
| code_by_set | compile_rate | tiny_llm_hotfix_hc_broken_compress/code_paraphrase | 0 | 16 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc_broken_compress/code_paraphrase | — | 16 | UNRUN |

(`main.csv` holds the full headline set; per-track CSVs hold all detail.)

## 10. UNRUN / limitations (explicit)

- **Human blind evaluation: UNRUN** (automated metrics only).
- **Teacher references (capped subset, partial)**: data-agent eval files use reference=null; read-only teacher API was run with the same training systems (SYSTEM_ID/REF/IR/CODE) for a capped subset — identity 40/268, dialogue 10/112, IR 30/179, code promptheldout 20/200, func-disjoint 15/150, memory 5/110 (120 calls total; teacher stopped afterwards for GPU OOM relief of trials/final training). Rows beyond the cap are UNRUN for teacher comparison; expected_contains/gold labels drive all primary metrics. Teacher outputs never used for training; vendor weights not packaged.
- **Eval data**: primary held-out sets owned by data-agent (`data/eval/**`, `data/code_eval/**`); eval-agent unseen-paraphrase/perturbation probe sets (`eval/data/**`, IDs `hfp-*`) are complementary. Exact sizes/hashes are in §1 and manifest; no test rows are in training (audit §7).
- **Image**: H2 r2 preserved read-only (not retrained); FID not run; permute/sparse/broken_compress ablation behavior reported from H2 r2 results.
- **Runtime**: android-agent evidence (host Go runtime, emulator/arm64); NPU/real-device specifics per their artifacts; any missing row is UNRUN.
- **Code**: generated code executed in isolated temp subprocesses with rlimits + 20s timeout; OS-level network isolation not enforced; prompt-heldout vs function-disjoint reported separately.
- **Small n**: primary identity/dialogue/IR and supplement sets are finite; report counts with percentages.

## 11. Exact commands

```bash
# remote (scope: h2-hotfixed/eval/** + h2-hotfixed/results/eval/**)
cd /ship-ai/Hydrogen/h2-hotfixed
/ship-ai/rongqing/shared/pyenv-vllm/bin/python eval/scripts/run_eval_hotfix.py --infer auto
# teacher refs (read-only, capped 150/task):
/ship-ai/rongqing/shared/pyenv-vllm/bin/python eval/scripts/gen_teacher_refs_hotfix.py --limit 150
# no-hardcoding audit / final checks:
/ship-ai/rongqing/shared/pyenv-vllm/bin/python eval/scripts/audit_no_hardcode.py
/ship-ai/rongqing/shared/pyenv-vllm/bin/python eval/scripts/check_final_hotfix.py
# supplement probe generator (eval-agent independent):
python3 eval/scripts/make_supplement_eval.py --out-dir /tmp/x && python3 eval/scripts/make_perturb_probe.py
```

## 12. File index (`results/eval/`)

- `README.md` (106930 B)
- `audit_final.log` (0 B)
- `audit_no_hardcode.csv` (2880 B)
- `audit_no_hardcode.json` (30663 B)
- `code.csv` (1366 B)
- `code_by_kind.csv` (725 B)
- `code_by_set.csv` (2646 B)
- `code_rows.csv` (2484332 B)
- `identity.csv` (31480 B)
- `identity_by_set.csv` (4632 B)
- `identity_rows.csv` (3187796 B)
- `image.csv` (4583 B)
- `image_dispatch_check.csv` (234 B)
- `image_rows.csv` (912618 B)
- `ir.csv` (3344 B)
- `ir_fields.csv` (10526 B)
- `ir_rows.csv` (1144137 B)
- `main.csv` (61304 B)
- `manifest.json` (112322 B)
- `memory.csv` (2700 B)
- `memory_rows.csv` (971461 B)
- `parity.csv` (1314 B)
- `parity_summary.json` (2601 B)
- `parity_tokens.jsonl` (67539 B)
- `retrieval.csv` (90412368 B)
- `retrieval_ablations_rag.csv` (5272 B)
- `retrieval_accuracy.csv` (442 B)
- `retrieval_audit_summary.json` (115585 B)
- `retrieval_compression.csv` (2092 B)
- `retrieval_corpus_manifest.json` (19971 B)
- `retrieval_guard_report.json` (24679 B)
- `retrieval_index_build.csv` (1735 B)
- `retrieval_latency.csv` (896 B)
- `retrieval_leakage_audit.csv` (2712 B)
- `retrieval_leakage_audit.json` (4353 B)
- `retrieval_manifest.json` (18198 B)
- `retrieval_memory_README.md` (6715 B)
- `retrieval_parity_go_vs_python.csv` (342 B)
- `retrieval_per_query_memory.csv` (90910370 B)
- `retrieval_rag_answer_coverage.csv` (4664 B)
- `retrieval_rag_golden.jsonl` (40560 B)
- `retrieval_template.json` (1343 B)
- `run_base2.log` (2712 B)
- `run_base2.pid` (7 B)
- `run_eval.log` (16388 B)
- `run_final.log` (25369 B)
- `run_final2.log` (15171 B)
- `run_final3.log` (16575 B)
- `run_final4.log` (16556 B)
- `run_final5.log` (16542 B)
- `runtime.csv` (8245 B)
- `runtime_README.md` (12296 B)
- `runtime_emulator_summary.json` (12464 B)
- `runtime_identity_eval.csv` (761726 B)
- `runtime_manifest.json` (16586 B)
- `tasks_identity_all.jsonl` (218676 B)
- `tasks_ir_all.jsonl` (106465 B)
- `teacher_refs_A.log` (632 B)
- `teacher_refs_B.log` (936 B)
- `teacher_refs_workerA.log` (0 B)
- `teacher_refs_workerB.log` (0 B)
- `image_preserved/` (H2 r2 image CSV copies + r1), `teacher_ref/` (teacher reference JSONLs + meta), `preds/` + `logs/` (own inference outputs/logs), `r1/` (H2 r1 image CSV).

