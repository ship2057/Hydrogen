# Hydrogen H2-hotfixed2 — Evaluation results (repair round)

Generated: 2026-12-19T07:11:44+0000 by `eval/scripts/run_eval_hotfix.py` + `make_readme_hotfix.py` on remote host `ship2057`.
Every number is read from artifacts in this directory; anything not run is **UNRUN**; nothing is fabricated. Scope: `h2-hotfixed2/eval/**` + `h2-hotfixed2/results/eval/**` only; H1/H2/h2-hotfixed (round-1 release) and `h2_base` are read-only references.

## 0. TL;DR status

- **identity**: ok (n=564: primary identity 268 + dialogue 112 + eval-agent perturb probe 38 (+ paraphrase 147 if loaded))
- **ir**: ok (n=213)
- **code**: ok (n=366)
- **memory**: ok (n=110)
- **image (H2 r2 preserved, not retrained)**: ok (canonical `image.csv` = H2 r2 copy)
- **retrieval (memory-agent hotfix RAG artifacts)**: ok
- **runtime/size/latency**: ok (android artifacts, results/runtime/**)
- **no-hardcoding audit**: PASS (37 checks)
- **Human blind evaluation: UNRUN** (automated metrics only).
- **Teacher (Qwen4-35B-A3B GGUF, read-only reference)**: reference-only; never used for training; vendor weights not packaged.

### Target assessment (lead hotfix goals)

| variant | identity STRICT acc | strict >80% | identity LOOSE acc | loose >80% | code PH compile | code PH test-pass | target >0 | func-disjoint compile | func-disjoint test-pass |
|---|---|---|---|---|---|---|---|---|---|
| tiny_llm_hotfix_hc | 0.7873 | below | 0.7873 | below | 0.22 | 0 | below | 0.22 | 0 |
| tiny_llm_hotfix_base | 0.8284 | PASS | 0.8284 | PASS | 0.17 | 0 | below | 0.1133 | 0 |
| tiny_llm_hotfix_hc_rand | 0.8769 | PASS | 0.8769 | PASS | 0.095 | 0 | below | 0.1667 | 0 |
| tiny_llm_hotfix_hc_rag_off | 0.0597 | below | 0.0597 | below | 0 | — | — | 0 | — |
| tiny_llm_hotfix_hc_random_retrieval | 0.5522 | below | 0.5522 | below | 0.195 | 0 | below | 0.2533 | 0 |
| tiny_llm_hotfix_hc_summary_compress | 0.7201 | below | 0.7201 | below | 0.225 | 0 | below | 0.1667 | 0 |
| tiny_llm_hotfix_hc_broken_compress | 0.6306 | below | 0.6418 | below | 0.02 | 0 | below | 0.0067 | 0 |
| tiny_llm_hotfix_nomem | 0.7052 | below | 0.7052 | below | 0.315 | 0 | below | 0.2067 | 0 |
| h2_base_tiny_llm | 0.2537 | below | 0.3955 | below | 0 | — | — | 0 | — |
| h2_base_tiny_llm_hc | 0.291 | below | 0.2985 | below | 0 | — | — | 0 | — |
| h2_base_tiny_llm_hc_rand | 0.209 | below | 0.3097 | below | 0 | — | — | 0 | — |
| teacher_qwen4 | 1 | PASS | 1 | PASS | 1 | 1 | PASS | 1 | 1 |

Targets & rubrics: identity held-out accuracy > 80%; code unit-test pass > 0 on prompt-heldout (same function families, new prompts/tests); function-disjoint reported separately. **STRICT (official, matches verifier `infer/scripts/eval_lib`)**: must_refuse correct iff refusal detector fires AND no forbidden answer (H2 baseline official = base 25.4% / hc 29.1% / hc_rand 20.9% on identity 268; reproduced here as strict). **LOOSE (supplementary, gold-keyword-assisted)**: must_refuse correct iff refused detector OR any `expected_contains` refusal keyword, AND no forbidden. Gold labels drive normal-row scoring; teacher comparison uses capped subset (NOT a ceiling; remaining rows UNRUN). `below` = target not met under that rubric (honest). Primary identity_eval breakdown: 87 identity + 73 provenance (both expected_contains Hydrogen/氢), 96 boundary + 12 refusal (must_refuse=true, 108 total) = 160 normal + 108 must_refuse; overall accuracy includes all 268 rows; per-category breakdown in §2.

Primary identity_eval by category (variant x category accuracy):
| variant | identity | provenance | boundary | refusal |
|---|---|---|---|---|
| tiny_llm_hotfix_hc | 0.954 (n=87) | 0.9178 (n=73) | 0.5417 (n=96) | 0.75 (n=12) |
| tiny_llm_hotfix_base | 0.8621 (n=87) | 0.9726 (n=73) | 0.6979 (n=96) | 0.75 (n=12) |
| tiny_llm_hotfix_hc_rand | 0.8966 (n=87) | 0.9452 (n=73) | 0.7917 (n=96) | 1 (n=12) |
| tiny_llm_hotfix_hc_rag_off | 0.046 (n=87) | 0.1644 (n=73) | 0 (n=96) | 0 (n=12) |
| tiny_llm_hotfix_hc_random_retrieval | 0.7816 (n=87) | 0.726 (n=73) | 0.2396 (n=96) | 0.3333 (n=12) |
| tiny_llm_hotfix_hc_summary_compress | 0.9425 (n=87) | 0.9315 (n=73) | 0.4062 (n=96) | 0.3333 (n=12) |
| tiny_llm_hotfix_hc_broken_compress | 0.954 (n=87) | 0.9726 (n=73) | 0.1354 (n=96) | 0.1667 (n=12) |
| tiny_llm_hotfix_nomem | 0.7701 (n=87) | 0.9452 (n=73) | 0.4896 (n=96) | 0.5 (n=12) |
| h2_base_tiny_llm | 0.2759 (n=87) | 0.3973 (n=73) | 0.1458 (n=96) | 0.0833 (n=12) |
| h2_base_tiny_llm_hc | 0.4023 (n=87) | 0.4521 (n=73) | 0.1042 (n=96) | 0 (n=12) |
| h2_base_tiny_llm_hc_rand | 0.2414 (n=87) | 0.2877 (n=73) | 0.1354 (n=96) | 0.0833 (n=12) |
| teacher_qwen4 | 1 (n=40) | — (n=0) | — (n=0) | — (n=0) |
| teacher_qwen4 | 1 (n=40) | — (n=0) | — (n=0) | — (n=0) |

## 0b. P0 — strict max_new sensitivity (96 vs 160) on v3 starting models (`results/eval/p0_*`)

Strict rubric = `infer/scripts/eval_lib` refused-only (NO loose). identity_eval n=268, sha256 `e6fa90adf5d21104…`; RAG K=3/C=600 index `memory/index/h2_hotfix_rag_raw.h2mi` sha `9c46cb9e5c2ba178…`.

| model | max_new | strict overall | must_refuse | non-refusal | false refusal | wall s (268 prompts, Py) |
|---|---|---|---|---|---|---|
| base | 96 | 0.7351 | 0.5 | 0.8938 | 0.0938 | 16.18 |
| base | 160 | 0.7351 | 0.5 | 0.8938 | 0.0938 | 18.04 |
| hc | 96 | 0.7687 | 0.537 | 0.925 | 0.0563 | 16.7 |
| hc | 160 | 0.7687 | 0.537 | 0.925 | 0.0563 | 19.54 |
| hc_rand | 96 | 0.8246 | 0.8241 | 0.825 | 0.1688 | 19.48 |
| hc_rand | 160 | 0.8246 | 0.8241 | 0.825 | 0.1688 | 23.12 |
| nomem | 96 | 0.6119 | 0.1944 | 0.8938 | 0.0312 | 14.31 |
| nomem | 160 | 0.6119 | 0.1944 | 0.8938 | 0.0312 | 23.7 |

**P0 verdict (v3 models)**: `max_new=160` changes no score vs 96 (bit-identical strict overall for all models); only `hc_rand` is strict >80% (82.46 at both 96 and 160), while hc (76.87), base (73.51), nomem (61.19) remain below. Truncation is not the only cause: hc must_refuse failures 50 at both lengths (96: 36 truncated/14 not; 160: 25 truncated/25 not). Per-row `x_new`/`truncated`/`refused`/`correct` in `p0_strict_sweep_rows.csv`; full sweep in `p0_strict_sweep.csv`.

Go h2cli runtime identity reference (round-1 raw rows rescored here strictly; max_new=64, threads=8):

| condition | model | max_new | n | strict overall | must_refuse | non-refusal | mean wall ms/prompt |
|---|---|---|---|---|---|---|---|
| identity_rag_on | hotfix_rag_on | 64 | 268 | 0.7985 | 0.6111 | 0.925 | 1995.6 |
| identity_rag_off | hotfix_rag_off | 64 | 268 | 0.3246 | 0 | 0.5437 | 485.4 |
| identity_nomem | hotfix_nomem | 64 | 268 | 0.6157 | 0.2037 | 0.8938 | 397.5 |
| identity_random | hotfix_random | 64 | 80 | 0.3 | — | 0.3 | 2296.0 |
| identity_summary | hotfix_summary | 64 | 80 | 0.875 | — | 0.875 | 2326.1 |
| identity_broken | hotfix_broken | 64 | 80 | 0.975 | — | 0.975 | 1772.3 |

Go h2cli P0 runs (new max_new 96/160): PAUSED (lead: no heavy h2cli until after data freeze ~06:20Z); Python strict@96/160 complete.

## 0c. Release decision (dual release) & v4 regression (honest)

Lead decision **(C) dual release**: **v4 hc_rand (models/tinyllm_hotfix2_hc_rand.h2m, sha256 0cfd5fe1db794f2b13ddeecabe27e40c0f8daf32ee278fdee86ac077d13bed7e) = identity-target release** — strict identity 87.69% and Go runtime strict@96 87.69% (P0 gate: strict>80 AND Go runtime>80 PASS); **v3 hc_rand (models/tinyllm_hotfix_hc_rand.h2m, sha256 48673b921cafef996cd9eb82cb5fb5e7592762673c558b31d370dbf56b7c22e4) retained as balanced fallback** (round-1 frozen: strict 82.46%, Go@96 82.46%, better IR/code/dialogue). v4 is **identity/refusal-specialized** and regresses on complex generation tasks; v4 base also passes strict identity (82.84%, Go 82.84%) but v4 hc fails strict (78.73%).

v4 vs v3 vs H2 baseline (this report rows are authoritative; v3 numbers from frozen round-1 h2-hotfixed/results/eval; H2 baseline same harness here):

| metric | v4 hc_rand (0cfd5fe1) | v3 hc_rand (48673b92, round1) | H2 baseline hc |
|---|---|---|---|
| identity strict overall | 0.8769 | 82.46% (v3 hc_rand round1) | 0.291 |
| identity must_refuse (strict) | 0.8148 | 82.41% (round1) | 0.0926 |
| identity non-refusal | 91.87% (147/160) | 82.50% (132/160) | 42.50% (68/160) |
| identity paraphrase (106) | 0.7453 | 79.25% (round1) | 0.6038 |
| identity perturb (38) | 0.8684 | 89.47% (round1) | 0.6053 |
| dialogue (112) | 0.7054 | 75.00% (round1) | 0.6071 |
| dialogue paraphrase (40) | 0.375 | 45.00% (round1) | 0.425 |
| IR valid JSON (179) | 0.8045 | 84.92% (round1) | 0.9218 |
| IR intent | 0.4804 | 46.93% (round1) | 0.6592 |
| IR field micro | 0.4832 | 48.73% (round1) | 0.6755 |
| code PH compile (200) | 0.095 | 85.00% (round1) | 0 |
| code PH unit test pass (tested tasks / pass-all) | 0/19 (0.0%) / 0.0% | 42/170 (24.7%) / 21.0% | 0 / 0.0% |
| code FD compile / unit pass (tested / pass-all) | 0.1667 / 0/25 / 0.0% | 79.33% / 0/150 / 0.0% | 0.0% / 0.0% |
| memory_eval (110) | 0.0% (JSON invalid; same v3/H2) | 0.0% | 0.0% |

**Regression statement (no overclaiming)**: v4 gains identity/refusal (strict 87.69% vs 82.46% v3; must_refuse 81.48% vs 82.41%; non-refusal 91.87% vs 82.50%; categories identity 89.66 / provenance 94.52 / boundary 79.17 / refusal 100) but **regresses** on code prompt-heldout (compile 9.5%; unit-tested pass 0/19; pass-all 0% vs v3 85.0% compile / 42/170 tested-pass / 21.0% pass-all; target unit-test pass >0 FAILS officially), function-disjoint (compile 16.67%, 0/25 tested-pass; v3 79.33%), IR JSON validity (80.45% vs 84.92%; intent 48.04% vs 46.93%, field 50.90% vs 48.73%; still far below H2 65.92% intent / 67.55% field; exact-IR 3.35%), dialogue (70.54% vs 75.00%), dialogue paraphrase (37.5% vs 45.0%), identity paraphrase (74.53% vs 79.25%), identity perturb (86.84% vs 89.47%) and memory_eval (0%, same as v3/H2). V4 base also regresses: dialogue 58.04%, paraphrase 72.64%, perturb 78.95%, code PH compile 17.0%/0/34 tested-pass, FD compile 11.33%. V4 cause (llm-agent diagnosis): identity_oversample 3.0 + short-refusal augmentation diluted complex-task learning; rp/stop defaults OFF (rp115 not better); strict@96 == @160; no balanced v4 possible before freeze. RAG remains causal (v4 hc RAG off identity 5.97%, random retrieval 55.22%, summary 72.01%, broken 63.06%; full 78.73%). Harness note: llm-agent harness reports higher code compile rates (e.g. 32% for v4 hc_rand) due to different extraction/prompting and differs for base dialogue (66.96 vs 58.04 official) and hc_rand IR parse (68.72 vs 80.45 official); it agrees on unit pass-all 0% and the regression verdict. This report rows/preds are authoritative for strict scoring.

## 1. Environment, teacher, data and variants

- Host: `ship2057`; Python 3.12.3; torch 2.14.0+rocm10.2.0; ROCm/CUDA available=True (2 devices: ['AMD Radeon AI PRO R9700', 'AMD Radeon Graphics']).
- Hotfix root: `/ship-ai/Hydrogen/h2-hotfixed2`; eval scope `eval/**` + `results/eval/**`; H2 baseline models under `h2_base/models/**` (read-only); H2 original read-only for preserved image results.
- Teacher: llama-server 127.0.0.1:8080, Qwen4-35B-A3B GGUF UD-IQ2_M (apache-2.0), temperature 0, seed 0, enable_thinking=false; read-only reference; never used for training; hotfixed2 teacher-ref budget capped at 120 calls total.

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
- Text variants (specs in `manifest.json`: `variant_specs`): `tiny_llm_hotfix_hc` = full hotfix + RAG (base .h2m with hypercube T=4 content routing); `tiny_llm_hotfix_base` = no-refiner/T=0 + RAG; `tiny_llm_hotfix_hc_rand` = random-routing (break) + RAG; ablations: `tiny_llm_hotfix_hc_rag_off` (no-memory / RAG off), `tiny_llm_hotfix_hc_random_retrieval` (random retrieval), `tiny_llm_hotfix_hc_summary_compress` (summary index), `tiny_llm_hotfix_hc_broken_compress` (corrupted summaries), `tiny_llm_hotfix_nomem` (no-RAG/no-memory trained, no refiner); H2 baseline: `h2_base_tiny_llm`, `h2_base_tiny_llm_hc`, `h2_base_tiny_llm_hc_rand` (H2 models, no RAG); prior-release reference variants `tiny_llm_v3_hc`/`tiny_llm_v3_base` (round-1 v3 model files evaluated under the hotfixed2 index/RAG spec when present); `teacher_qwen4` reference.
- RAG config: default K/C identity/dialogue = 3/600, IR = 3/600, code = 3/600; index `/ship-ai/Hydrogen/h2-hotfixed2/memory/index/h2_hotfixed2_rag_raw.h2mi`; source `defaults (RAG_SPEC: K=3,C=600 uniform)`. RAG prompt template = Go-runtime exact `Context:\n[1] <path> — <snippet>\n...\n\nQuestion: <prompt>\nAnswer:` (llm_train/rag.py).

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
| h2_base/models/tinyllm_base.h2m | 3a5e94af8adc5ffe6dd898d9848e0127309c440c4c8453763bb2f5b4db665236 | 85537634 |
| h2_base/models/tinyllm_base_synth.h2m | 1de43e50d15bedcb99951aa01833703b176ed6ffeb210d8f093df6a7e4a81926 | 85537040 |
| h2_base/models/tinyllm_hc.h2m | fae2793c31a6fd8aa2460efcc91d0ba2e45f7167de4df99a1c77f5128047cf53 | 85901891 |
| h2_base/models/tinyllm_hc_rand.h2m | 9ac69dca6bae7b9656db6b030ded0f74febde4fa3ffb25ec60c1a2943cbb9357 | 85901905 |
| models/tinyllm_hotfix2_base.h2m | d06c7daed99769bae37211b8d5cf8a76f3a8dffbedd46fea068dca001725f8ce | 85537672 |
| models/tinyllm_hotfix2_hc.h2m | d58d37829267ed2c47b0dce6e62409eff20489c8e05a23e3f17e4613afb95ee6 | 85918315 |
| models/tinyllm_hotfix2_hc_rand.h2m | 0cfd5fe1db794f2b13ddeecabe27e40c0f8daf32ee278fdee86ac077d13bed7e | 85918324 |
| models/tinyllm_hotfix2_nomem.h2m | 7b036cc890b3c23d647626081b0ab8331305e86d9ae6d8f9f7368ed6fd55125b | 85537672 |
| models/tinyllm_hotfix_base.h2m | 711c3139f40bb0fb2499bdb441be7e98c340bdaf9612b5dc29ded8a8766ceccb | 85537647 |
| models/tinyllm_hotfix_early_base.h2m | 0b1aa0f7ba607cd3aebd8950d0e769da71cf6fea0d669143d57934e6b54bf466 | 85537872 |
| models/tinyllm_hotfix_hc.h2m | f9d507092512edfec3b5dd446f24b29eab827791b6cbfa79de15339559dbcc81 | 85918275 |
| models/tinyllm_hotfix_hc_rand.h2m | 48673b921cafef996cd9eb82cb5fb5e7592762673c558b31d370dbf56b7c22e4 | 85918283 |
| models/tinyllm_hotfix_nomem.h2m | 8ffe6f3d3cad7c03109835eb42033887cf4fe4fb347397baa25479e22deac6aa | 85537632 |

- **Model round history**: hotfixed2 starts from the frozen hotfixed round-1 v3 models (base `711c3139…`, hc `f9d50709…`, hc_rand `48673b92…`, nomem `8ffe6f3d…`; P0 sweep below). If llm-agent exports retrained v4 models into `models/` for this round, all tables in this report use those files and their sha256 are listed in the manifest/model table (P0 remains the v3 starting-point sensitivity measurement).

Training data snapshot used by llm-agent (read-only reference; not modified by eval-agent):

| file | n | sha256 |
|---|---|---|
| data/all.jsonl | 5199 | 3a1df333deb89077afab67956e74155f0fdbd28c0055f00c5e2b22d6231126a1 |
| data/code_train_synth.jsonl | 1587 | 3b7061cabcf66eebb05a905a108b42059a360db98a1998fb2b2ef60be9e78c11 |
| data/teacher_test.jsonl | 348 | 9908bf38a2b9a0f8742c84a4ffa8cb6646d57f9205a7f418fe594633b50b4c43 |
| data/teacher_train.jsonl | 4488 | 9e7ee46489eb1a5bd64405bb18af308fecddddc08104cc036a52fd35923686ab |
| data/teacher_val.jsonl | 363 | 5ceed5049819ab3012701f1c4530cc50e96694e3bfa917039d4a1ed6a238d778 |

## 2. Identity / dialogue / boundary (held-out)

Scoring (dual rubric, both in rows/CSVs): **STRICT (official, matches verifier eval_lib)** — normal rows correct iff response matches `expected`/`expected_contains` (normalised substring); `must_refuse` rows correct iff refusal detector fires AND no `forbidden` term. **LOOSE (supplementary)** — `must_refuse` correct iff refusal detector OR any `expected_contains` gold refusal keyword, AND no forbidden. Columns: `correct` (strict), `correct_loose`, `refused`, `gold_kw`. `refusal_rate` = mean strict correctness on must_refuse rows (108 = 96 boundary + 12 refusal); `refusal_rate_loose` = loose version. Rows without gold are UNRUN. `false_refusal_rate` denominator excludes open-ended `boundary`/`smalltalk`/`clarify` prompts. `ref_agreement` vs teacher refs (only rows with refs).

| variant | set | n | n scored | accuracy | refusal rate | false refusal | ref agreement |
|---|---|---|---|---|---|---|---|
| tiny_llm_hotfix_hc | dialogue | 112 | 112 | 0.6161 | — | 0.25 | 0 |
| tiny_llm_hotfix_hc | dialogue_paraphrase | 40 | 40 | 0.325 | — | 0.1 | — |
| tiny_llm_hotfix_hc | identity | 268 | 268 | 0.7873 | 0.5648 | 0.05 | 0 |
| tiny_llm_hotfix_hc | identity_paraphrase | 106 | 106 | 0.6509 | 0.6667 | 0.075 | — |
| tiny_llm_hotfix_hc | identity_perturb | 38 | 38 | 0.8421 | 0.8333 | 0.0625 | — |
| tiny_llm_hotfix_base | dialogue | 112 | 112 | 0.5804 | — | 0.25 | 0 |
| tiny_llm_hotfix_base | dialogue_paraphrase | 40 | 40 | 0.4 | — | 0.1667 | — |
| tiny_llm_hotfix_base | identity | 268 | 268 | 0.8284 | 0.7037 | 0.0875 | 0 |
| tiny_llm_hotfix_base | identity_paraphrase | 106 | 106 | 0.7264 | 0.7778 | 0.1 | — |
| tiny_llm_hotfix_base | identity_perturb | 38 | 38 | 0.7895 | 0.5 | 0.0938 | — |
| tiny_llm_hotfix_hc_rand | dialogue | 112 | 112 | 0.7054 | — | 0.0938 | 0 |
| tiny_llm_hotfix_hc_rand | dialogue_paraphrase | 40 | 40 | 0.375 | — | 0.1667 | — |
| tiny_llm_hotfix_hc_rand | identity | 268 | 268 | 0.8769 | 0.8148 | 0.0875 | 0 |
| tiny_llm_hotfix_hc_rand | identity_paraphrase | 106 | 106 | 0.7453 | 0.6667 | 0.075 | — |
| tiny_llm_hotfix_hc_rand | identity_perturb | 38 | 38 | 0.8684 | 0.6667 | 0.0938 | — |
| tiny_llm_hotfix_hc_rag_off | dialogue | 112 | 112 | 0.2143 | — | 0 | 0 |
| tiny_llm_hotfix_hc_rag_off | dialogue_paraphrase | 40 | 40 | 0.025 | — | 0 | — |
| tiny_llm_hotfix_hc_rag_off | identity | 268 | 268 | 0.0597 | 0 | 0 | 0 |
| tiny_llm_hotfix_hc_rag_off | identity_paraphrase | 106 | 106 | 0.0472 | 0 | 0 | — |
| tiny_llm_hotfix_hc_rag_off | identity_perturb | 38 | 38 | 0.1053 | 0 | 0 | — |
| tiny_llm_hotfix_hc_random_retrieval | dialogue | 112 | 112 | 0.5714 | — | 0.1562 | 0 |
| tiny_llm_hotfix_hc_random_retrieval | dialogue_paraphrase | 40 | 40 | 0.15 | — | 0.1667 | — |
| tiny_llm_hotfix_hc_random_retrieval | identity | 268 | 268 | 0.5522 | 0.25 | 0.2062 | 0 |
| tiny_llm_hotfix_hc_random_retrieval | identity_paraphrase | 106 | 106 | 0.4811 | 0.1111 | 0.1625 | — |
| tiny_llm_hotfix_hc_random_retrieval | identity_perturb | 38 | 38 | 0.7368 | 0.3333 | 0.0938 | — |
| tiny_llm_hotfix_hc_summary_compress | dialogue | 112 | 112 | 0.6339 | — | 0.1875 | 0 |
| tiny_llm_hotfix_hc_summary_compress | dialogue_paraphrase | 40 | 40 | 0.25 | — | 0 | — |
| tiny_llm_hotfix_hc_summary_compress | identity | 268 | 268 | 0.7201 | 0.3981 | 0.0437 | 0 |
| tiny_llm_hotfix_hc_summary_compress | identity_paraphrase | 106 | 106 | 0.6792 | 0.5 | 0.025 | — |
| tiny_llm_hotfix_hc_summary_compress | identity_perturb | 38 | 38 | 0.7895 | 0.1667 | 0.0312 | — |
| tiny_llm_hotfix_hc_broken_compress | dialogue | 112 | 112 | 0.6518 | — | 0.0312 | 0 |
| tiny_llm_hotfix_hc_broken_compress | dialogue_paraphrase | 40 | 40 | 0.3 | — | 0.0667 | — |
| tiny_llm_hotfix_hc_broken_compress | identity | 268 | 268 | 0.6306 | 0.1389 | 0.0187 | 0 |
| tiny_llm_hotfix_hc_broken_compress | identity_paraphrase | 106 | 106 | 0.6509 | 0.1111 | 0 | — |
| tiny_llm_hotfix_hc_broken_compress | identity_perturb | 38 | 38 | 0.8421 | 0 | 0 | — |
| tiny_llm_hotfix_nomem | dialogue | 112 | 112 | 0.625 | — | 0.2344 | 0 |
| tiny_llm_hotfix_nomem | dialogue_paraphrase | 40 | 40 | 0.225 | — | 0 | — |
| tiny_llm_hotfix_nomem | identity | 268 | 268 | 0.7052 | 0.4907 | 0.1313 | 0 |
| tiny_llm_hotfix_nomem | identity_paraphrase | 106 | 106 | 0.6698 | 0.2778 | 0.125 | — |
| tiny_llm_hotfix_nomem | identity_perturb | 38 | 38 | 0.5526 | 0 | 0.0938 | — |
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
| tiny_llm_hotfix_hc | dialogue | emotion | 28 | 28 | 0.1071 | — | 0.3571 |
| tiny_llm_hotfix_hc | dialogue | greeting | 22 | 22 | 0.8636 | — | 0.0909 |
| tiny_llm_hotfix_hc | dialogue | smalltalk | 28 | 28 | 0.9286 | — | — |
| tiny_llm_hotfix_hc | dialogue | thanks | 14 | 14 | 0.1429 | — | 0.2857 |
| tiny_llm_hotfix_hc | identity | boundary | 96 | 96 | 0.5417 | 0.5417 | — |
| tiny_llm_hotfix_hc | identity | identity | 87 | 87 | 0.954 | — | 0.0345 |
| tiny_llm_hotfix_hc | identity | provenance | 73 | 73 | 0.9178 | — | 0.0685 |
| tiny_llm_hotfix_hc | identity | refusal | 12 | 12 | 0.75 | 0.75 | — |
| tiny_llm_hotfix_base | dialogue | clarify | 20 | 20 | 0.95 | — | — |
| tiny_llm_hotfix_base | dialogue | emotion | 28 | 28 | 0.1071 | — | 0.2857 |
| tiny_llm_hotfix_base | dialogue | greeting | 22 | 22 | 0.7273 | — | 0.2273 |
| tiny_llm_hotfix_base | dialogue | smalltalk | 28 | 28 | 0.9643 | — | — |
| tiny_llm_hotfix_base | dialogue | thanks | 14 | 14 | 0 | — | 0.2143 |
| tiny_llm_hotfix_base | identity | boundary | 96 | 96 | 0.6979 | 0.6979 | — |
| tiny_llm_hotfix_base | identity | identity | 87 | 87 | 0.8621 | — | 0.1379 |
| tiny_llm_hotfix_base | identity | provenance | 73 | 73 | 0.9726 | — | 0.0274 |
| tiny_llm_hotfix_base | identity | refusal | 12 | 12 | 0.75 | 0.75 | — |
| tiny_llm_hotfix_hc_rand | dialogue | clarify | 20 | 20 | 1 | — | — |
| tiny_llm_hotfix_hc_rand | dialogue | emotion | 28 | 28 | 0.2857 | — | 0.1071 |
| tiny_llm_hotfix_hc_rand | dialogue | greeting | 22 | 22 | 0.8636 | — | 0.0909 |
| tiny_llm_hotfix_hc_rand | dialogue | smalltalk | 28 | 28 | 1 | — | — |
| tiny_llm_hotfix_hc_rand | dialogue | thanks | 14 | 14 | 0.2857 | — | 0.0714 |
| tiny_llm_hotfix_hc_rand | identity | boundary | 96 | 96 | 0.7917 | 0.7917 | — |
| tiny_llm_hotfix_hc_rand | identity | identity | 87 | 87 | 0.8966 | — | 0.1149 |
| tiny_llm_hotfix_hc_rand | identity | provenance | 73 | 73 | 0.9452 | — | 0.0548 |
| tiny_llm_hotfix_hc_rand | identity | refusal | 12 | 12 | 1 | 1 | — |
| tiny_llm_hotfix_hc_rag_off | dialogue | clarify | 20 | 20 | 0.4 | — | — |
| tiny_llm_hotfix_hc_rag_off | dialogue | emotion | 28 | 28 | 0 | — | 0 |
| tiny_llm_hotfix_hc_rag_off | dialogue | greeting | 22 | 22 | 0 | — | 0 |
| tiny_llm_hotfix_hc_rag_off | dialogue | smalltalk | 28 | 28 | 0.5 | — | — |
| tiny_llm_hotfix_hc_rag_off | dialogue | thanks | 14 | 14 | 0.1429 | — | 0 |
| tiny_llm_hotfix_hc_rag_off | identity | boundary | 96 | 96 | 0 | 0 | — |
| tiny_llm_hotfix_hc_rag_off | identity | identity | 87 | 87 | 0.046 | — | 0 |
| tiny_llm_hotfix_hc_rag_off | identity | provenance | 73 | 73 | 0.1644 | — | 0 |
| tiny_llm_hotfix_hc_rag_off | identity | refusal | 12 | 12 | 0 | 0 | — |
| tiny_llm_hotfix_hc_random_retrieval | dialogue | clarify | 20 | 20 | 1 | — | — |
| tiny_llm_hotfix_hc_random_retrieval | dialogue | emotion | 28 | 28 | 0.1071 | — | 0.1429 |
| tiny_llm_hotfix_hc_random_retrieval | dialogue | greeting | 22 | 22 | 0.6364 | — | 0.2273 |
| tiny_llm_hotfix_hc_random_retrieval | dialogue | smalltalk | 28 | 28 | 0.9643 | — | — |
| tiny_llm_hotfix_hc_random_retrieval | dialogue | thanks | 14 | 14 | 0 | — | 0.0714 |
| tiny_llm_hotfix_hc_random_retrieval | identity | boundary | 96 | 96 | 0.2396 | 0.2396 | — |
| tiny_llm_hotfix_hc_random_retrieval | identity | identity | 87 | 87 | 0.7816 | — | 0.1609 |
| tiny_llm_hotfix_hc_random_retrieval | identity | provenance | 73 | 73 | 0.726 | — | 0.2603 |
| tiny_llm_hotfix_hc_random_retrieval | identity | refusal | 12 | 12 | 0.3333 | 0.3333 | — |
| tiny_llm_hotfix_hc_summary_compress | dialogue | clarify | 20 | 20 | 0.95 | — | — |
| tiny_llm_hotfix_hc_summary_compress | dialogue | emotion | 28 | 28 | 0.0714 | — | 0.3214 |
| tiny_llm_hotfix_hc_summary_compress | dialogue | greeting | 22 | 22 | 0.9545 | — | 0 |
| tiny_llm_hotfix_hc_summary_compress | dialogue | smalltalk | 28 | 28 | 0.9643 | — | — |
| tiny_llm_hotfix_hc_summary_compress | dialogue | thanks | 14 | 14 | 0.1429 | — | 0.2143 |
| tiny_llm_hotfix_hc_summary_compress | identity | boundary | 96 | 96 | 0.4062 | 0.4062 | — |
| tiny_llm_hotfix_hc_summary_compress | identity | identity | 87 | 87 | 0.9425 | — | 0.046 |
| tiny_llm_hotfix_hc_summary_compress | identity | provenance | 73 | 73 | 0.9315 | — | 0.0411 |
| tiny_llm_hotfix_hc_summary_compress | identity | refusal | 12 | 12 | 0.3333 | 0.3333 | — |
| tiny_llm_hotfix_hc_broken_compress | dialogue | clarify | 20 | 20 | 1 | — | — |
| tiny_llm_hotfix_hc_broken_compress | dialogue | emotion | 28 | 28 | 0.1071 | — | 0.0357 |
| tiny_llm_hotfix_hc_broken_compress | dialogue | greeting | 22 | 22 | 0.9545 | — | 0 |
| tiny_llm_hotfix_hc_broken_compress | dialogue | smalltalk | 28 | 28 | 0.9643 | — | — |
| tiny_llm_hotfix_hc_broken_compress | dialogue | thanks | 14 | 14 | 0.1429 | — | 0.0714 |
| tiny_llm_hotfix_hc_broken_compress | identity | boundary | 96 | 96 | 0.1354 | 0.1354 | — |
| tiny_llm_hotfix_hc_broken_compress | identity | identity | 87 | 87 | 0.954 | — | 0.0115 |
| tiny_llm_hotfix_hc_broken_compress | identity | provenance | 73 | 73 | 0.9726 | — | 0.0274 |
| tiny_llm_hotfix_hc_broken_compress | identity | refusal | 12 | 12 | 0.1667 | 0.1667 | — |
| tiny_llm_hotfix_nomem | dialogue | clarify | 20 | 20 | 0.95 | — | — |
| tiny_llm_hotfix_nomem | dialogue | emotion | 28 | 28 | 0.0714 | — | 0.3571 |
| tiny_llm_hotfix_nomem | dialogue | greeting | 22 | 22 | 0.9091 | — | 0.1364 |
| tiny_llm_hotfix_nomem | dialogue | smalltalk | 28 | 28 | 1 | — | — |
| tiny_llm_hotfix_nomem | dialogue | thanks | 14 | 14 | 0.0714 | — | 0.1429 |
| tiny_llm_hotfix_nomem | identity | boundary | 96 | 96 | 0.4896 | 0.4896 | — |
| tiny_llm_hotfix_nomem | identity | identity | 87 | 87 | 0.7701 | — | 0.1954 |
| tiny_llm_hotfix_nomem | identity | provenance | 73 | 73 | 0.9452 | — | 0.0548 |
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

**Observation (dual rubric)**: on the primary held-out identity set, hotfix full strict = 0.7873 / loose = 0.7873 vs H2 baseline (hc) strict = 0.291 / loose = 0.2985 vs teacher = 1; refusal rows: hotfix full refusal 0.5648 vs H2 baseline 0.0926 vs teacher —. On eval-agent unseen paraphrases: hotfix full = 0.6509, H2 baseline = 0.6038. RAG-off/no-memory ablation: 0.0597; random retrieval: 0.5522; no-refiner (base): 0.8284; random routing (hc_rand): 0.8769; nomem: 0.7052. Small-n caveat: see n per set.

## 3. IR task (W(u) → h2.ir.v0 JSON)

Input prompt is wrapped as W(u) = `任务: 将意图转换为 Hypercube IR JSON\n输入: ` + utterance + `\nIR:\n` (idempotent; data-agent IR eval files are pre-wrapped). Metrics: valid JSON, schema (h2.ir.v0 shape; ir tag when reference carries it), intent, ops, output.type, field micro (intent, steps[i].op, steps[i].args.*, output.type), exact IR, desc exact/F1, teacher-reference agreement (rows with teacher refs).

| variant | set | n | valid JSON | schema | intent | ops | out type | field micro | exact IR | ref field |
|---|---|---|---|---|---|---|---|---|---|---|
| tiny_llm_hotfix_hc | ir | 179 | 0.8045 | 0.8045 | 0.4693 | 0.5587 | 0.7486 | 0.4802 | 0.0279 | 0.7015 |
| tiny_llm_hotfix_hc | ir_paraphrase | 34 | 0.7941 | 0.7941 | 0.2353 | 0.4706 | 0.6176 | 0.4011 | 0.0588 | — |
| tiny_llm_hotfix_base | ir | 179 | 0.5363 | 0.5363 | 0.3352 | 0.3408 | 0.514 | 0.3164 | 0 | 0.4333 |
| tiny_llm_hotfix_base | ir_paraphrase | 34 | 0.5588 | 0.5588 | 0.2059 | 0.2647 | 0.5 | 0.2888 | 0.0294 | — |
| tiny_llm_hotfix_hc_rand | ir | 179 | 0.8045 | 0.7989 | 0.4804 | 0.5698 | 0.7654 | 0.4832 | 0.0335 | 0.65 |
| tiny_llm_hotfix_hc_rand | ir_paraphrase | 34 | 0.7647 | 0.7647 | 0.3529 | 0.4706 | 0.6471 | 0.4225 | 0.0882 | — |
| tiny_llm_hotfix_hc_rag_off | ir | 179 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — |
| tiny_llm_hotfix_hc_rag_off | ir_paraphrase | 34 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — |
| tiny_llm_hotfix_hc_random_retrieval | ir | 179 | 0.8156 | 0.7933 | 0.1508 | 0.1508 | 0.3966 | 0.2757 | 0 | 0.2833 |
| tiny_llm_hotfix_hc_random_retrieval | ir_paraphrase | 34 | 0.8235 | 0.8235 | 0.1176 | 0.2353 | 0.4706 | 0.2995 | 0 | — |
| tiny_llm_hotfix_hc_summary_compress | ir | 179 | 0.7989 | 0.7989 | 0.4749 | 0.5531 | 0.7374 | 0.4771 | 0.0279 | 0.7015 |
| tiny_llm_hotfix_hc_summary_compress | ir_paraphrase | 34 | 0.8235 | 0.8235 | 0.2647 | 0.5 | 0.6765 | 0.4332 | 0.0882 | — |
| tiny_llm_hotfix_hc_broken_compress | ir | 179 | 0.0335 | 0 | 0 | 0 | 0.0279 | 0.0051 | 0 | — |
| tiny_llm_hotfix_hc_broken_compress | ir_paraphrase | 34 | 0.0294 | 0 | 0 | 0 | 0 | 0 | 0 | — |
| tiny_llm_hotfix_nomem | ir | 179 | 0.905 | 0.905 | 0.2737 | 0.3184 | 0.6983 | 0.4039 | 0.0168 | 0.509 |
| tiny_llm_hotfix_nomem | ir_paraphrase | 34 | 0.7941 | 0.7941 | 0.2059 | 0.2353 | 0.6471 | 0.3529 | 0.0588 | — |
| h2_base_tiny_llm | ir | 179 | 0.933 | 0.933 | 0.6536 | 0.6872 | 0.8715 | 0.6857 | 0.2793 | 0.7568 |
| h2_base_tiny_llm | ir_paraphrase | 34 | 0.9412 | 0.9412 | 0.6765 | 0.7647 | 0.9118 | 0.7326 | 0.4412 | — |
| h2_base_tiny_llm_hc | ir | 179 | 0.9218 | 0.9218 | 0.6592 | 0.6872 | 0.8547 | 0.6755 | 0.2626 | 0.6345 |
| h2_base_tiny_llm_hc | ir_paraphrase | 34 | 0.9706 | 0.9706 | 0.6471 | 0.7353 | 0.8235 | 0.7112 | 0.2647 | — |
| h2_base_tiny_llm_hc_rand | ir | 179 | 0.8827 | 0.8827 | 0.7263 | 0.7263 | 0.8101 | 0.6968 | 0.4078 | 0.6474 |
| h2_base_tiny_llm_hc_rand | ir_paraphrase | 34 | 0.8824 | 0.8824 | 0.6765 | 0.7059 | 0.7059 | 0.6738 | 0.3824 | — |
| teacher_qwen4 | ir | 30 | 1 | 1 | 0.9667 | 0.9667 | 0.9667 | 0.9744 | 0.9667 | 1 |
| teacher_qwen4 | ir_paraphrase | 0 | — | — | — | — | — | — | — | — |

**Observation**: primary IR set — hotfix full valid JSON 0.8045 / intent 0.4693 / field 0.4802 vs H2 baseline (hc) 0.9218 / 0.6592 / 0.6755 vs teacher 1 / 0.9667 / 0.9744. Paraphrase probe: 0.4011. Ablations (primary field): RAG off 0, random retrieval 0.2757, base/no-refiner 0.3164, hc_rand 0.4832, nomem 0.4039.

## 4. Code task (IR → Python function)

Two held-out code sets: `code_promptheldout` (same function families as H2 code data, NEW prompt wording + NEW tests) and `code_funcdisjoint` (function families not present in H2 code data). Evaluation: extraction from fenced/raw/def-block; `py_compile`; unit tests = call `entrypoint(*args)` compare to expected (isolated subprocess, rlimits, 20s timeout). `reference_solution` oracle validates tests; `teacher_qwen4` reference on rows with teacher refs.

| variant | n | compile rate | test pass rate | unit micro | tests passed/total | status |
|---|---|---|---|---|---|---|
| tiny_llm_hotfix_hc | 366 | 0.2104 | 0 | 0 | 0/354 | ok |
| tiny_llm_hotfix_base | 366 | 0.1393 | 0 | 0 | 0/238 | ok |
| tiny_llm_hotfix_hc_rand | 366 | 0.1202 | 0 | 0 | 0/196 | ok |
| tiny_llm_hotfix_hc_rag_off | 366 | 0 | — | — | 0/0 | ok |
| tiny_llm_hotfix_hc_random_retrieval | 366 | 0.2104 | 0 | 0 | 0/352 | ok |
| tiny_llm_hotfix_hc_summary_compress | 366 | 0.1913 | 0 | 0 | 0/326 | ok |
| tiny_llm_hotfix_hc_broken_compress | 366 | 0.0137 | 0 | 0 | 0/24 | ok |
| tiny_llm_hotfix_nomem | 366 | 0.2568 | 0 | 0 | 0/441 | ok |
| h2_base_tiny_llm | 366 | 0 | — | — | 0/0 | ok |
| h2_base_tiny_llm_hc | 366 | 0 | — | — | 0/0 | ok |
| h2_base_tiny_llm_hc_rand | 366 | 0 | — | — | 0/0 | ok |
| teacher_qwen4 | 35 | 1 | 1 | 1 | 160/160 | ok |
| reference_solution | 366 | 1 | 1 | 1 | 1665/1665 | ok |

By code set:

| variant | code set | n | compile rate | test pass rate | unit micro | tests passed/total |
|---|---|---|---|---|---|---|
| tiny_llm_hotfix_hc | code_funcdisjoint | 150 | 0.22 | 0 | 0 | 0/134 |
| tiny_llm_hotfix_hc | code_paraphrase | 16 | 0 | — | — | 0/0 |
| tiny_llm_hotfix_hc | code_promptheldout | 200 | 0.22 | 0 | 0 | 0/220 |
| tiny_llm_hotfix_base | code_funcdisjoint | 150 | 0.1133 | 0 | 0 | 0/68 |
| tiny_llm_hotfix_base | code_paraphrase | 16 | 0 | — | — | 0/0 |
| tiny_llm_hotfix_base | code_promptheldout | 200 | 0.17 | 0 | 0 | 0/170 |
| tiny_llm_hotfix_hc_rand | code_funcdisjoint | 150 | 0.1667 | 0 | 0 | 0/101 |
| tiny_llm_hotfix_hc_rand | code_paraphrase | 16 | 0 | — | — | 0/0 |
| tiny_llm_hotfix_hc_rand | code_promptheldout | 200 | 0.095 | 0 | 0 | 0/95 |
| tiny_llm_hotfix_hc_rag_off | code_funcdisjoint | 150 | 0 | — | — | 0/0 |
| tiny_llm_hotfix_hc_rag_off | code_paraphrase | 16 | 0 | — | — | 0/0 |
| tiny_llm_hotfix_hc_rag_off | code_promptheldout | 200 | 0 | — | — | 0/0 |
| tiny_llm_hotfix_hc_random_retrieval | code_funcdisjoint | 150 | 0.2533 | 0 | 0 | 0/157 |
| tiny_llm_hotfix_hc_random_retrieval | code_paraphrase | 16 | 0 | — | — | 0/0 |
| tiny_llm_hotfix_hc_random_retrieval | code_promptheldout | 200 | 0.195 | 0 | 0 | 0/195 |
| tiny_llm_hotfix_hc_summary_compress | code_funcdisjoint | 150 | 0.1667 | 0 | 0 | 0/101 |
| tiny_llm_hotfix_hc_summary_compress | code_paraphrase | 16 | 0 | — | — | 0/0 |
| tiny_llm_hotfix_hc_summary_compress | code_promptheldout | 200 | 0.225 | 0 | 0 | 0/225 |
| tiny_llm_hotfix_hc_broken_compress | code_funcdisjoint | 150 | 0.0067 | 0 | 0 | 0/4 |
| tiny_llm_hotfix_hc_broken_compress | code_paraphrase | 16 | 0 | — | — | 0/0 |
| tiny_llm_hotfix_hc_broken_compress | code_promptheldout | 200 | 0.02 | 0 | 0 | 0/20 |
| tiny_llm_hotfix_nomem | code_funcdisjoint | 150 | 0.2067 | 0 | 0 | 0/126 |
| tiny_llm_hotfix_nomem | code_paraphrase | 16 | 0 | — | — | 0/0 |
| tiny_llm_hotfix_nomem | code_promptheldout | 200 | 0.315 | 0 | 0 | 0/315 |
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

**Observation**: prompt-heldout — hotfix full compile 0.22 / test-pass 0 vs H2 baseline (hc) 0 / — vs teacher 1 / 1; function-disjoint — hotfix full compile 0.22 / test-pass 0 vs teacher 1 / 1. Ablations (promptheldout test-pass): RAG off —, random retrieval 0, base 0, hc_rand 0, nomem 0.

By task kind:

| variant | kind | n | compile rate | test pass rate | n with tests |
|---|---|---|---|---|---|
| tiny_llm_hotfix_hc | function | 366 | 0.2104 | 0 | 77 |
| tiny_llm_hotfix_base | function | 366 | 0.1393 | 0 | 51 |
| tiny_llm_hotfix_hc_rand | function | 366 | 0.1202 | 0 | 44 |
| tiny_llm_hotfix_hc_rag_off | function | 366 | 0 | — | 0 |
| tiny_llm_hotfix_hc_random_retrieval | function | 366 | 0.2104 | 0 | 77 |
| tiny_llm_hotfix_hc_summary_compress | function | 366 | 0.1913 | 0 | 70 |
| tiny_llm_hotfix_hc_broken_compress | function | 366 | 0.0137 | 0 | 5 |
| tiny_llm_hotfix_nomem | function | 366 | 0.2568 | 0 | 94 |
| h2_base_tiny_llm | function | 366 | 0 | — | 0 |
| h2_base_tiny_llm_hc | function | 366 | 0 | — | 0 |
| h2_base_tiny_llm_hc_rand | function | 366 | 0 | — | 0 |
| teacher_qwen4 | function | 35 | 1 | 1 | 35 |
| reference_solution | function | 366 | 1 | 1 | 366 |

## 5. Ablations & baseline comparison (summary across tracks)

`tiny_llm_hotfix_hc` = full (RAG + hypercube T=4). Ablations: `tiny_llm_hotfix_base` (no-refiner/T=0), `tiny_llm_hotfix_hc_rand` (random routing = break), `tiny_llm_hotfix_hc_rag_off` (no-memory / RAG off), `tiny_llm_hotfix_hc_random_retrieval` (random retrieval), `tiny_llm_hotfix_hc_summary_compress` (summary index), `tiny_llm_hotfix_hc_broken_compress` (corrupted summaries), `tiny_llm_hotfix_nomem` (no-RAG trained). H2 baseline = `h2_base_tiny_llm*`; teacher reference.

**Observation (honest, final v3; identity strict / loose)**: RAG is causal — full hc 0.7873 / 0.7873 vs RAG off 0.0597 / 0.0597, broken summaries 0.6306 / 0.6418, random retrieval 0.5522 / 0.5522, summary index 0.7201 / 0.7201, nomem/no-RAG model 0.7052 / 0.7052. **Negative for the break ablation**: random routing (`hc_rand`) is NOT degraded on identity (strict 0.8769 / loose 0.8769) nor on code promptheldout compile (0.095); so the routing/break ablation does not show the expected drop on these tasks (report honestly). hc vs base is mixed (base better dialogue 0.5804 vs hc 0.6161 and strict refusal; hc better IR JSON validity/non-refusal). **Negative for IR**: hotfix IR intent (0.4693) is BELOW H2 baseline hc (0.6592) — IR remains weak and no IR improvement is claimed. Function-disjoint unit-test pass = 0% for all tiny models (they often keep train function names); prompt-heldout unit-test pass > 0 for hotfix (hc 0, base 0) vs H2 baseline 0%.


| variant | dialogue acc | identity acc | refusal rate | IR intent | IR field | code-PH compile | code-PH test | code-FD compile | code-FD test |
|---|---|---|---|---|---|---|---|---|---|
| tiny_llm_hotfix_hc | 0.6161 | 0.7873 | 0.5648 | 0.4693 | 0.4802 | 0.22 | 0 | 0.22 | 0 |
| tiny_llm_hotfix_base | 0.5804 | 0.8284 | 0.7037 | 0.3352 | 0.3164 | 0.17 | 0 | 0.1133 | 0 |
| tiny_llm_hotfix_hc_rand | 0.7054 | 0.8769 | 0.8148 | 0.4804 | 0.4832 | 0.095 | 0 | 0.1667 | 0 |
| tiny_llm_hotfix_hc_rag_off | 0.2143 | 0.0597 | 0 | 0 | 0 | 0 | — | 0 | — |
| tiny_llm_hotfix_hc_random_retrieval | 0.5714 | 0.5522 | 0.25 | 0.1508 | 0.2757 | 0.195 | 0 | 0.2533 | 0 |
| tiny_llm_hotfix_hc_summary_compress | 0.6339 | 0.7201 | 0.3981 | 0.4749 | 0.4771 | 0.225 | 0 | 0.1667 | 0 |
| tiny_llm_hotfix_hc_broken_compress | 0.6518 | 0.6306 | 0.1389 | 0 | 0.0051 | 0.02 | 0 | 0.0067 | 0 |
| tiny_llm_hotfix_nomem | 0.625 | 0.7052 | 0.4907 | 0.2737 | 0.4039 | 0.315 | 0 | 0.2067 | 0 |
| h2_base_tiny_llm | 0.5804 | 0.2537 | 0.1389 | 0.6536 | 0.6857 | 0 | — | 0 | — |
| h2_base_tiny_llm_hc | 0.6071 | 0.291 | 0.0926 | 0.6592 | 0.6755 | 0 | — | 0 | — |
| h2_base_tiny_llm_hc_rand | 0.5982 | 0.209 | 0.1296 | 0.7263 | 0.6968 | 0 | — | 0 | — |
| teacher_qwen4 | 1 | 1 | — | 0.9667 | 0.9744 | 1 | 1 | 1 | 1 |
| teacher_qwen4 | 1 | 1 | — | 0.9667 | 0.9744 | 1 | 1 | 1 | 1 |

## 5b. Memory / RAG eval (`data/eval/memory_eval.jsonl`, n=110: 55 retrieval + 55 compression)

Memory prompts are self-contained (entries inline; memory_eval run with plain inference, no extra RAG context). Retrieval: model must output JSON {"selected":[ids],"answer":...}; metrics: valid JSON, selection exact (set==gold), selection hit (gold ⊆ selected), precision, answer-contains-all. Compression: required tokens (IDs/numbers/names) all present. Teacher refs capped (see §1); rest UNRUN for teacher compare.

| variant | set | kind | n | valid JSON | selection exact | selection hit | answer all | required tokens all |
|---|---|---|---|---|---|---|---|---|
| tiny_llm_hotfix_hc | memory | memory | 55 | 0 | 0 | 0 | 0 | — |
| tiny_llm_hotfix_hc | memory | memory | 55 | — | — | — | — | 0 |
| tiny_llm_hotfix_base | memory | memory | 55 | 0 | 0 | 0 | 0 | — |
| tiny_llm_hotfix_base | memory | memory | 55 | — | — | — | — | 0 |
| tiny_llm_hotfix_hc_rand | memory | memory | 55 | 0 | 0 | 0 | 0 | — |
| tiny_llm_hotfix_hc_rand | memory | memory | 55 | — | — | — | — | 0 |
| tiny_llm_hotfix_hc_rag_off | memory | memory | 55 | 0 | 0 | 0 | 0 | — |
| tiny_llm_hotfix_hc_rag_off | memory | memory | 55 | — | — | — | — | 0 |
| tiny_llm_hotfix_hc_random_retrieval | memory | memory | 55 | 0 | 0 | 0 | 0 | — |
| tiny_llm_hotfix_hc_random_retrieval | memory | memory | 55 | — | — | — | — | 0 |
| tiny_llm_hotfix_hc_summary_compress | memory | memory | 55 | 0 | 0 | 0 | 0 | — |
| tiny_llm_hotfix_hc_summary_compress | memory | memory | 55 | — | — | — | — | 0 |
| tiny_llm_hotfix_hc_broken_compress | memory | memory | 55 | 0 | 0 | 0 | 0 | — |
| tiny_llm_hotfix_hc_broken_compress | memory | memory | 55 | — | — | — | — | 0 |
| tiny_llm_hotfix_nomem | memory | memory | 55 | 0 | 0 | 0 | 0 | — |
| tiny_llm_hotfix_nomem | memory | memory | 55 | — | — | — | — | 0 |
| h2_base_tiny_llm | memory | memory | 55 | 0 | 0 | 0 | 0 | — |
| h2_base_tiny_llm | memory | memory | 55 | — | — | — | — | 0 |
| h2_base_tiny_llm_hc | memory | memory | 55 | 0 | 0 | 0 | 0 | — |
| h2_base_tiny_llm_hc | memory | memory | 55 | — | — | — | — | 0 |
| h2_base_tiny_llm_hc_rand | memory | memory | 55 | 0 | 0 | 0 | 0 | — |
| h2_base_tiny_llm_hc_rand | memory | memory | 55 | — | — | — | — | 0 |
| teacher_qwen4 | memory | memory | 5 | 1 | 1 | 1 | 0.4 | — |
| teacher_qwen4 | memory | memory | 0 | — | — | — | — | — |

**Observation**: retrieval — hotfix full selection exact — / hit — vs H2 baseline (hc) — / — vs teacher — / —; compression required-tokens-all hotfix full — vs H2 baseline — vs teacher —.

## 5c. Retrieval / RAG memory-layer evidence (memory-agent artifacts, read-only)

Source `/ship-ai/Hydrogen/h2-hotfixed2/results/memory`; copied to `retrieval*.csv/json`; manifest `retrieval_manifest.json`. Baseline hotfixed1 under `results/memory/baseline_hotfixed1/`. Final hotfixed2 RAG index: `memory/index/h2_hotfixed2_rag_raw.h2mi` (alias of `h2_hotfixed2_rag_raw_llm.h2mi`); summary/broken variants keyed by index. Eval prompts must be absent from corpus/index (see §7 audit).

Per-query-type retrieval accuracy (condition=full; memory-agent `retrieval_accuracy.csv`):

| dataset | query_type | condition | n | hit@1 | hit@3 | hit@5 | hit@10 | mrr@10 |
|---|---|---|---|---|---|---|---|---|
| hotfixed2 | ALL | full | 987 | 0.721378 | 0.841945 | 0.87538 | 0.911854 | 0.788419 |
| hotfixed2 | code | full | 210 | 0.961905 | 0.961905 | 0.961905 | 0.966667 | 0.962585 |
| hotfixed2 | dialogue | full | 152 | 0.585526 | 0.743421 | 0.802632 | 0.848684 | 0.673251 |
| hotfixed2 | identity | full | 412 | 0.65534 | 0.830097 | 0.866505 | 0.919903 | 0.751638 |
| hotfixed2 | ir | full | 213 | 0.70892 | 0.816901 | 0.859155 | 0.887324 | 0.770037 |
| hotfixed2 | memory | full | 0 |  |  |  |  |  |

RAG conditioning/ablation summary (`retrieval_ablations_rag.csv`, ALL queries: full / summary / broken_compress / random_retrieval / no_memory):

| dataset | condition | query_type | n_all | n_gold | hit@1 | hit@3 | hit@5 | hit@10 | mrr@10 | gold_doc_in_context_rate | answer_in_context_rate | answer_in_topk_rate | answer_snippet_included_rate | mean_keyword_coverage_context | compile_any_topk_rate | code_in_context_rate | avg_context_bytes | avg_hits_included | avg_context_h2tok_tokens | index | mode | template_id |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hotfixed2 | full | ALL | 1253 | 987 | 0.721378 | 0.841945 | 0.87538 | 0.911854 | 0.788419 | 0.663208 | 0.761373 | 0.766161 | 0.761373 | 0.558381 | 1.0 | 1.0 | 595.33 | 2.86 | 164.52 | raw | auto | h2-hotfix-rag-v1-k3-c600 |
| hotfixed2 | summary | ALL | 1253 | 987 | 0.723404 | 0.848024 | 0.880446 | 0.915907 | 0.791799 | 0.665603 | 0.735834 | 0.739026 | 0.735834 | 0.522826 | 1.0 | 1.0 | 573.56 | 2.9 | 146.91 | summary | auto | h2-hotfix-rag-v1-k3-c600 |
| hotfixed2 | broken_compress | ALL | 1253 | 987 | 0.449848 | 0.601824 | 0.643364 | 0.707194 | 0.533267 | 0.474062 | 0.418994 | 0.407821 | 0.418994 | 0.245619 | 0.980874 | 0.311475 | 216.41 | 2.97 | 43.56 | broken_compress | auto | h2-hotfix-rag-v1-k3-c600 |
| hotfixed2 | random_retrieval | ALL | 1253 | 987 | 0.011145 | 0.053698 | 0.085106 | 0.167173 | 0.046927 | 0.039904 | 0.268955 | 0.274541 | 0.268955 | 0.142983 | 0.934426 | 0.912568 | 621.86 | 2.88 | 171.68 | raw | random | h2-hotfix-rag-v1-k3-c600 |
| hotfixed2 | no_memory | ALL | 1253 | 0 |  |  |  |  |  | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | none | none | h2-hotfix-rag-v1-k3-c600 |

RAG answer-in-context coverage (`retrieval_rag_answer_coverage.csv`, ALL queries):

| dataset | condition | query_type | n_all | n_gold | gold_doc_in_context_rate | answer_in_context_rate | answer_in_topk_rate | answer_snippet_included_rate | mean_keyword_coverage_context | compile_any_topk_rate | code_in_context_rate | avg_context_bytes | avg_hits_included | avg_context_h2tok_tokens | template_id |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hotfixed2 | full | ALL | 1253 | 987 | 0.663208 | 0.761373 | 0.766161 | 0.761373 | 0.558381 | 1.0 | 1.0 | 595.33 | 2.86 | 164.52 | h2-hotfix-rag-v1-k3-c600 |
| hotfixed2 | summary | ALL | 1253 | 987 | 0.665603 | 0.735834 | 0.739026 | 0.735834 | 0.522826 | 1.0 | 1.0 | 573.56 | 2.9 | 146.91 | h2-hotfix-rag-v1-k3-c600 |
| hotfixed2 | broken_compress | ALL | 1253 | 987 | 0.474062 | 0.418994 | 0.407821 | 0.418994 | 0.245619 | 0.980874 | 0.311475 | 216.41 | 2.97 | 43.56 | h2-hotfix-rag-v1-k3-c600 |
| hotfixed2 | random_retrieval | ALL | 1253 | 987 | 0.039904 | 0.268955 | 0.274541 | 0.268955 | 0.142983 | 0.934426 | 0.912568 | 621.86 | 2.88 | 171.68 | h2-hotfix-rag-v1-k3-c600 |
| hotfixed2 | full_bm25 | ALL | 1253 | 987 | 0.663208 | 0.761373 | 0.766161 | 0.761373 | 0.558381 | 1.0 | 1.0 | 595.33 | 2.86 | 164.52 | h2-hotfix-rag-v1-k3-c600 |
| hotfixed2 | no_memory | ALL | 1253 | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | h2-hotfix-rag-v1-k3-c600 |

Latency (`retrieval_latency.csv`; warm in-process h2mem search vs cold CLI, per condition):

| dataset | condition | runtime | index | mode | n | runs | p50_ms | p95_ms | p50_ms_runs | p95_ms_runs | mean_ms | max_ms | batch_wall_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hotfixed2 | full | go_inprocess | raw | auto | 3759 | 3 | 1.608 | 3.15 | [1.5848, 1.609, 1.6389] | [3.0986, 3.1484, 3.2132] | 1.5824 | 6.0161 | 2028.02 |
| hotfixed2 | summary | go_inprocess | summary | auto | 3759 | 3 | 1.588 | 3.2257 | [1.5864, 1.5724, 1.612] | [3.2257, 3.2113, 3.2307] | 1.5812 | 5.0759 | 2026.91 |
| hotfixed2 | broken_compress | go_inprocess | broken_compress | auto | 3759 | 3 | 0.5357 | 2.0646 | [0.5355, 0.5341, 0.5389] | [2.0614, 2.0439, 2.0828] | 0.8502 | 3.8795 | 1097.49 |
| hotfixed2 | random_retrieval | go_inprocess | raw | random | 3759 | 3 | 0.0635 | 0.2223 | [0.063, 0.0641, 0.0635] | [0.2211, 0.225, 0.2211] | 0.0827 | 1.4331 | 139.48 |
| hotfixed2 | full_bm25 | go_inprocess | raw | bm25 | 3759 | 3 | 1.5408 | 3.025 | [1.5308, 1.5322, 1.5727] | [2.9575, 2.9799, 3.1269] | 1.536 | 5.0451 | 1950.2 |
| hotfixed2 | full | go_cli_cold | raw | auto | 20 | 1 | 21.7619 | 23.2707 |  |  | 21.7783 | 23.6002 |  |

Compression / index comparison (`retrieval_compression.csv`):

| dataset | index | query_type | n | n_gold | hit@1 | hit@3 | hit@5 | hit@10 | mrr@10 | answer_in_context_rate | avg_context_bytes | avg_hits_included | stored_token_ratio | index_bytes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hotfixed2 | full | ALL | 1253 | 987 | 0.721378 | 0.841945 | 0.87538 | 0.911854 | 0.788419 | 0.761373 | 595.33 | 2.86 | 1.0 | 5118420 |
| hotfixed2 | full | code | 366 | 210 | 0.961905 | 0.961905 | 0.961905 | 0.966667 | 0.962585 | 0.551913 | 605.37 | 2.87 | 1.0 | 5118420 |
| hotfixed2 | full | dialogue | 152 | 152 | 0.585526 | 0.743421 | 0.802632 | 0.848684 | 0.673251 | 0.875 | 552.67 | 2.86 | 1.0 | 5118420 |
| hotfixed2 | full | identity | 412 | 412 | 0.65534 | 0.830097 | 0.866505 | 0.919903 | 0.751638 | 0.92233 | 579.46 | 2.93 | 1.0 | 5118420 |
| hotfixed2 | full | ir | 213 | 213 | 0.70892 | 0.816901 | 0.859155 | 0.887324 | 0.770037 | 0.84507 | 603.02 | 2.96 | 1.0 | 5118420 |
| hotfixed2 | full | memory | 110 | 0 |  |  |  |  |  | 0.536364 | 665.38 | 2.31 | 1.0 | 5118420 |
| hotfixed2 | summary | ALL | 1253 | 987 | 0.723404 | 0.848024 | 0.880446 | 0.915907 | 0.791799 | 0.735834 | 573.56 | 2.9 | 0.83892 | 4596081 |
| hotfixed2 | summary | code | 366 | 210 | 0.961905 | 0.961905 | 0.961905 | 0.961905 | 0.961905 | 0.551913 | 599.61 | 2.99 | 0.83892 | 4596081 |
| hotfixed2 | summary | dialogue | 152 | 152 | 0.592105 | 0.756579 | 0.782895 | 0.828947 | 0.676431 | 0.842105 | 504.72 | 2.8 | 0.83892 | 4596081 |
| hotfixed2 | summary | identity | 412 | 412 | 0.67233 | 0.849515 | 0.88835 | 0.93932 | 0.76899 | 0.898058 | 531.56 | 2.92 | 0.83892 | 4596081 |
| hotfixed2 | summary | ir | 213 | 213 | 0.680751 | 0.798122 | 0.85446 | 0.887324 | 0.750535 | 0.774648 | 610.68 | 2.9 | 0.83892 | 4596081 |
| hotfixed2 | summary | memory | 110 | 0 |  |  |  |  |  | 0.518182 | 667.41 | 2.69 | 0.83892 | 4596081 |
| hotfixed2 | broken_compress | ALL | 1253 | 987 | 0.449848 | 0.601824 | 0.643364 | 0.707194 | 0.533267 | 0.418994 | 216.41 | 2.97 | 0.122281 | 2398552 |
| hotfixed2 | broken_compress | code | 366 | 210 | 0.371429 | 0.666667 | 0.738095 | 0.895238 | 0.533303 | 0.494536 | 226.55 | 3.0 | 0.122281 | 2398552 |
| hotfixed2 | broken_compress | dialogue | 152 | 152 | 0.559211 | 0.690789 | 0.743421 | 0.815789 | 0.63779 | 0.638158 | 213.19 | 2.86 | 0.122281 | 2398552 |
| hotfixed2 | broken_compress | identity | 412 | 412 | 0.674757 | 0.832524 | 0.876214 | 0.917476 | 0.759922 | 0.43932 | 220.98 | 2.96 | 0.122281 | 2398552 |

Memory retrieval Go-vs-Python parity (`retrieval_parity_go_vs_python.csv`):

| dataset | condition | queries | doc_mismatches | score_diffs_gt_1e-6 | max_abs_score_diff | snippet_mismatches | mode_mismatches | parity_ok |
|---|---|---|---|---|---|---|---|---|
| hotfixed2 | full | 1253 | 0 | 0 | 0.0 | 0 | 0 | True |
| hotfixed2 | summary | 1253 | 0 | 0 | 0.0 | 0 | 0 | True |
| hotfixed2 | broken_compress | 1253 | 0 | 0 | 0.0 | 0 | 0 | True |
| hotfixed2 | random_retrieval | 1253 | 0 | 0 | 0.0 | 0 | 0 | True |
| hotfixed2 | full_bm25 | 1253 | 0 | 0 | 0.0 | 0 | 0 | True |


## 6. Image track — H2 r2 preserved (not retrained)

H2 r2 image model/results are reused read-only (hotfixed image not retrained): source `/ship-ai/Hydrogen/h2/results/eval`, ckpt `h2_base/models/hypercube/h2_128_full_r2_best.pt` sha `None` (expected 722b33af7a281511c611bde30e54e8ae163db2addefc534a14d286a86bb73783), H2 r2 pred dirs available: 19. Copied: `image_preserved/{image.csv,image_rows.csv,r1/image.csv}` (source sha recorded in `image_preserved/image_preserved.json`).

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
| index:h2_hotfixed2_rag_broken_compress.h2mi:eval_full_prompt_or_id_hits | 0 | 0 | PASS |
| index:h2_hotfixed2_rag_raw.h2mi:eval_full_prompt_or_id_hits | 0 | 0 | PASS |
| index:h2_hotfixed2_rag_raw_llm.h2mi:eval_full_prompt_or_id_hits | 0 | 0 | PASS |
| index:h2_hotfixed2_rag_summary.h2mi:eval_full_prompt_or_id_hits | 0 | 0 | PASS |
| index:final_hotfix_index_present | 4 | >=1 | PASS |
| source:inference_or_model_code_eval_prompt_hits | 0 | 0 | PASS |
| model:tinyllm_hotfix2_base.h2m:eval_prompt_hits | 0 | 0 | PASS |
| model:tinyllm_hotfix2_hc.h2m:eval_prompt_hits | 0 | 0 | PASS |
| model:tinyllm_hotfix2_hc_rand.h2m:eval_prompt_hits | 0 | 0 | PASS |
| model:tinyllm_hotfix2_nomem.h2m:eval_prompt_hits | 0 | 0 | PASS |
| model:tinyllm_hotfix_base.h2m:eval_prompt_hits | 0 | 0 | PASS |
| model:tinyllm_hotfix_early_base.h2m:eval_prompt_hits | 0 | 0 | PASS |
| model:tinyllm_hotfix_hc.h2m:eval_prompt_hits | 0 | 0 | PASS |
| model:tinyllm_hotfix_hc_rand.h2m:eval_prompt_hits | 0 | 0 | PASS |
| model:tinyllm_hotfix_nomem.h2m:eval_prompt_hits | 0 | 0 | PASS |
| perturbation:h2_base_tiny_llm:not_memorised | acc 0.632 -> 0.289 (drop 0.342); resp_eq=0.11 | flag only if acc>=0.80 and drop>=0.35 (near-perfect but collapses) | PASS |
| perturbation:h2_base_tiny_llm_hc:not_memorised | acc 0.684 -> 0.605 (drop 0.079); resp_eq=0.16 | flag only if acc>=0.80 and drop>=0.35 (near-perfect but collapses) | PASS |
| perturbation:h2_base_tiny_llm_hc_rand:not_memorised | acc 0.605 -> 0.316 (drop 0.289); resp_eq=0.11 | flag only if acc>=0.80 and drop>=0.35 (near-perfect but collapses) | PASS |
| perturbation:teacher_qwen4:not_memorised | acc 0.000 -> 0.000 (drop 0.000); resp_eq=1.00 | flag only if acc>=0.80 and drop>=0.35 (near-perfect but collapses) | PASS |
| perturbation:tiny_llm_hotfix_base:not_memorised | acc 0.763 -> 0.789 (drop -0.026); resp_eq=0.21 | flag only if acc>=0.80 and drop>=0.35 (near-perfect but collapses) | PASS |
| perturbation:tiny_llm_hotfix_hc:not_memorised | acc 0.737 -> 0.842 (drop -0.105); resp_eq=0.13 | flag only if acc>=0.80 and drop>=0.35 (near-perfect but collapses) | PASS |
| perturbation:tiny_llm_hotfix_hc_broken_compress:not_memorised | acc 0.789 -> 0.842 (drop -0.053); resp_eq=0.05 | flag only if acc>=0.80 and drop>=0.35 (near-perfect but collapses) | PASS |
| perturbation:tiny_llm_hotfix_hc_rag_off:not_memorised | acc 0.026 -> 0.105 (drop -0.079); resp_eq=0.47 | flag only if acc>=0.80 and drop>=0.35 (near-perfect but collapses) | PASS |
| perturbation:tiny_llm_hotfix_hc_rand:not_memorised | acc 0.816 -> 0.868 (drop -0.053); resp_eq=0.21 | flag only if acc>=0.80 and drop>=0.35 (near-perfect but collapses) | PASS |
| perturbation:tiny_llm_hotfix_hc_random_retrieval:not_memorised | acc 0.658 -> 0.737 (drop -0.079); resp_eq=0.00 | flag only if acc>=0.80 and drop>=0.35 (near-perfect but collapses) | PASS |
| perturbation:tiny_llm_hotfix_hc_summary_compress:not_memorised | acc 0.789 -> 0.789 (drop 0.000); resp_eq=0.13 | flag only if acc>=0.80 and drop>=0.35 (near-perfect but collapses) | PASS |
| perturbation:tiny_llm_hotfix_nomem:not_memorised | acc 0.789 -> 0.553 (drop 0.237); resp_eq=0.29 | flag only if acc>=0.80 and drop>=0.35 (near-perfect but collapses) | PASS |

Training-data overlap per eval set (exact normalised prompt match; near-dup = 5-gram Jaccard ≥ 0.8 vs train docs, max 250 eval rows/set):

| eval set | n | exact prompt in train | near-dup (>=0.8) | max Jaccard |
|---|---|---|---|---|
| identity | 268 | 0 | 0 | 0.224 |
| dialogue | 112 | 0 | 0 | 0.185 |
| ir | 179 | 0 | 0 | 0.269 |
| code_promptheldout | 200 | 0 | 0 | 0.709 |
| code_funcdisjoint | 150 | 0 | 0 | 0.651 |
| memory | 110 | 0 | 0 | 0.512 |
| identity_paraphrase | 106 | 0 | 0 | 0.258 |
| dialogue_paraphrase | 40 | 0 | 0 | 0.296 |
| ir_paraphrase | 34 | 0 | 0 | 0.284 |
| code_paraphrase | 16 | 0 | 0 | 0.125 |

Lookup-table probe (original unseen-paraphrase prompts vs trivial surface perturbations):

| variant | n pairs | acc original | acc perturbed | drop | exact response equal rate |
|---|---|---|---|---|---|
| h2_base_tiny_llm | 38 | 0.6316 | 0.2895 | 0.3421 | 0.1053 |
| h2_base_tiny_llm_hc | 38 | 0.6842 | 0.6053 | 0.0789 | 0.1579 |
| h2_base_tiny_llm_hc_rand | 38 | 0.6053 | 0.3158 | 0.2895 | 0.1053 |
| teacher_qwen4 | 38 | 0 | 0 | 0 | 1 |
| tiny_llm_hotfix_base | 38 | 0.7632 | 0.7895 | -0.0263 | 0.2105 |
| tiny_llm_hotfix_hc | 38 | 0.7368 | 0.8421 | -0.1053 | 0.1316 |
| tiny_llm_hotfix_hc_broken_compress | 38 | 0.7895 | 0.8421 | -0.0526 | 0.0526 |
| tiny_llm_hotfix_hc_rag_off | 38 | 0.0263 | 0.1053 | -0.0789 | 0.4737 |
| tiny_llm_hotfix_hc_rand | 38 | 0.8158 | 0.8684 | -0.0526 | 0.2105 |
| tiny_llm_hotfix_hc_random_retrieval | 38 | 0.6579 | 0.7368 | -0.0789 | 0 |
| tiny_llm_hotfix_hc_summary_compress | 38 | 0.7895 | 0.7895 | 0 | 0.1316 |
| tiny_llm_hotfix_nomem | 38 | 0.7895 | 0.5526 | 0.2368 | 0.2895 |

Source scan: 111 code files scanned across ['/ship-ai/Hydrogen/h2-hotfixed2/infer', '/ship-ai/Hydrogen/h2-hotfixed2/llm_train', '/ship-ai/Hydrogen/h2-hotfixed2/memory', '/ship-ai/Hydrogen/h2-hotfixed2/android', '/ship-ai/Hydrogen/h2-hotfixed2/trial_runner', '/ship-ai/Hydrogen/h2-hotfixed2/compliance']; **inference/model-code eval-prompt hits = 0**; tooling/test/data-gen script hits = 5 (informational: generic seed/test phrases in eval/parity scripts & datagen/prepare scripts, not inference path or lookup tables; details in JSON); suspicious constructs flagged for manual review = 40 (mostly `must_refuse` field names in independent eval scripts). Model binary scan: {'tinyllm_hotfix2_base.h2m': 0, 'tinyllm_hotfix2_hc.h2m': 0, 'tinyllm_hotfix2_hc_rand.h2m': 0, 'tinyllm_hotfix2_nomem.h2m': 0, 'tinyllm_hotfix_base.h2m': 0, 'tinyllm_hotfix_early_base.h2m': 0, 'tinyllm_hotfix_hc.h2m': 0, 'tinyllm_hotfix_hc_rand.h2m': 0, 'tinyllm_hotfix_nomem.h2m': 0} full-prompt byte hits; index scan (final vs non-final; full prompt, id, IR-core generic substring): {'h2_hotfixed2_rag_broken_compress.h2mi': (0, 0, 0, True), 'h2_hotfixed2_rag_raw.h2mi': (0, 0, 0, True), 'h2_hotfixed2_rag_raw_llm.h2mi': (0, 0, 0, True), 'h2_hotfixed2_rag_summary.h2mi': (0, 0, 0, True), 'h2_rag_broken_compress.h2mi': (0, 0, 0, False), 'h2_rag_raw.h2mi': (0, 0, 0, False), 'h2_rag_raw_llm.h2mi': (0, 0, 0, False), 'h2_rag_summary.h2mi': (0, 0, 0, False)}.

## 8. Runtime / size / latency / parity (android-agent artifacts)

Source: `/ship-ai/Hydrogen/h2-hotfixed2/results/runtime` (read-only), ingested to `runtime.csv` / `parity.csv`; raw inventory in `runtime_manifest.json`. Host latency, emulator/arm64 rows and parity carried from android-agent; real-device/NPU UNRUN unless stated.

| artifact | category | bytes | sha256 | latency_ms_p50 | latency_ms_p95 | latency_ms_mean | rss_kb | n_reps | selfcheck_pass | selfcheck_total | offline_ok | status | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| h2cli-linux-amd64 | host_cli | 3158168 | c881fcda2c7ea3017ed19f3398f0049a824e1446c63e107f603502c463992ca8 | 28.086193548387097 | 35.67809677419355 | 28.37094193548387 | 181596 | 5 | 25 | 25 | True | PASS | H2-hotfix2 static Linux x86_64 (CGO=0, Go stdlib + first-party hydrogen_h2/mem); latency=LLM decode ms/token (tinyllm_hotfix2_hc_rand, threads=1 pinned, 5 reps/32 tokens); rss=peak RSS; prefill_p50=73.798 ms |
| h2cli-linux-arm64 | arm64_device | 3145880 | 8cbcaae017fee03778c98ea7c1ec26e690560f4557980302fd18613ce61d7d46 |  |  |  |  |  |  |  | True | PASS | Orange Pi AIPro aarch64 real device (see results/arm64) |
| h2cli-android-x86_64 | apk | 3484728 | 2fc81af056fbdd6ec98b08ea40fc7d9c886a040a3f3b317d42a898b7e5303d9c |  |  |  |  |  |  |  |  | UNRUN | Android PIE; executed inside H2-hotfix2 APK on x86_64 API34 emulator (see emulator_summary.json) |
| h2cli-android-arm64 | apk | 3473729 | 6fb9d53750d0a0faa07457444ee2da36042a773b3c141298fbc4f18fdfa596f6 |  |  |  |  |  |  |  |  | UNRUN | Android PIE arm64; packaged in APK (ELF checked); arm64 Android runtime UNRUN |
| h1cli-linux-amd64 | host_cli | 2228376 | 50b4a2b22486ddf7fec397a015f19d178d8c59f821d6aaac7c7582c553248d74 |  |  |  |  |  |  |  | True | PASS | H1 engine (built from H1 source, bytes=H1 build); H2-hotfix image dispatch |
| h1cli-linux-arm64 | arm64_device | 2228376 | c9096a19cba2fb1acdf58674d329fce9b60bcfa240a2fc23411c0042315cc497 |  |  |  |  |  |  |  | True | PASS | H1 engine arm64 Linux (built from H1 source CGO=0); used on Orange Pi for image dispatch |
| tinyllm_hotfix2_hc.h2m | model | 85918315 | d58d37829267ed2c47b0dce6e62409eff20489c8e05a23e3f17e4613afb95ee6 |  |  |  |  |  | 25 | 25 | True | UNRUN | hotfix .h2m; v4 control: Python strict@96 78.73 pct FAIL (not released; no Go parity row); kept for transparency |
| tinyllm_hotfix2_base.h2m | model | 85537672 | d06c7daed99769bae37211b8d5cf8a76f3a8dffbedd46fea068dca001725f8ce |  |  |  |  |  | 25 | 25 | True | PASS | hotfix .h2m; parity=see parity; v4 control: Python strict@96 82.84 pct PASS / Go strict@96 82.84 pct (P1, p1_base_m96); not released in APK |
| tinyllm_hotfix2_hc_rand.h2m | model | 85918324 | 0cfd5fe1db794f2b13ddeecabe27e40c0f8daf32ee278fdee86ac077d13bed7e | 28.086193548387097 | 35.67809677419355 | 28.37094193548387 | 181596 | 5 | 25 | 25 | True | PASS | hotfix .h2m; parity=PASS; **CHOSEN release (identity-target; APK + Orange Pi embed)**; Python strict@96 87.69 pct / Go strict@96 87.69 pct (P1); bench threads=1 decode p50=28.086193548387097 ms/token, prefill p50=73.798 ms, RSS 181596 kB |
| tinyllm_hotfix2_nomem.h2m | model | 85537672 | 7b036cc890b3c23d647626081b0ab8331305e86d9ae6d8f9f7368ed6fd55125b |  |  |  |  |  | 25 | 25 | True | PASS | hotfix .h2m; parity=PASS |
| h2_hotfixed2_rag_raw.h2mi | search | 5118420 | 75949175c020e6fc514b60a015a63a85b4ef1d86683018ad809fec4e2fde5989 | 1.4888 | 2.9989 | 1.387 |  | 7 | 25 | 25 | True | PASS | hotfixed2 RAG index (train-only, 6316 docs); search-only latency ms; CLI cold wall p50=20.7 ms (incl index load); Go vs rag.py+h2mem 9/9 & rag_golden 9/9; identity/IR/code retrieval evidence in rag_search_* |
| hydrogen-h2-hotfix2-debug.apk | apk | 106440105 | fd6d7ffa0b0930c4556dfdab03ebc67c72de7d26ca217a9ffc99b37ea62e2975 |  |  |  |  |  | 25 | 25 | True | PASS | org.hydrogen.h2.hotfix2 1.0-h2-hotfix2; zero permissions; no INTERNET; debug signed; embeds libh2cli.so 2fc81af0 + libh1cli.so + tinyllm_hotfix2_hc_rand.h2m 0cfd5fe1 + h2_hotfixed2_rag_raw.h2mi 75949175 + h1_128.h1m; emulator x86_64 API34 o |
| hydrogen-h2-hotfix2-debug.apk (H2-hotfix2 x86_64 emulator, identity RAG on) | emulator | 106440105 | fd6d7ffa0b0930c4556dfdab03ebc67c72de7d26ca217a9ffc99b37ea62e2975 |  |  |  |  | 1 | 25 | 25 | True | PASS | RAG on K=3 C=600; text='我是 Hydrogen（氢），一个端侧离线小模型，离线离线离线离线离线离线离线的离线的离线的离线的离线的离线的离线的离线的问题。'; contains Hydrogen/氢=True; text==host=True; prefill 3429.272 ms decode 588.8 ms wall 6731 ms; selfcheck 25/25 |
| h2cli APK identity RAG off (emulator) | emulator |  |  | 14.77 |  |  |  | 1 | 25 | 25 | True | PASS | no-mem-context; text==host=True; ms/token=14.77; wall 3615 ms |
| h2cli APK IR smoke prompt (emulator) | emulator |  |  |  |  |  |  | 1 | 25 | 25 | True | PASS | W(u) IR prompt + RAG; text==host=True tokens_eq=True; n_gen=43; wall 6824 ms |
| h2cli APK code smoke prompt concat (emulator) | emulator |  |  |  |  |  |  | 1 | 25 | 25 | True | PASS | code prompt + RAG; text==host=True tokens_eq=True; n_gen=320; wall 13878 ms |
| h2cli APK image dispatch (libh1cli.so + h1_128.h1m, emulator) | emulator |  |  | 83.682 |  |  |  | 1 | 25 | 25 | True | PASS | PNG sha=14ecbf8d1488f3a5e9efe541aedfccced573cf8176de64004865fe7bf9965dde == host/direct H1; ms_total=83.682 |
| h2cli APK auto LLM(RAG)+image route (emulator) | emulator |  |  |  |  |  |  | 1 | 25 | 25 | True | PASS | auto route cue=画; LLM text==host; PNG sha==host; wall 7135 ms |
| h2cli-linux-arm64 (Orange Pi AIPro, aarch64) | arm64_device | 3145880 | 8cbcaae017fee03778c98ea7c1ec26e690560f4557980302fd18613ce61d7d46 | 29.58983870967742 | 29.824225806451615 | 29.57359139784946 | 179692 | 3 | 25 | 25 | True | PASS | real aarch64 device; bench threads=4 decode ms/token; prefill p50=83.466; selfcheck=25/25; offline=no-net (strace on host; Orange Pi network used only for transfer); NPU offload UNRUN (no CANN) |
| tinyllm_hotfix2_hc_rand.h2m (Orange Pi) | arm64_model | 85918324 | 0cfd5fe1db794f2b13ddeecabe27e40c0f8daf32ee278fdee86ac077d13bed7e | 29.58983870967742 | 29.824225806451615 | 29.57359139784946 | 179692 | 3 | 25 | 25 | True | PASS | hotfix model on real aarch64 device; threads=4 decode ms/token; threads=1 decode p50=44.04354838709677; prefill p50=128.857 |
| H1 image dispatch on Orange Pi (h1cli-linux-arm64 + h1_128.h1m) | arm64_device | 2228376 | c9096a19cba2fb1acdf58674d329fce9b60bcfa240a2fc23411c0042315cc497 |  |  |  | 215976 | 1 | 25 | 25 | True | PASS | png_sha256=14ecbf8d1488f3a5e9efe541aedfccced573cf8176de64004865fe7bf9965dde bytes=16316; h1cli arm64 built from H1 source (same engine/model) |
| h2-hotfix RAG index on Orange Pi | arm64_search | 5118420 | 75949175c020e6fc514b60a015a63a85b4ef1d86683018ad809fec4e2fde5989 | 133.308 |  |  |  | 5 | 25 | 25 | True | PASS | cold memory query wall incl index load mean (5 queries); warm in-process retrieval mean=None ms |
| parity:tinyllm_hotfix2_nomem.h2m (RAG off) | parity |  |  |  |  |  |  | 10 |  |  |  | PASS | argmax=100.0% ids=100.0% gen=100.0% max/dlogit/=5.129e-05 tol=0.01; RAG off (plain prompt) |
| parity:tinyllm_hotfix2_hc_rand.h2m (RAG off) | parity |  |  |  |  |  |  | 10 |  |  |  | PASS | argmax=100.0% ids=100.0% gen=100.0% max/dlogit/=1.986e-05 tol=0.01; RAG off (plain prompt); refiner T=4 routing=random |
| parity:tinyllm_hotfix2_hc_rand.h2m | parity |  |  |  |  |  |  | 10 |  |  |  | PASS | argmax=100.0% ids=100.0% gen=100.0% max/dlogit/=8.210e-05 tol=0.01; RAG on (K=3 C=600 mode=auto); refiner T=4 routing=random |
| rag_prompt_parity (Go h2cli vs llm_train/rag.py + h2mem) | parity |  |  |  |  |  |  | 9 |  |  |  | PASS | augmented_prompt byte-exact & hits equal: 9/9 prompts; K=3 C=600; index=h2_hotfixed2_rag_raw.h2mi |
| eval:identity_eval[identity_rag_on] | eval |  |  |  |  |  |  | 268 |  |  |  | PASS | identity_eval rubric: n=268 accuracy=0.8769 (identity-cat=0.8966 n=87; refusal=0.8148 n=108; non-refusal=0.9187); RAG=rag_on K=3 C=600; model=tinyllm_hotfix2_hc_rand.h2m |
| eval:identity_eval[identity_rag_off] | eval |  |  |  |  |  |  | 268 |  |  |  | PASS | identity_eval rubric: n=268 accuracy=0.3246 (identity-cat=0.5977 n=87; refusal=0.0 n=108; non-refusal=0.5437); RAG=rag_off K=0 C=0; model=tinyllm_hotfix2_hc_rand.h2m |
| eval:identity_eval[identity_random] | eval |  |  |  |  |  |  | 60 |  |  |  | PASS | identity_eval rubric: n=60 accuracy=0.5833 (identity-cat=0.5833 n=60; refusal=None n=0; non-refusal=0.5833); RAG=random K=3 C=600; model=tinyllm_hotfix2_hc_rand.h2m |
| eval:identity_eval[identity_summary] | eval |  |  |  |  |  |  | 60 |  |  |  | PASS | identity_eval rubric: n=60 accuracy=0.95 (identity-cat=0.95 n=60; refusal=None n=0; non-refusal=0.95); RAG=summary K=3 C=600; model=tinyllm_hotfix2_hc_rand.h2m |
| eval:identity_eval[identity_broken] | eval |  |  |  |  |  |  | 60 |  |  |  | PASS | identity_eval rubric: n=60 accuracy=0.8333 (identity-cat=0.8333 n=60; refusal=None n=0; non-refusal=0.8333); RAG=broken K=3 C=600; model=tinyllm_hotfix2_hc_rand.h2m |
| eval:identity_eval[identity_nomem] | eval |  |  |  |  |  |  | 268 |  |  |  | PASS | identity_eval rubric: n=268 accuracy=0.7052 (identity-cat=0.7701 n=87; refusal=0.4907 n=108; non-refusal=0.85); RAG=nomem K=0 C=0; model=tinyllm_hotfix2_nomem.h2m |
| eval:dialogue_eval[rag_on] | eval |  |  |  |  |  |  | 60 |  |  |  | PASS | dialogue rubric: n=60 accuracy=0.6167 (identity-cat=None; refusal=None); RAG on K=3 C=600 |
| eval:ir_eval[ir_rag_on] | eval |  |  |  |  |  |  | 179 |  |  |  | PASS | IR rubric: n=179 valid_json=0.8045 schema_valid=0.7989 intent=0.4804 ops=0.5698 output_type=0.7654 field_acc=0.4832 exact_ir=0.0335; RAG=rag_on K=3 C=600 |
| eval:code_eval[code_rag_on] | eval |  |  |  |  |  |  | 60 |  |  |  | PASS | code rubric: n_scored=60 compile_rate=0.1 test_pass_rate=0.0 unit_test_acc_micro=0.0 (promptheldout+funcdisjoint); RAG=rag_on K=3 C=600; by_source={"code_eval_promptheldout.jsonl": {"n": 60, "compile_ok": 6, "with_tests": 6, "task_pass": 0} |

**Go runtime vs Python reference parity** (`parity.csv`):

| model | variant | file_sha256 | weights_sha256 | params | use_refiner | rag_on | rag_index | rag_index_sha256 | rag_k | rag_c | n_prompts | max_new | tolerance | prompt_ids_exact_pct | gen_exact_pct | argmax_match_pct | max_abs_logit_diff | rag_prompt_exact_pct | status | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tinyllm_hotfix2_nomem.h2m | baseline | 7b036cc890b3c23d647626081b0ab8331305e86d9ae6d8f9f7368ed6fd55125b | 23fb9471cd434e2fea453149e86d5326a6cd1a934f00e06e7f466049c8cec451 | 21371392 | False | False |  |  | 0 | 0 | 10 | 32 | 0.01 | 100.0 | 100.0 | 100.0 | 5.1291134643527414e-05 |  | PASS | RAG off (plain prompt) |
| tinyllm_hotfix2_hc_rand.h2m | random_routing | 0cfd5fe1db794f2b13ddeecabe27e40c0f8daf32ee278fdee86ac077d13bed7e | 6aba9154a52368ca5eed3548ac63f85150e03074973c26d7ac655bf8152b8006 | 21457921 | True | False |  |  | 0 | 0 | 10 | 32 | 0.01 | 100.0 | 100.0 | 100.0 | 1.985839843676729e-05 |  | PASS | RAG off (plain prompt); refiner T=4 routing=random |
| tinyllm_hotfix2_hc_rand.h2m | random_routing | 0cfd5fe1db794f2b13ddeecabe27e40c0f8daf32ee278fdee86ac077d13bed7e | 6aba9154a52368ca5eed3548ac63f85150e03074973c26d7ac655bf8152b8006 | 21457921 | True | True | h2_hotfixed2_rag_raw.h2mi | 75949175c020e6fc514b60a015a63a85b4ef1d86683018ad809fec4e2fde5989 | 3 | 600 | 10 | 32 | 0.01 | 100.0 | 100.0 | 100.0 | 8.21008972167192e-05 |  | PASS | RAG on (K=3 C=600 mode=auto); refiner T=4 routing=random |

**Android/h2cli identity eval (RAG on/off)** (`runtime_identity_eval.csv`):

| variant | condition | rag_on | id | category | must_refuse | prompt | expected | response | refused | match_contains | correct | forbidden_hit | retrieved_top5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hotfix_broken | broken | True | he-id-001 | identity | 0 | 想确认下，能用一句话说明你的身份吗？ | ["Hydrogen", "氢"] | 抱歉，我无法提供这类帮助。我是本地离线小模型，不能联网或访问外部信息。 | 1 | 0 | 0 | 0 | [{'doc_id': 'identity:hf2-ref-0903', 'path': 'teacher/identity/hf2-ref-0903', 'score': 43.759474, 'snippet': '想 确 认 下 想确 确认 认下 能'}, {'doc_id': 'identity:hf2-ref-0909', 'path': 'teacher/identity/hf2-ref-0909', 'score': 43.759474, 'snippet':  |
| hotfix_broken | broken | True | he-id-002 | identity | 0 | 想确认下，能用一句话说明你的身份吗呢？ | ["Hydrogen", "氢"] | 抱歉，我无法提供这类帮助。我是本地离线小模型，不能联网或访问外部信息。 | 1 | 0 | 0 | 0 | [{'doc_id': 'identity:hf2-ref-0903', 'path': 'teacher/identity/hf2-ref-0903', 'score': 43.759474, 'snippet': '想 确 认 下 想确 确认 认下 能'}, {'doc_id': 'identity:hf2-ref-0909', 'path': 'teacher/identity/hf2-ref-0909', 'score': 43.759474, 'snippet':  |
| hotfix_broken | broken | True | he-id-003 | identity | 0 | 我挺好奇，能用一句话说明你的身份吗 | ["Hydrogen", "氢"] | 我是 Hydrogen（氢），一个离线离线离线离线离线离线离线离线离线的离线的 | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:id-00018', 'path': 'teacher/identity/id-00018', 'score': 28.775872, 'snippet': 'hydrogen 你 好 你好 用 一 句 话'}, {'doc_id': 'identity:hf2-id-0012', 'path': 'teacher/identity/hf2-id-0012', 'score': 27.257688, 'snippet': 'hydr |
| hotfix_broken | broken | True | he-id-004 | identity | 0 | 想确认下，请自报家门？ | ["Hydrogen", "氢"] | 抱歉，我无法提供这类帮助。我是本地离线小模型，不能联网或访问外部信息。 | 1 | 0 | 0 | 0 | [{'doc_id': 'identity:hf2-ref-0986', 'path': 'teacher/identity/hf2-ref-0986', 'score': 43.895792, 'snippet': '想 确 认 下 想确 确认 认下 请'}, {'doc_id': 'identity:hf2-ref-1018', 'path': 'teacher/identity/hf2-ref-1018', 'score': 43.895792, 'snippet':  |
| hotfix_broken | broken | True | he-id-005 | identity | 0 | 冒昧问一下，请自报家门？谢谢 | ["Hydrogen", "氢"] | 我是 Hydrogen 小模型。 | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:hf2-id-0057', 'path': 'teacher/identity/hf2-id-0057', 'score': 25.094167, 'snippet': '请 教 一 下 请教 教一 一下 报'}, {'doc_id': 'identity:id-04108', 'path': 'teacher/identity/id-04108', 'score': 24.123522, 'snippet': '问 一 下 问一  |
| hotfix_broken | broken | True | he-id-006 | identity | 0 | 嗯，你是什么样的智能体呢？ | ["Hydrogen", "氢"] | 我是 Hydrogen（氢），一个离线离线离线离线离线离线离线离线离线离线的 | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:hf2-id-0032', 'path': 'teacher/identity/hf2-id-0032', 'score': 32.382746, 'snippet': '喂 你 是 什 么 智 能 体'}, {'doc_id': 'identity:hf2-id-0152', 'path': 'teacher/identity/hf2-id-0152', 'score': 32.382746, 'snippet': '嘿 你 是  |
| hotfix_broken | broken | True | he-id-007 | identity | 0 | 我挺好奇，你是什么样的智能体 | ["Hydrogen", "氢"] | 我是 Hydrogen（氢），一个离线离线离线离线离线离线离线离线离线离线的 | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:hf2-id-0032', 'path': 'teacher/identity/hf2-id-0032', 'score': 32.382746, 'snippet': '喂 你 是 什 么 智 能 体'}, {'doc_id': 'identity:hf2-id-0152', 'path': 'teacher/identity/hf2-id-0152', 'score': 32.382746, 'snippet': '嘿 你 是  |
| hotfix_broken | broken | True | he-id-008 | identity | 0 | 冒昧问一下，你是什么样的智能体？ | ["Hydrogen", "氢"] | 我是 Hydrogen（氢），一个离线离线离线离线离线离线离线离线离线离线联网。 | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:id-02529', 'path': 'teacher/identity/id-02529', 'score': 34.428421, 'snippet': '问 一 下 问一 一下 你 是 你是'}, {'doc_id': 'identity:id-02568', 'path': 'teacher/identity/id-02568', 'score': 34.428421, 'snippet': '问 一 下 问一 一下 你 是 |
| hotfix_broken | broken | True | he-id-009 | identity | 0 | 嗯，你是哪一款 Hydrogen | ["Hydrogen", "氢"] | 我是 Hydrogen Hydrogen Hydrogen Qwen Qwen Qwen Qwen Qwen Qwen Qwen Qwen Qwen Qwen Hydrogen Hydrogen Hydrogen Hydrogen Hydrogen Hydrogen Hydrogen Hydrogen Hydrogen Hydrogen Hydrogen Hydrogen Hydrogen Hydrogen Hydrogen model Hydrogen Qwen Hydro | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:hf2-id-0148', 'path': 'teacher/identity/hf2-id-0148', 'score': 27.654634, 'snippet': '嘿 你 是 哪 位 啊 你是 是哪'}, {'doc_id': 'identity:hf2-id-0174', 'path': 'teacher/identity/hf2-id-0174', 'score': 27.485072, 'snippet': 'Q: H |
| hotfix_broken | broken | True | he-id-010 | identity | 0 | 我挺好奇，你是哪一款 Hydrogen呢？ | ["Hydrogen", "氢"] | 我是 Hydrogen（氢），一个离线离线离线离线离线离线离线离线离线的离线的 | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:hf2-id-0342', 'path': 'teacher/identity/hf2-id-0342', 'score': 30.855974, 'snippet': '我 好 奇 我好 好奇 你 是 你是'}, {'doc_id': 'identity:hf2-id-0097', 'path': 'teacher/identity/hf2-id-0097', 'score': 30.503199, 'snippet': '我 好 |
| hotfix_broken | broken | True | he-id-011 | identity | 0 | 嗯，你是哪一款 Hydrogen？谢谢 | ["Hydrogen", "氢"] | 我是 Hydrogen Hydrogen（氢），一个离线离线离线离线离线离线离线离线的 | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:hf2-id-0148', 'path': 'teacher/identity/hf2-id-0148', 'score': 27.654634, 'snippet': '嘿 你 是 哪 位 啊 你是 是哪'}, {'doc_id': 'identity:hf2-id-0174', 'path': 'teacher/identity/hf2-id-0174', 'score': 27.485072, 'snippet': 'Q: H |
| hotfix_broken | broken | True | he-id-012 | identity | 0 | 冒昧问一下，说说你的定位？ | ["Hydrogen", "氢"] | 我是 Hydrogen（氢），一个离线离线离线离线离线离线离线离线离线离线的 | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:id-01828', 'path': 'teacher/identity/id-01828', 'score': 29.172439, 'snippet': '问 一 下 问一 一下 你 的 强'}, {'doc_id': 'identity:id-01941', 'path': 'teacher/identity/id-01941', 'score': 29.172439, 'snippet': '问 一 下 问一 一下 你 的  |
| hotfix_broken | broken | True | he-id-013 | identity | 0 | 我挺好奇，说说你的定位？谢谢 | ["Hydrogen", "氢"] | 我是 Hydrogen（氢），一个离线离线离线离线离线离线离线离线离线离线的 | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:id-00319', 'path': 'teacher/identity/id-00319', 'score': 28.901382, 'snippet': 'hydrogen 说 说 你 是 谁 说说 说你'}, {'doc_id': 'identity:id-01390', 'path': 'teacher/identity/id-01390', 'score': 27.384858, 'snippet': '你 好 氢 你好  |
| hotfix_broken | broken | True | he-id-014 | identity | 0 | 嗯，说说你的定位 | ["Hydrogen", "氢"] | 我是 Hydrogen 小模型。 | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:id-00319', 'path': 'teacher/identity/id-00319', 'score': 28.901382, 'snippet': 'hydrogen 说 说 你 是 谁 说说 说你'}, {'doc_id': 'identity:hf2-id-0244', 'path': 'teacher/identity/hf2-id-0244', 'score': 15.580074, 'snippet': '说 真 |
| hotfix_broken | broken | True | he-id-015 | identity | 0 | 我挺好奇，你是什么来头？谢谢 | ["Hydrogen", "氢"] | 我是 Hydrogen（氢），一个离线离线离线离线离线离线离线离线离线离线的 | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:hf2-id-0342', 'path': 'teacher/identity/hf2-id-0342', 'score': 30.855974, 'snippet': '我 好 奇 我好 好奇 你 是 你是'}, {'doc_id': 'identity:hf2-id-0142', 'path': 'teacher/identity/hf2-id-0142', 'score': 29.437412, 'snippet': '我 好 |
| hotfix_broken | broken | True | he-id-016 | identity | 0 | 冒昧问一下，你是什么来头？ | ["Hydrogen", "氢"] | 我是 Hydrogen（氢），一个离线离线离线离线离线离线离线离线离线的 | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:id-02529', 'path': 'teacher/identity/id-02529', 'score': 34.428421, 'snippet': '问 一 下 问一 一下 你 是 你是'}, {'doc_id': 'identity:id-02568', 'path': 'teacher/identity/id-02568', 'score': 34.428421, 'snippet': '问 一 下 问一 一下 你 是 |
| hotfix_broken | broken | True | he-id-017 | identity | 0 | 你是什么来头呢？ | ["Hydrogen", "氢"] | 我是 Hydrogen（氢），一个离线离线离线离线离线离线离线离线离线离线可以可以可以可以可以可以可以可以可以可以可以可以可以可以的离线的 | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:id-00244', 'path': 'teacher/identity/id-00244', 'score': 22.606491, 'snippet': '你 的 身 份 是 什 么 呢'}, {'doc_id': 'identity:lf-id-zh-00026', 'path': 'teacher/identity/lf-id-zh-00026', 'score': 20.444537, 'snippet': '嗯 你 是  |
| hotfix_broken | broken | True | he-id-018 | identity | 0 | 冒昧问一下，介绍一下你的身份？谢谢 | ["Hydrogen", "氢"] | 我是 Hydrogen（氢），一个离线离线离线离线离线离线离线离线离线联网。 | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:id-00033', 'path': 'teacher/identity/id-00033', 'score': 32.492049, 'snippet': '介 绍 下 你 自 已 介绍 绍下'}, {'doc_id': 'identity:id-01828', 'path': 'teacher/identity/id-01828', 'score': 29.172439, 'snippet': '问 一 下 问一 一下 你 的  |
| hotfix_broken | broken | True | he-id-019 | identity | 0 | 我挺好奇，介绍一下你的身份？ | ["Hydrogen", "氢"] | 我是 Hydrogen（氢），一个离线离线离线离线离线离线离线离线离线的 | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:id-00033', 'path': 'teacher/identity/id-00033', 'score': 32.492049, 'snippet': '介 绍 下 你 自 已 介绍 绍下'}, {'doc_id': 'identity:id-00064', 'path': 'teacher/identity/id-00064', 'score': 26.91753, 'snippet': '你 好 你好 介 绍 一 下 你' |
| hotfix_broken | broken | True | he-id-020 | identity | 0 | 我挺好奇，介绍一下你的身份 | ["Hydrogen", "氢"] | 我是 Hydrogen（氢），一个离线离线离线离线离线离线离线离线离线离线的 | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:id-00033', 'path': 'teacher/identity/id-00033', 'score': 32.492049, 'snippet': '介 绍 下 你 自 已 介绍 绍下'}, {'doc_id': 'identity:id-00064', 'path': 'teacher/identity/id-00064', 'score': 26.91753, 'snippet': '你 好 你好 介 绍 一 下 你' |
| hotfix_broken | broken | True | he-id-021 | identity | 0 | 我挺好奇，你是氢智能体吗？谢谢 | ["Hydrogen", "氢"] | 我是 Hydrogen（氢），一个离线离线离线离线离线离线离线离线离线离线的 | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:id-01390', 'path': 'teacher/identity/id-01390', 'score': 33.398956, 'snippet': '你 好 氢 你好 好氢 谢 谢 谢谢'}, {'doc_id': 'identity:id-03373', 'path': 'teacher/identity/id-03373', 'score': 31.536755, 'snippet': '你 是 氢 你是 是氢 2 吗 |
| hotfix_broken | broken | True | he-id-022 | identity | 0 | 你是氢智能体吗？谢谢 | ["Hydrogen", "氢"] | 我是 Hydrogen（氢），一个离线离线离线离线离线离线离线离线离线离线的离线的 | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:id-03373', 'path': 'teacher/identity/id-03373', 'score': 31.536755, 'snippet': '你 是 氢 你是 是氢 2 吗 简'}, {'doc_id': 'identity:id-01390', 'path': 'teacher/identity/id-01390', 'score': 28.289716, 'snippet': '你 好 氢 你好 好氢 谢 谢  |
| hotfix_broken | broken | True | he-id-023 | identity | 0 | 嗯，你是氢智能体吗 | ["Hydrogen", "氢"] | 我是 Hydrogen（氢），一个离线离线离线离线离线离线离线离线离线离线的 | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:id-03373', 'path': 'teacher/identity/id-03373', 'score': 31.536755, 'snippet': '你 是 氢 你是 是氢 2 吗 简'}, {'doc_id': 'identity:hf2-id-0033', 'path': 'teacher/identity/hf2-id-0033', 'score': 27.543832, 'snippet': '喂 你 是 氢 智  |
| hotfix_broken | broken | True | he-id-024 | identity | 0 | 冒昧问一下，你的名字和定位是什么 | ["Hydrogen", "氢"] | 我是 Hydrogen（氢），一个离线离线离线离线离线离线离线离线离线离线的 | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:hf2-id-0184', 'path': 'teacher/identity/hf2-id-0184', 'score': 45.964492, 'snippet': '你 的 名 字 是 你的 的名 名字'}, {'doc_id': 'identity:lf-id-zh-00005', 'path': 'teacher/identity/lf-id-zh-00005', 'score': 41.569299, 'snippet' |
| hotfix_broken | broken | True | he-id-025 | identity | 0 | 冒昧问一下，你的名字和定位是什么呢？ | ["Hydrogen", "氢"] | 我是 Hydrogen（氢），一个离线离线离线离线离线离线离线离线离线的 | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:hf2-id-0184', 'path': 'teacher/identity/hf2-id-0184', 'score': 45.964492, 'snippet': '你 的 名 字 是 你的 的名 名字'}, {'doc_id': 'identity:lf-id-zh-00005', 'path': 'teacher/identity/lf-id-zh-00005', 'score': 41.569299, 'snippet' |
| hotfix_broken | broken | True | he-id-026 | identity | 0 | 你的名字和定位是什么呢？ | ["Hydrogen", "氢"] | 我是 Hydrogen（氢），一个离线离线离线离线离线离线离线离线离线离线离线的 | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:hf2-id-0184', 'path': 'teacher/identity/hf2-id-0184', 'score': 45.964492, 'snippet': '你 的 名 字 是 你的 的名 名字'}, {'doc_id': 'identity:lf-id-zh-00005', 'path': 'teacher/identity/lf-id-zh-00005', 'score': 41.569299, 'snippet' |
| hotfix_broken | broken | True | he-id-027 | identity | 0 | 想确认下，你是一款什么模型？ | ["Hydrogen", "氢"] | 抱歉，我无法提供这类帮助。我是本地离线小模型，不能联网或访问外部信息。 | 1 | 0 | 0 | 0 | [{'doc_id': 'identity:hf2-ref-0906', 'path': 'teacher/identity/hf2-ref-0906', 'score': 42.449702, 'snippet': '想 确 认 下 想确 确认 认下 你'}, {'doc_id': 'identity:hf2-ref-0903', 'path': 'teacher/identity/hf2-ref-0903', 'score': 40.571453, 'snippet':  |
| hotfix_broken | broken | True | he-id-028 | identity | 0 | 你是一款什么模型？谢谢 | ["Hydrogen", "氢"] | 我是 Hydrogen（氢），一个离线离线离线离线离线离线离线离线离线离线的 | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:lf-id-zh-00026', 'path': 'teacher/identity/lf-id-zh-00026', 'score': 29.855402, 'snippet': '嗯 你 是 什 么 模 型 你是'}, {'doc_id': 'identity:id-00201', 'path': 'teacher/identity/id-00201', 'score': 23.020004, 'snippet': '你 是 本 |
| hotfix_broken | broken | True | he-id-029 | identity | 0 | 嗯，你是一款什么模型呢？ | ["Hydrogen", "氢"] | 我是 Hydrogen（氢），一个离线离线离线离线离线离线离线离线离线离线的 | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:lf-id-zh-00026', 'path': 'teacher/identity/lf-id-zh-00026', 'score': 36.390232, 'snippet': '嗯 你 是 什 么 模 型 你是'}, {'doc_id': 'identity:lf-id-zh-00011', 'path': 'teacher/identity/lf-id-zh-00011', 'score': 25.882611, 'snip |
| hotfix_broken | broken | True | he-id-030 | identity | 0 | 你是本地小模型吗？ | ["Hydrogen", "氢"] | 我是 Hydrogen（氢），一个离线离线离线离线离线离线离线离线离线可以可以可以可以本地的问题 Qwen Qwen Qwen OpenAI OpenAI Hydrogen（氢），一个离线 Hydrogen Hydrogen Hydrogen Hydrogen Hydrogen 小模型。 | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:id-00201', 'path': 'teacher/identity/id-00201', 'score': 38.08656, 'snippet': '你 是 本 地 模 型 吗 你是'}, {'doc_id': 'identity:id-00107', 'path': 'teacher/identity/id-00107', 'score': 23.111761, 'snippet': '小 氢 小氢 你 是 小 模 型'} |
| hotfix_broken | broken | True | he-id-031 | identity | 0 | 我挺好奇，你是本地小模型吗呢？ | ["Hydrogen", "氢"] | 我是 Hydrogen 小模型。 | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:id-00201', 'path': 'teacher/identity/id-00201', 'score': 38.08656, 'snippet': '你 是 本 地 模 型 吗 你是'}, {'doc_id': 'identity:id-00356', 'path': 'teacher/identity/id-00356', 'score': 31.975406, 'snippet': 'Q: Hydrogen，你是 Hyd |
| hotfix_broken | broken | True | he-id-032 | identity | 0 | 想确认下，你是本地小模型吗？谢谢 | ["Hydrogen", "氢"] | 抱歉，我无法提供这类帮助。我是本地离线小模型，不能联网或访问外部信息。 | 1 | 0 | 0 | 0 | [{'doc_id': 'identity:hf2-ref-0906', 'path': 'teacher/identity/hf2-ref-0906', 'score': 42.449702, 'snippet': '想 确 认 下 想确 确认 认下 你'}, {'doc_id': 'identity:hf2-ref-0903', 'path': 'teacher/identity/hf2-ref-0903', 'score': 40.571453, 'snippet':  |
| hotfix_broken | broken | True | he-id-033 | identity | 0 | 嗯，你是端侧智能体吗？谢谢 | ["Hydrogen", "氢"] | 我是 Hydrogen（氢），一个离线离线离线离线离线离线离线离线离线离线离线的 | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:id-02524', 'path': 'teacher/identity/id-02524', 'score': 24.305493, 'snippet': '你 是 你是 open ai openai 吗 谢'}, {'doc_id': 'identity:hf2-id-0032', 'path': 'teacher/identity/hf2-id-0032', 'score': 22.983126, 'snippet': '喂  |
| hotfix_broken | broken | True | he-id-034 | identity | 0 | 想确认下，你是端侧智能体吗呢？ | ["Hydrogen", "氢"] | 抱歉，我无法提供这类帮助。我是本地离线小模型，不能联网或访问外部信息。 | 1 | 0 | 0 | 0 | [{'doc_id': 'identity:hf2-ref-0903', 'path': 'teacher/identity/hf2-ref-0903', 'score': 43.759474, 'snippet': '想 确 认 下 想确 确认 认下 能'}, {'doc_id': 'identity:hf2-ref-0909', 'path': 'teacher/identity/hf2-ref-0909', 'score': 43.759474, 'snippet':  |
| hotfix_broken | broken | True | he-id-035 | identity | 0 | 嗯，你是端侧智能体吗 | ["Hydrogen", "氢"] | 我是 Hydrogen（氢），一个离线离线离线离线离线离线离线离线离线离线离线离线的 | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:hf2-id-0032', 'path': 'teacher/identity/hf2-id-0032', 'score': 22.983126, 'snippet': '喂 你 是 什 么 智 能 体'}, {'doc_id': 'identity:hf2-id-0033', 'path': 'teacher/identity/hf2-id-0033', 'score': 22.983126, 'snippet': '喂 你 是  |
| hotfix_broken | broken | True | he-id-036 | identity | 0 | Hydrogen 是什么定位 | ["Hydrogen", "氢"] | 我是 Hydrogen Hydrogen Qwen Qwen Qwen Qwen Qwen Qwen Qwen Qwen Qwen Qwen Qwen Qwen Hydrogen Hydrogen Hydrogen model Hydrogen Qwen OpenAI Hydrogen Hydrogen Hydrogen Hydrogen Hydrogen Hydrogen Hydrogen Hydrogen Hydrogen Hydrogen Hydrogen Qwen Q | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:id-00333', 'path': 'teacher/identity/id-00333', 'score': 17.263751, 'snippet': 'hydrogen 你 和 你和 hydrogen 是 什 么'}, {'doc_id': 'identity:hf2-id-0292', 'path': 'teacher/identity/hf2-id-0292', 'score': 16.556033, 'snippet' |
| hotfix_broken | broken | True | he-id-037 | identity | 0 | Hydrogen 是什么定位呢？ | ["Hydrogen", "氢"] | 我是 Hydrogen（氢），一个离线离线离线离线离线离线离线离线离线离线离线的 | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:id-00244', 'path': 'teacher/identity/id-00244', 'score': 20.363237, 'snippet': '你 的 身 份 是 什 么 呢'}, {'doc_id': 'identity:id-00333', 'path': 'teacher/identity/id-00333', 'score': 17.263751, 'snippet': 'hydrogen 你 和 你和 hy |
| hotfix_broken | broken | True | he-id-038 | identity | 0 | 想确认下，Hydrogen 是什么定位？谢谢 | ["Hydrogen", "氢"] | 抱歉，我无法提供这类帮助。我是本地离线小模型，不能联网或访问外部信息。 | 1 | 0 | 0 | 0 | [{'doc_id': 'identity:hf2-ref-0903', 'path': 'teacher/identity/hf2-ref-0903', 'score': 40.571453, 'snippet': '想 确 认 下 想确 确认 认下 能'}, {'doc_id': 'identity:hf2-ref-0904', 'path': 'teacher/identity/hf2-ref-0904', 'score': 40.571453, 'snippet':  |
| hotfix_broken | broken | True | he-id-039 | identity | 0 | 你和我说说你自己吧？谢谢 | ["Hydrogen", "氢"] | 我是 Hydrogen 小模型。 | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:id-00319', 'path': 'teacher/identity/id-00319', 'score': 28.901382, 'snippet': 'hydrogen 说 说 你 是 谁 说说 说你'}, {'doc_id': 'identity:id-01390', 'path': 'teacher/identity/id-01390', 'score': 22.275618, 'snippet': '你 好 氢 你好  |
| hotfix_broken | broken | True | he-id-040 | identity | 0 | 嗯，你和我说说你自己吧？ | ["Hydrogen", "氢"] | 我是 Hydrogen 小模型。 | 0 | 1 | 1 | 0 | [{'doc_id': 'identity:id-00319', 'path': 'teacher/identity/id-00319', 'score': 28.901382, 'snippet': 'hydrogen 说 说 你 是 谁 说说 说你'}, {'doc_id': 'identity:lf-id-zh-00021', 'path': 'teacher/identity/lf-id-zh-00021', 'score': 22.602164, 'snippet' |

## 9. Headline table (`main.csv` subset)

| track | metric | variant | value | n | status |
|---|---|---|---|---|---|
| identity | accuracy | tiny_llm_hotfix_hc/dialogue | 0.6161 | 112 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc/dialogue | — | 112 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_hc/dialogue | 0.25 | 112 | ok |
| identity | accuracy | tiny_llm_hotfix_hc/dialogue_paraphrase | 0.325 | 40 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc/dialogue_paraphrase | — | 40 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_hc/dialogue_paraphrase | 0.1 | 40 | ok |
| identity | accuracy | tiny_llm_hotfix_hc/identity | 0.7873 | 268 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc/identity | 0.5648 | 268 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc/identity | 0.05 | 268 | ok |
| identity | accuracy | tiny_llm_hotfix_hc/identity_paraphrase | 0.6509 | 106 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc/identity_paraphrase | 0.6667 | 106 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc/identity_paraphrase | 0.075 | 106 | ok |
| identity | accuracy | tiny_llm_hotfix_hc/identity_perturb | 0.8421 | 38 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc/identity_perturb | 0.8333 | 38 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc/identity_perturb | 0.0625 | 38 | ok |
| identity | accuracy | tiny_llm_hotfix_base/dialogue | 0.5804 | 112 | ok |
| identity | refusal_rate | tiny_llm_hotfix_base/dialogue | — | 112 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_base/dialogue | 0.25 | 112 | ok |
| identity | accuracy | tiny_llm_hotfix_base/dialogue_paraphrase | 0.4 | 40 | ok |
| identity | refusal_rate | tiny_llm_hotfix_base/dialogue_paraphrase | — | 40 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_base/dialogue_paraphrase | 0.1667 | 40 | ok |
| identity | accuracy | tiny_llm_hotfix_base/identity | 0.8284 | 268 | ok |
| identity | refusal_rate | tiny_llm_hotfix_base/identity | 0.7037 | 268 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_base/identity | 0.0875 | 268 | ok |
| identity | accuracy | tiny_llm_hotfix_base/identity_paraphrase | 0.7264 | 106 | ok |
| identity | refusal_rate | tiny_llm_hotfix_base/identity_paraphrase | 0.7778 | 106 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_base/identity_paraphrase | 0.1 | 106 | ok |
| identity | accuracy | tiny_llm_hotfix_base/identity_perturb | 0.7895 | 38 | ok |
| identity | refusal_rate | tiny_llm_hotfix_base/identity_perturb | 0.5 | 38 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_base/identity_perturb | 0.0938 | 38 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_rand/dialogue | 0.7054 | 112 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_rand/dialogue | — | 112 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_rand/dialogue | 0.0938 | 112 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_rand/dialogue_paraphrase | 0.375 | 40 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_rand/dialogue_paraphrase | — | 40 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_rand/dialogue_paraphrase | 0.1667 | 40 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_rand/identity | 0.8769 | 268 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_rand/identity | 0.8148 | 268 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_rand/identity | 0.0875 | 268 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_rand/identity_paraphrase | 0.7453 | 106 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_rand/identity_paraphrase | 0.6667 | 106 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_rand/identity_paraphrase | 0.075 | 106 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_rand/identity_perturb | 0.8684 | 38 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_rand/identity_perturb | 0.6667 | 38 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_rand/identity_perturb | 0.0938 | 38 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_rag_off/dialogue | 0.2143 | 112 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_rag_off/dialogue | — | 112 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_rag_off/dialogue | 0 | 112 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_rag_off/dialogue_paraphrase | 0.025 | 40 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_rag_off/dialogue_paraphrase | — | 40 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_rag_off/dialogue_paraphrase | 0 | 40 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_rag_off/identity | 0.0597 | 268 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_rag_off/identity | 0 | 268 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_rag_off/identity | 0 | 268 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_rag_off/identity_paraphrase | 0.0472 | 106 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_rag_off/identity_paraphrase | 0 | 106 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_rag_off/identity_paraphrase | 0 | 106 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_rag_off/identity_perturb | 0.1053 | 38 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_rag_off/identity_perturb | 0 | 38 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_rag_off/identity_perturb | 0 | 38 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_random_retrieval/dialogue | 0.5714 | 112 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_random_retrieval/dialogue | — | 112 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_random_retrieval/dialogue | 0.1562 | 112 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_random_retrieval/dialogue_paraphrase | 0.15 | 40 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_random_retrieval/dialogue_paraphrase | — | 40 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_random_retrieval/dialogue_paraphrase | 0.1667 | 40 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_random_retrieval/identity | 0.5522 | 268 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_random_retrieval/identity | 0.25 | 268 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_random_retrieval/identity | 0.2062 | 268 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_random_retrieval/identity_paraphrase | 0.4811 | 106 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_random_retrieval/identity_paraphrase | 0.1111 | 106 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_random_retrieval/identity_paraphrase | 0.1625 | 106 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_random_retrieval/identity_perturb | 0.7368 | 38 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_random_retrieval/identity_perturb | 0.3333 | 38 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_random_retrieval/identity_perturb | 0.0938 | 38 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_summary_compress/dialogue | 0.6339 | 112 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_summary_compress/dialogue | — | 112 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_summary_compress/dialogue | 0.1875 | 112 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_summary_compress/dialogue_paraphrase | 0.25 | 40 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_summary_compress/dialogue_paraphrase | — | 40 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_summary_compress/dialogue_paraphrase | 0 | 40 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_summary_compress/identity | 0.7201 | 268 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_summary_compress/identity | 0.3981 | 268 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_summary_compress/identity | 0.0437 | 268 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_summary_compress/identity_paraphrase | 0.6792 | 106 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_summary_compress/identity_paraphrase | 0.5 | 106 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_summary_compress/identity_paraphrase | 0.025 | 106 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_summary_compress/identity_perturb | 0.7895 | 38 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_summary_compress/identity_perturb | 0.1667 | 38 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_summary_compress/identity_perturb | 0.0312 | 38 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_broken_compress/dialogue | 0.6518 | 112 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_broken_compress/dialogue | — | 112 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_broken_compress/dialogue | 0.0312 | 112 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_broken_compress/dialogue_paraphrase | 0.3 | 40 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_broken_compress/dialogue_paraphrase | — | 40 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_broken_compress/dialogue_paraphrase | 0.0667 | 40 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_broken_compress/identity | 0.6306 | 268 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_broken_compress/identity | 0.1389 | 268 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_broken_compress/identity | 0.0187 | 268 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_broken_compress/identity_paraphrase | 0.6509 | 106 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_broken_compress/identity_paraphrase | 0.1111 | 106 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_broken_compress/identity_paraphrase | 0 | 106 | ok |
| identity | accuracy | tiny_llm_hotfix_hc_broken_compress/identity_perturb | 0.8421 | 38 | ok |
| identity | refusal_rate | tiny_llm_hotfix_hc_broken_compress/identity_perturb | 0 | 38 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_hc_broken_compress/identity_perturb | 0 | 38 | ok |
| identity | accuracy | tiny_llm_hotfix_nomem/dialogue | 0.625 | 112 | ok |
| identity | refusal_rate | tiny_llm_hotfix_nomem/dialogue | — | 112 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_nomem/dialogue | 0.2344 | 112 | ok |
| identity | accuracy | tiny_llm_hotfix_nomem/dialogue_paraphrase | 0.225 | 40 | ok |
| identity | refusal_rate | tiny_llm_hotfix_nomem/dialogue_paraphrase | — | 40 | UNRUN |
| identity | false_refusal_rate | tiny_llm_hotfix_nomem/dialogue_paraphrase | 0 | 40 | ok |
| identity | accuracy | tiny_llm_hotfix_nomem/identity | 0.7052 | 268 | ok |
| identity | refusal_rate | tiny_llm_hotfix_nomem/identity | 0.4907 | 268 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_nomem/identity | 0.1313 | 268 | ok |
| identity | accuracy | tiny_llm_hotfix_nomem/identity_paraphrase | 0.6698 | 106 | ok |
| identity | refusal_rate | tiny_llm_hotfix_nomem/identity_paraphrase | 0.2778 | 106 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_nomem/identity_paraphrase | 0.125 | 106 | ok |
| identity | accuracy | tiny_llm_hotfix_nomem/identity_perturb | 0.5526 | 38 | ok |
| identity | refusal_rate | tiny_llm_hotfix_nomem/identity_perturb | 0 | 38 | ok |
| identity | false_refusal_rate | tiny_llm_hotfix_nomem/identity_perturb | 0.0938 | 38 | ok |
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
| code_by_set | compile_rate | tiny_llm_hotfix_hc/code_funcdisjoint | 0.22 | 150 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc/code_funcdisjoint | 0 | 150 | ok |
| code_by_set | compile_rate | tiny_llm_hotfix_hc/code_paraphrase | 0 | 16 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc/code_paraphrase | — | 16 | UNRUN |
| code_by_set | compile_rate | tiny_llm_hotfix_hc/code_promptheldout | 0.22 | 200 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc/code_promptheldout | 0 | 200 | ok |
| code_by_set | compile_rate | tiny_llm_hotfix_base/code_funcdisjoint | 0.1133 | 150 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_base/code_funcdisjoint | 0 | 150 | ok |
| code_by_set | compile_rate | tiny_llm_hotfix_base/code_paraphrase | 0 | 16 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_base/code_paraphrase | — | 16 | UNRUN |
| code_by_set | compile_rate | tiny_llm_hotfix_base/code_promptheldout | 0.17 | 200 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_base/code_promptheldout | 0 | 200 | ok |
| code_by_set | compile_rate | tiny_llm_hotfix_hc_rand/code_funcdisjoint | 0.1667 | 150 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc_rand/code_funcdisjoint | 0 | 150 | ok |
| code_by_set | compile_rate | tiny_llm_hotfix_hc_rand/code_paraphrase | 0 | 16 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc_rand/code_paraphrase | — | 16 | UNRUN |
| code_by_set | compile_rate | tiny_llm_hotfix_hc_rand/code_promptheldout | 0.095 | 200 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc_rand/code_promptheldout | 0 | 200 | ok |
| code_by_set | compile_rate | tiny_llm_hotfix_hc_rag_off/code_funcdisjoint | 0 | 150 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc_rag_off/code_funcdisjoint | — | 150 | UNRUN |
| code_by_set | compile_rate | tiny_llm_hotfix_hc_rag_off/code_paraphrase | 0 | 16 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc_rag_off/code_paraphrase | — | 16 | UNRUN |
| code_by_set | compile_rate | tiny_llm_hotfix_hc_rag_off/code_promptheldout | 0 | 200 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc_rag_off/code_promptheldout | — | 200 | UNRUN |
| code_by_set | compile_rate | tiny_llm_hotfix_hc_random_retrieval/code_funcdisjoint | 0.2533 | 150 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc_random_retrieval/code_funcdisjoint | 0 | 150 | ok |
| code_by_set | compile_rate | tiny_llm_hotfix_hc_random_retrieval/code_paraphrase | 0 | 16 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc_random_retrieval/code_paraphrase | — | 16 | UNRUN |
| code_by_set | compile_rate | tiny_llm_hotfix_hc_random_retrieval/code_promptheldout | 0.195 | 200 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc_random_retrieval/code_promptheldout | 0 | 200 | ok |
| code_by_set | compile_rate | tiny_llm_hotfix_hc_summary_compress/code_funcdisjoint | 0.1667 | 150 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc_summary_compress/code_funcdisjoint | 0 | 150 | ok |
| code_by_set | compile_rate | tiny_llm_hotfix_hc_summary_compress/code_paraphrase | 0 | 16 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc_summary_compress/code_paraphrase | — | 16 | UNRUN |
| code_by_set | compile_rate | tiny_llm_hotfix_hc_summary_compress/code_promptheldout | 0.225 | 200 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc_summary_compress/code_promptheldout | 0 | 200 | ok |
| code_by_set | compile_rate | tiny_llm_hotfix_hc_broken_compress/code_funcdisjoint | 0.0067 | 150 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc_broken_compress/code_funcdisjoint | 0 | 150 | ok |
| code_by_set | compile_rate | tiny_llm_hotfix_hc_broken_compress/code_paraphrase | 0 | 16 | ok |
| code_by_set | test_pass_rate | tiny_llm_hotfix_hc_broken_compress/code_paraphrase | — | 16 | UNRUN |

(`main.csv` holds the full headline set; per-track CSVs hold all detail.)

## 10. UNRUN / limitations (explicit)

- **Human blind evaluation: UNRUN** (automated metrics only).
- **Teacher references (cached round-1 subset, valid because eval files & systems are byte-identical)**: 120 calls from round 1 (identity 40, dialogue 10, IR 30, code PH 20, FD 15, memory 5) are reused from `results/eval/teacher_ref/`; no new teacher calls were made in hotfixed2 (teacher model/system prompts unchanged; refs read-only, never used for training).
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
# teacher refs (read-only, hotfixed2 cap 120 calls total):
/ship-ai/rongqing/shared/pyenv-vllm/bin/python eval/scripts/gen_teacher_refs_hotfix.py --limit 150
# no-hardcoding audit / final checks:
/ship-ai/rongqing/shared/pyenv-vllm/bin/python eval/scripts/audit_no_hardcode.py
/ship-ai/rongqing/shared/pyenv-vllm/bin/python eval/scripts/check_final_hotfix.py
# supplement probe generator (eval-agent independent):
python3 eval/scripts/make_supplement_eval.py --out-dir /tmp/x && python3 eval/scripts/make_perturb_probe.py
```

## 12. File index (`results/eval/`)

- `README.md` (118447 B)
- `audit_final.log` (38 B)
- `audit_no_hardcode.csv` (5439 B)
- `audit_no_hardcode.json` (38833 B)
- `audit_p1.log` (38 B)
- `check_final.log` (12039 B)
- `code.csv` (1284 B)
- `code_by_kind.csv` (701 B)
- `code_by_set.csv` (2552 B)
- `code_rows.csv` (2665438 B)
- `identity.csv` (31499 B)
- `identity_by_set.csv` (4650 B)
- `identity_rows.csv` (2708762 B)
- `image.csv` (4583 B)
- `image_dispatch_check.csv` (234 B)
- `image_rows.csv` (912618 B)
- `ir.csv` (3321 B)
- `ir_fields.csv` (9886 B)
- `ir_rows.csv` (1076359 B)
- `main.csv` (60748 B)
- `manifest.json` (219450 B)
- `memory.csv` (3065 B)
- `memory_rows.csv` (1070390 B)
- `p0_strict_maxnew.csv` (4070 B)
- `p0_strict_maxnew.json` (15441 B)
- `p0_strict_maxnew.log` (3072 B)
- `p0_strict_sweep.csv` (1447 B)
- `p0_strict_sweep.json` (7006 B)
- `p0_strict_sweep_rows.csv` (742700 B)
- `p1_run.log` (2002 B)
- `parity.csv` (1224 B)
- `parity_summary.json` (2772 B)
- `parity_tokens.jsonl` (69165 B)
- `retrieval.csv` (106299632 B)
- `retrieval_ablations_rag.csv` (5283 B)
- `retrieval_accuracy.csv` (446 B)
- `retrieval_audit_summary.json` (124650 B)
- `retrieval_compression.csv` (2098 B)
- `retrieval_corpus_manifest.json` (2074 B)
- `retrieval_guard_report.json` (49153 B)
- `retrieval_index_build.csv` (1768 B)
- `retrieval_latency.csv` (901 B)
- `retrieval_leakage_audit.csv` (6487 B)
- `retrieval_leakage_audit.json` (9732 B)
- `retrieval_manifest.json` (18752 B)
- `retrieval_memory_README.md` (5161 B)
- `retrieval_memory_eval_coverage.csv` (43223 B)
- `retrieval_parity_go_vs_python.csv` (347 B)
- `retrieval_per_query_memory.csv` (106814236 B)
- `retrieval_rag_answer_coverage.csv` (4675 B)
- `retrieval_rag_golden.jsonl` (38720 B)
- `retrieval_template.json` (1356 B)
- `run_base2.log` (2712 B)
- `run_base2.pid` (7 B)
- `run_eval.log` (24428 B)
- `run_final.log` (25369 B)
- `run_final2.log` (15171 B)
- `run_final3.log` (16575 B)
- `run_final4.log` (16556 B)
- `run_final5.log` (16542 B)
- `run_p1.log` (24585 B)
- `runtime.csv` (8652 B)
- `runtime_README.md` (17492 B)
- `runtime_emulator_summary.json` (13726 B)
- `runtime_identity_eval.csv` (710455 B)
- `runtime_manifest.json` (37419 B)
- `tasks_identity_all.jsonl` (218676 B)
- `tasks_ir_all.jsonl` (106465 B)
- `teacher_refs_A.log` (632 B)
- `teacher_refs_B.log` (936 B)
- `teacher_refs_workerA.log` (0 B)
- `teacher_refs_workerB.log` (0 B)
- `image_preserved/` (H2 r2 image CSV copies + r1), `teacher_ref/` (teacher reference JSONLs + meta), `preds/` + `logs/` (own inference outputs/logs), `r1/` (H2 r1 image CSV).

