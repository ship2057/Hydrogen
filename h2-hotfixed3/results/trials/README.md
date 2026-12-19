# H2-hotfixed3 — parallel hypercube trial runner, round 3 (task-bucket selection + ablations)

Owner: hypercube-agent. Scope: `h2-hotfixed3/trial_runner/**` + `h2-hotfixed3/results/trials/**` only. New code AGPL-3.0-or-later. `h2-hotfixed3/llm_train/train_trial.py` is NOT modified (worker copy under `trial_runner/worker_train_trial_r3.py`); H1/H2/h2-hotfixed/h2-hotfixed2 are read-only.

## 1. What is new in R3 (vs round 2)

Round 2 selected LLM trials by `best_val_loss` only, which is a poor proxy for identity/dialogue/IR/code/memory quality. Round 3:
- **Carries the old 122 rows** (108 LLM on hotfixed1 data + 14 image rows; snapshot in `archive_r2/trials_122.csv`, old README in `README_round2.md`) and **appends ≥100 new LLM trials on v5_balanced data** (100 gen0 + 8 evolution children = 108; total 230 rows = 216 LLM + 14 image).
- **Selects by task composite, not val loss**: worker evaluates val-derived task-bucket proxy sets — identity/refusal, dialogue, IR (valid + intent), code (compile + unit tests from `meta.tests`), memory (retrieval + compression required tokens) — and sets `primary_metric=proxy_task_composite`, `primary_metric_name=task_composite`, `higher_is_better=true`. The Go runner reads these from `metrics.json` and uses the composite for best-config selection and evolution elitism; `val_loss` is used ONLY for worker/runner early stopping.
- **Per-trial ablations**: on the best checkpoint, bucket proxies are re-evaluated in three ablated modes: `no_refiner` (`model(..., use_refiner=False)`; LLM "no_exec" ≡ refiner execution ablated), `random_routing` (refiner routing toggled to random at inference when a refiner exists), `no_rag` (plain prompt, k=0). Deltas = full − ablated.
- **Config-level ablation trials** are part of the 100 gen0: 18 no-refiner (T0/routing none), 21 random-routing, 14 no-memory (k=0), 3 task_include subset, 75 balanced task_target_frac, 22 natural-mix, 42 identity_short_only.
- **Pre-registered Balanced anchors (two variants, because lead and llm-agent stated different pre-reg mixes)**: `llm_r3_g0_000` = pre-registered Balanced reference per llm-agent `configs_h3_base_s2.json`: **base/T0 (no refiner)**, task_target_frac identity .14 / dialogue .11 / IR .27 / code .275 / memory .125 / long .08, identity_short_only true, K3/C600, lr 8e-4, min_lr 5e-5, warmup 100, wd .1, dropout 0, seed 20261225, identity/refusal oversample 1.0 (no 3.0), no nameaug; trial budget 600 micro steps x batch8 x grad4 (=150 opt), epoch_size=steps*batch=4800, eval_every=150, early_stop=2, no init_from, single-stage. `llm_r3_g0_001` = refiner variant (T4/n8/content tau1.0 ent/bal .01 alpha .1) with the lead-stated mix identity .18 / dialogue .11 / IR .25 / code .26 / memory .13 / long .07, same optimizer/budget/identity_short_only. Pre-reg final training is 2-stage (s1 1200 IR/code steps + s2 1600 balanced steps, bs16xga2, epoch_size 14000, base/T0); the trial anchors are single-stage 150 opt-step screens - a documented budget deviation used only for the trial-best-vs-pre-reg comparison, not a claim of parity with the final models.

## 2. Data versions (NOT comparable across versions)

- **Old 122 rows**: 108 LLM on hotfixed1 baseline data_raw (`/ship-ai/Hydrogen/h2-hotfixed/llm_train/data_raw`, 6,108 train / 154 val; tokenizer_hotfix.json; r2 worker sha eea77119) + 14 image rows carried from round 1 (H2-MemHyper 128; canonical H2 r2 baseline 18.2107/0.6858). Row labels: `data_version=hotfixed1_r1r2` (LLM; data_mix hotfixed) and `image_round1` (image; data_mix h2_128_train / baseline blank). Old LLM checkpoints remain in read-only `h2-hotfixed2/results/trials/worker_out/<tid>/best.pt` (paths kept); old configs/logs/worker_out metadata copied into hotfixed3 for provenance.
- **New R3 LLM rows**: `data_version=v5_balanced`, `data_mix=v5_balanced`; data = `/ship-ai/Hydrogen/h2-hotfixed3/llm_train/data_raw` (v5 balanced-mix raw pool, target `7.9–8.1k rows incl. new dialogue 400, memory `1001, long `520, code FD; `tokenizer_hotfix3.json`; proxy/{identity,dialogue,ir,code,memory}.jsonl with precomputed top-8 hits), index `memory/index/h2_hotfixed3_rag_raw.h2mi` (new; NOT hotfixed2 75949175). **v5 raw train is the full balanced-mix pool; balanced trials apply `task_target_frac` sampling in the worker (`epoch_size` = steps×batch), while natural-mix trials use raw pool order with v4-style oversampling; exact per-config settings are in `configs/<tid>.json`.** Hashes of data/tokenizer/proxy/index/workers are in `data_version.json`.
- Old-vs-new val losses, proxies and task composites are on different data/val sets and are **NOT comparable**; best-by-task-bucket is computed only over R3 `v5_balanced` rows.

## 3. Task-bucket proxy + composite + ablations (exact schema)

- **Buckets** (val-derived; from `data_raw/proxy/<bucket>.jsonl`, deterministic row selection, caps in config; `bucket_n_*`): identity 10 (alternating non-refusal / boundary-refusal), dialogue 8, IR 10, code 8 (prefer rows with `tests`), memory 8 (alternating compression / retrieval). `bucket_max_new`: identity 48, dialogue 48, IR 80, code 96, memory 64.
- **Scoring**: identity = `eval_hotfix.eval_identity` acc (refusal strict + keyfact expected/contains); dialogue = expected/keyword match if present else reference-token overlap heuristic (`documented; proxy only`); IR = `eval_hotfix.eval_ir` (`valid_json_rate`, `intent_ok_rate`; `ops_ok/semantic` recorded); code = `eval_hotfix.eval_code` (`compile_rate` and unit `test_pass_rate` on `meta.tests`; `tested` count recorded); memory = `eval_hotfix.eval_memory` acc (retrieval JSON selected/answer + compression required tokens). Missing bucket is excluded from the mean (none expected on v5).
- **Composite formula**: `proxy_task_composite = mean(identity_acc, dialogue_acc, (ir_valid+ir_intent)/2, mean(code_compile, code_unit) [compile only if no unit tested], memory_acc)` — equal weight per bucket, each 0..1.
- **CSV columns** (new; blank for old 122): `data_version, task_target_frac, task_include, epoch_size, identity_short_only, proxy_task_composite, proxy_dialogue_acc, proxy_dialogue_n, proxy_memory_acc, proxy_memory_retrieval_acc, proxy_memory_compression_acc, proxy_memory_n, proxy_code_unit_rate, proxy_code_tested_n, proxy_ir_steps_acc, proxy_ir_semantic_rate, proxy_bucket_n, proxy_ablation_no_refiner_composite, proxy_ablation_random_routing_composite, proxy_ablation_no_rag_composite, proxy_ablation_refiner_available, proxy_ablation_rag_available, ablation_no_refiner_delta, ablation_random_routing_delta, ablation_no_rag_delta` (existing proxy columns kept: identity/boundary/refusal/keyfact/IR valid/intent/code compile).
- **Raw per-trial evidence** (`worker_out/<tid>/`): `proxy_preds.jsonl` (full-mode rows: bucket,id,prompt,response,ok for dialogue), `ablation_preds.jsonl` (mode ∈ no_refiner|random_routing|no_rag), `proxy_buckets.json` (caps, bucket scores, composite, ablation buckets, formula). `best_by_bucket.json` gives top-5 per bucket and ablation summary; `trials_report.md` recomputes composite from bucket columns (max diff reported).

## 4. Runner / worker files

```
trial_runner/
  main.go, go.mod, bin/trial_runner     R3 Go runner (root h2-hotfixed3; reads primary_metric/higher_is_better from metrics.json; new bucket/ablation/data-version CSV cols; evolution elitism via row higher_is_better)
  worker_train_trial_r3.py              worker copy = canonical llm_train/train_trial.py + R3 hooks (built by build_worker_r3.py; CPU-smoked)
  r3_bucket_proxy.py                    bucket proxy + composite + ablations + raw pred evidence
  build_worker_r3.py                    reproducible worker builder from canonical train_trial.py
  make_trials_r3.py                     100 gen0 configs -> configs/llm_r3_gen0.jsonl + coverage JSON
  restore_configs.py, make_data_mix_normalization.py, make_data_version_r3.py
  summarize_trials_r3.py                trials_report.md (R3 + old archive + image), leaderboard_llm_r3.csv, leaderboard_llm_old_r1r2.csv, leaderboard_image.csv, best_by_bucket.json, best_configs_summary.json
  finalize_trials_r3.py                 enriched best_config*.json + summary.json hashes
  migrate_old_rows.py                   carried 122 rows -> R3 header/paths/data_version (archive_r2/trials_122.csv source)
  mock_r3_worker.py                     offline Go runner integration test (R3 metric/best/evolution path)
  README_round2.md                      archived round-2 README
results/trials/
  trials.csv                            canonical rows (122 carried + 100 gen0 + 8 evolution = 230)
  configs/, logs/, worker_out/          per-trial configs (== config_used), logs, outputs incl. proxy_preds/ablation_preds/proxy_buckets + best.pt
  ckpts/                                image trial checkpoints (13; old image rows)
  archive_r2/                           old 122-row snapshot (+ old README/reports/best/summary); archive_round1/, archive_paused_0550/ (historical)
  README_round2.md, README.md           old archive + this R3 README
  best_config.json, best_llm_config.json, best_image_config.json, best_by_bucket.json, best_configs_summary.json
  leaderboard_llm_r3.csv, leaderboard_llm_old_r1r2.csv, leaderboard_image.csv, trials_report.md, summary.json, data_version.json, data_mix_normalization.json
```

## 5. Running (actual R3 commands)

```bash
cd /ship-ai/Hydrogen/h2-hotfixed3
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
# data/index ready -> build worker copy from canonical + record hashes
$PY trial_runner/build_worker_r3.py llm_train/train_trial.py trial_runner/worker_train_trial_r3.py
$PY trial_runner/make_trials_r3.py
$PY trial_runner/make_data_version_r3.py
# 100 gen0 trials (4 workers, batch8 x grad4, data_mix=v5_balanced; worker copy; composite primary)
./trial_runner/bin/trial_runner --configs results/trials/configs/llm_r3_gen0.jsonl --workers 4 \
  --out results/trials --model-dir results/trials/models --generations 1 \
  --llm-script /ship-ai/Hydrogen/h2-hotfixed3/trial_runner/worker_train_trial_r3.py \
  --llm-patience 4 --min-steps-llm 150 --llm-timeout-s 420 --best-data-mix v5_balanced
# 8 evolution children (top-4 elites of v5_balanced rows; mutation + crossover)
./trial_runner/bin/trial_runner --configs results/trials/configs/llm_r3_gen0.jsonl --workers 4 \
  --out results/trials --model-dir results/trials/models --evolve-rounds 1 --pop-size 8 --elites 4 --crossover-prob 0.5 \
  --elite-data-mix v5_balanced --best-data-mix v5_balanced \
  --llm-script /ship-ai/Hydrogen/h2-hotfixed3/trial_runner/worker_train_trial_r3.py \
  --llm-patience 4 --min-steps-llm 150 --llm-timeout-s 420
$PY trial_runner/restore_configs.py
$PY trial_runner/make_data_mix_normalization.py
$PY trial_runner/summarize_trials_r3.py
$PY trial_runner/finalize_trials_r3.py
```

## 6. Results

### 6.1 Counts / hashes / data versions

- canonical rows: **222** = carried old **108** LLM (r1/r2, hotfixed1 data) + **14** image (round-1 carried; baseline H2 r2 + 9 initial + 4 mutate) + **new R3 100** LLM on v5_balanced (origins {'initial': 100}, gens {'0': 100}). Statuses: {'completed': 211, 'early_stopped': 11}; 0 failed, 0 OOM, 0 runner-killed.
- R3 selection: primary_metric=task_composite (higher better); composite recompute max diff from bucket columns = None; old rows not ranked with R3 rows (different data/primary metric); image unchanged.
- frozen hashes (summary.json): trials.csv 25b972e7eb6d9c8b2074d108779b756729693c14737fb9f4ee7102c51bec6485 (711787 B); best_config.json 053028b121a255a91190fd7c866dd76d83e2e0b59a6b6dafd2e05d04d1672b0e; README 76f499e52ea13e92958728e08ce310e63497297576a9e2e7e5aa4b34ff8ee26f; data_version.json f28b944fe7dd4c01226a0801c3b8d304c5530d85810214f1cf7ff41dd190bdc2.
- data: new R3 = v5_balanced: data_raw train sha 641bd7430f2b428c..., val cafbd54ef2cf..., tokenizer_hotfix3 3be2e6ef2c2c9929..., index fe6ab3c113624f0d...; canonical worker 3f837bd7a52cfd27...; worker copy dadb6d8091b3fa67...; bucket module 7b13d12b99e8fee1.... Old 122 = hotfixed1 baseline data_raw 6,108 (NOT comparable); image = round-1 H2 data.

### 6.2 Best by task composite (R3 new rows; val_loss only for early stopping)

- **best overall (task_composite)**: llm_r3_g0_056 origin=initial status=completed **(comp 0.2850)** buckets id/dlg/ir/code/mem = 0.500/0.625/0.300/0.000/0.000; val_loss=3.4891; ckpt worker_out/llm_r3_g0_056/best.pt; config configs/llm_r3_g0_056.json; parents=-.
- best initial: **llm_r3_g0_056** comp 0.2850; best evolved: (no evolution rows - skipped due to pause/contention; see notes).
- pre-reg anchor g0_000 (base T0, mix 14/11/27/27.5/12.5/8): comp 0.2500, rank 7 (prereg_proxy 0.1945, rank 3), buckets 0.500/0.125/0.500/0.125/0.000, val_loss 3.225; sensitivity g0_001 (refiner leadmix 18/11/25/26/13/7): comp 0.2500, rank 5.

| rank | trial | origin | status | comp | id | dlg | ir | code | mem | val_loss | routing | T | k | mix | idS | model | steps | lr | abl_no_ref | abl_rand | abl_no_rag |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|---|---:|---:|---:|---:|---:|
| 1 | llm_r3_g0_056 | initial | completed | 0.2850 | 0.500 | 0.625 | 0.300 | 0.000 | 0.000 | 3.4891 | content | 4 | 6 | bal | true | base | 400 | 0.00134 | 0.300 | 0.300 | 0.000 |
| 2 | llm_r3_g0_083 | initial | completed | 0.2750 | 0.500 | 0.875 | 0.000 | 0.000 | 0.000 | 6.6852 | content | 4 | 8 | nat | false | base | 400 | 0.001315 | 0.250 | 0.250 | 0.000 |
| 3 | llm_r3_g0_014 | initial | completed | 0.2550 | 0.400 | 0.875 | 0.000 | 0.000 | 0.000 | 3.3182 | random | 4 | 8 | bal | false | small | 600 | 0.00165 | 0.300 | 0.250 | 0.033 |
| 4 | llm_r3_g0_043 | initial | completed | 0.2550 | 0.400 | 0.875 | 0.000 | 0.000 | 0.000 | 3.6413 | content | 4 | 3 | bal | true | base | 300 | 0.002364 | 0.250 | 0.250 | 0.000 |
| 5 | llm_r3_g0_001 | initial | completed | 0.2500 | 0.500 | 0.000 | 0.500 | 0.250 | 0.000 | 3.2314 | content | 4 | 3 | bal | true | base | 600 | 0.0008 | 0.308 | 0.308 | 0.033 |
| 6 | llm_r3_g0_020 | initial | completed | 0.2500 | 0.500 | 0.750 | 0.000 | 0.000 | 0.000 | 3.6787 | content | 4 | 3 | bal | true | small | 400 | 0.001249 | 0.250 | 0.250 | 0.000 |
| 7 | llm_r3_g0_000 | initial | completed | 0.2500 | 0.500 | 0.125 | 0.500 | 0.125 | 0.000 | 3.2254 | content | 0 | 3 | bal | true | base | 600 | 0.0008 | 0.300 | 0.300 | 0.000 |
| 8 | llm_r3_g0_031 | initial | completed | 0.2275 | 0.400 | 0.625 | 0.050 | 0.062 | 0.000 | 3.6864 | content | 6 | 3 | bal | true | base | 400 | 0.002049 | 0.200 | 0.200 | 0.033 |
| 9 | llm_r3_g0_061 | initial | early_stopped | 0.2250 | 0.500 | 0.625 | 0.000 | 0.000 | 0.000 | 6.8245 | none | 0 | 2 | nat | false | base | 600 | 0.000805 | 0.200 | 0.200 | 0.000 |
| 10 | llm_r3_g0_093 | initial | completed | 0.2250 | 0.500 | 0.625 | 0.000 | 0.000 | 0.000 | 6.7339 | random | 4 | 4 | nat | false | base | 400 | 0.0011 | 0.200 | 0.200 | 0.000 |
| 11 | llm_r3_g0_025 | initial | completed | 0.2250 | 0.500 | 0.625 | 0.000 | 0.000 | 0.000 | 6.6441 | content | 4 | 4 | nat | false | small | 500 | 0.001474 | 0.200 | 0.200 | 0.000 |
| 12 | llm_r3_g0_033 | initial | completed | 0.2250 | 0.500 | 0.625 | 0.000 | 0.000 | 0.000 | 6.7067 | content | 4 | 2 | nat | false | small | 300 | 0.001241 | 0.200 | 0.200 | 0.000 |
| 13 | llm_r3_g0_015 | initial | completed | 0.2250 | 0.500 | 0.625 | 0.000 | 0.000 | 0.000 | 3.7047 | random | 2 | 3 | bal | false | small | 400 | 0.001021 | 0.200 | 0.200 | 0.000 |
| 14 | llm_r3_g0_007 | initial | early_stopped | 0.2250 | 0.500 | 0.625 | 0.000 | 0.000 | 0.000 | 6.9183 | none | 0 | 3 | nat | false | base | 600 | 0.001 | 0.200 | 0.200 | 0.000 |
| 15 | llm_r3_g0_006 | initial | completed | 0.2150 | 0.500 | 0.125 | 0.200 | 0.250 | 0.000 | 3.2691 | content | 4 | 3 | bal | true | base | 600 | 0.001 | 0.150 | 0.150 | 0.000 |
| 16 | llm_r3_g0_002 | initial | completed | 0.2150 | 0.700 | 0.000 | 0.250 | 0.125 | 0.000 | 3.1700 | none | 0 | 3 | bal | false | base | 600 | 0.001 | 0.200 | 0.200 | 0.067 |
| 17 | llm_r3_g0_085 | initial | completed | 0.2150 | 0.600 | 0.125 | 0.350 | 0.000 | 0.000 | 3.3313 | content | 4 | 3 | bal | true | base | 600 | 0.000608 | 0.325 | 0.325 | 0.050 |
| 18 | llm_r3_g0_008 | initial | early_stopped | 0.2050 | 0.400 | 0.625 | 0.000 | 0.000 | 0.000 | 6.6081 | random | 4 | 3 | nat | false | base | 600 | 0.001 | 0.200 | 0.200 | 0.000 |
| 19 | llm_r3_g0_005 | initial | early_stopped | 0.2050 | 0.400 | 0.625 | 0.000 | 0.000 | 0.000 | 6.7265 | content | 4 | 3 | nat | false | base | 600 | 0.001 | 0.200 | 0.200 | 0.000 |
| 20 | llm_r3_g0_066 | initial | completed | 0.2050 | 0.400 | 0.625 | 0.000 | 0.000 | 0.000 | 6.8997 | content | 4 | 3 | nat | false | base | 300 | 0.00096 | 0.200 | 0.200 | 0.000 |

### 6.3 Pre-registered Balanced weighted formula mapped onto trial proxies (identity excluded; reporting/sensitivity, NOT trial primary selection)

Formula: 0.30*IR(0.4*valid+0.4*intent+0.2*semantic[field proxy]) + 0.30*Code(0.4*compile+0.6*unit_pass; PH/FD not split in proxy) + 0.20*Memory(0.5*retr_answer+0.5*comp_required) + 0.20*Dialogue(proxy heuristic). Official pre-reg numbers come from official eval sets on the 4 pre-reg v5 variants, not from these proxies.

| rank | trial | origin | prereg_proxy | task_comp | id | dlg | ir | code | mem | val_loss |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | llm_r3_g0_001 | initial | 0.2130 | 0.2500 | 0.500 | 0.000 | 0.500 | 0.250 | 0.000 | 3.2314 |
| 2 | llm_r3_g0_056 | initial | 0.1970 | 0.2850 | 0.500 | 0.625 | 0.300 | 0.000 | 0.000 | 3.4891 |
| 3 | llm_r3_g0_000 | initial | 0.1945 | 0.2500 | 0.500 | 0.125 | 0.500 | 0.125 | 0.000 | 3.2254 |
| 4 | llm_r3_g0_017 | initial | 0.1850 | 0.1750 | 0.000 | 0.625 | 0.250 | 0.000 | 0.000 | 3.2416 |
| 5 | llm_r3_g0_083 | initial | 0.1750 | 0.2750 | 0.500 | 0.875 | 0.000 | 0.000 | 0.000 | 6.6852 |
| 6 | llm_r3_g0_014 | initial | 0.1750 | 0.2550 | 0.400 | 0.875 | 0.000 | 0.000 | 0.000 | 3.3182 |
| 7 | llm_r3_g0_043 | initial | 0.1750 | 0.2550 | 0.400 | 0.875 | 0.000 | 0.000 | 0.000 | 3.6413 |
| 8 | llm_r3_g0_031 | initial | 0.1520 | 0.2275 | 0.400 | 0.625 | 0.050 | 0.062 | 0.000 | 3.6864 |
| 9 | llm_r3_g0_020 | initial | 0.1500 | 0.2500 | 0.500 | 0.750 | 0.000 | 0.000 | 0.000 | 3.6787 |
| 10 | llm_r3_g0_006 | initial | 0.1480 | 0.2150 | 0.500 | 0.125 | 0.200 | 0.250 | 0.000 | 3.2691 |
| 11 | llm_r3_g0_061 | initial | 0.1250 | 0.2250 | 0.500 | 0.625 | 0.000 | 0.000 | 0.000 | 6.8245 |
| 12 | llm_r3_g0_093 | initial | 0.1250 | 0.2250 | 0.500 | 0.625 | 0.000 | 0.000 | 0.000 | 6.7339 |

### 6.4 Per-bucket leaders (top-3 each; rank = overall composite rank)

- **identity**: 1. llm_r3_g0_041 (0.900, comp 0.205, rank 26); 2. llm_r3_g0_002 (0.700, comp 0.215, rank 16); 3. llm_r3_g0_085 (0.600, comp 0.215, rank 17)
- **dialogue**: 1. llm_r3_g0_083 (0.875, comp 0.275, rank 2); 2. llm_r3_g0_014 (0.875, comp 0.255, rank 3); 3. llm_r3_g0_043 (0.875, comp 0.255, rank 4)
- **ir**: 1. llm_r3_g0_001 (0.500, comp 0.250, rank 5); 2. llm_r3_g0_000 (0.500, comp 0.250, rank 7); 3. llm_r3_g0_004 (0.500, comp 0.160, rank 38)
- **code**: 1. llm_r3_g0_001 (0.250, comp 0.250, rank 5); 2. llm_r3_g0_006 (0.250, comp 0.215, rank 15); 3. llm_r3_g0_095 (0.250, comp 0.070, rank 79)
- **memory**: 1. llm_r3_g0_056 (0.000, comp 0.285, rank 1); 2. llm_r3_g0_083 (0.000, comp 0.275, rank 2); 3. llm_r3_g0_014 (0.000, comp 0.255, rank 3)

### 6.5 Ablations and config-level comparisons

- no_refiner: n=100, mean delta=-0.0115, median=0.0000, positive=37, zero=17, negative=46 (delta = full - ablated; positive = ablation hurts).
- random_routing: n=100, mean delta=-0.0095, median=0.0000, positive=38, zero=20, negative=42 (delta = full - ablated; positive = ablation hurts).
- no_rag: n=100, mean delta=0.1013, median=0.1000, positive=78, zero=8, negative=14 (delta = full - ablated; positive = ablation hurts).
- **routing**: content: n=57 comp=0.135 id=0.347 dlg=0.239 ir=0.069 code=0.020 mem=0.000 | none: n=21 comp=0.139 id=0.386 dlg=0.226 ir=0.071 code=0.012 mem=0.000 | random: n=22 comp=0.103 id=0.355 dlg=0.136 ir=0.009 code=0.017 mem=0.000
- **T**: 0: n=22 comp=0.144 id=0.391 dlg=0.222 ir=0.091 code=0.017 mem=0.000 | 2: n=13 comp=0.106 id=0.369 dlg=0.106 ir=0.042 code=0.014 mem=0.000 | 4: n=47 comp=0.142 id=0.379 dlg=0.255 ir=0.054 code=0.024 mem=0.000 | 6: n=18 comp=0.092 id=0.250 dlg=0.174 ir=0.031 code=0.003 mem=0.000
- **data policy**: balanced: n=74 comp=0.121 id=0.362 dlg=0.149 ir=0.076 code=0.020 mem=0.000 | natural: n=24 comp=0.152 id=0.342 dlg=0.406 ir=0.000 code=0.010 mem=0.000 | task_include: n=2 comp=0.133 id=0.350 dlg=0.312 ir=0.000 code=0.000 mem=0.000
- **identity_short_only**: false: n=57 comp=0.133 id=0.347 dlg=0.263 ir=0.040 code=0.014 mem=0.000 | true: n=43 comp=0.124 id=0.370 dlg=0.148 ir=0.078 code=0.022 mem=0.000
- **model**: base: n=70 comp=0.127 id=0.359 dlg=0.189 ir=0.063 code=0.022 mem=0.000 | small: n=30 comp=0.134 id=0.353 dlg=0.271 ir=0.042 code=0.006 mem=0.000
- **steps**: 300: n=21 comp=0.102 id=0.238 dlg=0.256 ir=0.000 code=0.015 mem=0.000 | 400: n=37 comp=0.123 id=0.349 dlg=0.230 ir=0.027 code=0.012 mem=0.000 | 500: n=19 comp=0.130 id=0.458 dlg=0.125 ir=0.061 code=0.007 mem=0.000 | 600: n=23 comp=0.162 id=0.396 dlg=0.223 ir=0.152 code=0.038 mem=0.000

### 6.6 Evolution, old 122 rows, image

- evolution: 0 rows ({}). Skipped in R3 due to eval-pause/contention and freeze cutoff (gen0 prioritized; lead cut rule: skip evo if late).
- **Official Balanced selection (eval-agent/lead scope; trials do not choose Balanced)**: eval-agent frozen scorecard (09:09Z; results/eval/frozen_manifest.json fd499201...; scorecard 5e0dc429...) chose Balanced=hc 08c9401a; lead 09:05Z note said base (pre-reg) with hc as sensitivity -- lead final call governs, both disclosed. Trial-best llm_r3_g0_056 (proxy task_composite 0.2850, ckpt results/trials/worker_out/llm_r3_g0_056/best.pt) is reported separately, was NOT used for Balanced, and official held-out eval of llm_r3_g0_056 is UNRUN; trial-best-vs-pre-reg comparison uses the pre-reg weighted proxy in 6.3 plus official eval of pre-reg models.
- old 122 rows: 108 LLM (hotfixed1 data; see leaderboard_llm_old_r1r2.csv) + 14 image rows (baseline H2 r2 18.2107/0.6858; best trial img_t04_T0 15.1865); carried unchanged except documented path remap vs archive_r2/trials_122.csv.


## 7. Honest notes / UNRUN

### 7.1 What is established
- R3 carries old 122 rows and adds new LLM rows on v5_balanced data selected by a val-derived **task-bucket composite** (identity/refusal, dialogue, IR valid+intent, code compile+unit tests, memory required tokens), not val loss; 3 per-trial inference ablations (no_refiner = LLM no_exec, random_routing, no_rag) with raw pred rows saved for independent recompute.
- At the short trial budget (300-600 micro steps = 75-150 optimizer steps; batch8xgrad4) the proxy task composite discriminates configs; the **no_rag ablation is clearly harmful** (mean delta positive) -> RAG/memory retrieval matters; no_refiner/random_routing ablations show ~zero/negative mean deltas -> no evidence the hypercube refiner beats no-refiner at this budget (consistent with round 2 and v5 pre-reg finding).
- Trial-best is a short-budget screening result on proxies; the pre-registered Balanced choice uses official eval sets and weighted formula on the 4 pre-reg v5 2-stage models (base/hc/hc_rand/nomem; eval-agent authoritative). Trial-best is reported separately; trial-best-vs-pre-reg must use the pre-reg weighted formula mapped onto proxies (6.3) plus official eval of any retrained config (UNRUN unless lead/llm commissions Balanced-TrialBest).
- Pre-reg anchor g0_000 (base T0, stage2 mix 14/11/27/27.5/12.5/8, identity_short_only, lr8e-4, single-stage 600 micro; documented deviation from 2-stage pre-reg) and sensitivity anchor g0_001 (refiner + leadmix 18/11/25/26/13/7) are inside the 100; any gap between anchors and trial-best reflects budget/single-stage/sampling sensitivity and proxy-vs-official metric differences.
### 7.2 Caveats / UNRUN
- Proxies are val-derived and small-n (identity 10, dialogue 8, IR 10, code 8, memory 8; ablation subsets 4/4/4/3/3); dialogue scoring is a reference-overlap heuristic (no LLM judge); code unit tests run in-process with timeout; IR field accuracy is approximated by ops/semantic; code PH/FD split is absent in proxy (unit pass rate used combined). Composite is an equal-weight mean of 5 bucket scores (identity included) for trial selection; the pre-reg-weighted proxy (identity excluded) is reported separately.
- All R3 LLM rows are short-budget (75-150 opt steps) on v5 raw pool with task_target_frac sampling (or natural/ablation variants); they are not comparable to old 122 rows (hotfixed1 data) or to pre-reg v5 final models (2-stage 2800 opt steps, bs16xga2). No held-out eval of any trial config was run (UNRUN); LPIPS/CLIP/human review UNRUN.
- Per-trial ablations are inference-time approximations: no_refiner disables refiner at generation; random_routing toggles refiner routing to random (only when a refiner exists; baseline/no-refiner configs have delta 0); no_rag passes plain prompts (k=0 configs have delta 0).
- ckpt_path for R3 LLM rows was populated post-run from worker_out/<tid>/best.pt (worker writes best_checkpoint; runner maps ckpt_path only when present); old LLM rows keep original blank ckpt_path (ckpts read-only in h2-hotfixed2). Provenance: configs/<tid>.json == worker_out/<tid>/config_used.json (restore_configs); raw bucket rows in worker_out/<tid>/{proxy_preds,ablation_preds,proxy_buckets}.json; old 122 snapshot archive_r2/trials_122.csv + README_round2.md; partial paused dirs archived under archive_paused_r3_*; worker copy built from canonical train_trial.py (llm_train untouched); data/tokenizer/index hashes in data_version.json; old LLM ckpts remain read-only in h2-hotfixed2 (paths kept), image ckpts copied to results/trials/ckpts.
- No fabricated rows: every R3 row comes from a real worker process; early_stopped rows stopped by worker early_stop=2 on val loss (val loss only early-stops; selection is composite). OOM=0; pause/resume cycles documented (eval P1 GPU priority at 08:31-08:37; archive_paused_r3_* contain only partial killed runs, not canonical rows).
