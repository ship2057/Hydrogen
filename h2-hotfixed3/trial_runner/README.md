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

<!-- R3_RESULTS -->

## 7. Honest notes / UNRUN

<!-- R3_NOTES -->
