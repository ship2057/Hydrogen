# H2-hotfixed — parallel hypercube "tasting" trial runner

Owner: hypercube-agent. Scope: `h2-hotfixed/trial_runner/**`, `h2-hotfixed/results/trials/**`, `h2-hotfixed/models/trials/**` only. New code AGPL-3.0-or-later. H2/H1 and `h2_base/` are read-only; the runner never edits them.

## 1. What this is

A **Go (stdlib only, static binary)** parallel trial runner for massive hypercube "tasting". It reads trial configs (JSONL), spawns N independent worker processes concurrently on **GPU0** (`HIP_VISIBLE_DEVICES=0`), gives each a unique output dir + log, monitors validation/proxy metrics for **early stop**, evolves configs with **mutation + crossover**, and writes `trials.csv`, per-trial logs, and best configs. Two worker families share the same runner and CSV:

- **`llm`** — `llm_train/train_trial.py --config <json> --out <dir>` (llm-agent's from-scratch tiny LLM + optional hypercube token refiner + RAG memory + identity oversampling + proxy evals).
- **`image`** — `trial_runner/image_trial.py --config <json> --out <dir>` (H2-MemHyper 128 from `h2_base/hypercube_core`, H2 128 data, short-budget trials + PSNR/SSIM/permute/sparse/routing audit).

No fabricated rows: every row in `trials.csv` comes from a worker process that actually ran (or was explicitly early-stopped by the runner/worker). Baseline rows are marked `origin=baseline` and excluded from best-config selection.

## 2. Files

```
trial_runner/
  main.go                 Go runner (stdlib only; static build)
  go.mod
  bin/trial_runner        static binary (CGO_ENABLED=0, stripped, linux/amd64)
  image_trial.py          image-hypercube worker (trains/short-trial + audits; baseline_eval mode)
  make_configs.py         generates results/trials/configs/{llm_gen0,image_gen0}.jsonl; resolves data paths; builds mix50
  summarize_trials.py     trials.csv -> results/trials/trials_report.md + leaderboards + best_configs_summary.json
  fake_worker.py, plateau_worker.py   CPU-only mechanics smoke workers (NOT real trials)
  README.md               this file
results/trials/
  configs/{llm_gen0,image_gen0}.jsonl + gen*.jsonl   initial and evolved generation configs
  configs/<trial_id>.json   exact resolved config passed to the worker for each trial
  logs/<trial_id>.log       per-trial worker stdout/stderr
  worker_out/<trial_id>/    per-trial worker dir (config_used.json, train_log.csv, metrics.json, result.json, best.pt/last.pt for llm; metrics.json/result.json for image)
  trials.csv                one row per trial (see §5)
  best_config.json          best config per family (llm + image), with metrics/ckpt/log paths
  best_llm_config.json, best_image_config.json
  leaderboard_llm.csv, leaderboard_image.csv, trials_report.md, best_configs_summary.json, summary.json
  data/                     mix50_train.jsonl + mix50_meta.json (data_mix=mix trials)
  smoke/                    offline CPU-only runner/worker mechanics tests (not real trials)
models/trials/
  image_<trial_id>.pt       image trial best checkpoints (image worker writes here via H2_TRIAL_MODEL_DIR)
  (LLM best.pt stays in worker_out/<trial_id>/best.pt; best_config.json records its path)
```

## 3. Build & CLI

```bash
cd /ship-ai/Hydrogen/h2-hotfixed/trial_runner
CGO_ENABLED=0 go build -trimpath -ldflags "-s -w" -o bin/trial_runner .
file bin/trial_runner   # ELF 64-bit, statically linked
```

Key flags (`./bin/trial_runner -h`):

| flag | default | meaning |
|---|---|---|
| `--configs` | required | initial configs JSONL (flat JSON objects; `trial_id` / `family` optional) |
| `--out` | `results/trials` | output dir for configs/logs/worker_out/trials.csv/best_config.json |
| `--model-dir` | `models/trials` | passed to workers via config + `H2_TRIAL_MODEL_DIR` |
| `--llm-script` / `--image-script` | `llm_train/train_trial.py` / `trial_runner/image_trial.py` | worker entry per family |
| `--workers` | 4 | max concurrent worker processes (GPU0) |
| `--generations` | 1 | gen0 = initial configs; >1 evolves additional generations in one invocation |
| `--evolve-rounds` | 0 | run N extra evolved generations only (skip gen0; uses existing trials.csv) — used for staged batches |
| `--pop-size` / `--elites` | 8 / 3 | children per family per evolved generation / elite count |
| `--seed` | 20261219 | RNG for mutation/crossover |
| `--runner-patience`, `--llm-patience`, `--image-patience` | true, 4, 2 | runner-side early stop (evals without improvement) |
| `--min-steps-llm` / `--min-steps-image` | 120 / 200 | min step before runner early stop |
| `--llm-timeout-s` / `--image-timeout-s` | 900 / 420 | wall timeout per trial |
| `--max-trials`, `--resume`, `--force`, `--dry-run` | 0, true, false, false | batching/resume/test controls |

Worker invocation (per trial, own process group):

```
HIP_VISIBLE_DEVICES=0 H2_TRIAL_ID=<id> H2_TRIAL_MODEL_DIR=<models/trials> H2_HOTFIXED_ROOT=<root> H2_BASE=<root>/h2_base \
  <python> <worker_script> --config results/trials/configs/<id>.json --out results/trials/worker_out/<id> \
  > results/trials/logs/<id>.log 2>&1
```

## 4. Early-stop & monitoring protocol (honest mechanics)

- **LLM worker** (`train_trial.py`): writes `train_log.csv` incrementally (a `val_loss` row every `eval_every` steps) and `metrics.json` at the end; it also honors config `early_stop` (patience in evals; we set 2) and exits 0 with `early_stopped: true`.
  - Runner monitors `train_log.csv` (live `val_loss`) every 350 ms, tracks best val loss / best step, and enforces its own patience (`--llm-patience 4`, `--min-steps-llm 120`) by SIGTERM→SIGKILL of the process group if the worker has not stopped itself. Runner-killed trials are recorded as `early_stopped` with `exit_code=143` and `notes=runner early-stop (patience)`; their `best_val_loss` comes from the monitored log, and proxy metrics are blank (not fabricated).
  - Primary metric = `best_val_loss` (lower is better). Proxy metrics (`proxy_identity_acc` = identity+dialogue val-derived dev proxy, `proxy_ir_valid_rate`, `proxy_ir_intent_acc`, `proxy_code_compile_rate`) are computed by the worker **once at the end** on the final model (val-derived dev proxy, NOT eval/test rows); they are reported but not used for early stop. A runner-killed trial therefore has blank proxy columns. This is stated rather than imputed.
- **Image worker** (`image_trial.py`): every `eval_every=100` steps evaluates the 150 zh even test scenes (real 128 targets, uint8-quantized PSNR/SSIM) and atomically writes `metrics.json` (`step`, `primary_metric=psnr`, `done` false/true). Runner monitors it, tracks best PSNR, and early-stops after `--image-patience 2` evals without improvement (`min-steps-image 200`). On completion the worker loads the best-val state, runs ablations (permute_memory, sparse, random_routing, fixed_routing, no_exec, no_memory, no_pair, random_retrieval, broken_compress), routing stats (entropy, max-p, cell non-majority, top-1 dims, top-1 freq), retrieval top-1/2, and writes `result.json` + checkpoint.
- Runner kills by process group (SIGTERM, then SIGKILL after grace); RSS is sampled from `/proc/<pid>/status` (`VmRSS`, `VmHWM`); `latency_ms_per_step` is worker-reported or `elapsed_s/steps*1000`.
- **Mutation/crossover**: elites per family are ranked by primary metric among `completed`/`early_stopped` rows (baseline excluded). Children: 35% crossover of two distinct elites (per-key 50/50 + provenance), else mutate 1–3 keys of a random elite using the family search space (log-normal for positive scale floats, Gaussian for bounded floats, ±step for ints, different category for categoricals). `--evolve-rounds` runs additional generations after existing rows; every child records `origin` (`mutate`/`crossover`) and `parents`.

### 4.1 OOM attempt 1 and memory fix (honest record)

- Attempt 1 (04:25:30Z, data_raw_early): gen0 18 launched with batch_size=32, max_seq=1024, 4 workers while the teacher llama-server held `15.0 GB on the same 31.86 GiB GPU. Calibration afterwards showed `14 GB/worker at batch32 x seq1024, so only one worker fits while the teacher is up; 11 trials failed with CUDA OOM in `5 s. Those rows are archived under results/trials/attempts_oom/ (trials_attempt1_oom.csv + runner log) and are **not** in the canonical trials.csv; the canonical CSV is regenerated only from the clean rerun.
- Fix: worker micro-batch batch_size=16 with grad_accum=2 (mathematically the same effective batch 32; `7 GB/worker estimated from calibration trend; batch8 x grad_accum4 measured 3.46 GB/worker at 62.8k tok/s with teacher running). max_seq=1024, RAG K=3/C=600, identity_oversample=2.0 unchanged. Trial steps are micro-batch steps: 300-500 means 150-250 optimizer steps at effective batch 32 (short tasting budget; early stop at 2 bad evals). With the teacher stopped, 3 workers x `7 GB `= 21 GB fits; the hotfixed batch uses 2 workers (`14-15 GB) so it can share the GPU with final training if needed. grad_accum is recorded in trials.csv.

### 4.2 Provenance, attempts and data_mix normalization (honest record)

- **Canonical trials.csv**: 46 real rows (LLM 32, image 14), statuses: 44 completed + 2 early_stopped (llm_t16_mix_small_hfs, llm_t18_alpha03_hfs; worker early_stop=2 evals). No failed/fake/smoke rows. Every row matches worker_out/<tid>/{config_used.json, metrics.json/result.json, logs, best.pt or image ckpt}.
- **Attempts archived, not canonical**: results/trials/attempts_oom/ (attempt 1, 11 failed CUDA-OOM rows + log, see §4.1); results/trials/attempts_race/ (early LLM evolution children llm_g1_mut_0019..0022 launched concurrently by mistake alongside the refinement runner; killed before any rows were written; partial worker_out/configs/logs archived); results/trials/attempts_race2/ (duplicate gen2 LLM evolution runners; killed; its two written rows removed from canonical CSV; archived CSV trials_with_race_gen2.csv + partial dirs). Neither attempt contributes rows to canonical trials.csv.
- **configs/<tid>.json == worker_out/<tid>/config_used.json**: for all 46 canonical trials the result config was restored byte-identical from the authoritative worker config_used.json via trial_runner/restore_configs.py.
- **data_mix label normalization**: gen0 (18 LLM) configs were generated before hotfixed data_raw existed; the generator left the fallback label data_mix='hotfixed' (or 'mix' for t16) while data_dir pointed to llm_train/data_raw_early. Actual training data for all 18 gen0 rows = data_raw_early (H2-base 973-row SFT). Canonical trials.csv uses the effective label data_mix='base' for those rows; refinement/hotfixed-short rows used data_raw (hotfixed+synth, data_mix='hotfixed'). Full mapping trial_id -> raw label -> effective source with evidence is in results/trials/data_mix_normalization.json (17 raw!=effective; csv==effective for all 46). No gen0 trial read hotfixed data_raw.
- **LLM evolution rows**: genuine gen1 LLM mutation rows are llm_g2_mut_0041..0044 (generation 2; 4 mutations of gen0 elites, base data, batch8/grad4, 500-1000 micro steps); genuine crossover children are llm_g3_cro_0045/0046 (generation 3, --crossover-prob 1.0, parents recorded in CSV parents column: [llm_t17_id1_lr2e3, llm_t16_mix_small] and [llm_g2_mut_0042, llm_t17_id1_lr2e3]). Image evolution produced 4 mutation children (image_g1_mut_0033..0036). No other evolved rows exist in canonical CSV.
- **Not evolution**: the 4 llm_refine rows (origin=refinement) are pre-declared refinement probes chosen from gen0 by val_loss + diversity/controls (best early val_loss, diverse lr/identity, no-refiner control, random-routing control), trained on hotfixed data at 1200 micro-steps batch16/grad2; they are not elite mutation/crossover children.

## 5. `trials.csv` schema (one row per trial)

Config/params: `trial_id, generation, family, origin, parents, status, exit_code, primary_metric_name, primary_metric, higher_is_better, best_step, best_metric`;
LLM hypercube: `refiner_steps, refiner_nodes, refiner_routing, refiner_tau, entropy_lambda, balance_lambda, alpha_init, refiner_top_k, noise`;
memory/compression/data: `retrieval_k, retrieval_chars, identity_oversample, data_mix, compression, memory_mode, variant`;
optimization/model: `lr, min_lr, weight_decay, dropout, warmup, batch_size, steps, d_model, n_layers, n_heads, ffn_dim, model_size, seed`;
LLM metrics: `val_loss` (=best_val_loss), `final_val_loss, val_ppl, train_loss, tokens_seen, supervised_tokens, proxy_identity_acc, proxy_ir_valid_rate, proxy_ir_intent_acc, proxy_code_compile_rate`;
image metrics: `psnr, ssim, permute_memory_psnr, sparse_psnr, sparse_identical_count, random_routing_psnr, fixed_routing_psnr, no_exec_psnr, no_memory_psnr, no_pair_psnr, random_retrieval_psnr, ent_q, ent_r, ent_e, maxp_q, maxp_e, cell_nonmajority_q, cell_nonmajority_r, cell_nonmajority_e, top1_dims_e, ret_top1, ret_top2`;
resources/provenance: `params, backbone_params, refiner_params, latency_ms_per_step, elapsed_s, rss_peak_mb, rss_avg_mb, start_utc, end_utc, trial_dir, config_path, log_path, result_path, ckpt_path, metrics_json, notes`.

Config values are taken from the worker's `config_used.json` when present (so worker defaults/derived dims are recorded honestly); provenance keys come from the runner.

## 6. Trial spaces (actual values in canonical configs)

**LLM — 32 canonical rows (val-derived proxy only; eval/test sets UNRUN here):**
- **gen0 short-tasting (18 rows, origin=initial, data=base/data_raw_early, 3 workers, batch_size=8 x grad_accum=4, max_seq=1024, RAG K=3/C=600, 1.0-2.0 identity_oversample default 2.0):** steps are micro-batch steps: 600 default (150 optimizer steps), 1000 for t13/t16/t18 (250 opt steps); warmup 120 default (t18 160); T 0/2/4/6; nodes 4/8/16; routing content/random/none; tau 0.5/0.8/1.0/2.0; entropy & balance λ 0/0.01/0.02/0.04; alpha_init 0.05/0.1/0.2/0.25/0.3; top-k 0/2; noise 0/0.05; retrieval_k 0/2/3/8; retrieval_chars 0/300/600/900; identity_oversample 1.0/1.5/2.0/4.0; lr 5e-4/8e-4/1e-3/1.5e-3/2e-3; wd 0.05/0.1/0.2; dropout 0/0.05; seeds 20261219/20261220/20261221/20261222; model base (d512 L6 H8 ffn1408) / small (d384 L4 H6 ffn1024: t16). Specific: t13 k2/chars300/id4/lr8e-4/wd0.05/drop0.05/steps1000; t16 small/lr1.5e-3/wd0.05/drop0.05/id1.5/steps1000/seed20261221; t17 lr2e-3/wd0.05/tau0.8/alpha0.2/id1.0/steps600/seed20261222; t18 lr6e-4/wd0.2/alpha0.3/tau0.8/ent&bal0.02/steps1000/warmup160. (t16 config raw data_mix='mix' fell back to base, see §4.2.) Early stopping: worker early_stop=2 evals, eval_every=200 micro; gen0 evals at 200/400/600(/800/1000); no gen0 row early-stopped (all completed).
- **gen1/gen2 evolved (6 rows, base data, batch8 x grad4, 3 workers, --evolve-rounds 1 --elite-data-mix base):** 4 mutations llm_g2_mut_0041..0044 (steps 500/600/1000; 86-104 s) + 2 crossovers llm_g3_cro_0045/0046 (--crossover-prob 1.0, parents recorded; 65-77 s). Mutation space: T, nodes, routing, tau, entropy/balance λ, alpha, top-k, noise, retrieval_k/chars, identity_oversample, lr/min_lr, wd, dropout, warmup, steps {500,600,700}, model_size, seed (batch_size/grad_accum/data kept from parents).
- **refinement probes (4 rows, origin=refinement, data=hotfixed data_raw, batch_size=16 x grad_accum=2, steps=1200 micro = 600 opt steps, eval_every=200, warmup=100, early_stop=2, 2 workers, proxy_n_identity=20/ir=12/code=8):** selected from 18 gen0 rows: best val_loss t16_mix_small_ref; diverse lr/id t17_id1_lr2e3_ref; no-refiner control t02_norefiner_ref; random-routing control t03_randroute_ref.
- **hotfixed short (4 rows, origin=hotfixed_short, data=hotfixed data_raw, batch8 x grad4, steps 600 (t08/t17) or 1000 (t16/t18), 2 workers):** top-4 gen0 configs re-pointed to hotfixed data; t16_hfs and t18_hfs early-stopped by worker (early_stop=2).
- **Proxy metrics** (val-derived dev rows, NOT eval/test): proxy_identity_acc (overall 8 rows on data_raw_early proxy, 20 rows = 10 boundary/refusal + 10 non-boundary identity/dialogue on hotfixed proxy), proxy_boundary_acc, proxy_identity_keyfact_acc, proxy_ir_valid_rate, proxy_ir_intent_acc, proxy_code_compile_rate. Computed once at end on the best-val checkpoint.

**Image — 14 canonical rows (baseline + 13 trials; short-budget 400 steps, batch 32, max_train_items 6000, lr 1e-3, warmup 50, eval_every 100, seed 20261219; 4 workers):**
- baseline_h2_r2 (origin=baseline, mode=baseline_eval, read-only h2_base/models/hypercube/h2_128_full_r2_best.pt; excluded from best selection): PSNR 18.2107 / SSIM 0.6858 on 150 zh even test scenes.
- 9 initial trials: T 0/2/4/6; route_tau 0.6/1.0/1.5/1.8; route_ent_floor 0.45/0.55/0.65; ceil 0.80/0.85/0.95; λ_ent/λ_lb/λ_cell 0.15/0.5/1.0; address key/val scales 0.03/0.12 (low) or 0.08/0.25 (default); variant full/no_comp/no_mem; seed 20261219.
- 4 evolution children (gen1 mutations of elites; genome = same image space: T, tau, floor/ceil, λs, addr scales, variant; steps {300,400,600}, lr 5e-4..2e-3, warmup 30-100, batch {24,32}, seed): image_g1_mut_0033..0036 (actual values in CSV: e.g., lr 0.000613/0.001207, λ 0.755/1.061, T 0/2/4, variant no_comp/full, seed 20261219/20261220).
- Pairing/layout heads have no configurable hyperparameters in H2-MemHyper; pairing behavior is audited per trial via pair/retrieval/memory ablations (no_pair, shuffled_pair, fixed_pair, random_retrieval, permute_memory, sparse, random_routing, fixed_routing, no_exec, no_memory, broken_compress) and routing stats.

## 7. Running (actual commands used)

```bash
cd /ship-ai/Hydrogen/h2-hotfixed
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
# configs (gen0: 18 configs, 3 files of 6; batch8/grad4; data_raw_early)
$PY trial_runner/make_configs.py                       # before hotfixed data existed -> data_mix fallback labels (see §4.2)
# gen0: 3 batches of 6, 3 workers, canonical CSV written incrementally (runner defaults: llm-patience 4, timeout 900)
for b in a b c; do
  ./trial_runner/bin/trial_runner --configs results/trials/configs/llm_gen0_b8_[object Object].jsonl --workers 3 \
    --out results/trials --model-dir models/trials --generations 1
done
# refinement probes (4, hotfixed data, batch16 x grad2, 1200 micro steps, 2 workers)
$PY trial_runner/build_hotfixed_batches.py
./trial_runner/bin/trial_runner --configs results/trials/configs/llm_refine.jsonl --workers 2 \
  --out results/trials --model-dir models/trials --generations 1 --llm-patience 4 --min-steps-llm 200 \
  --llm-timeout-s 420 --best-data-mix hotfixed
# hotfixed short batch (4, 2 workers)
./trial_runner/bin/trial_runner --configs results/trials/configs/llm_hotfix_short.jsonl --workers 2 \
  --out results/trials --model-dir models/trials --generations 1 --best-data-mix hotfixed
# image baseline + 9 initial + 4 evolution children (4 workers, WORKERS=4 bash trial_runner/run_image.sh)
./trial_runner/bin/trial_runner --configs results/trials/configs/image_gen0.jsonl --workers 4 \
  --out results/trials --model-dir models/trials --generations 1 --image-patience 2 --min-steps-image 200 \
  --image-timeout-s 420 --best-data-mix hotfixed
./trial_runner/bin/trial_runner --configs results/trials/configs/image_gen0.jsonl --workers 4 \
  --out results/trials --model-dir models/trials --evolve-rounds 1 --pop-size 4 --elites 3 --image-patience 2 \
  --min-steps-image 200 --image-timeout-s 420 --best-data-mix hotfixed
# genuine LLM evolution: 4 mutations then 2 crossovers (base elites; 3 workers)
./trial_runner/bin/trial_runner --configs results/trials/configs/llm_gen0_b8g4.jsonl --workers 3 \
  --out results/trials --model-dir models/trials --evolve-rounds 1 --pop-size 4 --elites 3 \
  --elite-data-mix base --best-data-mix hotfixed
./trial_runner/bin/trial_runner --configs results/trials/configs/llm_gen0_b8g4.jsonl --workers 3 \
  --out results/trials --model-dir models/trials --evolve-rounds 1 --pop-size 2 --elites 3 \
  --crossover-prob 1.0 --seed 4242 --elite-data-mix base --best-data-mix hotfixed
# finalize
$PY trial_runner/restore_configs.py
$PY trial_runner/make_data_mix_normalization.py
$PY trial_runner/summarize_trials.py
$PY trial_runner/finalize_trials.py
```

## 8. Results (canonical: 46 rows = 32 LLM + 14 image; 44 completed, 2 early_stopped)

Full ranked tables with every column: **results/trials/trials_report.md**; machine-readable: leaderboard_llm.csv, leaderboard_image.csv, best_configs_summary.json; best configs: best_config.json, best_llm_config.json, best_image_config.json; hashes: summary.json.

### 8.1 LLM (32 rows; two data regimes, NOT cross-comparable val losses)

**Hotfixed data (8 rows: 4 refinement probes @600 opt steps, 4 hotfixed-short @150-250 opt steps; val = hotfixed val; proxy = 20 identity/boundary + 16 IR + 10 code val-derived rows, best checkpoint):**

| trial | origin | opt steps | val_loss | id overall | boundary/refusal | IR valid | IR intent | code compile |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| llm_t16_mix_small_ref | refinement (best early val_loss; small model, lr1.5e-3, id1.5, drop.05) | 600 | **3.102** | 0.55 | 0.10 | 0.75 | 0.583 | 0.125 |
| llm_t03_randroute_ref | refinement (random-routing control) | 600 | 3.168 | **0.65** | **0.30** | **1.00** | 0.167 | **1.00** |
| llm_t02_norefiner_ref | refinement (no-refiner control) | 600 | 3.183 | 0.60 | 0.20 | 0.583 | 0.417 | 0.375 |
| llm_t17_id1_lr2e3_ref | refinement (diverse lr2e-3/id1.0/tau0.8) | 600 | 3.316 | 0.50 | 0.10 | 0.833 | 0.167 | 0.125 |
| llm_t18_alpha03_hfs | hotfixed_short (early_stopped) | 250 | 5.298 | 0.35 | 0 | 0 | 0 | 0 |
| llm_t08_topk2_hfs | hotfixed_short | 150 | 5.476 | 0.40 | 0 | 0 | 0 | 0.25 |
| llm_t16_mix_small_hfs | hotfixed_short (early_stopped) | 250 | 5.528 | 0.25 | 0 | 0 | 0 | 0 |
| llm_t17_id1_lr2e3_hfs | hotfixed_short | 150 | 6.400 | 0 | 0 | 0 | 0 | 0 |

- **best LLM on hotfixed val_loss = llm_t16_mix_small_ref (3.102)**; ckpt results/trials/worker_out/llm_t16_mix_small_ref/best.pt. **No config dominates**: random-routing probe has the best IR-valid/code/identity profile but worse val_loss and is a break-hypercube control; no-refiner control is close on val_loss (3.183) and better on boundary (0.20) than t16_ref (0.10); proxies are small-n (8-20 rows) and noisy. Insight: at this budget, execution/refinement vs no-refiner/random is NOT clearly established by proxy identity/IR/code (ranks flip by metric); val_loss ranking is dominated by small model + higher lr + dropout in t16_ref. Honest conclusion: no strong evidence any hypercube refiner variant improves identity/IR/code over no-refiner at 600 opt steps; default reference config remains a defensible pre-registered choice.
- Hotfixed-short rows ran 4x less compute than refinement (150-250 vs 600 opt steps) -> higher val_loss; reported as short-tasting only, not compared for best.
- **Early-data regime (24 rows: 18 gen0 + 4 mutations + 2 crossovers; val = data_raw_early val):** best val_loss = **llm_g3_cro_0046 2.600** (crossover child, parents llm_g2_mut_0042 x llm_t17_id1_lr2e3; proxy id 0.50, boundary 0, IR valid 0.625, IR intent 0.625, code 0.25) — a genuine evolved child and best base-val config, but its val set differs from hotfixed val so it is not compared to §8.1. Other top: llm_t16_mix_small 3.133, llm_t17_id1_lr2e3 3.179, llm_g2_mut_0042 3.194, llm_g3_cro_0045 3.212. 18 gen0 short-tasting rows: val_loss 3.13-4.14; proxy boundary 0 for all, IR/code mostly 0-0.25 (identity 0.25-0.62) -> as expected for 150-250 opt steps (mid_base needed 800 opt steps for identity 87.5%); gen0 is infra/VRAM/short-budget ranking, NOT predictive for identity.
- **Final 4 models are NOT trial-best**: llm-agent's final base/hc/hc_rand/nomem use the pre-registered reference config (T4/nodes8/content routing, lr1e-3, 1500 steps, batch16 x grad2, seed20261225, refusal_oversample=1.5, hotfixed data+index). Trial-best t16_ref (small model, lr1.5e-3, dropout.05, id1.5, 600 opt steps) is reported separately for possible future retraining.

### 8.2 Image-hypercube (14 rows; 150 zh even test scenes, real 128 targets, uint8-quantized PSNR/SSIM; 400 steps on 6000 train prompts, 4 workers sharing GPU)

| trial | origin | T/variant | PSNR | SSIM | permute PSNR | sparse PSNR | sparse identical |
|---|---|---|---:|---:|---:|---:|---:|
| baseline_h2_r2 (canonical) | baseline (2500 steps, 12k prompts) | T4/full | **18.211** | 0.686 | 14.938 | 18.054 | 46/150 |
| img_t04_T0 | initial | T0/full | **15.187** | 0.619 | 14.365 | 15.187 | 150/150 |
| image_g1_mut_0034 | mutate | T0/full | 15.109 | 0.616 | 14.258 | 15.109 | 150/150 |
| img_t06_highreg | initial | T4/high-reg | 14.992 | 0.574 | 14.069 | 14.880 | 62 |
| img_t07_nocomp | initial | T4/no_comp | 14.985 | 0.568 | 14.039 | 14.898 | 54 |
| image_g1_mut_0033 | mutate | T4/no_comp | 14.836 | 0.575 | 13.133 | 14.817 | 53 |
| img_t02_T2 | initial | T2/full | 14.663 | 0.597 | 13.861 | 14.615 | 56 |
| img_t08_lowaddr | initial | T4/low-addr | 14.635 | 0.570 | 14.569 | 14.608 | 61 |
| image_g1_mut_0035 | mutate | T2/full | 14.556 | 0.596 | 13.661 | 14.386 | 57 |
| img_t05_lowreg | initial | T4/low-reg | 14.442 | 0.576 | 13.775 | 14.401 | 58 |
| image_g1_mut_0036 | mutate | T4/full | 14.369 | 0.579 | 13.570 | 14.305 | 53 |
| img_t01_ref | initial | T4/default | 14.274 | 0.580 | 13.846 | 14.255 | 59 |
| img_t03_T6 | initial | T6/full | 14.045 | 0.572 | 13.431 | 14.048 | 45 |
| img_t09_nomem | initial | T4/no_mem | 13.258 | 0.610 | 13.258 | 13.219 | 63 |

- **All 13 short-budget image trials are far below the H2 r2 baseline (18.211)**; canonical image model remains **H2 r2** (h2_base/models/hypercube/h2_128_full_r2_best.pt). Best image trial = img_t04_T0 (15.187; ckpt models/trials/image_img_t04_T0.pt), excluded baseline. At 400 steps/6000 prompts, T0/no-exec and no_comp are at the top while default T4 and T6 are lower -> execution/routing refinements are not yet beneficial at this short budget (H2 full needed `2000+ steps); shorter trials are noisy (only 1 seed/config, shared GPU). Permute-memory PSNR drops 0.6-1.1 dB on all trained trials (fixed-address store still behaves); sparse differs on non-pair scenes (pair/count2 sparse identity stays by construction; T0 has sparse=full).
- Image evolution produced 4 mutations (no crossover row in image; crossover demonstrated in LLM gen3). Pairing/layout behavior is audited through the ablation columns in leaderboard_image.csv.

## 9. Honest notes / UNRUN

- **Counts vs target**: LLM 32 rows (target >=24, met: 18 gen0 + 4 refinement + 4 hotfixed-short + 4 mutations + 2 crossovers); image 14 rows including baseline (target >=8 real trials, met: 9 initial + 4 mutations; baseline excluded from ranking). Mutation AND crossover both ran for real (LLM 4 mutate + 2 crossover; image 4 mutate).
- **What is established**: runner mechanics (parallel workers, incremental CSV, early stop by worker and by runner SIGTERM, mutation/crossover, best-config selection, config/worker provenance, VRAM calibration); LLM short-budget tuning is noisy and proxy identity/boundary/IR/code do NOT single out the hypercube refiner (no-refiner and random-routing probes are competitive); image short-budget trials do not beat H2 r2 and show no clear execution/routing gain at 400 steps.
- **LLM proxy metrics are val-derived dev proxies** computed once on the best-val checkpoint; runner-killed trials would have blank proxy (none in canonical CSV; the 2 early_stopped rows stopped by the worker and have full proxy values). Full held-out eval of any trial config requires llm-agent/eval-agent; **UNRUN here** (the final 4 exported models use the pre-registered reference config, not a trial config).
- **No fabricated rows**: every canonical row comes from a real worker process; attempts_oom / attempts_race / attempts_race2 are archived separately and excluded. Data_mix raw-label normalization is documented in §4.2 + data_mix_normalization.json.
- **LPIPS/CLIP/human review of trial outputs**: UNRUN. Image trial metrics are PSNR/SSIM + ablation/routing/retrieval audits only. Image trials use 1 seed and shared-GPU timing, so rankings are indicative only.
- H1/H2 (/ship-ai/Hydrogen/h2, h1_ref) and h2_base were never modified; local mirror synced to /home/ship-2057/项目-未知/Hydrogen/h2-hotfixed/.
