# H2-hotfixed2 — parallel hypercube "tasting" trial runner (round 2: 100+ LLM trials)

Owner: hypercube-agent. Scope: `h2-hotfixed2/trial_runner/**` + `h2-hotfixed2/results/trials/**` only. New code AGPL-3.0-or-later. H1/H2/`h2-hotfixed` are read-only; `h2_base` untouched.

## 1. What this is

Go (stdlib only, static binary) parallel trial runner + worker scripts for massive hypercube "tasting" on GPU0. Round 2 target: **100 gen0 LLM configs + a few evolution children** on the hotfixed LLM data (read-only `/ship-ai/Hydrogen/h2-hotfixed/llm_train/data_raw`), plus the **14 canonical image-hypercube rows carried over from round 1** (H2 r2 baseline + 9 initial + 4 mutations; canonical image model remains H2 r2). Round-1 canvas is archived under `results/trials/archive_round1/` and is not counted in round-2 LLM rows.

Runner: reads trial configs JSONL, spawns N independent worker processes concurrently (GPU0, `HIP_VISIBLE_DEVICES=0`), unique out dir/log per trial, incremental canonical `trials.csv` (one row written as each trial finishes; no fake rows), early stop on validation metric (worker `early_stop` + runner SIGTERM/SIGKILL patience), mutation/crossover evolution from elites, best-config selection, memory/provenance capture (config_used, logs, metrics, checkpoints).

## 2. Files

```
trial_runner/
  main.go, go.mod, bin/trial_runner       Go runner (static; built for root /ship-ai/Hydrogen/h2-hotfixed2)
  make_trials_r2.py                        generates results/trials/configs/llm_r2_gen0.jsonl (100 configs) + coverage JSON
  image_trial.py                           image-hypercube worker (baseline_eval + short-trial + ablations/routing audit)
  restore_configs.py                       copies worker_out/<tid>/config_used.json -> configs/<tid>.json (authoritative)
  make_data_mix_normalization.py           writes data_mix_normalization.json (raw worker config vs effective source)
  summarize_trials.py                      trials.csv -> trials_report.md, leaderboard_{llm,image}.csv, best_configs_summary.json
  finalize_trials.py                       enriches best_config*.json with ckpt paths/sha256 + summary.json hashes
  make_configs.py, build_hotfixed_batches.py, run_*.sh, fake_worker.py, plateau_worker.py   round-1 tooling kept for reference
  README.md                                this file
results/trials/
  trials.csv                               canonical rows (14 carried image + 100+ round-2 LLM)
  configs/                                 runner configs (llm_r2_g0_000..099, llm_r2_g1_*, image configs) — configs/<tid>.json == config_used
  logs/                                    per-trial worker logs + runner logs
  worker_out/<tid>/                        per-trial worker output (config_used.json, train_log.csv, metrics.json, best.pt/last.pt)
  ckpts/                                   carried image trial checkpoints (13 files image_<tid>.pt)
  archive_round1/                          round-1 (hotfixed1) canvas: old trials.csv, configs, logs, reports, attempts_oom — NOT canonical
  data/                                    (empty/aux)
  best_config.json, best_llm_config.json, best_image_config.json, best_configs_summary.json
  leaderboard_llm.csv, leaderboard_image.csv, trials_report.md, summary.json, data_mix_normalization.json
  README.md                                this file
```

Data (read-only): `/ship-ai/Hydrogen/h2-hotfixed/llm_train/data_raw` (train 6108 rows, val, proxy: 20 identity/boundary + 16 IR + 10 code; tokenizer `/ship-ai/Hydrogen/h2-hotfixed2/llm_train/tokenizer_hotfix.json`). LLM worker: `h2-hotfixed2/llm_train/train_trial.py` (identical to hotfixed1's patched version, sha256 `5ac860aa…`).

## 3. Build & CLI

```bash
cd /ship-ai/Hydrogen/h2-hotfixed2/trial_runner
CGO_ENABLED=0 go build -trimpath -ldflags "-s -w" -o bin/trial_runner .
```

Key flags: `--configs` (JSONL), `--out` (`results/trials`), `--model-dir` (pass `results/trials/models`), `--workers` 4, `--generations` / `--evolve-rounds`, `--pop-size`, `--elites`, `--crossover-prob`, `--elite-data-mix`, `--best-data-mix`, `--llm-patience`, `--min-steps-llm`, `--llm-timeout-s`, `--worker-threads`, `--resume` (default true), `--dry-run`. Worker command per trial: `HIP_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 python <worker> --config configs/<tid>.json --out worker_out/<tid> > logs/<tid>.log` (own process group; RSS sampled from /proc).

## 4. Early-stop / monitoring / provenance

- **LLM worker**: writes `train_log.csv` incrementally (val_loss every `eval_every=150` micro steps) and `metrics.json` at end; honors `early_stop=2` (2 bad evals) and exits 0 with `early_stopped: true`. Runner also monitors `train_log.csv` and enforces `--llm-patience 4` (min 150 micro steps) via process-group SIGTERM/SIGKILL; runner-killed trials would be `early_stopped` with exit 143 / blank proxy (none expected; monitor OOM/timeouts).
- **Proxy metrics** (val-derived dev rows; NOT eval/test): at end, on the best-val checkpoint, greedy generation scores `proxy_identity_acc` (overall; identity+dialogue+boundary), `proxy_boundary_acc` / `proxy_refusal_acc` (refusal keyword scoring on boundary/must_refuse rows), `proxy_identity_keyfact_acc` (non-boundary), `proxy_ir_valid_rate`, `proxy_ir_intent_acc`, `proxy_code_compile_rate`. Configs use 20 identity/boundary + 12 IR + 6 code rows (`proxy_max_new 40`).
- **Memory safety**: round 2 uses `batch_size=8 × grad_accum=4` (`3.5 GB/worker) so 4 workers (`14 GB) coexist with the teacher llama-server (`15 GB) on the 32 GB GPU: 4 workers + teacher ≈ 29 GB (free ≈ 5 GB; observed `23-29 GB). OOM = 0 in round 2. (Round-1 OOM attempt with batch32×seq1024 is archived in round 1's `attempts_oom/` and summarized there.)
- **Provenance**: canonical `configs/<tid>.json` is restored byte-identical from `worker_out/<tid>/config_used.json` via `restore_configs.py`. `trials.csv` data_mix uses the effective source (`hotfixed` for round-2 LLM, `h2_128_train` for image); mapping/evidence in `data_mix_normalization.json`. `summary.json` records sha256 of `trials.csv`, `best_config.json`, reports and leaderboards. Carried image rows point to local copies in `results/trials/ckpts/` and local worker_out/config/log copies; their metrics are unchanged from round 1 (H2 r2 baseline 18.2107/0.6858 on 150 zh even scenes; canonical image model remains H2 r2, all 13 short-budget image trials < baseline).
- **Data / worker version (round 2)**: LLM trials use the read-only baseline hotfixed data ~/ship-ai/Hydrogen/h2-hotfixed/llm_train/data_raw~ (train 6108 rows, val 154, proxy 20 identity/boundary + 16 IR + 10 code; tokenizer ~hotfixed2/llm_train/tokenizer_hotfix.json~) and canonical fixed ~hotfixed2/llm_train/train_trial.py~ (sha256 ~eea77119…~; labels line fixed after a discovered off-by-one; CPU smoke passed before launch; trial logs/worker config_used confirm this worker). Hashes and data snapshot are recorded in ~data_version.json~. NOTE: the v4 final models use a NEW larger data_raw (train 11,495, tokenizer_hotfix_v4, index h2_hotfixed2_rag_raw.h2mi) and 1600-step configs; the 100-trial tasting deliberately used the baseline data_raw per plan, so trial-best vs v4 pre-registered are on different data snapshots and are NOT directly comparable. A pre-pause wave of 5 LLM rows (older worker sha 5ac860aa, pre-regenerated configs) was archived to ~archive_paused_0550/~ and removed from canonical CSV; all canonical LLM rows are from the resumed run with the frozen baseline data/worker version.
- **Evolution**: mutation/crossover from elites; round 2 runs a small evolution batch after gen0 (mutations + crossovers with parents recorded). Round-1 real evolution (LLM 4 mutate + 2 crossover; image 4 mutate) is archived under `archive_round1/`; round-2 evolution rows are added to canonical CSV.

## 5. `trials.csv` schema

`trial_id, generation, family, origin, parents, status, exit_code, primary_metric_name, primary_metric, higher_is_better, best_step, best_metric`;
LLM: `refiner_steps, refiner_nodes, refiner_routing, refiner_tau, entropy_lambda, balance_lambda, alpha_init, refiner_top_k, noise, retrieval_k, retrieval_chars, identity_oversample, data_mix, compression, memory_mode, variant, lr, min_lr, weight_decay, dropout, warmup, batch_size, grad_accum, steps, d_model, n_layers, n_heads, ffn_dim, model_size, seed`;
metrics: `val_loss, final_val_loss, val_ppl, train_loss, tokens_seen, supervised_tokens, proxy_identity_acc, proxy_boundary_acc, proxy_refusal_acc, proxy_identity_keyfact_acc, proxy_boundary_n, proxy_ir_valid_rate, proxy_ir_intent_acc, proxy_code_compile_rate, psnr, ssim, permute_memory_psnr, sparse_psnr, sparse_identical_count, random_routing_psnr, fixed_routing_psnr, no_exec_psnr, no_memory_psnr, no_pair_psnr, random_retrieval_psnr, ent_q, ent_r, ent_e, maxp_q, maxp_e, cell_nonmajority_q, cell_nonmajority_r, cell_nonmajority_e, top1_dims_e, ret_top1, ret_top2, params, backbone_params, refiner_params`;
resources/provenance: `latency_ms_per_step, elapsed_s, rss_peak_mb, rss_avg_mb, start_utc, end_utc, trial_dir, config_path, log_path, result_path, ckpt_path, metrics_json, notes`.

## 6. Round-2 trial space (100 gen0 configs; batch8 × grad_accum4; 300-600 micro steps = 75-150 optimizer steps; max_seq 1024)

- Anchors (first 7): reference-like content T4/n8/tau1.0/ent&bal0.01/alpha0.1/k3/chars600/id2.5/refusal1.0/task-mix/lr1e-3/wd0.1/drop0/steps600/base/seed20261225; no-refiner control (routing none); random-routing control; no-memory control k0; rich-memory k8; refusal-oversample probe (refusal2.0, no task mix); no-refiner+refusal-oversample probe.
- 95 randomized configs (deterministic seed 20261219): routing content 62 / random 22 / none 16; T 0:16, 2:18, 4:48, 6:18; nodes 4:28, 8:43, 16:29; tau 0.35-2.5; entropy/balance λ {0, 0.005, 0.01, 0.02, 0.04, 0.06}; alpha 0.02-0.5; top-k {0,2,4,8}; noise {0, 0.02, 0.05, 0.08}; retrieval_k {0,2,3,4,6,8} with chars {0,300,450,600,900} (k0→chars0); identity_oversample {1.0,1.5,2.0,2.5,3.0,4.0}; refusal_oversample {1.0,1.5,2.0,3.0} (49/15/20/16); task_oversample v4-style {ir:2,memory:2,long_context:2} in 80/100 (none 20/100); lr 5e-4-2.5e-3; min_lr 5e-5-2e-4; wd {0.02..0.2}; dropout {0..0.15}; warmup 30-120; steps 300:30, 400:43, 500:9, 600:18; model base 76 / small 24; seed 20261225 for 64, varied for 36.
- Evaluation: primary = best_val_loss (lower better); proxy metrics reported; short-budget caveat: 75-150 opt steps is SHORT-TASTING (identity/IR/code proxies are weak at this budget; val_loss ranking screens optimization speed; trial-best is not a claim of final quality).
- Evolution: `8 children (mutation/crossover, `500-600 micro steps, same data) from top gen0 elites.

## 7. Running (actual round-2 commands)

```bash
cd /ship-ai/Hydrogen/h2-hotfixed2
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
$PY trial_runner/make_trials_r2.py          # 100 configs -> results/trials/configs/llm_r2_gen0.jsonl
./trial_runner/bin/trial_runner --configs results/trials/configs/llm_r2_gen0.jsonl --workers 4 \
  --out results/trials --model-dir results/trials/models --generations 1 \
  --llm-patience 4 --min-steps-llm 150 --llm-timeout-s 300 --best-data-mix hotfixed
# evolution batch (mutations + crossovers) from gen0 elites
./trial_runner/bin/trial_runner --configs results/trials/configs/llm_r2_gen0.jsonl --workers 4 \
  --out results/trials --model-dir results/trials/models --evolve-rounds 1 --pop-size 8 --elites 4 \
  --crossover-prob 0.5 --elite-data-mix hotfixed --best-data-mix hotfixed \
  --llm-patience 4 --min-steps-llm 150 --llm-timeout-s 300
$PY trial_runner/restore_configs.py
$PY trial_runner/make_data_mix_normalization.py
$PY trial_runner/summarize_trials.py
$PY trial_runner/finalize_trials.py
```

## 8. Results

### 8.1 Round-2 counts and hashes (canonical, real rows only)

- **122 rows = 108 LLM + 14 image**; statuses: 117 completed + 5 early_stopped (worker early_stop=2 evals; 0 failed, 0 OOM, 0 runner-killed).
- LLM origins: initial 100, mutate 4, crossover 4 (both parents recorded); all LLM rows data_mix=hotfixed (baseline data_raw, train 6108, sha256 `6950ed53…`). Image: baseline H2 r2 + 9 initial + 4 mutations carried from round 1 (evidence + ckpts in `results/trials/ckpts/`).
- Frozen hashes (`summary.json`): `trials.csv` sha256 `efa0c3913548c0ad508921339c4cf71af2a117b66abd994fe8087023e0414a39` (314,660 B); `best_config.json` `9f30d552…`; `data_mix_normalization.json` `ded733d9…`; `trials_report.md` `0b592ea6…`; `leaderboard_llm.csv` `8cf02480…`; `leaderboard_image.csv` `c4b044ec…`. `configs/<tid>.json` == `worker_out/<tid>/config_used.json` for 122/122 rows (restore_configs.py); data_mix raw==effective for all 122.
- Data/worker version (`data_version.json`): baseline hotfixed `h2-hotfixed/llm_train/data_raw` (train 6108 sha 6950ed53…, val 154, proxy 20/16/10), tokenizer `10487123…`, canonical fixed worker `llm_train/train_trial.py` sha `eea77119…`. NOT the v4 data_raw (train 11,480, tokenizer_hotfix_v4, index 75949175…).

### 8.2 LLM trials (primary = best_val_loss on hotfixed val; 300-600 micro steps = 75-150 optimizer steps; proxies on 20 identity/boundary + 12 IR + 6 code val-derived rows)

| rank | trial | origin | config highlights | val_loss | id | bnd/refusal | IR valid | IR intent | code |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | llm_g2_cro_0120 | crossover (g0_001 × g0_002) | T0/no-refiner effective, 600, base, seed20261225, id2.5, ref1, taskmix, lr1e-3 | **5.0703** | 0 | 0 | 0 | 0 | 0 |
| 2 | llm_g2_cro_0116 | crossover (g0_002 × g0_070) | T4/n8/content, tau1, bal0, alpha0.026, 600, base, seed20261221, lr6.1e-4 | 5.1793 | 0.50 | **1.00** | 0 | 0 | 0 |
| 3 | llm_r2_g0_002 | initial anchor (random control) | T4/n8/random, 600, base, seed20261225 | 5.1868 | 0 | 0 | 0 | 0 | 0 |
| 4 | llm_g2_mut_0119 | mutate (g0_002) | T4/n8/random tau0.92, 600, base | 5.2089 | 0.15 | 0.10 | 0 | 0 | 0 |
| 5 | llm_g2_mut_0118 | mutate (g0_002) | T4/n8/random tau0.87, 600, base | 5.2145 | 0 | 0 | 0 | 0 | 0 |
| 6 | llm_r2_g0_001 | initial anchor (no-refiner) | T0/none, 600, base, seed20261225 | 5.2204 | 0 | 0 | 0 | 0 | 0 |
| 7 | llm_r2_g0_070 | initial | T4/n8/content tau0.49, lr6.1e-4, wd.05, drop.15, id1, 400, small | 5.2296 | 0 | 0 | 0 | 0 | 0 |
| 8 | llm_g2_cro_0121 | crossover (g0_002 × g0_070) | T4/n8/content, 600, small, drop.15 | 5.2530 | 0.10 | 0.20 | 0 | 0 | 0 |
| 9 | llm_r2_g0_004 | initial anchor (k8) | T4/n8/content, k8/ch600, 600, base | 5.2639 | 0 | 0 | 0 | 0 | 0 |
| 10 | llm_r2_g0_000 | initial anchor (reference-like) | T4/n8/content, k3/ch600, id2.5, ref1, taskmix, 600, base | 5.2757 | 0 | 0 | 0 | 0 | 0 |

Anchors/controls: g0_000 content ref 5.2757; g0_001 no-refiner 5.2204; g0_002 random-routing 5.1868; g0_003 k0/no-memory 5.4254; g0_004 k8 5.2639; g0_005 content+refusal2.0+no-taskmix 5.3644 (id .40, bnd .80); g0_006 no-refiner+refusal2.0+taskmix 5.3130 (id .50, bnd **1.00**). All 8 evolution rows: cro_0120 5.0703, cro_0116 5.1793, mut_0119 5.2089, mut_0118 5.2145, cro_0121 5.2530, mut_0117 5.2782, cro_0115 5.3104, mut_0122 5.4504.

Group means (n, val_loss mean, id / bnd / IR-valid / code means):
| knob | groups |
|---|---|
| routing | content n59 5.508 / id.198 bnd.054 code.034; random n25 5.436 / .212 .088 .020; none n24 5.457 / .254 .154 .014 |
| T (refiner_steps) | 0 n25 5.441; 2 n11 5.608; 4 n58 5.468; 6 n14 5.499 |
| nodes | 4 n22 5.538; 8 n57 **5.429**; 16 n29 5.536 |
| top-k | 0 n63 5.449; 2 n17 5.537; 4 n15 5.538; 8 n13 5.487 |
| retrieval_k | 0 n19 5.592; 2 n10 5.470; 3 n35 **5.412**; 4 n21 5.501; 6 n10 5.464; 8 n13 5.483 |
| identity_oversample | 1.0 n13 5.545 (id.031); 1.5 n16 5.563; 2.0 n13 5.455; 2.5 n39 **5.379** (id.223); 3.0 n13 5.457 (id.373); 4.0 n14 5.649 |
| refusal_oversample | 1.0 n57 5.461 (id.176 bnd.047); 1.5 n15 5.521; 2.0 n20 5.501 (id.247 bnd.090); 3.0 n16 5.483 (id.328 bnd.244) |
| task_oversample mix | Y n88 5.474; N n20 5.504 |
| model | base n86 5.484; small n22 5.463 |
| steps | 300 n28 5.556; 400 n35 5.502; 500 n14 5.529; 600 n31 **5.364** |

**Honest reading:** At 75-150 optimizer steps this is short-budget screening. Proxies for IR/code are uniformly `0 at this budget (n=12/6 rows; far below the `800 opt steps mid_base needed); identity/boundary/refusal proxies are low but non-zero and are mainly lifted by refusal_oversample >= 2 (refusal 3.0 group id .328/bnd .244; anchors g0_005/g0_006) and higher identity_oversample (3.0 id .373; 2.5 best val). Val_loss group means slightly favour random-routing and no-refiner over content routing, nodes 8, k=3, 600 steps, identity 2.5; **no evidence the hypercube refiner beats no-refiner/random routing at this budget** (consistent with round 1 and with v4's final finding; trial-best llm_g2_cro_0120 is effectively a no-refiner T0 config that won via crossover of the two controls). Trial-best is NOT a claim of final quality; it is a short-budget val_loss ranking plus proxy profile.

**Trial-best vs pre-registered v4:** `best_config.json` LLM = llm_g2_cro_0120 (val 5.0703, ckpt `worker_out/llm_g2_cro_0120/best.pt`, sha256 `c6e79aea…`); best initial = g0_002 (5.1868). The v4 final models use the pre-registered config on the NEW v4 data_raw (train 11,480, tokenizer_hotfix_v4, index h2_hotfixed2_rag_raw.h2mi sha 75949175…): base 21.37M / hc 21.46M, T4/n8/content, alpha 0.1, ent/bal 0.01, 2200 steps, bs16×ga2, lr 1e-3, identity 3.0, refusal 1.0, task mix {ir,memory,long}×2, K3/C600, max_seq 1024, seed 20261225; llm-agent selected v4 **hc_rand + base** as final after strict eval. Trial-best t16/cro_0120 is on a different (smaller) data snapshot and 4× shorter training, so it is reported separately for possible future retraining, **not** as the final model choice.

### 8.3 Image-hypercube (14 rows carried from round 1; unchanged; canonical = H2 r2)

| trial | origin | T/variant | PSNR | SSIM | permute PSNR | sparse PSNR | sparse identical |
|---|---|---|---:|---:|---:|---:|---:|
| baseline_h2_r2 (canonical) | baseline (2500 steps) | T4/full | **18.211** | 0.686 | 14.938 | 18.054 | 46/150 |
| img_t04_T0 (best trial) | initial | T0/full | 15.187 | 0.619 | 14.365 | 15.187 | 150/150 |
| image_g1_mut_0034 | mutate | T0/full | 15.109 | 0.616 | 14.258 | 15.109 | 150/150 |
| img_t06_highreg / img_t07_nocomp | initial | T4 high-reg / no_comp | 14.992 / 14.985 | .574 / .568 | 14.069 / 14.039 | 14.880 / 14.898 | 62 / 54 |
| img_t02_T2 / img_t08_lowaddr | initial | T2 / T4 low-addr | 14.663 / 14.635 | .597 / .570 | 13.861 / 14.569 | 14.615 / 14.608 | 56 / 61 |
| img_t05_lowreg / img_t01_ref / img_t03_T6 / img_t09_nomem | initial | T4 low-reg / T4 ref / T6 / no_mem | 14.442 / 14.274 / 14.045 / 13.258 | .576 / .580 / .572 / .610 | 13.775 / 13.846 / 13.431 / 13.258 | 14.401 / 14.255 / 14.048 / 13.219 | 58 / 59 / 45 / 63 |

All 13 short-budget image trials (400 steps, 6000 prompts, 4 shared workers, 1 seed) remain far below H2 r2 (18.211); canonical image model stays **H2 r2**. Best image trial = img_t04_T0 (ckpt `results/trials/ckpts/image_img_t04_T0.pt`, sha256 `36ab2a98…`), excluded baseline.


### 8.4 Freeze notes / verifier fixes

- **best_step correction (4 rows)**: llm_r2_g0_021 (300->400), llm_r2_g0_032 (450->500), llm_r2_g0_066 (300->450), llm_r2_g0_083 (450->500); CSV best_step now matches worker_out/<tid>/metrics.json (primary_metric/train_log/ckpt were already consistent). Fixed via trial_runner/fix_best_step.py; reports/leaderboards/best_config/summary regenerated.
- **Final frozen hashes** (supersede §8.1 where changed): trials.csv sha256 ~8da5fa396e1435aaeab1d189bf9104114f07dacec1ec734c5d8097e0b43cb750~ (314,783 B); best_config.json ~9f30d552…~; leaderboard_llm.csv ~113e97b5…~; leaderboard_image.csv ~c4b044ec…~; data_mix_normalization.json ~ded733d9…~; trials_report.md ~0b592ea6…~.
- **Image rows**: the 14 image rows are the round-1 image trial set carried over unchanged (ids baseline_h2_r2, img_t01_ref, img_t02_T2, img_t03_T6, img_t04_T0, img_t05_lowreg, img_t06_highreg, img_t07_nocomp, img_t08_lowaddr, img_t09_nomem, image_g1_mut_0033..0036) with their configs/logs/worker_out/ckpts copied into results/trials; they were NOT re-run and no image model changed. Same best trial img_t04_T0 15.1865 < canonical H2 r2 18.2107; canonical image model remains H2 r2.
- **Comparability**: trial-best is on hotfixed1 baseline data_raw (6,108 train rows) + hotfixed1 val (154 rows); v4 final models use the new v4 data_raw (11,480 train) + v4 val (363) + 2200 steps + identity 3.0; val losses and proxies are NOT comparable across those snapshots. Final v4 models = pre-registered reference config (llm-agent chose hc_rand+base); trial-best llm_g2_cro_0120 (crossover; effectively no-refiner T0) is reported separately. Held-out eval of any trial config: UNRUN.

## 9. Honest notes / UNRUN

- **Targets met**: 122 canonical rows = 108 LLM (100 gen0 + 4 mutations + 4 crossovers; 5 early_stopped by worker) + 14 image (baseline H2 r2 + 9 initial + 4 round-1 mutations); 0 failed, 0 OOM, 0 runner-killed. Target was >=100 LLM rows and image 14.
- **What is established**: parallel runner at 4 workers × batch8/grad4 alongside teacher/v4 training without OOM; 100-config screening + real mutation/crossover (8 children, 4 each); refusal_oversample >= 2 lifts boundary/refusal proxy; at 75-150 opt steps no evidence the hypercube refiner beats no-refiner/random routing; IR/code proxies need longer budgets.
- **Short-budget caveat**: all round-2 LLM rows are 300-600 micro steps (75-150 optimizer steps) at batch8×grad4 on baseline data_raw (6108 train); they screen optimization speed and proxy trends, not final identity/IR/code quality. Trial-best cro_0120 (val 5.0703) is an effective no-refiner config and is NOT the final exported model; v4 final models are pre-registered (different data_raw 11,480 + 2200 steps + identity 3.0).
- **Provenance**: 122/122 configs/<tid>.json == worker_out/<tid>/config_used.json; data_mix normalization 0 mismatch (all LLM hotfixed, image h2_128_train); pre-pause 5 LLM rows (old worker sha 5ac860aa) archived in archive_paused_0550/ and excluded; round-1 canvas in archive_round1/; a labels off-by-one bug in the 05:52 v4 worker was found via CPU smoke (len(labels)=len(ids)+1) and fixed before launch (canonical sha eea77119); CPU smoke passed.
- **UNRUN**: LPIPS/CLIP/human review of trial outputs; held-out eval of any trial config (final v4 eval covers the pre-registered config only); longer-budget (800+ opt steps) confirmation of trial-best; image 14 rows are round-1 carried metrics (not rerun in round 2).
- H1/H2/h2-hotfixed/h2_base untouched (read-only data/tokenizer/worker copy); local mirror synced to `/home/ship-2057/项目-未知/Hydrogen/h2-hotfixed2/` (trial_runner, results/trials excluding large worker_out *.pt; remote keeps full best.pt/last.pt in worker_out).

