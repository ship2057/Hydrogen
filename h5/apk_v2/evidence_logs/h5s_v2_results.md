# Hydrogen H5-S v2 — clean-room state core (results)

> H5 from zero. New weights, new synthetic data, no H3/H4 weights, **no attention, no KV cache**. H5-S is the answer/state computer; H5-O only formats its state; no LLM answers any task.

## 1. Headline
- **Architecture**: 645,249 parameters; 128 cells x d=128 -> **64 KB** nominal state (fp32); task-addressed ring regions: count_char 65 cells (32 tape char-buffer cells + 33 counter cells stepped), register 8 cells, IR 4 stack cells; remaining cells reserved/quiescent. No attention, no KV cache.
- **Seeds**: 3; eval n=2048 per condition, eval seed 20261220.
- **Trajectories** (actual, per seed): seed 20261219: 20000 steps = 10,240,000 (char 4,096,000, reg 4,096,000, ir 2,048,000); seed 20261220: 20000 steps = 10,240,000 (char 4,096,000, reg 4,096,000, ir 2,048,000); seed 20261221: 20000 steps = 10,240,000 (char 4,096,000, reg 4,096,000, ir 2,048,000).
- **count_char**: held-out in-dist (len 4-20) **100.00 ± 0.00%**; length generalization len 21-32 **99.90 ± 0.17%**; `strawberry`/`r` -> **3** (`verified: true` on all seeds).
- **register/arith**: K=4 **100.00 ± 0.00%**, K=8 **99.90 ± 0.10%**, K=16 **99.77 ± 0.15%** exact all-8-registers.
- **IR stack VM**: top-of-stack K=8 **91.37 ± 2.23%**, K=16 **82.23 ± 3.56%** (top-only answer; see limits on 4-cell state exactness).
- **State/answer-cell ablations (count_char)**: full 100.00% vs state_zero 17.38%, init_zero 9.49%, answer_zero 17.38%, input_zero 15.32%, no_neighbor 17.89%.
- **Transformer baseline (one-shot attention, 529,697 params, 3 seeds)**: count_char in-dist 99.98 ± 0.03%, len 21-32 37.65 ± 1.95%.
- **Transformer baseline register**: K=4 99.67 ± 0.25%, K=16 83.46 ± 3.89%.

## 2. count_char (exact count verifier)
| split | H5-S v2 |
|---|---|
| in-dist len 4-20 | 100.00 ± 0.00% |

Per-length held-out (lengths 21-32, never used in training):

| len | 21 | 22 | 23 | 24 | 25 | 26 | 27 | 28 | 29 | 30 | 31 | 32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H5-S v2 acc | 100.0 | 100.0 | 100.0 | 99.9 | 100.0 | 100.0 | 100.0 | 99.9 | 99.8 | 99.8 | 99.7 | 99.6 |
| TF baseline acc | 67.2 | 54.0 | 47.0 | 38.3 | 37.6 | 39.0 | 33.6 | 35.0 | 29.9 | 27.4 | 32.6 | 26.0 |

Ablations (count_char, in-dist len 4-20):

| mode | accuracy |
|---|---|
| full | 100.00 ± 0.00% |
| state_zero | 17.38 ± 0.00% |
| init_zero | 9.49 ± 1.23% |
| answer_zero | 17.38 ± 0.00% |
| input_zero | 15.32 ± 3.58% |
| no_neighbor | 17.89 ± 0.37% |
| tape_zero | 100.00 ± 0.00% |

Curated examples (all seeds; see `results/eval_h5s_v2.json` for per-seed):

| text | target | H5-S answer | expected | verified (all seeds) |
|---|---|---|---|---|
| `strawberry` | `r` | 3 | 3 | True |
| `strawberry` | `s` | 1 | 1 | True |
| `strawberry` | `a` | 1 | 1 | True |
| `strawberry` | `b` | 1 | 1 | True |
| `strawberry` | `z` | 0 | 0 | True |
| `mississippi` | `s` | 4 | 4 | True |
| `mississippi` | `i` | 4 | 4 | True |
| `mississippi` | `p` | 2 | 2 | True |
| `abracadabra` | `a` | 5 | 5 | True |
| `bookkeeper` | `e` | 3 | 3 | True |
| `banana` | `a` | 3 | 3 | True |
| `banana` | `n` | 2 | 2 | True |
| `hello world` | `l` | 3 | 3 | True |
| `hello world` | ` ` | 1 | 1 | True |
| `abc123abc` | `a` | 2 | 2 | True |
| `The quick brown fox` | `o` | 2 | 2 | True |
| `The quick brown fox` | ` ` | 3 | 3 | True |
| `xyzXYZ` | `X` | 1 | 1 | True |
| `1234567890` | `0` | 1 | 1 | True |
| `aaaaaaaaaaaaaaaaaaaa` | `a` | 20 | 20 | True |
| `aaaaaaaaaaaaaaaaaaaaa` | `a` | 21 | 21 | True |
| `aaaaaaaaaaaaaaaaaaa...` | `a` | 24 | 24 | True |
| `aaaaaaaaaaaaaaaaaaa...` | `a` | 32 | 32 | True |
| `bbbbbbbbbbbbbbbbbbb...` | `b` | 24 | 24 | True |
| `abababababababababa...` | `a` | 12 | 12 | True |
| `abcabcabcabcabcabca...` | `c` | 8 | 8 | True |
| `zzzz` | `z` | 4 | 4 | True |

## 3. register / arithmetic execution (8 regs mod 16, ops set/add/xor/sub)

| K | H5-S exact all-8 | TF baseline exact all-8 |
|---|---|---|
| 1 | 100.00 ± 0.00% | 100.00 ± 0.00% |
| 2 | 100.00 ± 0.00% | 100.00 ± 0.00% |
| 3 | 100.00 ± 0.00% | 99.90 ± 0.10% |
| 4 | 100.00 ± 0.00% | 99.67 ± 0.25% |
| 5 | 99.97 ± 0.06% | 99.58 ± 0.31% |
| 6 | 100.00 ± 0.00% | 99.61 ± 0.00% |
| 7 | 99.97 ± 0.06% | 98.96 ± 0.54% |
| 8 | 99.90 ± 0.10% | 97.62 ± 0.63% |
| 9 | 99.93 ± 0.11% | 97.79 ± 0.31% |
| 10 | 99.97 ± 0.06% | 95.83 ± 1.58% |
| 11 | 99.93 ± 0.11% | 93.91 ± 1.87% |
| 12 | 99.93 ± 0.06% | 93.10 ± 2.07% |
| 13 | 99.77 ± 0.20% | 92.09 ± 1.53% |
| 14 | 99.90 ± 0.00% | 89.84 ± 3.23% |
| 15 | 99.97 ± 0.06% | 87.50 ± 4.31% |
| 16 | 99.77 ± 0.15% | 83.46 ± 3.89% |

Ablations (exact all-8, K=8 and K=16):

| mode | K=8 | K=16 |
|---|---|---|
| full | 100.00 ± 0.00% | 99.82 ± 0.18% |
| state_zero | 0.00 ± 0.00% | 0.00 ± 0.00% |
| init_zero | 0.00 ± 0.00% | 0.07 ± 0.07% |
| answer_zero | 0.00 ± 0.00% | 0.00 ± 0.00% |
| input_zero | 0.00 ± 0.00% | 0.00 ± 0.00% |
| no_neighbor | 99.98 ± 0.03% | 99.93 ± 0.07% |
| mask_off_route | 0.00 ± 0.00% | 0.00 ± 0.00% |
| route_noise | 72.40 ± 1.70% | 53.71 ± 0.83% |

## 4. IR stack VM (push/pop/add/sub/xor/dup/swap, top-of-stack answer)

| K | H5-S top acc | TF baseline top acc |
|---|---|---|
| 4 | 99.41 ± 0.51% | 100.00 ± 0.00% |
| 6 | 95.44 ± 1.66% | 95.05 ± 0.49% |
| 8 | 91.37 ± 2.23% | 89.19 ± 0.34% |
| 10 | 90.01 ± 2.42% | 85.48 ± 0.20% |
| 12 | 86.33 ± 2.46% | 81.80 ± 1.80% |
| 14 | 83.37 ± 2.16% | 78.55 ± 1.59% |
| 16 | 82.23 ± 3.56% | 72.85 ± 1.71% |

Ablations (top accuracy, K=8 / K=16):

| mode | K=8 | K=16 |
|---|---|---|
| full | 91.37 ± 2.20% | 82.19 ± 2.50% |
| state_zero | 17.24 ± 0.00% | 17.53 ± 0.00% |
| init_zero | 91.37 ± 2.20% | 82.19 ± 2.50% |
| answer_zero | 17.24 ± 0.00% | 17.53 ± 0.00% |
| input_zero | 5.42 ± 0.61% | 9.75 ± 6.76% |
| no_neighbor | 78.19 ± 6.08% | 69.73 ± 4.14% |
| route_noise | 91.26 ± 2.33% | 82.05 ± 2.24% |

## 5. Files
- `h5s_v2_core.py` — model, samplers, exact simulators, runtime execute()
- `train_h5s_v2.py` — iterative training (curriculum, failure mining/replay, route noise, resume)
- `eval_h5s_v2.py`, `summarize.py`, `make_report.py` — evaluation + aggregation
- `train_tf_baseline.py` — Transformer baselines (char/reg/IR)
- `export_h5s_v2.py` — fp32 weights .bin/.json + deterministic ref_dump.json
- `test_api.py`, `execute.py`, `run_all.sh`, `run_seed.sh`
- `results/h5s_v2_seed*.pt` (checkpoints), `results/eval_h5s_v2.json`, `results/summary.json`, `results/tf_*.json`
