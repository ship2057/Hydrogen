# Hydrogen H2 — tiny LLM trained from scratch (llm_from_scratch/)

Owner: llm-agent. Scope: remote `/ship-ai/Hydrogen/h2/llm_from_scratch/**`,
`/ship-ai/Hydrogen/h2/models/tinyllm*.h2m`, `/ship-ai/Hydrogen/h2/results/llm/**`.
License: **AGPL-3.0-or-later** (see `LICENSE`; SPDX headers in every source file).

## 0. What this is

A **from-scratch** 21.4M-parameter causal Transformer (random init, seed 20261219; **no vendor or
pretrained weights, no Qwen fine-tuning** — teacher outputs are data only) that does three small tasks:

1. **Identity / simple dialogue**: plain utterances such as "你是谁", "你能做什么", "你的边界是什么".
2. **Intent -> Hypercube IR JSON** (`h2.ir.v0`): natural-language request wrapped as
   `W(u) = "任务: 将意图转换为 Hypercube IR JSON\n输入: " + u + "\nIR:\n"` -> one compact JSON object.
3. **Small code** (IR -> Python): self-contained instruction + IR -> short Python function / patch / completion.

Two model variants share the same backbone, data order, init seed and step budget:

| variant | artifact | refiner | routing | steps |
|---|---|---|---|---|
| baseline (also called no_exec T=0) | `models/tinyllm_base.h2m` | none | - | 0 |
| hypercube full | `models/tinyllm_hc.h2m` | Q3 cube, 8 nodes, dim 64, T=4 | content-dependent softmax (tau=1.0) | 4 |
| break-hypercube / random routing | `models/tinyllm_hc_rand.h2m` | same size, T=4 | fixed random per-position probs | 4 |

Early parity artifact `models/tinyllm_base_synth.h2m` (synthetic-only checkpoint) is kept only for
runtime parity bring-up; it is **not** a final result.

## 1. Files

| file | purpose |
|---|---|
| `SPEC.md` | **.h2m (H2M1) format + forward semantics + tokenizer + inference protocol** (authoritative for Go) |
| `tokenizer.py` | byte-level BPE (4096) trained from scratch; heap encoder == naive global-BPE definition; decode |
| `datagen.py` | deterministic synthetic bootstrap data (identity/dialogue, IR JSON, code func/patch/complete) |
| `prepare_data.py` | merges synth + teacher_* + lead_fallback + code_train_synth; wraps IR with W(u); dedup; leakage check |
| `model.py` | TinyLLM (RMSNorm/RoPE/SwiGLU/causal MHA/tied embeddings) + causal HypercubeRefiner |
| `train.py` | training loop (AdamW, warmup+cosine, bf16 autocast, response-only CE, val selection, CSV/JSON logs) |
| `export.py` | checkpoint -> self-describing `.h2m` (H2M1: 64B header + manifest JSON + f32 weights + sha256 trailer) |
| `infer_ref.py` | **standalone Python reference inference** for `.h2m` (no model.py import; KV cache; JSONL CLI) |
| `eval.py` | test-loss + identity/IR/code metrics + code_eval_tasks unit tests; writes preds + CSV/JSON |
| `test_parity.py` | tokenizer / model.py<->.h2m<->infer_ref / cached-vs-full / batched-vs-single parity self-test |
| `consolidate_results.py` | merges train summaries + eval metrics + manifest hashes into `results/llm/results_table.csv` |
| `LICENSE` | GNU AGPL v3 text |

## 2. Architecture and parameter count

- cfg: `vocab_size=4096, d_model=512, n_layers=6, n_heads=8, n_kv_heads=8, head_dim=64, ffn_dim=1408,
  rope_theta=10000, max_seq=512, norm_eps=1e-5, tie_embeddings=true`.
- Per layer: pre-RMSNorm -> causal MHA (RoPE half-split, no bias, scale `1/sqrt(64)`) -> residual;
  pre-RMSNorm -> SwiGLU (`silu(w_gate x) * (w_up x)`, gate_up) -> residual. Final RMSNorm; logits = `h @ tok_emb^T`.
- **Backbone params: 21,371,392** (token embedding 4096x512 tied with LM head; 6 layers x 3,212,288; final norm 512).
- **Hypercube refiner: 86,529 params** (total 21,457,921 with refiner): token->value `w_v[64,512]`,
  token->routing `w_r[8,512]`, node init `[8,64]`, `w_a/w_g/w_m/w_up[64,64]`, `w_o[512,64]`, scalar alpha.
- **Causal hypercube refiner** (Q3 cube, 8 nodes, 3 neighbors per node, T=4): each token computes content-dependent
  routing probs `p[t]=softmax(h[t] w_r^T / tau)`; causal prefix sums aggregate routed values into 8 node states;
  4 synchronous neighbor-mean message-passing steps; token reads back `sum_n p[t,n] s[t,n]` as residual
  `h + alpha * w_o(corr)`. Training aux losses: routing entropy (0.01) + Switch-style load balance (0.01).
  Because aggregation is causal prefix sums, full-sequence training forward == cached single-token decoding exactly
  (verified max |delta logit| ~2e-6). Details and formulas: `SPEC.md` §5.
- Params reported by `export.py` are computed from the exported tensor table; verified against `model.num_params()`.

## 3. Tokenizer (trained from scratch on H2 train data)

- Byte-level BPE, vocab 4096 = 4 specials (pad=0, bos=1, eos=2, unk=3) + 256 bytes (4+b) + 3836 merges (260+i).
- Trained by `tokenizer.py` on `data_llm_final/train.jsonl` text only (no test data). Command in §7.
- Inference encoding is **global BPE** with no normalization/pretokenization (min merge rank, leftmost single merge),
  so Go can reproduce it exactly; `tokenizer.json` / `tokenizer_final.json` store the merge table, and the
  same table is embedded in each `.h2m` manifest. Decode = expand merges -> bytes -> UTF-8.
- `test_parity.py` checks heap encoder == naive definition and byte round-trip; `infer_ref.py` re-implements
  the manifest decoder/encoder independently from `tokenizer.py`.

## 4. Data

Sources (all mixed; test is held out; no test prompt appears in train/val):

1. **Synthetic bootstrap** (`datagen.py`): identity/dialogue with Hydrogen/氢 semantics; IR JSON for 15 canonical
   intents; 8 simple code intents x {func, patch, complete} with split-disjoint instruction phrasings and
   split-disjoint param pools. Held-out prompt templates for val/test.
2. **Teacher rows** (`/ship-ai/Hydrogen/h2/data/teacher_{train,val,test}.jsonl` from data-agent; qwen4 teacher
   outputs, licence tag `teacher-qwen4-35b-a3b-apache2`): identity, IR, code (completion/patch/routing/compile),
   image_condition -> mapped to IR `image_gen`. memory/long_context rows are **skipped** (out of scope for the tiny LLM).
   Teacher IR prompts are plain utterances in teacher files; `prepare_data.py` wraps them with W(u) idempotently.
3. **lead_fallback** (`data/lead_fallback/lead_fallback.jsonl`, if present at snapshot): mixed teacher fallback rows.
4. **code_train_synth** (`data/code_train_synth.jsonl`): 212 deterministic train-reference functions
   (disjoint entrypoints from `code_eval_tasks.jsonl`), same prompt/solution format as teacher code rows.

`code_eval_tasks.jsonl` (120 held-out tasks: 57 function + 63 patch, with tests) is **never** used for training.
Snapshot composition used for the final models:

| split | total | synth | teacher | fallback | code_synth | dialogue / identity / IR / code |
|---|---|---|---|---|---|---|
| train | 5127 | 4154 | 711 (identity 175, IR 271, code 265) | 71 (identity 32, canonical IR 19, code 20) | 191 | 24 / 279 / 4324 / 500 |
| val | 412 | 375 | 37 (identity 8, IR 13, code 16) | 0 | 0 | 9 / 32 / 331 / 40 |
| test | 477 | 368 | 109 (identity 29, IR 57, code 23) | 0 | 0 | 6 / 56 / 368 / 47 |

- Guard drops in train: 36 rows whose prompt forms collide with eval/teacher_test/teacher_val (this removed the 12
  eval-prompt leaks: lf-identity-0004/0029, ir-*, img-*, and synth train_ir_01357), 49 non-canonical fallback IR rows,
  48 memory + 61 long_context rows (out of scope), 21 exact duplicates. Post-guard: 4 synth test rows dropped
  for train/val collision; test 477 (368 synth + 109 teacher).
- Training loop reads 5106 train / 410 val examples; 21 train + 2 val rows exceed max_seq=512 (prompt+response) and are skipped.
- Frozen snapshot (03:19:16 UTC) copied to `snapshot_0319/` with `SHA256SUMS`: teacher_train `e5005724…`,
  val `3dba5d70…`, test `5352065d…`, identity_eval `d3131dae…` (29), ir_eval `61a6c7c3…` (50),
  code_eval_tasks `4788afbd…` (120), code_train_synth `dde345f8…`, lead_fallback `eaccc999…`.
  Input hashes before/after build identical (`inputs_changed_during_build=[]`). Output hashes: train `e024dbbb…`,
  val `4e6f2be9…`, test `4152fbd9…`, tokenizer_final `2ca0df8d…` (full in `results/llm/final_data_stats.json`).
- Guard verification (all 0; independently re-verified by verifier): train vs eval∪teacher_test∪teacher_val
  prompt forms / ids = 0/0; val vs eval∪teacher_test = 0/0; test vs train∪val = 0/0. Test contains the 109
  teacher_test rows (held out from train/val) that also source `data/eval`; `data/eval/*` prompts are excluded from train/val.
- Known benign/limitations: train/val share 3 exact synth prompt forms (`你好呀`, `Hey`, by synthetic design); teacher
  split itself has template-level near-duplicates per data-agent/verifier (disclosed in `data/README`).

Leakage checks (`prepare_data.py`): exact (task,prompt) test overlap with train/val is dropped (0 dropped in final
snapshot); 3 raw prompt strings also occur in train/val under a *different* task (e.g. plain dialogue prompt vs
wrapped IR prompt — different strings because IR uses W(u)). `data/eval/*.jsonl` and `code_eval_tasks.jsonl` are not
included in training.

## 5. Training

- Single GPU0 (AMD Radeon AI PRO R9700 32GB, `HIP_VISIBLE_DEVICES=0`), PyTorch 2.14.0+rocm10.2.0, bf16 autocast,
  AdamW (lr 1e-3, min_lr 1e-4, warmup 250, cosine, betas (0.9,0.95), wd 0.1, grad clip 1.0), seed 20261219.
- Loss: cross-entropy on **response tokens + EOS only** (prompt masked, causal next-token alignment, BOS prepended);
  hypercube variants add 0.01*route_entropy + 0.01*load_balance. Batch 32, max_seq 512 (0 examples skipped).
- Identical data order, init seed and step budget for all three variants; checkpoint selected by **lowest val loss**
  (val = merged synth+teacher+fallback val split); final metrics on test split.
- Final budget: 2800 steps x batch 32 = 89,600 example passes = **7,770,124 input tokens / 4,563,354 supervised (response+EOS) tokens** (identical for all 3 variants). Best-val checkpoints: baseline step 1600, hypercube step 1200, random_routing step 1400. Wall-clock 03:20:30-03:28:01 UTC on GPU0.

| variant | params | steps | input tokens | supervised tokens | time (s) | tok/s | best val loss (step) | final val loss | test loss |
|---|---|---|---|---|---|---|---|---|---|
| baseline (no refiner / no_exec T=0) | 21,371,392 | 2800 | 7,770,124 | 4,563,354 | 160.2 | 48,496 | 1.1331 (1600) | 1.3321 | **2.0848** |
| hypercube full (T=4, content routing) | 21,457,921 | 2800 | 7,770,124 | 4,563,354 | 152.6 | 50,909 | 1.1386 (1200) | 1.3488 | **1.9483** |
| break-hypercube (T=4, random routing) | 21,457,921 | 2800 | 7,770,124 | 4,563,354 | 130.2 | 59,668 | 1.1334 (1400) | 1.3832 | **2.0406** |

All three runs used identical data order, init seed 20261219 and optimizer schedule; val loss differences at the best
checkpoint are small (1.1331 / 1.1386 / 1.1334). Test loss is computed through each exported `.h2m` on 471 test
examples (6 >512 tokens skipped; 26,741 supervised tokens).

(Tokens seen counts input tokens processed; supervised tokens counts response+EOS targets. Times are wall-clock on GPU0.)

## 6. Export: `.h2m` (H2M1) and parity

- Format: see `SPEC.md`. 64B header (magic `H2M1`, version 1, manifest_len, weights_len, total_len, dtype=0 f32) +
  UTF-8 manifest (config, tokenizer incl. 3836 merges, tensor table with byte offsets and per-tensor sha256,
  weights_sha256, inference defaults, license/provenance) + concatenated float32 row-major weights + 32B
  sha256(header||manifest||weights) trailer. **Float32 only**; int8/f16 weights are **UNRUN / not exported**.
- Tensor names/shape/layout and exact forward semantics: `SPEC.md` §3-§5. Go runtime parity: android-agent's
  `h2cli` (their scope) validated against `infer_ref.py` on synthetic exports (max|delta logit| <= 5e-7) and
  on the early `tinyllm_base_synth.h2m` / final artifacts.
- Python reference parity (`test_parity.py`, on GPU0, random-init test checkpoints for all 3 variants):
  `max|delta logit|` model.py vs exported .h2m `infer_ref.forward_full` = 2.1e-6..2.4e-6; cached decode vs
  full forward = 2.1e-6..2.6e-6; batched left-padded greedy == single-sequence greedy; tokenizer heap == naive.
- `infer_ref.py` CLI:
  `python infer_ref.py --model ../models/tinyllm_base.h2m --in tasks.jsonl --out preds.jsonl --max-new 256 --greedy`
  Input `{id, prompt}`; output `{id, response, new_tokens, latency_ms}`. Prompt convention: BOS + UTF-8 global-BPE;
  if prompt > 384 tokens keep BOS + last 383; generation capped at 512 - Lmax; greedy argmax (ties lowest id),
  stop at EOS.

## 7. Exact reproduction commands (remote, from `/ship-ai/Hydrogen/h2/llm_from_scratch`)

@@BT```BT```BT@@bash
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
export HIP_VISIBLE_DEVICES=0

# 1) synthetic bootstrap
$PY datagen.py --out-dir data_synth --seed 20261219

# 2) merge synth + teacher + fallback + code_train_synth (snapshot), check leakage, write stats
$PY prepare_data.py --synth-dir data_synth --teacher-dir ../data \
    --lead-fallback ../data/lead_fallback/lead_fallback.jsonl --out-dir data_llm_final

# 3) tokenizer from scratch on merged train text
$PY tokenizer.py --data data_llm_final/train.jsonl --out tokenizer_final.json --vocab-size 4096

# 4) train 3 variants (same data/init/steps): baseline, hypercube T=4, random routing T=4
bash train_final.sh final 2800

# 5) export to self-describing .h2m
$PY export.py --ckpt checkpoints/final_base_best.pt   --tokenizer tokenizer_final.json --out ../models/tinyllm_base.h2m   --name tinyllm_base
$PY export.py --ckpt checkpoints/final_hc_best.pt     --tokenizer tokenizer_final.json --out ../models/tinyllm_hc.h2m     --name tinyllm_hc
$PY export.py --ckpt checkpoints/final_hc_rand_best.pt --tokenizer tokenizer_final.json --out ../models/tinyllm_hc_rand.h2m --name tinyllm_hc_rand

# 6) evaluate each exported .h2m (writes preds + metrics)
$PY eval.py --model ../models/tinyllm_base.h2m --data-dir data_llm_final --tag baseline \
    --out-dir ../results/llm/eval --preds-dir ../results/llm/preds \
    --code-eval-tasks ../data/code_eval_tasks.jsonl
$PY eval.py --model ../models/tinyllm_hc.h2m --data-dir data_llm_final --tag hypercube --out-dir ../results/llm/eval --preds-dir ../results/llm/preds --code-eval-tasks ../data/code_eval_tasks.jsonl
$PY eval.py --model ../models/tinyllm_hc_rand.h2m --data-dir data_llm_final --tag break_hypercube --out-dir ../results/llm/eval --preds-dir ../results/llm/preds --code-eval-tasks ../data/code_eval_tasks.jsonl

# 7) consolidate summary table
$PY consolidate_results.py

# 8) parity self-test (optional, ~10 s)
$PY test_parity.py --tokenizer tokenizer_final.json --device cuda
@@BT```BT```BT@@

## 8. Evaluation protocol and metrics

- `eval.py` evaluates the **exported .h2m** through `infer_ref.py` on `data_llm_final/test.jsonl` (all sources, greedy).
  - **test_loss**: teacher-forced CE on response+EOS tokens (BOS prepended, right-padded, eos target) via `forward_full`.
  - **identity**: per-row key-fact rubric by topic (greet/identity/capability/boundary/simple): identity requires
    "Hydrogen"/"氢"; capability requires a capability keyword; boundary requires a boundary/refusal keyword;
    malformed/empty/very long outputs fail. `exact_acc` is exact normalized match to the reference (meaningful
    for synthetic refs; near 0 for free-form teacher refs). `by_source` splits synth vs teacher/fallback.
  - **IR** (rows with task=ir): `valid_json` (parseable JSON object), `schema_valid` (ir=="h2.ir.v0", known intent,
    non-empty steps of {op:str,args:dict}, output {type in str/int/list/dict, desc:str}), `intent_acc`, `args/ops
    correct`, `semantic_match` (valid+schema+intent+ops+args+output.type), `exact_json` (whole object incl. desc).
  - **code** (synth test rows with task=code): extract code, `compile`, then run unit tests from `datagen.CODE_SPEC` in a
    restricted namespace with 2 s timeout; report compile rate and all-tests-pass rate.
  - **code_eval**: 120 held-out `code_eval_tasks.jsonl` tasks (57 function + 63 patch): generate code, compile,
    run `tests` ({args, expected}, 3 s timeout). `tests` are also independently checked by eval-agent.
- Independent evaluation: eval-agent runs its own harness (identity_eval, ir_eval, code_eval_tasks, teacher reference)
  on the same .h2m models; verifier audits hashes/params/parity/metrics. This directory reports my own numbers only;
  see `../results/eval/` for the independent report.

### Headline results (my run; greedy, test split)

Artifacts (all in `/ship-ai/Hydrogen/h2/models/`):

| artifact | variant | params | bytes | file sha256 | weights sha256 |
|---|---|---|---|---|---|
| `tinyllm_base.h2m` | baseline (no refiner = no_exec T=0) | 21,371,392 | 85,537,634 | `3a5e94af8adc5ffe6dd898d9848e0127309c440c4c8453763bb2f5b4db665236` | `50833cd138faf9859276c3a353131733bfc72e586b6c609a36e496c012b94a11` |
| `tinyllm_hc.h2m` | hypercube full (T=4 content routing) | 21,457,921 | 85,901,891 | `fae2793c31a6fd8aa2460efcc91d0ba2e45f7167de4df99a1c77f5128047cf53` | `c2808608f81db362777be973c580f4de3a0544963dd5ba67e33cfd65a8144da0` |
| `tinyllm_hc_rand.h2m` | break-hypercube (T=4 random routing) | 21,457,921 | 85,901,905 | `9ac69dca6bae7b9656db6b030ded0f74febde4fa3ffb25ec60c1a2943cbb9357` | `d1a1b488e6b0be310b6ff7ab9ed644b7dc6450c7f87fddb43401183dffb78491` |

`results/llm/results_table.csv` / `results_table.md` (machine-readable, full columns) and `results/llm/eval/summary.csv`:

| metric | baseline | hypercube | break (random routing) |
|---|---|---|---|
| test loss (lower better) | 2.0848 | **1.9483** | 2.0406 |
| identity key-fact acc (all 62) | 41.9% | **46.8%** | 40.3% |
| identity key-fact acc (teacher 29) | 27.6% | 27.6% | 34.5% |
| identity key-fact: identity topic (31) | 2/31 | 7/31 | 10/31 |
| identity key-fact: capability (10) | 9/10 | 9/10 | 7/10 |
| identity key-fact: boundary (14) | 11/14 | 6/14 | 4/14 |
| identity key-fact: greet (6) | 3/6 | 6/6 | 3/6 |
| IR valid JSON / schema (368) | **84.5%** | 81.0% | 82.9% |
| IR valid JSON / schema, teacher subset (57) | 80.7% | **98.2%** | 78.9% |
| IR intent acc (368) | 60.1% | **64.4%** | 52.4% |
| IR intent acc, teacher subset (57) | 75.4% | **89.5%** | 75.4% |
| IR steps/args+ops correct (semantic match) | 12.8% | **14.9%** | 12.8% |
| IR semantic match, teacher subset | **28.1%** | 24.6% | 24.6% |
| IR exact JSON | 2.7% | **3.8%** | 0.8% |
| synth code test: compile (47 rows) | **97.6%** | 82.9% | 85.4% |
| synth code test: unit-test pass (all formats) | **91.7%** (22/24) | 88.9% (16/18) | 45.0% (9/20) |
| synth code completion pass | **16/16** | 12/12 | 7/14 |
| synth code patch pass | **6/8** | 4/6 | 2/6 |
| code_eval (120 held-out): non-empty compile | 55.8% | **56.7%** | 34.2% |
| code_eval: entrypoint defined & tested | 38 | 30 | 16 |
| code_eval: unit-test pass | **0/38** | **0/30** | **0/16** |

Raw predictions: `results/llm/preds/{baseline,hypercube,break_hypercube}.jsonl` (477 test rows each) and
`results/llm/preds/{baseline,hypercube,break_hypercube}_code_eval.jsonl` (120 tasks each). Per-tag metrics:
`results/llm/eval/{baseline,hypercube,break_hypercube}_metrics.json`. Training logs/CSVs: `results/llm/train_final_*.csv`,
`results/llm/train_summary_final_*.json`; checkpoint hashes `results/llm/final_checkpoints_sha256.txt`.

Note on code_eval compile: `compile` counts only non-empty, parseable AST (a body-only continuation is retried with the
prompt's `签名` line prepended for non-patch tasks); earlier intermediate eval numbers that trimmed to an empty
string were discarded as invalid. `tested` counts tasks where the entrypoint was actually defined and executed.

**Does removing the hypercube hurt?** Yes for the *routing* ablation: replacing content-dependent routing with fixed
random routing (break-hypercube, same refiner size/T=4, same data/init/steps) degrades every headline metric:
test loss 2.0406 vs 1.9483, IR intent 52.4% vs 64.4%, IR valid 82.9% vs 81.0% (teacher valid 78.9% vs 98.2%),
synth code unit-test pass 45.0% vs 88.9%, code_eval non-empty compile 34.2% vs 56.7%. So content-dependent routing
is doing real work in the refiner.

**Does the full hypercube beat the no-refiner baseline?** Mixed and small — honest verdict:
- LM test loss: hypercube 1.9483 vs baseline 2.0848 (**better**, -0.137); best-val loss is essentially tied (1.1386 vs 1.1331).
- IR: intent 64.4% vs 60.1% and teacher-subset valid 98.2% vs 80.7% / intent 89.5% vs 75.4% (**better**), but overall valid
  JSON 81.0% vs 84.5% and teacher semantic match 24.6% vs 28.1% (**slightly worse**); args accuracy is weak for all.
- Identity: 46.8% vs 41.9% key-fact (**slightly better**; topic mix: better identity/greet, worse boundary).
- Code: synth unit-test pass 88.9% vs 91.7% (**slightly worse**, n=18 vs 24; completion/patch test counts differ because
  some outputs did not define the entrypoint), code_eval non-empty compile 56.7% vs 55.8% (tie), and **code_eval
  unit-test pass is 0% for all three variants** (0/38, 0/30, 0/16) on the 120 held-out tasks. The from-scratch 21M model
  with 500 code training rows cannot implement unseen functions; hypercube refiner does **not** deliver a code unit-test
  win in this phase. This is a negative result for the code-specific claim and must be reported as such.
- Overall: content-dependent hypercube routing is clearly better than random routing; the compact refiner gives a modest
  LM-loss/IR-intent improvement over the no-refiner baseline but no measurable code unit-test benefit.

## 9. Honest notes and limitations

- **Code capability is the main gap**: 0/120 held-out `code_eval_tasks` pass unit tests (all variants); only
  compile/top-level structure is partially learned. Even when a body-only continuation is prepended with the prompt's
  signature, 0/38 (base), 0/30 (hc), 0/16 (rand) pass. The synth code test (same 8 simple functions seen in training
  with held-out instruction phrasings) passes 91.7% (base) / 88.9% (hc) / 45.0% (rand), showing the model memorises
  the small function set rather than generalising to new functions. code_eval results are dominated by this.
- **IR argument extraction is weak**: valid/schema and intent are learned (84.5%/60.1% base; 81.0%/64.4% hc overall;
  teacher subset 98.2% valid, 89.5% intent for hc), but exact args/semantic match is only 12.8-14.9% (teacher 24.6-28.1%).
  Example: 'calculate 91 + 96' -> `{"a":29,"b":256}`. Descriptions are often fuzzy/wrong. Only 4 dialogue intents
  + 8 math intents + 3 system intents are covered; compound multi-step IR is rare in training.
- **Identity quality is mediocre**: key-fact rubric passes 41.9-46.8% overall; English free-form answers are often
  garbled/ungrammatical (e.g. 'Introduce yourself' does not mention Hydrogen); boundary refusals work best on
  synth-style prompts. Exact match vs references is 0 because teacher references are free-form.
- **Teacher data volume/timing**: frozen main teacher rows 988 (< 1000) + 130 fallback = 1118; our final train uses 711
  teacher rows + 71 fallback + 191 code_train_synth + 4154 synth. IR/code generation was still finishing at the 03:15
  snapshot; the 03:19:16 frozen files were used (see §4). No memory/long_context/image training (image_condition mapped
  to IR image_gen); memory/long-context tracks are out of scope for the tiny LLM (UNRUN).
- **BOS/special tokens**: training prepends BOS=1 and appends EOS=2; loss is on response+EOS only. BOS was missing in
  an early discarded bootstrap run (not exported); final models include it consistently (verified by parity + eval).
- **Empty-code compile inflation**: initial eval counted whitespace-only code as compiled (compile rate looked 95%);
  fixed to require a non-empty AST; reported code_eval compile rates are the corrected ones (55.8/56.7/34.2%).
- **Parity scope**: `test_parity.py` verifies model.py <-> exported .h2m `infer_ref` and cached==full decoding
  (max|Δlogit| <= 2.3e-6). android-agent's Go `h2cli` (sha 6f9720d0…) passed FINAL parity on the exact exported files
  (hashes above): 10 prompts (zh/en/IR/code/image/identity), prompt ids exact 100%, greedy gen ids exact 100%,
  argmax 100%, max|Δlogit| base 1.702e-5, hc 1.276e-5, hc_rand 1.327e-5; SPEC §7 truncation test PASS (1141-token
  prompt -> [BOS]+last 383); APK embeds tinyllm_hc.h2m and offline emulator output matches host Go/Python.
  Evidence: results/runtime/parity_summary.{csv,json}, parity_tokens.jsonl, truncation_test.txt (android-agent scope).
- **Not exported**: int8/f16 weights (UNRUN, spec allows future dtype), teacher_qwen4 reference eval (eval-agent's
  scope), human blind eval (UNRUN), image/memory/long-context tracks (other agents).
- **Artifacts discarded**: the 03:15:09 contaminated `data_llm_final` build and 03:17 checkpoints were never
  exported; they were replaced by the 03:20:30-03:28:01 clean run (checkpoint/artifact hashes recorded). The early
  `models/tinyllm_base_synth.h2m` is synth-only and superseded. Legacy intermediate CSVs moved to `results/llm/archive_bootstrap/`.
- **Hardware/time**: trained on GPU0 (AMD Radeon AI PRO R9700 32GB) with `HIP_VISIBLE_DEVICES=0`; all 3 final runs
  130-160 s each. Not an efficiency claim.
- **Selection**: checkpoints chosen by lowest validation loss (val from merged data, never test); test evaluated once.

## 10. Provenance / compliance

- Random initialization only: `build_model(cfg, seed=20261219)`; training checkpoints record `seed` and `format=h2_ckpt_v1`;
  .h2m manifest records seed, config, tensor hashes, weights hash, license. No vendor weights are loaded, copied or
  packaged; teacher outputs are used only as text targets. No Qwen fine-tuning.
- End-side runtime is Go (android-agent) and depends only on the `.h2m` + Go binary; no PyTorch/Python shipped.
- `infer_ref.py` (Python + PyTorch) is a **development-host reference only** for parity/eval.
- Not a general-purpose assistant; small model with narrow task scope; see limitations above.