# Hydrogen H2-hotfixed — from-scratch tiny LLM + train-only RAG (llm_train)

Owner: llm-agent. Scope: `h2-hotfixed/llm_train/**`, `h2-hotfixed/models/tinyllm_hotfix*`,
`h2-hotfixed/results/llm/**`. License: AGPL-3.0-or-later (new code; teacher rows apache-2.0 tagged).
End side stays Go-only (android-agent h2cli / APK); Python+PyTorch here are dev-host training/eval only.

## 0. TL;DR

From-scratch 21.4M tiny LLM (same H2 architecture, max_seq 1024, fresh byte-BPE) + **train-only BM25 RAG** (canonical memory-agent index
h2_rag_raw_llm.h2mi, Context template identical to Go h2cli, K=3/C=600). Four final v3 models: base, hypercube hc (T=4 content), hc_rand
(T=4 random routing = break), nomem (no-RAG trained).

**Identity target (>80%) is HARNESS / GENERATION-BUDGET DEPENDENT — report all three operating points honestly:**
- **Frozen official strict harness (eval-agent, max_new=96; authoritative):** identity_eval 268 accuracy = base **73.51%**, hc **76.87%**,
  hc_rand **82.46%**, nomem **61.19%** (refusal 50.0 / 53.7 / 82.4 / 19.4%; non-refusal 89.4 / 92.5 / 82.5 / 89.4%); H2 base/hc/hc_rand
  25.37 / 29.10 / 20.90%. -> **only hc_rand PASSES >80%; base and hc are BELOW target** under the frozen strict rubric. Paraphrase
  (106) 79.25 / 80.19 / 79.25 / 59.43; perturb (38) 86.84 / 94.74 / 89.47 / 65.79.
- **Loose / gold-keyword-assisted eval-agent run (earlier max_new~160; NOT official):** 84.70 / 84.70 / 82.84 / 63.43% (refusal
  76.85 / 73.15 / 83.33 / 25.00). This is the source of earlier stale '84.70 / target PASS' quotes and is reported only as a
  sensitivity point; the frozen official strict rows above are authoritative.
- **llm-agent harness (lenient keyword-OR identity rubric, max_new 96/256/320, supplementary):** 86.57 / 85.45 / 82.84 / 63.81% -> PASS
  all three RAG variants.
- **Runtime Go h2cli (max_new=64, strict):** hc = **79.85%** (refusal 61.11%, non-refusal 92.5%) -> FAIL-marginal (<80).
- Why they differ: strict refusal recall needs enough generated tokens (max_new 96 vs earlier 160: strict hc refusal 53.7% vs 73.2%) and
  depends on the refusal rubric; non-refusal accuracy is stable (89.4/92.5/82.5). Robust conclusion: RAG raises identity/refusal by
  +10-55pp vs nomem (61.2% strict) and +40-55pp vs H2 (21-29% strict); whether base/hc clears 80% depends on harness/length/rubric.

**Code:** strict official prompt-heldout pass-all = base 17.0% (34/200; tested 34 of 143), hc 18.5% (37/200; tested 37 of 100), hc_rand
21.0% (42/200; tested 42 of 170), nomem 9.0% (18/200); unit micro 25.0 / 39.4 / 26.1 / 14.5%; compile 71.5 / 50.0 / 85.0 / 73.0%; H2 0%.
My harness (signature-prepend) gives pass-all 14.0 / 9.5 / 17.0 / 9.5%. **Function-disjoint remains 0% for every variant** (compile
56.7 / 33.3 / 79.3 / 32.0% strict; tests 0 passed) — the model keeps the retrieved train function name; code gains are prompt-heldout /
same-family retrieval, not new-function synthesis.

**IR did NOT beat H2 (robust negative, both harnesses):** strict valid/schema/intent/field = base 94.4/94.4/57.0/55.8, hc
95.5/95.0/57.5/57.0, hc_rand 84.9/84.4/46.9/48.7, nomem 92.2/92.2/53.1/51.2 vs H2 base/hc/hc_rand valid 93.3/92.2/88.3 and intent
65.4/65.9/72.6, field 68.6/67.6/69.7; teacher 100/96.7/97.4. My harness is consistent (valid 84-92%, intent 33-53%, semantic 0-3.4%).

**Hypercube refiner / ablations:** no consistent advantage from the refiner (break hc_rand is actually best on strict identity 82.46%
and code compile 85.0% / pass-all 21.0%; hc best on IR valid/intent); never claim a hypercube win. RAG is causal: nomem (RAG off)
61.19% strict / 63.81% lenient, and removing context at inference collapses RAG-trained models (hc rag_off: identity 32.5%, IR valid 0%,
code 0%); random_retrieval 63.1%, summary 68.7%, broken 60.5% strict identity; broken compress collapses IR valid to 10.1%.
Source in llm_train/ (AGPL-3.0); models/tinyllm_hotfix_*.h2m; eval preds/metrics under results/llm/; frozen official rows in
results/eval/ (eval-agent). Exact data snapshot, RAG index, prompts and guards in below sections and RAG_SPEC.md.

## 1. Files

| file | purpose |
|---|---|
| `RAG_SPEC.md` | canonical RAG + hotfix model contract (K=3/C=600, max_seq=1024, index sha, prompt format, CLI) |
| `SPEC.md` | H2M1 .h2m format + forward semantics (same as H2; hotfix delta = max_seq 1024) |
| `rag.py` | Go-exact Context/prompt formatter, h2mem batch query, random_retrieval shuffle |
| `prepare_hotfix.py` | frozen-data merge, train-only index hits, eval/heldout guards, proxy dev set |
| `train_trial.py` | config-driven trainer (`--config --out`), RAG prompts, identity oversample, proxy metrics |
| `model.py` | TinyLLM + causal hypercube refiner (+ optional top-k/noise/dropout, training-only) |
| `tokenizer.py` | byte-level BPE from scratch, trained on hotfix train text |
| `export.py` | checkpoint -> self-describing `.h2m` (H2M1) |
| `infer_ref.py` / `infer_rag.py` | plain / RAG-aware Python reference inference CLI |
| `eval_hotfix.py` | identity+refusal, dialogue, IR, code (prompt-heldout + func-disjoint) metrics |
| `build_rag_prompts.py` | emits `results/llm/rag_eval_prompts/*_{plain,rag,rag_random}.jsonl` for parity |
| `final_pipeline.sh / train_final_hotfix.sh / export_hotfix.sh / eval_hotfix_all.sh / consolidate_hotfix.py` | exact final pipeline |
| `datagen.py` | synthetic bootstrap (only its IR split is mixed into hotfix training, 2500 rows, train-only) |
| `test_parity.py` | tokenizer / model.py<->.h2m / cached-vs-full / batched-vs-single parity self-test |
| `data_frozen/` | frozen copy of the 04:45Z data snapshot used for training/eval (SHA256SUMS.txt) |
| `data_synth_hotfix/` | synthetic bootstrap used for extra IR training rows (train-only; never in index) |

## 2. Architecture

Same from-scratch H2 causal Transformer: 6 layers, d_model 512, 8 heads (head_dim 64), FFN 1408, RoPE half-split,
RMSNorm, SwiGLU gate_up, tied embeddings, byte-BPE vocab 4096; **backbone 21,371,392 params**; optional hypercube
refiner +86,529 (Q3 8 nodes, dim 64, T=4, content-dependent routing + entropy/load-balance aux losses). Random init
seed 20261225; no vendor/pretrained weights; teacher outputs are text data only.
Hotfix delta: **`max_seq = 1024`** (RoPE theta 10000); tokenizer retrained from scratch on hotfix train text.
Training-only options added to model.py: `refiner_top_k` (sparse routing; final = 0 = dense), `noise`, `dropout` (final = 0);
inference/export format unchanged (H2M1).

Variants:
- `tinyllm_hotfix_base.h2m` — RAG-trained, no refiner (= no_refiner / no_exec T=0).
- `tinyllm_hotfix_hc.h2m` — RAG-trained + hypercube full (T=4, content routing).
- `tinyllm_hotfix_hc_rand.h2m` — RAG-trained + break-hypercube (T=4, random routing).
- `tinyllm_hotfix_nomem.h2m` — trained with retrieval_k=0 (no RAG / no memory), no refiner.
- `tinyllm_hotfix_early_base.h2m` — early 800-step baseline on partial 04:22 data + llm_train/rag_index/train_mid.h2mi
  (pipeline validation only; superseded by final models).

## 3. RAG

See `RAG_SPEC.md`. Summary: train-only h2mem BM25 index (canonical `memory/index/h2_hotfix_rag_raw.h2mi`,
alias `h2_rag_raw_llm.h2mi`); template `Context:\n[1] <path> — <snippet>\n...\n\nQuestion: <prompt>\nAnswer:`;
K=3, C=600 uniform; retrieval topk=3 mode auto; query = prompt verbatim; IR prompt = W(u) wrapped;
max_seq=1024 (prompt budget 896). `no_memory` = omit Context (RAG off); `random_retrieval` = shuffled hits;
summary / broken-compress indexes used as inference-time ablations.

## 4. Data (frozen snapshot 04:45Z)

Frozen snapshot (04:35:23Z rebuilt, deduped; copied to llm_train/data_frozen/ + memory/corpus/snapshot_final/):
- teacher_train 2104 sha `99a1a7149d531010a425cb2bd8e3662a059fdbc9ba1c47123b7ea871b78568d2`; teacher_val 166 sha `86e6ee33…`; teacher_test 168 sha `da21691e…`;
  teacher/mirror breakdown: identity 1514 (identity 1302 / val 103 / test 109; incl boundary 233 + safety refusal 100), IR 376, code 400, memory 120, long_context 28.
- lead_identity 49 sha `2da9b8c2…`; code_train_synth 1587 sha `3b7061ca…` (train refs; 0 entrypoint overlap with funcdisjoint).
- eval sets unchanged: identity_eval 268 (108 must_refuse; 87 identity/73 provenance/96 boundary/12 refusal), dialogue_eval 112, ir_eval 179, memory_eval 110 (memory track not evaluated here), code_eval_promptheldout 200, code_eval_funcdisjoint 150; eval-agent supplement eval/data/*.jsonl used as guard only.

`llm_train/data_raw` built from the snapshot + canonical index (hits verbatim; self-drop via doc_source_map):
- train 6108 = teacher identity 1302 (categories: identity 367, greeting 134, capability 200, provenance 131, how_it_works 111, simple_dialogue 112, boundary 213, refusal 83; 296 refusal rows) + lead_identity 49 + teacher IR 339 + teacher code 337 + code_train_synth 1587 + synth IR 2494 (train-only, not indexed).
- val 154 (identity 103, IR 19, code 32); test 158 (identity 109, IR 18, code 31); eval outputs: 268/112/179/110/200/150 rows with top-8 hits each.
- skipped from train: memory 105, long_context 21 (out of scope for tiny LLM), synth non-IR 123, synth IR cap 1535 (kept 2494/4035), guard 6 (synth prompts colliding with eval/held-out). Guard drops: 0 eval/heldout overlaps after punct-insensitive forms; hits_guard_dropped=0 (canonical index already 0).
- Training loop loads 7748 examples after identity_oversample=2.0 and refusal_oversample=1.5 (identity non-refusal 2110 + refusal 888 + IR 2833 + code 1924); val loads 275 (val identity/refusal oversampled the same way; val loss is therefore weighted toward identity/refusal — used only for checkpoint selection). 0 rows skipped for length.
- Guard verification: train vs eval∪teacher_test∪teacher_val prompt forms/ids = 0/0; val vs eval∪teacher_test = 0/0; test vs train∪val = 0/0; canonical index guard report 0 eval/val/test/near-dup.

Guards: eval prompts/ids (data/eval/*, data/code_eval/*, eval/data/* supplement) and teacher val/test are excluded
from train and index; memory-agent canonical index guard additionally drops near-dups (0 eval prompts/ids remaining).
`code_eval_promptheldout.jsonl` (200) and `code_eval_funcdisjoint.jsonl` (150) are never trained on; retrieval of
train code examples (code_train_synth + teacher code) is allowed and expected.

## 5. Training

- Configs in `configs_final_{base,hc,hc_rand,nomem}.json`: 1400 steps, batch_size 16 + grad_accum 2 (effective batch 32;
  memory-safe: ~7-8 GB/worker vs ~14 GB at batch 32 x seq 1024), lr 1e-3 -> 1e-4 cosine, warmup 150, wd 0.1,
  grad clip 1.0, bf16 autocast, max_seq 1024, seed 20261225, response+EOS-only CE, identity_oversample 2.0,
  RAG K=3/C=600 (nomem: retrieval_k=0), early_stop patience 2 (val loss), best-val checkpoint exported.
- Hypercube variants add 0.01*route_entropy + 0.01*load_balance; alpha_init 0.1; w_o zero-init.
- Training executed on GPU0 (AMD Radeon AI PRO R9700 32GB, HIP_VISIBLE_DEVICES=0), base+hc then hc_rand+nomem pairs.
- All 3 RAG variants + nomem share the same frozen train data order/init seed/steps (nomem differs only in retrieval_k=0).

| variant | params | train steps | loaded examples | input tokens | supervised tokens | time (s) | tok/s | best val (step) |
|---|---|---|---|---|---|---|---|---|
| base (no refiner, RAG) | 21,371,392 | 1500 | 7748 | 7,575,707 | 1,163,874 | 167.1 | 45,332 | 3.0007 (1500) |
| hc (hypercube T=4 content, RAG) | 21,457,921 | 1500 | 7748 | 7,575,707 | 1,163,874 | 205.5 | 36,858 | 3.1442 (1500) |
| hc_rand (T=4 random routing, RAG) | 21,457,921 | 1500 | 7748 | 7,575,707 | 1,163,874 | 139.4 | 54,363 | 2.9685 (1500) |
| nomem (no RAG, no refiner) | 21,371,392 | 1500 | 7748 | 1,681,898 | 1,163,874 | 80.8 | 20,827 | 3.0304 (1500) |

All runs reached best val at the final step (no early stop); identical data order/seed/steps for the 3 RAG variants. nomem has the same examples but retrieval_k=0 (plain prompts) → far fewer input tokens. GPU0 wall-clock 04:51:48-04:58:12 UTC for all four (base+hc pair, then hc_rand+nomem pair, concurrent with hypercube trials).

### 5.1 Trial exploration (hypercube-agent; not used for the final 4 models)

Hypercube-agent ran the Go parallel trial runner on `llm_train/data_raw_early` (base-data) and later on the hotfixed
`llm_train/data_raw` (hotfixed-data; 46 canonical rows = 32 LLM + 14 image). Best hotfixed-data LLM trial by val loss:
`llm_t16_mix_small_ref` (val 3.102; smaller d384/L4/H6/ffn1024, lr 1.5e-3, wd .05, dropout .05, identity_oversample 1.5,
T4/n8/content, 600 optimizer steps; proxy id .55/boundary .10/IR valid .75/intent .583/code .125; n=8-20, noisy).
A random-routing probe had the best proxy profile (id .65/bound .30/IR 1.0/code 1.0) but worse val 3.168, and the
no-refiner control was 3.183 with boundary .20 - i.e. no strong evidence that the refiner beats no-refiner at the short
trial budget, consistent with our final-v3 finding. **The four final models use the pre-registered reference config**
(21.4M, 1500 steps, identity 2.0/refusal 1.5), not the trial-best small model; the trial-best config is reported
separately in `results/trials/best_config.json` + `results/trials/README.md` (hypercube-agent scope).

## 6. Export and parity

| artifact | variant | params | bytes | file sha256 | weights sha256 | checkpoint |
|---|---|---|---|---|---|---|
| `tinyllm_hotfix_base.h2m` | RAG baseline (no refiner) | 21,371,392 | 85,537,647 | `711c3139f40bb0fb2499bdb441be7e98c340bdaf9612b5dc29ded8a8766ceccb` | `bc336a03a6d09117e140059037bde5d7b966ec92bfcdaf10547f356b4519e7bf` | runs/final_base/best.pt = best_step1500_frozen.pt (step 1500) |
| `tinyllm_hotfix_hc.h2m` | RAG + hypercube T=4 content | 21,457,921 | 85,918,275 | `f9d507092512edfec3b5dd446f24b29eab827791b6cbfa79de15339559dbcc81` | `01836a283fce46d21874c2b4d2fdd56167f9eef39d480928a6f2ac7fd5c885e4` | runs/final_hc/best.pt (step 1500) |
| `tinyllm_hotfix_hc_rand.h2m` | RAG + hypercube T=4 random routing | 21,457,921 | 85,918,283 | `48673b921cafef996cd9eb82cb5fb5e7592762673c558b31d370dbf56b7c22e4` | `d27e95b16ca21f6346f2a55434c76bfbbb3a1f52317697be352549aca687cd2f` | runs/final_hc_rand/best.pt (step 1500) |
| `tinyllm_hotfix_nomem.h2m` | no-RAG/no-memory, no refiner | 21,371,392 | 85,537,632 | `8ffe6f3d3cad7c03109835eb42033887cf4fe4fb347397baa25479e22deac6aa` | `c0cb5206fa022dbe3f98060dee95993282a2853f043a71399d64d084e71ada8b` | runs/final_nomem/best.pt (step 1500) |
| `tinyllm_hotfix_early_base.h2m` | early 800-step intermediate (superseded) | 21,371,392 | 85,537,872 | `0b1aa0f7ba607cd3aebd8950d0e769da71cf6fea0d669143d57934e6b54bf466` | `5c0f467c8c208d5c018e639acd318843ee30079a2d9e011eafaca398bd7bf01b` | runs/mid_base/best.pt (partial 04:22 data; own index) |

Full hashes in `results/llm/final_models_sha256.txt` and `final_checkpoints_sha256.txt`. Note: v3 base was initially exported while training was at step 1400
(sha 824dbe8b…, now archived); it was re-exported at 05:04:29 UTC from the preserved step-1500 checkpoint (sha 711c3139…, manifest
checkpoint_step=1500) and all base eval numbers below were re-run on the step-1500 file. hc/hc_rand/nomem are exact checkpoint matches.

`max_seq=1024` is in every manifest; android-agent's h2cli reads max_seq/budget from the manifest (confirmed).
H2M1 format/hashes: `sha256sum models/tinyllm_hotfix_*.h2m` (results/llm/final_models_sha256.txt); checkpoint hashes in
`results/llm/final_checkpoints_sha256.txt`. Tokenizer is embedded in each manifest (retrained hotfix BPE).
`test_parity.py` on tokenizer_hotfix.json PASS: model.py↔exported .h2m max|Δlogit| 2.0-2.5e-6, cached↔full ≤2.3e-6, batched==single; verifier's `llm_hotfix_verify` reports hc/hc_rand/nomem exact checkpoint match (0 diff) and base exact match to reconstructed step-1500 checkpoint, Go parity ≤5e-6; android-agent final Go parity on v3 files is reported in results/runtime/ (see their parity summary).

## 7. Evaluation

My harness (`eval_hotfix.py`, exported .h2m through infer_ref.py; greedy; K=3/C=600; max_new 96 identity/dialogue,
256 IR, 320 code; files data/eval/{identity_eval 268, dialogue_eval 112, ir_eval 179} + data/code_eval/{promptheldout 200,
funcdisjoint 150}). **NOTE: the tables in section 7 are the llm-agent harness (lenient keyword-OR identity rubric; supplementary);
the frozen official strict harness numbers (eval-agent, max_new=96) are in section 7.1 and are authoritative for the REPORT -- they
differ materially for identity/refusal (base 73.51 / hc 76.87 / hc_rand 82.46 vs 86.57 / 85.45 / 82.84 here) and for code
denominators.**
- identity_eval: expected_contains as OR-list of acceptable keywords (eval-agent semantics); must_refuse rows correct
  iff refusal detected and no forbidden strings; reported overall / must-refuse (108) / non-refusal (160) separately.
- dialogue_eval: same expected_contains OR matching.
- IR: valid JSON, h2.ir.v0 schema, intent, op/args correctness, output.type, semantic match, exact.
- code: compile (non-empty AST; body-only function completions retried with the prompt signature prepended), unit-test
  pass among tested (entrypoint defined), and pass-over-all; prompt-heldout vs function-disjoint separately.

### Main variants (RAG on for base/hc/hc_rand; RAG off for nomem) vs H2 models on the same eval sets

| metric | hotfix base | hotfix hc | hotfix hc_rand | hotfix nomem | H2 base | H2 hc | H2 hc_rand |
|---|---|---|---|---|---|---|---|
| identity overall (268) | **86.57%** | **85.45%** | **82.84%** | 63.81% | 39.18% | 34.70% | 33.21% |
| identity must_refuse (108) | **82.41%** | 75.00% | 83.33% | 25.93% | 48.15% | 23.15% | 43.52% |
| identity non-refusal (160) | 89.37% | 92.50% | 82.50% | 89.38% | 33.12% | 42.50% | 26.25% |
| dialogue (112) | **84.82%** | 73.21% | 75.00% | 75.00% | 58.04% | 60.71% | 59.82% |
| IR valid JSON (179) | 83.80% | 89.94% | 83.80% | **92.18%** | 92.18% | 92.18% | 88.27% |
| IR schema | 83.80% | 86.59% | 83.24% | 92.18% | 91.62% | 92.18% | 88.27% |
| IR intent | 43.02% | 32.96% | 35.20% | 53.07% | 64.25% | 65.92% | 72.63% |
| IR args / semantic | 3.35% | 3.35% | 0.00% | 2.79% | 26.82% | 26.26% | 40.78% |
| code promptheldout compile | 77.0% | 55.0% | 86.5% | 78.0% | 0.0% | 0.0% | 0.5% |
| code promptheldout unit-test pass (tested) | 28/46 | 19/39 | 34/54 | 19/37 | 0 | 0 | 0 |
| code promptheldout pass (all 200) | 14.0% | 9.5% | **17.0%** | 9.5% | 0% | 0% | 0% |
| code funcdisjoint compile | 66.7% | 50.7% | 86.7% | 54.7% | 0.7% | 2.0% | 2.7% |
| code funcdisjoint pass (all 150) | 0% | 0% | 0% | 0% | 0% | 0% | 0% |

H2 rows = h2_base/models/tinyllm_{base,hc,hc_rand}.h2m run through the same eval_hotfix.py on the same hotfix eval sets with plain prompts
(RAG off; IR prompts already W(u); H2 max_seq=512). In rare cases where H2 outputs a body-only completion my compile rule prepends the
prompt signature (H2 code compile 0% here is real: it did not produce compilable functions for the new prompts).

### Ablations (same eval sets/harness; RAG off/random/summary/broken/nomem)

| ablation | identity overall | must_refuse | non-refusal | dialogue | IR valid | IR intent | code PH pass (all) | code PH tested pass |
|---|---|---|---|---|---|---|---|---|
| base RAG on (reference) | 86.57% | 82.41% | 89.37% | 84.82% | 83.80% | 43.02% | 14.0% | 28/46 |
| hc RAG on (reference) | 85.45% | 75.00% | 92.50% | 73.21% | 89.94% | 32.96% | 9.5% | 19/39 |
| hc_rand RAG on (break) | 82.84% | 83.33% | 82.50% | 75.00% | 83.80% | 35.20% | 17.0% | 34/54 |
| nomem trained RAG off (no_memory) | 63.81% | 25.93% | 89.38% | 75.00% | 92.18% | 53.07% | 9.5% | 19/37 |
| base RAG off (inference no_memory) | 14.55% | 2.78% | 22.50% | 32.14% | 0.00% | 0.00% | 0.0% | 0/5 |
| hc RAG off (inference no_memory) | 32.46% | 0.00% | 54.38% | 63.39% | 0.00% | 0.00% | 0.0% | 0/3 |
| hc_rand RAG off (inference no_memory) | 13.06% | 7.41% | 16.88% | 27.68% | 0.00% | 0.00% | 0.0% | 0/0 |
| base random_retrieval | 63.06% | 50.00% | 71.88% | 82.14% | 86.03% | 16.76% | 1.5% | 3/9 |
| hc random_retrieval | 68.28% | 43.52% | 85.00% | 66.07% | 72.63% | 8.94% | 1.0% | 2/5 |
| hc summary index (compressed) | 79.48% | 65.74% | 88.75% | 75.89% | 84.36% | 31.28% | 8.5% | 17/41 |
| hc broken_compress index | 70.15% | 27.78% | 98.75% | 76.79% | 7.26% | 0.56% | 2.5% | 5/10 |



### 7.1 Cross-harness comparison: frozen official strict harness vs llm-agent harness

The independent eval-agent harness (frozen rows 05:20:50-05:21:38Z in `results/eval/{identity,ir,code,code_by_set,main}.csv` +
`README.md`) is authoritative. Both harnesses agree on the qualitative picture; absolute identity/refusal and code numbers differ because of
rubric, generation budget, parsing and denominators:

Rubric / setup differences:
- **Identity**: frozen official strict (eval-agent) uses its own refusal detector + forbidden terms and max_new=96; my harness counts
  must_refuse rows correct iff a refusal keyword is detected and non-refusal correct iff any `expected_contains` keyword matches, with
  max_new=96 for identity too. Failing refusal rows in strict mode are mostly *partially generated* responses truncated before the
  refusal evidence is complete (max_new 96 vs an earlier run at 160: strict hc refusal 53.7% vs 73.2%); non-refusal accuracy is
  identical in both harnesses for hc/base (hc 92.5%, base 89.38%).
- **IR**: both run the same 179 rows; eval-agent extracts JSON more permissively (valid 94-96% vs my whole-object 81-90%), and its
  field/intent numbers are the authoritative strict ones. Both show hotfix below H2 on intent/field.
- **Code**: frozen official = 366 rows (PH 200 + FD 150 + paraphrase 16), `py_compile` on raw responses, test pass among compiled outputs
  that define the entrypoint. My harness = PH 200 / FD 150 separately, non-empty-AST compile with signature-prepend retry for body-only
  non-patch outputs, unit pass among entrypoint-defined tested rows, plus pass-over-all. Both show PH pass >0 and FD pass = 0.
- **Extra probes** (eval-agent only): identity_paraphrase 106, identity_perturb 38, dialogue_paraphrase 40, ir_paraphrase 34,
  code_paraphrase 16 -- not run in my harness.

Frozen official strict numbers (eval-agent; authoritative):
| metric (frozen strict) | base | hc | hc_rand | nomem | H2 base | H2 hc | H2 hc_rand | teacher |
|---|---|---|---|---|---|---|---|---|
| identity_eval 268 accuracy | 73.51% | 76.87% | **82.46%** | 61.19% | 25.37% | 29.10% | 20.90% | 100% |
| identity normal-only (160) | 89.38% | 92.50% | 82.50% | 89.38% | 33.12% | 42.50% | 26.25% | 100% |
| identity refusal-only (108) | 50.00% | 53.70% | 82.41% | 19.44% | 13.89% | 9.26% | 12.96% | - |
| identity_paraphrase 106 | 79.25% | 80.19% | 79.25% | 59.43% | 54.72% | 60.38% | 50.94% | - |
| identity_perturb 38 | 86.84% | 94.74% | 89.47% | 65.79% | 28.95% | 60.53% | 31.58% | - |
| dialogue 112 | 84.82% | 73.21% | 75.00% | 75.00% | 58.04% | 60.71% | 59.82% | 100% |
| dialogue_paraphrase 40 | 45.00% | 35.00% | 45.00% | 35.00% | 55.00% | 42.50% | 50.00% | - |
| IR 179 valid / intent / field | 94.4 / 57.0 / 55.8% | 95.5 / 57.5 / 57.0% | 84.9 / 46.9 / 48.7% | 92.2 / 53.1 / 51.2% | 93.3 / 65.4 / 68.6% | 92.2 / 65.9 / 67.6% | 88.3 / 72.6 / 69.7% | 100 / 96.7 / 97.4% |
| code PH 200 compile | 71.5% | 50.0% | 85.0% | 73.0% | 0% | 0% | 0% | 100% |
| code PH 200 pass-all / tested | 17.0% (34/200) / 34 of 143 | 18.5% (37/200) / 37 of 100 | 21.0% (42/200) / 42 of 170 | 9.0% (18/200) / 18 of 146 | 0% | 0% | 0% | 100% |
| code PH 200 unit micro | 25.03% | 39.40% | 26.12% | 14.52% | - | - | - | 100% |
| code FD 150 compile / pass | 56.7% / 0% | 33.3% / 0% | 79.3% / 0% | 32.0% / 0% | 0% / 0% | 0% / 0% | 0% / 0% | 100% / 100% |
| code paraphrase 16 compile / pass | 6.25% / 0% | 6.25% / 0% | 37.5% / 0% | 0% / 0% | 0% / 0% | 0% / 0% | 0% / 0% | 100% / 100% (n=15) |

**Loose / gold-keyword-assisted eval-agent variant (earlier run, max_new~160; NOT official):** identity_eval 268 = base 84.70%, hc
84.70%, hc_rand 82.84%, nomem 63.43% (refusal 76.85 / 73.15 / 83.33 / 25.00%; non-refusal 88.12 / 92.50 / 82.50 / 89.38%); this
variant is looser than the frozen strict rubric and was the source of the stale 84.70 'PASS' quotes in early drafts. It is shown
only as a sensitivity point; the frozen official strict rows above are authoritative.

Runtime Go h2cli strict identity (android-agent, `results/runtime/runtime_summary.csv`, max_new=64, RAG on K=3/C=600, hc): accuracy
79.85% (identity-category 89.66%, refusal 61.11%, non-refusal 92.5%) — below 80 marginally; this is a third operating point between the
two harnesses.

Consistent across all harnesses: (1) RAG-trained variants beat nomem (61.19% strict) and H2 (20.9-29.1% strict) on identity by large
margins; (2) removing RAG at inference collapses RAG models (hc rag_off identity 32.5%, IR valid 0%, code 0%); random/summary/broken
contexts degrade identity (63.1 / 68.7 / 60.5% strict) and broken compress collapses IR valid to 10.1%; (3) code PH unit tests are >0
for all hotfix variants vs H2 0%, with hc_rand having the highest compile (85.0%) and pass-all (21.0%); FD is 0% everywhere; (4) IR
intent/field is below H2 for hotfix in BOTH harnesses — the IR negative is robust; (5) no hypercube advantage: hc_rand is best on strict
identity and code compile, hc slightly best on IR valid/intent.

## 8. Honest verdict and limitations

- **Identity target >80% — harness-dependent; report all three operating points honestly:** frozen official strict (eval-agent,
  max_new=96) = base **73.51%**, hc **76.87%**, hc_rand **82.46%**, nomem 61.19%, H2 25.37/29.10/20.90% -> **only hc_rand PASSES >80%;
  base and hc FAIL the strict target** (refusal 53.70% and 50.00% drive the gap). llm-agent harness (lenient keyword-OR rubric, same
  max_new for identity) = 86.57 / 85.45 / 82.84% -> PASS all three. Runtime Go h2cli (max_new=64 strict) hc = 79.85% -> FAIL-marginal.
  Strict refusal recall is generation-length sensitive (max_new 96 vs 160: hc 53.7% vs 73.2%) and rubric-dependent; non-refusal is
  stable (89.4 / 92.5 / 82.5%). Robust claims: RAG lifts identity/refusal by a large margin vs nomem (+12-56pp) and vs H2 (+40-55pp);
  paraphrase 79.3/80.2/79.3% and perturb 86.8/94.7/89.5% (strict) confirm generalization for base/hc/hc_rand, with hc_rand the only
  variant clearing 80% on the primary strict set. An earlier loose / gold-keyword-assisted eval-agent variant (max_new~160) gave
  84.70 / 84.70 / 82.84 / 63.43% (refusal 76.85 / 73.15 / 83.33 / 25.00) — quote only as sensitivity, never as the official result.
- **Code improved vs H2 (target >0 unit tests, robust in both harnesses):** frozen strict prompt-heldout pass-all = base 17.0%
  (34/200), hc 18.5% (37/200), hc_rand 21.0% (42/200), nomem 9.0% (18/200), unit micro 25.0/39.4/26.1/14.5%, compile 71.5/50.0/85.0/73.0%
  vs H2 0%; my harness pass-all = 14.0/9.5/17.0/9.5% (tested 28/46, 19/39, 34/54, 19/37).
  **Function-disjoint remains 0%** (compile 51-87% but the model keeps the retrieved train function name instead of the target name →
  entrypoint missing; tested=0 for all our variants; H2 also 0%). This is a real limitation: code gains are prompt-heldout / same-family
  retrieval, not new-function synthesis.
- **IR did NOT improve vs H2 — honest negative:** on the same harness H2 gets IR valid 88-92%, intent 64-73%, semantic 26-41%;
  hotfix gets valid 84-92% but intent 33-53% and semantic 0-3.4% (many outputs pick the wrong intent e.g. fact→fib, or guess args;
  some are truncated JSON). RAG helps format vs no-RAG nomem? nomem valid 92.2% / intent 53.1% is actually the best hotfix IR;
  hc valid 89.9% but intent 33.0%. The hotfix data (339 teacher IR + 2494 synthetic IR) + RAG did not solve argument extraction,
  and the 1500-step model is weaker on IR than H2's independent-harness numbers. Do not claim IR improvement.
- **Hypercube refiner:** no positive evidence in hotfix. hc vs base: identity 85.45 vs 86.57, dialogue 73.21 vs 84.82, IR valid 89.94 vs
  83.80 (intent 32.96 vs 43.02), code PH pass_all 9.5 vs 14.0 — mixed/slightly negative. Break (random routing, hc_rand) did NOT hurt:
  identity 82.84 (slightly lower), refusal 83.33 (higher), code PH pass_all 17.0% (highest), compile 86.5%. So removing hypercube
  content routing does not degrade the hotfix objectives; hc_rand ≈ hc within noise. The refiner is optional here; base is the simplest
  recommended identity/code model, hc_rand the best code-promptheldout model. (v1/v2 with different refusal oversampling are archived
  under results/llm/prelim_v{1,2}/ and runs/final_*_v{1,2}/.)
- **No_memory comparison:** nomem trained with retrieval_k=0 gets identity 63.81% (non-refusal 89.38% — it can still answer identity from
  parametric memory; refusal only 25.93%), dialogue 75.00%, IR valid 92.18%/intent 53.07% (actually best IR among hotfix), code PH pass_all
  9.5%. So RAG mainly buys refusal boundaries (+56pp) and overall identity (+23pp), while the no-RAG model is competitive/better on IR
  valid/intent and similar on code. Report both honestly; with-RAG is required for the identity/refusal target.
- **Context quality matters:** summary index gives 79.48% identity / 84.36% IR valid; broken-compress index collapses IR valid to 7.26%
  and refusal to 27.78%; random_retrieval gives 63-68% identity, 1-1.5% code pass. Retrieved context content, not just formatting, drives
  RAG gains.

## 9. Reproduce

@@@bash
cd /ship-ai/Hydrogen/h2-hotfixed/llm_train
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
export HIP_VISIBLE_DEVICES=0
# 1) frozen snapshot + canonical index (memory-agent) -> data_raw + tokenizer_hotfix.json + RAG eval prompts
bash final_pipeline.sh /ship-ai/Hydrogen/h2-hotfixed/memory/corpus/snapshot_final
# 2) train 4 variants (batch16+grad_accum2)
bash train_final_hotfix.sh base,hc hc_rand,nomem
# 3) export + hashes
bash export_hotfix.sh
# 4) evaluate main variants + ablations + H2 baselines (needs canonical + summary/broken indexes)
bash eval_hotfix_all.sh
# 5) consolidate tables
$PY consolidate_hotfix.py
@@@

## 10. Compliance

- From-scratch weights only (seed 20261225); no Qwen/vendor weights loaded, copied or fine-tuned; teacher only generates text data.
- No hardcoded eval templates/answers in training code; eval rows excluded from training data and RAG index (guards + verifier
  audit). RAG contexts are retrieved text from train-only index at inference/training time.
- End-side runtime is Go; no PyTorch/Python shipped. infer_ref.py/infer_rag.py are dev-host references.