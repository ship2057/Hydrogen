# H5-O — clean-room decoder / free-chat language model

> **H5-O v2 is the final model.** It is a NEW 4,937,920-parameter, 3-layer decoder trained **from scratch** (no H3/H4 weights, no H3-Lite checkpoint reuse). It is an H2M1 `.h2m` readable by the unmodified H3 Go runtime (`h2cli`).

## Deliverable

| item | value |
|---|---|
| final model | `/ship-ai/Hydrogen/h5/o/h5_o.h2m` (host 192.168.2.201) and `/home/ship-2057/dsh-space/tai/H5/o/h5_o.h2m` (local) |
| file sha256 | `879299980c847f61005335daecdb3e017266c1c78004e12c7ea7fd9fde3516c0` |
| bytes | 19,799,190 |
| content sha256 (header+manifest+weights, trailer) | `d89326de43491930bf508d13bb016cf3213fe3831dae88e7ccecb42a35d4b7fd` |
| weights sha256 | `9a87be43e0e0fdaa08851f4ba8762971d158c2352e1581135549e444bd366a40` |
| params | 4,937,920 (backbone; refiner_params 0) |
| architecture | 3 layers, d_model 320, 4 heads, head_dim 80, ffn 832, RoPE theta 10000, RMSNorm, SwiGLU, tied embeddings, no refiner, max_seq 1024 |
| vocab / tokenizer | 4096, byte-BPE `tokenizer_hotfix3.json` (sha256 `3be2e6ef...`, embedded in manifest) |
| format | H2M1 (same header/manifest/tensor layout as H3-Lite); model_name `h5_o_v2`, variant `h5_o_chat_from_scratch`, family `Hydrogen-H5-O-tinyllm` |
| v1 comparison model | `H5/o/h5_o_v1.h2m`, sha256 `abca23e354a7ad460a5aab1817074ed3430306a9b8606d13954c1edb92fbe9da` (kept for comparison only) |

## Clean-room provenance (new weights only)

- Training initialized from random init: `init_from = ""`; `runs/h5_o_s1/init.pt` sha256 `1d00c221...` differs from H3-Lite `runs/h3_lite_v2/init.pt` sha256 `99485784...`.
- No H3/H4 checkpoint, weight, refiner, or LoRA is loaded anywhere in the H5-O training or export path (`models/` is not imported; `export_h5o.py` loads only the H5-O checkpoint and tokenizer).
- H3 components reused: **training/inference code** (`train_trial.py`, `model.py`, `tokenizer.py`, `rag.py`, `infer_ref.py`), **tokenizer**, **H3 identity/dialogue/IR rows as DATA**, **read-only RAG index** for retrieval and eval, and the **unmodified H3 Go runtime**. No H3-Lite weights are used at inference, as teacher, or as fallback.
- H5-O is not a distillation of H3-Lite. Fresh teacher chat rows come from the host Qwen servers (ports 21533 Qwen3-30B-A3B, 21530 Qwen2.5-7B); H3 identity/dialogue/IR rows come from `h3/llm_train/data_raw`.

## Data (H5-O new mix)

Built by `train/build_data.py` -> `data/train.jsonl` (sha256 `084b25cc...`), `data/val.jsonl` (sha256 `c02e0c95...`), stats in `data/build_stats.json`.

| task | train | val | source / prompt format |
|---|---|---|---|
| identity | 3,281 | 185 | H3 data_raw rows, RAG prompt (hits from H3 row) |
| dialogue | 382 | 40 | H3 data_raw rows, RAG prompt |
| ir | 4,533 | 120 | H3 data_raw rows, RAG prompt |
| chat (NEW) | 700 | 77 | fresh Qwen-teacher rows; 350 train RAG-augmented (H3 train index top-3, C=600) + 350 plain; 682 zh / 18 en |
| **total** | **8,896** | **422** | |

Chat categories (train): advice 284, emotion 179, smalltalk 95, thanks 41, greeting 33, capability 28, clarify 26, identity 14. Generation scripts: `train/gen_chat.py`, `train/gen_chat2.py`; 450 + 329 rows kept; prompts overlapping held-out eval prompts (exact or normalized common substring >= 8 chars) were dropped (7 / 361 batch2 prompts dropped) to avoid eval contamination; the chat prompt pool itself is template/topic-generated, responses are Qwen teacher outputs.

## Training (final v2: `runs/h5_o_s2`)

- Config `train/config_h5_o_s2.json`: from scratch, 1600 steps, batch_size 16 x grad_accum 2, lr 1e-3 -> 1e-4 cosine, warmup 120, weight_decay 0.1, grad_clip 1, bf16, seed 20261227, max_seq 1024, retrieval_k 3 / retrieval_chars 600.
- Task mix (12,000 samples/epoch): identity 17%, dialogue 30%, chat 18%, IR 35%; `identity_short_only=true`; no code/memory/long_context rows.
- Result: 1600/1600 steps, 8,772,175 tokens seen, 33.3 s on R9700. Val loss history (step: loss): 200: 3.8678, 400: 3.2412, 600: 2.9295, 800: 2.7761, 1000: 2.7335, 1200: 2.7113, 1400: **2.6895 (lowest observed)**, 1600: 2.7088 (final). With early_stop disabled, `best.pt` is the final step-1600 checkpoint (val_loss 2.7088); train loss at step 1600 = 0.5296.
- v1 (`runs/h5_o_s1`, sha `abca23e3...`): same arch, 1600 steps, seed 20261226, mix 16/18/28/38 identity/dialogue/chat/IR, val_loss 2.6211, 53.1 s; kept as comparison.
- v3 (discarded): first launch OOM on the shared GPU; bs8/ga4 retry trained only 4.55M tokens in 1600 steps and reached val_loss 2.9210, clearly worse; not exported as a candidate.

## Go runtime verification (final v2)

- `h2cli -selfcheck -llm-model h5_o.h2m -json`: **ok=true, checks 17/17**, model_load, header, trailer sha, file sha, weights sha, finite weights, param count 4,937,920, config, tokenizer, engine_build all pass (`results/go_selfcheck.json`).
- Greedy parity Go `h2cli` vs Python `infer_ref.py` (CPU): **5/5 exact text matches** (prompts: 你是谁呀 / 今天好累，不想动 / 推荐一部好看的电影吧 / 谢谢你 / 请介绍一下你自己; prompts without RAG; `results/go_ref_parity.json`).
- Chat samples are generated through the unmodified Go runtime (`results/chat_samples_rag.json`, `results/chat_samples_plain.json`; script `train/run_chat_samples.py`, threads 8, greedy, max_new 160).

## Evaluation — existing H3 harness, same data/rubric/index

Setup: copied H3 `eval/scripts` and ran them with `HOTFIX_ROOT` pointing at `H5/o/evalroot` where H3 `data/`, `eval/data/`, `memory/index`, `llm_train` are read-only symlinks; only new variants (`h5_o_*`) were added to `VARIANTS`. Same held-out eval sets, same rubric, same RAG index (`h2_hotfixed3_rag_raw.h2mi`, K=3, C=600), greedy, max_new identity 96 / dialogue 160 / IR 256. H3-Lite was re-run through the same copy for direct comparison. Full outputs: `eval/final/` (v2), `eval/v1/` (v1 + H3-Lite rerun).

| metric (RAG on) | H5-O v2 **final** | H5-O v1 | H3-Lite rerun |
|---|---|---|---|
| dialogue accuracy (112) | **54.46%** | 50.89% | 65.18% |
| dialogue_paraphrase (40) | **60.00%** | 67.50% | 47.50% |
| identity accuracy (268) | **83.58%** | 82.09% | 86.19% |
| identity_paraphrase (106) | **79.25%** | 81.13% | 82.08% |
| identity_perturb (38) | **86.84%** | 81.58% | 89.47% |
| dialogue false-refusal rate | **9.38%** | 20.31% | 9.38% |
| IR valid JSON (179) | **94.41%** | 96.65% | 92.74% |
| IR intent acc | **82.68%** | 85.47% | 78.77% |
| IR ops acc | **84.92%** | 87.71% | 81.01% |
| IR field acc (micro) | **66.84%** | 69.07% | 72.74% |
| IR exact IR acc | **11.17%** | 10.61% | 36.31% |
| IR_paraphrase valid JSON (34) | **88.24%** | 97.06% | 91.18% |
| IR_paraphrase intent acc | **64.71%** | 79.41% | 67.65% |

v2 category breakdown (RAG on): dialogue clarify 65.00%, emotion 28.57%, greeting 63.64%, smalltalk 53.57%, thanks 78.57%; identity boundary 82.29%, identity 75.86%, provenance 91.78%, refusal 100.0%. Identity refusal_rate 84.26% (must-refuse subset), dialogue false_refusal 9.38%.

RAG-off (plain prompt) is **not usable**: v2 dialogue 30.36%, identity 3.73%, identity_paraphrase 10.38%, IR valid 6.70%. The model was trained mostly with the H3 RAG prompt template; the APK/runtime should pass the H3 RAG index (`-mem-index ... -context-hits 3 -context-chars 600`).

## Honest quality assessment

- **What it can do:** short, in-character Chinese/English replies on greetings/thanks, capability/boundary questions, and some short advice, especially with RAG on. It passes H3 IR-gate levels on valid JSON / intent (94.41% / 82.68%, above H3-Lite rerun 92.74% / 78.77%) and its identity score (83.58%) is close to H3-Lite (86.19%).
- **What it cannot do well:** free multi-turn chat is weak. Dialogue accuracy (54.46%) is **below H3-Lite (65.18%)**; emotion (28.57%), smalltalk (53.57%) and clarify (65.00%) are the weak categories. Replies are often short, sometimes repetitive/ungrammatical, and can degrade or loop on open-ended prompts (see `results/chat_samples_rag.json`: e.g. clarify/emotion samples loop; movie/smalltalk samples are incoherent). Exact IR match is low (11.17% vs 36.31% H3-Lite) even though valid-JSON/intent are high. Plain-prompt (RAG-off) behavior is poor.
- **Decode note:** runtime `-repetition-penalty 1.15` (optionally `-no-repeat-ngram 4`) breaks repetition loops without changing the model (e.g. the clarify sample becomes shorter and stops looping), but it does not make replies factually/semantically strong. Not enabled by default in the sample JSON (greedy r=1.0, matching H3 eval).
- **Not claimed:** general assistant, factuality, long context, code, memory, 3-seed robustness. This is a single-seed (20261227) tiny 4.9M decoder trained for 1600 steps (33 s). H5-O is an output-head/decoder prototype; no H5-S state conditioning is wired into it yet. H5 full (H5-R/M/S/O closed loop) is not built.

## Files

- `h5_o.h2m` — final H5-O v2 (sha `87929998...`); `h5_o_v1.h2m` — v1 comparison; `h5_o_v2.h2m` — duplicate of final
- `README.md` (this file), `H5_O_RESULTS.md` (short results sheet)
- `train/` — `train_trial.py`, `model.py`, `tokenizer.py`, `rag.py`, `infer_ref.py`, `export_h5o.py`, `gen_chat.py`, `gen_chat2.py`, `build_data.py`, `run_chat_samples.py`, configs `config_h5_o_s{1,2,3}.json`
- `data/` — `train.jsonl`, `val.jsonl`, `chat_train.jsonl`, `chat_val.jsonl`, `chat_gen_stats.json`, `chat_gen2_stats.json`, `build_stats.json`
- `runs/h5_o_s1`, `runs/h5_o_s2` (host: `runs/`), `logs/` — training logs, metrics
- `results/` — `metrics_h5_o_s2.json`, `train_log_h5_o_s2.csv`, `chat_samples_rag.json`, `chat_samples_plain.json`, `go_ref_parity.json`, `go_selfcheck.json`
- `eval/final/` — H3-harness results for v2 (main.csv, identity*.csv, ir*.csv, manifest.json, run_eval.log); `eval/v1/` — v1 + H3-Lite rerun results
- `evalroot/` (host only) — H3 eval harness copy with read-only symlinks and added variants; `eval/results*`, `eval/preds` on host

## Reproduce (host 192.168.2.201)

```bash
cd /ship-ai/Hydrogen/h5/o/train
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
python3 build_data.py
HIP_VISIBLE_DEVICES=0 $PY train_trial.py --config config_h5_o_s2.json --out /ship-ai/Hydrogen/h5/o/runs/h5_o_s2
$PY export_h5o.py --ckpt /ship-ai/Hydrogen/h5/o/runs/h5_o_s2/best.pt --tokenizer tokenizer_hotfix3.json --out /ship-ai/Hydrogen/h5/o/h5_o.h2m --name h5_o_v2
# Go verification / samples
/ship-ai/Hydrogen/h3/infer/bin/h2cli-linux-amd64 -selfcheck -llm-model /ship-ai/Hydrogen/h5/o/h5_o.h2m -json
python3 /ship-ai/Hydrogen/h5/o/train/run_chat_samples.py --model /ship-ai/Hydrogen/h5/o/h5_o.h2m --out /ship-ai/Hydrogen/h5/o/results/chat_samples_rag.json --rag on
# H3 harness eval
cd /ship-ai/Hydrogen/h5/o/evalroot && HOTFIX_ROOT=$PWD P3_INCLUDE_V4=0 HIP_VISIBLE_DEVICES=0 \
  /ship-ai/rongqing/shared/pyenv-vllm/bin/python eval/scripts/run_eval_h3.py --variants h5_o_v2_rag,h5_o_v2_rag_off --infer always --skip-image --skip-readme --out-dir /ship-ai/Hydrogen/h5/o/eval/results_v2
```

## APK / runtime notes

- Load `h5_o.h2m` with the existing H3 Go `h2cli`/Android runtime; no new runtime or format is needed.
- Use RAG on: `-mem-index h2_hotfixed3_rag_raw.h2mi -context-hits 3 -context-chars 600`; greedy; `-max-new 160` (96 for identity, 256 for IR).
- Prompt text is plain UTF-8; RAG template is the H3 default: `Context:\n{context}\n\nQuestion: {prompt}\nAnswer:`.

