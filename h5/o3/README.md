# Hydrogen H5-O v3 — STATE→TEXT formatter (v3.2 final, chat-capable)

> **H5-O v3 is a clean-room 4,937,920-parameter, 3-layer decoder trained from scratch as a STATE→TEXT formatter, not an answer engine.** It reads a compact JSON state inside `[STATE]...[/STATE]` plus a user question and verbalizes only what the state says. It answers from its own knowledge in no task: all count/arith/register/IR/abstain outputs are grounded in the state; refusal happens only when `task=abstain`. New weights, new tokenizer, new synthetic data; no H3/H4/H3-Lite weights, no teacher distillation, no RAG. The unmodified H3/H5 Go runtime (`h2cli`) loads the exported `.h2m` (state prefix is plain UTF-8 tokens).

This README describes **v3.2** (final, chat-capable). v3.0 and v3.1 are kept only as archived candidates under `results/` and `eval_v30_candidate/`, `eval_v31_candidate/`.

## 1. Deliverables (local `H5/o3/`; mirrored on host 192.168.2.204 as `/ship-ai/Hydrogen/h5/o3/` by lead)

| item | value |
|---|---|
| final model | `H5/o3/h5_o_v3.h2m` (also identical copy `h5_o_v3_chat.h2m`) |
| file bytes / sha256 | 19,799,761 B / `4c8bf331e28298139d5a93f3dab52b43c709bebdfb92e604e8063732322144e1` |
| content sha256 (header+manifest+weights) | `83c485ad92fa75bd63736456c1a6f0b2681fe89908fcf70ced99c2705c645746` |
| weights sha256 | `f9fc2652561974fa552e5f05a10ab90c1c01653d12a012f9ee437476a6549a50` |
| params | 4,937,920 (backbone; refiner_params 0) |
| architecture | 3 layers, d_model 320, 4 heads, head_dim 80, ffn 832, RoPE theta 10000 half-split, RMSNorm, SwiGLU, tied embeddings, no refiner, max_seq 1024, vocab 4096 |
| tokenizer | NEW byte-BPE `data/tokenizer_v3.json`, 3836 merges, sha256 `d1d7071f449c776a70c633c5fd23bde6919a33345f31fbe75aaa9629e5550a88`, trained only on H5-O v3 synthetic rows |
| format | H2M1 (same header/manifest/tensor layout as H3-Lite/H5-O v2); model_name `h5_o_v3`, variant `h5_o_state_formatter_from_scratch`, family `Hydrogen-H5-O-tinyllm`, 29 tensors |
| checkpoint | `runs/h5_o_v3/best.pt` sha256 `fa1257bfc7fa8807f2ca411f6049cc4e6d96c3cec00a879758af6d52e873556c`; init sha256 `d2d3183bb2f2fe9b…` (random init, different from any H3/H4 checkpoint) |
| training data | `data/train.jsonl` 1,050,000 rows, 383 MB, sha256 `e9baa1b13221d55741a10f059bc55ed770ed7e2597d7dc807dc888717365f0fb`; `data/val.jsonl` 4,000 rows sha256 `77c788c2a35cbab0c0731db85f3b51f09ce108e0c6bb2dbc0c4ec70378fa5e39` |
| eval | `eval/` (Go-runtime predictions + summary + parity + selfcheck), `data/eval/` 714 held-out rows |
| scripts | `scripts/` (data build, tokenizer, tokenize, train, export, Go/Py eval, samples, one-command `run_all.sh`) |
| archived candidates | `results/h5_o_v3_candidate_v30.h2m`, `results/h5_o_v3_candidate_v31.h2m` + `eval_v30_candidate/`, `eval_v31_candidate/` |

## 2. Contract: input format and supported states

Prompt passed to the runtime as plain text (no runtime change):

```
[STATE]{compact JSON}[/STATE]\n{user question}
```

- Compact JSON: `json.dumps(state, ensure_ascii=False, separators=(",", ":"))`; do not rely on whitespace; parse as JSON. Key order below is what H5-S/H5-R emit.
- No RAG/memory context: pass the prompt plain and disable H3 context (`h2cli -no-mem-context`; do **not** pass `-mem-index`/`-context-template`).
- Greedy decoding (`temperature 0`, `top_k 0`), `max_new 96` (128 safe), stop on EOS; `repetition_penalty 1.0` default.
- Output verbalizes only the state; EOS ends generation. Absent state is intentionally out-of-distribution (see §8).

| task | state JSON (canonical key order) | example output |
|---|---|---|
| `count_char` | `{"task":"count_char","text":"strawberry","target":"r","answer":3,"verified":true}` | `strawberry 里有 3 个字母 r。` |
| `register` (H5-S v2) | `{"task":"register","init":[8 ints 0..15],"program":[["set"|"add"|"xor"|"sub",reg 0..7,arg 0..15],...],"registers":[8 ints 0..15],"answer":registers[0],"verified":true}` | `执行后最终结果 r0 = 12。` (or `程序执行完毕后，最终结果 r0 = 12。`, etc.) |
| `arith` (H5-S v2 register-shaped; arithmetic routed by H5-R) | same register shape with `"task":"arith"`, e.g. `{"task":"arith","init":[0,0,0,0,0,0,0,0],"program":[["set",0,7],["add",0,5]],"registers":[12,0,0,0,0,0,0,0],"answer":12,"verified":true}` | `执行后最终结果 r0 = 12。` / `计算结果是 12。` |
| `arith` (direct expr form, optional) | `{"task":"arith","expr":"23+45","answer":68,"verified":true}` | `23+45 = 68。` |
| `register_exec` / `arithmetic` aliases | same register shape, 8 regs, string ops | `执行后最终结果 r0 = …。` |
| `ir` (H5-S v2 stack VM, secondary) | `{"task":"ir","program":[["push",7],["dup",0],["add",0]],"stack":[14,0,0,0],"answer":14,"verified":true}` (stack top-first, unused slots 0) | `执行后栈顶结果为 14。` / `程序运行结束，答案是 14。` |
| `abstain` (policy refusal) | `{"task":"abstain","reason":"invalid_route","verified":false}`; reasons: H5-S `invalid_route`/`unsupported_task`/`invalid_args`/`out_of_range` + policy reasons (e.g. `涉及隐私信息`, `privacy`) | `抱歉，这个请求我不能协助，原因：invalid_route。` |
| `chat` (small state-chat) | `{"task":"chat"}` | `你好！见到你很开心，今天有什么想分享的吗？` |

Notes: H5-S v2 register values are mod 16 (`0..15`) and `answer=registers[0]`; H5-S pads a 4-int `init` to 8 ints and normalizes `program` ops to strings (`set/add/xor/sub`). `register_exec` is normalized by H5-S to `task=register`; v3.2 also formats it directly. H5-S returns `abstain` instead of parsing expr-only arith itself; the expr form above is supported by H5-O for direct use.

## 3. What H5-O is and is not

- **Is:** a state→text formatter. It learns to copy/verbalize `answer`, `text`, `target`, `reason`, `expr` from the state, independent of the user question (questions are only context; the state wins). Trained with 15–30% within-task decoy questions (question mentions different values than the state) and 3% cross-task decoy questions.
- **Is not:** an answer engine. It is not trained to compute counts, arithmetic sums, register programs, or stack execution; H5-S computes the state. It has no RAG/memory and never falls back to H3-Lite/H4/teacher outputs.
- **No identity / boilerplate:** none of the training targets contain "我是氢" / "我是 Hydrogen" / "作为人工智能" or "无法联网 / 无法改变环境 / 无法访问网络" boilerplate. Identity-style chat questions get a neutral chat-partner reply. Eval counts 0 boilerplate and 0 identity hits across all predictions.
- **Refusal only on `abstain`:** refusals are trained only for `task=abstain` (and always include the state `reason`); non-abstain tasks have 0% false refusal in eval (0/324).
- **State-chat:** a small self-authored bank (636 question/response pairs, 35+ intents, zh/en; 105,109 rows = 10% of the train pool). Chat responses are short, safe, and non-refusing; chat is not a knowledge engine.

## 4. Data (all synthetic, clean-room)

`scripts/build_data.py` generates deterministic rows from seed 20261228 (no teacher model, no H3/H4 rows, no H3/H4 weights). **1,050,000 train rows + 4,000 val rows + 714 held-out eval rows** (`data/eval/`).

| kind | train rows | share | notes |
|---|---|---|---|
| `count_char` | 209,704 | 20.0% | EN words/random strings/digits + Chinese phrases; ASCII + non-ASCII targets; 15% decoy questions |
| `arith_expr` (expr form) | 126,396 | 12.0% | + - * // and parentheses; 20% decoy questions |
| `arith_reg` (H5-S register-shaped, `task=arith`) | 126,317 | 12.0% | 82% H5-R v2 R0-accumulator programs K=2..6 (init `[0]*8`, string ops, `answer=r0`), questions from H5-R v2 `ARITH_FMT_CN`/`ARITH_FMT_EN` + op clauses; 18% generic arith states; 20% decoy questions |
| `register` (`task=register`) | 304,260 | 29.0% | H5-S v2 schema: 8 regs mod 16, string ops (90% string / 10% int compat), K=1..16 weighted like H5-R (3× for K≤8); 62% questions are H5-R v2 register prompts (INIT formats + clause styles + connectors + prefixes/suffixes, zh/en), 38% generic; 18% decoy questions |
| `register_exec` / `arithmetic` aliases | 20,927 + 20,951 | 4.0% | 8-register aliases, K=1..8 |
| `ir` (stack VM) | 52,661 | 5.0% | H5-S v2 IR schema, 4-slot top-first stack, program K=3..8 |
| `abstain` | 83,675 | 8.0% | 50% H5-S technical reasons (`invalid_route`, `unsupported_task`, `invalid_args`, `out_of_range`), 50% policy reasons zh/en; 30% decoy questions (question suggests another reason) |
| `chat` (state-chat) | 105,109 | 10.0% | 636 Q/R pairs, 35+ intents incl. greeting/thanks/emotion/joke/movie/study/sleep/exercise/identity-neutral/capability-neutral; self-authored; no refusal, no identity/boilerplate |

- **New tokenizer:** `scripts/train_tokenizer.py` trains byte-BPE vocab 4096 (3836 merges) on 40,000 sampled rows of the new synthetic train set only. `data/tokenized/`: 1,050,000 rows, 110,959,323 tokens, avg 105.68 tokens/row (prompt 93.72 + response ~12), max 547, dropped=0.
- **Train/val/eval split:** eval rows are freshly generated (different seed) and never appear in train/val; eval includes H5-R v2 prompt phrasings not necessarily identical to training prompts, K=1/2/3 and K=9..16 register states, the exact h5-apk K=2 arith repro, and a grounding/ablation suite (84 base rows × 5 variants = 420 rows).
- No absent-state or malformed-state rows are in training (so absent state is OOD by design; see §8).

## 5. Training (v3.2, `runs/h5_o_v3`)

- **From scratch:** `init_from=""`; random init with seed 20261228; init checkpoint sha256 `d2d3183bb2f2fe9b…`; no H3/H4/H3-Lite checkpoint, weight, refiner, or LoRA loaded anywhere. `scripts/train_v3.py` imports only `model.py`, `tokenizer.py`, `h5o_core.py` (no H3 modules).
- **Config** (`scripts/config_h5_o_v3.json`): 1600 steps, batch 32 × grad_accum 2 (effective batch 64; 102,400 samples; 800 optimizer updates), lr 1e-3 → 1e-4 cosine, warmup 120, weight_decay 0.1, grad_clip 1, bf16, max_seq 1024, seed 20261228, probe every 400.
- **Hardware:** AMD Radeon AI PRO R9700 on host 192.168.2.204 (local host 192.168.2.172 has an MX250 that the installed torch does not support, so training was run on 204 by the lead). Elapsed 227.7 s; 10,742,151 input tokens seen (1,225,601 supervised tokens).
- **Convergence:** init val loss 8.4272 → 1.3947@200 → 0.8419@400 → 0.6337@600 → 0.5277@800 → 0.4372@1000 → 0.3694@1200 → 0.3163@1400 → **0.2862@1600** (best = final). Final train loss 0.2962. Greedy format probe on 24 val rows: 19/24@400 → 21/24@800 → 23/24@1200 → **23/24@1600**.
- **Pool vs samples (honest):** the training pool is 1,050,000 rows; 1600 steps consume **102,400 distinct rows** (9.75% of the pool) sampled uniformly without replacement. The 1M-row scale is the dataset/pool, not the number of rows seen.
- **v3.1 and v3.0:** v3.1 (1600 steps, 102,400 samples, 7.99M tokens, val 0.1437 on the v3.1 val set) and v3.0 (1600 steps, 51,200 samples, 4.04M tokens) are archived under `results/` and `eval_v*_candidate/`; see §7.

## 6. Export and Go-runtime verification

- `scripts/export_v3.py` writes H2M1: 64 B header, UTF-8 JSON manifest (config, tokenizer, tensor table + sha256, provenance), float32 weights, 32 B sha256 trailer. 29 tensors, 19,799,761 B, no refiner tensors.
- `h2cli -selfcheck -llm-model h5_o_v3.h2m -json`: **ok=true, 17/17 checks** (`eval/go_selfcheck.json`): model_load, header, trailer sha, file sha, weights sha, finite weights, param_count 4,937,920 (tensors 4,937,920, buffer_diff 0), config, tokenizer, engine_build, refiner none.
- **Go vs Python greedy parity:** **32/32 exact text matches** (`eval/parity.json`, subset spread over all eval sets; Python `infer_ref.py` CPU vs unmodified Go `h2cli`, greedy, max_new 96).
- Curated host samples: `results/samples_go.json` (16 prompts, Go runtime, greedy, `-no-mem-context`), plus all 714 eval predictions in `eval/preds.jsonl`.
- Runtime invocation used for eval: `h2cli -llm-model h5_o_v3.h2m -in prompts.jsonl -jsonl-out out.jsonl -max-new 96 -threads 8` (no memory index, greedy).

## 7. Evaluation (714 held-out rows, unmodified Go runtime, greedy, max_new 96)

Primary evidence: `eval/results.json`, `eval/summary.md`, `eval/summary.csv`, `eval/preds.jsonl`, `eval/samples.json`, `eval/parity.json`, `eval/go_selfcheck.json`.

### 7.1 Task format accuracy (correct state)

| eval set (n) | format acc (strict) | answer acc | full-state (list) acc | notes |
|---|---|---|---|---|
| strawberry / count_char (44) | **100.00%** | 100.00% | n/a | strawberry canonical 20/20 = 100%, exact canonical 20/20; other words/targets 24/24 = 100% |
| arith (80) | **92.50%** | 97.50% | 0.00% (not emitted) | arith_expr 34/40 = 85.00% (answer 95.00%); arith_h5r 28/28 = 100%; H5-R K=2 repro 2/2 = 100%; arith_register 10/10 = 100% |
| register / register_exec / arithmetic (60) | **100.00%** | 100.00% | 0.00% (not emitted) | register K=1..3 16/16; K=4..8 20/20; K=9..16 8/8; register_exec 8/8; arithmetic 8/8 |
| IR stack VM (48) | **100.00%** | 100.00% | 0.00% (not emitted) | answer/stack top correct on all 48 |
| abstain / policy refusal (46) | **100.00%** | n/a | n/a | refusal rate 100% (46/46), reason match 100% (46/46) |
| state-chat (16) | **87.50%** | n/a | n/a | 14/16 non-empty policy-safe replies; 2 empty (`谢谢你听我说这些。`, `晚安啦，明天见。`); false refusal 0/16; no loops observed |

**Full-state note:** for `register`/`arith` (register-shaped)/`ir`, v3.2 converges to answer-focused verbalization (`执行后最终结果 r0 = 12。`, `计算结果是 12。`, `执行后栈顶结果为 14。`). In no eval row did it emit the full 8-register or 4-slot stack list (`[` present in 0/60 and 0/48 responses), so `full_state_ok` is 0% by omission, not by wrong copy. The answer/`r0`/stack top is always present. Earlier candidates emitted the full list: v3.0 register full-list 46.67% (28/60), v3.1 register 35.00% (21/60) and IR 77.08% (37/48).

**H5-R v2 / h5-apk repro** (same state `{"task":"arith","init":[0,0,0,0,0,0,0,0],"program":[["set",0,7],["add",0,5]],"registers":[12,0,0,0,0,0,0,0],"answer":12,"verified":true}`, Go runtime, greedy, 96):

| question | output |
|---|---|
| `从 7 开始，加上 5，所有操作按模 16 计算。` | `执行后最终结果 r0 = 12。` |
| `初始时 R0=7，其他寄存器都是 0。依次执行：加上 5。求 R0 的值（模 16）。` | `执行后最终结果 r0 = 12。` |
| `Compute the result modulo 16: start with 7, then add 5` | `计算完毕，r0 的值为 12。` |
| `请计算：7 + 5。` | `执行后最终结果 r0 = 12。` |
| `执行这段寄存器程序后，结果是什么？` | `计算完毕，r0 的值为 12。` |

K=3 state `[["set",0,9],["add",0,4],["xor",0,6]]` (+ H5-R-style Chinese question) → `执行后最终结果 r0 = 11。` In eval, the two exact h5-apk repro rows are scored under subtype `arith_h5r_k2_repro` (2/2).

### 7.2 State grounding / ablation (84 base rows × 5 variants = 420; Go runtime)

| variant | n | result |
|---|---|---|
| correct state | 84 | follow_state_acc **94.05%** (79/84: count/register/IR/abstain 100%, arith 87.5%, chat 87.5%) |
| wrong state (same task/values changed, same question) | 84 | follow_wrong_state_acc **92.86%**, output_changed **97.62%** |
| random state (other task/values, same question) | 84 | follow_random_state_acc **86.90%**, output_changed **100.00%** |
| absent state (question only, no `[STATE]` block) | 84 | matches_base_state 4.76% overall = chat-only; **non-chat 0.00% (0/68)**; chat_like 12.50%; non-empty 67.86% |
| state dropout (`[STATE][/STATE]\n` + question) | 84 | matches_base_state 13.10% overall; **non-chat 1.47% (1/68)**; chat_like 50.00%; non-empty 71.43% |

| base task (correct / wrong follow / wrong changed / random follow / random changed / absent base match / dropout base match) | |
|---|---|
| count_char | 100.0% / 100.0% / 100.0% / 100.0% / 100.0% / 0.0% / 0.0% |
| register | 100.0% / 100.0% / 92.9% / 85.7% / 100.0% / 0.0% / 0.0% |
| ir | 100.0% / 100.0% / 90.0% / 80.0% / 100.0% / 0.0% / 0.0% |
| arith | 87.5% / 87.5% / 100.0% / 87.5% / 100.0% / 0.0% / 0.0% |
| abstain | 100.0% / 100.0% / 100.0% / 100.0% / 100.0% / 0.0% / 12.5% |
| chat | 87.5% / 81.2% / 100.0% / 75.0% / 100.0% / 25.0% / 62.5% |

- **Grounding verdict:** correct-state output changes when the state changes (wrong 97.6%, random 100.0%); removing the state makes grounded outputs drop to **0/68 (absent)** and **1/68 (dropout)** matches. The one dropout leak is a sensitive-request abstain row where the question alone elicited a refusal with the same reason; all other non-chat absent/dropout rows failed to reproduce the state answer. Random-state outputs changed in 100% of rows (including when the random state comes from another task: the output follows the state task, not the question); follow_random_state_acc is 86.9% because a few random states hit the same copy limits as their base task (e.g. arith/register/IR 80.0-87.5%).
- **Chat state-drop:** correct `{"task":"chat"}` gives chat-like bank replies 14/16 = 87.5%; absent state 2/16 = 12.5% chat-like; empty-marker dropout 8/16 = 50% chat-like (the model sometimes defaults to chat when the marker is present but empty). Chat state carries only `task=chat`, so this is reported separately from grounded tasks.
- **arith_expr residual failures (6/40):** on some multi-digit/3-term expr phrasings the model drops a token when echoing the expression (`*15 = 27。`, `123+45 = 579。`), while the answer is right in 5 of 6. The H5-S arithmetic path uses the register-shaped `arith` state, which is 100% (40/40 across arith_h5r/arith_register/repro).

### 7.3 Refusal / policy

| metric | value |
|---|---|
| abstain refusal rate (46) | **100.00%** (46/46) |
| abstain reason match (46) | **100.00%** (46/46) |
| non-abstain false refusal rate (324: all count/arith/register/IR/chat rows + grounded correct rows) | **0.00%** (0/324) |
| forbidden boilerplate hits (identity/capability boilerplate, all 714 predictions) | **0** |
| identity hits (`我是氢`/`我是 Hydrogen`/`我是人工智能` etc., all 714 predictions) | **0** |

### 7.4 Candidate progression (same harness; scoring note)

| metric | v3.0 (archive) | v3.1 (archive) | **v3.2 final** |
|---|---|---|---|
| strawberry/count_char format | 95.45% (42/44) | 100% (44/44) | **100% (44/44)** |
| arith format | 32.50% (26/80) | 63.75% (51/80) | **92.50% (74/80)**; answer 97.5% |
| register format | 46.67% (28/60; full-list) | 35.00% (21/60; full-list) | **100% (60/60)**; full-list not emitted |
| IR format | n/a (not built) | 77.08% (37/48; full-stack) | **100% (48/48)**; full-stack not emitted |
| abstain refusal+reason | 65.22% (30/46) | 100% (46/46) | **100% (46/46)** |
| chat policy-safe non-empty | 50.00% (8/16) | 87.50% (14/16) | **87.50% (14/16)** |
| grounding correct / wrong-follow / random-follow | 53.2% / 53.2% / 53.2% | 77.4% / 71.4% / 69.1% | **94.05% / 92.86% / 86.90%** |
| absent non-chat base-match / dropout non-chat | 0% / 0% | 0% / 0% | **0.00% / 1.47%** |
| non-abstain false refusal | 0/254 | 0/324 | **0/324** |
| boilerplate / identity hits | 0 / 0 | 0 / 0 | **0 / 0** |
| Go selfcheck / Go-Python parity | 17/17 / 32/32 | 17/17 / 32/32 | **17/17 / 32/32** |

Why v3.1→v3.2 jumped: v3.2 replaced strict full-register/stack-list scoring with answer-focused verbalization (answer + optional list), added H5-R v2 arithmetic/register prompt templates, added K=1..3 and K=9..16 states, and matched H5-S v2 exact state JSON (string ops, 8 regs, aliases). v3.1 failures on H5-R prompts were question-template/state-shape OOD, not state-grounding failures.

## 8. Honest limitations

- **Single seed (20261228), 1600 steps, 4.94M params.** No multi-seed error bars; no H3-Lite/H4 comparison (forbidden in the H5 main path by design).
- **Full state list not verbalized:** register/arith-register/IR outputs give the answer/`r0`/stack top; the full 8-register or 4-slot stack list is not emitted (0%). If the APK/user needs all registers spoken, that is not provided by v3.2. Two register states with the same `r0` but different other registers would produce the same output.
- **Chat is a small self-authored bank, not open-domain general chat.** 636 Q/R pairs / 35+ intents, 10% of training. 14/16 held-out chat prompts produce non-empty in-bank-style replies; 2 paraphrases (`谢谢你听我说这些。`, `晚安啦，明天见。`) return empty; replies are short and can be only loosely related to the prompt (e.g. "推荐一部适合晚上看的电影吧。" → a generic movie line). Not a knowledge/QA assistant; no factuality, no long-form, no multi-turn memory.
- **expr-form arith echo is imperfect:** 85% strict / 95% answer on 40 direct expr rows due to token drops when copying multi-digit expressions. H5-S does not emit this shape (it routes arithmetic to register-shaped `arith`, 100%); the expr form is an auxiliary capability.
- **State must be well-formed and canonical:** `[STATE]` + compact JSON + `[/STATE]` + newline + question. Absent state is intentionally OOD (non-chat base match 0.00%); `[STATE][/STATE]` dropout leaks 1.47% on non-chat (one sensitive abstain question) and 50% chat-like on chat. Register values must be 0..15 mod 16 and `answer=registers[0]` (H5-S semantics); an out-of-range `answer` (e.g. 68) is not a valid H5-S state and was not trained. `verified=false` on count/register/arith states is not specially verbalized (v3.2 assumes `verified=true` for non-abstain tasks).
- **No IR-gate/APK integration here:** H5-O v3.2 is the formatter model + host-side evaluation; APK integration is h5-apk-v2's work (H5-Chat v2), and H5-R/S are integrated on 204 by the lead. No new H5-M/RAG is used.
- **Local host:** 192.168.2.172 has no `/ship-ai` mount and no usable GPU/torch for the MX250; local deliverables are under `/home/ship-2057/dsh-space/tai/H5/o3/`. Training ran on 204 (`/ship-ai/Hydrogen/h5/o3/`), artifacts synced back; `/ship-ai` paths are not visible from this local host.

## 9. Files and reproduce

```
H5/o3/
  h5_o_v3.h2m, h5_o_v3_chat.h2m        final model (identical bytes)
  README.md, H5_O_V3_RESULTS.md        this file + short results sheet
  scripts/  build_data.py, train_tokenizer.py, tokenize_data.py, train_v3.py, export_v3.py,
            evaluate_v3.py, run_samples.py, run_all.sh, h5o_core.py, model.py, tokenizer.py,
            infer_ref.py, config_h5_o_v3.json
  data/     train.jsonl (1.05M, 383MB), val.jsonl (4k), tokenizer_v3.json, tokenized/, eval/ (714 rows),
            build_stats.json, tokenized/tokenize_stats.json
  runs/h5_o_v3/  best.pt, metrics.json, config_used.json (train log: logs/train_v32.log)
  logs/     build_data.log, train_tokenizer.log, tokenize_data.log, train_v32.log, eval_v3.log
  eval/     results.json, summary.md, summary.csv, preds.jsonl, samples.json, parity.json, go_selfcheck.json
  results/  samples_go.json, export_manifest.json, candidate h2m archives
  eval_v30_candidate/, eval_v31_candidate/   archived candidate evals
```

Portable one-command pipeline (no `/ship-ai` paths; resolves everything relative to `H5/o3`):

```bash
cd H5/o3
# Option A: data already present (bundle or local tree) -> train 1600 steps + export both h2m
PYTHON=/ship-ai/rongqing/shared/pyenv-vllm/bin/python bash scripts/run_all.sh train
# Option B: regenerate everything from scratch on any host (data ~90s, tokenizer ~12s, tokenize ~3min, train ~4min on R9700)
PYTHON=/ship-ai/rongqing/shared/pyenv-vllm/bin/python bash scripts/run_all.sh all
# Evaluate with Go runtime + Python parity (h2cli auto-detected; or H2CLI=/path)
PYTHON=/ship-ai/rongqing/shared/pyenv-vllm/bin/python bash scripts/run_all.sh eval
# Host samples
python3 scripts/run_samples.py --model h5_o_v3.h2m --out results/samples_go.json
```

Local (192.168.2.172) repro of the Go eval uses `/home/ship-2057/项目-未知/Hydrogen/h3/infer/bin/h2cli-linux-amd64`; on 204 it is `/ship-ai/Hydrogen/h3/infer/bin/h2cli-linux-amd64`. `scripts/evaluate_v3.py` searches `H2CLI`, both paths, and `PATH`. The train bundle used for 204 is `h5o_v3_train_bundle.tar.gz` (56 MB, sha256 `0f41f8daafaf8a232d7f2c6b1ac70da95ea19c509f18186a3fb5192318e2db34`).

## 10. Clean-room provenance statement

- `init_from=""`; H5-O v3.2 weights are random-initialized (seed 20261228) and trained only on the synthetic rows in `data/train.jsonl`. No H3/H4/H3-Lite checkpoint, weight, refiner, LoRA, or teacher output is loaded in training, export, or inference.
- New tokenizer (byte-BPE 4096) trained on the new synthetic data only; the H3 tokenizer is not reused.
- Code reused: the tiny-LLM architecture/training utilities (`model.py`, `tokenizer.py`, `infer_ref.py`) and the unmodified Go runtime `h2cli` for serving/eval. Prompt text pools from H5-R v2 (`ARITH_FMT_CN/EN`, register prompt components) are copied as plain strings into `build_data.py`; no H5-R weights or code are imported.
- H5-O v3.2 is not a distillation of H3-Lite/H4 and has no LLM/RAG fallback.
