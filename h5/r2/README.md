# Hydrogen H5-R v2 — clean-room pointer-generator seq2seq router

> **H5 from zero.** H5-R v2 is a **new 839,553-parameter pointer-generator Transformer seq2seq router** trained from random initialization on **new synthetic data (2,097,152 train routes; 9 held-out eval splits)**. **No H3/H4 weights are loaded or used.** It maps natural-language prompts to H5-S v2 semantic task dicts: `count_char` and `register` (register-machine / mod-16 arithmetic). It never emits the answer; H5-S v2 computes and verifies it.

Host: `192.168.2.204` (AMD Radeon AI PRO R9700, ROCm torch 2.14.1), remote `/ship-ai/Hydrogen/h5/r2/`; local copy `/home/ship-2057/dsh-space/tai/H5/r2/`.

## 1. What changed vs H5-R v1
- v1 routed only fixed K=4, 4-register English programs (718k params) and had 87.8% novel-phrasing exact.
- v2 adds **(a) `count_char`** (bilingual EN/ZH natural-language prompts -> `count_char|text|target`, H5-S v2 counts chars), **(b) `register` with 8 registers, K=1..16, ops set/add/xor/sub, values mod 16**, and **(c) arithmetic-expression prompts** (mod-16 sequential expressions -> `register` tasks with `init=[0]*8`, R0 accumulator).
- v2 adds a **pointer/copy head** (copy content chars `c:x` and values `n:k` directly from the prompt). Without it, plain seq2seq produced boilerplate but failed to copy arbitrary content (see ablation).
- New data: **2,097,152 routes** per train set (non-augmented and augmented), 1536 count outer templates + 192 register + 44 arithmetic training templates, bilingual paraphrases, unseen word orders, distractor contexts, 9 held-out splits, leakage-audited.

## 2. Interface (H5-R v2 -> H5-S v2)
H5-R emits a **semantic task dict**; H5-S v2 tokenizes internally. Output token strings (128-symbol output vocab):
```
count_char: count_char|strawberry|r
            [T_COUNT=3, SEP=5, chars..., SEP=5, target_char, EOS=2]
register  : register|init=0,0,0,0,0,0,0,0|program=[0,0,7;1,0,5]
            [T_REG=4, 8 x VALUE tokens, SEP=5, (OP,REG,VALUE) x K, EOS=2]
```
- `count_char` dict: `{'task':'count_char','text':str,'target':str}` (text 1..32 printable ASCII except `|`, target 1 char).
- `register` dict: `{'task':'register','init':[8 ints 0..15],'program':[[op,reg,arg],...]}` with ops `0=set,1=add,2=xor,3=sub`, `reg 0..7`, `arg 0..15`, `K 1..16`; H5-S v2 returns `registers[8]`, `answer=registers[0]`, `verified`. Arithmetic prompts emit the same `register` task (init all zero, R0 accumulator).
- Constrained greedy decoding via a route state machine (`h5r_v2_core.allowed_next`): legal token sets per prefix, text <=32, K<=16, EOS only at valid ends. Max source 256 tokens, max target 64 tokens.
- H5-S v2 runtime used: `/ship-ai/Hydrogen/h5/s2/h5s_v2_core.py`, `load_model()` + batched `forward_char`/`forward_reg` (same path as `execute()`; cross-checked against `execute()` on every split, 0 mismatches). **Final E2E checkpoint: `/ship-ai/Hydrogen/h5/s2/results/h5s_v2_seed20261219.pt` (seed1 10.24M full ckpt, sha256 `89e00c291e97d10f3a63432b7cc21db06d625921929e04671c21abfbff215608`; h5s-v2 eval n=2048: char in-dist 100.00%, len21-32 100.00%, register K4/K8 100%, K16 all-8 99.90%, IR top K16 86.33%)**; copied to `results/h5s_v2_final_seed20261219.pt`. Preliminary e2e used r1 (`3c36600e...`) and r2 (`e7b024e4...`); final numbers below are from `results/h5r_v2_e2e_final.json`. H5-S v2 seeds 2/3 completed later (each 10.24M); seed 20261219 remained the best overall (3-seed report: `H5/s2/H5S_V2_RESULTS.md`), so this E2E was not rerun.

## 3. Architecture
- New seq2seq Transformer: encoder 2 layers, decoder 2 layers, d=128, nhead=4, FFN=256, dropout 0.05, GELU, pre-norm, tied? no; **839,553 params** (~3.4 MB checkpoint).
- Source vocab 544 (word tokens for boilerplate + C/K chars + numeric tokens 0..99); output vocab 128 (PAD/BOS/EOS, T_COUNT, T_REG, SEP, 94 printable chars except `|`, 16 values, 4 ops, 8 regs).
- **Pointer-generator**: decoder hidden `h` and encoder memory `m`; copy scores `q(h)·k(m)/sqrt(128)` with additive projection and pad mask; `p_gen = sigmoid(gen_gate([h, ctx]))`; final log-prob `logaddexp(log_softmax(gen) + log p_gen, log(copy_probs + 1e-12) + log(1-p_gen))`, where `copy_probs` scatter-adds attention mass into output ids using `COPY_MAP` (`c:<char> -> OUT_CHAR`, `n:<k 0..15> -> VALUE:k`).
- Full math/manifest for Java port: `export_weights.py` -> `results/h5r_v2_weights.bin` + `h5r_v2_manifest.json` + `h5r_v2_refs.json`.

## 4. Data (new, synthetic, clean-room)
- **Train sets**: `data/` = 2,097,152 routes (count 943,382 / register 880,598 / arith 273,172), seed 20261220; `data_aug/` = 2,097,152 routes (942,296 / 881,469 / 273,387), seed 20261221, with count augmentation: 22% of count routes use random letter strings or length 21..32 texts (train-only; 45% of those long, rest random words/phrases/digits).
- **Templates**: count_char: 48 base question frames (24 EN + 24 ZH) x 8 prefixes x 4 suffixes = **1,536 train outer templates** (incl. distractor contexts; heldout: 1,152 template combos, 256 paraphrase frames, 384 novel-order frames, 1,344 heldout-distractor frames). Register: **192 train outer templates** (128 EN + 64 ZH; init formats x connectors x prefixes x suffixes), 48 heldout template combos, 22 paraphrase, 32 novel word-order templates, 28 heldout-distractor. Arithmetic: 44 train expression templates (EN/ZH), 20 heldout expression templates, 16 distractor variants. Total train outer templates = **1,772**.
- Text pools: 150 train words (letters/digits/spaces, len 4..20) + 176 heldout words/pseudo-words; count target present ~72% / absent ~28%; register 8 regs, K 1..16 with 1..8 weighted 2x; bilingual EN/ZH count prompts and EN/ZH register/arith prompts; distractor contexts (unrelated sentences with no target answer).
- **Eval splits** (seed 20261220; never used for training; prompt collisions with all 2,097,152 train hashes avoided by resampling; n=4096/split except K=16 split n=2048):
  `seen` (train templates, fresh instances), `test_templates` (unseen combinations of seen components), `test_paraphrase` (held-out question/init/connector/arith wordings), `test_novel_phrasing` (unseen clause word orders, seen words/chars), `test_distractor` (unseen distractor contexts), `test_unseen_words` (count_char, text words never in training), `test_long_text` (count_char, text length 21..32), `test_arith_expr` (held-out arithmetic expression templates), `test_register_k16` (register K=16).
- **Leakage audit** (`audit_checks.py` -> `results/leakage_audit.json`): 0 eval/train prompt collisions on all 9 splits; 0 count-answer numeric tokens in prompts (count target answer never in input); 0 identity/refusal strings in 80k sampled train + all eval prompts; 0 UNK tokens in eval prompts; 0 template overlaps for heldout sets; register/arith prompts contain only init/ops, never final registers. Word-level OOV only in heldout paraphrase (`step`) and heldout arith wordings (char-level 0 OOV).
- Special prompt audit: `单词 strawberry 里面有几个字母 r?` -> `count_char|strawberry|r` (no collision with train).

## 5. Training
- Loss: teacher-forced CE over route tokens (PAD ignored); no answer supervision; no H3/H4 weights; AdamW lr 1.5e-3, betas (0.9,0.98), weight decay 0.01, cosine schedule (warmup 200, min lr frac 0.03), grad clip 1.0, batch 512, **4096 steps = 2,097,152 sampled routes per run**, family-balanced batches (30% count / 70% register+arith), K curriculum for first 1200 steps (85% K<=8).
- Runs:
  - `h5r_v2_d128_seed20261219.pt`: seed 20261219, non-augmented data, 4096 steps, 1738 s (shared R9700).
  - `h5r_v2_d128_aug_seed20261220.pt`: seed 20261220, augmented data, 4096 steps, 1923 s (paused ~6 min to share GPU; includes step snapshots every 512).
  - d=256 / 3rd seed: not run (GPU contention + time budget); limits below.

## 6. Results
All numbers below are n=4096 per split (K=16 split n=2048), eval seed 20261220. Route exact = parsed route dict equals ground truth (init+program exact / text+target exact). E2E = H5-R -> H5-S v2 (`ckpt_seed20261219_r2.pt`), answer exact (registers[0] for register; count for count_char) against exact simulator. H5-S v2 receives parsed dicts from H5-R (not GT).

### 6.1 Route exact (final augmented seed2 4096 vs non-aug seed1 4096)
| split | aug4096 route | seed1-4096 route | aug4096 by family (count/register/arith) | seed1 by family |
|---|---|---|---|---|
| seen | **0.9917** | 0.9653 | 0.9975 / 0.9856 / 1.0000 | 0.9785 / 0.9486 / 1.0000 |
| test_templates | **0.9387** | 0.8962 | 0.9964 / 0.8656 / 1.0000 | 0.9825 / 0.7847 / 1.0000 |
| test_paraphrase | **0.6973** | 0.5825 | 0.9817 / 0.5472 / 0.1960 | 0.9510 / 0.3418 / 0.0769 |
| test_novel_phrasing | **0.6624** | 0.5278 | 0.9706 / 0.4931 / 0.1910 | 0.8331 / 0.3579 / 0.0685 |
| test_distractor | **0.6191** | 0.6089 | 0.6575 / 0.7723 / 0.0019 | 0.7853 / 0.6080 / 0.0037 |
| test_unseen_words (count) | **0.9880** | 0.1143 | 0.9880 / - / - | 0.1143 / - / - |
| test_long_text 21-32 (count) | **0.9114** | 0.0000 | 0.9114 / - / - | 0.0000 / - / - |
| test_arith_expr (heldout wordings) | **0.1782** | 0.0576 | - / - / 0.1782 | - / - / 0.0576 |
| test_register_k16 | **0.8501** | 0.5659 | - / 0.8501 / - | - / 0.5659 / - |

Intermediate aug step-2048: seen 0.9553, templates 0.9045, paraphrase 0.6169, novel 0.5894, distractor 0.5608, unseen 0.9468, long 0.6863, arith_expr 0.0308, k16 0.4458 (full table in `results/h5r_v2_e2e_r2.json`).

### 6.2 End-to-end H5-R -> H5-S v2 (aug4096; oracle = GT route -> H5-S v2; route off = no task; random = random train route of same task family)
| split | routed E2E | oracle H5-S v2 | route off | route random | routed E2E by family (count/register/arith) | all-8-regs routed / oracle (register) |
|---|---|---|---|---|---|---|
| seen | **0.9990** | 1.0000 | 0.0000 | 0.1958 | 1.0000 / 0.9981 / 1.0000 | 0.9891 / 1.0000 |
| test_templates | **0.9849** | 0.9998 | 0.0000 | 0.2363 | 0.9990 / 0.9675 / 0.9971 | 0.8974 / 0.9995 |
| test_paraphrase | **0.8796** | 1.0000 | 0.0000 | 0.2354 | 0.9914 / 0.9197 / 0.3755 | 0.5089 / 1.0000 |
| test_novel_phrasing | **0.8381** | 1.0000 | 0.0000 | 0.2239 | 0.9856 / 0.8366 / 0.3640 | 0.4553 / 1.0000 |
| test_distractor | **0.8132** | 1.0000 | 0.0000 | 0.2441 | 0.8743 / 0.9531 / 0.1599 | 0.6285 / 1.0000 |
| test_unseen_words | **0.9973** | 1.0000 | 0.0000 | 0.5007 | 0.9973 / - / - | - |
| test_long_text | **0.9878** | 1.0000 | 0.0000 | 0.3455 | 0.9878 / - / - | - |
| test_arith_expr | **0.3491** | 0.9988 | 0.0000 | 0.0601 | - / - / 0.3491 | 0.2393 / 0.9988 |
| test_register_k16 | **0.9629** | 1.0000 | 0.0000 | 0.0669 | - / 0.9629 / - | 0.8521 / 1.0000 |

Seed1 non-aug routed E2E (final ckpt): seen 0.9919, templates 0.9727, paraphrase 0.8213, novel 0.7378, distractor 0.8025, unseen 0.7910, long 0.4595, arith_expr 0.1836, k16 0.8804 (all-reg k16 0.5776). Oracle H5-S v2 is 0.9988-1.0000 on every split; routing is the bottleneck.

### 6.3 `count_char` (headline)
- Special prompt **`单词 strawberry 里面有几个字母 r?`** -> route `count_char|strawberry|r` **exact; E2E answer 3 / verified true** (aug4096 and seed1; all seeds). EN paraphrase, CN paraphrase, quoted form also exact+E2E.
- aug4096 count_char route exact: seen **99.75%**, templates **99.64%**, paraphrase **98.17%**, novel word orders **97.06%**, distractor **65.75%**, unseen words **98.80%**, long text (21-32 chars) **91.14%**.
- aug4096 count_char E2E (H5-S v2 r2): seen **100.0%**, templates **99.90%**, paraphrase **99.14%**, novel **98.56%**, distractor **87.43%**, unseen words **99.73%**, long text **98.78%** (oracle 100.0% for all count splits).
- Count-only diagnostic (pointer copy head, 1000 steps, n=128 eval): seen route exact 90.6%, templates 89.1%; without pointer head 1.6% / 0.0% (see ablation).
- Known limitation: unquoted text words that coincide with boilerplate word vocab (e.g. `banana`, `letter`) can be mis-copied; quoting the word (`"banana"`) forces char-level tokenization and works. `单词 banana 里面有几个字母 z?` routes to `count_char|z?|z` (wrong) and is reported as a failed special prompt; `mango`/`strawberry`/quoted strings work.

### 6.4 Arithmetic / register
- Arithmetic-expression subset (train templates, init=[0]*8, K 2..6): seen route **100%**, templates **100%**, E2E seen **100%**, templates **99.4%**; oracle H5-S v2 arithmetic E2E 99.8%. Examples: `Compute the result modulo 16: start with 7, then add 5.` -> `register|init=0*8|program=[0,0,7;1,0,5]` -> H5-S v2 answer 12; `初始时 R0=7，其他寄存器都是 0。依次执行：加上 5。求 R0 的值（模 16）。` -> same route -> 12.
- Held-out arithmetic wordings (`test_arith_expr`, unseen templates/op sequences): route **17.8%** (aug4096) / 5.8% (seed1); E2E 34.9% / 18.3% (coincidental answer matches lift E2E; oracle 99.8%). Unseen (format, K, op-sequence) combinations are NOT reliably generalized; use train-distribution wording for demos. `从 7 开始，加上 5，所有操作按模 16 计算。` is outside the training combos and routes with init `[0,7,0,...]` (wrong) — replaced in refs by verified `arith_zh_k2_demo`.
- Register route by K (aug4096, seen): K1-4 **100%**, K5-8 **100%**, K9-15 **97.55%**, K16 **85.44%**; dedicated K16 split route **85.01%**, E2E answer **96.29%**, all-8-registers **85.11%** (oracle 99.90% / 100%). init values copied 100% exact; program exact 98.78%; K length exact 99.64%.
- Register heldout: templates (new combos seen components) 86.6% route / 96.8% E2E; paraphrase (unseen connectors/arith wordings) 54.7% route / 92.0% E2E; novel word orders 49.3% route / 83.7% E2E; distractor 77.2% route / 95.3% E2E. Weakest: CN/EN novel clause styles and heldout arithmetic wordings (op/arg reorder errors).

### 6.5 Ablations
- **Route off** (no task / H5-S v2 abstains): **0.0000** E2E on every split; route exact 0.
- **Route random** (random train route, same task family): E2E 0.1958 (seen), 0.2363 (templates), 0.2354 (paraphrase), 0.2239 (novel), 0.2441 (distractor), 0.5007 (unseen words), 0.3455 (long text), 0.0601 (arith_expr), 0.0669 (K16) — chance-level; routed E2E is 0.81-1.00.
- **Oracle route -> H5-S v2**: 0.9988-1.0000 answer exact on all splits; all-8-registers 0.9988-1.000 (register). Thus full-pipeline errors are router errors, and H5-S v2 is not the bottleneck.
- **Copy head off (no pointer)**: plain seq2seq (same d=128/2+2) at 1024 mixed steps had route exact ~0.0 seen / 0.004 templates; count-only plain at 1000 steps: 1.6% seen / 0% templates vs pointer count-only 90.6% / 89.1% at 1000 steps. The pointer/copy head is essential for arbitrary content copying.
- **Augmentation (seed1 non-aug vs aug4096)**: unseen-word route 11.4% -> 98.8%; long-text 0.0% -> 91.1%; novel 52.8% -> 66.2%; templates 89.6% -> 93.9%; seen 96.5% -> 99.2%; register paraphrase 34.2% -> 54.7%. Augmentation strongly helps char_content/length OOD; register heldout wordings remain hard in both.
- **K scaling**: K<=8 solved (99-100% route, 99-100% E2E answer); K9-15 ~90-98%; K16 85% route / 96.3% E2E answer / 85.2% all-regs (aug4096).
- H5-S v2 executor ablations (from h5s-v2, r1): full char 99.90 in-dist / 97.66 long; state_zero etc. ~0%; our E2E uses the supplied checkpoint and cross-checks batched inference vs `execute()` (0 mismatches).

### 6.6 Special prompts
| prompt | route | route exact | E2E |
|---|---|---|---|
| 单词 strawberry 里面有几个字母 r? | count_char|strawberry|r | true | true (3) |
| How many times does the letter r appear in the word strawberry? | count_char|strawberry|r | true | true (3) |
| 单词 strawberry 中有多少个字母 r？ | count_char|strawberry|r | true | true (3) |
| Count the occurrences of "r" in "strawberry". | count_char|strawberry|r | true | true (3) |
| 单词 banana 里面有几个字母 z? | count_char|z?|z | false | false (known vocab-collision limit; quoted "banana" works) |

## 7. Limits / what is NOT built
- **Not open-domain NL**: synthetic closed-template grammar with known words/chars; not free chat; no real-user corpus. Source vocabulary is fixed (544); OOV handled only via char-token fallback for ASCII; non-ASCII OOV -> UNK.
- **Register paraphrase/novel and held-out arithmetic wordings are not solved**: route 18-70%; unseen (format,K,op-sequence) combos misroute; K16 85%; CN novel styles weakest. Count is strong (97-99.9% except distractor 65.8% / long 91.1%).
- **Distractor count** route is only 65.8% (aug4096; seed1 78.5%): augmented long/random training slightly reduce distractor robustness; E2E distractor count 87.4%.
- **Boilerplate-conflicting content words** (unquoted banana/letter/etc.) fail due to word-vocab tokenization; quote them.
- **No IR route** built in H5-R v2 (H5-S v2 IR was pending; lead marked IR 'if time'); only count_char and register/arith. No direct-answer baseline for v2 (v1 had one); no H5-M/RAG involved.
- **d=256 and 3rd seed not trained** (GPU shared with H5-S v2 training; time budget). Results are per-seed; 2 configs (non-aug seed1, aug seed2); no 3-seed mean±std for v2. K=16/arith_expr splits n=2048/4096.
- **H5-S v2 final full ckpt** seed1 (10.24M, sha 89e00c29...) was used for final E2E (`results/h5r_v2_e2e_final.json`; oracle 99.88-100%). H5-S v2 seeds 2/3 completed later; seed1 remained the best overall, so no rerun was needed. Cached routes in `results/pred_cache/` let any new H5-S v2 ckpt be re-evaluated in ~1 min.
- Training source truncation max 256 tokens (~0.04% train routes); H5-S v2 is capped at text<=32, K<=16.

## 8. Files (remote `/ship-ai/Hydrogen/h5/r2/` and local `H5/r2/`)
- `data_gen_v2.py` — template banks (count/register/arith), tokenizer, route encode/decode, train shard generator, eval splits, collision-free eval; `--mode selfcheck|gen_train|gen_eval`, `--augment`.
- `h5r_v2_core.py` — H5RSeq2Seq (2+2, pointer-generator), route state machine, constrained decode.
- `train_h5r_v2.py` — balanced-family training, K curriculum, periodic snapshots, eval.
- `eval_h5r_v2.py` — route exact, by-family/by-K/field metrics, H5-R->H5-S v2 batched e2e, oracle/route-off/random ablations, prediction cache.
- `audit_checks.py`, `export_weights.py`, `summarize_results.py`, `run_all.sh`; diagnostic scripts `diag_learn.py`, `test_family.py`, `test_single.py`, `test_count.py`.
- `data/` — `shard_000..015.npz` + `train_manifest.json` (2,097,152 routes), `eval_*.json` (9 splits + special), `train_hashes` inside shards; `data_aug/` similarly (not synced locally to save space; regenerate with `--augment`).
- `results/` — `h5r_v2_d128_seed20261219.pt/.json` (sha256 f480aeb9...), `h5r_v2_d128_aug_seed20261220.pt/.json` (sha256 899c5a45...) + snapshots `_step512..3584.pt`, route eval `h5r_v2_route_eval.json`, e2e `h5r_v2_e2e_r1.json`, `h5r_v2_e2e_r2.json`, `h5r_v2_e2e_r1_seed2.json`, **`h5r_v2_e2e_final.json`** (H5-S v2 final seed1 10.24M), `h5s_v2_final_seed20261219.pt` (copy, sha 89e00c29...), `eval_h5s_v2_seed20261219.json`, `leakage_audit.json`, `pred_cache/`.
- `results/h5r_v2_weights.bin` (3,358,212 B, sha256 `3ce23fe72bbfad4c242e4273e2e8a7c8a88097a41acca0dbef0eaecb74f9b4c7`), `h5r_v2_manifest.json`, `h5r_v2_refs.json` — primary export (aug4096) for Java/APK port; `h5r_v2_early_*` = earlier step-2048 export.
- `logs/` — train logs (`train2_d128_*.log`), route/e2e logs, audit, copy/no-copy diagnostics.

## 9. Reproduce
```bash
cd /ship-ai/Hydrogen/h5/r2
PY=/ship-ai/comfyui/venv/bin/python
$PY data_gen_v2.py --mode selfcheck
$PY data_gen_v2.py --mode gen_train --out_dir data --total 2097152 --shards 16 --workers 16 --seed 20261220
$PY data_gen_v2.py --mode gen_train --out_dir data_aug --total 2097152 --shards 16 --workers 16 --seed 20261221 --augment
$PY data_gen_v2.py --mode gen_eval --out_dir data --n 4096 --seed 20261220
$PY audit_checks.py --data_dir data --aug_dir data_aug --out results/leakage_audit.json
$PY train_h5r_v2.py --seed 20261219 --steps 4096 --batch 512 --lr 1.5e-3 --count_frac 0.30 --k_curriculum_steps 1200 --dropout 0.05 --eval_every 512 --eval_n 192 --save_every 512 --out results/h5r_v2_d128_seed20261219.pt
$PY train_h5r_v2.py --data_dir data_aug --seed 20261220 --steps 4096 --batch 512 --lr 1.5e-3 --count_frac 0.30 --k_curriculum_steps 1200 --dropout 0.05 --eval_every 512 --eval_n 192 --save_every 512 --out results/h5r_v2_d128_aug_seed20261220.pt
$PY eval_h5r_v2.py --ckpt results/h5r_v2_d128_seed20261219.pt --ckpt results/h5r_v2_d128_aug_seed20261220_step2048.pt --ckpt results/h5r_v2_d128_aug_seed20261220.pt --eval_dir data --batch 512 --h5s_dir /ship-ai/Hydrogen/h5/s2 --h5s_ckpt /ship-ai/Hydrogen/h5/s2/results/ckpt_seed20261219_r2.pt --out results/h5r_v2_e2e_r2.json
$PY export_weights.py --ckpt results/h5r_v2_d128_aug_seed20261220.pt --out_prefix results/h5r_v2 --device cpu
```
`run_all.sh` records the same commands (set `H5S_CKPT` for the final H5-S v2 checkpoint).

## 10. Verdict
- H5-R v2 is a **working, new, clean-room router** for two H5-S v2 task families: count_char (strong, bilingual, unseen words/long texts) and register/arith (strong on seen/heldout-template combos and K<=8, weaker on K16, unseen paraphrase/novel wordings, and unseen arithmetic wordings).
- End-to-end with H5-S v2 r2: **99.9% seen / 98.5% templates / 99.7% unseen words / 98.8% long text**; paraphrase/novel 88.0%/83.8%; arithmetic heldout wordings and K16 are the main router-limited regimes. Route-off = 0, random ~chance, oracle ~100%.
- No H3/H4 weights, no poweroff, no git operations; host left on. H5-S v2 3 seeds are complete; d=256 and a 3rd router seed remain as follow-ups.
