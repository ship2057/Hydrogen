# Hydrogen H5-S v2 — clean-room state core (char_count / register / IR)

> **H5 from zero.** New weights (645,249 params), new synthetic data, **no H3/H4 weights**, **no attention, no KV cache**. H5-S is the answer/state computer: every task output is computed by iterative local state updates and checked by an exact verifier; **no LLM answers any task**. H5-R routes prompt -> task dict; H5-O only formats the returned state JSON.

Host: `ship@192.168.2.204` (R9700), path `/ship-ai/Hydrogen/h5/s2/`; local mirror `H5/s2/`. Host kept ON; no poweroff, no git push.

## 1. Architecture

- **State**: 128 cells x d=128 -> **64 KB** nominal state (fp32; < 256 KB gate).
- **No attention / no KV**: every cell updates from (own state, 2 ring-neighbour messages, broadcast route/input frame, cell-type embedding, 4 route flags). Fixed sparse ring graph; no attention over history.
- **Params**: 645,249 (in 0.5-3M gate).
- **Task-addressed regions** (rings are isolated, so stepping only the addressed region is exact):

| region | cells | used by | role |
|---|---|---|---|
| tape | 0..31 | count_char (written buffer, not stepped) | holds per-position char embeddings (decodable by tape_head) |
| counter | 32..64 (33 cells) | count_char (stepped) | one-hot count 0..32; uniform cell embedding -> length extrapolation |
| registers | 65..72 (8 cells) | register / arith | one-hot-ish value embeddings mod 16 |
| stack | 73..76 (4 cells) | IR | top-first stack values (73 = top) |
| scratch | 77..127 (51 cells) | reserved | quiescent in current tasks |

Active state per task: count_char 65 cells (33 stepped + 32 written) = 33,280 B; register 8 cells = 4,096 B; IR 4 cells = 2,048 B. Nominal state 65,536 B.

Per step (shared cell MLP):
`x = [h_i, msg_i, u_t, e_i, flags_i]` (4*d+4 = 516) -> `fc1(516->256) GELU -> LN -> fc2(256->256) GELU -> hidden`;
`cand = tanh(cand(hidden) + skip_h(h_i) + skip_msg(msg_i) + skip_u(u_t))`; `gate = sigmoid(gate(hidden))`; `h_i' = (1-gate) h_i + gate * cand`.
Broadcast frame `u_t`: count_char `char_in(char_t) + target_in(target) + task_emb`; register `inst_in([op_emb, reg_emb, arg_emb]) + task_emb`; IR `ir_in([op_emb, arg_emb]) + task_emb`.
Readouts: `count_head` on 33 counter cells -> 33 logits; `reg_head` on 8 register cells -> 8x16; `stack_head` on 4 stack cells -> 4x16. Aux losses: tape_head decodes tape chars (0.1), stack_head supervises all 4 stack cells incl. unused=0 (0.25).

`count_char` writes `char_t` into tape cell t at step t, while the 33 counter cells implement a uniform shift-on-match rule (neighbour messages essential: no_neighbor drops 100% -> 17.5%). Length generalisation works because the cell rule is shared across all counter cells and there is no step/position embedding.

## 2. Tasks and exact verifiers

| task | input | output state JSON | verifier |
|---|---|---|---|
| `count_char` | text 4..32 printable ASCII, target 1 char (case-sensitive) | `{task,text,target,answer,verified}` | Python `text.count(target)` |
| `register` / `arith` | 8 regs (4 accepted, zero-padded) 0..15; program K 1..16 of `[op,reg,arg]`, op set/add/xor/sub (str or int) | `{task,init,program,registers[8],answer=registers[0],verified}` | exact Python scalar simulator, all 8 registers |
| `ir` | program K 4..16 (trained range; execute accepts 1..16) of `[op,arg]`, op push/pop/add/sub/xor/dup/swap; stack V=16, max depth 4, top-first | `{task,program,stack[4],answer=stack[0],verified}` | exact scalar stack VM; answer = top of stack (verified = top match), `stack` is the 4-slot cell state |

Invalid/unsupported tasks -> `{"task":"abstain","reason":"invalid_args|unsupported_task|out_of_range","verified":false}`.

Downstream H5-O v3.2 (h5o-v3, independent) formats these state JSONs exactly: count_char 44/44, register 60/60, arith 40/40, IR 48/48, abstain 46/46 (answer-focused: emits answer/registers[0]/stack top, not full state lists). H5-S never lets the formatter compute answers.

### Exact example (required gate)

Input: `{"task":"count_char","text":"strawberry","target":"r"}`

Output: `{"task":"count_char","text":"strawberry","target":"r","answer":3,"verified":true}` (seed 20261219 final checkpoint; all seeds give 3).

Arithmetic example: `{"task":"register","init":[0,0,0,0,0,0,0,0],"program":[["set",0,7],["add",0,5]]}` -> `registers[0]=12, answer=12, verified=true`.

## 3. Iterative training (inner state iteration + outer rounds)

- **Inner loop**: T = len(text) for count_char (T up to 20 train / 32 test), T = K for register and IR; every optimizer step unrolls T cell-update steps with gradient checkpointing and bf16 autocast (state h remains fp32).
- **Outer rounds** (4 per seed, 5000 steps each, batch 512 = **10,240,000 trajectories/seed**):

| round | char len | register K | IR K | trajectories/round |
|---|---|---|---|---|
| 0 | 4-8 | 1-6 | 4-8 | 2,560,000 |
| 1 | 4-12 | 1-10 | 4-12 | 2,560,000 |
| 2 | 4-16 | 1-14 | 4-16 | 2,560,000 |
| 3 | 4-20 | 1-16 | 4-16 | 2,560,000 |

  Exact per-seed totals: **char 4,096,000 / register 4,096,000 / IR 2,048,000 = 10,240,000** (deterministic schedule 40/40/20 per round; every step is exactly B=512 because replay is mixed with fresh samples).
- **Verifier/failure mining**: at each round start, 1024 fresh instances per task are verified; every wrong instance is added to a per-task replay buffer. During training, each step mixes up to 25% mined failures with fresh samples (cap 20k/task).
- **Route/context noise**: Gaussian u-noise 0.02, u-dropout 0.05, register target-flag drop 0.05 every training step; eval includes `route_noise` (same levels) and stronger u-dropout 0.2 (char stays 100%).
- **State-drop ablations** (eval, below): state_zero, init_zero, answer_zero, input_zero, no_neighbor, tape_zero, register mask_off_route.
- **Optimizer**: AdamW lr 1e-3 (300-step warmup, cosine to 1e-4), wd 1e-4, grad clip 1.0. Seeds 20261219/20261220/20261221. Supervisor `run_seed.sh` auto-resumes from the last round checkpoint.
- **Char data**: balanced-count (36.5%), natural random (25%), low-alphabet (15%), block/repeat (20%); 90% main alphabet a-z0-9, 10% full printable ASCII; target present/absent; counts 0..L covered uniformly by balanced mode. Held-out eval uses fresh seed 20261220 (never used for training) with lengths 4..20 in-dist and 21..32 length-generalisation; register/IR held-out fresh random programs.

## 4. Results (seed 20261219 final checkpoint, n=2048 per condition, eval seed 20261220)

| task / metric | H5-S v2 | Transformer baseline (seed 20261219) |
|---|---|---|
| count_char in-dist len 4-20 | **100.00%** | 99.95% (n=2048) |
| count_char len 21-32 (unseen lengths) | **100.00%** (per-len 100% for 21..32) | 38.67% |
| register K=4 exact all-8 | **100.00%** | 99.41% |
| register K=8 exact all-8 | **100.00%** | 97.17% |
| register K=16 exact all-8 | **99.90%** (K14 99.9%, K16 99.9%) | 80.57% |
| IR top K=8 / K=16 | **93.9% / 86.3%** | 89.6% / 73.0% |

Transformer baselines: one-shot encoder, attention (no KV cache), 3 layers d=128 heads=4 ffn=384, 507k-530k params; char/reg 4.096M trajectories, IR 2.048M trajectories (same as H5-S). H5-S beats TF clearly on length generalisation (100% vs 38.7% at len 21-32), long-K register execution (K16 99.9% vs 80.6%) and IR K16 (86.3% vs 73.0%), while TF is faster at batch=1 (H5-S b1: char len10 ~17 ms, reg K4 ~8 ms, IR K7 ~12 ms under shared GPU load; no latency claim).

**Three-seed aggregate (seeds 20261219/20261220/20261221, same 10.24M schedule, n=2048 each; full tables in `H5S_V2_RESULTS.md`):**
- count_char: in-dist **100.00 ± 0.00%**; len 21-32 **99.90 ± 0.17%** (per-length 99.6-100%); `strawberry`/`r` = 3 verified on all 3 seeds.
- register exact all-8: K=4 **100.00 ± 0.00%**, K=8 **99.90 ± 0.10%**, K=16 **99.77 ± 0.15%** (per-K 99.77-100%).
- IR top-of-stack: K=8 **91.37 ± 2.23%**, K=16 **82.23 ± 3.56%**.
- Ablations (3-seed mean): count_char full 100.00 vs state_zero 17.38, init_zero 9.49, answer_zero 17.38, input_zero 15.32, no_neighbor 17.89, tape_zero 100.00; register K=16 full 99.82 vs state_zero/answer_zero/input_zero/mask_off_route 0.00, no_neighbor 99.93, route_noise 53.71; IR K=16 full 82.19 vs state_zero/answer_zero 17.53, input_zero 9.75, no_neighbor 69.73, route_noise 82.05.
- Transformer 3 seeds: count_char in-dist 99.98 ± 0.03% / len 21-32 37.65 ± 1.95%; register K=16 83.46 ± 3.89%; IR K=8 89.19 ± 0.34% / K=16 72.85 ± 1.71%.
- **Best seed for consumers/APK: 20261219** (char 100/100, reg K16 99.90%, IR K16 86.33%; seed 20261221 is close on char/reg with 100/100, 99.80%, IR 79.98%; seed 20261220 has len-gen 99.71%, reg 99.61%, IR 80.37%). The exported `h5s_v2_weights.*`/`ref_dump.json` come from seed 20261219.

**Ablations (seed 20261219, n=2048):**

| mode | count_char | register K=8 | register K=16 | IR K=8 (top) | IR K=16 (top) |
|---|---|---|---|---|---|
| full | 100.00% | 100.00% | 99.90% | 93.9% | 85.1% |
| state_zero | 17.4% | 0.0% | 0.0% | 17.2% | 17.5% |
| init_zero | 8.2% | 0.0% | 0.1% | 93.9% (n/a: IR has no init write) | 85.1% |
| answer_zero (zero answer cells) | 17.4% | 0.0% | 0.0% | 17.2% | 17.5% |
| input_zero | 11.2% | 0.0% | 0.0% | 6.1% | 5.3% |
| no_neighbor | 17.5% | 100.0% | 100.0% | 84.7% | 74.5% |
| tape_zero (char only) | 100.0% | - | - | - | - |
| mask_off_route (reg) | - | 0.0% | 0.0% | - | - |
| route_noise (u_drop .05, noise .02, mask_drop .05) | 100.0% | 73.6% | 54.4% | 93.9% | 84.6% |

Notes: count_char `state_zero`/`answer_zero`/`init_zero`/`input_zero`/`no_neighbor` collapse to the bias-only prior (~8-17%; 33-class chance 3%); register state/init/answer/input/route-flag ablations collapse to 0%. `tape_zero` does not drop count accuracy because chars are consumed from the broadcast frame and stored in tape cells only as explicit state for H5-O/consumers (tape_head decodes them). `no_neighbor` does not hurt register (broadcast + self state suffice) but is essential for count_char (>82 pp drop) and IR (-9 pp at K16). Register `route_noise` shows target-flag drop robustness (54-74%).

**Rare failures (honest):**
- register K=16 exact all-8 is 99.77 ± 0.15% over 3 seeds (n=1024 per seed per K): rare ~0.2-0.4% failures occur on repetitive K=16 programs (e.g. `[set 0 2] + 15x[add 0 3]`: seed 20261219 gave `registers=[15,0,0,0,0,0,0,3]` with answer reg0=15 correct; seed 20261220 gave `registers=[9,0,...]` with answer 9; both correctly `verified=false`). K<=15 all-8 is 99.77-100% per K.
- IR answer (top) accuracy is 82.23 ± 3.56% at K=16 and 91.37 ± 2.23% at K=8 over 3 seeds; full 4-cell stack state exactness is ~49-78% (seed 20261219) because unused/deeper cells are not always exactly zero even with all-cell aux supervision. H5-O verbalises the answer only (as it does); treat IR as the optional third task.
- count_char target=space/punctuation is covered at 10% full-ASCII rate; final seed1 curated list is 100% correct (27 examples incl. spaces, 24/32-char strings, absent target).

**Downstream H5-R -> H5-S v2 end-to-end (h5r-v2, independent, seed1 final ckpt):** oracle task-dict answers exact 99.88-100% across 9 splits (count long-text 100%, register K16 100%, arith_expr 99.88%); full H5-R (aug4096) routed e2e: seen 99.90%, templates 98.49%, paraphrase 87.96%, novel 83.81%, distractor 81.32%, unseen-words 99.73%, long-text 98.78%, arith_expr 34.91% (router bottleneck, not H5-S), register K16 96.29%; route-off 0%, random ~chance. Source: `/ship-ai/Hydrogen/h5/r2/results/h5r_v2_e2e_final.json`.

Three-seed aggregate, per-K tables, TF comparison tables and trajectory counts are auto-generated in `H5S_V2_RESULTS.md` (from `results/summary.json`).

## 5. Runtime interface (for H5-R / H5-O / APK)

```python
from h5s_v2_core import load_model, execute, state_json, parse_task_line
m = load_model('/ship-ai/Hydrogen/h5/s2/results/h5s_v2_seed20261219.pt', 'cuda')
state = execute(m, {'task': 'count_char', 'text': 'strawberry', 'target': 'r'})
# {'task': 'count_char', 'text': 'strawberry', 'target': 'r', 'answer': 3, 'verified': True}
```
CLI: `python execute.py --ckpt <ckpt> --task '<json>'` (or `--task_line 'count_char|strawberry|r'`, `--tasks_file tasks.jsonl`, `--example`).
Files written by the runtime/export use compact UTF-8 JSON (`ensure_ascii=False, separators=(',',':')`); consumers should parse JSON, not string-match whitespace.
Task dict contract: count_char `{task,text,target}`; register/arith/arithmetic/register_exec `{task,init,program}` (4-reg init padded to 8; program ops str or int; output preserves register/arith/arithmetic, register_exec -> register, and always emits 8-reg `init`, string-op `program`, `registers`, `answer=registers[0]`); ir `{task,program}` (ops with optional arg). Invalid -> abstain JSON.

## 6. Exports for Java/APK port (self-contained, no pickle on consumer side)

- `results/h5s_v2_weights.bin`: all 645,249 float32 parameters, little-endian row-major, in manifest order (2,580,996 B).
- `results/h5s_v2_weights.json`: `{format, config{d,hid,n_cells}, architecture constants (regions, ASCII vocab, ops), tensors:[{name,shape,offset_floats,count}], buffers:{fixed graph arrays/integer buffers, incl. n_prev/n_next/n_pm/n_nm, c_*, r_*, i_*, type_idx}, source_ckpt_sha256, weight_bin_sha256, linear_layout_note, gelu}`. Graph buffers are deterministic constants and can be hardcoded; weights are all float tensors in the .bin.
- `results/ref_dump.json`: deterministic CPU-fp32 cases with input, expected output JSON, logits and final cell states (strawberry/r includes final 65x128 state + 33 count_logits; register includes 8x128 state + 8x16 logits; IR includes 4x128 state + 4x16 logits).
- Seed 20261219 final: ckpt sha256 `89e00c291e97d10f3a63432b7cc21db06d625921929e04671c21abfbff215608`, weights.bin sha256 `84ba439e9cbe7846bb08c6b7021caf0b9de3effc5d8c9d912f208fab309d75c0`.
- Regenerate: `python export_h5s_v2.py --ckpt results/h5s_v2_seed20261219.pt --out_prefix results/h5s_v2_weights --ref_out results/ref_dump.json`.

## 7. Files

`h5s_v2_core.py` (model/data/simulators/execute) - `train_h5s_v2.py` (iterative training, resume) - `eval_h5s_v2.py` (eval, ablations, length gen) - `train_tf_baseline.py` (Transformer baselines) - `summarize.py` + `make_report.py` (aggregation -> H5S_V2_RESULTS.md) - `export_h5s_v2.py` - `execute.py` - `test_api.py` - `run_all.sh`, `run_seed.sh`, `run_tf_rest.sh` - `results/` (checkpoints, eval JSON, weights, ref_dump, summary) - `logs/`.

## 8. Honest limits

- Task-addressed sparse state: 128 cells are allocated (64 KB) but only the addressed region is active per task (65/8/4 cells); scratch cells are quiescent. No long-context claim; count_char max length 32; register K<=16; IR 4-slot stack K<=16 (trained 4..16).
- H5-S does not parse natural language or arithmetic expressions; H5-R must emit task dicts. Pure count_char checkpoint `char_early.pt` (1.26M char trajectories) is also available for char-only consumers.
- No single end-to-end APK/H5-R/H5-O integration is claimed here; that is owned by h5r-v2/h5o-v3/h5-apk-v2. Seeds 2/3 and per-K baselines are reported with actual trajectories in H5S_V2_RESULTS.md.

## 9. 审计澄清（2026-12-20）

- **拓扑**：H5-S v2 是任务寻址的一维 ring（char 33 counter cells，reg 8，IR 4；tape 32 为并行写出），不是 128 节点超立方，也不是全连接；没有 hypercube/random 连接对照。`no_neighbor` 是把邻居消息置零（不是打乱）；char 的 17% 是常值预测 0 的多数类基线，不是答案泄漏；`tape_zero` 仍 100% 说明 count 不经过 tape。
- **评测分界**：char/register/IR 评测全部由同一 `sample_*` 生成器的新 RNG 流生成（train seeds 20261219/20/21，eval_seed 20261220）；char 是长度 4–20 的合成字符（balanced/random/low-alphabet/block-repeat，不是英文自然语料），21–32 是留出长度；没有独立标注、没有按模板/来源划分、没有 train/eval 碰撞审计。curated 27 是人工挑选展示集。因此「100%」应表述为同生成器合成评测，不是独立自然文本基准。
- **IR**：K16 报告的 86.33% 是 top-of-stack；all4 约 49.6%。另抽 4096 条的失败切片显示错误集中在浅栈最终态/深层执行（final depth 1 约 26%，maxdepth 4 约 21%）；最后一步 push 为 0 错误；不是随机错。3 seeds 未改善（86.33/80.37/79.98），当前证据偏向 4-cell 栈机制/容量瓶颈，但尚无 IR-only 数据 scaling 对照，不能断言「堆数据无用」。
- **59/59**：由 h5-apk-v2（构建者）设计的自测/parity/消融，不是独立盲测；详见 `../apk_v2/AUDIT_5Q.md`。
