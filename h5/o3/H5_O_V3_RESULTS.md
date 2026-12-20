# H5-O v3 (v3.2) — short results sheet

**Model:** `h5_o_v3.h2m` (identical `h5_o_v3_chat.h2m`), 19,799,761 B, sha256 `4c8bf331e28298139d5a93f3dab52b43c709bebdfb92e604e8063732322144e1`; 4,937,920 params, 3 layers, d=320, vocab 4096 (new tokenizer), from scratch, 1600 steps.

**Training:** synthetic state→text pool 1,050,000 rows (incl. 105,109 state-chat rows = 10%); 102,400 rows seen (batch 32 × grad_accum 2, 800 updates, 10.74M tokens); val loss 8.4272 → 0.2862; final train loss 0.2962; probe 23/24; R9700 227.7 s; seed 20261228; no H3/H4/H3-Lite weights; no teacher.

**Go runtime:** unmodified `h2cli`, selfcheck 17/17, greedy, max_new 96, no memory context; Go vs Python parity 32/32 exact.

**Eval (714 held-out rows):**

| task | format acc | answer acc | notes |
|---|---|---|---|
| strawberry / count_char (44) | 100.00% | 100.00% | strawberry 20/20 exact canonical; other words 24/24 |
| arith (80) | 92.50% | 97.50% | H5-R arith 28/28; K=2 repro 2/2; generic register-shaped 10/10; expr-form 34/40 |
| register / register_exec / arithmetic (60) | 100.00% | 100.00% | K=1..3 16/16, K=4..8 20/20, K=9..16 8/8, aliases 16/16 |
| IR stack VM (48) | 100.00% | 100.00% | stack-VM answer correct 48/48 |
| abstain (46) | 100.00% | n/a | refusal 46/46, reason 46/46 |
| state-chat (16) | 87.50% | n/a | 14/16 non-empty policy-safe; 2 empty; false refusal 0/16 |

Full 8-register / 4-slot stack lists are not emitted in v3.2 (answer-focused verbalization; full-list 0%).

**Grounding (84 base × 5):** correct 94.05%; wrong-state follow 92.86% / output changed 97.62%; random-state follow 86.90% / changed 100.00%; absent state base-match 4.76% overall = **0.00% non-chat**; dropout base-match 13.10% overall = **1.47% non-chat**; chat correct chat-like 87.5%, absent 12.5%, dropout 50%.

**Policy:** abstain refusal 100%, reason 100%; non-abstain false refusal 0/324; boilerplate hits 0; identity hits 0.

**Repro (H5-R arith K=2):** state `{"task":"arith","init":[0,0,0,0,0,0,0,0],"program":[["set",0,7],["add",0,5]],"registers":[12,0,0,0,0,0,0,0],"answer":12,"verified":true}` + any of `从 7 开始，加上 5，所有操作按模 16 计算。` / `初始时 R0=7，其他寄存器都是 0。依次执行：加上 5。求 R0 的值（模 16）。` / `Compute the result modulo 16: start with 7, then add 5` / `请计算：7 + 5。` → `执行后最终结果 r0 = 12。` (or `计算完毕，r0 的值为 12。`).

**Candidates kept:** v3.0 `results/h5_o_v3_candidate_v30.h2m` (strawberry 95.45%, register full-list 46.67%, chat unusable), v3.1 `results/h5_o_v3_candidate_v31.h2m` (strawberry 100%, chat 87.5%, H5-R arith/register prompts OOD). Details in README §7.4 and `eval_v30_candidate/`, `eval_v31_candidate/`.
