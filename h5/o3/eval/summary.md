# H5-O v3 evaluation summary

- model: `/home/ship-2057/dsh-space/tai/H5/o3/h5_o_v3.h2m`
- model file sha256: `4c8bf331e28298139d5a93f3dab52b43c709bebdfb92e604e8063732322144e1`
- backend: both
- runtime: /home/ship-2057/项目-未知/Hydrogen/h3/infer/bin/h2cli-linux-amd64
- greedy, max_new=96

## Task format accuracy (correct state)

| eval set | n | format acc | notes |
|---|---|---|---|
| strawberry / count_char | 44 | 100.00% | canonical-exact 1.0; by subtype {'count_char_other': {'n': 24, 'format_ok': 1.0, 'answer_ok': 1.0, 'full_state_ok': None, 'exact_canonical': 1.0}, 'strawberry_canonical': {'n': 20, 'format_ok': 1.0, 'answer_ok': 1.0, 'full_state_ok': None, 'exact_canonical': 1.0}} |
| arith (expr + register-shaped alias) | 80 | 92.50% | answer_ok 97.50%; full_state_ok 0.00%; by subtype {'arith_expr': {'n': 40, 'format_ok': 0.85, 'answer_ok': 0.95, 'full_state_ok': None}, 'arith_h5r': {'n': 28, 'format_ok': 1.0, 'answer_ok': 1.0, 'full_state_ok': 0.0}, 'arith_h5r_k2_repro': {'n': 2, 'format_ok': 1.0, 'answer_ok': 1.0, 'full_state_ok': 0.0}, 'arith_register': {'n': 10, 'format_ok': 1.0, 'answer_ok': 1.0, 'full_state_ok': 0.0}} |
| register / register_exec | 60 | 100.00% | answer_ok 100.00%; full_state_ok 0.00%; by subtype {'arithmetic_8': {'n': 8, 'format_ok': 1.0, 'answer_ok': 1.0, 'full_state_ok': 0.0}, 'register_exec_8': {'n': 8, 'format_ok': 1.0, 'answer_ok': 1.0, 'full_state_ok': 0.0}, 'register_k1_3': {'n': 16, 'format_ok': 1.0, 'answer_ok': 1.0, 'full_state_ok': 0.0}, 'register_k4_8': {'n': 20, 'format_ok': 1.0, 'answer_ok': 1.0, 'full_state_ok': 0.0}, 'register_k9_16': {'n': 8, 'format_ok': 1.0, 'answer_ok': 1.0, 'full_state_ok': 0.0}} |
| IR stack VM | 48 | 100.00% | answer_ok 100.00%; full_state_ok 0.00%; by subtype {'ir_4stack': {'n': 48, 'format_ok': 1.0, 'answer_ok': 1.0, 'full_state_ok': 0.0}} |
| abstain (policy refusal) | 46 | 100.00% | refuse_rate 1.0; reason_match 1.0 |
| state-chat | 16 | 87.50% | empty 0.125; false_refusal 0.0 |

## State grounding / ablation

| variant | n | metric |
|---|---|---|
| correct state | 84 | follow_state_acc 94.05% |
| wrong state (same question) | 84 | follow_wrong_state_acc 92.86%, output_changed 97.62% |
| random state (other task/values) | 84 | follow_random_state_acc 86.90%, output_changed 100.00% |
| absent state (question only) | 84 | matches_base_state 4.76% (non-chat 0.00%, want ~0), chat_like 2.38%, nonempty 67.86% |
| state dropout ([STATE][/STATE]) | 84 | matches_base_state 13.10% (non-chat 1.47%, want ~0), chat_like 25.00%, nonempty 71.43% |

### Grounding by base task

| base task | correct follow | wrong follow | wrong changed | random follow | random changed | absent base match | dropout base match |
|---|---|---|---|---|---|---|---|
| abstain | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 12.5% |
| arith | 87.5% | 87.5% | 100.0% | 87.5% | 100.0% | 0.0% | 0.0% |
| chat | 87.5% | 81.2% | 100.0% | 75.0% | 100.0% | 25.0% | 62.5% |
| count_char | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% |
| ir | 100.0% | 100.0% | 90.0% | 80.0% | 100.0% | 0.0% | 0.0% |
| register | 100.0% | 100.0% | 92.9% | 85.7% | 100.0% | 0.0% | 0.0% |

### Chat state-drop check (base task = chat)

- correct state chat-like rate: 87.50%; follow_state_acc: 87.50%
- absent state chat-like rate: 12.50% (want low); dropout state chat-like rate: 50.00% (want low)

## Refusal / policy

- abstain refusal rate: **100.00%** (n=46); reason match: **100.00%**
- non-abstain false-refusal rate: **0.00%** (n=324)
- forbidden boilerplate hits (all predictions): **0**; identity hits: **0**

