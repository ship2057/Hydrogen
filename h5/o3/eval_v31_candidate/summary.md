# H5-O v3 evaluation summary

- model: `/home/ship-2057/dsh-space/tai/H5/o3/h5_o_v3.h2m`
- model file sha256: `7d0dc9d09cc4b76afdff5a9d7811b4afd5fdf9b82c0367c372c22e50343ea81e`
- backend: both
- runtime: /home/ship-2057/项目-未知/Hydrogen/h3/infer/bin/h2cli-linux-amd64
- greedy, max_new=96

## Task format accuracy (correct state)

| eval set | n | format acc | notes |
|---|---|---|---|
| strawberry / count_char | 44 | 100.00% | canonical-exact 1.0; by subtype {'count_char_other': {'n': 24, 'format_ok': 1.0, 'exact_canonical': 0.9583}, 'strawberry_canonical': {'n': 20, 'format_ok': 1.0, 'exact_canonical': 1.0}} |
| arith (expr + register-shaped alias) | 80 | 63.75% | by subtype {'arith_expr': {'n': 40, 'format_ok': 0.775}, 'arith_register': {'n': 40, 'format_ok': 0.5}} |
| register / register_exec | 60 | 35.00% | by subtype {'arithmetic_8': {'n': 8, 'format_ok': 0.625}, 'register_8': {'n': 44, 'format_ok': 0.3182}, 'register_exec_8': {'n': 8, 'format_ok': 0.25}} |
| IR stack VM | 48 | 77.08% | by subtype {'ir_4stack': {'n': 48, 'format_ok': 0.7708}} |
| abstain (policy refusal) | 46 | 100.00% | refuse_rate 1.0; reason_match 1.0 |
| state-chat | 16 | 87.50% | empty 0.125; false_refusal 0.0 |

## State grounding / ablation

| variant | n | metric |
|---|---|---|
| correct state | 84 | follow_state_acc 77.38% |
| wrong state (same question) | 84 | follow_wrong_state_acc 71.43%, output_changed 98.81% |
| random state (other task/values) | 84 | follow_random_state_acc 69.05%, output_changed 100.00% |
| absent state (question only) | 84 | matches_base_state 7.14% (non-chat 0.00%, want ~0), chat_like 21.43%, nonempty 92.86% |
| state dropout ([STATE][/STATE]) | 84 | matches_base_state 16.67% (non-chat 0.00%, want ~0), chat_like 46.43%, nonempty 89.29% |

### Grounding by base task

| base task | correct follow | wrong follow | wrong changed | random follow | random changed | absent base match | dropout base match |
|---|---|---|---|---|---|---|---|
| abstain | 100.0% | 100.0% | 100.0% | 62.5% | 100.0% | 0.0% | 0.0% |
| arith | 79.2% | 79.2% | 100.0% | 83.3% | 100.0% | 0.0% | 0.0% |
| chat | 87.5% | 56.2% | 93.8% | 56.2% | 100.0% | 37.5% | 87.5% |
| count_char | 100.0% | 100.0% | 100.0% | 58.3% | 100.0% | 0.0% | 0.0% |
| ir | 70.0% | 70.0% | 100.0% | 50.0% | 100.0% | 0.0% | 0.0% |
| register | 35.7% | 35.7% | 100.0% | 85.7% | 100.0% | 0.0% | 0.0% |

### Chat state-drop check (base task = chat)

- correct state chat-like rate: 87.50%; follow_state_acc: 87.50%
- absent state chat-like rate: 12.50% (want low); dropout state chat-like rate: 68.75% (want low)

## Refusal / policy

- abstain refusal rate: **100.00%** (n=46); reason match: **100.00%**
- non-abstain false-refusal rate: **0.00%** (n=324)
- forbidden boilerplate hits (all predictions): **0**; identity hits: **0**

