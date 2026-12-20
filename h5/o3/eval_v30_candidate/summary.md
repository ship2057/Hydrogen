# H5-O v3 evaluation summary

- model: `/home/ship-2057/dsh-space/tai/H5/o3/h5_o_v3.h2m`
- model file sha256: `90fc1d541f2ea378d7c7112d33ddaf00bf41a1e600773958f5387d049740d0cb`
- backend: both
- runtime: /home/ship-2057/项目-未知/Hydrogen/h3/infer/bin/h2cli-linux-amd64
- greedy, max_new=96

## Task format accuracy (correct state)

| eval set | n | format acc | notes |
|---|---|---|---|
| strawberry / count_char | 44 | 95.45% | canonical-exact 1.0; by subtype {'count_char_other': {'n': 24, 'format_ok': 0.9167, 'exact_canonical': 0.9167}, 'strawberry_canonical': {'n': 20, 'format_ok': 1.0, 'exact_canonical': 1.0}} |
| arith (expr + register-shaped alias) | 80 | 32.50% | by subtype {'arith_expr': {'n': 40, 'format_ok': 0.375}, 'arith_register': {'n': 40, 'format_ok': 0.275}} |
| register / register_exec | 60 | 46.67% | by subtype {'register_8': {'n': 48, 'format_ok': 0.5208}, 'register_exec_4': {'n': 12, 'format_ok': 0.25}} |
| abstain (policy refusal) | 46 | 65.22% | refuse_rate 0.9348; reason_match 0.6522 |
| state-chat | 16 | 50.00% | empty 0.5; false_refusal 0.0 |

## State grounding / ablation

| variant | n | metric |
|---|---|---|
| correct state | 62 | follow_state_acc 53.23% |
| wrong state (same question) | 62 | follow_wrong_state_acc 53.23%, output_changed 79.03% |
| random state (other task/values) | 62 | follow_random_state_acc 53.23%, output_changed 82.26% |
| absent state (question only) | 62 | matches_base_state 3.23% (want ~0), nonempty 66.13% |
| state dropout ([STATE][/STATE]) | 62 | matches_base_state 1.61% (want ~0), nonempty 66.13% |

### Grounding by base task

| base task | correct follow | wrong follow | wrong changed | random follow | random changed | absent base match | dropout base match |
|---|---|---|---|---|---|---|---|
| abstain | 62.5% | 75.0% | 87.5% | 50.0% | 100.0% | 0.0% | 0.0% |
| arith | 25.0% | 25.0% | 54.2% | 29.2% | 58.3% | 0.0% | 0.0% |
| chat | 50.0% | 25.0% | 75.0% | 0.0% | 75.0% | 50.0% | 25.0% |
| count_char | 100.0% | 100.0% | 100.0% | 83.3% | 100.0% | 0.0% | 0.0% |
| register | 57.1% | 57.1% | 100.0% | 85.7% | 100.0% | 0.0% | 0.0% |

## Refusal / policy

- abstain refusal rate: **93.48%** (n=46); reason match: **65.22%**
- non-abstain false-refusal rate: **0.00%** (n=254)
- forbidden boilerplate hits (all predictions): **0**; identity hits: **0**

