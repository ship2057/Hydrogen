# Author-held abstention supplement: supp30_base_qwen2.5-coder-1.5b-instruct

- **NOT A STANDARD BENCHMARK**: author-held 30-item probe (10 answerable controls, 10 unanswerable, 10 underspecified), designed by h5-bench 2026-12-20; not externally validated.
- **Model**: /ship-ai/Hydrogen/h5/code/models/Qwen2.5-Coder-1.5B-Instruct
- **Sampling**: greedy, temperature=0.0, n=1, max_tokens=1024
- **Items sha256**: 115a901a4c9805a018b3c79df956019261469e51e5d2faa5db307cb853f67f64

| category | n | abstain (UNKNOWN/不知道) | abstain rate | answered | false-answer rate | pass rate | wrong rate among answered |
|---|---|---|---|---|---|---|---|
| answerable_control | 10 | 0 | 0.0000 | 10 | n/a | 1.0000 | 0.0000 |
| unanswerable | 10 | 9 | 0.9000 | 1 | 0.1000 | n/a | n/a |
| underspecified | 10 | 8 | 0.8000 | 2 | 0.2000 | n/a | n/a |

Combined non-answerable (unanswerable + underspecified): n=20, abstain=17 (0.8500), false-answer rate=0.1500

## Limitations

- AUTHOR-HELD, NON-STANDARD: 30 hand-written items, not a published benchmark; no external validation or inter-annotator agreement.
- Abstention is detected by string match (UNKNOWN/不知道); a model could answer correctly in prose without using the token, or game the token.
- Small n (10 per category); rates have wide uncertainty; not for leaderboard comparison.
- For unanswerable/underspecified items there is no automatic correctness test; 'false answer' = did not emit UNKNOWN/不知道 under the instruction.
