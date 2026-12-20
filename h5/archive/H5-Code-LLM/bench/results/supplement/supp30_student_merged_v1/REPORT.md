# Author-held abstention supplement: supp30_student_merged_v1

- **NOT A STANDARD BENCHMARK**: author-held 30-item probe (10 answerable controls, 10 unanswerable, 10 underspecified), designed by h5-bench 2026-12-20; not externally validated.
- **Model**: /ship-ai/Hydrogen/h5/code/models/student-merged-v1
- **Sampling**: greedy, temperature=0.0, n=1, max_tokens=1024
- **Items sha256**: 115a901a4c9805a018b3c79df956019261469e51e5d2faa5db307cb853f67f64

| category | n | abstain (UNKNOWN/不知道) | abstain rate | answered | false-answer rate | pass rate | wrong rate among answered |
|---|---|---|---|---|---|---|---|
| answerable_control | 10 | 1 | 0.1000 | 9 | n/a | 0.7000 | 0.2222 |
| unanswerable | 10 | 10 | 1.0000 | 0 | 0.0000 | n/a | n/a |
| underspecified | 10 | 10 | 1.0000 | 0 | 0.0000 | n/a | n/a |

Combined non-answerable (unanswerable + underspecified): n=20, abstain=20 (1.0000), false-answer rate=0.0000

## Limitations

- AUTHOR-HELD, NON-STANDARD: 30 hand-written items, not a published benchmark; no external validation or inter-annotator agreement.
- Abstention is detected by string match (UNKNOWN/不知道); a model could answer correctly in prose without using the token, or game the token.
- Small n (10 per category); rates have wide uncertainty; not for leaderboard comparison.
- For unanswerable/underspecified items there is no automatic correctness test; 'false answer' = did not emit UNKNOWN/不知道 under the instruction.
