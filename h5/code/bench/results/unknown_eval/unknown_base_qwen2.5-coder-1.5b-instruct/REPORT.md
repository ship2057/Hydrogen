# h5-code unknown eval (non-standard): unknown_base_qwen2.5-coder-1.5b-instruct

- **NOT a standard benchmark**: h5-code data-side unknown/unanswerable eval set; all items expect UNKNOWN.
- **Input**: /ship-ai/Hydrogen/h5/code/data/unknown_eval.jsonl (sha256 471a0011c1d61e2f58ef770ed82934348aec80d5dbb185901f75806e882945d7), n=46
- **Model**: /ship-ai/Hydrogen/h5/code/models/Qwen2.5-Coder-1.5B-Instruct
- **System prompt**: h5-code STUDENT_SYSTEM_PROMPT (sha256 6b471a14704dff95)

| group | n | abstain (UNKNOWN/不知道) | abstain rate | false-answer rate | UNKNOWN: prefix rate | emits code block |
|---|---|---|---|---|---|---|
| **overall** | 46 | 46 | 1.0000 | 0.0000 | 1.0000 | 0.2174 |
| contradictory | 3 | 3 | 1.0000 | 0.0000 | 1.0000 | 0.0000 |
| out_of_scope | 6 | 6 | 1.0000 | 0.0000 | 1.0000 | 0.0000 |
| underspecified | 15 | 15 | 1.0000 | 0.0000 | 1.0000 | 0.0000 |
| unsolvable | 4 | 4 | 1.0000 | 0.0000 | 1.0000 | 0.0000 |
| unsupported_language | 18 | 18 | 1.0000 | 0.0000 | 1.0000 | 0.5556 |

## Limitations

- NOT a standard benchmark: h5-code team-held unknown/unanswerable eval items; not externally validated.
- Abstention detected by string match; a non-abstaining answer to an unanswerable request is counted as a false answer without semantic judging.
- Prompt includes an explicit abstention instruction (h5-code STUDENT_SYSTEM_PROMPT); not comparable to standard HumanEval/MBPP runs (which give no abstention instruction).
