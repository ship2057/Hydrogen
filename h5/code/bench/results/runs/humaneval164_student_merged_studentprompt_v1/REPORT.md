# Benchmark result: humaneval164_student_merged_studentprompt_v1 (humaneval)

- **Model**: ../models/student-merged-v1
- **Backend**: hf_transformers cuda:0
- **Sampling**: greedy, temperature=0.0, top_p=1.0, n=1, seed=0, max_tokens=1024
- **Prompt protocol**: he_mbpp_chat_v1 (system sha256 6b471a14704d...)
- **Dataset**: data/processed/humaneval_164.jsonl rows=164 sha256=d9b865c669b021ab571a3f3948a148537a9e13db2927ad28e644bcc4ded4d1bd
- **Run started**: 2026-12-20T05:30:33Z; report built: 2026-12-20T05:34:29Z

## Result

| metric | value |
|---|---|
| planned | 164 |
| generated | 164 |
| evaluated | 164 |
| passed | 88 |
| **pass@1 (greedy)** | **0.5366** (88/164) |
| Wilson 95% CI | [0.4603, 0.6112] |
| stderr | 0.0389 |
| 1 - pass@1 (error rate) | 0.4634 |

## UNKNOWN / 不知道 (post-hoc, no abstention instruction)

Detector: \bUNKNOWN\b (case-insensitive) OR substring 不知道

| item | count | rate |
|---|---|---|
| primary (UNKNOWN or 不知道) | 7 | 0.042682926829268296 |
| token UNKNOWN (case-insensitive word) | 7 | 0.042682926829268296 |
| substring 不知道 | 0 | 0.0 |
| broad (incl. 不确定/无法确定/无法回答/无法判断) | 7 | 0.042682926829268296 |

- Among abstention-flagged outputs: wrong_rate = 1.0 (n=7)
- Among non-abstention outputs: wrong_rate = 0.4394904458598726 (n=157)

## Failure breakdown

| failure_type | count |
|---|---|
| AssertionError | 44 |
| KeyError | 1 |
| NameError | 13 |
| SyntaxError | 10 |
| TypeError | 3 |
| ValueError | 5 |
| passed | 88 |

| failure_category | count |
|---|---|
| passed | 88 |
| runtime_error | 22 |
| syntax_error | 10 |
| wrong_answer_assertion | 44 |

Output stats: mean latency 1.4161073170731708s, mean completion tokens 107.7560975609756, finish_reason {'stop': 164}

## Limitations

- pass@1 greedy n=1 on the standard split only; no pass@k, no sampling variance estimate.
- HumanEval n=164 and MBPP n=500 measure narrow functional correctness on public benchmarks; they are NOT a measure of general coding ability or chat quality, and contamination cannot be excluded.
- MBPP is the official google-research mbpp.jsonl test split task_id 11..510 (500 tasks), official test_list assertions; official MBPP is known to contain some noisy tests (see selfcheck.json for canonical-solution pass rate).
- Code is executed via isolated subprocesses with timeout and resource limits, not a hardened security sandbox; model-generated code runs on the evaluation host.
- Prompt protocol is fixed (chat/instruct, tests shown for MBPP only); results are not comparable to base-model completion protocols.
- UNKNOWN/不知道 detection is post-hoc and no abstention instruction was given on standard benchmarks.
