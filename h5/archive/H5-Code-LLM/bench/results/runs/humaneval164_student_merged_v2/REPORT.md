# Benchmark result: humaneval164_student_merged_v2 (humaneval)

- **Model**: ../models/student-merged-v2
- **Backend**: hf_transformers cuda:0
- **Sampling**: greedy, temperature=0.0, top_p=1.0, n=1, seed=0, max_tokens=1024
- **Prompt protocol**: he_mbpp_chat_v1 (system sha256 0ea7873048f2...)
- **Dataset**: data/processed/humaneval_164.jsonl rows=164 sha256=d9b865c669b021ab571a3f3948a148537a9e13db2927ad28e644bcc4ded4d1bd
- **Run started**: 2026-12-20T05:36:56Z; report built: 2026-12-20T05:39:12Z

## Result

| metric | value |
|---|---|
| planned | 164 |
| generated | 164 |
| evaluated | 164 |
| passed | 98 |
| **pass@1 (greedy)** | **0.5976** (98/164) |
| Wilson 95% CI | [0.5211, 0.6696] |
| stderr | 0.0383 |
| 1 - pass@1 (error rate) | 0.4024 |

## UNKNOWN / 不知道 (post-hoc, no abstention instruction)

Detector: \bUNKNOWN\b (case-insensitive) OR substring 不知道

| item | count | rate |
|---|---|---|
| primary (UNKNOWN or 不知道) | 0 | 0.0 |
| token UNKNOWN (case-insensitive word) | 0 | 0.0 |
| substring 不知道 | 0 | 0.0 |
| broad (incl. 不确定/无法确定/无法回答/无法判断) | 0 | 0.0 |

- Among abstention-flagged outputs: wrong_rate = None (n=0)
- Among non-abstention outputs: wrong_rate = 0.4024390243902439 (n=164)

## Failure breakdown

| failure_type | count |
|---|---|
| AssertionError | 48 |
| IndexError | 3 |
| MemoryError | 1 |
| NameError | 7 |
| SyntaxError | 2 |
| TypeError | 2 |
| ValueError | 3 |
| passed | 98 |

| failure_category | count |
|---|---|
| passed | 98 |
| runtime_error | 16 |
| syntax_error | 2 |
| wrong_answer_assertion | 48 |

Output stats: mean latency 0.8018469512195122s, mean completion tokens 61.579268292682926, finish_reason {'stop': 164}

## Limitations

- pass@1 greedy n=1 on the standard split only; no pass@k, no sampling variance estimate.
- HumanEval n=164 and MBPP n=500 measure narrow functional correctness on public benchmarks; they are NOT a measure of general coding ability or chat quality, and contamination cannot be excluded.
- MBPP is the official google-research mbpp.jsonl test split task_id 11..510 (500 tasks), official test_list assertions; official MBPP is known to contain some noisy tests (see selfcheck.json for canonical-solution pass rate).
- Code is executed via isolated subprocesses with timeout and resource limits, not a hardened security sandbox; model-generated code runs on the evaluation host.
- Prompt protocol is fixed (chat/instruct, tests shown for MBPP only); results are not comparable to base-model completion protocols.
- UNKNOWN/不知道 detection is post-hoc and no abstention instruction was given on standard benchmarks.
