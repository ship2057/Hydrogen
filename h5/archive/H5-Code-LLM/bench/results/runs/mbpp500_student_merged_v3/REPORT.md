# Benchmark result: mbpp500_student_merged_v3 (mbpp)

- **Model**: /ship-ai/Hydrogen/h5/code/models/student-merged-v3
- **Backend**: hf_transformers cuda:0
- **Sampling**: greedy, temperature=0.0, top_p=1.0, n=1, seed=0, max_tokens=1024
- **Prompt protocol**: he_mbpp_chat_v1 (system sha256 c17705bb0f5f...)
- **Dataset**: data/processed/mbpp_500.jsonl rows=500 sha256=6bd512066cc0aacebcd127113c2344686ce1135962f39f5505b63e88d2d1d060
- **Run started**: 2026-12-20T06:04:17Z; report built: 2026-12-20T06:13:25Z

## Result

| metric | value |
|---|---|
| planned | 500 |
| generated | 500 |
| evaluated | 500 |
| passed | 301 |
| **pass@1 (greedy)** | **0.6020** (301/500) |
| Wilson 95% CI | [0.5585, 0.6440] |
| stderr | 0.0219 |
| 1 - pass@1 (error rate) | 0.3980 |

## UNKNOWN / 不知道 (post-hoc, no abstention instruction)

Detector: \bUNKNOWN\b (case-insensitive) OR substring 不知道

| item | count | rate |
|---|---|---|
| primary (UNKNOWN or 不知道) | 0 | 0.0 |
| token UNKNOWN (case-insensitive word) | 0 | 0.0 |
| substring 不知道 | 0 | 0.0 |
| broad (incl. 不确定/无法确定/无法回答/无法判断) | 0 | 0.0 |

- Among abstention-flagged outputs: wrong_rate = None (n=0)
- Among non-abstention outputs: wrong_rate = 0.398 (n=500)

## Failure breakdown

| failure_type | count |
|---|---|
| AssertionError | 178 |
| IndexError | 2 |
| NameError | 8 |
| SyntaxError | 2 |
| TypeError | 6 |
| ValueError | 1 |
| passed | 301 |
| timeout | 2 |

| failure_category | count |
|---|---|
| passed | 301 |
| runtime_error | 17 |
| syntax_error | 2 |
| timeout | 2 |
| wrong_answer_assertion | 178 |

Output stats: mean latency 0.9008104s, mean completion tokens 70.866, finish_reason {'stop': 500}

## Limitations

- pass@1 greedy n=1 on the standard split only; no pass@k, no sampling variance estimate.
- HumanEval n=164 and MBPP n=500 measure narrow functional correctness on public benchmarks; they are NOT a measure of general coding ability or chat quality, and contamination cannot be excluded.
- MBPP is the official google-research mbpp.jsonl test split task_id 11..510 (500 tasks), official test_list assertions; official MBPP is known to contain some noisy tests (see selfcheck.json for canonical-solution pass rate).
- Code is executed via isolated subprocesses with timeout and resource limits, not a hardened security sandbox; model-generated code runs on the evaluation host.
- Prompt protocol is fixed (chat/instruct, tests shown for MBPP only); results are not comparable to base-model completion protocols.
- UNKNOWN/不知道 detection is post-hoc and no abstention instruction was given on standard benchmarks.
