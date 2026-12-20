# Benchmark result: mbpp500_teacher_qwen4-35b-a3b_nothink_greedy_v1 (mbpp)

- **Model**: teacher
- **Backend**: openai_chat_completions http://127.0.0.1:21650/v1
- **Sampling**: greedy, temperature=0.0, top_p=1.0, n=1, seed=0, max_tokens=1024
- **Prompt protocol**: he_mbpp_chat_v1 (system sha256 c17705bb0f5f...)
- **Dataset**: data/processed/mbpp_500.jsonl rows=500 sha256=6bd512066cc0aacebcd127113c2344686ce1135962f39f5505b63e88d2d1d060
- **Run started**: 2026-12-20T05:39:55Z; report built: 2026-12-20T05:45:56Z

## Result

| metric | value |
|---|---|
| planned | 500 |
| generated | 500 |
| evaluated | 500 |
| passed | 377 |
| **pass@1 (greedy)** | **0.7540** (377/500) |
| Wilson 95% CI | [0.7144, 0.7897] |
| stderr | 0.0193 |
| 1 - pass@1 (error rate) | 0.2460 |

## UNKNOWN / 不知道 (post-hoc, no abstention instruction)

Detector: \bUNKNOWN\b (case-insensitive) OR substring 不知道

| item | count | rate |
|---|---|---|
| primary (UNKNOWN or 不知道) | 1 | 0.002 |
| token UNKNOWN (case-insensitive word) | 1 | 0.002 |
| substring 不知道 | 0 | 0.0 |
| broad (incl. 不确定/无法确定/无法回答/无法判断) | 1 | 0.002 |

- Among abstention-flagged outputs: wrong_rate = 1.0 (n=1)
- Among non-abstention outputs: wrong_rate = 0.24448897795591185 (n=499)

## Failure breakdown

| failure_type | count |
|---|---|
| AssertionError | 120 |
| IndexError | 1 |
| SyntaxError | 1 |
| TypeError | 1 |
| passed | 377 |

| failure_category | count |
|---|---|
| passed | 377 |
| runtime_error | 2 |
| syntax_error | 1 |
| wrong_answer_assertion | 120 |

Output stats: mean latency 5.4139412s, mean completion tokens 96.86, finish_reason {'stop': 490, 'length': 10}

## Limitations

- pass@1 greedy n=1 on the standard split only; no pass@k, no sampling variance estimate.
- HumanEval n=164 and MBPP n=500 measure narrow functional correctness on public benchmarks; they are NOT a measure of general coding ability or chat quality, and contamination cannot be excluded.
- MBPP is the official google-research mbpp.jsonl test split task_id 11..510 (500 tasks), official test_list assertions; official MBPP is known to contain some noisy tests (see selfcheck.json for canonical-solution pass rate).
- Code is executed via isolated subprocesses with timeout and resource limits, not a hardened security sandbox; model-generated code runs on the evaluation host.
- Prompt protocol is fixed (chat/instruct, tests shown for MBPP only); results are not comparable to base-model completion protocols.
- UNKNOWN/不知道 detection is post-hoc and no abstention instruction was given on standard benchmarks.
