# Benchmark result: mbpp500_base_qwen2.5-coder-1.5b-instruct_greedy_v1 (mbpp)

- **Model**: /ship-ai/Hydrogen/h5/code/models/Qwen2.5-Coder-1.5B-Instruct
- **Backend**: hf_transformers cuda:0
- **Sampling**: greedy, temperature=0.0, top_p=1.0, n=1, seed=0, max_tokens=1024
- **Prompt protocol**: he_mbpp_chat_v1 (system sha256 c17705bb0f5f...)
- **Dataset**: data/processed/mbpp_500.jsonl rows=500 sha256=6bd512066cc0aacebcd127113c2344686ce1135962f39f5505b63e88d2d1d060
- **Run started**: 2026-12-20T05:40:13Z; report built: 2026-12-20T05:47:59Z

## Result

| metric | value |
|---|---|
| planned | 500 |
| generated | 500 |
| evaluated | 500 |
| passed | 282 |
| **pass@1 (greedy)** | **0.5640** (282/500) |
| Wilson 95% CI | [0.5202, 0.6068] |
| stderr | 0.0222 |
| 1 - pass@1 (error rate) | 0.4360 |

## UNKNOWN / 不知道 (post-hoc, no abstention instruction)

Detector: \bUNKNOWN\b (case-insensitive) OR substring 不知道

| item | count | rate |
|---|---|---|
| primary (UNKNOWN or 不知道) | 0 | 0.0 |
| token UNKNOWN (case-insensitive word) | 0 | 0.0 |
| substring 不知道 | 0 | 0.0 |
| broad (incl. 不确定/无法确定/无法回答/无法判断) | 0 | 0.0 |

- Among abstention-flagged outputs: wrong_rate = None (n=0)
- Among non-abstention outputs: wrong_rate = 0.43600000000000005 (n=500)

## Failure breakdown

| failure_type | count |
|---|---|
| AssertionError | 179 |
| AttributeError | 1 |
| IndexError | 7 |
| NameError | 12 |
| RecursionError | 1 |
| SyntaxError | 2 |
| TypeError | 11 |
| UnboundLocalError | 2 |
| ValueError | 2 |
| ZeroDivisionError | 1 |
| passed | 282 |

| failure_category | count |
|---|---|
| other_error | 2 |
| passed | 282 |
| runtime_error | 35 |
| syntax_error | 2 |
| wrong_answer_assertion | 179 |

Output stats: mean latency 2.5136826s, mean completion tokens 94.506, finish_reason {'stop': 500}

## Limitations

- pass@1 greedy n=1 on the standard split only; no pass@k, no sampling variance estimate.
- HumanEval n=164 and MBPP n=500 measure narrow functional correctness on public benchmarks; they are NOT a measure of general coding ability or chat quality, and contamination cannot be excluded.
- MBPP is the official google-research mbpp.jsonl test split task_id 11..510 (500 tasks), official test_list assertions; official MBPP is known to contain some noisy tests (see selfcheck.json for canonical-solution pass rate).
- Code is executed via isolated subprocesses with timeout and resource limits, not a hardened security sandbox; model-generated code runs on the evaluation host.
- Prompt protocol is fixed (chat/instruct, tests shown for MBPP only); results are not comparable to base-model completion protocols.
- UNKNOWN/不知道 detection is post-hoc and no abstention instruction was given on standard benchmarks.
