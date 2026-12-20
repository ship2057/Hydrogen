# Benchmark result: humaneval164_student_merged_v3 (humaneval)

- **Model**: /ship-ai/Hydrogen/h5/code/models/student-merged-v3
- **Backend**: hf_transformers cuda:0
- **Sampling**: greedy, temperature=0.0, top_p=1.0, n=1, seed=0, max_tokens=1024
- **Prompt protocol**: he_mbpp_chat_v1 (system sha256 0ea7873048f2...)
- **Dataset**: data/processed/humaneval_164.jsonl rows=164 sha256=d9b865c669b021ab571a3f3948a148537a9e13db2927ad28e644bcc4ded4d1bd
- **Run started**: 2026-12-20T06:01:17Z; report built: 2026-12-20T06:04:05Z

## Result

| metric | value |
|---|---|
| planned | 164 |
| generated | 164 |
| evaluated | 164 |
| passed | 94 |
| **pass@1 (greedy)** | **0.5732** (94/164) |
| Wilson 95% CI | [0.4966, 0.6463] |
| stderr | 0.0386 |
| 1 - pass@1 (error rate) | 0.4268 |

## UNKNOWN / 不知道 (post-hoc, no abstention instruction)

Detector: \bUNKNOWN\b (case-insensitive) OR substring 不知道

| item | count | rate |
|---|---|---|
| primary (UNKNOWN or 不知道) | 0 | 0.0 |
| token UNKNOWN (case-insensitive word) | 0 | 0.0 |
| substring 不知道 | 0 | 0.0 |
| broad (incl. 不确定/无法确定/无法回答/无法判断) | 0 | 0.0 |

- Among abstention-flagged outputs: wrong_rate = None (n=0)
- Among non-abstention outputs: wrong_rate = 0.426829268292683 (n=164)

## Failure breakdown

| failure_type | count |
|---|---|
| AssertionError | 47 |
| AttributeError | 1 |
| NameError | 18 |
| SyntaxError | 1 |
| TypeError | 1 |
| ValueError | 2 |
| passed | 94 |

| failure_category | count |
|---|---|
| passed | 94 |
| runtime_error | 22 |
| syntax_error | 1 |
| wrong_answer_assertion | 47 |

Output stats: mean latency 0.9742701219512195s, mean completion tokens 76.46951219512195, finish_reason {'stop': 164}

## Limitations

- pass@1 greedy n=1 on the standard split only; no pass@k, no sampling variance estimate.
- HumanEval n=164 and MBPP n=500 measure narrow functional correctness on public benchmarks; they are NOT a measure of general coding ability or chat quality, and contamination cannot be excluded.
- MBPP is the official google-research mbpp.jsonl test split task_id 11..510 (500 tasks), official test_list assertions; official MBPP is known to contain some noisy tests (see selfcheck.json for canonical-solution pass rate).
- Code is executed via isolated subprocesses with timeout and resource limits, not a hardened security sandbox; model-generated code runs on the evaluation host.
- Prompt protocol is fixed (chat/instruct, tests shown for MBPP only); results are not comparable to base-model completion protocols.
- UNKNOWN/不知道 detection is post-hoc and no abstention instruction was given on standard benchmarks.
