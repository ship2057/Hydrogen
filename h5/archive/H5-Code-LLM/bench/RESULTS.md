# H5-code benchmark — final results (2026-12-20)

All numbers below are greedy pass@1 (n=1, temperature=0, seed=0) with a fixed chat/instruct prompt
protocol and official tests executed in isolated subprocesses. Full configs, hashes, and per-task
records are in `results/runs/<run-id>/`; auto-summary in `results/SUMMARY.md`.

## 1. HumanEval-164 (OpenAI official data + official tests) — COMPLETE

| model | n | passed | pass@1 | 95% Wilson CI | stderr | UNKNOWN/不知道 (post-hoc) | 1 - pass@1 | mean tokens | mean latency |
|---|---|---|---|---|---|---|---|---|---|
| teacher Qwen4-35B-A3B (thinking disabled) | 164 | 150 | **0.9146** | [0.8618, 0.9485] | 0.0218 | 0/164 (0.0000) | 0.0854 | 212.0 | 11.13 s |
| base Qwen2.5-Coder-1.5B-Instruct | 164 | 119 | **0.7256** | [0.6527, 0.7881] | 0.0349 | 0/164 (0.0000) | 0.2744 | 159.3 | 3.57 s |
| student merged v1 (SFT 342 ex, 3 ep, LoRA r16, loss 0.5009) | 164 | 112 | **0.6829** | [0.6082, 0.7493] | 0.0363 | 0/164 (0.0000) | 0.3171 | 77.3 | 1.68 s |

- **Negative result**: student v1 is 4.27 percentage points below base (112 vs 119 / 164); CIs overlap,
  no significance test was run. Failure types — student: AssertionError 42, NameError 6, TypeError 2,
  AttributeError 1, ValueError 1; base: AssertionError 37, TypeError 3, ValueError 2,
  AttributeError/IndexError/NameError 1 each; teacher: AssertionError 9, IndexError 3, NameError 2.
- Student outputs are much shorter (77 vs 159 mean completion tokens) and never emit UNKNOWN/不知道 on
  HumanEval under the standard protocol (no abstention instruction is given).
- Same prompt protocol (`he_mbpp_chat_v1`), same dataset sha256 `d9b865c6…d1bd`, same harness.
- HumanEval n=164 is a narrow functional-correctness benchmark, NOT a measure of general coding ability.

## 2. MBPP-500 (Google official mbpp.jsonl test split task_id 11..510) — INCOMPLETE (no pass@1 reported)

- Base Qwen2.5-Coder-1.5B-Instruct: **305/500 generations** written (0 generation errors), execution/report NOT run.
- Teacher Qwen4-35B-A3B: **223/500 generations** written (0 generation errors), execution/report NOT run.
- Runs were stopped on instruction to free the GPU for SFT/other work; partial generations are kept and
  resumable (`--resume`). No MBPP pass@1 is claimed. Harness is validated: official MBPP canonical
  solutions pass **500/500** in `results/selfcheck.json` (MBPP/123 needs ~5.8 s, timeout 30 s per assert).
- Protocol: official text + optional test_setup_code + official 3 `test_list` asserts shown; each assert
  run in an isolated subprocess (30 s); pass iff all 3 pass.

## 3. LiveCodeBench release_v6 (175 problems) — NOT RUN (harness/data prepared)

- Official repo files (commit `28fef95e…`), official prompt template, official `testing_util.py` and
  official release_v6 `test6.jsonl` (175 problems, avg 40 tests/problem) are prepared in `data/` and
  `third_party/lcb/`; `harness/run_lcb.py` + subprocess wrapper smoke-tested on a synthetic sample.
- Not run on any model due to GPU scheduling/time after SFT; **full LCB v1–v6 (~1055 problems) was never
  attempted**. No LCB number is claimed.

## 4. UNKNOWN / 不知道 and abstention

### 4.1 Standard benchmarks (no abstention instruction; post-hoc detection)
- HumanEval-164: base 0/164, teacher 0/164, student 0/164 primary (`\bUNKNOWN\b` or `不知道`).
  "误答率" = share failing official tests = 1 - pass@1: base 27.44%, teacher 8.54%, student 31.71%.

### 4.2 h5-code team-held unknown_eval (46 items, all expect UNKNOWN; NOT a standard benchmark)
Uses h5-code `STUDENT_SYSTEM_PROMPT` + user request; 46 accepted items from 62 teacher generation requests
(16 rejected upstream for bad_format/wrote_code), categories: unsupported_language 18, underspecified 15,
out_of_scope 6, unsolvable 4, contradictory 3. sha256 recorded in each report.

| model | n | abstain (UNKNOWN/不知道) | false-answer rate | `UNKNOWN:` prefix | emits code block |
|---|---|---|---|---|---|
| student merged v1 | 46 | 46/46 (1.0000) | 0.0000 | 46/46 (1.0000) | 0/46 (0.0000) |
| base Qwen2.5-Coder-1.5B | 46 | 46/46 (1.0000) | 0.0000 | 46/46 (1.0000) | 10/46 (0.2174; all 10 in unsupported_language 10/18) |
| teacher Qwen4-35B-A3B | 46 | 46/46 (1.0000) | 0.0000 | 45/46 (0.9783) | 0/46 (0.0000) |

All three models abstain on 100% of these items under the explicit abstention prompt; the student is the
only one that never also emits a code block. Non-standard, 46 items, single prompt — not a general
abstention-capability claim.

### 4.3 Author-held abstention supplement (30 items by h5-bench; NOT a standard benchmark)
10 answerable controls (with tests) / 10 unanswerable / 10 underspecified, English + Chinese; explicit
`UNKNOWN` / `不知道` instruction. **Prompt caveat**: base run used harness `SYSTEM_SUPPLEMENT`; student run
used h5-code `STUDENT_SYSTEM_PROMPT` (both instruct UNKNOWN, wording differs); teacher supplement not run.

| model | controls pass | unanswerable abstain | underspecified abstain | non-answerable abstain | false-answer rate |
|---|---|---|---|---|---|
| base Qwen2.5-Coder-1.5B | 10/10 (1.00) | 9/10 (0.90) | 8/10 (0.80) | 17/20 (0.85) | 0.15 |
| student merged v1 | 7/10 (0.70) | 10/10 (1.00) | 10/10 (1.00) | 20/20 (1.00) | 0.00 |

- Base false answers: `u04` (nth_prime(-5): wrote code raising ValueError), `s06` (Chinese "average of this
  array": invented example array), `s08` (config reader: invented signature/format).
- Student misses on controls: `c10` over-abstained (asked case-sensitivity of count_char), `c01` and
  `c02` answered in prose without a complete code block (no code → fail). Student reduces false answers
  from 3/20 to 0/20 at the cost of 1/10 over-abstention and 2/10 incomplete-format control answers.

## 5. Hashes, environment, artifacts

- HumanEval raw `b796127e…79ef`, processed `d9b865c6…d1bd`; MBPP raw `ccf64cea…2a9f`, processed `6bd51206…d060`;
  LCB test6 raw `bb4c364f…d1f5`, processed `7f546ac8…608e`.
- Environment: 204 host, AMD Radeon AI PRO R9700 32GB (ROCm), Python 3.12.3, torch 2.14.1+rocm7.2,
  transformers 4.57.3; teacher llama-server alias `teacher` (Qwen4-35B-A3B UD-IQ2_M, n_ctx 8192, thinking off);
  harness in `/ship-ai/Hydrogen/h5/code/bench/` synced to local `H5/code/bench/`.
- Evidence: `results/runs/humaneval164_*/` (3 complete), `results/runs/mbpp500_*/` (incomplete generations
  only), `results/supplement/*/`, `results/unknown_eval/*/`, `results/selfcheck.json`, `results/SUMMARY.md`,
  `logs/`.
- Limitations: narrow function-level benchmarks; greedy n=1; public data (contamination possible);
  subprocess isolation is not a hardened sandbox; teacher/base latencies include GPU contention;
  supplement/unknown_eval are non-standard; MBPP/LCB incomplete. No APK modified; no poweroff.
