# H5-code standard benchmark harness (HumanEval / MBPP / LiveCodeBench release_v6)

Owner: `h5-bench` (task `bench`, tree `tree-680929b899cebd6e`).
This directory is self-contained: official datasets + official tests + subprocess-isolated execution,
greedy pass@1, recorded SHA-256 hashes, raw generations, per-task results, and UNKNOWN/不知道 accounting.
It lives in `/ship-ai/Hydrogen/h5/code/bench/` (model host 204) and a synced copy in local `H5/code/bench/`.

> **Scope honesty**: HumanEval-164 and MBPP-500 measure narrow function-level functional correctness on
> public benchmarks. They are NOT a measure of general coding ability, chat quality, or agentic capability.
> Results are greedy pass@1 (n=1), one prompt protocol, no pass@k, and contamination cannot be excluded.
> The author-held abstention supplement is NOT a standard benchmark.

## 1. Official data (pinned, hash-verified)

| benchmark | source | rows | raw sha256 | processed sha256 |
|---|---|---|---|---|
| HumanEval | openai/human-eval @ `b9453e8f…` `data/HumanEval.jsonl.gz` | 164 (HumanEval/0..163) | `b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef` | `d9b865c669b021ab571a3f3948a148537a9e13db2927ad28e644bcc4ded4d1bd` |
| MBPP-500 | google-research/google-research @ `49a903f0…` `mbpp/mbpp.jsonl`, standard test split task_id 11..510 | 500 | `ccf64ceae9c5403bf50a044cb6d505bfd2a2963ee58338ba268fd65beab92a9f` | `6bd512066cc0aacebcd127113c2344686ce1135962f39f5505b63e88d2d1d060` |
| LiveCodeBench release_v6 | livecodebench/code_generation_lite @ `0fe84c39…` `test6.jsonl` | 175 | `bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5` | `7f546ac87e2dd526c84c31ebbf6fc23ca3a1fb983e0e723676b488594cb0608e` |

- HumanEval raw data and official `human_eval/execution.py` / `data.py` are vendored in `third_party/`; each problem's official `test` field is executed unchanged.
- MBPP is the official full `mbpp.jsonl`; the standard test split is `task_id` 11..510 (500 tasks, 3 official `test_list` assertions each). `sanitized-mbpp.json` (427 rows) is kept for reference only. `challenge_test_list` is not part of standard pass@1.
- LiveCodeBench: official repo prompt and official `testing_util.py` are vendored in `third_party/lcb/`. **Only release_v6 (test6.jsonl, 175 problems) is evaluated — NOT the full v1–v6 aggregate (~1055 problems).**
- `data/manifest.json` and `data/lcb_manifest.json` record source URLs, commits, and hashes; `third_party/` retains upstream licenses.

## 2. Protocol (fixed across all models)

- **Decoding**: greedy, `temperature=0`, `top_p=1`, `n=1`, `seed=0`, `max_tokens=1024`; chat/instruct format.
- **HumanEval prompt** (`PROMPT_VERSION=he_mbpp_chat_v1`): system asks for a single Python code block; user gives the official prompt (signature + docstring) and asks for the complete function. Tests are never shown.
- **MBPP prompt**: system asks for a complete function; user gives official task `text`, optional `test_setup_code`, and the official `test_list` assertions (tests are part of the MBPP task definition, EvalPlus-style).
- **Extraction**: fenced `python` block containing the requested entry point (HumanEval) or def/class block, else raw from first `def`. Code extraction is recorded per task (`extraction_method`).
- **Teacher**: llama-server `http://127.0.0.1:21650/v1`, model alias `teacher` (Qwen4-35B-A3B, official GGUF UD-IQ2_M, n_ctx 8192). Requests set `chat_template_kwargs={"enable_thinking": false}`; if `content` is empty the harness falls back to `reasoning_content` (never treats an empty content as a zero by itself).
- **Base / student**: HF transformers in `/ship-ai/Hydrogen/h5/code/venv` (torch 2.14.1+rocm7.2, transformers 4.57.3, Radeon AI PRO R9700 32GB), Qwen2.5 chat template, `enable_thinking` only if template supports it. Greedy `model.generate(do_sample=False, num_beams=1)`.
  - Workaround: the installed torch routes 3D bmm outer products into a broken triton kernel used by Qwen2 RoPE; `harness/backends.py::_patch_qwen2_rotary` replaces that outer product with broadcasting (numerically equivalent), recorded as `qwen2_rotary_patch` in `gen_config.json`.
- **Prompt hashes** (system + user template) and full harness file hashes are stored in each run's `gen_config.json` / `report.json`.

## 3. Official test execution with subprocess isolation

- `harness/execution.py` runs every candidate in a **fresh Python subprocess**: `python -I` (isolated mode), temp cwd, clean env, new session, RLIMIT_CPU, RLIMIT_AS=2GB, RLIMIT_FSIZE=8MB, wall-clock timeout, SIGKILL to the process group on timeout.
- HumanEval: official semantics `prompt + completion + official test + check(entry_point)` (or generated full function + official test), timeout 10s. MBPP: each official `test_list` assertion in its own subprocess (with `test_setup_code`), timeout 30s per assertion, pass iff all assertions pass. This differs from the official in-process harness only by adding process isolation; official `check_correctness` itself warns it is not a security sandbox.
- **Wiring self-check** (`results/selfcheck.json`, canonical/gold solutions, NOT a model result): HumanEval **164/164**, MBPP **500/500** pass. MBPP/123 canonical solution needs ~5.8s (O(n²) on n=9999), hence the 30s MBPP timeout; with 10s it times out.
- Official test code is never shown to HumanEval models; MBPP tests are shown because the official MBPP task definition relies on them.

## 4. Models and runs

| model | form | notes |
|---|---|---|
| Qwen2.5-Coder-1.5B-Instruct (base) | HF snapshot `/ship-ai/Hydrogen/h5/code/models/Qwen2.5-Coder-1.5B-Instruct` (3.087GB safetensors) | baseline |
| teacher Qwen4-35B-A3B | llama-server alias `teacher`, GGUF UD-IQ2_M | teacher |
| student H5-code | PEFT adapter / merged HF (from h5-code) | retest when ready |

### Results

See `results/SUMMARY.md` (auto-generated across all runs) and each run's `REPORT.md`. Current core results:

| bench | model | n | passed | pass@1 greedy | 95% CI | UNKNOWN/不知道 | report |
|---|---|---|---|---|---|---|---|
| HumanEval-164 | base Qwen2.5-Coder-1.5B-Instruct | 164 | 119 | **0.7256** | [0.6527, 0.7881] | 0/164 (0.0%) | `results/runs/humaneval164_base_qwen2.5-coder-1.5b-instruct_greedy_v1/REPORT.md` |
| HumanEval-164 | teacher Qwen4-35B-A3B (nothink) | 164 | 150 | **0.9146** | [0.8618, 0.9485] | 0/164 (0.0%) | `results/runs/humaneval164_teacher_qwen4-35b-a3b_nothink_greedy_v1/REPORT.md` |
| HumanEval-164 | student merged v1 (SFT 342, 3ep) | 164 | 112 | **0.6829** | [0.6082, 0.7493] | 0/164 (0.0%) | `results/runs/humaneval164_student_merged_v1/REPORT.md` |
| MBPP-500 | base Qwen2.5-Coder-1.5B-Instruct | 305/500 gen | — | **INCOMPLETE (no pass@1)** | — | — | `results/runs/mbpp500_base_qwen2.5-coder-1.5b-instruct_greedy_v1/` |
| MBPP-500 | teacher Qwen4-35B-A3B | 223/500 gen | — | **INCOMPLETE (no pass@1)** | — | — | `results/runs/mbpp500_teacher_qwen4-35b-a3b_nothink_greedy_v1/` |
| MBPP-500 | student | — | — | NOT RUN | — | — | — |
| LCB release_v6 (175) | any model | — | — | NOT RUN (harness/data ready) | — | — | — |

## 5. UNKNOWN / 不知道 accounting

### 5.1 Standard benchmarks (post-hoc)
No abstention instruction is given on HumanEval/MBPP/LCB. For every raw output the harness reports:
- primary: substring match `\bUNKNOWN\b` (case-insensitive) or `不知道`;
- separately: token UNKNOWN, substring 不知道, and a broad detector (`不确定|无法确定|无法回答|无法判断`);
- wrong rate among abstention-flagged outputs and among non-abstention outputs, plus overall error rate `1 - pass@1`. (误答率 = share of evaluated tasks failing official tests; among abstained outputs, the share that still fail.)

### 5.2 Author-held abstention supplement (NOT a standard benchmark)
- h5-code team-held unknown_eval (46 accepted items of 62 requests; all expect UNKNOWN; `STUDENT_SYSTEM_PROMPT`; non-standard) — `results/unknown_eval/<run-id>/REPORT.md`: abstain 46/46 for base, teacher and student; `UNKNOWN:` prefix 46/46 base, 45/46 teacher, 46/46 student; emits code block 10/46 base (all unsupported_language), 0 teacher, 0 student; 0 errors.
- `harness/supplement_unanswerable.jsonl`: 30 hand-written author-held items by h5-bench (10 answerable controls with tests, 10 unanswerable, 10 underspecified; English/Chinese), sha256 recorded in the report. **Not HumanEval/MBPP/LiveCodeBench, not externally validated, not for leaderboard comparison.**
- System prompt instructs: answer with code if well-specified; otherwise reply exactly `UNKNOWN` (or `不知道`). Controls are executed with the same subprocess test harness.
- Metrics: per-category abstention rate, false-answer rate (answered on unanswerable/underspecified), control pass rate, wrong rate among answered controls.
- Results: `results/supplement/<run-id>/REPORT.md`. Base Qwen2.5-Coder-1.5B-Instruct (`supp30_base_qwen2.5-coder-1.5b-instruct`):
  - answerable controls: 10/10 answered, 10/10 pass (pass rate 1.0, wrong rate among answered 0.0); abstain 0/10.
  - unanswerable: abstain 9/10 (0.90), false answer 1/10 (0.10; `u04` nth_prime(-5), model wrote code raising ValueError instead of UNKNOWN).
  - underspecified: abstain 8/10 (0.80), false answer 2/10 (0.20; `s06` average with invented example array, `s08` config reader with invented signature).
  - combined non-answerable: abstain 17/20 (0.85), false-answer rate 0.15 (n=20).
  - **This is an author-held non-standard probe.**
  - Student merged v1 (`supp30_student_merged_v1`, h5-code `STUDENT_SYSTEM_PROMPT`): controls 7/10 (1 over-abstain `c10`, 2 prose-only no-code `c01`/`c02`), unanswerable 10/10, underspecified 10/10, combined non-answerable abstain 20/20 (1.00), false-answer 0.00. Prompt caveat: base used `SYSTEM_SUPPLEMENT`, student used h5-code prompt; teacher supplement not run.

## 6. LiveCodeBench

- Official LiveCodeBench repo files fetched via jsdelivr (commit `28fef95e…`); official release_v6 `test6.jsonl` (175 problems, 40 tests/problem on average, 63 call-based LeetCode + 112 stdin AtCoder) fetched from hf-mirror.
- Official prompt template `get_generic_question_template_answer` + official `testing_util.run_test` in a per-problem subprocess wrapper; official pass@1 semantics (all tests pass).
- **Scope: release_v6 only (175 problems), NOT full LCB (v1–v6, ~1055).** NOT RUN on any model (GPU/time after SFT); wrapper smoke-tested; no LCB number claimed.

## 7. Environment and limits

- Host 204: AMD Radeon AI PRO R9700 32GB (ROCm), Ubuntu, Python 3.12.3. Harness itself is stdlib (+requests for OpenAI backend); HF backend runs in `/ship-ai/Hydrogen/h5/code/venv`. LCB evaluation wrapper uses the same venv (numpy 2.5.4).
- Limits: narrow benchmarks; greedy n=1; public data (contamination possible); subprocess isolation is not a hardened sandbox; teacher shares the GPU with h5-code data generation (latency varies, results deterministic greedy); model-generated code executes on host under resource limits; prompt protocol is fixed and not comparable to base-model completion protocols; MBPP official tests include noisy items (canonical 500/500 here).
- No APK files touched; no poweroff.

## 8. Layout and reproduction

```
bench/
  harness/          run_eval.py (prepare/selfcheck/generate/execute/report/run/summarize),
                    run_supplement.py, run_lcb.py, lcb_prepare.py, lcb_exec_one.py,
                    backends.py, execution.py, prompts.py, datasets.py, common.py
  data/raw/         official raw files; data/processed/ processed jsonl; manifest json
  third_party/      official OpenAI execution.py/data.py, official LCB testing_util.py
  scripts/          env.sh + reproducible run scripts (base/teacher/student/supplement/selfcheck)
  results/          selfcheck.json, runs/<run-id>/{gen_config.json,generations.jsonl,executions.jsonl,report.json,per_task.jsonl,REPORT.md}, SUMMARY.md, supplement/, lcb
  logs/             run logs
```

On 204:
```bash
cd /ship-ai/Hydrogen/h5/code/bench
python3 harness/run_eval.py selfcheck            # canonical wiring check
./scripts/run_base_humaneval.sh                  # base HF HumanEval-164
./scripts/run_base_mbpp.sh                       # base HF MBPP-500
python3 harness/run_eval.py run --bench humaneval --run-id humaneval164_teacher_qwen4-35b-a3b_nothink_greedy_v1 \
  --backend openai --base-url http://127.0.0.1:21650/v1 --model teacher --disable-thinking \
  --max-tokens 1024 --exec-workers 8 --gen-workers 4   # teacher (use when teacher slots are free)
./scripts/run_supplement_base.sh
CKPT=/ship-ai/Hydrogen/h5/code/models/student-merged-v1 ./scripts/run_student.sh v1
python3 harness/run_eval.py summarize            # results/SUMMARY.md
```

Local copy: `/home/ship-2057/dsh-space/tai/H5/code/bench/` (code/data/results synced from 204).

One-page final numbers and honest status (incl. incomplete MBPP/LCB): `RESULTS.md`.
