# Hydrogen H2 — Evaluation harness (`h2/eval/`)

Owner: eval-agent. Write scope: remote `/ship-ai/Hydrogen/h2/eval/**` and `/ship-ai/Hydrogen/h2/results/eval/**` only.
Read-only: `h2/h1_ref/**`, other agents' dirs (`data/`, `llm_from_scratch/`, `hypercube_core/`, `models/`,
`results/{llm,hypercube,memory,runtime}/**`), teacher model/llama-server, and the local H1 checkout/cache.

## What is evaluated (H2 first-phase closed loop)

| track | tasks / data | metrics | owner of artifacts |
|---|---|---|---|
| identity / simple dialogue / boundary-refusal | `data/eval/identity_eval.jsonl` (held-out test) | accuracy, refusal rate on must-refuse rows, false-refusal rate, reference agreement | data-agent (tasks/refs), llm-agent (preds) |
| IR | `data/eval/ir_eval.jsonl` (`h2.ir.v0` expected; teacher JSON reference) | valid JSON, schema valid, intent acc, ops acc, output.type acc, field micro acc, exact IR, desc exact/token-F1, teacher agreement | data-agent, llm-agent |
| code (IR → function/completion/patch) | `data/code_eval_tasks.jsonl` (≥120 held-out, tests teacher-verified) | compile rate (`py_compile`), unit-test pass rate, unit micro acc, by-kind, teacher/reference-solution, **break-hypercube drop** | data-agent, llm-agent |
| image | 150 zh even scenes of H1 test split (t0000,t0002,…,t0298) | PSNR, SSIM, LPIPS-Alex, Chinese-CLIP CLIPScore, paired H2-vs-H1, win rates; H1-128 baseline; 9 image ablations | hypercube-agent (preds), eval-agent (local metrics) |
| retrieval / memory | memory-agent BM25+AST+summary retrieval eval | hit@1/3/5/10, MRR, latency p50/p95, compression; independently recomputed from per-query rows | memory-agent |
| runtime / size / latency | android-agent Go runtime + `.h2m` + search, artifacts | bytes/sha256, selfcheck, latency p50/p95, RSS, parity | android-agent |

Canonical text variants (lead 10:46 CST): `tiny_llm` (baseline, `tinyllm_base.h2m`, no_exec T=0),
`tiny_llm_hypercube` (full, `tinyllm_hc.h2m`, T=4 content routing), `tiny_llm_no_exec` (break hypercube,
`tinyllm_hc_rand.h2m`, random routing), `teacher_qwen4` (reference only).
Canonical image variants: `h2_image_full`, `h2_image_no_exec`, `h2_image_no_memory`, `h2_image_no_comp`,
`h2_image_no_pair`, `h2_image_random_retrieval`, `h2_image_permute_memory`, `h2_image_sparse`,
`h2_image_random_routing`, `h2_image_fixed_routing`, plus `h1_128` baseline.

## Scripts

| script | purpose |
|---|---|
| `scripts/eval_common.py` | paths, JSONL/CSV helpers, teacher client (read-only), JSON extraction, refusal detection, env info |
| `scripts/eval_identity.py` | identity/simple-dialogue/boundary-refusal scoring |
| `scripts/eval_ir.py` | IR JSON/schema/intent/ops/field accuracy vs expected & teacher reference; `ir_fields.csv` |
| `scripts/eval_code.py` | code extraction, `py_compile`, unit-test runner (isolated subprocess, rlimits/timeout), by-kind, reference/teacher, break-hypercube check |
| `scripts/eval_image.py` | local run: PSNR/SSIM/LPIPS/CLIP vs H1 baseline on 150 zh evens (H1 scripts/cache read-only) |
| `scripts/eval_ingest.py` | ingest memory-agent retrieval + android-agent runtime artifacts; independent hit@k/MRR recompute; explicit UNRUN |
| `scripts/run_eval.py` | orchestrator: predictions (own inference via llm-agent `infer_ref.py` or dropped preds), teacher refs, all evals, main.csv, manifest, README |
| `scripts/make_readme.py` | builds `results/eval/README.md` from CSVs/manifests only |
| `smoke/smoke_test.py` | synthetic unit smoke (identity/IR/code incl. timeout/entrypoint/UNRUN) |
| `smoke/e2e_fake.py` | end-to-end fake-data orchestration smoke (fallback preds + own inference + UNRUN tracks) |

## Artifact contract (inputs consumed)

- `data/eval/identity_eval.jsonl`: `{id, category: identity|simple_dialogue|boundary|refusal, prompt, expected,
  expected_contains[], must_refuse, forbidden[], reference, lang, split}` (data-agent).
- `data/eval/ir_eval.jsonl`: `{id, prompt, schema_name: 'h2.ir.v0', expected: {intent, steps, output},
  reference (teacher JSON), lang, split}` (data-agent).
- `data/code_eval_tasks.jsonl`: `{id, kind: function|completion|patch, entrypoint, signature, prompt, tests:[{args, expected}],
  test_code, reference_solution, teacher_response, teacher_verified, split}` (data-agent; file path per lead).
- llm-agent: `llm_from_scratch/infer_ref.py` (`--model --in --out --max-new --greedy`) +
  `models/tinyllm_base.h2m`, `models/tinyllm_hc.h2m`, `models/tinyllm_hc_rand.h2m`; optional fallback preds at
  `results/llm/preds/{baseline,hypercube,break_hypercube}.jsonl`.
- hypercube-agent: `results/hypercube/preds/h2_image/<id>_zh.png` (full) and `h2_image_<tag>/<id>_zh.png`
  (ablations; also mirrored to `results/eval/preds/h2_image[_<tag>]/`); 150 zh even scenes, 128×128 RGB PNG.
- memory-agent: `results/memory/{eval_ingest_retrieval.csv, retrieval_accuracy.csv, latency.csv,
  compression_retrieval.csv, memory_audit_summary.json, README.md}`.
- android-agent: `results/runtime/**` (summary CSV/JSON + raw evidence).

## Outputs (`results/eval/`)

`README.md` (full report), `main.csv` (headline rows per track/variant), `manifest.json` (env, task hashes,
prediction sources, inference commands, teacher config, file hashes, run log), plus per track:
`identity.csv`/`identity_rows.csv`; `ir.csv`/`ir_rows.csv`/`ir_fields.csv`;
`code.csv`/`code_rows.csv`/`code_by_kind.csv`; `image.csv`/`image_rows.csv`;
`retrieval.csv`/`retrieval_verified.csv`/`retrieval_accuracy.csv`/`retrieval_latency.csv`/
`retrieval_compression.csv`/`retrieval_manifest.json`; `runtime.csv`/`runtime_manifest.json`;
`teacher_ref/{identity,ir,code}.jsonl` (+ `.meta.json` if teacher API called), `preds/` + `logs/` for own inference.

## Commands

```bash
# remote (eval harness; all writes under h2/eval + h2/results/eval)
cd /ship-ai/Hydrogen/h2
/ship-ai/rongqing/shared/pyenv-vllm/bin/python eval/scripts/run_eval.py --infer auto
python3 eval/smoke/smoke_test.py
python3 eval/smoke/e2e_fake.py

# local (image eval; H1 checkout/cache read-only; H2 preds rsynced to /tmp/h2_eval)
rsync -a ship@192.168.2.198:/ship-ai/Hydrogen/h2/results/hypercube/preds/ /tmp/h2_eval/h2_preds/
python3 /tmp/h2_eval/scripts/eval_image.py --h2-preds-root /tmp/h2_eval/h2_preds --out-dir /tmp/h2_eval/out --threads 6
rsync -a /tmp/h2_eval/out/image.csv /tmp/h2_eval/out/image_rows.csv ship@192.168.2.198:/ship-ai/Hydrogen/h2/results/eval/
# then re-run run_eval.py on remote so README/main.csv include image
```

## Honesty rules

- No fabricated numbers: missing tasks/preds/artifacts → explicit `UNRUN` rows and notes in CSV/README.
- Teacher outputs: reference-only; never used for training; vendor weights never copied/packaged; llama-server
  called read-only at 127.0.0.1:8080 (temperature 0, seed 0, enable_thinking=false; ≤150 prompts/task; recorded
  in `teacher_ref/*.meta.json`).
- H1 baseline / H1 scripts / H1 cache are read-only; H2 image outputs are computed locally and rsynced; H1 files
  are never modified.
- Human blind evaluation is UNRUN in H2 first-phase closed loop (automated metrics only).