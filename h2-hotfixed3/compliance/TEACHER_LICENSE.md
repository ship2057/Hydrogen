# Hydrogen H2-hotfixed — Teacher Data License & Provenance

Status: H2-hotfixed phase (teacher-distilled data only). Frozen 2026-12-19 (UTC).

## 1. What this dataset contains

- Teacher-generated JSONL rows in `h2-hotfixed/data/teacher_train.jsonl`, `teacher_val.jsonl`, `teacher_test.jsonl`, `all.jsonl` (and mirrored in `data/teacher/{train,val,test,all}.jsonl`).
  Fields: `id, task, prompt, teacher_response, license_tag, source, split, meta`.
- Deterministic non-teacher sets: `data/code_train_synth.jsonl`, `data/code_eval/code_eval_promptheldout.jsonl`, `data/code_eval/code_eval_funcdisjoint.jsonl`, `data/eval/{identity_eval,dialogue_eval,ir_eval,memory_eval}.jsonl` (reference solutions/tests/expected labels only; no teacher weights).
- **No model weights, GGUF files, tokenizer files, or adapter weights are copied, packaged, or redistributed** in `h2-hotfixed/`.

## 2. Teacher model and license evidence

- Teacher: **Qwen4-35B-A3B UD-IQ2_M** (Unsloth Dynamic v3.1 GGUF, 2 shards), on-disk at `/ship-ai/Hydrogen/model/Qwen4-35B-A3B-GGUF/UD-IQ2_M/`.
- Model card README: `/ship-ai/Hydrogen/model/Qwen4-35B-A3B-GGUF/README.md`, sha256 `5ef6b5573cbb545ac90f877ba31b7057e0f46b97324ee1c2352c3d7147578699`.
- README frontmatter declares `license: apache-2.0`, `base_model: [Qwen/Qwen4-35B-A3B]`; upstream base model Qwen/Qwen4-35B-A3B (Apache-2.0).
- Every teacher row carries `license_tag = "teacher-qwen4-35b-a3b-apache2"` and `source = "teacher:qwen4-35b-a3b-ud-iq2_m:llama.cpp-e922afc6e"`.

## 3. Permitted use

- **Teacher data only**: generated responses are used to train/evaluate the small from-scratch Hydrogen H2-hotfixed models and memory/retrieval experiments.
- Vendor weights are **not** packaged, **not** fine-tuned, **not** redistributed, and no derivative weight file of the teacher is produced or shipped.
- No external API was used; all generation ran against the local `llama-server` on `127.0.0.1:8080` on the remote host. No prompts, data, or credentials were sent to third-party services.
- No credentials/passwords are stored in data, scripts, logs, or compliance records (SSH key auth only).
- H2 baseline under `/ship-ai/Hydrogen/h2-hotfixed/h2_base/` and original H2 `/ship-ai/Hydrogen/h2/` were read-only reference and not modified; `h1_ref/**` untouched.

## 4. Generation stack (for reproducibility)

- Engine: `/ship-ai/Hydrogen/llama.cpp/build-rocm/bin/llama-server` (ROCm, `-dev ROCm0 -ngl 99 -fa on`, existing process).
- llama.cpp commit `e922afc6eaafefa3aafe1ef5a806643171b46841` (`mtmd : write the video buffer to ffmpeg in chunks (#34199)`), license **MIT** (`/ship-ai/Hydrogen/llama.cpp/LICENSE`, sha256 `94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d`).
- Server: `-m <UD-IQ2_M shard1> -dev ROCm0 -ngl 99 -fa on -c 4096 -np 2 --host 127.0.0.1 --port 8080` (2 slots, 2048 ctx/slot, Qwen4 tokenizer; build info `b13496-e922afc6e`).
- Request config (`data/scripts/gen_hotfixed.py`): `/v1/chat/completions`, `chat_template_kwargs.enable_thinking=false`, temperature: identity 0.75 / boundary 0.5 / IR 0.3 / code 0.25-0.3 / memory 0.4 / long 0.3 (retry = max(0.1, 0.4*temp)), top_p 0.95 for identity/refusal else 0.9, per-task max_tokens (identity 72, boundary 86, IR 100, code 190-200, memory 90-110, long 80-130), deterministic per-row seed from sha1(id), stream=false.
- Validation/filters (`gen_hotfixed.py`): identity must name Hydrogen/氢, non-truncated, negation for Qwen/OpenAI/general-chat prompts, offline/end-side/memory/small-model token, refusal keyword for boundary/refusal (no harmful details); IR JSON/schema/intent/op/args deep check; code `ast.parse` + entrypoint + AST constraints + unit tests in isolated subprocess; memory JSON gold ids + answer keywords; long-context required answer keywords. Up to 3 attempts then reject (logged in `data/raw/rejected_*.jsonl`).
- Logs: `data/logs/gen_*.log`, progress JSON in `data/raw/progress_*.json`.

## 5. Provenance markers

- Teacher rows: `license_tag=teacher-qwen4-35b-a3b-apache2`, `source=teacher:qwen4-35b-a3b-ud-iq2_m:llama.cpp-e922afc6e`; `meta.gen` records generation config/usage; `meta.system` records exact system prompt.
- Deterministic sets: `source=deterministic:seeds/...` or `deterministic:seeds/eval_seeds.py`; `license_tag=AGPL-3.0` for code/synth (new code/tests) or teacher tag where relevant; see `stats.json`.

## 6. License of new code and data

- New scripts/seeds under `h2-hotfixed/data/scripts/`, `h2-hotfixed/data/seeds/`: **AGPL-3.0** (project license for new Hydrogen code).
- Teacher-generated text rows: `teacher-qwen4-35b-a3b-apache2` (Apache-2.0 teacher model output).
- Deterministic tests/reference functions/eval prompts authored for this phase: AGPL-3.0.

## 7. Caveats

- Teacher is a 2.7-bpw quantized 35B-A3B MoE (UD-IQ2_M); outputs may contain errors and are filtered structurally/unit-test-wise, not exhaustively proofread.
- Held-out eval files are deterministic (no teacher reference outputs; `reference=null`); expected labels are heuristic keyword/step sets. Independent eval-agent sets live under `h2-hotfixed/eval/data/` and are not part of this directory.
- `identity_eval` / `dialogue_eval` keyword golds are heuristic; `must_refuse` rows require refusal keywords.

## 8. Machine-readable sources

- `compliance/SOURCES.jsonl`.

## 9. H2-hotfixed2 expansion (2026-12-19, same license terms)

- Added ~2,800 new teacher rows (short identity/refusal, IR all intents, function-disjoint code families with reference solutions+tests, memory/compression, long_context) generated by Qwen4-35B-A3B UD-IQ2_M via the same local llama-server, enable_thinking=false, teacher-data-only; no vendor weights copied/fine-tuned/redistributed; no external API.
- Baseline hotfixed1 rows are preserved read-only in data/teacher_baseline/; final teacher files = containment-cleaned baseline + new rows. Every train/val/test row whose strip-punctuation prompt equals/contains any held-out eval prompt (all eval sets incl. supplement) or is near-duplicate (Jaccard>=0.8) was removed (see data/containment_report.json); eval sets are unchanged and byte-identical to hotfixed1.
- New deterministic FD-train file data/code_fd_train.jsonl (46 new families, tests+reference solutions) is AGPL-3.0 authored data, not teacher text; FD eval (30 functions) remains held-out.
- No credentials/passwords stored; scope limited to h2-hotfixed2/data/** and compliance/**.

## 10. H2-hotfixed3 top-up (2026-12-19, same license terms)

- Added ~2,800 new teacher rows: IR +700, code +700 (40 new function-disjoint families with tests + reference solutions), memory +600 (retrieval/compression), long_context +400, and a NEW task=dialogue +400 (multi-turn/general/QA/light roleplay). Identity rows are unchanged from hotfixed2 (2,662).
- Baseline hotfixed2 frozen snapshot preserved read-only in data/teacher_baseline_hotfixed2/ (excluded from train/index). Eval sets, code_train_synth, lead_identity unchanged from hotfixed2 (sha256 verified); renamed code_eval probes under eval/data/ are eval-agent supplements and are scanned as eval by the containment guard.
- Containment guard: raw-all-incl-short + compact-alnum + contiguous token-3gram + strip-punct + exact + near-dup + split containment (val/test in train) + deterministic code_fd_train disjoint from val/test and eval; removed rows documented in data/containment_report.json. No weights copied/fine-tuned/redistributed; no external API; no credentials in files/logs.
