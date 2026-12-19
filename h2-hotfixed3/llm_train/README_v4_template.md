# H2-hotfixed2 — from-scratch tiny LLM + train-only RAG (v4 repair round)

Owner: llm-agent. Scope: @@BT@@h2-hotfixed2/llm_train/**@@BT@@, @@BT@@models/tinyllm_hotfix2_*@@BT@@, @@BT@@results/llm/**@@BT@@.
License AGPL-3.0-or-later; end side Go-only. v3 models @@BT@@models/tinyllm_hotfix_*@@BT@@ remain the hotfixed1 baseline;
v4 release files are @@BT@@models/tinyllm_hotfix2_*.h2m@@BT@@.

## 0. TL;DR

{{V4_TLDR}}

## 1. What changed vs hotfixed1 (v3)

- Data: rebuilt teacher set (~5.2k) with short identity/refusal rows, new IR (~850+), new FD train pairs (500), memory (~320),
  long_context (~110); eval sets and code_eval unchanged; containment/near-dup/strip-punct guards; canonical v4 index.
- Strict-rubric fixes: P0 proved strict@96 == strict@160 (length is not the cause; `eval_common.detect_refusal` requires strong
  refusal cues or a short refusal-opening without helpful-offer markers). v4 adds **2 canonical strict-compatible concise refusal
  SFT targets per train refusal row** (zh/en templates, no helpful markers), plus short new teacher refusals; identity_oversample 2.5.
- IR: new teacher IR + synth IR (up to 3000, train-only) with ir oversample 2.0; strict IR intent/field reported honestly.
- Code FD: new FD train rows (guarded 0 entrypoint overlap with 30 eval FD) + **900 RAG name-adaptation rows** (prompt/target
  renamed to a new function name; retrieved context snippets renamed to DIFFERENT names; compile-validated) to teach function-name
  adaptation instead of copying the retrieved name.
- Memory + long_context rows are now included in LLM SFT (previously skipped); over-long RAG prompts keep the question tail
  (mirrors runtime truncation) instead of being dropped.
- Generation options: @@BT@@--repetition-penalty@@BT@@ (generated tokens only), @@BT@@--no-repeat-ngram@@BT@@, @@BT@@--stop-strings@@BT@@ (decoded generated text,
  pop-until-absent) implemented in @@BT@@infer_ref.py@@BT@@/@@BT@@infer_rag.py@@BT@@ and Go h2cli; parity 30/30 vectors on v3 hc; stop default off.
- eval_hotfix now mirrors @@BT@@eval_common@@BT@@ normalization + @@BT@@detect_refusal@@BT@@ (strict primary) and also reports loose; uniform K=3/C=600
  for all tasks (hotfixed1's llm harness used 2/500 for IR/code); adds memory_eval scoring and per-task max_new flags.

## 2. Data (frozen snapshot + canonical index)

{{V4_DATA}}

## 3. Training

{{V4_TRAIN}}

## 4. Models / hashes

{{V4_MODELS}}

## 5. Evaluation (strict = official; loose = supplementary)

{{V4_EVAL}}

## 6. Ablations and runtime

{{V4_ABL}}

## 7. Honest verdict and limitations

{{V4_VERDICT}}

## 8. Reproduce

```bash
cd /ship-ai/Hydrogen/h2-hotfixed2/llm_train
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
bash final_pipeline_v4.sh            # freeze data + canonical index -> data_raw + tokenizer_hotfix_v4.json
bash train_v4.sh base,hc hc_rand,nomem
bash export_v4.sh                    # models/tinyllm_hotfix2_*.h2m + results/llm/v4_models_sha256.txt
bash eval_v4.sh                      # strict+loose main/id96/rp ablations + RAG ablations + H2 baselines
$PY consolidate_v4.py                # results/llm/v4_results_table.{csv,md}
```

## 9. Compliance
- From-scratch weights only (seed 20261225); no vendor weights; teacher outputs are text data only.
- No eval prompt/answer hardcoding; train-only augmentations (canonical refusals, FD name adaptation) never reference eval rows;
  guards: 0 eval/val/test prompt-form overlap, 0 eval-FD entrypoint overlap, index guard 0, self-drop + hit sanitize via source_id.
