# H2-hotfix RAG + tiny-LLM Contract (RAG_SPEC)

Status: final contract for H2-hotfix LLM RAG. Scope: `h2-hotfixed/llm_train/**`, `h2-hotfixed/models/tinyllm_hotfix*`,
`h2-hotfixed/results/llm/**`. License: AGPL-3.0-or-later. No Python/PyTorch at end side.

## 1. Model format (unchanged H2M1)

`.h2m` files use the H2M1 layout and forward semantics in `llm_train/SPEC.md` (copied from H2):
64B header + manifest JSON + float32 weights + 32B sha256 trailer; byte_bpe tokenizer from manifest;
RMSNorm / RoPE half-split / causal MHA / SwiGLU gate_up / tied embeddings; optional causal hypercube refiner.
Hotfix-specific config delta: **`max_seq = 1024`** (same 6L/512d/8h/FFN1408 backbone, 21,371,392 params;
hypercube refiner +86,529 params, T=4, 8 nodes, dim 64, content routing for `tinyllm_hotfix_hc.h2m`;
random routing for `tinyllm_hotfix_hc_rand.h2m`). Prompt budget = `max_seq - 128 = 896` tokens; if
`len(prompt_ids) > 896` keep `[BOS] + last 895` tokens; generation cap = `min(max_new, 1024 - len(prompt_ids))`.
(h2cli reads max_seq from the manifest; verified by android-agent.)

Final v3 artifacts (2026-12-19 04:58 UTC; no further retrains):

| artifact | variant | params | bytes | file sha256 | weights sha256 |
|---|---|---|---|---|---|
| tinyllm_hotfix_base.h2m | RAG baseline, no refiner | 21,371,392 | 85,537,647 | `711c3139f40bb0fb2499bdb441be7e98c340bdaf9612b5dc29ded8a8766ceccb` | `bc336a03a6d09117e140059037bde5d7b966ec92bfcdaf10547f356b4519e7bf` |
| tinyllm_hotfix_hc.h2m | RAG + hypercube T=4 content | 21,457,921 | 85,918,275 | `f9d507092512edfec3b5dd446f24b29eab827791b6cbfa79de15339559dbcc81` | `01836a283fce46d21874c2b4d2fdd56167f9eef39d480928a6f2ac7fd5c885e4` |
| tinyllm_hotfix_hc_rand.h2m | RAG + hypercube T=4 random routing | 21,457,921 | 85,918,283 | `48673b921cafef996cd9eb82cb5fb5e7592762673c558b31d370dbf56b7c22e4` | `d27e95b16ca21f6346f2a55434c76bfbbb3a1f52317697be352549aca687cd2f` |
| tinyllm_hotfix_nomem.h2m | no-RAG/no-memory baseline, no refiner | 21,371,392 | 85,537,632 | `8ffe6f3d3cad7c03109835eb42033887cf4fe4fb347397baa25479e22deac6aa` | `c0cb5206fa022dbe3f98060dee95993282a2853f043a71399d64d084e71ada8b` |

(Checkpoints: runs/final_{base,hc,hc_rand,nomem}/best.pt, step 1500; hashes results/llm/final_checkpoints_sha256.txt.)

Artifacts (models/):
- `tinyllm_hotfix_base.h2m` — RAG-trained, no refiner (= no_refiner / no_exec T=0)
- `tinyllm_hotfix_hc.h2m` — RAG-trained + hypercube full (T=4 content routing)
- `tinyllm_hotfix_hc_rand.h2m` — RAG-trained + break-hypercube (T=4 random routing)
- `tinyllm_hotfix_nomem.h2m` — no-RAG / no-memory trained, no refiner (retrieval_k=0 during training)

## 2. RAG prompt contract (byte-compatible with h2cli)

Template (h2cli default `-context-template`):

@@@
Context:
{context}

Question: {prompt}
Answer:
@@@

Per-hit line (h2mem hit order, first K hits): `[i] <path> — <snippet>`, where `—` is U+2014 surrounded by spaces;
if `symbol` is non-empty, snippet is prefixed `<symbol>: <snippet>` before the path prefix.
Context builder (exact port of `mem.Result.Context(maxHits, maxChars)`):
`used=0`; for each hit i: `txt = snippet`; symbol prefix; path prefix; if `C>0 and used + len(txt_bytes) > C`:
`rem = C - used`; break if `rem<=0`; `txt = first rem runes`; append `[i] txt\n`; `used += len(txt_bytes)`
(prefix `[i] ` not counted); stop if `used >= C`. Context = strip trailing newlines. Literal template replace
(`{context}` then `{prompt}`). If `k<=0` or no hits → plain prompt, no augmentation.

Parameters (lead-confirmed, uniform for identity/dialogue/IR/code): **K = `context-hits` = 3, C = `context-chars` = 600**,
retrieval `topk = K`, `mode = auto`, retrieval query = row prompt verbatim. Measured augmented prompt tokens:
identity max 346, dialogue max 330, IR max 321, code max 470 (all << 896 budget).

Prompt conventions:
- identity / dialogue: `Question: <prompt verbatim>` (plain utterance).
- IR: `Question: W(u)` where `W(u) = "任务: 将意图转换为 Hypercube IR JSON\n输入: " + u + "\nIR:\n"` (data/eval/ir_eval and
  teacher IR already wrapped; apply idempotently).
- code: `Question: <code prompt verbatim>` (data/code_eval/* prompt).
- `no_memory` ablation: omit Context (plain prompt; h2cli `-no-mem-context`; infer_rag `--rag off`).
- `random_retrieval` ablation: each row receives another row's hits (same task, deterministic seed 20261219);
  infer_rag `--rag random`.
- `broken_compress` ablation: same prompt format with memory-agent's broken-compress index as `--rag-index`.

## 3. Train-only RAG index

Canonical index (memory-agent): `/ship-ai/Hydrogen/h2-hotfixed/memory/index/h2_hotfix_rag_raw.h2mi`
(alias `h2_rag_raw_llm.h2mi`, byte-identical); h2mem binary `memory/bin/h2mem-linux-amd64`.
Corpus snapshot: `memory/corpus/hotfixed/train_docs.jsonl` + `doc_source_map.csv`; docs are hotfixed teacher
train rows (identity/dialogue/IR/code/memory) + lead_identity train + code_train_synth, text = `Q: <prompt>\nA: <answer>`;
canonical RAG-aware snippets (identity/dialogue `Q: <prefix> A: <answer>`; IR/code/memory answer-first).
**No eval/test rows in the index**: guards exclude data/eval/*, data/code_eval/*, eval/data/* supplement, teacher val/test,
and near-dup prompts (memory-agent guard report). Only the frozen snapshot is indexed; later data rows are not used.

`FINAL_INDEX_INFO`

For training rows that are themselves in the index, self is removed (hits computed top-(K+8), self doc dropped via
`doc_source_map.csv` source_id, then first 8 kept); training uses `hits[:3]` at K=3/C=600.

## 4. Inference CLI

`llm_train/infer_ref.py`: plain .h2m generation (same CLI as H2: `--model --in --out --max-new --greedy`).
`llm_train/infer_rag.py`: RAG-aware generation:

@@@bash
python infer_rag.py --model ../models/tinyllm_hotfix_hc.h2m --in tasks.jsonl --out preds.jsonl \
  --max-new 256 --greedy --rag on \
  --rag-index ../memory/index/h2_hotfix_rag_raw.h2mi --h2mem ../memory/bin/h2mem-linux-amd64 \
  --context-hits 3 --context-chars 600 --batch-size 32 --device cuda
@@@
`--rag off` = no_memory; `--rag random` = random_retrieval; `--rag-index <other.h2mi>` = alternate index
(e.g. summary / broken_compress); `--rag-cache hits.jsonl` uses precomputed hits; `--save-augmented` writes rows with
`prompt` = augmented prompt and `original_prompt`. Output rows: `{id, response, new_tokens, latency_ms}`.

Prebuilt augmented prompts (for eval-agent/android parity, no retrieval needed): `results/llm/rag_eval_prompts/`:
`{identity_eval,dialogue_eval,ir_eval,code_eval_promptheldout,code_eval_funcdisjoint}_{plain,rag,rag_random}.jsonl` +
`manifest.json`. `*_rag.jsonl` prompt fields are final K=3/C=600 augmented prompts; `*_plain` are plain prompts.

## 5. Parity evidence

- Python `rag.build_aug_prompt` == Go h2cli `augmented_prompt` byte-for-byte on train_early index (android-agent
  and llm-agent independent checks), including symbol-before-path, byte-used/rune-truncate quirk, `[i] ` not counted.
- H2M1 model parity: android-agent h2cli verified on early H2 artifacts and will verify final hotfix models
  (greedy prompt ids/gen ids/argmax/max|Δlogit|) with RAG on/off and max_seq=1024 (§7 truncation).
- The hotfix tokenizer differs from H2 (retrained from scratch on hotfix train text); always use manifest tokenizer.
`FINAL_PARITY`
## Evaluation authority and sensitivity (frozen 05:20-05:22Z)

The independent eval-agent harness (`results/eval/{identity,ir,code,code_by_set,main}.csv`, `README.md`, `manifest.json`) is
authoritative. Frozen official strict identity (identity_eval 268, max_new=96):

| variant | strict overall | strict refusal (108) | strict non-refusal (160) |
|---|---|---|---|
| base (711c3139) | **73.51%** | 50.00% | 89.38% |
| hc (f9d50709) | **76.87%** | 53.70% | 92.50% |
| hc_rand (48673b92) | **82.46%** | 82.41% | 82.50% |
| nomem (8ffe6f3d) | 61.19% | 19.44% | 89.38% |
| H2 base / hc / hc_rand | 25.37 / 29.10 / 20.90% | 13.89 / 9.26 / 12.96% | 33.12 / 42.50 / 26.25% |
| teacher (Qwen4) | 100% | – | 100% |

**Target >80% under frozen strict: FAIL for base and hc; PASS only for hc_rand.** Sensitivity points (not official):
- Loose / gold-keyword-assisted eval-agent variant (earlier run, max_new~160): base 84.70, hc 84.70, hc_rand 82.84, nomem 63.43%
  (refusal 76.85/73.15/83.33/25.00) — the source of stale '84.70 PASS' quotes.
- llm-agent harness (lenient keyword-OR rubric, max_new 96/256/320): 86.57 / 85.45 / 82.84 / 63.81% → PASS all three.
- Runtime Go h2cli (max_new=64, strict, hc RAG on): 79.85% (identity 89.66%, refusal 61.11%, non-refusal 92.5%) → FAIL-marginal.
- Sensitivity: strict refusal recall depends on generation length (max_new 96 vs 160: hc 53.70% vs 73.15%) and refusal rubric;
  non-refusal accuracy is stable (89.4 / 92.5 / 82.5). Paraphrase 106: 79.25/80.19/79.25/59.43; perturb 38: 86.84/94.74/89.47/65.79.
- IR (179, same rows both harnesses): strict base valid 94.4 / intent 57.0 / field 55.8; hc 95.5 / 57.5 / 57.0; hc_rand 84.9 / 46.9 /
  48.7; nomem 92.2 / 53.1 / 51.2; H2 93.3/65.4/68.6, 92.2/65.9/67.6, 88.3/72.6/69.7 → hotfix below H2 on intent/field in BOTH harnesses.
- Code strict (366 = PH 200 + FD 150 + paraphrase 16): PH pass-all base 17.0% (34/200; tested 34 of 143), hc 18.5% (37/200; 37 of 100),
  hc_rand 21.0% (42/200; 42 of 170), nomem 9.0% (18/200; 18 of 146); unit micro 25.03/39.40/26.12/14.52%; compile
  71.5/50.0/85.0/73.0%; FD pass 0% all (compile 56.7/33.3/79.3/32.0); paraphrase pass 0%; H2 0%.
- Hypercube: no stable advantage (hc_rand best strict identity + code compile; hc slightly best IR valid/intent); RAG causal.

Full tables and rubric comparison: llm_train/README.md §0, §7, §7.1, §8; root README corrections suggested in
llm_train/ROOT_README_CORRECTION.md (root README is lead/verifier-owned).
