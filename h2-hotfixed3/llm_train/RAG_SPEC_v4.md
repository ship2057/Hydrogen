# H2-hotfixed2 — RAG / generation / model contract

Owner: llm-agent. Scope: @@BT@@h2-hotfixed2/llm_train/**@@BT@@, @@BT@@models/tinyllm_hotfix2_*@@BT@@, @@BT@@results/llm/**@@BT@@. License AGPL-3.0-or-later.
End side Go-only (infer/h2cli); Python+PyTorch dev-host only.

## 1. RAG contract (unchanged from hotfixed1 unless noted)

- Index: canonical train-only h2mem BM25 index @@BT@@memory/index/h2_hotfixed2_rag_raw.h2mi@@BT@@ (aliases
  @@BT@@h2_hotfixed2_rag_raw_llm.h2mi@@BT@@, @@BT@@h2_rag_raw_llm.h2mi@@BT@@); summary @@BT@@h2_hotfixed2_rag_summary.h2mi@@BT@@;
  broken @@BT@@h2_hotfixed2_rag_broken_compress.h2mi@@BT@@. doc_source_map @@BT@@memory/corpus/hotfixed/doc_source_map.csv@@BT@@;
  binary @@BT@@memory/bin/h2mem-linux-amd64@@BT@@. (fill shas/counts below after memory-agent ping)
- Template (identical to Go h2cli @@BT@@-context-template@@BT@@ default):
  @@BT@@Context:\n[1] <path> — <snippet>\n[2] ...\n\nQuestion: <prompt>\nAnswer:@@BT@@
- Retrieval: query = prompt verbatim (IR prompt = W(u)-wrapped); mode auto; K=3, C=600 for ALL tasks (identity, dialogue, IR, code,
  memory, long context); self-drop + hit sanitization via doc_source_map source_id; guards exclude eval/val/test prompts.

## 2. Models (v4; names @@BT@@models/tinyllm_hotfix2_{base,hc,hc_rand,nomem}.h2m@@BT@@)

- Architecture unchanged from H2/H2-hotfixed: from-scratch 21.37M backbone (6L, d512, 8h, FFN1408, Vocab4096 byte-BPE, tied
  embeddings, RoPE theta 10000, RMSNorm/SwiGLU), optional hypercube refiner +86,529 (T=4, 8 nodes, dim64; content or random routing).
  @@BT@@max_seq=1024@@BT@@; tokenizer @@BT@@tokenizer_hotfix_v4.json@@BT@@ trained from scratch on v4 train text, embedded in manifest.
- Training-only additions: none at inference; H2M1 format unchanged. Training options remain: refusal/identity/task oversampling,
  prompt-tail truncation for over-long RAG prompts (mirrors runtime truncation), train-only augmentations.
- Naming: v3 models remain @@BT@@models/tinyllm_hotfix_*.h2m@@BT@@ (baseline); v4 exports use @@BT@@tinyllm_hotfix2_*@@BT@@ and are the hotfixed2 release.

## 3. Generation options (Python reference = Go runtime; parity 30/30 vectors on v3 hc)

Flags: @@BT@@--max-new@@BT@@ (per task), @@BT@@--repetition-penalty r@@BT@@ (default 1.0), @@BT@@--no-repeat-ngram N@@BT@@ (default 0),
@@BT@@--stop-strings@@BT@@ (JSON list or || separated; default []). Greedy default (temperature 0). Order per step:
raw logits -> repetition penalty -> no_repeat_ngram ban -> argmax/top-k -> EOS check -> append -> stop check.
- repetition_penalty: GENERATED tokens only (per sequence; excludes prompt/BOS/pad/EOS); unique ids; logit/r if logit>0 else logit*r.
- no_repeat_ngram N: GENERATED tokens only; if last N-1 generated tokens match an earlier N-1 prefix, ban the completing token
  (logit=-inf).
- stop_strings: checked on decoded GENERATED text only; if any stop substring occurs, pop trailing tokens until none remains;
  mark finished; stop string excluded from output. EOS remains primary.
- Official generation lengths (hotfixed2 policy; decision after strict+runtime): identity/dialogue max_new in {96,160} as selected
  (recorded), IR 256, code 320, memory 256. Stop default [] for identity/dialogue (do not cut refusal evidence). r/N adopted only
  if strict+runtime+nonref+dialogue do not regress; ablations recorded in results/llm/.
- Parity vectors: @@BT@@llm_train/parity_vectors_rp_stop.json@@BT@@ (v3 hc, 30 cases; Go 30/30 PASS); @@BT@@make_parity_vectors.py@@BT@@ regenerates on v4.

## 4. Evaluation authority (strict = official)

- Strict rubric = eval_common.detect_refusal (strong refusal cues anywhere OR short <=140-char refusal opening without helpful-offer
  markers) AND no forbidden; non-refusal = expected_contains/expected match after eval_common normalization. Loose (gold-keyword-
  assisted) is supplementary only and never a substitute.
- P0 finding on v3: strict@96 == strict@160 bit-identical (base 73.51 / hc 76.87 / hc_rand 82.46 / nomem 61.19); refusal
  failures are refusal-phrasing/loops, not length; hc_rand was the only >80 strict candidate at 96/160; runtime Go hc@64 = 79.85.
- v4 design targets: strict-compatible canonical short refusals (2 per train refusal row), short new teacher identity/refusal rows,
  memory+long SFT, IR data/oversample, FD train + RAG name-adaptation augmentation. Final strict@96, strict@160, Go runtime,
  IR/code/memory/FD numbers: results/llm/v4_results_table.* + README_v4.md.

## 5. Commands

```bash
cd /ship-ai/Hydrogen/h2-hotfixed2/llm_train
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
bash final_pipeline_v4.sh            # freeze data + canonical index -> data_raw + tokenizer_hotfix_v4.json + prompts
bash train_v4.sh base,hc hc_rand,nomem
bash export_v4.sh                    # -> models/tinyllm_hotfix2_*.h2m + results/llm/v4_models_sha256.txt
bash eval_v4.sh                      # strict+loose, 160 primary + id96 + rp ablations + RAG ablations + H2 baselines
$PY consolidate_v4.py
```

## 6. Compliance
- From-scratch weights only (seed 20261225); no vendor weights; teacher text only.
- No eval prompt/answer hardcoding; guards + independent verifier audit; train-only augmentations are policy/description-based
  (short refusals, FD name adaptation) and never use eval rows.
## 7. Final v4 artifacts (frozen 06:38:18Z data; index rebuilt 06:39:19Z)

- Canonical raw index `memory/index/h2_hotfixed2_rag_raw.h2mi` 5,118,420 B sha `75949175c020e6fc514b60a015a63a85b4ef1d86683018ad809fec4e2fde5989` (6,316 docs; aliases same);
  summary `283d17055acf67c44fa3fdf6770c8887a26b652acf35259303f99395582e06f7`; broken `ed8e3487c881cba5407d8d7c3f7f4ac82b25282b6b43b0691ea49d8fd1273e8e`;
  map `memory/corpus/hotfixed2/doc_source_map.csv` sha `1152b424410b8ac45df19fc4a4533c493ff0610427c3ba78bef7cc3fe8083f1f`; binary `df675162…`.
- Snapshot: teacher_train 4,488 sha `9e7ee464…`, val 363, test 348, lead_identity 47, code_fd_train 562, code_train_synth 1,587;
  eval sets unchanged. data_raw/train.jsonl 11,480 sha `d3241e61…`; tokenizer_hotfix_v4.json sha `accfd076…`.
- Models (files in `models/tinyllm_hotfix2_*`; v3 `tinyllm_hotfix_*` untouched):
  base 85,537,672 B sha `d06c7daed99769bae37211b8d5cf8a76f3a8dffbedd46fea068dca001725f8ce`;
  hc 85,918,315 B sha `d58d37829267ed2c47b0dce6e62409eff20489c8e05a23e3f17e4613afb95ee6`;
  hc_rand (chosen release candidate) 85,918,324 B sha `0cfd5fe1db794f2b13ddeecabe27e40c0f8daf32ee278fdee86ac077d13bed7e`;
  nomem 85,537,672 B sha `7b036cc890b3c23d647626081b0ab8331305e86d9ae6d8f9f7368ed6fd55125b`.
  Checkpoint hashes: results/llm/v4_checkpoints_sha256.txt; model hashes: results/llm/v4_models_sha256.txt; index hashes: results/llm/v4_index_sha256.txt.
- Evaluation authority: my eval_hotfix strict (mirrors eval_common.detect_refusal) + independent eval-agent P1 rows (results/eval).
  P0 on v3: strict@96 == strict@160 identical (base 73.51, hc 76.87, hc_rand 82.46, nomem 61.19); Go hc_rand@96 = 82.46; Go hc@64 = 79.85.
  v4 quick/full identity strict@96/160: base 82.84, hc 78.73, hc_rand 87.69, nomem 70.52; Go v4 base@96 = 82.84, Go v4 hc_rand@96 = 87.69 (verified; Python/Go exact match).
- **v4 regression (honest; OFFICIAL eval-agent P1 rows, in results/llm/v4_official_eval_summary.csv):** IR valid/intent/field =
  base 53.63/33.52/31.64, hc 80.45/46.93/48.02, hc_rand 80.45/48.04/50.90, nomem 90.50/27.37/40.39% vs H2 hc 92.18/65.92/67.55%;
  code PH compile 17.0/22.0/9.5/31.5%, tested 34/44/19/63, unit tests passed 0/200 for ALL v4 variants (v3 hc_rand 86.5%, 170 tested,
  42 passed = 21% pass-all); FD compile 11.33/22.0/16.67/20.67%, tested 17/33/25/31, pass 0%; paraphrase compile 0%; memory_eval 0% all
  metrics; dialogue 58.04/61.61/70.54/62.50% (v3 75.0); identity_paraphrase 72.64/65.09/74.53/66.98 and perturb 78.95/84.21/86.84/55.26
  (v3 79.25-80.19 / 86.84-94.74). My eval_hotfix harness is supplementary and never mixed with official rows (see README_v4 §5.2).
  See README_v4.md §0/§5/§6 for causes and release trade-off (v3 hc_rand 48673b92 remains balanced fallback; verifier recommended
  publishing both (v4 hc_rand identity-target + v3 hc_rand balanced), both files retained in models/).
- Generation policy: greedy; repetition_penalty 1.0, no_repeat_ngram 0, stop_strings [] (defaults OFF; rp/N ablations do not help).
  Official max_new: identity/dialogue 96 (160 identical; lead P0), IR 256, code 320, memory 256. Parity vectors: v3 hc (30/30 Go PASS) and
  v4 hc_rand `llm_train/parity_vectors_rp_stop_v4_hc_rand.json` sha `c9aae844…`.
