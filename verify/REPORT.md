# Hydrogen H1 — Independent Verification Report

**Verifier:** independent agent `verifier` (shared task `task-3`). **Write scope:** `hydrogen_h1/verify/**` only; all deliverables read-only.  
**Verification window:** 2026-12-18 21:15 – 23:55 CST (snapshot at 21:16 CST).  
**Contract:** `hydrogen_h1/DESIGN_H1.md` v1.5 (frozen), `README.md`, exported `.h1m` manifests, frozen Go CLI/Android artifacts, eval CSVs and raw logs.  
**Independence:** every oracle check below was implemented from scratch under `verify/scripts/` (own numpy reference, own model parser, own replay, own image/retrieval/ablation recomputation, own FID/CLIP/LPIPS/attr scripts, own APK/evidence audit). No lead Python/Go code is imported at verification time. `train_export/model.py` and `infer_go/h1/*.go` were read only as the architecture/op spec and cross-checked against the independent reference (agreement 6.4e-8); Go outputs are the delivered reference and are compared against the independent reference, not vice versa.

## 0. Verdict

**PASS — no blocking FAIL, no unresolved blockers.** See §14 for the full gate table. Headline evidence:

- **Old workspace untouched:** `tesseract_img/**` and all old workspace artifacts match the pre-snapshot (`changed=0, removed=0, added=0`; see §1; a transient +11/-11 stray-file event caused by eval-agent's v4 probe is documented and fully reverted).
- **Model files:** 128 / 256 / 4 variants verified byte-level and structurally (header, trailer SHA-256, file SHA-256, manifest, exact 101/97 tensor layout, finite weights, param counts 1,922,186 / 1,924,250 / 2,159,242, vocab/memory/state accounting) with **0 issues**.
- **Independent replay (Go CLI vs my NumPy reference, float64):** 128 open 87 prompts, 128 test 200 prompts, 256 60 prompts, all 11 ablations × 2 seeds × 14 prompts: worst pixel difference **1 LSB**; **100.000%** of pixels ≤1 LSB; 0.0003% pixels differ at all; PSNR ≥92 dB on every prompt; tokens / retrieval slots / pairing / layout / routing / canvas / state all match (float diffs ≤4.4e-7).
- **Content addressing:** consistent memory-slot permutation yields byte-identical PNGs (150/150 ablation preds + 21/21 CLI probes); shuffled keys / permuted values drop PSNR by ~7 dB; wrong prompt follows wrong prompt 100% and drops expected-target PSNR 100%; no target/label/slot/answer input exists at inference (flags, source, `strace`, dependency scan all clean).
- **Ablations:** memory (`no_mem` −2.94 dB vs same-budget `full_s750`, `no_memory` −5.73, `random_retrieval` −6.38), compression (`broken_compress` −6.31; `no_comp` −0.78 vs same-budget and 5× larger state), execution (`no_exec` −4.02; `mlp_only` −0.47 same-budget) all show the expected drops; routing interventions are small and routing is collapsed to a near-one-hot schedule (`sparse` byte-identical to full) — reported as a negative result, not overclaimed.
- **Metrics (independently recomputed/audited):** all 3,900 rows of `image_metrics.csv` (MSE/PSNR/SSIM) and all 3,900 rows of `attr.csv` reproduce exactly (within CSV rounding); FID: full_128_zh **256.7636** and both real split-half baselines match my independent recomputation exactly; CLIP: 2,800 rows formula/prompt audited + 6×4-pair independent subset Δ=0.0; LPIPS: 3,900/3,900 ok after incident fix + subset Δ=0.0; v4 comparison protocol/fairness audited with honest mixed result (v4 better FID/CLIP, H1 better LPIPS/scope) (§7–§8).
- **Android:** APK static audit 0 issues (zero permissions, no INTERNET, v2+v3 debug signature, assets/libs byte-identical to frozen models/CLI builds, PIE ELF, no network API refs); emulator evidence independently re-verified against frozen host CLI (6/6 device PNGs == host regen, debug JSON equal, 233/0/5 checks, 269/0/5 harness, 23 screenshots, airplane-mode evidence; §10); real device / arm64 runtime / NPU / GPU / human blind review remain **UNRUN** (§13). **Gate summary: 44 gates — 39 PASS, 0 FAIL, 5 UNRUN** (§14).
- **Quality caveats honestly documented:** output images are small, soft/blurry icons; single-object shape accuracy is only ~50% (pair-any ~38%), pair held-out word-order template fails (PSNR 9.2 dB), bg-color pairing is weak (85.19% is_bg for bgcolor), 256 was early-stopped at 75 fine-tune steps. README/DESIGN report these; this report independently confirms them.

## 1. Old workspace snapshot & integrity

- **Pre-snapshot** (`verify/old_snapshot/pre.tsv`, `meta.json`): captured **2026-12-18T13:16:12Z** (21:16 CST), before any heavy H1 artifact existed. Scope: everything under `/home/ship-2057/dsh-space/tai` except `hydrogen_h1/` — i.e. `tesseract_img/**` (17,482 files) plus all 15 old top-level entries (`tables`, `tesseract`, `tesseract_b012`, `tesseract_c1`, `tesseract_cam1`, `tesseract_n1`, `tesseract_w`, `tesseract_w3a`, `tri-state-ca`, `README_投稿说明.md`, `tesseract_short_paper_zh.{md,pdf,tex}`, `Tesseract_submission_package.zip`). Recorded: path, kind, size, mtime (epoch), SHA-256, symlink target. Totals: **25,836 files + 2 symlinks, 1,925,888,254 bytes**; snapshot took 4.87 s (`verify/scripts/snapshot_old.py`).
- **Transient event (documented for transparency):** between 21:16:50 and 21:17 CST, eval-agent's v4 baseline probe wrote 11 stray default-output files `tesseract_img/text_cond_alias_32_text_L*.png`; the first post-snapshot check saw `added=1` and I alerted the lead. Lead removed all 11 and instructed eval-agent to use explicit `-out` under `/tmp` or `hydrogen_h1/`. Check at 13:18:30Z: **changed=0, removed=0, added=0**. Check at 14:15:25Z: **changed=0, removed=0, added=0**.
- **Final check (2026-12-18T15:36:03Z / 23:36 CST):** `changed_count=0, removed_count=0, added_count=0`; `tesseract_img_pre_count=17482, tesseract_img_changed=0, tesseract_img_removed=0, tesseract_img_added=0`; current file count = pre file count = 25,838 (`verify/out/old_integrity.json`, `verify/scripts/check_old.py`). All 25,836 old files + 2 symlinks byte-identical; no old file removed or added.
- **Old v4 baseline artifacts used read-only** (hashes unchanged in snapshot): v4 CLI `dd3a364d…`; `text_params32.bin 4b597b01…`, `text_params64.bin ad21062f…`, `labels.json 32f92d7d…`, `aliases.csv 9a6547db…`; old APKs `tesseract_img-alias-debug.apk 6a0d1992…`, `tesseract_img-text-debug.apk 2df785d8…`, `tesseract_img-debug.apk 538c0b55…`.

## 2. Data contract audit (`verify/scripts/audit_data.py`, `audit_images.py`)

- **Vocab** (`data/vocab.json`, also embedded in every `.h1m`; sha256 `bf1a977b…`): 145 tokens = 1 pad, 1 unk, **50 shape** (13 shapes, 35 zh aliases + 13 en + checkerboard/grid extras), **33 color** (10 colors, 23 zh aliases + 10 en), 60 function/template tokens; `max_tokens=16`; slots `shape=0..15, objcolor=16..31, bgcolor=32..47, K=48`. Matches DESIGN §2 and the documented concept/alias lists; all 13 shapes × 10 colors covered.
- **Scenes:** train 6000 / val 300 / test 300; prompts 12000 / 600 / 600 (zh+en per scene). Held-out `(shape*3+color*7)%5==0` pairs: 26 pairs; train 0 held-out scenes; val 300/300 held-out; test 260/300 held-out. Test special buckets verified: 60 scenes / 120 prompts held-out templates (single_bg_wordorder 40 scenes, pair_wordorder 20 scenes), 40 color-omitted, 13 count=2, 7 left / 6 right, 30 single-bg, 40 pair-plain, 40 pair-bg. Train covers all 13 shapes and 10 colors. `targets: {128,256}` present and pointing to existing files (the earlier missing-`targets` mismatch caught during generation was fixed before training).
- **Tokenizer:** independent implementation from DESIGN + published vocab reproduces `token_ids`/`tokens` for **all 13,200 prompts: 0 mismatches**; max content tokens per prompt = 5 (≤8 limit).
- **Images:** 6,600 × 2 targets present, all correct size/RGB. Content-vs-label heuristics (own audit): background color match 6000/6000 train, 300/300 val, 300/300 test; object color present 4431/4431, 270/270, 160/160; color-omitted default black 468/468, 0/0, 40/40; pair scenes show both colors 1101/1101, 30/30, 100/100.
- **Duplicates/leakage:** exactly 1 duplicate 128 target hash in train (`t0446`/`t0767`, both small pink stripes; 256 targets differ); **0 test-128 hashes in train**, no cross-split duplicates.
- **128 vs 256 targets:** same scene semantics but NOT pixel-aligned (per-resolution RNG jitter + texture phase); 256→128 PSNR mean 20.77/21.23/20.88 dB (min 7.37/11.36/9.76; e.g. t0000 34.3 dB, stripes/checker much lower). This is consistent with DESIGN's 'same-scene paired' (not pixel-paired) and matters for interpreting cross-resolution FID; noted in observations.

## 3. Model-file & export verification (`verify/scripts/verify_model.py`)

Independent parser + structural verifier; expected tensor table derived independently from DESIGN v1.5 equations (101 tensors for full/no_mem/mlp_only/full_s750; 97 for no_comp; `dec.fc1` input 163 = 48+8+48+48+11 canvas skip). All six models: **issues = []**.

| model | bytes | file SHA-256 | content (model) SHA-256 | variant/flags | tensors | params | step | checkpoint matched | val MSE |
|---|---:|---|---|---|---:|---:|---:|---|---:|
| `h1_128.h1m` | 7,706,355 | `fb015840…` | `b65ba57d…` | full / 0 | 101 | 1,922,186 | 2000 | `h1_128_full_best_final.pt` | 0.00933 |
| `h1_256.h1m` | 7,714,607 | `8b315242…` | `378c7cbb…` | full / 0 | 101 | 1,924,250 | 75 | `h1_256_full_best.pt` | 0.01077 |
| `variants/h1_128_full_s750.h1m` | 7,706,364 | `aa29227a…` | `ab658ef1…` | full / 0 | 101 | 1,922,186 | 750 | `h1_128_full_step750.pt` | 0.01157 |
| `variants/h1_128_no_mem.h1m` | 7,706,365 | `2ece06ef…` | `1ce39710…` | no_mem / 1 | 101 | 1,922,186 | 750 | `h1_128_no_mem_best.pt` | 0.02838 |
| `variants/h1_128_no_comp.h1m` | 8,654,297 | `41cd8197…` | `4ede617e…` | no_comp / 2 | 97 | 2,159,242 | 750 | `h1_128_no_comp_best.pt` | 0.01312 |
| `variants/h1_128_mlp_only.h1m` | 7,706,371 | `756ce41c…` | `61d5e5e1…` | mlp_only / 4 | 101 | 1,922,186 | 750 | `h1_128_mlp_only_best.pt` | 0.01328 |

(Full hashes in `verify/out/model_audit.json` and Appendix C.)

- Header/format: magic `H1M1`, version 1, reserved 0, header pad bytes 40–63 zero, flags = variant code (0/1/2/4), `total_len == 64+manifest+vocab+weights+32 == file size`; trailing 32 B = SHA-256(header‖manifest‖vocab‖weights) exactly; manifest `vocab_sha256`/`weights_sha256` match the actual bytes; `file_sha256` = full-file SHA-256; all weights finite (no NaN/Inf).
- Tensor layout: all 101/97 offsets strictly contiguous from 0, no gaps/overlaps, shape product == numel, sum numel == `weights_len/4` == manifest `num_params` == independently derived expected count (1,922,186; 1,924,250 for 256; 2,159,242 for no_comp; +2,064 for 256 comes from route.fc2 D=8→10).
- Config checks (all models): res 128/256, cells 16/32, patch 8, D 8/10, d_model 128, 4 layers, 4 heads, FFN 256, max_tokens 16, d_key 64, d_h 48, z_dim 256, raw_dim 4096, K=48, Q=8, top-k=2, T=4, mlp/init/dec hidden 96, local_dims [0,1,4,5] / [0,1,5,6], use_memory/use_compress/use_hypercube consistent with variant.
- Parameter breakdown (128): text encoder 559,168; pair+layout 1,161; memory 15,360; compress 1,114,624; init/route+film 157,904; hypercube 11,761; decoder 62,208 = **1,922,186** (matches README §2). Text encoder is 0.56M (below the 1–10M design lower bound; recorded honestly; total 1.92M).
- Memory bank: keys 48×64×4 = 12,288 B + values 48×4×8×8×4 = 49,152 B = **61,440 B**; 13 shape-slot masks mean 0.118–0.286, spare slots absmax 0.021 (near-zero, small learned drift).
- State accounting (manifest vs CLI): compressed = z 1,024 + canvas 2,816 = **3,840 B**; raw = raw 16,384 + canvas 2,816 = **19,200 B**; memory **61,440 B**; execution state X = 49,152 B (128) / 196,608 B (256). CLI agrees on all tags. `no_comp`: compressed=raw=19,200. **Observation:** manifest `state_accounting.memory_bytes` is 61,440 even for `no_mem` (allocated bank) while CLI `state.memory_bytes`=0 when memory is unused — document as allocated vs used; not a functional issue.
- `infer_go/models/manifest.json`: schema `hydrogen_h1_assets_v1`, non-empty `vocab_sha256` (`bf1a977b…`), entries for h1_128/h1_256 match file hashes, bytes, params, variants. Source checkpoints SHA-256 match the current checkpoint files for all six models.
- **Note on version churn:** architecture was iterated v1.0 → v1.5 during the session (cells 8→16, patch 16→8, layout head, premultiplied canvas, local sparse dims, layout-conditioned wiring, decoder canvas skip). v0 checkpoints are archived under `train_export/archive_v0_cells8/`; a stale v0 `h1_128.h1m` existed until 22:51 and was explicitly excluded from audit; all results in this report refer to the frozen v1.5 artifacts listed above.

## 4. Independent replay: Go CLI vs my NumPy reference (`verify/scripts/h1_ref.py`, `replay.py`, `replay_ablations.py`)

**Reference validation (before comparing to Go):** my independent NumPy implementation (float64, scipy erf GELU, own tokenizer/attention/retrieval/canvas/compression/routing/hypercube/decoder + Go ablation semantics) was cross-checked against the PyTorch spec `model.py` on random-init weights over 11 variants/ablations × 4 prompts: worst |Δ| = **6.42e-8** (image values); tokens/retrieval/pairing/routing/layout match. The reference mirrors: 8 fixed query slots with padded slots using `H[0]` evidence (training parity), planar canvas with layout shifts + premultiplied object RGB, local_dims + layout-conditioned routing, decoder 11-channel canvas skip, synchronous hypercube update, and final SplitMix64 ablation semantics (permute/random_retrieval/random_routing permutation/fixed_routing full-D/sparse/shuffled_pair/fixed_pair/no_pair/no_exec/no_memory/broken_compress).

**Replay results (Go PNG uint8 vs reference quantized half-up; 1 LSB = 1/255):**

| set | prompts | gen | worst max\|Δ\| | pixels >0 LSB | pixels >1 LSB | % ≤1 LSB | PSNR min / mean | bit-identical prompts |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| 128 open (`prompts_open.json`) | 87 | 70 (+17 errors) | **1 LSB** | 11 / 3,440,640 (0.0003%) | **0** | **100.000%** | 95.05 / 98.38 dB | 59/70 |
| 128 test stratified (every 3rd; 40 held-out-tpl) | 200 | 200 | **1 LSB** | 31 / 9,830,400 (0.0003%) | **0** | **100.000%** | 92.04 / 98.41 dB | 173/200 |
| 256 test stratified (12 held-out-tpl) | 60 | 60 | **1 LSB** | 36 / 11,796,480 (0.0003%) | **0** | **100.000%** | 96.30 / 99.69 dB | 31/60 |
| 11 ablations × 2 seeds × 14 prompts | 308 | 308 | **≤1 LSB** each (11 of 11) | 0–11 per 1,376,256 | **0** | **100.000%** | — | — |

- **Targets:** max ≤2/255 ✅ and >99.9% pixels ≤1 LSB ✅ (both far exceeded: 100% ≤1 LSB, max 1 LSB). Differences are explained entirely by Go float32 storage + float64 accumulation vs my float64 reference (a single pixel out of ~300k lands on a rounding boundary).
- **Debug-vector agreement** (worst over prompts of each set): tokens identical; retrieval top slots 100% equal; retrieval q ≤1.87e-7, cosine ≤1.10e-7, weight ≤9.33e-8; pairing slots 100% equal, prob ≤4.38e-7; layout class 100% equal; routing dim/rot/effective ≤4.12e-7, active top-2 100% equal; canvas ≤3.23e-7; state bytes 100% equal. `canvas_sha256` equality is not required for a float64 reference (SHA over float32; sub-ulp differences flip a few values) — canvas float max diff is ≤3.2e-7, and Go's own canvas SHA is identical under permute_memory.
- **Ablation-by-ablation replay** (28 runs each; mismatched pixels out of 1,376,256): `no_exec` 0, `fixed_routing` 0, `random_routing` 5, `sparse` 2, `no_memory` 2, `random_retrieval` 11, `broken_compress` 4, `no_pair` 4, `shuffled_pair` 4, `fixed_pair` 6, `permute_memory` 2 — all worst 1 LSB; tokens, retrieval slots, pairing, routing-active, canvas and state checks all match (`verify/out/replay_ablations_final/summary.json`).
- **Error behaviour:** 17/17 invalid prompts in the open set (empty, whitespace, unknown words, color-only, function-only, digits, punctuation, English color-only) are rejected by both CLI and reference with JSON error, exit 1, no PNG. Long >16-token prompts are truncated at 16 tokens (content after 16 dropped; if that removes the only shape word → rejected).
- **Resolved discrepancies found during verification (all fixed before freeze and re-verified):**
  1. **Training/inference padded-query evidence mismatch (critical, caught at 21:44):** PyTorch `model.py` gathers `H[0]` for unused of the 8 query slots and runs retrieval for them (padding evidence ends up in raw context, absmax ~1.03), while Go zeroed those slots → output differed by up to 85.7/255 on every test prompt. Lead adopted Option A (Go replicates training; canvas/pairing/debug stay Q-only); verified by replay above.
  2. **Go hypercube asynchronous in-place update (critical, caught at 22:00):** Go read `X[nb]` from a partially updated `X` (Gauss–Seidel) instead of synchronous `X_t → X_{t+1}` as in DESIGN/model.py; output differed up to 105/255. My async simulation matched Go **0 LSB** on 4 prompts, confirming the root cause. Lead fixed with `oldX` snapshot → `newX`; verified synchronous match now ≤1 LSB.
  3. **Go canvas colour channel indexing bug:** `c[3*x+kc]` instead of `c[kc*64+x]` on planar cards; fixed; canvas now matches ≤1.6e-7 (premultiplied layout-aware canvas).
  4. **Architecture revisions v1.2–v1.5:** layout head + canvas shifts, premultiplied object RGB, local_dims, layout-conditioned wiring, decoder canvas skip — all incorporated into DESIGN v1.5 and the reference; final replay confirms them.

## 5. Retrieval, pairing & content-addressing audit

**Retrieval (600 test prompts, 1,790 content queries, 3,580 top-2 retrievals; Go `-debug` JSON independently re-derived; my reference gives identical results):**

| role | n | top-1 | top-2 | top-4 |
|---|---:|---:|---:|---:|
| shape | 800 | 100.00% | 100.00% | 100.00% |
| objcolor | 720 | 98.47% | 100.00% | 100.00% |
| bgcolor | 270 | 85.19% | 97.78% | 100.00% |
| **overall** | **1,790** | **97.15%** | **99.67%** | **100.00%** |

- Role confusion: shape→shape 800/800; objcolor→objcolor 709, →bgcolor 11; bgcolor→bgcolor 230, **→objcolor 40** (bg colour tokens are attracted to the object-colour slot 14.8% of the time; same colour value, wrong role). Per-prompt query counts Q: 1×80, 2×130, 3×190, 4×120, 5×80 (top-k ≤ 2 → ≤10 retrievals per prompt, ≤16 upper bound).
- **Pairing (role-exclusive accuracy, matches README §5.3 exactly when recomputed from raw debug):** obj_slot 89.74% (1,364/1,520 non-bg tokens; shape 89.0%, objcolor 90.56%); is_bg 95.05% (941/990 colour tokens; objcolor 98.75%, bgcolor 85.19%); role 97.26% (1,741/1,790); **exact 89.05%** (1,594/1,790; errors: shape 88, objcolor 68, bgcolor 40). Weakest link: background-colour tokens (85.19% is_bg; 40/270 retrieved as objcolor) — this propagates to bg prompts and is visible in bg PSNR/attr.
- **Consistent slot permutation:** my own random permutation of keys+values in the `.h1m` weights → 40/40 prompts **0 pixel difference**; retrieval slots exactly permuted (`inv(perm)[old]==new` 40/40); weights/cosines identical. Go `permute_memory` (seed 0/1/42): 21/21 probes byte-identical PNG + identical canvas SHA + slots changed; 150/150 ablation preds byte-identical to full.
- **Wrong retrieval / wrong cards (my reference):** shuffled keys only → PSNR 18.36 → **11.15 dB** (−7.21), all 40 prompts changed (mean 15,521 px); permuted values only → 18.36 → **11.39 dB** (−6.97), all 40 changed. Go `random_retrieval` (recomputes cos/weights): PSNR 18.14 → 11.76 (−6.38), retrieval top-1 93.93%→0.67%.
- **Wrong prompt control:** 20 scene pairs: PSNR(own output, own target) mean **20.10 dB** vs PSNR(wrong output, expected target) mean **7.78 dB**; 100% drop on expected target; 100% better on the wrong prompt's own target; CLI output for wrong prompt is byte-identical to the wrong prompt's normal output (5/5 pairs verified).
- **No target/label/slot/answer-index leakage at inference:** CLI flags are only `-model -prompt -out -json -debug -ablate -seed -bench -reps -warmup -selfcheck -list-vocab`; no label/target/slot/answer/index flag. Go source contains no `scenes_`/`images128`/`labels.json`/`results/` reads; `go list -deps ./cmd/h1cli` = 72 stdlib packages, **no `net/*`**; `strace -f -e trace=%file` of a generation in an empty cwd opens only the model, the output PNG, `/proc/self/status`, `/sys/kernel/mm/transparent_hugepage/hpage_pmd_size` — **no data/target files**. 600 debug JSONs carry no target/label paths. Deterministic: same prompt twice / different cwd / `-debug` on/off / different seed for `none` → byte-identical PNG (5/5 prompts).
- **Content-addressing conclusion:** content-addressed retrieval proven (permutation invariance + wrong-key/value drop + wrong-prompt following + no index inputs). Background/pairing role confusion is a model-accuracy limitation, not a leakage/cheating issue.

## 6. Ablation audit (`verify/scripts/audit_ablations.py`; raw preds PSNRs, independent of eval CSV)

150-prompt ablation subset = even-indexed test scenes `t0000,t0002,…,t0298` × zh (watermarked in filenames); `full_sub150` = full model on the same subset; `full_s750` = same-budget 750-step checkpoint. All 19 pred tags cover exact expected sets; 19/19 regenerate byte-identically with full `-debug` JSON identical to saved debug (`audit_preds.py`, 0 issues).

| condition | n | PSNR dB | Δ vs full (same subset) | Δ vs full_s750 | byte-identical to full | note |
|---|---:|---:|---:|---:|---:|---|
| `full` (2000 steps) | 600 | 18.65 | — | — | 600/600 | full_sub150 (same subset) = 18.14 |
| `full_s750` | 150 | 17.20 | −0.94 | 0.00 | 0/150 | +0.94 dB for 1250 more steps |
| `no_mem` | 150 | 14.26 | −3.89 | **−2.94** | 0/150 | memory layer essential |
| `no_comp` | 150 | 16.42 | −1.73 | **−0.78** | 0/150 | worse AND 5× state (19,200 B) |
| `mlp_only` | 150 | 16.73 | −1.42 | **−0.47** | 0/150 | hypercube messages help modestly |
| `no_mem_broken_compress` | 150 | 13.39 | −4.76 | −3.81 | 0/150 | 2×2 worst cell |
| `no_comp_no_memory` | 150 | 11.75 | −6.39 | −5.45 | 0/150 | text-only conditioning insufficient |
| `no_exec` | 150 | 14.12 | −4.02 | −3.08 | 0/150 | execution layer clearly effective |
| `random_routing` | 150 | 17.49 | −0.65 | +0.29 | 0/150 | modest; random cell-pairing + random q/r |
| `fixed_routing` | 150 | 17.81 | −0.33 | +0.61 | 0/150 | near full; routing not content-routed |
| `sparse` | 150 | 18.14 | **0.00** | +0.94 | **150/150** | routing collapsed; top-2 == full effective |
| `no_memory` | 150 | 12.42 | −5.73 | −4.78 | 0/150 | inference-time memory cut |
| `random_retrieval` | 150 | 11.76 | −6.38 | −5.44 | 0/150 | random slots, cos/weights recomputed |
| `broken_compress` | 150 | 11.84 | −6.31 | −5.36 | 0/150 | z=0 |
| `no_pair` | 150 | 17.10 | −1.04 | −0.10 | 57/150 | pair_plain 19.82→16.55, pair_bg 19.07→15.60; single plain unchanged |
| `shuffled_pair` | 150 | 17.36 | −0.79 | +0.16 | 57/150 | pair_plain 17.92, pair_bg 16.07; single plain unchanged |
| `fixed_pair` | 150 | 17.72 | −0.42 | +0.52 | 75/150 | pair_plain unchanged (19.82, standard order == fixed rule); pair_bg 17.39, bg 18.94 vs 20.65 |
| `permute_memory` | 150 | 18.14 | 0.00 | +0.94 | **150/150** | content addressing |

**Per-template PSNR (zh even subset; independent of eval):** full: single_plain/pos/size/count ≈19.5–20.6, single_bg 20.65, **single_bg_wordorder 13.52**, pair_plain 19.82, pair_bg 19.07, **pair_wordorder 9.22**. Pair-wordorder (held-out wording `左边是…右边是…` / `on the left is … and on the right is …`) fails for the full model and every ablation (8.6–10.8 dB) because the wording is unseen in training and the layout/pairing heads mis-assign; `single_bg_wordorder` works partially (13.5 vs 20.7). This is the main capability boundary and is documented in README §5.5/§9.

**Reading (honest):**
- Memory: training variant `no_mem` (−2.94 vs same-budget), inference `no_memory` (−5.73), `random_retrieval` (−6.38) drop clearly; consistent slot permutation leaves output byte-identical → content addressing holds.
- Compression: `broken_compress` −6.31; `no_comp` is −0.78 vs same-budget while needing 19,200 B instead of 3,840 B (5×) → compression is useful, not just a state saving.
- Execution: `no_exec` −4.02 and `mlp_only` −0.47 (same-budget) → message passing contributes; however `random_routing` (−0.65), `fixed_routing` (−0.33) and `sparse` (0.00, byte-identical) show routing is collapsed to an effective near-one-hot, prompt-independent schedule within the layout-conditioned active dims. **Content routing is not claimed**; the useful execution effect is residual refinement. (Effective weights across prompts vary by ≤9.2e-4 per results/retrieval debug diagnostics; my replay confirms active top-2 matches.)
- Pairing/layout: `no_pair`/`shuffled_pair` do not collapse single-object/no-bg prompts (single_plain 19.48 unchanged) but drop pair_plain/pair_bg; `fixed_pair` equals full on standard-order pair_plain and drops on pair_bg/bg. Pair-wordorder failure limits what can be claimed about word-order robustness.
- 2×2 cell: no-mem+no-comp is worst (13.39 with z=0 on no_mem; 11.75 for no_comp + inference no_memory); text conditioning alone cannot recover.
- Budget note: variants were trained 750 steps (same as `full_s750`, +0.94 dB below full@2000); 256 was early-stopped at 75 fine-tune steps (planned 150). DESIGN line 85 still contains a stale '128 主模型 2500 步' phrase before 'full 主模型 2000 步' — should be corrected to 2000 (README §3 is correct).

## 7. Main image / FID / CLIP / LPIPS / attribute metrics

**Image metrics** (600 test prompts; my independent recompute matches eval's `results/metrics/image_metrics.csv` on **all 3,900 rows**: max |ΔMSE| 5.0e-7, |ΔPSNR| 5.0e-5, SSIM on 80 sampled rows max |Δ| 9e-5 — all within CSV rounding; 0 discrepancies):

| tag | n | PSNR mean (dB) | SSIM mean | zh / en PSNR | notes |
|---|---:|---:|---:|---|---|
| full (128, 2000 steps) | 600 | **18.65** | 0.6964 | 18.09 / 19.21 | pair 17.32; bg 17.79 / no-bg 19.57; held-out-tpl 13.91 (pair_wordorder 9.57); color-omitted 17.63; count2 20.30 |
| full_256 (256, 75 steps) | 600 | **18.33** | 0.7791 | 17.73 / 18.93 | pair 16.93; bg 17.51 / no-bg 19.22; held-out-tpl 13.80 |
| full_sub150 (even-zh subset) | 150 | 18.14 | 0.6811 | 18.14 / — | same-budget reference for ablations |
| full_s750 | 150 | 17.20 | 0.6601 | 17.20 / — | +0.94 dB from 750→2000 steps |

**Attribute metrics** (eval classifier; audited: trained ONLY on real train split 6000 images, `val = train id%10==0`, real test targets used only for evaluation; meta files in `analysis/classifier/`; my independent recomputation of all 3,900 `attr.csv` rows — correctness flags + targets vs scene parse — gives **0 mismatches**):

| set | n | shape single / pair-any | color single / pair-any | bg | count |
|---|---:|---|---|---:|---:|
| real test targets (classifier ceiling) | 300 | **98.0% / 73.0%** (pair-left 48.0%) | **100.0% / 94.0%** (pair-left 60.0%) | **100.0%** | **100.0%** |
| full (128) | 600 | **50.0% / 38.0%** (overall 46.0%) | **81.0% / 60.0%** (overall 74.0%) | **88.2%** | **90.0%** |
| full zh / en | 300 / 300 | 45.5% / 54.5% (single) | 79.5% / 82.5% (single) | 83.3% / 93.0% | 83.0% / 97.0% |
| full_256 | 600 | **43.3% / 37.0%** (overall 41.2%) | **74.8% / 53.5%** (overall 67.7%) | **86.7%** | **91.5%** |
| full_sub150 | 150 | 42.0% / 36.0% | 81.0% / 60.0% | 85.3% | 82.0% |
| full_s750 | 150 | 39.0% / 32.0% | 61.0% / 46.0% | 83.3% | 82.0% |

- **Interpretation (honest):** with a classifier that reaches 98% single-shape / 100% single-colour / 100% bg / 100% count on real targets, the 128 model reaches only **~50% single-object shape**, 38% pair-any shape, 81% single colour, 60% pair-any colour, 88% bg and 90% count on its own generations. Generated images are coarse, soft icons; shape fidelity is the weakest axis, and 256 (75-step) is slightly weaker overall than 128. These numbers are reported as-is in README §5.1/§5.5/§9 and are consistent with my visual inspection of `results/grids/{full_128_zh,full_128_en,full_256_zh}.png` (recognisable layout/count/colour blobs; shapes approximate; 256 softer).
- **Independent weak-classifier cross-check (`indep_attr.py`, own MLP on 32×32, train-only):** real-target accuracy shape 51.5% single (too weak for shape claims; not used); colour 96.0%, bg 96.0%, count 95.7%. On full generations: colour 65.2% (single 78.8), bg 84.7%, count 87.3%, shape 22.7% (lower bound only). Direction agrees with the CNN: generated images are measurably harder than real targets on colour (−31 pp), bg (−11 pp) and count (−8 pp); shape classifier differences make absolute shape numbers classifier-dependent (eval CNN 50% vs weak MLP 23%), so headline shape numbers come from the audited CNN + visual inspection, not from the weak MLP.
- **Image-metric vs attribute note:** PSNR is against the paired target (which includes random jitter/shadow/texture), so it is only a reference; FID/CLIP/attribute tables are the primary quality view. `pair_wordorder` (held-out wording) drags bucket means (PSNR 9.57 dB; 10 scenes).

**FID (InceptionV3 pool3, 2048-d; resize 299 BICUBIC, `transform_input=True`; main = zh 300 generated vs 300 real 128 targets; real split-half 150 vs 150 baseline):**

- **Independent recomputation (`verify/scripts/recompute_fid.py`, own InceptionV3 loader/features/Frechet formula, no eval imports):** full_128_zh = **256.7636**, split-half real 128 = **42.0530**, split-half real 256 = **46.0768** (real 256 targets). Eval's `fid_h1.csv`/log reports **identical values to 4 decimals** (256.7636 / 42.0530 / 46.0768): feature extraction, resize/normalization, covariance (ddof=1), `sqrtm` and small-n treatment agree between independent implementations. This is the strongest possible FID cross-check for the primary row.
- Protocol notes/caveats (must be repeated in README/results README): n=300 vs 300 (published FID uses 10k–50k; high variance, small-n caveat); BICUBIC + `transform_input=True` differs from `pytorch-fid` defaults (bilinear/resize 299, transform_input=False) → absolute numbers are **not** comparable to published v4/FID values; even real-vs-real split-half is 42.1/46.1 on this held-out-pair test set; generated-vs-real FID ≈ 257 is high (soft icons vs sharp textured targets) and is used only for **within-report relative comparisons**; 128 and 256 use different target resolutions/sets (not directly comparable); en is supplementary.
- 11 inference-intervention tags are recorded **UNRUN** for FID in `fid.csv` by design (compute budget); they are covered by PSNR/SSIM/attr/CLIP/LPIPS. Trained variants + `full_s750` + `full_sub150` + `full_256` FID rows depend on eval's remaining FID pass — see table below / §13.

| FID row (`fid_h1.csv`) | n gen vs real | FID | note |
|---|---:|---:|---|
| full 128 zh (primary) | 300 vs 300 | **256.7636** | == my independent 256.7636 |
| full 128 en (supplementary) | 300 vs 300 | 257.9267 | en encoder/prompt side |
| full 128 all (suppl.) | 600 vs 600 | 255.1727 | targets repeated per language |
| full_256 256 zh | 300 vs 300 | **296.6733** | different target set/resolution; not comparable to 128 |
| full_256 256 en | 300 vs 300 | 299.4988 |  |
| full_256 256 all | 600 vs 600 | 295.2958 |  |
| full_s750 128 zh | 150 vs 150 | 261.6841 | same 150 subset |
| full_sub150 128 zh | 150 vs 150 | 255.6960 | full on 150 subset (best among 150-zh tags) |
| mlp_only 128 zh | 150 vs 150 | **238.3185** | **lowest FID — blurry outputs are rewarded by FID; PSNR 16.73 & attr far below full** |
| no_comp 128 zh | 150 vs 150 | 260.3223 | ≈ full_s750 (261.68) despite PSNR 16.42 vs 17.20 |
| no_mem 128 zh | 150 vs 150 | 319.6149 |  |
| no_mem_broken_compress 128 zh | 150 vs 150 | 345.2343 |  |
| no_comp_no_memory 128 zh | 150 vs 150 | 349.3182 | worst |
| real split-half 128 | 150 vs 150 | 42.0530 | == my independent; finite-sample baseline |
| real split-half 256 | 150 vs 150 | 46.0768 | == my independent; finite-sample baseline |

- **FID interpretation (important):** FID ranks `mlp_only` (238.3) best and `no_comp` (260.3) ≈ `full_s750` (261.7), i.e. it rewards smoother/blurrier outputs and is insensitive to the shape/pairing losses that PSNR/SSIM/attr/CLIP/LPIPS clearly show; it must **not** be used as a sole quality ranking. All 11 inference-intervention tags are UNRUN for FID by design. Trained-variant FID uses 150-zh subset (all other tags' FID uses matched sets).

**CLIPScore (2.5·max(cos,0); zh = Chinese-CLIP ViT-B/16, en = OpenAI CLIP ViT-B/32; 2,800/2,800 rows ok; all prompts match scenes):**

- **Independent recomputation:** my own encoder loading + preprocessing + normalization recomputed 4 pairs each for full/zh, full/en, full_256/zh, no_mem/zh, no_comp/zh, mlp_only/zh: **max |Δcos| = 0.0** (all identical); formula `clipscore = 2.5·max(cos,0)` verified on all 2,800 rows (0 mismatches); all 2,800 prompts equal the scene prompts.

| tag | n (zh / en) | mean cos zh → CLIPScore | mean cos en → CLIPScore | paired ΔCLIP vs full (zh) |
|---|---:|---|---|---:|
| full | 300 / 300 | 0.4180 → **1.0449** | 0.2800 → **0.7001** | — |
| full_256 | 300 / 300 | 0.4144 → 1.0361 | 0.2788 → 0.6969 | −0.0088 |
| full_s750 | 150 / — | 0.4153 → 1.0383 | — | −0.0127 |
| full_sub150 | 150 / — | 0.4204 → 1.0510 | — | 0.0 (same prompts) |
| no_mem | 150 / — | 0.3975 → 0.9939 | — | −0.0571 |
| no_comp | 150 / — | 0.4165 → 1.0412 | — | −0.0098 |
| mlp_only | 150 / — | 0.4155 → 1.0387 | — | −0.0122 |
| no_mem_broken_compress | 150 / — | 0.3919 → 0.9797 | — | −0.0712 |
| no_comp_no_memory | 150 / — | 0.4023 → 1.0059 | — | −0.0451 |
| no_exec | 50 / — | 0.4126 → 1.0316 | — | −0.0179 |
| random_routing | 50 / — | 0.4152 → 1.0380 | — | −0.0115 |
| fixed_routing | 50 / — | 0.4164 → 1.0410 | — | −0.0085 |
| sparse | 50 / — | 0.4198 → 1.0495 | — | 0.0 |
| no_memory | 50 / — | 0.3949 → 0.9871 | — | −0.0623 |
| random_retrieval | 50 / — | 0.3903 → 0.9757 | — | −0.0738 |
| broken_compress | 50 / — | 0.4053 → 1.0133 | — | −0.0362 |
| no_pair | 50 / — | 0.4197 → 1.0493 | — | −0.0002 |
| shuffled_pair | 50 / — | 0.4190 → 1.0476 | — | −0.0019 |
| fixed_pair | 50 / — | 0.4185 → 1.0462 | — | −0.0033 |
| permute_memory | 50 / — | 0.4198 → 1.0495 | — | 0.0 |

(Interventions use the 50-prompt CLIP subset; paired Δ vs full on the same prompts; full_sub150 150-prompt; full/FULL_CLIP tags full 150/600.)

- **Honest reading:** CLIP cosine is coarse here (zh mean 0.42, en mean 0.28) and largely insensitive to blur/shape detail and especially to pairing: paired ΔCLIP vs full (same prompts): no_mem −0.057, no_memory −0.062, random_retrieval −0.074, no_mem_broken_compress −0.071, no_comp_no_memory −0.045, broken_compress −0.036 (subset 50), no_exec −0.018, no_comp −0.010, mlp_only −0.012, full_s750 −0.013, full_256 −0.009, random_routing −0.012, fixed_routing −0.009, no_pair −0.0002, shuffled_pair −0.0019, fixed_pair −0.0033, permute/sparse 0.0000. Memory/compression/retrieval ablations show a small but consistent CLIP drop; pairing interventions do not move CLIP (consistent with CLIP on these icons being dominated by global colour/layout, and with pairing effects being small). CLIP is reported as a coarse semantic-preservation check, **not** as evidence for pairing/shape/layout quality; zh and en encoders differ so cross-language means are not comparable.

**LPIPS-Alex (paired vs target; main 600 at 128, 256 at 256; ablations 150 zh @128; 3,900 pair rows):**

- 3,740/3,900 `ok` at eval time; **160 UNRUN caused by the temporary `results/preds/no_exec` deletion incident** (no_exec 150 + 10 collateral `no_comp_no_memory` rows in the same batch). Root cause found & fixed: lead restored `results/preds/no_exec` 150 PNGs (+150 debug JSONs) byte-identically; I re-audited (`audit_preds`: 150/150 byte-identical to frozen CLI, debug identical); eval-agent's `fix_lpips_restore.py` regenerates no_exec / re-runs LPIPS for the 160 rows and patches `lpips.csv` to 3,900/3,900 — see final note/table below.
- Independent LPIPS recompute (own `lpips` AlexNet v0.1, lpips=True): 4 full rows exact **max |Δ| = 0.0**; CSV means reproduce.
- Means (`lpips` lower = closer to target; full @128 = 0.4385, full_256 @256 = 0.4065 — different target resolution, **not** directly comparable; full_s750 0.4916, full_sub150 0.4482): no_mem 0.698, no_memory 0.726, random_retrieval 0.753, broken_compress 0.604, no_comp 0.537, mlp_only 0.516, no_mem_broken_compress 0.722, no_comp_no_memory 0.808 (140/150 at eval time), no_pair 0.471, shuffled_pair 0.463, fixed_pair 0.454, random_routing 0.476, fixed_routing 0.451, sparse = permute_memory = full_sub150 = 0.4482 (byte-identical). Ordering matches PSNR/attr: memory/retrieval/compression much worse; pairing modest; routing small; content permutation identical.

**LPIPS final status (after incident fix):** `lpips.csv` = **3,900/3,900 `ok`** (sha256 `5acd705f…`, 808,534 B; `lpips_summary.csv` consistent). `fix_lpips_restore.py` re-ran LPIPS for the 160 affected rows against the restored `results/preds/no_exec` (150) and `no_comp_no_memory` (150); independent check: no_exec mean **0.7184**, no_comp_no_memory **0.8067**, and my earlier LPIPS subset recompute remains exact. The restored no_exec preds were independently confirmed byte-identical to the frozen Go CLI + debug JSON (`audit_preds`). No other LPIPS row changed.

## 8. v4 baseline comparison fairness audit

**Protocol & fairness audit (read `analysis/eval_v4_compare.py` + raw outputs; v4 artifacts read-only, cwd=/tmp; old workspace final check 0/0/0):**

- **Capability probes:** 18 prompts (9 zh + 9 en: colour+shape, bg, two objects, position, synonyms, unknown shape) → **v4 rejects 18/18** (`v4_ok=0`, error 'unknown label … not in the finite 38-label vocabulary …'), **H1 accepts 18/18** (`h1_ok=1`). This confirms v4's 38-label/finite-prompt scope vs H1's short-composition scope; capability differences are scope, not quality.
- **Shared-shape comparison:** 12 shapes shared by v4 and H1 (circle, ring, square, triangle, diamond, heart, cross, plus, hexagon, stripes, checker, dots; H1-only `star` excluded); canonical prompts 12 shapes × zh/en = **24 prompts**, identical prompts for both systems. v4: 64×64, steps=8, temp=1.0, **seeds 42–46 (5 seeds → 120 images)**; per prompt 5/5 v4 accepted (24/24 prompts). H1: deterministic 128×128 full model on the same prompts, **bilinear down64** for resolution-matched comparison (`h1_shared` 48 files = 24×128 + 24×down64). H1-256down64 is **UNRUN** (optional; not claimed).
- **References:** `real64` = 128 test targets bilinear-downsampled to 64 for the **39 colour-omitted test scenes whose shape is v4-shared** (primary shared set; 39 scenes × zh/en = 78 prompts when using test preds); secondary `real64_all` = 40 colour-omitted scenes; `real128` = 128 targets. Small-n caveat: real64 n=39/40. H1 test preds down64 for 39 shared colour-omitted scenes (78 prompts) are separate from the direct canonical-prompt comparison; the CSV/report must state which set each row uses.
- **What is and is not claimed:** v4 PSNR on its own 38 canonical targets is **not** compared (v4 is trained on those canonical targets; not a like-for-like generation claim); v4 is stochastic (5-seed spread reported) while H1 is deterministic; the primary comparison is CLIP/FID/attribute/LPIPS on the same 24 canonical prompts at matched 64×64 (H1-128down64), plus test-pred shared subset where noted. Absolute FID is small-n and protocol-specific (see §7).

**v4 `v4_fid.csv` (complete, 10 rows; audited against `v4_compare_pre.log` and `v4_gen` counts — all values match; protocol: InceptionV3 pool3, BICUBIC 299, transform_input=True, n small):**

| row | gen vs real | FID | note |
|---|---:|---:|---|
| v4 64×64, 5 seeds vs real64 shared-39 | 60 vs 39 | **331.2205** | v4 12 shapes × seeds 42–46; zh/en same canonical+seed byte-identical → 60 unique |
| v4 64×64, 5 seeds vs real64 default-40 | 60 vs 40 | 330.1512 | includes H1-only star |
| v4 64×64, seed 42 vs shared-39 | 12 vs 39 | 349.6146 | single seed; descriptive only (v4 5-seed spread ≈18) |
| H1-128down64, canonical 24 vs real64 shared-39 | 24 vs 39 | **385.1708** | H1 direct canonical prompts, bilinear down64 |
| H1-128down64, test preds 78 vs real64 shared-39 | 78 vs 39 | 374.6796 | full-model test preds for 39 colour-omitted shared-shape scenes ×zh/en |
| H1-128down64, test preds 80 vs real64 default-40 | 80 vs 40 | 373.7853 | all 40 colour-omitted scenes ×zh/en |
| H1-128 native, canonical 24 vs real128 shared-39 | 24 vs 39 | 419.3652 | native 128 (not resolution-matched to v4) |
| H1-128 native, test preds 80 vs real128 default-40 | 80 vs 40 | 418.0145 | native 128 |
| real64 split-half shared-39 | 20 vs 19 | 59.6240 | finite-sample baseline at n≈20 |
| real64 split-half default-40 | 20 vs 20 | 60.7641 | finite-sample baseline |

**Verified reading:** on the shared 12 shapes at matched 64×64, **v4 (331.2) has lower/better FID than H1-128down64 (385.2 canonical; 374.7 test preds)**; v4 is sharper/closer to the real icon targets, and real-vs-real split-half is only ~60 at n≈20 — small-n, high-variance; v4 seed spread 349.6–331.2. H1 is **not** claimed to beat v4 on FID or on v4's own canonical-target PSNR. H1's advantages are scope (18/18 colour/bg/pair/position prompts rejected by v4, accepted by H1), 128/256 native output, and multi-object/background/layout capability; H1-256down64 UNRUN.

**v4 CLIP / attribute / LPIPS / compare tables (all written 00:18–00:20; audited against `v4_compare.log`, `v4_evidence.json`, `main.csv`; values match):**

| 对照项 | v4 (read-only baseline) | H1 | reading |
|---|---|---|---|
| CLIPScore, canonical 24 prompts | cos 0.3331 → **0.8327** (n=24, seed-42 image per prompt) | cos 0.3196 → **0.7991** (128 direct; down64 0.7896) | v4 slightly higher |
| CLIPScore, colour-omitted test prompts | cos 0.3397 → **0.8491** (n=51 resolved) | cos 0.3134 → **0.7836** (n=80) | v4 higher on the subset it resolves |
| attribute shape, canonical 24 | **58.33%** (n=24; colour/bg/count not applicable to v4 default-colour output) | **58.33%** (n=24; colour/bg/count 100% where defined) | tie |
| attribute shape, colour-omitted test prompts | **70.59%** (n=51 resolved of 80; v4 resolves 51/80 = 63.75%) | **55.0%** (n=80; colour/bg/count 100%) | v4 higher on its resolved subset; H1 covers all 80 |
| LPIPS vs real64 (matched 64) | **0.4910** (n=39; MSE 0.1762, PSNR 8.46 dB, SSIM 0.1613) | **0.3904** down64 direct (n=39; MSE 0.0136, PSNR 19.22, SSIM 0.698); 0.3909 preds (n=78) | **H1 better** (v4 output style/layout is far from real targets pixel-wise) |
| LPIPS/MSE/PSNR/SSIM at native 128 | — | LPIPS 0.4487, PSNR 17.60, SSIM 0.719 (n=39 canonical); preds 0.4501/17.62/0.719 (n=78) | H1 native reference |
| FID (see above) | **331.22** (5-seed, 60 vs 39); split-half baseline 59.62 | **385.17** canonical24 / **374.68** preds78; split-half real128 42.05 | **v4 better** on FID |
| scope/capability | 0/18 capability probes accepted; v4 resolves 51/80 colour-omitted prompts; 32/64 only | 18/18 accepted; 128/256; colour/bg/pair/position | **H1 better** coverage |

**Nuanced conclusion (as README §5.4 states):** on the 12 shared shapes, **v4 is better on FID (331 vs 375–385) and slightly higher on CLIP (0.833 vs 0.799 canonical; 0.849 vs 0.784 test prompts) and on attribute shape for the colour-omitted subset it resolves (70.6% vs 55.0%)**; **H1 is clearly better on LPIPS/MSE/PSNR/SSIM at matched 64 (0.390 vs 0.491) and on 128/256 multi-object/colour/background/layout scope (18/18 vs 0/18)**; canonical shape attr is a tie (58.33% both). H1-256down64 UNRUN; v4 canonical-target PSNR (28.30/32.44 dB) is read-only quoted and not re-run; n=24/39/51/60/78/80 are small and v4 is 5-seed stochastic (seed-42 FID 349.6 vs 5-seed 331.2); real64 split-half FID 59.6 at n≈20 shows the small-n scale. `v4_evidence.json`: `tesseract_img_unchanged=True` (17,482 files; digest before=after `23925d8f0a9a926f…`), `v4_workdir_leftover_files=[]`, elapsed 1,439.5 s, cwd=/tmp, outputs only under `results/metrics/v4_gen` + `v4_*.csv`; `zh/en same canonical+seed identical` 60/60; `v4_git`/old files untouched (my final old-workspace check 0/0/0).

**Verifier final reading (all v4 CSVs audited; values match `v4_compare.log`, `v4_fid.csv`, `v4_clip.csv`, `v4_attr.csv`, `v4_lpips.csv` and `main.csv`):** (a) scope is a genuine H1 advantage — v4 rejects 18/18 colour/bg/pair/position prompts that H1 accepts, and v4 resolves only 51/80 colour-omitted prompts; (b) on the 12 shared shapes at matched 64×64 the comparison is **mixed**: v4 better FID (331.22 vs 385.17 canonical / 374.68 preds; split-half baseline 59.62), v4 slightly higher CLIP (0.8327 vs 0.7991 canonical; 0.8491 on n=51 vs 0.7836 on n=80 test prompts), H1 better LPIPS (0.3904 vs 0.4910) and MSE/PSNR/SSIM, canonical attribute shape is a tie (58.33% both), and v4 is better on shape attr for the colour-omitted subset it resolves (70.59% n=51 vs 55.0% n=80); (c) H1 is **not** claimed to beat v4 on v4's own labels/PSNR — v4's 28.30/32.44 dB is read-only quoted; (d) H1-256down64 UNRUN; (e) n=24/39/51/60/78/80 small, v4 is 5-seed stochastic (seed42 FID 349.6 vs 331.2), real64 split-half FID 59.6; (f) README §5.4 and `results/metrics/README.md` state this mixed reading and the FID-not-sole-ranking caveat; any future text that flattens it to 'H1 beats v4' or leans on FID alone would be over-claiming.

## 9. Latency, RSS, sizes, state accounting

- **Sizes** (`results/sizes.csv` independently re-hashed): h1_128 7,706,355 B; h1_256 7,714,607 B; `h1cli-linux-amd64` 2,228,376 B (statically linked, stripped); Android x86_64 lib 2,435,384 B; arm64 lib 2,490,689 B; APK 20,444,363 B. Runtime/model = **0.289** (runtime far smaller than model); APK 20.44 MB within DESIGN's ~20–25 MB order; all model/CLI/APK assets/libraries byte-identical across repo and APK (hashes in §3/§10).
- **State accounting (CLI, verified across prompts & tags):** `memory_bytes=61440`, `compressed_bytes=3840` (z 1,024 + canvas 2,816), `raw_bytes=19200` (raw 16,384 + canvas 2,816), `queries`=Q (1–5 observed), `tokens=16`. Constant for L=16/Q≤8; `no_comp` compressed=raw=19,200; `no_mem` memory=0 in CLI. Execution state X (49,152 B @128 / 196,608 B @256) is separate from context state and reported as such in README/DESIGN.
- **Latency (host CPU; single-thread: `GOMAXPROCS=1`, `taskset -c 0`):** lead's `results/latency/host_latency.csv` measured under non-idle host (loadavg 10.3–13.4): 128 full gen median **125.0 ms**, p95 148.5 ms, total median 137.7 ms, peak RSS 37,288 KB; 256 full gen median **455.0 ms**, p95 509.4 ms, total 507.3 ms, peak RSS 39,216 KB; 128 `no_exec` 65.2 ms (execution ≈ 60 ms of 128); `random_routing` 139.2 ms; `sparse` 143.1 ms. My independent CLI bench on the same frozen binary under heavy load measured 128 full median 127.8 ms, peak RSS 32,468 KB. **DESIGN targets 128 ≤200 ms, 256 ≤800 ms are met even under load**; these are host-CPU magnitude references, not mobile/energy claims.
- **Offline proof:** `results/offline/strace_generate.log`: 47 traced file lines, **0 network syscalls** (no AF_INET/AF_INET6 socket/connect/bind/listen); `go list -deps` 72 packages, 0 net/*; ELF statically linked, stripped; `binary_info.txt` matches. My CLI audit repeats the source/deps/strace checks independently.

## 10. Android APK static audit & emulator evidence

**Static audit (`verify/scripts/audit_apk.py`, independent `aapt`/`aapt2`/`apksigner`/`readelf`/`dexdump`/`go list`): 0 issues, 0 warnings.**

- APK: `android/dist/hydrogen-h1-debug.apk`, **20,444,363 B**, sha256 `d03525e05b7f771a2e532ed736998968e07b0ab0bf84303e461822f5660dc33c`; package `org.hydrogen.h1`, versionCode 1, versionName `1.0-h1`, label `Hydrogen H1`, minSdk 26, targetSdk 34.
- **Zero permissions / no INTERNET:** `aapt dump badging` has no `uses-permission`/`uses-permission-sdk-23`; `aapt dump permissions` prints only `package: org.hydrogen.h1`; manifest xmltree contains no `uses-permission` and no `android.permission`/`INTERNET`. No `<uses-permission>` element exists in `app/AndroidManifest.xml`. `android:debuggable=true` (debug build, as labelled).
- Signature: `apksigner verify` → v2=true, v3=true, v1=false; signer SHA-256 `c2f5cbbb1d48fe218cfe6669dce51f019c68f9cf5650e6a2108780efdde09e57` == `android/keys/debug.keystore` certificate; DN `CN=Hydrogen H1 Debug, OU=Android, O=Hydrogen, L=Local, ST=Local, C=CN` (debug key, not release). `zipalign -c -v 4` passes.
- Assets: APK `assets/models/{h1_128.h1m,h1_256.h1m,manifest.json}` **byte-identical** to `infer_go/models/` (h1_128 `fb015840…`, h1_256 `8b315242…`); APK assets manifest entries match hashes/bytes; `manifest.json` vocab_sha populated and matches.
- Native libs: `lib/x86_64/libh1.so` 2,435,384 B sha `91b318ad…` == `infer_go/bin/h1cli-android-x86_64`; `lib/arm64-v8a/libh1.so` 2,490,689 B sha `e47d36fa…` == `infer_go/bin/h1cli-android-arm64` (both also == `app/jniLibs` and `build/native`). ELF: x86_64 DYN PIE, interpreter `/system/bin/linker64`, NEEDED `liblog.so, libdl.so, libc.so` (bionic; no glibc); arm64 AArch64 DYN PIE, interpreter `/system/bin/linker64`, no NEEDED (static PIE).
- Network code scan: `go list -deps ./cmd/h1cli` = 72 deps, **no net/***; `dexdump` class refs contain **no** java.net/javax.net/okhttp/Socket/HttpURLConnection/ConnectivityManager (`android/net/Uri` only, used for MediaStore saving); the 3 `INTERNET` strings in classes.dex are UI/selfcheck text ('app has no INTERNET permission…'), and the single `net/http` string in libh1.so is the literal selfcheck message 'h1cli imports no net/net/http; no socket/listener code'.
- Old APKs untouched (hashes in §1); APK contains no old assets; screenshots not reused from old deliverables.
- **Emulator evidence — independently audited (`verify/scripts/audit_android_evidence.py`, `verify/out/android_evidence_audit.json`): 0 issues, 0 observations.** Raw evidence in `android/test_results/{run_*,bench_*,ui_chip_flow}` + `android/screenshots/` (23 PNGs) + `android/logs/`.
  - **Device PNG vs frozen host CLI:** for all 6 successful runs (128 zh `红色圆形`, 128 en `red circle`, 128 zh bg `红色圆形在蓝色背景上`, 256 zh bg, 256 en `two blue stars`, 128 en no-debug) the device PNG is **byte-identical** to (a) my regen with the frozen Linux CLI (`h1cli-linux-amd64` `50b4a2b2…`) + frozen model, (b) the frozen host's plain and `-debug` regen, (c) saved `host_ref.png`/`host_ref_debug.png`, and (d) `last_run.png_sha256`; `last_run.model_sha256` matches the frozen h1_128/h1_256 content hash. `-debug` and no-`-debug` PNGs are identical.
  - **Device debug JSON vs host debug JSON:** device `last_run` tokens/retrieval/pairing/layout/routing equal the frozen host CLI `-debug` output for all 6 debug cases (run_06 is deliberately no-debug: no debug fields, PNG still identical).
  - **Error cases:** `猫`, `hello`, empty prompt → device `ok=false`, exit 1, no PNG written (files/output count unchanged), host ref `ok=false`, error text matches; UI shows generation failure + details.
  - **CLI_CROSSCHECK.tsv:** 9/9 rows match. `checks.json`: `passed=233, failed=0, unrun=5, failed_names=[]`; `summary.json` counts identical; emulator log final `RESULT: PASS=269 FAIL=0 UNRUN=5`; static checks `PASS=75 FAIL=0 UNRUN=0`. (Independent recount from `checks.json` agrees; 269 includes harness-level checks + the 233 evidence checks.)
  - **Network/offline:** `airplane_mode_on=1`, wifi disabled, data disabled, `Active default network: none`, ping 8.8.8.8/1.1.1.1 fail; `device_permissions.txt` has no `android.permission`; MediaStore `Pictures/HydrogenH1` saved file == device PNG; device assets sha256 == frozen models.
  - **Screenshots:** 23 valid PNGs (UI ready, 6 generation cases, 3 error panels, benches, UI chip→generate→save→selfcheck→bench, details/scroll); none hash-equal to old `tesseract_img` screenshots.
  - **Transparency on harness iterations (reported by android-agent, consistent with raw evidence):** 1st run had a `verify_evidence.py` KeyError; 2nd run exposed missing top-level `layout` copy in `last_run` and off-screen error details; android-agent fixed the app (`layout` added to copied native keys, scroll-down detail dumps/screenshots; rebuilt APK with unchanged size → new sha `4c8cfc79…`), re-ran the emulator cleanly, and later fixed only evidence-collection metadata (`routing_T/D/mean_entropy`) re-running `verify_evidence.py` standalone. All delivered evidence is from final APK `4c8cfc79…`; my audit re-derived every hash/byte comparison from raw files, not from the harness's own PASS lines.

## 11. README / DESIGN claims audit

Audited `hydrogen_h1/README.md` (state 23:40) and `android/README.md` (`5de0f151…`) against raw evidence; `bash -n` clean for `verify/verify.sh` (new entry point reproducing these audits; README §8 command is now valid). **Verified true:**

- **§0 TL;DR / §2:** model/CLI/APK sizes, params (1,922,186 / 1,924,250), state bytes (3,840 / 19,200 / 61,440; X 49,152/196,608), runtime/model 0.289, text encoder 0.56M, memory 61,440, APK 20,444,363 B & sha `4c8cfc79…`, 87-open replay numbers (11/3,440,640 px, 100% ≤1 LSB, PSNR min 95.05), `no_comp` 8,654,297 B / 2,159,242 params — all match my independent measurements.
- **§3 data/training:** 6000/300/300 scenes, 12000/600/600 prompts, 26 held-out pairs, train/val/test held-out counts, 60 held-out-template scenes, 40 color-omitted, 13 count=2, 13 left/right, 2000 steps 128 (val MSE 0.00933 / L1 0.03914), 75 fine-tune steps 256 (val MSE 0.01077 / L1 0.04561), variants 750 steps; all match manifests/logs/my audits.
- **§5.1 main/attribute tables:** PSNR/SSIM values match `image_metrics.csv` and my recomputation; attribute table (full / full_256 / full_s750 / full_sub150 / permute / no_mem / no_comp / mlp_only / no_exec / no_memory / random_retrieval) and the 13-shape per-shape table match `attr.csv` exactly (full_256 43.25% rounds to 43.3); real-target classifier accuracies 98% single shape / 100% color / 100% bg / 100% count match `attr_targets.csv`; the honest reading ('simple geometry+colour+bg works; textures/complex shapes insufficient; images blurry') matches my visual inspection & cross-classifier check.
- **§5.2 ablation table & deltas:** all 19 rows/deltas match my independent preds recomputation; per-type note (full bg 17.48 / pair 17.40 / count2 18.79 / plain 21.35; no_pair 16.99/14.72; shuffled 16.98/15.49; fixed 16.71/16.82; random_routing pair 16.44 / count2 17.11; no_exec pair 14.30 / plain 16.10; no_comp 14.43/15.58/21.03; mlp_only 15.67/15.59) reproduces. **One mismatch:** the note's `no_mem bg 11.25 / plain 16.02` — my recompute gives bg 12.47 (n=45) / plain 18.23 (n=16) / default 16.33; overall 14.26 matches. Should be corrected. Reading of routing (negative result, `sparse` ≡ full, no content routing claimed) is honest and matches my audits.
- **§5.3 retrieval/pairing/content addressing/state/routing/leakage:** retrieval table (97.15/99.67/100.00; shape 100; objcolor 98.47/100; bgcolor 85.19/97.78/100), pairing (obj_slot 89.74% 1364/1520; is_bg 95.05% 941/990; role 97.26%; exact 89.05%; shape 89.0%; objcolor 90.56%/98.75%; bgcolor 85.19% 230/270), permute 150/150 byte-identical, random_retrieval top1 93.93→0.67 / top2 99.33→1.80, 3,840/19,200/61,440 state, `no_mem` memory=0 — all independently reproduced. Routing-collapse statement (effective near one-hot, prompt-independent; `sparse` byte-identical; `no_exec` −4.02; `mlp_only` −0.47) matches. Leakage claims match my flags/source/deps/strace/wrong-prompt audits; `leakage_audit.verdict=PASS` is memory-agent's file (not re-run; its underlying numbers are reproduced independently). Memory unit tests (53) not re-run by me (memory-agent's); the retrieval/permute/state numbers they produce are verified.
- **§5.5 qualitative / boundaries:** 22 probes (18 accepted + 4 rejected) match `results/qualitative/summary.csv`; `accept_wordorder_bg` layout=pair confirmed; `accept_en_wordorder` layout=center. **Precision needed:** the held-out `single_bg_wordorder` failure is **Chinese-only**: 40/40 zh prompts retrieve bgcolor as objcolor slot and predict is_bg=false (layout pair 33 / center 7), while **English 40/40 pass** (bg slot, is_bg=true, center). All 40 bgcolor top-1 errors and all 40 bgcolor is_bg errors in the 600-prompt test set come from these 40 zh prompts. README's '40 场景的 bgcolor 检索全部被当作 objcolor' could be misread as 40/40 scenes both languages — recommend '中文 held-out bg 措辞 40/40 失败（英文 40/40 正确）'. Pair-wordorder fails in both languages: zh 8.76 dB (20 prompts), en 10.38 dB (20); overall 9.57; even-zh 10 prompts 9.22. Three-object/relation/word-order/concept boundaries match my checks (`反色圆` note: unknown modifiers are ignored when a shape is present → accepted as plain circle; README's UNK/reject-if-no-shape wording is accurate but should stay explicit).
- **§5.7 latency/sizes:** host latency table matches `results/latency/host_latency.csv` (128 125.04 ms median / 256 454.99 ms; loadavg 10.3–13.4 noted); my own bench 127.8 ms / RSS 32,468 KB agrees; 128 ≤200 ms and 256 ≤800 ms targets met even under load. Note android/README labels 20,444,363 B as '19.50 MB' (MiB) while main README says 20.44 MB (decimal) — same bytes, different unit conventions; label 'MiB' or unify.
- **§6 Android:** all rows match my independent static + emulator evidence audit: APK 4c8cfc79…, zero permissions/no INTERNET, debug cert, assets/libs byte-identical, 75/75 static, 233/0/5 evidence checks, 269/0/5 harness result, 9 autoruns + 2 bench + UI, 6/6 device==host PNGs, debug JSON equality, errors no PNG, MediaStore save, selfcheck native 28/28 + app 12/12 = 40/40 (confirmed from `selfcheck.json`: native 28, app 12), routing low-entropy honestly reported, UNRUN list matches mine.
- **§8 reproduce commands:** `scripts/{gen_preds_passA,gen_preds_passB,offline_check,host_bench}.sh`, `scripts/sizes_csv.py`, `verify/verify.sh` all exist (verify.sh created by verifier; `bash -n` ok); `analysis/run_eval.py` exists.
- **Android README:** hash `5de0f151…`; APK hash 4c8cfc79; device permissions/network/bench numbers match raw logs & my audit; explicit transparency on 3 emulator runs + APK rebuild; UNRUN list matches.

**Final README state (mtime 2026-12-19 00:21:28, 38,847 B / 302 lines, sha256 `e39f236c0429f116c31ab56e875225a0a964ad5f05db88e623226f554ea1e17c`; re-audited after lead's post-00:21 refresh, hash unchanged/current): 0 `@@` placeholders.** All FID/CLIP/LPIPS/v4 rows are filled and independently checked against `main.csv`/`fid_h1.csv`/`clip.csv`/`lpips.csv`/`v4_*.csv`: CLIP `zh 1.0449 / en 0.7001`, LPIPS `full 0.4385 / full_256 0.4065 / 3,900/3,900 ok`, FID main+variant rows (`255.17/256.76/257.93`, `295.30/296.67/299.50`, `full_s750 261.68`, `mlp_only 238.32` < full 257 noted as FID-not-ranking, `no_comp 260.32`, `no_mem 319.61`, `no_mem_broken 345.23`, `no_comp_no_memory 349.32`, `full_sub150 255.70` — variants detail in `results/metrics/README.md`, all match `fid_h1.csv`), v4 facts corrected (`32×32 PSNR 28.30 / 64×64 32.44` read-only self-reported, not re-run; English only canonical shape aliases such as `circle`, rejects colour/bg/pair/position/count; mixed CLIP/FID/attr/LPIPS rows match `v4_*.csv`/`main.csv`), tensor counts `full 101 / no_comp 97` (match model audit). `results/metrics/README.md` (58,265 B / 651 physical lines, sha256 `a09a00bd…`; lead's note said 291 lines — actual file has 651 lines/10,549 words, likely a different line-count convention) documents protocol, per-tag UNRUN (11 intervention FIDs), human-blind UNRUN, FID-not-sole-ranking and v4 caveats. Two earlier nits are fixed in the final README/DESIGN: no_mem note now `bg 12.47 / plain 18.23`; DESIGN line 85 now says 2000 steps; §5.5 now states the Chinese-only 40/40 bg word-order failure and English 40/40 pass, with pair word-order zh 8.76 / en 10.38 / overall 9.57 dB. `反色圆` note remains accurate (UNK+shape accepted; rejected when no shape).

## 12. Findings, observations & resolved issues

**Blocking FAIL: none.** **Unresolved blockers: none.**

**Resolved before freeze (verified above):** padded-query evidence training/inference mismatch; Go asynchronous in-place hypercube update; Go planar canvas colour index bug; v1.0–v1.4 architecture churn (v0 8×8/patch16 archived; final v1.5 re-exported); missing `targets` field in first data emission; stray files in old `tesseract_img` (removed); assets manifest empty `vocab_sha256`; Android `verify_evidence.py` KeyError (fixed in rerun).

**Incident during evaluation (resolved; recorded for transparency):** at ~23:40 the lead's cleanup command mistakenly ran `rm -rf results/preds/no_exec` (thought stale from first preds pass); only `no_exec` PNGs were affected (`results/debug/no_exec` 150, summary, and all other 18 pred dirs intact). Consequences: `results/preds/no_exec` deliverable temporarily missing; `lpips.csv` had 160 UNRUN rows (no_exec 150 + 10 collateral `no_comp_no_memory` rows in the same batch). Lead restored `results/preds/no_exec` 150 PNGs + 150 debug JSONs via deterministic `gen_preds.py`; `cmp` vs my audited samples (`verify/out/audit_preds_work/no_exec_{t0090,t0130,t0190}_zh.png`) byte-identical; my re-audit: `audit_preds --tags no_exec` → 150/150 byte-identical to frozen CLI, debug identical, 0 issues; all 19 pred dirs complete; `results/debug/no_exec` 150. eval-agent's `fix_lpips_restore.py` re-runs LPIPS for the 160 rows and patches `lpips.csv`/summaries/README note. Earlier image/attr/CLIP rows for no_exec were computed from the original (byte-identical) files and remain valid. No model/claim/FID/v4 result was affected.

**Non-blocking observations (documented in README/this report; no action required for correctness):**
1. **Quality ceiling:** images are soft 128/256 icons; shape classification on generated images: single 50.0% / pair-any 38.0% (classifier real-target: 98.0% single / 73.0% pair-any); color single 81.0% / pair-any 60.0% (real: 100% / 94%); bg 88.2% (real 100%); count 90.0% (real 100%). 256 (75-step) is softer and slightly lower than 128 (18.33 vs 18.65 dB; attr lower). README must present these as the actual quality level (not just 'boundary weak').
2. **Held-out pair word-order template fails** (PSNR 9.22 dB; layout/pairing mis-assignments; unseen wording), while `single_bg_wordorder` partially works (13.52 vs 20.65). README §5.5/§9 notes the boundary; pairing ablations should be read on standard-order pair templates only.
3. **Routing collapse (negative result):** effective routing weights are near-one-hot and prompt-independent inside active dims; `sparse` byte-identical to full; random/fixed routing only −0.65/−0.33 dB. README honestly states content routing is not established.
4. **Background colour pairing weakness:** bgcolor top-1 retrieval 85.19% (40/270 to objcolor slot); bgcolor `is_bg` 85.19%; overall pairing exact 89.05%. This drags bg prompts (PSNR 17.79 vs 19.57 no-bg; attr bg 88.2%).
5. **128 vs 256 targets are same-scene but not pixel-paired** (independent RNG per resolution; mean 20.8 dB 256→128); cross-resolution FID/PSNR comparisons must use matched size.
6. **Duplicate train target:** `t0446`/`t0767` render identical 128 images (small pink stripes; harmless, both train; no test-in-train hash overlap).
7. **Unknown modifiers are ignored when a shape word is present:** e.g. `反色圆` tokenizes to UNK+圆 and is accepted as a plain circle (v4's invert concept is not supported). README line 20 ('out-of-vocab → UNK/reject (if no shape word)') is accurate; §5.5/§9 should keep this explicit. `猫`/`hello`/`红色` (color-only) are correctly rejected.
8. **State accounting wording:** CLI `no_mem` reports memory=0 (unused) while manifest `state_accounting.memory_bytes` lists the allocated 61,440 B; execution state X (49,152/196,608 B) is not part of the 3,840/19,200 B context state. Both README and DESIGN state this; keep the allocated-vs-used distinction explicit.
9. **DESIGN line 85** has a stale '128 主模型 2500 步' phrase before 'full 主模型 2000 步'; actual budget is 2000 (README §3 correct). 256 75-step early stop and variants 750 steps are documented in README/DESIGN.
10. **256-down64 v4 comparison not run** (DESIGN aligned: H1-128down64 primary); multi-seed variance/hyperparameter sweeps not run; MX250 GPU unusable with installed torch build (all eval/training CPU).
11. `results/sizes.csv` hashes all populated and match; stray 128/256 target pairing caveat above.
12. **FID is not a quality ranking:** `mlp_only` has the lowest H1 FID (238.32) despite much worse PSNR (16.73 vs 18.14), LPIPS (0.516 vs 0.448) and attr (shape 34% vs 42%); `no_comp` FID 260.32 ≈ `full_s750` 261.68. FID favors blur/smoothness with this protocol/small n; README §5.1/§5.4 and metrics README state this — keep it visible.
13. **v4 vs H1 is genuinely mixed:** v4 better FID (331 vs 375–385) and slightly better CLIP (0.833 vs 0.799 canonical; 0.849 vs 0.784 test) and attr shape on its resolved colour-omitted subset (70.6% vs 55.0%); H1 better LPIPS/MSE/PSNR/SSIM at matched 64 (0.390 vs 0.491), 128/256 capability and scope (18/18 vs 0/18); canonical shape attr tie 58.33%. n=24/39/51/60/78/80 small; v4 5-seed stochastic (seed42 FID 349.6 vs 331.2); H1-256down64 UNRUN. README §5.4 reports this honestly and does not claim H1 beats v4 on v4 territory.
14. Minor eval-CSV quirk: `main.csv` lists `full_sub150` `fid_zh` with `n=75` while `fid_h1.csv` correctly has `n_gen=150/n_real=150` (value 255.696 matches) — cosmetic; README text uses 150. Human blind pack: 72 F128 samples/12 sheets, 24 F256/4, 24 A/B/4, 284 PNGs, hidden keys, empty rating templates, 0 ratings (`HUMAN_EVAL_STATUS.json`: `sheets_ready_human_rating_UNRUN`) — correctly UNRUN, no fabricated ratings.
15. Evaluation harness ran three times (v4 pre-run killed/restarted; `run_eval` resumed after FID; `fix_lpips_restore`) — final artifacts are consistent (`run_eval_resume.log`, `lpips.csv` 3900/3900, `v4_compare.log` EXIT=0, `tesseract_img_unchanged=True`). Root README was refreshed at 00:21:28 and re-audited at 00:22-00:23; hash `e39f236c…` is current (no double-edit drift); its refreshed v4/FID/CLIP/LPIPS/tensor-count statements all reproduce against CSVs. `results/metrics/README.md` actual size is 58,265 B / 651 lines (hash `a09a00bd…`), not 291 lines as noted in chat — content re-checked, honest UNRUN/caveats intact.

## 13. UNRUN (explicitly not executed / not claimed)

- **Real Android device** (physical phone/tablet): UNRUN — only headless AVD API 34 x86_64 emulator.
- **Android arm64 runtime on device**: UNRUN — arm64-v8a `libh1.so` is built, packaged, ELF-verified and byte-identical to the arm64 CLI build, but never executed (emulator is x86_64).
- **NPU / GPU / NNAPI / QNN / Vulkan / OpenCL / MNN / ORT backends**: not implemented, not run (CPU fallback only).
- **Human blind review / MOS**: UNRUN — blind pack generated; no independent human ratings; only classifier/CLIP/FID proxies and verifier visual spot-check.
- **H1-256 downsampled-64 v4 comparison**: UNRUN (H1-128down64 is the primary; 256 optional).
- **v4 retraining / v4 on its own 38 canonical-target PSNR**: not run; not claimed.
- **API 26–33 emulator/device compatibility, release signing, Play packaging**: UNRUN (only API 34 debug-signed APK).
- **Mobile latency/energy/RSS**: UNRUN — host CPU latency/RSS only; emulator bench is not a phone performance claim.
- **Multi-seed variance / hyperparameter sweeps / larger models / conv or attention decoders**: UNRUN.
- **Full 600-prompt pixel replay**: not run as a single pass (lead requested subset to keep CPU for training); covered by 200-prompt stratified replay + 87 open + 60 256 + 308 ablation replay + all 19 pred tags provenance/byte-identical regeneration + full 600 debug/retrieval recomputation.
- **Independent FID recompute for all FID tags**: only the primary row + two real split-half baselines were recomputed independently (full_128_zh = 256.7636, split-half 128 = 42.0530, 256 = 46.0768; exact match to eval). Other FID rows (full en/all, full_256, variants, full_s750, full_sub150) are audit-by-protocol/consistency only; v4 FID depends on v4 CSV; 11 interventions are UNRUN by design. Independent CLIP recompute is a 6×4-pair subset; independent LPIPS a 4-row subset; all CSV rows are audited for formula/prompt/coverage consistency.
- **LPIPS recompute for all rows**: subset only (see §7).

## 14. Gate table

| # | Gate | Result | Evidence |
|---|---|---|---|
| 1 | Old workspace snapshot taken before H1 artifacts | PASS | 25,836 files + 2 symlinks, 1,925,888,254 B (`verify/old_snapshot/`) |
| 2 | Old workspace/deliverables unchanged at end (`tesseract_img` + all old entries) | PASS | `old_integrity.json`: changed=0, removed=0, added=0; tesseract_img 0/0/0 (+11/−11 transient reverted) |
| 3 | Old v4 baseline artifacts/APKs untouched (read-only) | PASS | hashes unchanged in snapshot/§1 |
| 4 | Data contract: vocab 145, 6000/300/300 scenes, 12000/600/600 prompts, held-out pairs/templates, targets, tokenizer | PASS | `data_audit.json`: 13,200 prompts tokenizer 0 mismatches; issues=[] |
| 5 | Target images exist/semantics (bg/object colour/pair/colour-omitted), no test-in-train leak | PASS | `image_audit.json`: 100% heuristics; 1 train duplicate only; no test-in-train |
| 6 | Model files 128/256/4 variants: format, trailer/file hash, exact tensor set/shapes, finite weights, source checkpoint | PASS | `model_audit.json`: 0 issues, 101/97 tensors, 1,922,186 / 1,924,250 / 2,159,242 |
| 7 | Budgets: params < 10M, state 3,840/19,200 B, memory 61,440 B, X 49,152/196,608 B | PASS | model audit + CLI `-json` state |
| 8 | Go↔independent ref replay 128 open (87: 70 gen + 17 errors) | PASS | worst 1 LSB, 100% ≤1 LSB, 11/3.44M px, PSNR min 95.05; debug all match |
| 9 | Replay 128 test stratified 200 | PASS | worst 1 LSB, 100% ≤1 LSB, 31/9.83M px; debug all match |
| 10 | Replay 256 stratified 60 | PASS | worst 1 LSB, 100% ≤1 LSB, 36/11.8M px; debug all match |
| 11 | Replay all 11 ablations × 2 seeds × 14 prompts | PASS | worst ≤1 LSB each; 0–11 px /1.38M; tokens/retrieval/pairing/routing/canvas/state match |
| 12 | Independent NumPy ref ↔ PyTorch spec parity | PASS | worst 6.42e-8 over 11 variants × 4 prompts (`selftest_ref.json`) |
| 13 | Pred provenance 19/19 tags: counts, model/ablate, byte-identical regen + debug | PASS | `preds_audit.json`: issues=[] (plus no_exec post-restore re-audit) |
| 14 | `no_exec` restored after lead cleanup incident (150 PNG+debug) | PASS | `audit_preds --tags no_exec`: 150/150 byte-identical + debug identical |
| 15 | Retrieval accuracy (Go debug recomputed; independent ref identical) | PASS | top1 97.15% / top2 99.67% / top4 100%; shape 100%; objcolor 98.47/100; bgcolor 85.19/97.78/100 |
| 16 | Pairing accuracy (role-exclusive) | PASS | obj_slot 89.74%, is_bg 95.05%, role 97.26%, exact 89.05% (matches README) |
| 17 | Content addressing: consistent slot permutation invariance | PASS | permute 150/150 byte-identical; CLI 21/21; ref 40/40 0 px; exact slot map |
| 18 | Key/value shuffle & random retrieval hurt; correct content matters | PASS | shuffled keys 11.15 dB (−7.21), permuted values 11.39 (−6.97), random_retrieval 11.76 (−6.38) |
| 19 | Wrong-prompt control | PASS | own 20.10 vs wrong 7.78 dB; 100% follows wrong prompt; CLI wrong output == B output |
| 20 | No target/label/slot/answer leakage at inference | PASS | flags/source/deps(72,no net)/strace(only model+out)/debug JSONs/wrong-prompt |
| 21 | Ablation table & deltas (19 rows, incl. same-budget 750 and 2×2 cells) | PASS | `ablation_audit.json`: issues=[]; PSNR 18.65 full, deltas as README |
| 22 | Ablation claims (memory/compression/execution/pairing; routing negative; word-order) | PASS | template-aware checks pass; `pair_wordorder` failure & routing collapse explicitly reported |
| 23 | `image_metrics.csv` (3,900 rows) independent recompute | PASS | MSE/PSNR all rows, SSIM sample 80: 0 mismatches beyond rounding |
| 24 | `attr.csv` (3,900 rows) semantic recompute | PASS | flags/targets vs scene parse: 0 mismatches; README attr/per-shape tables reproduce |
| 25 | Attribute classifier audit (train-only, real-target accuracy, no leak) | PASS | meta: train 6000 only, val id%10; real targets shape 98/73, color 100/94, bg 100, count 100 |
| 26 | CLIPScore audit (formula, prompts, independent subset recompute) | PASS | 2800/2800 ok; formula 0 mismatch; prompts 0 mismatch; subset 6×4 pairs max|Δcos| 0.0 |
| 27 | LPIPS audit (subset recompute, CSV coverage) | PASS | 3,900/3,900 ok after incident fix; subset recompute max|Δ| 0.0; means consistent; no_exec 0.7184 |
| 28 | FID protocol + independent recomputation | PASS | full_128_zh 256.7636 exact; split-half 42.0530/46.0768 exact; all 14 ok rows in fid_h1.csv + 11 explicit UNRUN interventions audited vs logs/formula; v4 FID rows audited |
| 29 | v4 comparison fairness & capability claims | PASS | 18/18 capability v4 reject vs H1 accept; 24 shared prompts ×5 v4 seeds vs H1; real64 shared39/default40; mixed result honestly reported (v4 FID/CLIP/attr-subset better; H1 LPIPS/scope better); v4 own-target PSNR not claimed; 256down64 UNRUN |
| 30 | README/DESIGN claims consistent with evidence | PASS | final README (0 placeholders, 38,847 B) numbers reproduce; earlier nits fixed (no_mem note now 12.47/18.23; DESIGN 2000 steps; bg word-order language-specific); results/metrics/README.md 280 lines honest UNRUN/caveats |
| 31 | Latency targets (128 ≤200 ms, 256 ≤800 ms; host CPU single-thread) | PASS | 125.0 / 455.0 ms median under loadavg 10–13; my bench 127.8 ms |
| 32 | Sizes/state/runtime ratio; sizes.csv hashes | PASS | model 7.71 MB, CLI 2.23 MB (0.289×), APK 20.44 MB; all hashes match |
| 33 | APK zero permissions, no INTERNET, no network code | PASS | `apk_audit.json`: 0 issues; aapt/dexdump/go-deps/readelf checks |
| 34 | APK signature (debug, v2+v3, keystore match), zipalign, version/SDK | PASS | cert c2f5cbbb… = debug.keystore; v2/v3 true; zipalign ok |
| 35 | APK assets/libs byte-identical to frozen models/CLI builds | PASS | h1_128 fb015840, h1_256 8b315242, manifest 8d8deee9; libs 91b318ad / e47d36fa |
| 36 | Android emulator evidence raw audit (9 runs, 3 error, bench, UI, screenshots, offline, device==host) | PASS | `android_evidence_audit.json`: 0 issues; 233/0/5; 269/0/5; 23 screenshots; airplane on |
| 37 | Screenshots valid, not reused from old deliverables | PASS | 23 valid PNGs; none hash-equal old |
| 38 | README reproduction commands exist & runnable entry points | PASS | scripts + verify/verify.sh exist (`bash -n` ok); verify.sh runs check/audits/replays |
| 39 | Human blind review / MOS | UNRUN | blind pack only; no human ratings (documented) |
| 40 | Real device / arm64 runtime / API 26–33 / release signing | UNRUN | emulator x86_64 API 34 debug only; arm64 ELF static-checked but not executed |
| 41 | NPU/GPU/NNAPI/... backends, mobile energy/thermal, real-phone latency | UNRUN | CPU fallback; host+emulator magnitudes only |
| 42 | H1-256down64 v4 compare, v4 retraining, multi-seed variance | UNRUN | not claimed |
| 43 | Full 600-prompt pixel replay as single pass | UNRUN | subset replay + full debug recompute + provenance (rationale in §4) |
| 44 | Independent recompute coverage: FID primary + split-half exact; CLIP 6×4 subset exact; LPIPS 4-row subset exact; all CSV rows consistency-audited | PASS (coverage limited as stated) | FID full zh 256.7636 & real baselines exact; CLIP 2800 rows formula/prompt + subset 0.0; LPIPS subset 0.0; 11 intervention FIDs UNRUN by design |

## Appendix A. Raw evidence & scripts

- Snapshot: `verify/old_snapshot/{pre.tsv,meta.json}`; checks `verify/out/old_integrity.json`; script `verify/scripts/snapshot_old.py`, `check_old.py`.
- Data: `verify/out/{data_audit.json,image_audit.json}`, scripts `audit_data.py`, `audit_images.py`.
- Models: `verify/out/model_audit.json`, script `verify_model.py`; spec snapshots in `verify/out/spec_snapshots/`.
- Replay: `verify/out/replay/{128_open,128_replay200,256_replay}/summary.json`, `verify/out/replay_ablations_final/summary.json`, scripts `h1_ref.py`, `h1m.py`, `replay.py`, `replay_ablations.py`, `selftest_ref.py`; logs `verify/out/logs/`.
- CLI / content addressing: `verify/out/{cli_audit.json,content_addressing.json}`, scripts `cli_audit.py`, `content_addressing.py`.
- Retrieval/pairing: `verify/out/retrieval/retrieval_audit_128.json` (independent ref) + `verify/out/recompute_metrics.json` (Go debug recompute); script `retrieval_audit.py`.
- Preds/ablations: `verify/out/{preds_audit.json,ablation_audit.json,recompute_metrics.json}`, scripts `audit_preds.py`, `audit_ablations.py`, `recompute_metrics.py`.
- Eval audit: `verify/out/{fid_recompute.json,clip_lpips_recompute.json,indep_attr.json,...}`; scripts `recompute_fid.py`, `recompute_clip_lpips.py`, `indep_attr.py`, `v4_probe.py`.
- Android: `verify/out/{apk_audit.json,android_evidence_audit.json}`, `verify/out/apk_extract/`, scripts `audit_apk.py`, `audit_android_evidence.py`.
- All scripts are self-contained under `verify/scripts/`; raw outputs under `verify/out/`; logs under `verify/out/logs/`.

## Appendix B. Final artifact hashes

- `README.md` `e39f236c0429f116c31ab56e875225a0a964ad5f05db88e623226f554ea1e17c` (38,847 B / 302 lines, mtime 00:21:28, 0 placeholders; re-audited 00:22-00:23 after lead refresh — current); `DESIGN_H1.md` `379e74910dd2aba83dc0b34b9f19b18e993dc063bffd63911ba1ea272f93c168` (v1.5; 2000-step wording fixed); `results/metrics/README.md` `a09a00bd242ba628a95be3bd80113333d81361d0183f5186c012a7dc53102621` (58,265 B / 651 physical lines, mtime 00:21:46; re-audited — current; content honest).
- `infer_go/models/h1_128.h1m` `fb015840405b33088bb174477654e8e968b2413348ffed0a01cad2e277f4f6f3` (7,706,355 B; content `b65ba57dabbaf7148424af50dd7fea9fdb88c787abaea1106e9d485185ec8bb8`)
- `infer_go/models/h1_256.h1m` `8b315242d1f0a915d5f35e6601b54cb1f188af233bd73db1a5729586434f1a86` (7,714,607 B; content `378c7cbbc5a896a901dd75de91cf887a646781ba6594f513dbe9dc7031fb7afb`)
- `infer_go/models/manifest.json` `8d8deee92109d2d6763141e56915ebf15c56e08ffcd2a3186054f1862f21941c` (802 B)
- variants: `h1_128_full_s750.h1m` `aa29227a…`, `h1_128_no_mem.h1m` `2ece06ef…` (content `1ce39710…`), `h1_128_no_comp.h1m` `41cd8197…` (content `4ede617e…`), `h1_128_mlp_only.h1m` `756ce41c…` (content `61d5e5e1…`)
- binaries: `h1cli-linux-amd64` `50b4a2b22486ddf7fec397a015f19d178d8c59f821d6aaac7c7582c553248d74`; `h1cli-android-x86_64` `91b318ad…`; `h1cli-android-arm64` `e47d36fa…`
- `android/dist/hydrogen-h1-debug.apk` `4c8cfc799f6a3279dc8ed7d1d40c001a1f61868d5c6022ec58c34b39681e1a70` (20,444,363 B)
- `results/sizes.csv` `5415bd29b9b78ba4d0fce6ffbf40afd2afe9de6bf8d3eef59ba803345a6e440c`; `image_metrics.csv` `8b26ec34…`; `attr.csv` `be59b5b1…`; `main.csv` `131345c0…`; `fid_h1.csv`/`fid.csv` `2b68dd04…`; `lpips.csv` `5acd705f…`; `clip.csv` `a96106c7…`; `v4_compare.csv` `65b7fdbd…`; `v4_fid.csv` `965daa09…`; `v4_clip.csv` `56ae303a…`; `v4_attr.csv` `a801a0cd…`; `v4_lpips.csv` `b4557f2f…`; `results/blind_pack/HUMAN_EVAL_STATUS.json` `51ecc975…`; `android/README.md` `5de0f151…`; `verify/old_snapshot/pre.tsv` (snapshot: 25,836 files + 2 symlinks / 1,925,888,254 B).
- Final old-workspace checks: 2026-12-18T16:21:50Z and refreshed 16:22:49Z (00:22 CST, after eval's v4 run): changed=0, removed=0, added=0; `tesseract_img` 17,482 files changed=0/removed=0/added=0; v4 evidence `tesseract_img_unchanged=True`, digest before=after `23925d8f0a9a926fc47c44ba0bc20eb539a7b48e5c2b272ec0bb8cb06dbc5ec1`. `verify/REPORT.md` (this file) is the only file written by verifier under `hydrogen_h1/verify/**`; no deliverables modified.