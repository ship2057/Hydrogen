# Hydrogen H1 — Evaluation metrics (results/metrics/)

Generated: 2026-12-18 23:14:32 +0800 by `analysis/run_eval.py` (+ `make_readme.py`). 
Every number below is read from the CSV/JSON artifacts in this directory. Anything not run is marked **UNRUN**; nothing is fabricated.

## 0. TL;DR status

- Prediction tags evaluated: `['full']`
- Main model(s): `full` (128), `full_256` (256). Same-budget subset: `full_sub150` = full-model preds restricted to the 150 zh scenes used by ablations/variants (for fair comparison with `full_s750` and ablations). Ablations/interventions: see `per_variant.csv`.
- Metrics: CLIPScore (Chinese-CLIP for zh, OpenAI CLIP for en), FID (torchvision InceptionV3), LPIPS-Alex, MSE/PSNR/SSIM, independent attribute classifiers (shape/object colour/background colour/count), and a read-only v4 baseline comparison.
- **Human blind evaluation: UNRUN** — no independent human raters are available in this environment; blind sheets and rating templates are prepared under `results/blind_pack/`, but no ratings were collected or invented.
- **GPU/NPU: UNRUN** — all numbers here were computed on CPU (the installed torch has no kernels for this host GPU, an MX250 sm_61 vs sm_75+ build). This is an evaluation-time fact only; H1 inference is CPU-only by design.

## 1. Environment & weights (eval-only, outside the repo)

- Cache root: `/home/ship-2057/.cache/hydrogen_eval` (outside repo).
- Python 3.12.3, torch 2.14.1+cu130, torchvision 0.29.2+cu132, transformers 5.18.0, numpy 2.3.5, scipy 1.18.1, Pillow 10.2.0.
- CPU only: torch.cuda.is_available()=True but CUDA kernels fail on this GPU (MX250 sm_61); harness probes a real CUDA op and falls back to CPU.

| weight | path | sha256 | size | status |
|---|---|---|---|---|
| openai_clip_vit_base_patch32 | /home/ship-2057/.cache/hydrogen_eval/hf/openai__clip-vit-base-patch32/pytorch_model.bin | a63082132ba4f97a… | 605247071 | ok |
| chinese_clip_vit_base_patch16 | /home/ship-2057/.cache/hydrogen_eval/hf/OFA-Sys__chinese-clip-vit-base-patch16/pytorch_model.bin | 7b7b583c210c8674… | 753177983 | ok |
| inception_v3_google_0cc3c7bd | /home/ship-2057/.cache/hydrogen_eval/torch/inception_v3_google-0cc3c7bd.pth | 0cc3c7bd75056d25… | 108949747 | ok |
| alexnet_owt_7be5be79 | /home/ship-2057/.cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth | 7be5be791159472b… | 244408911 | ok |
| lpips_lin_v0.1_alex | /home/ship-2057/.cache/hydrogen_eval/lpips/lpips_lin_v0.1_alex.pth | df73285e35b22355… | 6009 | ok |

Full hashes/versions are in `analysis/eval_env.json`; download receipts in `~/.cache/hydrogen_eval/download_report.json`.

## 2. Protocol definitions

### 2.1 Paired image metrics (MSE / PSNR / SSIM / LPIPS)
- Images are the delivered 8-bit RGB PNGs; floats are PNG/255 in [0,1].
- **MSE** = mean over H×W×3 of `(gen - target)^2`; **PSNR** = `10·log10(1/MSE)` (peak = 1.0); exact matches give `inf`.
- **SSIM** = 11×11 Gaussian (σ=1.5) valid convolution per RGB channel, mean over channels, C1=1e-4, C2=9e-4, (n−10)² windows — the same definition as the old `tesseract_img/text_cond/analysis/tc_common.py`; cross-checked on a real test image pair: |ΔSSIM| < 1e-14, |ΔMSE| = 0.
- Each generated image is paired with the target of the same scene and same resolution (128→128, 256→256).
- **LPIPS-Alex** (`lpips` 0.1.4, `net=alex`, `version=0.1`, `lpips=True`): torchvision AlexNet IMAGENET trunk (`alexnet-owt-7be5be79.pth`) + LPIPS linear weights (`lpips/weights/v0.1/alex.pth`); PNG→[0,1]→[−1,1], native resolution, no resize unless sizes differ (recorded as `resized_gen`). Lower = better; 0 = identical.

### 2.2 CLIPScore
- zh prompts → **Chinese-CLIP** `OFA-Sys/chinese-clip-vit-base-patch16`; en prompts → **OpenAI CLIP** `openai/clip-vit-base-patch32`.
- Cosine similarity between L2-normalised image and text embeddings of the prompt text verbatim (no canonicalisation).
- **CLIPScore = 2.5 · max(cos, 0)** (Hessel et al. 2021). Both raw cosine (`clip_cos_*`) and CLIPScore (`clipscore_*`) are reported. `*_all` = mean of per-image CLIPScores over zh and en rows (note each language uses its own encoder).

### 2.3 FID (standard InceptionV3)
- Backbone: torchvision `inception_v3`, weights `IMAGENET1K_V1` = `inception_v3_google-0cc3c7bd.pth`.
- torchvision-specific notes: pretrained loading sets `aux_logits=True` (AuxLogits weights are loaded; unused in eval mode) and `transform_input=True` (the model expects ImageNet mean/std-normalised input and internally maps to [−1,1]); `fc` is replaced by Identity so the feature is the 2048-d pool3 vector (Mixed_7c → avgpool).
- Preprocess (standard pytorch-fid style): RGB → PIL bicubic resize 299×299 (no crop) → /255 → mean (0.485,0.456,0.406), std (0.229,0.224,0.225).
- FID = ‖μ₁−μ₂‖² + Tr(C₁+C₂−2√(C₁C₂)); unbiased covariance (ddof=1); `scipy.linalg.sqrtm` with 1e-6 diagonal fallback.
- **Main protocol (lead-confirmed)**: native FID = the 300 **zh** generated images vs the 300 real targets at the same resolution (128 or 256), equal n. **en** (300 vs 300) is supplementary; `all` (zh+en 600 vs targets repeated per language, equal n) is supplementary.
- **Second-pass budget (lead, 22:58)**: `full_s750` and all ablation / variant / intervention tags are generated on **150 zh prompts** each. Their FID = 150 generated vs the 150 matched real targets (`n_gen`/`n_real` in `fid.csv`); `full_s750` is the same-budget checkpoint reference for the ablations. These 150-vs-150 FIDs are not directly comparable in n to the 300-vs-300 main FID — compare ablations against `full_s750`/same-budget rows.
- **Small-n caveat**: FID at n=300 is noisy; `real_split_half_{128,256}` rows in `fid.csv` give a finite-sample baseline (real targets split even/odd, 150 vs 150). Second-pass FIDs use n=150 vs 150. The shared-shape 64×64 comparison uses real64 n=40 and includes split-half baselines; treat all small-n FIDs as descriptive only.

### 2.4 Independent attribute classifiers
- Four from-scratch CNNs (shape 13 / object colour 10 / background colour 10+`default` / count `1`,`2`), **trained only on real training-split renders** (`data/images128/train` + labels from `data/scenes_train.jsonl`), input 64×64 RGB (real 128 downscaled bilinearly; every evaluated image — H1 128/256, v4 64, real target — is resized to 64 the same way).
- Never trained on generated images, val, or test; model selection on held-out 10% of train scenes (numeric id %10==0); final held-out accuracy on real test targets (`data/images128/test`).
- Semantics: single-object scenes → top-1 must equal `objects[0].shape` / `objects[0].color` (default `black` when colour omitted); pair scenes → semantic accuracy = prediction matches **either** object (the full-image top-1 cannot say which); left-object accuracy (`*_pair_left_acc`) and either-object accuracy (`*_pair_any_acc`) are reported separately. Background = scene `bg` or `default`; count = visual object count (2 for pair scenes or `count==2`; note the data field `count` is 1 for pair scenes).
- Per-concept breakdown uses `objects[0]` for pair scenes; pair-specific numbers are in `attr.csv` / `per_language.csv`.

### 2.5 n per tag / honest subsets
- `full`: 600 images (300 scenes × zh/en); `full_256`: 600 (when ready). Second-pass tags (`full_s750`, inference interventions, trained variants): 150 zh prompts each (lead compute budget); `n_images`/`n_clip_*`/`n_lpips`/`n_gen`/`n_real` in the CSVs give the exact n actually evaluated.
- CLIPScore and LPIPS use every available image per tag by default (`--clip-subset-others 0 --lpips-subset-others 0`; optional subsampling of intervention tags marks `subset=1`).
- MSE/PSNR/SSIM, attribute classifiers and FID use every available image for every tag. For second-pass tags FID uses the matched 150 real targets (same 150-prompt subset); `full_s750` is therefore the same-budget reference for ablations/variants.

## 3. Main results

### `full` (128×128)

| metric | value | n / note |
|---|---|---|
| Images generated | 16 | expected 16; missing 0 |
| CLIPScore zh (Chinese-CLIP) | — | n=0 |
| CLIP cosine zh | — | n=0 |
| CLIPScore en (OpenAI CLIP) | — | n=0 |
| CLIP cosine en | — | n=0 |
| FID zh (main; 300 vs 300 real targets) | — | lower=better |
| FID en (supplementary; 300 vs 300) | — | lower=better |
| FID all (zh+en vs targets repeated; 600 vs 600) | — | supplementary |
| LPIPS-Alex (mean, paired) | 0 | n=16; lower=better |
| MSE | 0 | n=16 |
| PSNR (dB) | — | n=16 |
| SSIM | 1 | n=16 |
| Shape accuracy (semantic) | 1 | single=1; pair-any=—; pair-left=— |
| Object colour accuracy (semantic) | 1 | single=1; pair-any=—; pair-left=— |
| Background colour accuracy | 1 | 11 classes (10 colours + default) |
| Count accuracy | 1 | visual count '1'/'2' |

### `full_256` — **UNRUN** (no predictions found)

### `full_sub150` — **UNRUN** (no predictions found)

## 4. Variant / ablation comparison (`per_variant.csv`)

| tag | kind | size | n | CLIPScore zh | CLIPScore en | FID zh | LPIPS | PSNR | SSIM | shape | colour | bg | count |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | main | 128 | 16 | — | — | — | 0 | — | 1 | 1 | 1 | 1 | 1 |

Notes: `trained_variant` = separately trained model variants (`no_mem`, `no_comp`, `mlp_only`, `no_mem_broken_compress`, `no_comp_no_memory`); `inference_intervention` = full model with an inference-time `-ablate` switch; `checkpoint` = `full_s750` (step-750 full checkpoint, 150 zh); `main_subset` = `full_sub150` (full model restricted to the same 150 zh scene ids as the ablations/variants). **Fair same-budget comparison**: compare ablations/variants/full_s750 against `full_sub150` (all 150 zh, same scene ids, same matched real targets), not against `full` (300 zh + 300 en). For intervention tags CLIP/LPIPS may be subsampled only if `--clip-subset-others > 0`; `clip_subset_*`/`lpips_subset` flags and `n_clip_*`/`n_lpips` give exact n (default 0 = all available images).
Expected directions (DESIGN §4.1): no_memory / no_exec / random_routing / random_retrieval / broken_compress should drop; permute_memory should match full; fixed/sparse reported as-is. See `per_concept.csv` and `attr.csv` for where drops occur.

## 5. Per-language breakdown (`per_language.csv`)

| tag | lang | n | CLIP cos | CLIPScore | FID | LPIPS | MSE | PSNR | SSIM | shape | colour | bg | count |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | zh | 8 | — | — | — | 0 | 0 | — | 1 | 1 | 1 | 1 | 1 |
| full | en | 8 | — | — | — | 0 | 0 | — | 1 | 1 | 1 | 1 | 1 |

## 6. Per-concept breakdown (`per_concept.csv`)

### `full` — by `shape` (both languages; lang-specific rows in `per_concept.csv`)

| value | n | CLIPScore(all) | MSE | PSNR | SSIM | LPIPS | shape | colour | bg | count |
|---|---|---|---|---|---|---|---|---|---|---|
| checker | 4 | — | 0 | — | 1 | 0 | 1 | 1 | 1 | 1 |
| heart | 2 | — | 0 | — | 1 | 0 | 1 | 1 | 1 | 1 |
| hexagon | 2 | — | 0 | — | 1 | 0 | 1 | 1 | 1 | 1 |
| plus | 4 | — | 0 | — | 1 | 0 | 1 | 1 | 1 | 1 |
| star | 2 | — | 0 | — | 1 | 0 | 1 | 1 | 1 | 1 |
| stripes | 2 | — | 0 | — | 1 | 0 | 1 | 1 | 1 | 1 |

### `full` — by `color` (both languages; lang-specific rows in `per_concept.csv`)

| value | n | CLIPScore(all) | MSE | PSNR | SSIM | LPIPS | shape | colour | bg | count |
|---|---|---|---|---|---|---|---|---|---|---|
| blue | 4 | — | 0 | — | 1 | 0 | 1 | 1 | 1 | 1 |
| cyan | 2 | — | 0 | — | 1 | 0 | 1 | 1 | 1 | 1 |
| orange | 2 | — | 0 | — | 1 | 0 | 1 | 1 | 1 | 1 |
| purple | 2 | — | 0 | — | 1 | 0 | 1 | 1 | 1 | 1 |
| red | 2 | — | 0 | — | 1 | 0 | 1 | 1 | 1 | 1 |
| white | 2 | — | 0 | — | 1 | 0 | 1 | 1 | 1 | 1 |
| yellow | 2 | — | 0 | — | 1 | 0 | 1 | 1 | 1 | 1 |

### `full` — by `bg` (both languages; lang-specific rows in `per_concept.csv`)

| value | n | CLIPScore(all) | MSE | PSNR | SSIM | LPIPS | shape | colour | bg | count |
|---|---|---|---|---|---|---|---|---|---|---|
| black | 2 | — | 0 | — | 1 | 0 | 1 | 1 | 1 | 1 |
| default | 12 | — | 0 | — | 1 | 0 | 1 | 1 | 1 | 1 |
| yellow | 2 | — | 0 | — | 1 | 0 | 1 | 1 | 1 | 1 |

### `full` — by `count` (both languages; lang-specific rows in `per_concept.csv`)

| value | n | CLIPScore(all) | MSE | PSNR | SSIM | LPIPS | shape | colour | bg | count |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 16 | — | 0 | — | 1 | 0 | 1 | 1 | 1 | 1 |

### `full` — by `mode` (both languages; lang-specific rows in `per_concept.csv`)

| value | n | CLIPScore(all) | MSE | PSNR | SSIM | LPIPS | shape | colour | bg | count |
|---|---|---|---|---|---|---|---|---|---|---|
| single | 16 | — | 0 | — | 1 | 0 | 1 | 1 | 1 | 1 |

### `full` — by `heldout_pair` (both languages; lang-specific rows in `per_concept.csv`)

| value | n | CLIPScore(all) | MSE | PSNR | SSIM | LPIPS | shape | colour | bg | count |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 16 | — | 0 | — | 1 | 0 | 1 | 1 | 1 | 1 |

### `full` — by `heldout_template` (both languages; lang-specific rows in `per_concept.csv`)

| value | n | CLIPScore(all) | MSE | PSNR | SSIM | LPIPS | shape | colour | bg | count |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 16 | — | 0 | — | 1 | 0 | 1 | 1 | 1 | 1 |

## 7. FID details (`fid.csv`)

**UNRUN** — no `fid.csv`.

## 8. Read-only comparison with v4 (Tesseract-Img text_cond alias, 38-label baseline)

Read-only: v4 CLI (`tesseract_img/deploy/bin/imgclitext-alias-linux-amd64`) was invoked from `/tmp` with absolute paths; the `tesseract_img/` tree was snapshotted before/after.
**UNRUN** — v4 comparison not run (`v4_evidence.json` missing).

## 9. Attribute classifier details (`analysis/classifier/meta.json`)

Training data: 6000 real train PNGs (data/images128/train (bilinear to 64x64)); labels from `data/scenes_train.jsonl`; never uses ['generated images', 'val split', 'test split'].
Input: 64x64 RGB [-1,1]; every evaluation image (H1 128/256, v4 64, real targets) is bilinearly resized to 64. Model: {'arch': 'AttrCNN(width=32, AdaptiveAvgPool 2x2, fc128)', 'input': '64x64 RGB [-1,1]', 'params': {'bgcolor': 453931, 'count': 452770, 'objcolor': 453802, 'shape': 454189}}. Val: train scenes with numeric id % 10 == 0 (held out from training). Epochs=6, batch=96, lr=0.002, seed=42.

| task | params | classes | n_train | held-out train-val acc | real test-target acc (never used in training) | best epoch | ckpt sha256 |
|---|---|---|---|---|---|---|---|
| shape | 454189 | 13 | 4440 | 0.9935 | single=0.98 (n=200); pair-any=0.73; pair-left=0.48 | 6 | 3232219df48f5106 |
| objcolor | 453802 | 10 | 4440 | 1 | single=1 (n=200); pair-any=0.94; pair-left=0.6 | 5 | df4d680ed734eac4 |
| bgcolor | 453931 | 11 | 2660 | 1 | all=1 (n=300) | 4 | 173f8a2e7d1097de |
| count | 452770 | 2 | 5400 | 1 | all=1 (n=300) | 4 | 3ca38f661af16436 |

Per-class accuracy and confusion matrices: `analysis/classifier/confusion_*.csv`; training curves: `analysis/classifier/train_log_*.csv`.

## 10. Blind human-evaluation pack (`results/blind_pack/`)

**Status: HUMAN BLIND EVALUATION = UNRUN.** No independent human raters are available in this environment; no ratings were collected, and no human-eval numbers are reported or invented. The pack below is prepared for a future independent rating session.

Blind pack status file missing — UNRUN.

## 11. UNRUN / limitations (explicit)

- **Human blind evaluation: UNRUN** (no independent raters; sheets/templates only).
- **GPU/NPU evaluation: UNRUN**; all metrics computed on CPU. The host GPU (MX250, sm_61) is unsupported by the installed torch build, so CUDA was not used.
- **Small-n FID**: native FID uses n=300 vs 300 (main) and v4 comparison uses n=39/40 real64; FID is a biased/noisy estimator at these sizes — split-half baselines are included. FID is not comparable across different real reference distributions.
- **Subset CLIP/LPIPS for intervention tags** (unless run with subset=0): deterministic spread subset; n shown in CSVs/tables.
- **Attribute classifiers** are independent from the generator but imperfect (see real-test accuracy); they are a coarse semantic check, not a substitute for human evaluation. Pair-scene shape/colour use either-object semantics.
- **v4 comparison口径**: v4 is a closed 38-label 32/64 NCA baseline; it is not expected to match H1 on colour/background/two-object prompts (those are capability probes where v4 rejects). Shared-shape FID compares v4-64 and H1-128down64 against the H1 real64 default-colour target distribution; v4 has its own canonical target style, so FID is not a like-for-like perceptual ranking of v4 vs H1. No claim is made that H1 beats v4 on v4's own canonical targets.
- **No answer-index/target leakage in H1 inference** is the lead/verifier/memory-agent scope; eval only consumes generated PNGs + prompt text.

## 12. Commands

```bash
# 1) eval-only weights (outside repo; HF_ENDPOINT=https://hf-mirror.com)
cd /tmp && python3 hydrogen_h1/analysis/download_weights.py
python3 hydrogen_h1/analysis/record_env.py
# 2) independent attribute classifiers (real train split only)
cd /tmp && python3 hydrogen_h1/analysis/train_attr_classifiers.py --epochs 7 --batch 96 --threads 2
# 3) full evaluation of results/preds/<tag>/<scene>_<lang>.png + v4 compare + blind pack + README
cd /tmp && nice -n 19 python3 hydrogen_h1/analysis/run_eval.py --threads 4 --clip-subset-others 100 --lpips-subset-others 100
#    (add --skip-v4 / --skip-fid / --skip-lpips / --skip-blind for partial runs)
# 4) standalone scripts
python3 hydrogen_h1/analysis/eval_clip.py --preds-dir hydrogen_h1/results/preds --tag full --out hydrogen_h1/results/metrics/clip.csv
python3 hydrogen_h1/analysis/eval_fid.py --gen-dir ... --real-dir ... --out hydrogen_h1/results/metrics/fid.csv
python3 hydrogen_h1/analysis/eval_lpips.py --preds-dir hydrogen_h1/results/preds --tag full --out hydrogen_h1/results/metrics/lpips.csv
python3 hydrogen_h1/analysis/eval_attr.py --preds-dir hydrogen_h1/results/preds --tag full --out hydrogen_h1/results/metrics/attr.csv
python3 hydrogen_h1/analysis/eval_v4_compare.py --threads 4 --out-dir hydrogen_h1/results/metrics
```

## 13. Artifact index

- `main.csv` — headline metrics for main model(s) + classifier real-test accuracy + v4/capability summary + UNRUN declarations.
- `per_variant.csv` — one row per tag (main / trained variants / inference interventions).
- `per_language.csv` — zh/en breakdown per tag.
- `per_concept.csv` — breakdown by shape/colour/bg/count/mode/heldout flags/template (+ size/position/color_omitted) for main tags, per language.
- `clip.csv` — per-image CLIPScore rows (all tags); `lpips.csv`/`lpips_summary.csv`; `image_metrics.csv` (MSE/PSNR/SSIM per image); `attr.csv` + `attr_targets.csv` + `attr_summary.csv`.
- `fid.csv` — all H1 FID rows + v4 FID rows + split-half baselines; `fid_h1.csv` intermediate.
- `v4_compare.csv`, `v4_capability.csv`, `v4_compare_testprompts.csv`, `v4_attr.csv`, `v4_attr_testprompts.csv`, `v4_clip.csv`, `v4_lpips.csv`, `v4_fid.csv`, `v4_evidence.json`, `v4_compare.log` — read-only v4 comparison.
- `run_manifest.json` — tags, counts, args, timing, device.
- `../blind_pack/` — blind sheets, hidden keys, empty rating templates, `HUMAN_EVAL_STATUS.json` (UNRUN).
- `../../analysis/eval_env.json` — environment/versions/weights sha256; `../../analysis/classifier/` — classifier ckpts/meta/confusions/logs.

