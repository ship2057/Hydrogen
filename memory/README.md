# Hydrogen H1 — Memory Layer Reference, Tests, and Audit

This directory owns the independent verification of the H1 **memory / compression layer**
(DESIGN_H1.md v1.0, finalized architecture of 2026-12-18):

- deterministic tokenizer and content-token selection (first <=8 shape/color tokens),
- 48-slot content-addressed memory bank (`K_key` 48x64, `K_val` 48x4x8x8),
- cosine top-k retrieval (`k=2`, `tau=0.1`, `<=16` retrievals),
- fixed bucket layout (shape 0-15, obj color 16-31, bg color 32-47),
- consistent slot-permutation invariance (`permute_memory`),
- pairing-driven 8x8x11 memory canvas fusion,
- compressed (`z` + canvas) vs raw-context state accounting,
- prompt-only inference API (no labels / target slots / scene metadata).

Write scope: `hydrogen_h1/memory/**` and `hydrogen_h1/results/retrieval/**` only;
`infer_go/**`, `train_export/**`, `data/**` are read-only for this work.

## Files

| File | Description |
|---|---|
| `memlib.py` | Independent Python reference implementation (no import of lead code): tokenizer, cosine top-k, layout-aware premultiplied canvas fusion (general + bit-exact Go accumulation), state accounting, `.h1m` container reader, Go-frozen ablation/routing RNG helpers, plus an independent NumPy L2 text encoder/q_proj/pairing/layout-head forward (`reference_text_forward`), prompt-only weight pass (`reference_memory_from_prompt`) and provider-based `reference_memory_infer`. |
| `test_memory.py` | 54 unit tests: synthetic banks/vocab/container + brute-force cross-checks + PyTorch-formula cross-check of the NumPy text encoder; optional integration tests against exported `data/vocab.json`, `data/scenes_test.jsonl`, `infer_go/models/h1_128.h1m`. Uses `unittest` (no pytest dependency). |
| `audit_memory.py` | Audit over the exported model, Go CLI `-debug` JSON, `data/scenes_test.jsonl` and ablation preds. Writes CSV/JSON/README to `results/retrieval/`. |
| `README.md` | This file. |

Audit results live in `../results/retrieval/` (`retrieval_accuracy.csv`, `role_confusion.csv`,
`slot_permutation.csv`, `state_accounting.csv`, `retrieval_audit_summary.json`, `README.md`, plus
pairing/ablation/per-query evidence CSVs).

### Final audit snapshot (2026-12-18, final h1_128.h1m)

- Status **PASS**: 0 hard failures, 0 UNRUN; 600 test prompts / 1,790 content queries; 150-prompt
  ablation subset (zh) and 600-prompt full/256.
- Model: 101 tensors, 1,922,186 params, trailer/file hashes match, embedded vocab == data/vocab.json,
  config cells=16/patch=8/D=8/T=4/local_dims=[0,1,4,5]; tokenizer matches 600/600 scene token_ids
  (and 13,200/13,200 all splits in tests) and 600/600 Go debug tokens.
- Retrieval vs independent cosine top-k: 0 slot mismatches, max|cos diff| 7.5e-8, max|weight diff|
  6.9e-8; accuracy top-1 97.15% / top-2 99.66% / top-4 100% (shape 100/100/100; objcolor
  98.47/100/100; bgcolor 85.19/97.78/100). Errors are confined to held-out word-order templates
  (zh single_bg_wordorder: bgcolor->objcolor; pair_wordorder: obj_slot ordering).
- Independent weight-only pass: q_t max|diff| 1.9e-7, pairing probs <=4.1e-7, 0 slot mismatches,
  layout-head class 0 mismatches, canvas max|diff| 1.8e-7, identical accuracy.
- Canvas: bit-faithful Go-exact fusion reproduces Go canvas bytes/canvas_sha256 on 600/600 prompts (max abs diff 0.0; general float64 fusion max diff 2.4e-7). Debug JSON floats alone are 429/600 digest-self-consistent because Go writes -0.0 as `-0`, which Python parses as integer 0; the go-exact fusion is the authoritative check.
- Pairing: obj_slot 89.74%, is_bg 95.05%, role 97.26%, exact 89.05% (en 93.0/100/100/94.1;
  zh 86.4/90.1/94.5/84.0); misses concentrated in word-order templates.
- permute_memory: 150/150 PNG byte-identical, SplitMix64(seed^0x5EED1234) mapping reproduced,
  weights/cos/canvas identical; random_retrieval: 445/445 deterministic slots matched, top-1
  93.9%->0.67%, PSNR -6.38 dB (94% prompts worse), canvas changed on 150/150.
- State: full 3,840/19,200/61,440 B, constant across 600 prompts and L=2/8/16/32 CLI scaling
  (L=32 truncated to 16); no_comp compressed=raw=19,200 (z_dim=0); no_mem memory=0;
  mlp_only/no_memory/broken_compress/full_256 keep full allocation.
- Routing diagnostic (informational): layout-conditioned q/r wiring reproduces Go
  (fixed/random/sparse rules 600/600 active matches); effective routing is effectively collapsed
  (max prompt dev 9.2e-4, top-1 dim constant 5, second dim ~1e-6); sparse output is byte-identical
  to full for that reason (reported honestly).
- No-label audit PASS: no forbidden CLI flags or reference params, -target_slot rejected,
  empty prompt rejected without PNG, same prompt byte-identical, 42/42 duplicate-text prompt
  groups (across different scenes) produce identical retrieval/pairing/canvas/PNG.

Details/tables: ../results/retrieval/README.md and retrieval_audit_summary.json.

## Finalized contract used by the reference

- **FINAL architecture (lead, 2026-12-18):** `d_model=128` (4 layers), `T=4`,
  `cells=16x16`, `patch=8`, `D=8` for 128; `cells=32x32`, `patch=8`, `D=10` for 256;
  `d_h=48`, `dec_hidden=96`, `z_dim=256`, `raw_dim=4096`, `K=48`, `d_key=64`, `L=16`
  (~1.92M params). Memory canvas remains 8x8; state bytes unchanged
  (`compressed=3840`, `raw=19200`, `memory=61440`). Hypercube routing uses sparse local
  wiring `local_dims`: `[0,1,4,5]` for 128, `[0,1,5,6]` for 256 (softmax restricted to these dims).
- **Bank:** 48 slots (`48*(64+256)*4 = 61,440 B`); shape slots 0..12 used (13-15 spare),
  obj-color 16..25 used (26-31 spare), bg-color 32..41 used (42-47 spare); spare values are zero.
- **Retrieval:** for each of the first <=8 content tokens, `q_t = W_q h_t` (64-d) is compared by
  cosine against all 48 keys (all slots, content-addressed); top-2; weights are
  `softmax(cos/tau)` over the top-2 with `tau=0.1`; total retrievals = `2*Q <= 16`.
  Ties break to the lower slot index.
- **Fusion (FINAL layout head + premultiplied canvas):** `v = sum_j w_j * K_val[slot_j]`
  (4x8x8; ch0=mask, ch1..3=R,G,B). Shape tokens accumulate `v[0]` into the paired object's
  mask sum (RGB ignored); color tokens accumulate `v[1:4]` into the paired object's RGB
  sum/count or the bg RGB sum/count when `is_bg` (mask ignored). Masks are placed by the
  layout-head class `layout = argmax(layout_head(c))` (0 center, 1 left: obj0 shift -1,
  2 right: obj0 shift +2, 3 pair: obj0 -1 / obj1 +2, 4 count-two: obj0 duplicated at
  left+right, obj1 zero), then clipped to `[0,1]`. Object RGB is the mean over colors
  (default `(0.08,0.08,0.08)`) **premultiplied by its mask**; bg RGB is the mean over bg
  colors (default `(0.90,0.90,0.90)`, never premultiplied). Raw default canvas (used when
  memory is disabled) keeps obj `0.08`. Canvas layout: `[obj0 R,G,B, obj0 mask, obj1
  R,G,B, obj1 mask, bg R,G,B]`, 8x8 spatial, channel-first row-major on the wire.
- **State:** `compressed = z(256*4=1024) + canvas(704*4=2816) = 3840 B`.
  `raw_allocated = H(16*128*4=8192) + memory evidence(8*256*4=8192) + canvas(2816) = 19,200 B`.
  `memory_bytes = 61,440 B`. Logical (unpadded) raw is
  `L_eff*128*4 + Q_eff*256*4 + 2816`; the encoder truncates at L=16 and <=8 content queries,
  so logical raw saturates at 19,200 B. L=8/16/32 prompts are tested in `audit_memory.py`.
  Per lead clarification, raw evidence uses all 8 padded query slots (unused slots gather H at
  content_pos=0 and run the same top-k retrieval); debug retrieval/pairing/canvas report only the
  actual Q queries.
- **Routing (informational, outside memory scope):** q/r softmax only over `local_dims` (others
  `-1e9`); `effective[e] = sum_{d+s=e mod D} q[d] r[s]`; active = top-2 of effective;
  `fixed_routing`: q one-hot `local_dims[t % len]`, r one-hot `local_dims[0]`;
  `random_routing`: SplitMix64(`seed ^ 0xBADF00D ^ (t*7919+17)`), `-log(u+1e-12)` per local dim;
  `sparse`: top-2 effective dims renormalised. Helpers in `memlib`; `audit_memory.py` verifies
  fixed/random/sparse debug and reports routing collapse (prompt-to-prompt deviation, entropy,
  active top-1/top-2, support outside local_dims).
- **Ablation RNG (frozen in Go):** `permute_memory` = SplitMix64(`seed ^ 0x5EED1234`) +
  Fisher-Yates i=47..1, `new[i]=old[perm[i]]`; `random_retrieval` =
  SplitMix64(`seed ^ 0xA11CE ^ (qi*131+7)`), k draws per query, cosines recomputed for replaced
  slots and weights = softmax(cos/tau). `memlib.permute_memory_permutation` and
  `memlib.random_retrieval_topk` reproduce these; verified bit-for-bit on Go debug output.
- **Spare slots:** initialised zero, but trainable; observed drift on the exported model is
  reported (not treated as failure unless gross).
- **Inference inputs:** prompt text only. The Go CLI must not accept target/label/slot flags;
  the reference entry point is
  `reference_memory_infer(prompt, bank, tokenizer, query_provider, pairing_provider)`.
  `scenes_test.jsonl` `token_targets` are used only post-hoc for accuracy scoring.

## Tokenizer reconciliation

The tokenizer was implemented from DESIGN (Chinese greedy longest-match; English lowercase,
punctuation stripped, direct lookup then `es`/`s` plural normalisation; max 16 tokens; full-width
ASCII folding). After the frozen `data/vocab.json` and scene labels were exported, the reference
was checked against `token_ids` of **all prompts in all splits**: 12,000 train + 600 val + 600 test
= **13,200 / 13,200 exact matches** (this is asserted by `test_memory.py` on the test split and by
`audit_memory.py` against CLI debug tokens). Synonyms are separate token IDs mapping to the same
canonical concept; the emitted alias ID is used directly.

## Running

```bash
cd hydrogen_h1/memory
python3 -m unittest -v test_memory.py

# full audit using lead debug/preds when available; CLI used only for missing tags
nice -n 19 python3 audit_memory.py --root .. --model ../infer_go/models/h1_128.h1m \
    --tag full --run-cli auto --out ../results/retrieval
```

Options: `--run-cli never|auto|always`, `--max-prompts N`, `--skip-images`, `--allow-missing`,
`--seed` (default 0), `--work-dir` (default `<out>/work`, holds CLI runs for scaling/leakage and
any missing tags). Audit exits non-zero on hard integrity failures; UNRUN items are reported
explicitly and never fabricated.

## What the unit tests cover

- constants and byte accounting (3,840 / 19,200 / 61,440; L=8/16/32 logical growth);
- go-exact float32 canvas fusion (`compose_canvas_go`) vs general fusion for layouts 0..4,
  premultiplied RGB, channel-first serialisation/digest, layout shifts (left/right/pair/two);
  Go-frozen RNG helpers (`permute_memory_permutation`, `random_retrieval_topk`,
  `fixed_routing_probs`, `random_routing_probs`) and local-dims support;
- tokenizer longest-match, synonyms/aliases, English plural/punctuation, truncation, <=8 content
  queries; optional check against all scene `token_ids`;
- cosine top-k vs pure-Python brute force (25 random banks x k=1,2,3,5,48), softmax/tau, tie
  breaking, zero-key safety, query/retrieval caps (`<=8` queries, `<=16` retrievals, k=4 -> 4
  queries);
- bucket separation on a block-structured planted bank (no cross-role top-1; planted top-1 100%);
- slot permutation: SplitMix64 permutation properties, retrieval equivariance and weighted-value
  invariance under consistent keys+values permutation (across buckets too), canvas invariance;
- canvas fusion: defaults, shape-only mask, color-only RGB, bg color, two objects, top-2 blend,
  mean over repeated colors, mask sum clipping, debug-entry construction, and a scalar-loop
  independent cross-check;
- independent L2 encoder + layout head (`reference_text_forward`): matches an independently
  written PyTorch formula reference to <1e-9 on random weights (H/c/q/obj_prob/bg_prob/layout_probs),
  padding-mask and >16 token truncation; `reference_memory_from_prompt` (prompt text + weights only)
  gives retrieval equal to cosine top-k of its own q, layout class/probs, canvas equal to fusion of
  its entries under that layout (general and Go-exact), state bytes, determinism, prompt sensitivity;
- prompt-only API: forbidden parameter names absent; retrieval depends on prompt; pairing changes
  only the canvas; wrong prompt follows wrong concept slots;
- `.h1m` container: synthetic round-trip, manifest hash checks, tamper detection (weights, trailer,
  magic, truncation);
- optional exported model checks (bank shapes, spare slots zero, config) when artifacts exist.

Expected: `Ran 54 tests ... OK` (the model integration test runs once `infer_go/models/h1_128.h1m` is exported; skipped before that).

## Audit method and tolerances

0. **Independent weight pass:** re-run tokenizer -> NumPy text encoder -> q_proj/pairing heads ->
   cosine top-k -> canvas fusion from prompt text + exported weights only; compare q_t, pairing
   probs/argmax, top-2 slots, cosines/weights and canvas against the Go debug JSON (debug q/pairing
   are not trusted). Tolerances: q/pairing prob/canvas 5e-3, cosine/weight 2e-3, slots exact.
1. **Model/vocab:** parse `.h1m`, verify header lengths/reserved bytes, trailer =
   SHA256(header||manifest||vocab||weights), manifest hash fields, finite weights, tensor
   offsets/overlaps, `num_params`, bank shapes/bytes, spare-slot zero, config values; compare
   embedded vocab to `data/vocab.json`; compare debug `model_sha256`/`file_sha256` to parsed values.
2. **Retrieval:** for every debug query vector `q`, independently compute cosine against the
   parsed 48 keys, top-2, and `softmax(cos/0.1)`; debug slots must match exactly; cosines and
   weights must match within `5e-4` (float32/float64 paths). Track per-query expected count
   (`2*min(content_tokens,8)`), first-8 content-token coverage, token-index alignment.
3. **Accuracy vs parse labels:** top-1/top-2/top-4 hits against `token_targets[].slot`; role
   confusion compares the bucket of the top-1 slot with the parse role; pairing accuracy checks
   `obj_slot` (shape/objcolor), `is_bg` (colors), derived role, and exact pair, plus probability
   sums/argmax consistency.
4. **Canvas (FINAL layout head + premultiply):** independently fuse from debug
   retrieval+pairing+layout+model values and compare with debug `canvas` floats and
   `canvas_sha256`. Masks follow the layout-head class (center/left/right/pair/two), object RGB is
   premultiplied by its mask, bg is not. A bit-faithful float32-accumulation fusion
   (`compose_canvas_go`, planar channel layout) reproduces the Go canvas digest bit-for-bit; the
   general float64 reference must agree within 2e-3. The Go canvas channel order is auto-detected:
   channel-first `(11,8,8)` row-major is assumed per lead contract; channel-last `(8,8,11)` is also
   tried and the closer layout is reported. Threshold `2e-3` absolute.
5. **Permutation:** compare `full` vs `permute_memory` PNGs (byte equality or <=1 LSB) and debug
   retrieval/canvas. The reference re-implements SplitMix64 + Fisher-Yates; both mapping
   conventions (old->new / new->old) are tested against the observed slot remap, and the actual
   derived mapping consistency (bijection across all queries) is verified independently of RNG
   bit-equality. Weights/cosines/canvas must be invariant; slots must actually change.
6. **Ablations:** image MSE/PSNR (and a local Gaussian-SSIM diagnostic) vs 128 targets for
   available `results/preds/<tag>`; paired deltas vs `full`; `random_retrieval` debug check that
   weights are kept, slots change, retrieval accuracy drops and canvas changes.
7. **State:** reconcile test-set debug state tuples, run L=2/8/16/32 prompts through the CLI and
   compare `state.compressed_bytes`/`raw_bytes`/`memory_bytes`, token truncation, query counts.
8. **Ablation RNG:** `random_retrieval` and `permute_memory` slot choices/cosines/weights are
   re-computed from the frozen SplitMix64 formulas and compared with Go debug (slots exact,
   cos/weight tolerance 2e-3); content-addressing is verified by mapped slots/weights/canvas.
9. **Routing diagnostic (informational):** read debug `routing.steps` and report whether routing is
   prompt-independent/collapsed: prompt-to-prompt deviation of dim/rot/effective weights, entropy,
   active top-1/top-2 dims, `effective == circular_convolution(q, r)`, support outside `local_dims` /
   `(local+local) mod D`, and verify `fixed_routing` / `random_routing` / `sparse` debug against the
   frozen rules. Routing/execution is outside
   the memory-layer audit scope; this is reported honestly for lead's routing-collapse claim.
10. **No-label audit:** inspect Go CLI flags and source for forbidden inputs (target/label/slot/
   object/bg/parse/answer), run empirical checks (`-target_slot 0` must be rejected; empty prompt
   must fail without PNG; same prompt twice byte-identical), and verify duplicate prompt texts
   across different scenes produce identical retrieval/pairing/canvas/PNG (pure prompt function).

## Limits / honest notes

- Direct Go canvas comparison relies on debug `canvas`/`canvas_sha256` (provided per lead
  contract); the independent weight pass additionally recomputes the canvas from prompt text +
  weights, and the NumPy encoder is cross-checked against a PyTorch-formula reference in unit tests.
- The `permute_memory` / `random_retrieval` RNG call order is reproduced against the frozen Go
  convention; if Go ever changes it, the audit reports `mapping_detected=not_reproduced` and still
  verifies invariance via mapped slots/weights/canvas and a consistent derived bijection.
- Image metrics here are MSE/PSNR + local SSIM; FID/LPIPS/CLIP/attribute-classifier metrics are
  owned by `eval-agent` (`results/metrics/`).
- Audit depends on lead-produced `results/debug/{full,permute_memory,random_retrieval}` and
  `results/preds/*`; missing pieces are listed as UNRUN or filled by CLI (`--run-cli auto`).
- CPU use: the audit is single-process; heavy CLI loops are run with `nice -n 19` and only for
  missing tags, to stay out of the way of training.

## Evidence

See `../results/retrieval/README.md` and `../results/retrieval/retrieval_audit_summary.json` for the
generated tables, check results, raw evidence paths, and explicit UNRUN list.
