# Hydrogen H5-S v0.1 — clean-room state core

> **H5 from zero.** H5-S is a new 81,936-parameter state core; **no H4/H3 weights are loaded**. New task, new synthetic data, no attention, no KV cache. H4/H3 are preserved as history/baselines only.

## Result (clean-room H5-S v0.1, 3 seeds x 6k steps)
Task: register-machine execution. 4 registers (0..15), K=4 instructions (op,target,arg) with ops set/add/xor/sub; H5-S executes K local steps; outputs final 4 registers; exact all-register verifier.

| model | params | state | K=4 all-register acc | K=8 | K=16 |
|---|---|---|---|---|---|
| **H5-S** (64 Q6 cells, T=K, no attention/KV) | 81,936 | 16,384 B | **99.25% ± 0.07** | **87.62%** | **15.77%** |
| Transformer baseline (2 layers, d=64, 4 heads, attention, one-shot) | 75,024 | attention memory (no KV for one-shot) | 75.99% ± 3.62 | 2.45% | 0.08% |

H5-S wins the execution task and generalizes better to K=8/K=16; both fail long-K (K=16) badly. H5-S has no attention and no KV cache; it is **slower** than the Transformer baseline at batch=1 (1.48 ms mean / 0.53 ms p50 vs 0.28 ms), so no latency claim.

## Controls (eval seed 20261219; H5-S trained model)
- full K=4: **99.45%**; state_zero: **0.29%**; inst_off: **0.18%**; no_neighbor: **96.52%** (cube messaging gives only ~3pp on this task; the core is currently mostly per-cell instruction execution).
- K=8 86.97%; K=16 14.24% -> **no long-context claim**. H5-S v0.1 is one execution task, not a general backbone.
- H5-S is slower than Transformer at batch=1; accuracy is the only win here.

## What is NOT built
- **H5-R** (new router/translator): not built. H5-S receives structured instructions (op,target,arg); no prompt->IR/route yet.
- **H5-M** (BM25/AST 1M): not built.
- **H5-O** (new decoder/free chat): not built. **No H5-Chat APK, no free chat, no H5 APK.** H3-Lite is not used as H5 output.
- H5-R/M/O and a real 1M corpus are next; H5 full is not a one-night result.

## Why this is from zero
- New H5-S code/weights/data; no H4/H3 checkpoint in the model path.
- H4's 97k key->value router and H3's LLM+RAG are not reused; H5-S is a new state core with its own task.
- The old models were asked to do their weakest jobs; H5-S is only asked to execute structured state transitions.

## Files
- h5_s_core.py — H5-S + register task + Transformer baseline
- h5_s_eval.py — ablation, K scaling, latency
- results/h5_s_seed*.json, results/h5_tf_seed*.json, results/h5_eval.json
- SPEC_H5.md — clean-room four-layer plan

## Git
- H5 is a new directory/tag; H4/H3 untouched. No Release (no PAT). **Model host 192.168.2.200 was powered off after syncing.**
