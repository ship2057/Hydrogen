# Hydrogen H5 — Clean-room SPEC (from zero)

## 0. Why H5 from zero
- H1/H2/H3: LLM+RAG core; hypercube was optional. H4: 97k-key-value router asked to be a general/chat model. Both failed the same way: **a narrow module was asked to do its weakest job**.
- H5 is a clean-room four-layer system. **H3/H4 weights are not loaded into the H5 main path**; they are only baselines/diagnostics. New H5 weights, new datasets, new git.
- H5 keeps the neural hypercube idea but only where it is structurally right: **state computation** (local evolution, sparse routing, compression, composition/execution). It is not asked to parse language or store 1M text.

## 1. Four layers (clean interfaces)
| layer | H5 component | input -> output | explicitly NOT |
|---|---|---|---|
| L1 | **H5-S state core** (new hypercube, no attention/KV) | structured query/IR route + candidate context -> state -> answer state/action | not a tokenizer, not a language decoder, not a 1M store |
| L2 | **H5-R router/translator** (new small encoder/LLM, <=20MB) | prompt/intent/code symbols -> query/key/IR/route | not the answer generator, no RAG answer |
| L3 | **H5-M memory** (BM25 + AST) | 1M code/text -> candidate context/evidence | not the answer; no free-form answer |
| L4 | **H5-O output head** | H5-S state -> code/text/image result; tiny format head only | no LLM fallback; no RAG answer |

## 2. First task suite (H5-S v0.1, no language)
1. **Program/register composition**: input a short program of local ops + registers; H5-S executes T steps; output final registers/result; exact verifier.
2. **IR/state execution**: H3 IR-like ops over a small state; H5-S composes steps; verifier checks final state/action; not retrieval of IR cell.
3. **Context compression/execution**: M key/value rows; aggregate/select/compose; M=16/32/64/128; measure accuracy, state, latency, no KV; no language.
4. **Long-context system**: later H5-M top-k + H5-S; not H5-S alone.

## 3. Gates (must pass before adding next layer)
- H5-S full > random/permuted/zero state; H5-S is answer computation (not optional).
- H5-R route random/off -> drop; route is prompt-derived, not target/answer leak.
- H5-M BM25/AST-only < H5 full; H5-S adds incremental value on candidates; context off -> drop.
- H5-O formatter off -> reward still correct (semantics in H5-S state); no LLM answer fallback.
- H4/H3/Transformer-R/BM25-only baselines; report both positive/negative.
- No KV cache in H5-S; state O(N*d); no attention over history.
- Every claim: 3 seeds, held-out, ablation, no leak; failures reported as failure.

## 4. Milestones (honest)
- **H5 v0.1**: clean repo/spec + H5-S task suite + H5-S trained (new weights) + 3-seed/ablation/Transformer comparison; **no chat**.
- **H5 v0.2**: H5-R + H5-M; closed memory/IR/context QA; H5-S still answer; APK demo for closed tasks.
- **H5 v0.3**: H5-O decoder (new, state->text); free-chat APK only after H5-O is trained and H5-S causal; not before.
- Free chat by tomorrow is **not** promised; if achieved with H3-Lite it would be H3, not H5.

## 5. Data / compute
- Host: 192.168.2.200 (R9700); /ship-ai/Hydrogen/h5; local /home/ship-2057/dsh-space/tai/H5; git from local; new H5 repo/tag after v0.1.
- H5-S data: synthetic program/IR/context tasks (generated) + real H3 IR/code rows as later evaluation; new splits; no H4/H3 weights.
- H5-R data: H3 IR/identity data + teacher/H5 synthetic; new router; H3-Lite only baseline.
- H5-M: BM25/AST 1M corpus built from available real code/text + H3 data; AST index for code.
- H5-O: teacher-distilled text/code decoder; new weights; no H3-Lite as main.
