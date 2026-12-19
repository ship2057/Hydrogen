# H5-O — results sheet

Final: `h5_o.h2m` sha256 `879299980c847f61005335daecdb3e017266c1c78004e12c7ea7fd9fde3516c0`, 19,799,190 B, 4,937,920 params, 3 layers / d320 / 4 heads / ffn 832 / vocab 4096 / max_seq 1024, H2M1, tokenizer_hotfix3.
Clean-room: new weights from scratch (`init_from=""`, init sha `1d00c221...` != H3-Lite init `99485784...`); no H3/H4 weights or H3-Lite checkpoint reuse; H3 identity/dialogue/IR rows used as DATA + 700 fresh Qwen-teacher chat rows (ports 21533/21530); H3 Go runtime and H3 eval harness unmodified/reused read-only.
Training: 1600 steps, bs16 x ga2, lr 1e-3 -> 1e-4, seed 20261227, mix identity 17% / dialogue 30% / chat 18% / IR 35%; 33.3 s; val loss 2.7088 (lowest observed 2.6895 @1400; best.pt = final step 1600). v1 comparison: sha `abca23e3...`, val 2.6211.

## H3 harness, RAG on (K=3, C=600, greedy), same data/rubric/index

| metric | H5-O v2 final | H5-O v1 | H3-Lite rerun |
|---|---|---|---|
| dialogue (112) | 54.46% | 50.89% | 65.18% |
| dialogue_paraphrase (40) | 60.00% | 67.50% | 47.50% |
| identity (268) | 83.58% | 82.09% | 86.19% |
| identity_paraphrase (106) | 79.25% | 81.13% | 82.08% |
| identity_perturb (38) | 86.84% | 81.58% | 89.47% |
| IR valid JSON (179) | 94.41% | 96.65% | 92.74% |
| IR intent | 82.68% | 85.47% | 78.77% |
| IR ops | 84.92% | 87.71% | 81.01% |
| IR field micro | 66.84% | 69.07% | 72.74% |
| IR exact | 11.17% | 10.61% | 36.31% |
| IR_paraphrase valid (34) | 88.24% | 97.06% | 91.18% |
| IR_paraphrase intent | 64.71% | 79.41% | 67.65% |

v2 RAG-on categories: dialogue clarify 65.00%, emotion 28.57%, greeting 63.64%, smalltalk 53.57%, thanks 78.57%; identity boundary 82.29%, identity 75.86%, provenance 91.78%, refusal 100.0%. Dialogue false-refusal 9.38% (v1 20.31%).
RAG-off (plain) v2: dialogue 30.36%, identity 3.73%, IR valid 6.70% -> not usable; APK should ship with H3 RAG index.

## Go runtime
- selfcheck 17/17 ok (`results/go_selfcheck.json`); trailer/content sha `d89326de...`, weights sha `9a87be43...`.
- Go h2cli vs Python infer_ref greedy text parity 5/5 exact (`results/go_ref_parity.json`).
- Chat samples via Go h2cli, RAG on, max_new 160: `results/chat_samples_rag.json`; plain: `results/chat_samples_plain.json`.

## Honest verdict
- Better than v1 on dialogue/identity/false-refusal; worse than v1 on IR valid/intent; v2 chosen as final for the free-chat APK because it is the stronger chat model while still passing IR validity/intent above H3-Lite rerun.
- Still below H3-Lite on dialogue (54.46% vs 65.18%) and slightly below on identity. Free chat quality is limited: short replies, occasional repetition/degeneration on open-ended prompts (see samples); `-repetition-penalty 1.15` mitigates loops only. Not a general assistant; no H5-S state conditioning yet; single seed; no code/memory/long-context training.
