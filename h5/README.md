# Hydrogen H5 — H5-S + H5-R + H5-M + H5-O (clean-room RMO)

> H5 from zero: H5-S / H5-R / H5-O use **new weights, no H4/H3 checkpoint in the model path**; H5-M is a new corpus/index. H3/H4 remain history/baselines. H3-Lite/H3 runtime are used only for H5-O export/runtime compatibility (H5-O weights are new).

## 1. H5-S state core (from v0.1)
- 64 Q6 cells, d=64, T=K, **81,936 params**, state 16 KB, no attention/KV.
- Register-machine execution (4 regs, K=4, ops set/add/xor/sub): **99.25% ± 0.07** (3 seeds); K=8 87.62%, K=16 15.77%. Transformer baseline (75,024 params): 75.99% K=4; K=8 2.45%; K=16 0.08%. H5-S wins execution but is slower at batch=1 (1.48 ms vs 0.28 ms). No long-context claim.

## 2. H5-R router/translator
- New 718,355-param seq2seq (from scratch) maps natural-language arithmetic prompts to H5-S programs; no H3/H4 weights.
- Final 3-seed, n=4096: program exact seen **99.984%**, templates **100%**, paraphrase **100%**, novel phrasing **87.80% ± 8.57** (per-seed 99.63/79.64/84.13; op-token confusions on unseen clause orders). **H5-R→H5-S e2e exact 99.42% seen / 99.37% templates / 99.44% paraphrase / 88.92% novel**; route off/random → ~0%; no-H5-R direct seq2seq baseline 37.5–37.8% seen/templates (under-trained, 1 seed). H5-R is necessary and H5-S executes its programs; direct baseline much lower.

## 3. H5-M memory (BM25 + AST)
- **89,783 chunks / 16.7M BM25 tokens / 83.1M chars / 47,451 symbols** from real corpora (code, docs, OCR textbooks, H3 QA); 1M tokens exceeded 16.7×; literal 1M chunks not reached (honest).
- BM25 R@1 0.44 / R@10 0.876 / R@50 0.98 on symbol queries; hybrid AST+BM25 R@1 0.864 / R@10 1.0; symbol top1 0.69 (1.0 unique-name); warm p50 0.28–0.51 ms. Host custom format, not h2mi; not in APK (APK uses H3 RAG index as H5-M baseline).

## 4. H5-O decoder (free chat)
- New **4,937,920-param / 3-layer** decoder, from scratch (no H3-Lite init, no H4 weights); 1600 steps; new data = H3 identity/dialogue/IR rows + 700 teacher chat rows.
- RAG-on (H3 harness): dialogue **54.46%** (H3-Lite 65.18; v1 50.89), identity **83.58%**, IR valid **94.41%** / intent **82.68%**; RAG-off weak (dialogue 30.36%, IR valid 6.70%). Short replies; weak open-ended chat; not a general assistant.

## 5. H5-Chat Preview APK
- **H5/apk/hydrogen-h5-chat-preview.apk**, 28,128,404 B, sha256 **9aaaef8c37aec90a8531baafdd5cb44a1350d846edcd9e1196ba72a374766983**.
- `org.hydrogen.h5` / **Hydrogen H5 Chat** / 0.3-preview-h5o; minSdk 26 / targetSdk 34; **zero permissions, no INTERNET**; debug signed.
- Embeds **H5-O v2** 87929998… (19,799,190 B) + H3 RAG index fe6ab3c1… as **H5-M baseline**; no H3-Lite/H4/H1 assets.
- Emulator Android-34 offline: 29/29 checks; selfcheck 20/20; free-text UI chat; RAG on/off parity; screenshots/evidence H5/apk/.
- **Not in APK**: H5-R/H5-S host-only; new H5-M index host-only; single-turn; real device/arm64/API26-33/power/thermal/NPU UNRUN. **H5-O chat is weak** (below H3-Lite), so 'free chat' is an interface claim, not quality parity.

## 6. Honest verdict
- R/M/O modules exist and are tested: H5-S state core, H5-R router (strong program OOD), H5-M 16.7M-token BM25/AST memory, H5-O new chat decoder, H5-Chat Preview APK.
- The **full four-layer H5 is not all integrated in the APK or a single end-to-end loop**: H5-R/S/M are host-side; the APK is H5-O + H3 RAG baseline, with the H3 runtime. Do not call the APK 'H5 full'.
- H5-R (router→H5-S) and H5-M (host memory) are complete and tested separately; H5-O is not conditioned on H5-S/H5-M; H5-R/H5-M are not in the APK.
- H5-O free chat quality is below H3-Lite (54.46 vs 65.18); H5-R/S/M do not yet condition H5-O. The next real step is H5-O conditioned on H5-S/H5-M, multi-turn, and putting H5-R/S in the APK.
- Model host 192.168.2.201 **kept ON** (user request); **no poweroff**. GitHub main/tag updated; no Release (no PAT).