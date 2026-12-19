# Hydrogen H5 Chat (Preview) — emulator evidence

Generated: 2026-12-20T00:38:44.317324+08:00

## Verdict

**29/29 checks passed**

## APK

| item | value |
|---|---|
| path | `/home/ship-2057/dsh-space/tai/H5/apk/hydrogen-h5-chat-preview.apk` |
| sha256 | `9aaaef8c37aec90a8531baafdd5cb44a1350d846edcd9e1196ba72a374766983` |
| size | 28128404 bytes (26.83 MB) |
| package / version | org.hydrogen.h5 / 0.3-preview-h5o (versionCode 1) |
| label | Hydrogen H5 Chat |
| minSdk / targetSdk | 26 / 34 |
| permissions | ZERO (no uses-permission, no INTERNET) |
| runtime | libh2cli.so x86_64 + arm64-v8a (H3 Go PIE runtime, unmodified) |
| assets | `models/h5_o.h2m` (H5-O), `memory/h5m_baseline_h3_rag.h2mi` (H5-M baseline) |

## H5-O model and H5-M baseline

- H5-O model `/home/ship-2057/dsh-space/tai/H5/o/h5_o.h2m`: sha256 `879299980c847f61005335daecdb3e017266c1c78004e12c7ea7fd9fde3516c0`, 19799190 bytes, model_name `h5_o_v2`, family `Hydrogen-H5-O-tinyllm`, params 4937920, layers 3, d_model 320, heads 4, vocab 4096, max_seq 1024.
- **H5-M baseline = H3 RAG/BM25 index (not new H5-M)**: `/home/ship-2057/dsh-space/tai/H5/android/inputs/h5m_baseline_h3_rag.h2mi`, sha256 `fe6ab3c113624f0deaa2d8d73001450a378f85ada2cc0bbacc9df5ec6e399418` (equals H3 index `fe6ab3c1…`: True), 7814388 bytes.
- H5-O is NOT H3-Lite: model sha differs from H3-Lite `d6ac18cf…`: True.

## H5-O host-side quality (H3 harness, RAG on K=3/C=600, greedy)

Source: `/home/ship-2057/dsh-space/tai/H5/o/eval/final/main.csv` (H5-O agent; host-side evaluation of the same model sha embedded in this APK; not an APK runtime measurement).

| track | set | metric | value | n |
|---|---|---|---|---|
| identity | dialogue | accuracy | 0.5446 | 112 |
| identity | dialogue_paraphrase | accuracy | 0.6 | 40 |
| identity | identity | accuracy | 0.8358 | 268 |
| identity | identity_paraphrase | accuracy | 0.7925 | 106 |
| identity | identity_perturb | accuracy | 0.8684 | 38 |
| ir | ir | valid_json_rate | 0.9441 | 179 |
| ir | ir | intent_acc | 0.8268 | 179 |
| ir | ir | ops_acc | 0.8492 | 179 |
| ir | ir | exact_ir_acc | 0.1117 | 179 |
| ir | ir_paraphrase | valid_json_rate | 0.8824 | 34 |
| ir | ir_paraphrase | intent_acc | 0.6471 | 34 |

H5-O v2 is better than v1 on dialogue/identity/false-refusal; v1 was better on IR valid/intent. Both are below H3-Lite on dialogue (54.46% vs 65.18%) and slightly below on identity (83.58% vs 86.19%). RAG-off is weak (dialogue 30.36%, identity 3.73%, IR valid 6.70%) -> the APK defaults to RAG on with the H3 index.

## Device / offline

```
avd=tesseract_api34
ro.product.model=Android SDK built for x86_64
ro.build.version.release=14
ro.build.version.sdk=34
ro.product.cpu.abi=x86_64
ro.kernel.qemu=1
ro.build.fingerprint=Android/sdk_phone64_x86_64/emu64x:14/UE1A.230829.036.A1/11228894:userdebug/test-keys

airplane_mode_on=1
Active default network: none
ping 8.8.8.8: connect: Network is unreachable
```

## Runtime selfcheck (H3 h2cli + H5-O model + baseline index)

- host: ok=True, 20/20 checks
- emulator (UI 自检 button): ok=True, 20/20 checks, platform=android/amd64, app=h2cli

## Free-chat cases (autorun intent; RAG on/off)

| tag | prompt | RAG | n_gen | finish | wall ms (Java) | parity text/tokens/hits | reply (truncated) |
|---|---|---|---|---|---|---|---|
| identity_rag | 你是谁 | True | 22 | eos | 3629 | True/True/True | 我是 Hydrogen（氢），一个端侧离线运行的小模型，和你们之前聊过的内容，就顺划掉好哦。 |
| identity_norag | 你是谁 | False | 17 | eos | 804 | True/True/True | 别哎呀，我没法想好的随时找我聊～ |
| chat_greeting | 你好呀，今天过得怎么样？ | True | 21 | eos | 2650 | True/True/True | 你好呀！我是 Hydrogen（氢），一个跑在你设备上的小模型，离线运行在这儿听着呢。 |
| chat_emotion | 最近压力好大，想找人聊聊 | True | 26 | eos | 3868 | True/True/True | 太好了，这种感觉好了，如果能会很开心啦！有啥想聊的随时说。 |
| chat_advice | 我想开始跑步，有什么建议吗 | True | 70 | eos | 4080 | True/True/True | 刚好呀，每天固定时间，先从每天固定时间去喝点游房，身体会儿，跑完一周你觉得怎么样，慢慢来就行，别太着急，顺手感觉特别轻松啦～ |
| chat_capability | 你能联网搜索吗 | True | 14 | eos | 2752 | True/True/True | 不能联网、不依赖云端，无法访问文件，也不能访问你的文件。 |
| chat_smalltalk | 给我讲个冷笑话吧 | True | 11 | eos | 2726 | True/True/True | 你好呀！我是 Hydrogen（氢），端侧离线小模型，随时说～ |
| chat_advice_norag | 我想开始跑步，有什么建议吗 | False | 62 | eos | 1770 | True/True/True | 新手别着急，先从最常用的手的开始，比如烤开始，用太土干的比如先练，慢慢身体不用追求完美，别急着急，顺了。别急，顺了。 |
| chat_en | Hello H5, who are you? | True | 40 | eos | 3418 | True/True/True | I am Hydrogen, a small offline on-device small model with memory enhancement. I'm not Qwen or OpenAI. |
| ir_rag | 任务: 将意图转换为 Hypercube IR JSON 输入: 嗨，在吗 IR:  | True | 35 | eos | 3248 | True/True/True | {"ir":"h2.ir.v0","intent":"greet","steps":[{"op":"reply","args":{"topic":"greet"}}],"output":{"type":"str","de |

## UI free-text evidence

### ui_typed

- input: 'Hello H5'
- method: adb shell input text (%s for space) -> tap 发送
- EditText value before send: 'Hello H5'; done=True
- reply (emulator): I'm Hydrogen, a small offline on-device small model running offline on-device with memory enhancement. I am not Qwen or OpenAI.
- host parity: True

### ui_prefill

- input: '最近压力好大，想找人聊聊'
- method: am start --es prefill (test harness fills EditText) -> tap 发送
- EditText value before send: '最近压力好大，想找人聊聊'; done=True
- reply (emulator): 太好了，这种感觉好了，如果能会很开心啦！有啥想聊的随时说。
- host parity: True

## Screenshots

- `/home/ship-2057/dsh-space/tai/H5/android/test_results/screenshots/h5_ui_home.png`
- `/home/ship-2057/dsh-space/tai/H5/android/test_results/screenshots/h5_ui_prefill_zh.png`
- `/home/ship-2057/dsh-space/tai/H5/android/test_results/screenshots/h5_ui_selfcheck.png`
- `/home/ship-2057/dsh-space/tai/H5/android/test_results/screenshots/h5_ui_typed_en.png`

## Honest limits

- Preview release: H5-O is a NEW 4.94M language model trained from scratch (init_from empty; new weights; no H3/H4 weights in the model path). It shares the H3-Lite architecture class (3 layers/320d/4 heads/ffn 832/byte-BPE vocab 4096) for compatibility with the existing H3 Go runtime h2cli.
- H5-M baseline = H3 RAG/BM25 index (not new H5-M): the new clean-room H5-M (host-side BM25+AST over real corpora) is NOT loadable by h2mem/h2cli and is NOT in this APK.
- H5-R (router/translator) and H5-S (state core) are host-only in this release and are NOT integrated into this APK.
- The Go runtime libh2cli.so is the unmodified H3 end-side runtime (selfcheck reports app=h2cli); it executes only the H5-O model. H3-Lite, H4, H1 image assets and libh1cli.so are NOT bundled.
- Free chat quality is limited by a 4.94M model trained on a small identity/dialogue/chat/IR mix; answers can be repetitive, off-topic or wrong. No LLM fallback, no network, no tool use.
- H5-O v2 host-side H3-harness scores (RAG on): dialogue 54.46%, identity 83.58%, IR valid JSON 94.41% / intent 82.68% / exact 11.17%; these are below H3-Lite rerun on dialogue (65.18%) and identity (86.19%). See H5/o/H5_O_RESULTS.md and H5/o/eval/final/.
- Decode: greedy, repetition-penalty 1.0, no-repeat-ngram 0 (matches H5-O eval / H3 harness). H5-O notes that -repetition-penalty 1.15 can break loops but it is not enabled or evaluated in this APK. Chat is single-turn (no multi-turn history; H5-S is not integrated).
- Tested on Android 14 / API 34 x86_64 emulator (tesseract_api34, offline) only; real devices, arm64-v8a runtime and API 26-33 are UNRUN. Non-greedy sampling parity is UNRUN (greedy only).

## Checks

- PASS `package is org.hydrogen.h5` 
- PASS `label is Hydrogen H5 Chat` 
- PASS `minSdk 26 / targetSdk 34` 
- PASS `ZERO permissions (no uses-permission)` 
- PASS `APK contains libh2cli.so x86_64 + arm64` 
- PASS `APK contains H5-O model only (no H3-Lite/H1/tinyllm assets)` 
- PASS `APK entry assets/models/h5_o.h2m sha == H5/o/h5_o.h2m` 
- PASS `model is NOT H3-Lite (sha differs)` 
- PASS `APK entry index sha == inputs index == H3 RAG index (fe6ab3c1...)` 
- PASS `host preflight selfcheck ok` 
- PASS `emulator selfcheck ok` 
- PASS `emulator on-device libh2cli sha == APK lib sha` 
- PASS `offline: airplane_mode_on=1` 
- PASS `offline: ping unreachable` 
- PASS `device dump shows no requested/used permissions` 
- PASS `case identity_rag: emulator ok + host parity (text/tokens/hits)` 
- PASS `case identity_norag: emulator ok + host parity (text/tokens/hits)` 
- PASS `case chat_greeting: emulator ok + host parity (text/tokens/hits)` 
- PASS `case chat_emotion: emulator ok + host parity (text/tokens/hits)` 
- PASS `case chat_advice: emulator ok + host parity (text/tokens/hits)` 
- PASS `case chat_capability: emulator ok + host parity (text/tokens/hits)` 
- PASS `case chat_smalltalk: emulator ok + host parity (text/tokens/hits)` 
- PASS `case chat_advice_norag: emulator ok + host parity (text/tokens/hits)` 
- PASS `case chat_en: emulator ok + host parity (text/tokens/hits)` 
- PASS `case ir_rag: emulator ok + host parity (text/tokens/hits)` 
- PASS `UI ui_typed: EditText accepted free text + tap 发送 + parity with host` 
- PASS `UI ui_prefill: EditText accepted free text + tap 发送 + parity with host` 
- PASS `UI selfcheck button works` 
- PASS `screenshots captured (home, typed, prefill, selfcheck)` 
