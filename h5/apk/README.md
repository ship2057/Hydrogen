# Hydrogen H5 Chat — Preview APK 交付

| 项 | 值 |
|---|---|
| APK 文件 | `hydrogen-h5-chat-preview.apk` |
| 大小 | 28,128,404 B（26.83 MB） |
| SHA-256 | `9aaaef8c37aec90a8531baafdd5cb44a1350d846edcd9e1196ba72a374766983` |
| 包名 / versionName / versionCode | `org.hydrogen.h5` / `0.3-preview-h5o` / `1` |
| 应用名 | **Hydrogen H5 Chat** |
| minSdk / targetSdk | 26 / 34 |
| 签名 | H5 debug key（`android/keys/h5debug.keystore`，alias `h5debugkey`，CN=Hydrogen H5 Debug；debug 签名，非发布） |
| 权限 | **零权限**：无 `uses-permission`，无 `INTERNET`（aapt dump permissions 仅 `package: org.hydrogen.h5`） |
| 运行时 | `lib/{x86_64,arm64-v8a}/libh2cli.so`（H3 端侧 Go PIE 运行时，未修改；x86_64 sha `a000523f…`） |
| assets | `models/h5_o.h2m`（H5-O **v2**，sha `87929998…`，19,799,190 B，4,937,920 params）+ `memory/h5m_baseline_h3_rag.h2mi`（H3 RAG/BM25 索引，sha `fe6ab3c1…`） |
| 构建 | `android/scripts/build_h5_apk.sh`（aapt2 → javac → d8 → zip → zipalign → apksigner；BUILD_CHECKS_PASSED） |
| 模拟器测试 | **29/29 checks PASSED**（Android 14 / API 34，x86_64，AVD `tesseract_api34`，离线） |

## 如实标注（Preview）

- **H5-O**：全新 4.94M 语言头，从零训练（`init_from=""`，新权重，新数据；无 H3/H4 权重进入模型路径）。架构类别与 H3-Lite 相同（3L/320d/4h/ffn832/vocab4096/max_seq1024/byte-BPE tokenizer），**不是 H3-Lite**（sha 不同：`87929998…` vs `d6ac18cf…`）；APK 内没有 H3-Lite/H4/H1 模型或 `libh1cli.so`。
- **H5-M baseline = H3 RAG/BM25 index (not new H5-M)**：检索使用 H3 索引 `h2_hotfixed3_rag_raw.h2mi`（sha `fe6ab3c1…`）。新 H5-M（主机端 BM25+AST，自研格式）无法被 h2mem/h2cli 加载，不在 APK。
- **H5-R / H5-S 仅主机端**：未接入本 APK，也未参与本 APK 的生成路径。
- **运行时**：`libh2cli.so` 为未修改的 H3 端侧 Go 运行时（selfcheck `app=h2cli`），只执行 H5-O 模型。
- **质量**：H5-O v2 主机端 H3-harness（RAG on）：dialogue 54.46%、identity 83.58%、IR valid 94.41% / intent 82.68% / exact 11.17%；低于 H3-Lite rerun 的 dialogue 65.18%、identity 86.19%。RAG-off 很弱（dialogue 30.36%、identity 3.73%、IR valid 6.70%），APK 默认 RAG on。回复短、情绪/开放聊天易答非所问或重复（见 `EMULATOR_EVIDENCE.md` 实测输出）；无 LLM 回退、不联网、不调用工具、单轮（无多轮历史/H5-S 状态）。
- **UNRUN**：真机 Android、arm64-v8a Android 运行时（库已打包未运行）、API 26–33、非 greedy 采样 parity、能耗/温控/长稳、NPU/GPU。

## 测试证据

- `EMULATOR_EVIDENCE.md` — 29 项检查、离线检查、设备信息、10 个 autorun 用例、真实 UI 键入/预填+点按发送、自检、与主机逐位 parity、截图清单、限制。
- `emulator_summary.json` — 机器可读汇总（APK/模型/索引 sha、用例输出、parity、H5-O host 评测行、检查项）。
- `screenshots/` — `h5_ui_home.png`、`h5_ui_typed_en.png`、`h5_ui_prefill_zh.png`、`h5_ui_selfcheck.png`。
- `H5_O_RESULTS.md` — H5-O 评测与诚实结论（来自 `H5/o/`）。
- 完整原始证据：`../android/test_results/`（`pulled/`、`host/`、`emulator/`、`screenshots/`）；构建日志：`../android/logs/`；复现：`../android/README.md`。

## 自由聊天证据摘要

- UI 真实键入：`adb shell input text "Hello%sH5"` → 点按「发送」→ EditText 值 `Hello H5`；回复与主机 h2cli 逐位一致；截图 `screenshots/h5_ui_typed_en.png`。
- UI 中文自由文本：`am start --es prefill "最近压力好大，想找人聊聊"`（测试工具填框）→ 点按「发送」→ 与 host 逐位一致；截图 `screenshots/h5_ui_prefill_zh.png`。
- autorun 10 用例全部 ok 且与 host 逐位一致（text/tokens/prompt_token_ids/hits），见 `EMULATOR_EVIDENCE.md` 表格与 `emulator_summary.json`。
- 自检：主机 20/20；模拟器 UI 按钮 20/20（platform=android/amd64，app=h2cli）。

复现构建与测试见 `../android/README.md`。
