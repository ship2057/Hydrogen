# Hydrogen H5 Chat — Android APK (Preview)

包名 `org.hydrogen.h5` · 应用名 **Hydrogen H5 Chat** · 版本 `0.3-preview-h5o`（versionCode 1）
minSdk 26 / targetSdk 34 · **零权限（无 uses-permission，无 INTERNET）** · 离线 · CPU（2 线程）

> **Preview 预览版，如实标注**：
> - **H5-O**：全新 4.94M 语言头，**从零训练**（`init_from=""`，新权重，新数据；无 H3/H4 权重进入模型路径）。为复用端侧运行时，架构类别与 H3-Lite 相同（3 层 / 320d / 4 heads / ffn 832 / byte-BPE vocab 4096 / max_seq 1024 / tied embeddings），**不是 H3-Lite 模型**（sha256 不同）。
> - **H5-M baseline = H3 RAG/BM25 index (not new H5-M)**：检索使用 H3 的 `h2_hotfixed3_rag_raw.h2mi`（sha256 `fe6ab3c1…`）作为 H5-M 基线；新 H5-M（主机端 BM25+AST，自研二进制格式）无法被 h2mem/h2cli 加载，**不在本 APK**。
> - **H5-R / H5-S 仅主机端**：路由器 H5-R 与状态核 H5-S 未接入本 APK，也未参与本 APK 的生成路径。
> - 运行时 `libh2cli.so` 是 **H3 端侧 Go 运行时（未修改）**（selfcheck `app=h2cli`），只执行 H5-O 模型；APK 内**没有** H3-Lite / H4 权重、没有 H1 图像模型 / `libh1cli.so`。
> - 自由聊天能力受 4.94M 小模型 + 小规模 identity/dialogue/chat/IR 混合数据限制，可能答非所问、重复或出错；无 LLM 回退、不联网、不调用工具。

## 目录

| 路径 | 说明 |
|---|---|
| `app/AndroidManifest.xml` | 包名/版本/零权限声明（无 uses-permission，无 INTERNET） |
| `app/src/org/hydrogen/h5/MainActivity.java` | 聊天 UI：消息气泡、自由文本输入框、发送/自检/清空、RAG 开关、autorun 证据模式 |
| `app/jniLibs/{x86_64,arm64-v8a}/libh2cli.so` | H3 端侧 Go PIE 运行时（未修改；来自 h3 `infer/bin/h2cli-android-*`），从 nativeLibraryDir 执行 |
| `app/assets/models/h5_o.h2m` | H5-O 模型（构建时从 `../o/h5_o.h2m` 拷入） |
| `app/assets/memory/h5m_baseline_h3_rag.h2mi` | H5-M baseline = H3 RAG/BM25 索引（构建时从 `inputs/` 拷入，sha256 与 H3 索引一致） |
| `inputs/h5m_baseline_h3_rag.h2mi` | 基线索引输入（= H3 `memory/index/h2_hotfixed3_rag_raw.h2mi`） |
| `scripts/build_h5_apk.sh` | 无 Gradle 构建：aapt2 → javac → d8 → zip → zipalign → apksigner，含模型/权限/条目/哈希硬校验 |
| `scripts/run_h5_emulator_test.py` | 模拟器离线测试：干净安装、离线检查、autorun 用例、**真实输入+点按发送**、自检按钮、截图、host parity |
| `scripts/host_reference.py` | 主机 Linux h2cli 参考输出（同源码二进制 + 同模型/索引/参数） |
| `scripts/h5_cases.json` | 测试用例（RAG on/off、中文自由聊天、身份、能力边界、英文、IR） |
| `scripts/h5_emulator_evidence.py` | 聚合 `test_results/emulator_summary.json` + `EMULATOR_EVIDENCE.md` |
| `test_results/` | 模拟器/host/截图/日志/汇总证据（见 `test_results/EMULATOR_EVIDENCE.md`） |
| `../apk/` | 交付 APK + `SHA256SUMS` + 证据副本 |

## 构建

前置：`../o/h5_o.h2m`（H5-O 模型）与 `inputs/h5m_baseline_h3_rag.h2mi` 存在；`/home/ship-2057/android-toolchain`（JDK17 + build-tools 34.0.0 + platform android-34）。

```bash
cd /home/ship-2057/dsh-space/tai/H5/android
./scripts/build_h5_apk.sh            # 默认读取 ../o/h5_o.h2m；输出到 ../apk/hydrogen-h5-chat-preview.apk
```

构建脚本会：
- 拒绝打包 H3-Lite 模型（sha256 `d6ac18cf…`）或 H3/H4 风格文件名；要求模型为 `H2M1` 魔数；
- 先跑主机 `h2cli -selfcheck -llm-model <h5_o> -mem-index <baseline>` 预检（host preflight）；
- 只把 `h5_o.h2m` 与 `h5m_baseline_h3_rag.h2mi` 放入 assets（无 tinyllm/h3_lite/hotfix/h1_128/libh1cli）；
- 校验包名/版本/SDK/label/零权限/无 INTERNET/extractNativeLibs/条目/apksigner/zipalign/APK 条目 sha 与输入一致。

## 模拟器测试（离线、真实运行）

```bash
cd /home/ship-2057/dsh-space/tai/H5/android
python3 scripts/run_h5_emulator_test.py     # 默认 APK=../apk/hydrogen-h5-chat-preview.apk；需要 tesseract_api34 已启动
```

- 设备：AVD `tesseract_api34`（Android 14 / API 34，x86_64，headless）；离线：airplane_mode_on=1、无默认网络、ping 8.8.8.8 → Network is unreachable。
- **自由文本证据**（真实 UI 路径，不是仅在 intent 里）：
  1. `adb shell input text "Hello%sH5"` 真实键入输入框 → 点按「发送」→ 截图 `h5_ui_typed_en.png`；
  2. `am start --es prefill "最近压力好大，想找人聊聊"` 只填充输入框 → 点按「发送」→ 截图 `h5_ui_prefill_zh.png`（adb `input text` 不支持中文输入，故用 prefill 填框 + 真实按钮触发）；
  3. 点按「自检」→ 截图 `h5_ui_selfcheck.png`。
- autorun 用例：Intent extras `--es prompt ... --ez autorun true --es mode chat|selfcheck --es tag T --ei max_new N --ez context true|false`；结果写 `/sdcard/Android/data/org.hydrogen.h5/files/result_<tag>.json`。
- 每个用例与主机 Linux `h2cli`（同源码、同模型/索引/K=3/C=600/greedy）比对 `text`、`tokens`、`prompt_token_ids`、检索 `hits`。

## 最终结果（H5-O v2，2026-12-20）

| 项 | 值 |
|---|---|
| APK | `../apk/hydrogen-h5-chat-preview.apk` |
| APK 大小 | 28,128,404 B（26.83 MB） |
| APK SHA-256 | `9aaaef8c37aec90a8531baafdd5cb44a1350d846edcd9e1196ba72a374766983` |
| 包名 / 版本 / label | `org.hydrogen.h5` / `0.3-preview-h5o`（versionCode 1） / `Hydrogen H5 Chat` |
| 权限 | **零权限**（aapt dump permissions 仅 `package: org.hydrogen.h5`；无 uses-permission、无 INTERNET） |
| 内嵌 H5-O | `h5_o.h2m` = H5-O **v2**，sha256 `879299980c847f61005335daecdb3e017266c1c78004e12c7ea7fd9fde3516c0`，19,799,190 B，4,937,920 params，model_name `h5_o_v2`（≠ H3-Lite `d6ac18cf…`） |
| 内嵌索引 | `h5m_baseline_h3_rag.h2mi` = H3 RAG/BM25 索引 sha256 `fe6ab3c113624f0deaa2d8d73001450a378f85ada2cc0bbacc9df5ec6e399418`（**H5-M baseline = H3 RAG/BM25 index (not new H5-M)**） |
| 运行时 | H3 `libh2cli.so` x86_64（sha `a000523f…`，与设备 native 目录 sha 一致）+ arm64-v8a（sha `f0a7a4e1…`），未修改 |
| 模拟器测试 | **29/29 checks PASSED**（`test_results/EMULATOR_EVIDENCE.md`） |
| 离线 | airplane_mode_on=1，Active default network: none，ping 8.8.8.8 → Network is unreachable |
| 设备 | AVD `tesseract_api34`（Android 14 / API 34，x86_64，headless） |

- 自检：主机 `h2cli -selfcheck` 20/20；模拟器 UI「自检」20/20（platform=android/amd64，app=h2cli）。
- 自由聊天用例 10 个（RAG on/off、中文问候/情绪/建议/能力边界/冷笑话、英文、IR）：全部 ok，且与主机 Linux `h2cli`（同模型/索引/K=3/C=600/greedy）逐位一致：`text`、`tokens`、`prompt_token_ids`、检索 `hits` 全相等。
- 真实 UI 自由文本：`adb shell input text "Hello%sH5"` → 点按「发送」（EditText 值 `Hello H5`，截图 `h5_ui_typed_en.png`）；`--es prefill "最近压力好大，想找人聊聊"` → 点按「发送」（截图 `h5_ui_prefill_zh.png`）；两者均与 host 逐位一致。
- 每次生成在模拟器上约 1.2–1.6 s（native `ms_total`），Java wall 约 1.9–4.1 s（含进程启动与资源复制）。

### H5-O v2 质量（主机端 H3 harness，RAG on K=3/C=600，greedy；`../o/eval/final/main.csv`）

| 指标 | H5-O v2 | H5-O v1 | H3-Lite rerun |
|---|---|---|---|
| dialogue (112) | 54.46% | 50.89% | 65.18% |
| identity (268) | 83.58% | 82.09% | 86.19% |
| IR valid JSON (179) | 94.41% | 96.65% | 92.74% |
| IR intent (179) | 82.68% | 85.47% | 78.77% |
| IR exact (179) | 11.17% | 10.61% | 36.31% |

RAG-off 很弱（dialogue 30.36%、identity 3.73%、IR valid 6.70%），因此 APK 默认 RAG on；界面保留开关以便对比。v2 比 v1 更适合作自由聊天（dialogue/identity/误拒答改善；IR 略降但仍高于 H3-Lite rerun 的 valid/intent）；v2 为 H5-O 最终版，v1 保留为 `../o/h5_o_v1.h2m`。

## 证据与结果

见 `test_results/EMULATOR_EVIDENCE.md`（汇总）与 `test_results/emulator_summary.json`（机器可读）；截图在 `test_results/screenshots/`；APK 副本与证据副本在 `../apk/`。

## 实测自由聊天样例（RAG on，greedy，max_new 160）

| 输入 | H5-O v2 输出 |
|---|---|
| 你好呀，今天过得怎么样？ | 你好呀！我是 Hydrogen（氢），一个跑在你设备上的小模型，离线运行在这儿听着呢。 |
| 你能联网搜索吗 | 不能联网、不依赖云端，无法访问文件，也不能访问你的文件。 |
| 给我讲个冷笑话吧 | 你好呀！我是 Hydrogen（氢），端侧离线小模型，随时说～ |
| 最近压力好大，想找人聊聊 | 太好了，这种感觉好了，如果能会很开心啦！有啥想聊的随时说。 |
| 我想开始跑步，有什么建议吗 | 刚好呀，每天固定时间，先从每天固定时间去喝点游房，身体会儿，跑完一周你觉得怎么样，慢慢来就行，别太着急，顺手感觉特别轻松啦～ |
| Hello H5（UI 键入） | I'm Hydrogen, a small offline on-device small model running offline on-device with memory enhancement. I am not Qwen or OpenAI. |

上表如实展示：问候/能力边界/自我认知尚可，情绪安慰与开放建议容易答非所问或重复（与 H5-O 评测 emotion 28.57%、smalltalk 53.57%、dialogue 54.46% 一致）。


## UNRUN / 限制（如实声明）

- 真机 Android、arm64-v8a Android 运行时、Android API 26–33：UNRUN（仅 x86_64 API 34 模拟器实测；arm64 库已打包但未运行）。
- 非 greedy 采样逐位 parity：UNRUN（仅 greedy argmax 验证）。
- H5-R、H5-S、新 H5-M（自研 BM25+AST 索引）：主机端，未接入 APK；H1 图像派发未包含在 H5-Chat。
- 长稳/能耗/温控、MediaStore、NPU/GPU：UNRUN。
- 自由聊天质量：受模型规模限制，见 `test_results/EMULATOR_EVIDENCE.md` 中实际输出与 `../o/` 的 H5-O 评测。
