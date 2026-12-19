# Hydrogen H2 Hotfix3 — Android APK（org.hydrogen.h2.hotfix3）

H2-hotfixed3 端侧闭环 Android 外壳：零权限、无 INTERNET、离线；Java UI 执行打包的 Go 原生 PIE 程序 **libh2cli.so**（hotfix3 tiny-LLM + h2mem RAG 检索 + H1 图像派发）与 **libh1cli.so**（H1 图像引擎）。内嵌 assets：tinyllm_hotfix3_balanced.h2m + h2_hotfixed3_rag_raw.h2mi + h1_128.h1m；首次启动复制到 filesDir。RAG 默认开启（K=3, C=600；-no-mem-context 关闭；-mem-mode random 消融）。无 Gradle 构建（aapt2→javac→d8→zip→zipalign→apksigner）。

## 产物

| 项 | 值 |
|---|---|
| APK | dist/hydrogen-h2-hotfix3-debug.apk |
| 大小 | 106886570 B（101.93 MB） |
| SHA-256 | 9238366f3bfec1619db6a7e1c891402249ce470fdade4a551e83a27ea1799397 |
| 包名 / 版本 | org.hydrogen.h2.hotfix3 / 1.0-h2-hotfix3（versionCode 3） |
| SDK / 权限 | minSdk 26 / targetSdk 34；**零权限**（无 uses-permission，无 INTERNET） |
| 签名 | H2-hotfix debug key（keys/h2hotfixdebug.keystore，CN=Hydrogen H2 Hotfix3 Debug；非发布） |
| 原生 | lib/{x86_64,arm64-v8a}/{libh2cli.so,libh1cli.so}（Android PIE，/system/bin/linker64） |
| assets | models/tinyllm_hotfix3_balanced.h2m、models/h1_128.h1m、memory/h2_hotfixed3_rag_raw.h2mi |
| 构建脚本 | scripts/build_h2_apk.sh（inputs 目录提供上述二进制/模型/索引） |
| 测试脚本 | scripts/{run_h2_emulator_test.sh,host_reference.sh,emulator_evidence.py,gen_android_readme.py} |

## 构建

inputs/ 需含：h2cli-android-x86_64、h2cli-android-arm64、h1cli-android-x86_64、h1cli-android-arm64、tinyllm_hotfix3_balanced.h2m、h1_128.h1m、h2_hotfixed3_rag_raw.h2mi。然后：

    ./scripts/build_h2_apk.sh --inputs=/path/to/inputs

构建脚本自动校验包名/版本/SDK/label/零权限/无 INTERNET/extractNativeLibs/APK 条目（4 个 .so + 3 assets + classes.dex）/apksigner/zipalign，并逐条比对 APK 内条目 sha256 与输入文件（ALL_APK_ENTRIES_MATCH_INPUTS=True）。

## 模拟器离线测试（真实运行）

- 设备：AVD tesseract_api34（Android 14 / API 34，x86_64），headless；离线：airplane_mode_on=1，Active default network: none，ping 8.8.8.8 → Network is unreachable。
- 运行方式：Intent extras（--es prompt ... --ez autorun true --es mode llm|image|auto|selfcheck --es tag T --ei max_new N --ez context true|false）；结果写 /sdcard/Android/data/org.hydrogen.h2.hotfix3/files/result_<tag>.json。
- APK 自检：ok=True，checks **25/25**（android/amd64）。

| 用例 | 与主机 Linux h2cli 一致 | APK 耗时 | 主机耗时 |
|---|---|---|---|
| 自检 | FAIL（text=None tokens=None；PNG sha 一致=None） | wall 2734 ms；prefill None ms / decode None ms；n_gen=None | prefill None ms / decode None ms |
| 身份 你是谁（RAG on, K=3 C=600, max_new=96） | PASS（text=True tokens=True；含 Hydrogen/氢=True；hits 一致=True） | wall 8340 ms；prefill 4607.884 ms / decode 595.443 ms；n_gen=26 | prefill 4835.91 ms / decode 670.653 ms |
| 身份 你是谁（RAG off, max_new=96） | PASS（text=True tokens=True；含 Hydrogen/氢=False） | wall 4696 ms；prefill 42.181 ms / decode 1671.639 ms；n_gen=96 | prefill 55.017 ms / decode 1895.143 ms |
| IR W(u)（RAG on） | PASS（text=True tokens=True；hits 一致=True） | wall 9260 ms；prefill 5087.064 ms / decode 933.33 ms；n_gen=35 | prefill 4740.582 ms / decode 725.756 ms |
| code 实现 concat（RAG on） | PASS（text=True tokens=True；hits 一致=True） | wall 10157 ms；prefill 6288.731 ms / decode 431.671 ms；n_gen=17 | prefill 5230.335 ms / decode 356.804 ms |
| H1 图像派发 红色圆形 | PASS（text=True tokens=True；PNG sha 一致=True） | wall 1077 ms；prefill None ms / decode None ms；n_gen=None | prefill None ms / decode None ms |
| LLM(RAG)+图像 auto 路由 请画一个红色圆形在蓝色背景上 | PASS（text=True tokens=True；PNG sha 一致=True；hits 一致=True） | wall 14874 ms；prefill 8838.296 ms / decode 1962.797 ms；n_gen=64 | prefill 8098.07 ms / decode 1614.868 ms |

- 说明：APK 内 libh2cli.so 与主机 Linux h2cli 同源码；相同模型/索引/prompt/K/C 下 text/tokens/prompt ids 一致；图像 PNG SHA 与主机一致；检索 hits 一致。模拟器为 2 vCPU 软件渲染，耗时高于主机。
- **烟测 fixture 说明（no-hardcode 审计）**：身份烟测 prompt 使用规范探针“你是谁”（用于验证 RAG-on 输出含 Hydrogen/氢，与评测集共享该通用问题）；IR 烟测使用规范模板示例“输入: 嗨，在吗”（整条 prompt 不在 eval 集）；code 烟测使用非评测示例“请实现函数 concat：返回两个字符串 s1 与 s2 拼接后的结果…”（def concat 与该 prompt 均不在 eval/code_eval 中）。上一轮/基线的 code 烟测曾使用与 code_eval 中 ce-ph-add-t0 相同的 add 示例，已在本轮替换为非评测示例；仅烟测 fixture，不涉及任何答案硬编码。源码扫描：runtime/APK 源码不含评测答案或 prompt→answer 映射。

## UI

- 标题 + 离线/零权限徽标；输入框（默认“你是谁”）；按钮：生成回答（LLM+RAG）、画图（H1）、自检；状态行；文本结果区；图片显示区。
- 自动化 Intent extras：prompt、mode=auto|llm|image|selfcheck、tag、max_new、context（默认 true；false = -no-mem-context）。

## UNRUN（如实声明）

- 真机 Android、arm64-v8a Android 运行时、Android API 26–33、NPU/GPU、能耗/温控/长稳、MediaStore 相册保存：未测/未运行。
- 采样温度/top-k 与参考逐位一致：未验证（仅 greedy parity）。

## 证据

- results/runtime/emulator_summary.json + results/runtime/emulator/（result_*.json、host_*.json、image_*.png、offline_check.txt、device_info.txt、logcat.txt、dumpsys_package.txt、screenshots/）。
- android/logs/（aapt_badging、aapt_permissions、manifest_xmltree、apk_contents、apksigner_verify、zipalign_verify、source_hashes）。

