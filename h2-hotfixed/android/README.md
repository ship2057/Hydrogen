# Hydrogen H2 Hotfix — Android APK（org.hydrogen.h2.hotfix）

H2-hotfixed 端侧闭环 Android 外壳：零权限、无 INTERNET、离线；Java UI 执行打包的 Go 原生 PIE 程序 **libh2cli.so**（hotfix tiny-LLM + h2mem RAG 检索 + H1 图像派发）与 **libh1cli.so**（H1 图像引擎）。内嵌 assets：tinyllm_hotfix_hc.h2m + h2_hotfix_rag_raw.h2mi + h1_128.h1m；首次启动复制到 filesDir。RAG 默认开启（K=3, C=600；-no-mem-context 关闭；-mem-mode random 消融）。无 Gradle 构建（aapt2→javac→d8→zip→zipalign→apksigner）。

## 产物

| 项 | 值 |
|---|---|
| APK | dist/hydrogen-h2-hotfixed-debug.apk |
| 大小 | 106063264 B（101.15 MB） |
| SHA-256 | 0d130c188e86291b5ce519d5ef7b5df2ac56f2d2ee2cb72649c8ce97d981bee6 |
| 包名 / 版本 | org.hydrogen.h2.hotfix / 1.0-h2-hotfix（versionCode 2） |
| SDK / 权限 | minSdk 26 / targetSdk 34；**零权限**（无 uses-permission，无 INTERNET） |
| 签名 | H2-hotfix debug key（keys/h2hotfixdebug.keystore，CN=Hydrogen H2 Hotfix Debug；非发布） |
| 原生 | lib/{x86_64,arm64-v8a}/{libh2cli.so,libh1cli.so}（Android PIE，/system/bin/linker64） |
| assets | models/tinyllm_hotfix_hc.h2m、models/h1_128.h1m、memory/h2_hotfix_rag_raw.h2mi |
| 构建脚本 | scripts/build_h2_apk.sh（inputs 目录提供上述二进制/模型/索引） |
| 测试脚本 | scripts/{run_h2_emulator_test.sh,host_reference.sh,emulator_evidence.py,gen_android_readme.py} |

## 构建

inputs/ 需含：h2cli-android-x86_64、h2cli-android-arm64、h1cli-android-x86_64、h1cli-android-arm64、tinyllm_hotfix_hc.h2m、h1_128.h1m、h2_hotfix_rag_raw.h2mi。然后：

    ./scripts/build_h2_apk.sh --inputs=/path/to/inputs

构建脚本自动校验包名/版本/SDK/label/零权限/无 INTERNET/extractNativeLibs/APK 条目（4 个 .so + 3 assets + classes.dex）/apksigner/zipalign，并逐条比对 APK 内条目 sha256 与输入文件（ALL_APK_ENTRIES_MATCH_INPUTS=True）。

## 模拟器离线测试（真实运行）

- 设备：AVD tesseract_api34（Android 14 / API 34，x86_64），headless；离线：airplane_mode_on=1，Active default network: none，ping 8.8.8.8 → Network is unreachable。
- 运行方式：Intent extras（--es prompt ... --ez autorun true --es mode llm|image|auto|selfcheck --es tag T --ei max_new N --ez context true|false）；结果写 /sdcard/Android/data/org.hydrogen.h2.hotfix/files/result_<tag>.json。
- APK 自检：ok=True，checks **25/25**（android/amd64）。

| 用例 | 与主机 Linux h2cli 一致 | APK 耗时 | 主机耗时 |
|---|---|---|---|
| 自检 | FAIL（text=None tokens=None；PNG sha 一致=None） | wall 1922 ms；prefill None ms / decode None ms；n_gen=None | prefill None ms / decode None ms |
| 身份 你是谁（RAG on, K=3 C=600） | PASS（text=True tokens=True；含 Hydrogen/氢=True；hits 一致=True） | wall 5018 ms；prefill 2453.294 ms / decode 832.626 ms；n_gen=64 | prefill 1979.49 ms / decode 761.973 ms |
| 身份 你是谁（RAG off） | PASS（text=True tokens=True；含 Hydrogen/氢=True） | wall 2718 ms；prefill 36.935 ms / decode 946.603 ms；n_gen=64 | prefill 19.892 ms / decode 635.037 ms |
| IR W(u)（RAG on） | PASS（text=True tokens=True；hits 一致=True） | wall 5625 ms；prefill 3364.221 ms / decode 544.803 ms；n_gen=39 | prefill 2895.739 ms / decode 545.862 ms |
| code 实现 add（RAG on） | PASS（text=True tokens=True；hits 一致=True） | wall 5636 ms；prefill 3589.748 ms / decode 248.935 ms；n_gen=18 | prefill 3170.154 ms / decode 239.723 ms |
| H1 图像派发 红色圆形 | PASS（text=True tokens=True；PNG sha 一致=True） | wall 509 ms；prefill None ms / decode None ms；n_gen=None | prefill None ms / decode None ms |
| LLM(RAG)+图像 auto 路由 请画一个红色圆形在蓝色背景上 | PASS（text=True tokens=True；PNG sha 一致=True；hits 一致=True） | wall 5434 ms；prefill 3246.056 ms / decode 206.628 ms；n_gen=14 | prefill 2750.695 ms / decode 161.705 ms |

- 说明：APK 内 libh2cli.so 与主机 Linux h2cli 同源码；相同模型/索引/prompt/K/C 下 text/tokens/prompt ids 一致；图像 PNG SHA 与主机一致；检索 hits 一致。模拟器为 2 vCPU 软件渲染，耗时高于主机。

## UI

- 标题 + 离线/零权限徽标；输入框（默认“你是谁”）；按钮：生成回答（LLM+RAG）、画图（H1）、自检；状态行；文本结果区；图片显示区。
- 自动化 Intent extras：prompt、mode=auto|llm|image|selfcheck、tag、max_new、context（默认 true；false = -no-mem-context）。

## UNRUN（如实声明）

- 真机 Android、arm64-v8a Android 运行时、Android API 26–33、NPU/GPU、能耗/温控/长稳、MediaStore 相册保存：未测/未运行。
- 采样温度/top-k 与参考逐位一致：未验证（仅 greedy parity）。

## 证据

- results/runtime/emulator_summary.json + results/runtime/emulator/（result_*.json、host_*.json、image_*.png、offline_check.txt、device_info.txt、logcat.txt、dumpsys_package.txt、screenshots/）。
- android/logs/（aapt_badging、aapt_permissions、manifest_xmltree、apk_contents、apksigner_verify、zipalign_verify、source_hashes）。

