# Hydrogen H2 — Android APK（org.hydrogen.h2）

H2 端侧闭环 Android 外壳：零权限、无 INTERNET、离线；Java UI 通过执行打包的 Go 原生 PIE 程序 **libh2cli.so**（h2cli：tiny-LLM 推理 + h2mem 检索 + H1 图像派发）与 **libh1cli.so**（H1 图像引擎）完成；模型/索引内嵌 assets，首次启动复制到 filesDir。无 Gradle 构建（aapt2→javac→d8→zip→zipalign→apksigner）。

## 产物

| 项 | 值 |
|---|---|
| APK | dist/hydrogen-h2-debug.apk |
| 大小 | 106272148 B（101.35 MB） |
| SHA-256 | e9638943821409018c96de3be074523dfb8018e5978af22f5fdada34886d356f |
| 包名 / 版本 | org.hydrogen.h2 / 1.0-h2（versionCode 1） |
| SDK | minSdk 26 / targetSdk 34 |
| 权限 | **零权限**（无 uses-permission；无 INTERNET） |
| 签名 | H2 debug key（keys/h2debug.keystore，CN=Hydrogen H2 Debug；非发布） |
| 原生 | lib/x86_64/libh2cli.so、libh1cli.so；lib/arm64-v8a/libh2cli.so、libh1cli.so（均 Go Android PIE，/system/bin/linker64） |
| assets | models/tinyllm_hc.h2m（fae2793c…，final T=4 content routing）、models/h1_128.h1m、memory/h2_index_raw.h2mi |
| 构建脚本 | scripts/build_h2_apk.sh（inputs 目录提供上述二进制/模型/索引） |
| 证据脚本 | scripts/emulator_evidence.py（由拉取的 result_*.json/host_*.json 生成 emulator_summary.json） |

## 构建

在 android/ 下准备 inputs/{h2cli-android-x86_64,h2cli-android-arm64,h1cli-android-x86_64,h1cli-android-arm64,tinyllm_*.h2m,h1_128.h1m,h2_index_raw.h2mi}，然后执行：

    ./scripts/build_h2_apk.sh --inputs=/path/to/inputs

产出 dist/hydrogen-h2-debug.apk 与 logs/{aapt_badging,aapt_permissions,manifest_xmltree,apk_contents,apksigner_verify,zipalign_verify,source_hashes}.txt。构建脚本自动校验：包名/版本/minSdk/label、零权限、无 INTERNET、extractNativeLibs=true、APK 内 4 个 .so + 3 个 assets + classes.dex 存在、apksigner/zipalign 通过、APK 内每个条目 sha256 == 输入文件（ALL_APK_ENTRIES_MATCH_INPUTS=True）。

## 模拟器离线测试（真实运行）

- 设备：AVD tesseract_api34（Android 14 / API 34，x86_64），headless；APK 大小/sha 见上（若与 emulator_summary.json 中 apk.sha256 不一致说明 APK 在证据采集后重建，需重跑证据）。
- 离线：airplane_mode_on=1；Active default network: none；ping 8.8.8.8 → Network is unreachable（test_results/emulator/offline_check.txt）。
- 安装与运行：adb install -r dist/hydrogen-h2-debug.apk；am start -n org.hydrogen.h2/.MainActivity --es prompt '...' --ez autorun true --es mode llm|image|auto|selfcheck [--ei max_new N] [--ez context false]；结果写 /sdcard/Android/data/org.hydrogen.h2/files/result_<tag>.json + image_<tag>.png。
- APK 自检：ok=True，checks 25/25（android/amd64）。

| 用例 | 与主机 Linux h2cli 一致 | APK 耗时 | 主机耗时 |
|---|---|---|---|
| 自检 | FAIL（text=None tokens=None；PNG sha 一致=None） | wall 2213 ms；prefill None ms / decode None ms；n_gen=None | prefill None ms / decode None ms |
| LLM（无检索） | PASS（text=True tokens=True） | wall 2023 ms；prefill 68.356 ms / decode 207.015 ms；n_gen=6 | prefill 39.422 ms / decode 117.007 ms |
| LLM + 检索 | PASS（text=True tokens=True；hits 一致=True；augmented prompt 一致=True） | wall 6224 ms；prefill 3247.763 ms / decode 693.481 ms；n_gen=32 | prefill 5419.647 ms / decode 724.11 ms |
| H1 图像派发 | PASS（text=True tokens=True；PNG sha 一致=True） | wall 407 ms；prefill None ms / decode None ms；n_gen=None | prefill None ms / decode None ms |
| LLM + 图像 auto 路由 | PASS（text=True tokens=True；hits 一致=True；augmented prompt 一致=True） | wall 6920 ms；prefill 3503.249 ms / decode 478.035 ms；n_gen=28 | prefill 6304.424 ms / decode 716.295 ms |
| 检索增强 LLM | PASS（text=True tokens=True；hits 一致=True；augmented prompt 一致=True） | wall 6118 ms；prefill 3660.162 ms / decode 200.601 ms；n_gen=16 | prefill 5678.123 ms / decode 350.135 ms |

- 说明：APK 内 h2cli 与主机 Linux h2cli 同源码；在相同模型/索引/prompt/参数下，生成 text/tokens/prompt ids 完全一致；图像 PNG SHA-256 与主机直接 H1 派发一致；检索 hits 与 augmented prompt 一致。模拟器 x86_64 2 vCPU（无 KVM），prefill 约为主机 5–8 倍；首次启动复制 ~104MB assets 约 1.7s。

## UI

- 标题 + 离线/零权限徽标；输入框（默认“你是谁”）；按钮：生成回答（LLM+检索）、画图（H1）、自检；状态行；文本结果区；图片显示区（128×128 PNG）。
- 入口 Intent extras（自动化用）：prompt、mode=auto|llm|image|selfcheck、tag、max_new、context（默认 true；传 false 关闭检索上下文）。

## UNRUN（如实声明）

- 真机（实体 Android 设备）：未测试。
- arm64-v8a 运行时：仅交叉编译 + APK 打包/ELF 校验；未在 arm64 设备/模拟器执行。
- Android API 26–33：仅 API 34 模拟器运行；其余 API 未测。
- NPU/GPU：未实现/未运行（仅 CPU）。
- 能耗/温控/稳定性/相册保存：未测；PNG 保存到应用外部目录（Android/data/org.hydrogen.h2/files/），未写 MediaStore。
- 采样温度/top-k：APK/CLI 支持参数，但仅 greedy 与参考实现对齐验证。

## 证据

- results/runtime/emulator_summary.json + results/runtime/emulator/（result_*.json、raw_*.txt、image_*.png、host_*.json、offline_check.txt、device_info.txt、logcat.txt、dumpsys_package.txt）。
- android/logs/（构建静态校验：aapt_badging、aapt_permissions、manifest_xmltree、apk_contents、apksigner_verify、zipalign_verify、source_hashes）。

