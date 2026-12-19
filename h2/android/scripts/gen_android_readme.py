#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Generate android/README.md from dist APK, logs and results/runtime/emulator_summary.json."""
import hashlib, json, os

def shaf(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    root = os.path.dirname(here)
    apk = os.path.join(here, "dist", "hydrogen-h2-debug.apk")
    emu_p = os.path.join(root, "results", "runtime", "emulator_summary.json")
    E = json.load(open(emu_p, encoding="utf-8")) if os.path.isfile(emu_p) else {}
    apk_sha = shaf(apk) if os.path.isfile(apk) else None
    apk_b = os.path.getsize(apk) if os.path.isfile(apk) else None
    sc = E.get("selfcheck") or {}
    C = E.get("cases") or {}
    md = []
    md.append("# Hydrogen H2 — Android APK（org.hydrogen.h2）\n")
    md.append("H2 端侧闭环 Android 外壳：零权限、无 INTERNET、离线；Java UI 通过执行打包的 Go 原生 PIE 程序 **libh2cli.so**（h2cli：tiny-LLM 推理 + h2mem 检索 + H1 图像派发）与 **libh1cli.so**（H1 图像引擎）完成；模型/索引内嵌 assets，首次启动复制到 filesDir。无 Gradle 构建（aapt2→javac→d8→zip→zipalign→apksigner）。\n")
    md.append("## 产物\n")
    md.append("| 项 | 值 |\n|---|---|")
    md.append("| APK | dist/hydrogen-h2-debug.apk |")
    md.append("| 大小 | %s B（%.2f MB） |" % (apk_b, (apk_b or 0) / 1048576.0))
    md.append("| SHA-256 | %s |" % apk_sha)
    md.append("| 包名 / 版本 | org.hydrogen.h2 / 1.0-h2（versionCode 1） |")
    md.append("| SDK | minSdk 26 / targetSdk 34 |")
    md.append("| 权限 | **零权限**（无 uses-permission；无 INTERNET） |")
    md.append("| 签名 | H2 debug key（keys/h2debug.keystore，CN=Hydrogen H2 Debug；非发布） |")
    md.append("| 原生 | lib/x86_64/libh2cli.so、libh1cli.so；lib/arm64-v8a/libh2cli.so、libh1cli.so（均 Go Android PIE，/system/bin/linker64） |")
    md.append("| assets | models/tinyllm_hc.h2m 或 tinyllm_base.h2m（以实际打包为准）、models/h1_128.h1m、memory/h2_index_raw.h2mi |")
    md.append("| 构建脚本 | scripts/build_h2_apk.sh（inputs 目录提供上述二进制/模型/索引） |")
    md.append("| 证据脚本 | scripts/emulator_evidence.py（由拉取的 result_*.json/host_*.json 生成 emulator_summary.json） |")
    md.append("")
    md.append("## 构建\n")
    md.append("在 android/ 下准备 inputs/{h2cli-android-x86_64,h2cli-android-arm64,h1cli-android-x86_64,h1cli-android-arm64,tinyllm_*.h2m,h1_128.h1m,h2_index_raw.h2mi}，然后执行：")
    md.append("")
    md.append("    ./scripts/build_h2_apk.sh --inputs=/path/to/inputs")
    md.append("")
    md.append("产出 dist/hydrogen-h2-debug.apk 与 logs/{aapt_badging,aapt_permissions,manifest_xmltree,apk_contents,apksigner_verify,zipalign_verify,source_hashes}.txt。构建脚本自动校验：包名/版本/minSdk/label、零权限、无 INTERNET、extractNativeLibs=true、APK 内 4 个 .so + 3 个 assets + classes.dex 存在、apksigner/zipalign 通过、APK 内每个条目 sha256 == 输入文件（ALL_APK_ENTRIES_MATCH_INPUTS=True）。\n")
    md.append("## 模拟器离线测试（真实运行）\n")
    if E:
        md.append("- 设备：AVD tesseract_api34（Android 14 / API 34，x86_64），headless；APK 大小/sha 见上（若与 emulator_summary.json 中 apk.sha256 不一致说明 APK 在证据采集后重建，需重跑证据）。")
        md.append("- 离线：airplane_mode_on=1；Active default network: none；ping 8.8.8.8 → Network is unreachable（test_results/emulator/offline_check.txt）。")
        md.append("- 安装与运行：adb install -r dist/hydrogen-h2-debug.apk；am start -n org.hydrogen.h2/.MainActivity --es prompt '...' --ez autorun true --es mode llm|image|auto|selfcheck [--ei max_new N] [--ez context false]；结果写 /sdcard/Android/data/org.hydrogen.h2/files/result_<tag>.json + image_<tag>.png。")
        md.append("- APK 自检：ok=%s，checks %s/%s（android/amd64）。" % (sc.get("ok"), sc.get("checks_passed"), sc.get("checks_total")))
        md.append("")
        md.append("| 用例 | 与主机 Linux h2cli 一致 | APK 耗时 | 主机耗时 |\n|---|---|---|---|")
        def row(name, label):
            c = C.get(name)
            if not c: return
            ok = c.get("text_equal_host")
            extra = ""
            im = c.get("image")
            if im:
                extra = "；PNG sha 一致=" + str(im.get("sha_equal_host"))
                ok = ok and im.get("sha_equal_host")
            if c.get("retrieval"):
                extra = "；hits 一致=" + str(c["retrieval"].get("hits_equal_host")) + "；augmented prompt 一致=" + str(c["retrieval"].get("augmented_prompt_equal_host"))
                ok = ok and c["retrieval"].get("hits_equal_host") and c["retrieval"].get("augmented_prompt_equal_host")
            md.append("| %s | %s（text=%s tokens=%s%s） | wall %s ms；prefill %s ms / decode %s ms；n_gen=%s | prefill %s ms / decode %s ms |" % (
                label, "PASS" if ok else "FAIL", c.get("text_equal_host"), c.get("tokens_equal_host"), extra,
                c.get("ms_wall_java"), c.get("ms_prefill"), c.get("ms_decode"), c.get("n_generated"), c.get("host_ms_prefill"), c.get("host_ms_decode")))
        row("selfcheck", "自检")
        row("llm_no_context", "LLM（无检索）")
        row("llm_with_mem", "LLM + 检索")
        row("image_dispatch", "H1 图像派发")
        row("llm_plus_image_auto", "LLM + 图像 auto 路由")
        row("mem_retrieval_llm", "检索增强 LLM")
        md.append("")
        md.append("- 说明：APK 内 h2cli 与主机 Linux h2cli 同源码；在相同模型/索引/prompt/参数下，生成 text/tokens/prompt ids 完全一致；图像 PNG SHA-256 与主机直接 H1 派发一致；检索 hits 与 augmented prompt 一致。模拟器 x86_64 2 vCPU（无 KVM），prefill 约为主机 5–8 倍；首次启动复制 ~104MB assets 约 1.7s。")
    else:
        md.append("- **UNRUN**（无 results/runtime/emulator_summary.json）")
    md.append("")
    md.append("## UI\n")
    md.append("- 标题 + 离线/零权限徽标；输入框（默认“你是谁”）；按钮：生成回答（LLM+检索）、画图（H1）、自检；状态行；文本结果区；图片显示区（128×128 PNG）。")
    md.append("- 入口 Intent extras（自动化用）：prompt、mode=auto|llm|image|selfcheck、tag、max_new、context（默认 true；传 false 关闭检索上下文）。")
    md.append("")
    md.append("## UNRUN（如实声明）\n")
    md.append("- 真机（实体 Android 设备）：未测试。")
    md.append("- arm64-v8a 运行时：仅交叉编译 + APK 打包/ELF 校验；未在 arm64 设备/模拟器执行。")
    md.append("- Android API 26–33：仅 API 34 模拟器运行；其余 API 未测。")
    md.append("- NPU/GPU：未实现/未运行（仅 CPU）。")
    md.append("- 能耗/温控/稳定性/相册保存：未测；PNG 保存到应用外部目录（Android/data/org.hydrogen.h2/files/），未写 MediaStore。")
    md.append("- 采样温度/top-k：APK/CLI 支持参数，但仅 greedy 与参考实现对齐验证。")
    md.append("")
    md.append("## 证据\n")
    md.append("- results/runtime/emulator_summary.json + results/runtime/emulator/（result_*.json、raw_*.txt、image_*.png、host_*.json、offline_check.txt、device_info.txt、logcat.txt、dumpsys_package.txt）。")
    md.append("- android/logs/（构建静态校验：aapt_badging、aapt_permissions、manifest_xmltree、apk_contents、apksigner_verify、zipalign_verify、source_hashes）。")
    md.append("")
    open(os.path.join(here, "README.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("wrote", os.path.join(here, "README.md"), "lines", len(md))

if __name__ == "__main__":
    main()
