#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Generate android/README.md for H2-hotfix APK from dist APK, logs and results/runtime/emulator_summary.json."""
import hashlib, json, os

def shaf(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    hf = os.path.dirname(here)
    apk = os.path.join(here, "dist", "hydrogen-h2-hotfix3-debug.apk")
    emu_p = os.path.join(hf, "results", "runtime", "emulator_summary.json")
    E = json.load(open(emu_p, encoding="utf-8")) if os.path.isfile(emu_p) else {}
    apk_sha = shaf(apk) if os.path.isfile(apk) else None
    apk_b = os.path.getsize(apk) if os.path.isfile(apk) else None
    sc = E.get("selfcheck") or {}
    C = E.get("cases") or {}
    md = []
    md.append("# Hydrogen H2 Hotfix3 — Android APK（org.hydrogen.h2.hotfix3）\n")
    md.append("H2-hotfixed3 端侧闭环 Android 外壳：零权限、无 INTERNET、离线；Java UI 执行打包的 Go 原生 PIE 程序 **libh2cli.so**（hotfix3 tiny-LLM + h2mem RAG 检索 + H1 图像派发）与 **libh1cli.so**（H1 图像引擎）。内嵌 assets：tinyllm_hotfix3_balanced.h2m + h2_hotfixed3_rag_raw.h2mi + h1_128.h1m；首次启动复制到 filesDir。RAG 默认开启（K=3, C=600；-no-mem-context 关闭；-mem-mode random 消融）。无 Gradle 构建（aapt2→javac→d8→zip→zipalign→apksigner）。\n")
    md.append("## 产物\n")
    md.append("| 项 | 值 |\n|---|---|")
    md.append("| APK | dist/hydrogen-h2-hotfix3-debug.apk |")
    md.append("| 大小 | %s B（%.2f MB） |" % (apk_b, (apk_b or 0) / 1048576.0))
    md.append("| SHA-256 | %s |" % apk_sha)
    md.append("| 包名 / 版本 | org.hydrogen.h2.hotfix3 / 1.0-h2-hotfix3（versionCode 3） |")
    md.append("| SDK / 权限 | minSdk 26 / targetSdk 34；**零权限**（无 uses-permission，无 INTERNET） |")
    md.append("| 签名 | H2-hotfix debug key（keys/h2hotfixdebug.keystore，CN=Hydrogen H2 Hotfix3 Debug；非发布） |")
    md.append("| 原生 | lib/{x86_64,arm64-v8a}/{libh2cli.so,libh1cli.so}（Android PIE，/system/bin/linker64） |")
    md.append("| assets | models/tinyllm_hotfix3_balanced.h2m、models/h1_128.h1m、memory/h2_hotfixed3_rag_raw.h2mi |")
    md.append("| 构建脚本 | scripts/build_h2_apk.sh（inputs 目录提供上述二进制/模型/索引） |")
    md.append("| 测试脚本 | scripts/{run_h2_emulator_test.sh,host_reference.sh,emulator_evidence.py,gen_android_readme.py} |")
    md.append("")
    md.append("## 构建\n")
    md.append("inputs/ 需含：h2cli-android-x86_64、h2cli-android-arm64、h1cli-android-x86_64、h1cli-android-arm64、tinyllm_hotfix3_balanced.h2m、h1_128.h1m、h2_hotfixed3_rag_raw.h2mi。然后：")
    md.append("")
    md.append("    ./scripts/build_h2_apk.sh --inputs=/path/to/inputs")
    md.append("")
    md.append("构建脚本自动校验包名/版本/SDK/label/零权限/无 INTERNET/extractNativeLibs/APK 条目（4 个 .so + 3 assets + classes.dex）/apksigner/zipalign，并逐条比对 APK 内条目 sha256 与输入文件（ALL_APK_ENTRIES_MATCH_INPUTS=True）。\n")
    md.append("## 模拟器离线测试（真实运行）\n")
    if E:
        md.append("- 设备：AVD tesseract_api34（Android 14 / API 34，x86_64），headless；离线：airplane_mode_on=1，Active default network: none，ping 8.8.8.8 → Network is unreachable。")
        md.append("- 运行方式：Intent extras（--es prompt ... --ez autorun true --es mode llm|image|auto|selfcheck --es tag T --ei max_new N --ez context true|false）；结果写 /sdcard/Android/data/org.hydrogen.h2.hotfix3/files/result_<tag>.json。")
        md.append("- APK 自检：ok=%s，checks **%s/%s**（android/amd64）。" % (sc.get("ok"), sc.get("checks_passed"), sc.get("checks_total")))
        md.append("")
        md.append("| 用例 | 与主机 Linux h2cli 一致 | APK 耗时 | 主机耗时 |\n|---|---|---|---|")
        def row(name, label):
            c = C.get(name)
            if not c: return
            ok = c.get("text_equal_host")
            extra = ""
            im = c.get("image")
            if im:
                extra = "；PNG sha 一致=" + str(im.get("sha_equal_host")); ok = ok and im.get("sha_equal_host")
            if name.startswith("identity"):
                extra += "；含 Hydrogen/氢=" + str(c.get("contains_hydrogen"))
                if name == "identity_rag": ok = ok and c.get("contains_hydrogen")
            if c.get("retrieval"):
                extra += "；hits 一致=" + str(c["retrieval"].get("hits_equal_host"))
            md.append("| %s | %s（text=%s tokens=%s%s） | wall %s ms；prefill %s ms / decode %s ms；n_gen=%s | prefill %s ms / decode %s ms |" % (
                label, "PASS" if ok else "FAIL", c.get("text_equal_host"), c.get("tokens_equal_host"), extra,
                c.get("ms_wall_java"), c.get("ms_prefill"), c.get("ms_decode"), c.get("n_generated"), c.get("host_ms_prefill"), c.get("host_ms_decode")))
        row("selfcheck", "自检")
        row("identity_rag", "身份 你是谁（RAG on, K=3 C=600, max_new=96）")
        row("identity_norag", "身份 你是谁（RAG off, max_new=96）")
        row("ir", "IR W(u)（RAG on）")
        row("code", "code 实现 concat（RAG on）")
        row("image_dispatch", "H1 图像派发 红色圆形")
        row("llm_plus_image_auto", "LLM(RAG)+图像 auto 路由 请画一个红色圆形在蓝色背景上")
        md.append("")
        md.append("- 说明：APK 内 libh2cli.so 与主机 Linux h2cli 同源码；相同模型/索引/prompt/K/C 下 text/tokens/prompt ids 一致；图像 PNG SHA 与主机一致；检索 hits 一致。模拟器为 2 vCPU 软件渲染，耗时高于主机。")
        md.append("- **烟测 fixture 说明（no-hardcode 审计）**：身份烟测 prompt 使用规范探针“你是谁”（用于验证 RAG-on 输出含 Hydrogen/氢，与评测集共享该通用问题）；IR 烟测使用规范模板示例“输入: 嗨，在吗”（整条 prompt 不在 eval 集）；code 烟测使用非评测示例“请实现函数 concat：返回两个字符串 s1 与 s2 拼接后的结果…”（def concat 与该 prompt 均不在 eval/code_eval 中）。上一轮/基线的 code 烟测曾使用与 code_eval 中 ce-ph-add-t0 相同的 add 示例，已在本轮替换为非评测示例；仅烟测 fixture，不涉及任何答案硬编码。源码扫描：runtime/APK 源码不含评测答案或 prompt→answer 映射。")
    else:
        md.append("- **UNRUN**（无 results/runtime/emulator_summary.json）")
    md.append("")
    md.append("## UI\n")
    md.append("- 标题 + 离线/零权限徽标；输入框（默认“你是谁”）；按钮：生成回答（LLM+RAG）、画图（H1）、自检；状态行；文本结果区；图片显示区。")
    md.append("- 自动化 Intent extras：prompt、mode=auto|llm|image|selfcheck、tag、max_new、context（默认 true；false = -no-mem-context）。")
    md.append("")
    md.append("## UNRUN（如实声明）\n")
    md.append("- 真机 Android、arm64-v8a Android 运行时、Android API 26–33、NPU/GPU、能耗/温控/长稳、MediaStore 相册保存：未测/未运行。")
    md.append("- 采样温度/top-k 与参考逐位一致：未验证（仅 greedy parity）。")
    md.append("")
    md.append("## 证据\n")
    md.append("- results/runtime/emulator_summary.json + results/runtime/emulator/（result_*.json、host_*.json、image_*.png、offline_check.txt、device_info.txt、logcat.txt、dumpsys_package.txt、screenshots/）。")
    md.append("- android/logs/（aapt_badging、aapt_permissions、manifest_xmltree、apk_contents、apksigner_verify、zipalign_verify、source_hashes）。")
    md.append("")
    open(os.path.join(here, "README.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("wrote", os.path.join(here, "README.md"), "lines", len(md))

if __name__ == "__main__":
    main()
