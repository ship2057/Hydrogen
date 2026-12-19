#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Generate results/arm64/README.md from orange_pi_evidence.json + latency_rss.csv/jsonl + raw/."""
import csv, hashlib, json, os, sys

def shaf(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__)).replace("/infer/scripts", "/results/arm64")
    A = json.load(open(os.path.join(out, "orange_pi_evidence.json"), encoding="utf-8"))
    dev = A.get("device", {})
    md = []
    md.append("# Hydrogen H2-hotfixed — Orange Pi AIPro 真机 arm64 证据\n")
    md.append("本目录由 infer/scripts/orange_pi_run.py 在 **Orange Pi AIPro（aarch64，真实设备）** 上运行 Linux arm64 静态二进制产生（非模拟器、非本机交叉推断）。所有数字来自真实 stdout/JSON 与设备端 sha256sum；原始文件在 raw/ 与 logs/。\n")
    md.append("## 设备\n")
    md.append("- uname: %s" % dev.get("uname"))
    md.append("- arch: %s；nproc=%s；CPU: %s" % (dev.get("arch"), dev.get("nproc"), dev.get("cpuinfo_model")))
    md.append("- 内存: %s；%s" % (dev.get("memtotal_kb"), (dev.get("meminfo") or "").replace("\n", " / ")))
    md.append("- OS: %s" % (dev.get("os_release") or "").replace("\n", " | ")[:200])
    md.append("- NPU: %s" % (dev.get("npu_smi") or "")[:200].replace("\n", " | "))
    md.append("- 栈检查: go=%r python_torch=%r cann=%r → **无 Go/torch/CANN 栈**：h2cli/h1cli 为静态交叉编译二进制；NPU offload **UNRUN**（310B4 存在但无 CANN/torch/go）。" % (dev.get("go"), dev.get("python_torch"), dev.get("cann")))
    npu_p = os.path.join(out, "npu_check.txt")
    if os.path.isfile(npu_p):
        md.append("- NPU 可得性检查（npu_check.txt，只读探测、未安装/未改系统）：Orange Pi 上 sudo -n true 失败（需要密码，无免密 sudo）；/usr/local/Ascend 仅有 driver/ 与 include/（无 ascend-toolkit/ACL；import te 失败；无 torch）；外网可达（curl/ping）但按任务约束不安装系统包/不改系统；npu-smi 显示 310B4 (Alarm, 74C, 1501/15609MB) + /dev/davinci0 + 驱动已加载。→ **NPU offload UNRUN**。")
    md.append("- 设备端二进制/模型/索引 sha256（sha256sum on device）：" + json.dumps(dev.get("bin", {}), ensure_ascii=False))
    md.append("- 共享设备提示：Orange Pi 为多任务共享，运行时 cat /proc/loadavg 反映其他负载；未做 CPU pinning/独占，延迟受负载影响。")
    md.append("")
    md.append("## 产物（本机侧 bundle 与设备 sha 一致性）\n")
    md.append("| 文件 | 大小 | SHA-256 |\n|---|---|---|")
    for f in ("h2cli-linux-arm64", "h1cli-linux-arm64", "tinyllm_hotfix_hc.h2m", "h2_rag_raw_llm.h2mi", "h1_128.h1m"):
        p = os.path.join(out, "raw", f)
        if os.path.isfile(p):
            md.append("| %s | %d B | %s |" % (f, os.path.getsize(p), shaf(p)))
    md.append("")
    md.append("## 自检\n")
    sc = A.get("selfcheck", {})
    md.append("- h2cli-linux-arm64 -selfcheck -llm-model ... -mem-index ... -image-model ... -h1cli ...: ok=%s checks=%s/%s platform=%s offline=%s" % (sc.get("ok"), sc.get("checks_passed"), sc.get("checks_total"), sc.get("platform"), json.dumps(sc.get("offline"), ensure_ascii=False)))
    md.append("")
    md.append("## LLM 性能（Orange Pi 真实设备）\n")
    b1 = (A.get("bench") or {}).get("1", {}); b4 = (A.get("bench") or {}).get("4", {})
    md.append("| threads | reps/warmup | tokens | prefill p50/p95 (ms) | decode ms/token p50/p95/mean | total p50 (ms) | peak RSS (kB) |\n|---|---|---|---|---|---|---|")
    for name, b in (("1", b1), ("4", b4)):
        pf = b.get("ms_prefill") or {}; pt = b.get("ms_per_token") or {}; tt = b.get("ms_total") or {}
        md.append("| %s | %s/%s | %s | %s / %s | %s / %s / %s | %s | %s |" % (name, b.get("reps"), b.get("warmup"), b.get("bench_tokens"), pf.get("median"), pf.get("p95"), pt.get("median"), pt.get("p95"), pt.get("mean"), tt.get("median"), b.get("peak_rss_kb")))
    md.append("")
    md.append("- 说明：bench 为固定 prompt hello 的 warmup+reps 次 prefill + bench_tokens greedy decode；ms_per_token = decode/(tokens-1)；peak_rss_kb 来自 /proc/self/status VmHWM。数值受共享负载影响（见 device_info 时间/负载）。")
    md.append("")
    md.append("## 身份 你是谁 RAG on/off 样例\n")
    md.append("| 用例 | RAG | text | 含 Hydrogen/氢 | prefill ms | decode ms | top3 hits |\n|---|---|---|---|---|---|---|")
    for k, v in (A.get("identity") or {}).items():
        md.append("| %s | %s | %s | %s | %s | %s | %s |" % (k, "on" if v.get("rag_on") else "off", (v.get("text") or "").replace("\n", " ")[:80], v.get("contains_hydrogen"), v.get("ms_prefill"), v.get("ms_decode"), json.dumps([h.get("doc_id") for h in (v.get("retrieved_top3") or [])], ensure_ascii=False)))
    md.append("")
    md.append("## 内存检索（冷/热）与图像派发\n")
    mm = A.get("memory", {})
    md.append("- 冷查询（每次独立进程，含索引加载与模型加载）：" + json.dumps([{"q": x.get("query"), "wall_ms": x.get("wall_ms"), "rss_kb": x.get("maxrss_kb"), "search_ms": x.get("search_latency_ms"), "top1": x.get("top1")} for x in (mm.get("cold") or [])], ensure_ascii=False))
    md.append("- 热查询（单进程 batch，-max-new 1，5 行）：batch_wall_ms=%s, maxrss_kb=%s, per-row retrieval_ms=%s" % ((mm.get("warm") or {}).get("batch_wall_ms"), (mm.get("warm") or {}).get("maxrss_kb"), [x.get("retrieval_latency_ms") for x in (mm.get("warm") or {}).get("rows", [])]))
    im = A.get("image", {})
    md.append("- H1 图像派发（h2cli -image-model h1_128.h1m -h1cli h1cli-linux-arm64）：ok=%s png_bytes=%s png_sha256(设备)=%s；与主机 x86_64 H1 直接输出 sha 对比见 latency_rss.csv/raw/image_dispatch.json。" % ((im.get("json") or {}).get("ok"), (im.get("json") or {}).get("png_bytes"), im.get("device_png_sha256")))
    md.append("")
    md.append("## identity 子集（Orange Pi，RAG on/off 逐行）\n")
    for k in ("pi_identity_eval_rag_on.jsonl", "pi_identity_eval_rag_off.jsonl"):
        rows = []
        p = os.path.join(out, "raw", k)
        if os.path.isfile(p):
            rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        md.append("- %s: %d 行（raw/%s）" % (k, len(rows), k))
    md.append("")
    md.append("## IR/code 样本与 code raw vs +rename（Balanced，-code-rename 执行层）\n")
    for nm, label in (("pi_ir_sample.jsonl", "IR 样本"), ("pi_code_sample.jsonl", "code 样本 raw"), ("pi_code_sample_renamed.jsonl", "code 样本 +code-rename")):
        p = os.path.join(out, "raw", nm)
        if os.path.isfile(p):
            rws = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
            extra = ""
            if nm.startswith("pi_code"):
                texts = [((x.get("text") or "").strip().splitlines() or [""])[0] for x in rws]
                extra = "；首行: " + json.dumps(texts[:3], ensure_ascii=False)
                if nm.endswith("renamed.jsonl"):
                    extra += "；applied=%d/%d" % (sum(1 for x in rws if (x.get("code_rename") or {}).get("applied") is True), len(rws))
            md.append("- %s (%s): %d 行%s" % (label, "raw/" + nm, len(rws), extra))
    pp = os.path.join(out, "raw", "pi_code_rename_pairs.json")
    if os.path.isfile(pp):
        pj = json.load(open(pp, encoding="utf-8"))
        md.append("- code raw vs renamed 对：n=%s，applied=%s，tokens_equal=%s（raw/pi_code_rename_pairs.json）" % (pj.get("n"), pj.get("n_applied"), sum(1 for x in pj.get("pairs", []) if x.get("tokens_equal"))))
    md.append("- 说明：Orange Pi 以 Balanced 为发布模型（identity 仅如实报告，不主张 87；identity-target v4 hc_rand 0cfd5fe1 为可选独立模型未内嵌）；code +rename 仅执行确定性首顶层 def 改名（不改变 tokens）。")
    md.append("")
    md.append("## 延迟/RSS 汇总\n")
    md.append("- latency_rss.csv / latency_rss.jsonl（每任务：task/mode/wall_ms/maxrss_kb/ok/...）；runtime_summary.csv（eval schema）。")
    md.append("")
    md.append("## UNRUN\n")
    md.append("- NPU（310B4）offload：无 CANN/torch/go → UNRUN。")
    md.append("- 能耗/温控/长时间稳定性：未测；共享设备负载未隔离。")
    md.append("- 仅 CPU（arm64 4 核可见 3 / nproc=3 报告）；未测 GPU/NPU。")
    md.append("")
    open(os.path.join(out, "README.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("wrote", os.path.join(out, "README.md"))

if __name__ == "__main__":
    main()
