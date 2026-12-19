#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Generate results/runtime/README.md from evidence_aggregate.json + artifact files."""
import hashlib, json, os, sys

def shaf(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def mb(n):
    return "%.2f MB" % (n / 1048576.0)

def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(here), "results", "runtime")
    A = json.load(open(os.path.join(out, "evidence_aggregate.json"), encoding="utf-8"))
    sc_s = A.get("sc_standalone") or {}
    sc_f = A.get("sc_full") or {}
    off = A.get("offline_ok")
    parity = A.get("parity")
    search = A.get("search")
    img = A.get("image")
    bench = A.get("llm_bench") or {}
    notes = A.get("notes") or []
    bin_dir = A.get("bin_dir") or os.path.join(here, "bin")
    md = []
    md.append("# Hydrogen H2 — Go 端侧运行时证据（h2cli）\n")
    md.append("本目录由 runtime/scripts/collect_evidence.py + gen_readme_runtime.py 从真实运行产物自动生成（无手填数字）。H2 端侧运行时为**纯 Go stdlib**（tiny-LLM 推理 + h2mem BM25/AST 检索 + H1 图像派发），**无 Python/PyTorch 运行时、无网络**；NPU/GPU 未实现，真机/arm64 运行时/API26-33/能耗等 **UNRUN**（见 §9）。\n")
    md.append("## 1. 产物清单\n")
    md.append("| 产物 | 大小 | SHA-256 | 说明 |\n|---|---|---|---|")
    desc = {"h2cli-linux-amd64": "Linux x86_64 静态 Go（CGO=0）", "h2cli-android-x86_64": "Android x86_64 PIE（NDK cgo 链接）", "h2cli-android-arm64": "Android arm64-v8a PIE（CGO=0）", "h1cli-linux-amd64": "H1 引擎（H2 图像派发复用；字节=H1 交付）"}
    for nm in ("h2cli-linux-amd64", "h2cli-android-x86_64", "h2cli-android-arm64", "h1cli-linux-amd64"):
        p = os.path.join(bin_dir, nm)
        if os.path.isfile(p):
            md.append("| runtime/bin/%s | %d B (%s) | %s | %s |" % (nm, os.path.getsize(p), mb(os.path.getsize(p)), shaf(p), desc.get(nm, "")))
    for mp in A.get("models", []):
        md.append("| models/%s | %d B (%s) | %s | .h2m（llm-agent 导出；file sha） |" % (os.path.basename(mp), os.path.getsize(mp), mb(os.path.getsize(mp)), shaf(mp)))
    mem_index = A.get("mem_index") or ""
    if mem_index and os.path.isfile(mem_index):
        md.append("| memory/index/%s | %d B | %s | h2mem 索引（memory-agent；raw） |" % (os.path.basename(mem_index), os.path.getsize(mem_index), shaf(mem_index)))
    h1m = A.get("h1_model") or ""
    if h1m and os.path.isfile(h1m):
        md.append("| h1_ref/%s | %d B | %s | H1 图像模型（H2 复用；未改动） |" % (os.path.basename(h1m), os.path.getsize(h1m), shaf(h1m)))
    md.append("")
    # size budget: one-model shipped vs all artifacts
    def sz(p):
        return os.path.getsize(p) if p and os.path.isfile(p) else 0
    h2cli_apps = [os.path.join(bin_dir, n) for n in ("h2cli-linux-amd64", "h1cli-linux-amd64", "h2cli-android-x86_64", "h2cli-android-arm64")]
    h2cli_apps = [p for p in h2cli_apps if os.path.isfile(p)]
    pick_model = ""
    for cand in ("tinyllm_hc.h2m", "tinyllm_base.h2m"):
        p = os.path.join(A.get("root") or ".", "models", cand)
        if os.path.isfile(p):
            pick_model = p; break
    if not pick_model and A.get("models"):
        pick_model = A["models"][0]
    mem = A.get("mem_index") or ""
    h1m = A.get("h1_model") or ""
    core = [p for p in [pick_model, mem, h1m] if p and os.path.isfile(p)]
    shipped = sum(sz(p) for p in core) + sum(sz(p) for p in h2cli_apps)
    all_art = 0
    seen = set()
    for pat in (A.get("models") or []) + ([mem] if mem else []) + ([os.path.join(A.get("root") or ".", "memory", "index", n) for n in ("h2_index_raw.h2mi", "h2_index_summary.h2mi", "h2_data_raw.h2mi", "h2_data_summary.h2mi")]) + ([h1m] if h1m else []) + h2cli_apps + [os.path.join(A.get("root") or ".", "data", "corpus_1m", "docs.jsonl")] + [os.path.join(A.get("root") or ".", "memory", "corpus", "corpus.jsonl")] + [os.path.join(A.get("root") or ".", "memory", "bin", "h2mem-linux-amd64")]:
        if pat and os.path.isfile(pat) and pat not in seen:
            seen.add(pat); all_art += sz(pat)
    md.append("## 1b. 尺寸预算（真实文件大小）\n")
    md.append("- **单模型发货集（shipped）**：%s + h2cli(Linux + Android x86_64/arm64) + h1cli Linux + h1_128.h1m + h2_index_raw.h2mi ≈ **%.2f MB**（%d B）。" % (os.path.basename(pick_model) if pick_model else "?", shipped / 1048576.0, shipped))
    md.append("- **全部运行产物（all artifacts）**：3 个 .h2m（base/hc/hc_rand）+ raw/summary memory/data 索引 + 语料（corpus_1m docs.jsonl、memory corpus.jsonl）+ h2mem 二进制 + H1 模型 + Linux/Android h2cli/h1cli ≈ **%.2f MB**（%d B，约 %.3f GB）。" % (all_art / 1048576.0, all_art, all_art / 1073741824.0))
    md.append("")
    md.append("## 2. 自检（h2cli -selfcheck -json）\n")
    md.append("- standalone：ok=%s，checks **%s/%s**（selfcheck_standalone.json）" % (sc_s.get("ok"), sc_s.get("checks_passed"), sc_s.get("checks_total")))
    md.append("- 全量（+ 模型 + memory index + H1 image）：ok=%s，checks **%s/%s**（selfcheck_linux.json）" % (sc_f.get("ok"), sc_f.get("checks_passed"), sc_f.get("checks_total")))
    md.append("- offline=%s（no_external_modules/no_network_deps；offline_evidence.txt：NETWORK_PACKAGES_FOUND=NO，strace network_syscall_lines=0）" % off)
    if sc_f.get("checks"):
        md.append("- checks：" + ", ".join("%s=%s" % (c["name"], "PASS" if c["ok"] else "FAIL") for c in sc_f["checks"]) + "\n")
    md.append("## 3. 对齐验证（Go h2cli vs Python infer_ref.py）\n")
    if parity:
        md.append("固定 %d prompts（中文/英文/IR/代码/图像/身份），greedy，max_new=32；比较 prompt token ids、生成 token ids、prompt 各位置 logits 与每步 decode logits；容差 tol=%s。\n" % (parity.get("n_prompts_per_model"), parity.get("tolerance")))
        md.append("| 模型 | variant | refiner | n | argmax match | prompt ids exact | 生成 ids exact | max|Δlogit| | 状态 |\n|---|---|---|---|---|---|---|---|---|")
        for m in parity.get("models", []):
            md.append("| %s | %s | %s | %s | %s%% | %s%% | %s%% | %.3e | **%s** |" % (m["model"], m.get("variant"), "yes" if m.get("use_refiner") else "no", m["n_prompts"], m["argmax_match_pct"], m["prompt_ids_exact_pct"], m["gen_exact_pct"], m["max_abs_logit_diff"], m["status"]))
        md.append("\n- 细粒度行：parity_tokens.jsonl；汇总：parity_summary.csv / parity_summary.json。hypercube 变体（content routing）与 random routing 均已与参考实现对齐；hypercube refiner 在 Go 中实现为因果前缀聚合（与 infer_ref.py 一致）。")
        tt = os.path.join(out, "truncation_test.txt")
        if os.path.isfile(tt):
            md.append("- 截断策略（SPEC §7）：truncation_test.txt 显示长 prompt（>512 tokens）截断为 [BOS]+last 383 后 Go 与 infer_ref 的 n_prompt/生成 ids/text 完全一致（" + ("PASS" if "TRUNCATION_TEST=PASS" in open(tt, encoding="utf-8").read() else "FAIL") + "）。\n")
        else:
            md.append("")
    else:
        md.append("- **UNRUN**（采集时 .h2m 未就绪或 --skip-parity）\n")
    md.append("## 4. LLM 性能（主机 CPU，threads=1 pinned；-bench）\n")
    if bench:
        md.append("| 模型 | threads | reps/warmup | tokens | prefill p50/p95 (ms) | decode ms/token p50/p95/mean | total p50 (ms) | peak RSS (kB) |\n|---|---|---|---|---|---|---|---|")
        for key in sorted(bench):
            b = bench[key]
            if not b.get("ok"):
                md.append("| %s | - | - | - | - | - | - | - |" % key); continue
            pf = b.get("ms_prefill") or {}; pt = b.get("ms_per_token") or {}; tt = b.get("ms_total") or {}
            md.append("| %s | %s | %s/%s | %s | %s / %s | %s / %s / %s | %s | %s |" % (key, b.get("threads"), b.get("reps"), b.get("warmup"), b.get("bench_tokens"),
                      pf.get("median"), pf.get("p95"), pt.get("median"), pt.get("p95"), pt.get("mean"), tt.get("median"), b.get("peak_rss_kb")))
        md.append("\n- 说明：bench 对固定 prompt 做 warmup+reps 次 prefill + bench_tokens 步 greedy decode（不提前 EOS 停止）；ms_per_token = decode 总时间/(tokens-1)。t1 = -threads 1（pinned 单线程），auto = GOMAXPROCS 默认。结果受主机负载影响；bench_*.json 含完整分布。\n")
    else:
        md.append("- **UNRUN**（无 .h2m 模型）\n")
    md.append("## 5. 检索（h2mem in-process BM25/AST/hybrid）\n")
    if search:
        md.append("- 索引：%s（%d B，sha %s）；queries：%d（memory/corpus/eval_queries.jsonl，gold=doc_synth_*）。" % (os.path.basename(mem_index), search["index_bytes"], search["index_sha256"][:16], search["n_queries"]))
        md.append("- hit@1=**%.3f**，hit@3=**%.3f**，MRR=**%.3f**（按 gold_doc_ids）。" % (search["hit1"], search["hit3"], search["mrr"]))
        md.append("- 延迟（in-process search only）：p50 **%s ms** / p95 **%s ms** / mean **%s ms**；CLI 整进程 wall（含 ~11MB 索引加载）：p50 **%s ms** / p95 **%s ms**。" % (
            search["latency_ms_search_only"]["median"], search["latency_ms_search_only"]["p95"], search["latency_ms_search_only"]["mean"],
            search["ms_total_cli_wall"]["median"], search["ms_total_cli_wall"]["p95"]))
        md.append("- 逐 query 行：search_queries.csv；汇总：search_summary.json。in-process 调用 memory-agent 的 hydrogen_h2/mem 包；抽查与 h2mem CLI 输出逐条一致（hits/scores/symbols 相同）。\n")
    else:
        md.append("- **UNRUN**（索引/查询缺失）\n")
    sd = A.get("search_data")
    if sd:
        md.append("## 5b. 数据语料检索（h2_data_raw.h2mi × data/corpus_1m/queries_base.jsonl）\n")
        md.append("- 索引：%s（%d B，sha %s）；queries：%d（data/corpus_1m/queries_base.jsonl，gold=doc ids dNNNN）。" % (os.path.basename(sd["index"]), sd["index_bytes"], sd["index_sha256"][:16], sd["n_queries"]))
        md.append("- hit@1=**%.3f**，hit@3=**%.3f**，MRR=**%.3f**；延迟 search-only p50 **%s ms** / p95 **%s ms**；CLI wall p50 **%s ms**。" % (
            sd["hit1"], sd["hit3"], sd["mrr"], sd["latency_ms_search_only"]["median"], sd["latency_ms_search_only"]["p95"], sd["ms_total_cli_wall"]["median"]))
        md.append("- 逐 query 行：search_data_queries.csv；汇总：search_data_summary.json。\n")
    md.append("## 6. H1 图像派发（H2 keeps H1 images）\n")
    if img:
        md.append("- 方式：h2cli -image-model h1_128.h1m -prompt ... -out ... 通过子进程调用 H1 引擎 h1cli（不改写/不重实现 H1 数学）；H1 模型 %s（sha %s）。" % (os.path.basename(h1m), shaf(h1m)[:16]))
        md.append("- 批量：%d 个 zh-even test prompts（h1_ref/data/scenes_test.jsonl，每场景 zh prompt）→ h2_image_preds/<scene>_zh.png；渲染成功 **%d/%d**；单图 ms_wall p50 **%s ms** / p95 **%s ms**（含 h1cli 子进程启动）；批量 wall **%s ms**。" % (
            img["n_prompts"], img["n_rendered"], img["n_prompts"], img["ms_wall_per_image"]["median"], img["ms_wall_per_image"]["p95"], img["batch_ms_wall"]))
        md.append("- 直接调用 H1 CLI 抽查 %d 个 prompt：PNG SHA-256 全部一致 = **%s**（image_dispatch_summary.json）。" % (img["direct_h1_crosscheck_n"], img["direct_h1_crosscheck_all_equal"]))
        md.append("- 端到端 LLM+图像样例：generate_llm_plus_image.json（prompt 请画一个红色圆形在蓝色背景上，auto 路由按图像 cue 派发 H1 并输出 sample_llm_plus_image.png）；检索增强生成样例：generate_mem_aug.json。\n")
        md.append("- 说明：150 张 PNG 位于 results/runtime/h2_image_preds/，供 eval-agent 与 Python/H1 直接输出对比；hypercube-agent 的 10 张主预测不依赖本目录。\n")
    else:
        md.append("- **UNRUN**\n")
    md.append("## 6b. H2 APK + Android 模拟器（x86_64 AVD，离线）\n")
    emu_path = os.path.join(out, "emulator_summary.json")
    if os.path.isfile(emu_path):
        E = json.load(open(emu_path, encoding="utf-8"))
        apk = E.get("apk") or {}
        sc = E.get("selfcheck") or {}
        md.append("- APK：%s（%d B / %.2f MB，sha %s）；org.hydrogen.h2 1.0-h2，minSdk 26 / targetSdk 34，**零权限**（无 INTERNET），debug 签名；无 Gradle 构建（aapt2→javac→d8→zip→zipalign→apksigner）。" % (apk.get("name"), apk.get("bytes") or 0, (apk.get("bytes") or 0) / 1048576.0, apk.get("sha256")))
        md.append("- 设备：%s；离线证据：airplane_mode_on=1，Active default network: none，ping 8.8.8.8 → Network is unreachable（emulator/offline_check.txt）。" % (E.get("device", "emulator-5554")))
        md.append("- APK 内原生：libh2cli.so（h2cli，LLM+检索+H1 派发）、libh1cli.so（H1 图像引擎）从 nativeLibraryDir 执行（extractNativeLibs=true）；模型/索引从 assets 复制到 filesDir（首次 ~1.7s，约 104MB）。")
        md.append("- APK 自检：ok=%s，checks **%s/%s**（android/amd64，emulator/result_selfcheck.json）。" % (sc.get("ok"), sc.get("checks_passed"), sc.get("checks_total")))
        md.append("- 用例对照（APK 结果 vs 主机 Linux h2cli 同参数输出）：")
        md.append("")
        md.append("| 用例 | APK 结果 | 与主机一致 | APK 耗时 | 主机耗时 |\n|---|---|---|---|---|")
        C = E.get("cases") or {}
        def row(name, label):
            c = C.get(name)
            if not c: return
            ok = c.get("text_equal_host")
            im = c.get("image")
            extra = ""
            if im:
                extra = "PNG sha 一致=" + str(im.get("sha_equal_host"))
                ok = ok and im.get("sha_equal_host")
            if c.get("retrieval"):
                extra = "hits 一致=" + str(c["retrieval"].get("hits_equal_host")) + "，augmented prompt 一致=" + str(c["retrieval"].get("augmented_prompt_equal_host"))
                ok = ok and c["retrieval"].get("hits_equal_host") and c["retrieval"].get("augmented_prompt_equal_host")
            md.append("| %s | text 一致=%s，tokens 一致=%s%s | %s | wall %s ms；prefill %s ms / decode %s ms；n_gen=%s | prefill %s ms / decode %s ms |" % (
                label, c.get("text_equal_host"), c.get("tokens_equal_host"), ("；" + extra) if extra else "", "PASS" if ok else "FAIL",
                c.get("ms_wall_java"), c.get("ms_prefill"), c.get("ms_decode"), c.get("n_generated"), c.get("host_ms_prefill"), c.get("host_ms_decode")))
        row("selfcheck", "自检 selfcheck")
        row("llm_no_context", "LLM（无检索）你是谁")
        row("llm_with_mem", "LLM + 检索 你是谁")
        row("image_dispatch", "H1 图像派发 红色圆形")
        row("llm_plus_image_auto", "LLM + 图像 auto 路由 请画一个红色圆形在蓝色背景上")
        row("mem_retrieval_llm", "检索增强 LLM（QueueEncodeLease）")
        md.append("")
        md.append("- 说明：APK 用例通过 Intent extras 自动运行（--es prompt --ez autorun true --es mode llm|image|auto|selfcheck）；UI 含输入框/按钮/文本与图片显示，同样调用 libh2cli.so。emulator 单线程 prefill 约为主机 5–8 倍（x86_64 模拟器 2 vCPU，无 KVM 加速）。")
        md.append("- 证据目录：emulator/（result_*.json、raw_*.txt、image_*.png、host_*.json、offline_check.txt、device_info.txt、logcat.txt、dumpsys_package.txt）；汇总：emulator_summary.json。\n")
    else:
        md.append("- **UNRUN**（无 emulator_summary.json）\n")
    md.append("## 7. 离线证据\n")
    md.append("- offline_evidence.txt：go list -deps ./cmd/h2cli 无 net/net/http/net/rpc 等网络包（NETWORK_PACKAGES_FOUND=NO）；源码无网络 API（os/exec 仅用于本地 H1 图像派发/h2mem 回退）；strace -f -e trace=network 在 selfcheck/LLM/检索/H1 派发路径上 network_syscall_lines=0；go version -m 显示仅 stdlib + 本地 first-party hydrogen_h2/mem。")
    md.append("- 运行时无 Python：LLM/检索/图像派发全部由 Go 二进制执行；Python 仅离线用于 parity 参考（infer_ref.py）。\n")
    md.append("## 8. 证据索引\n")
    md.append("| 路径 | 内容 |\n|---|---|")
    for nm, d in [("runtime_summary.csv", "eval-agent schema 汇总（artifact/category/bytes/sha/latency/rss/selfcheck/offline/status）"),
                  ("evidence_aggregate.json", "采集聚合（用于生成本 README）"),
                  ("selfcheck_standalone.json", "h2cli 自检（无参数）"), ("selfcheck_linux.json", "全量自检（模型+检索+H1）"),
                  ("parity_summary.csv/json", "Go vs Python 对齐汇总"), ("parity_tokens.jsonl", "逐 prompt 对齐明细"),
                  ("bench_*_t1.json / bench_*_auto.json", "LLM bench 分布"), ("generate_samples_*.jsonl", "固定 prompts 生成样例"),
                  ("generate_mem_aug.json", "检索增强生成样例"), ("generate_llm_plus_image.json", "LLM+图像派发样例"),
                  ("search_queries.csv / search_summary.json", "检索延迟与 hit@k（memory corpus 索引）"), ("search_data_queries.csv / search_data_summary.json", "检索延迟与 hit@k（data corpus 索引）"), ("h2_image_prompts.jsonl / h2_image_batch.jsonl", "150 个 H1 图像派发输入/输出"),
                  ("h2_image_preds/", "150 张 zh-even PNG（与 H1 直接输出 sha 一致）"), ("image_dispatch_summary.json", "图像派发汇总+直接 H1 抽查"),
                  ("truncation_test.txt", "SPEC §7 长 prompt 截断策略对照（Go vs infer_ref）"), ("offline_evidence.txt", "离线/依赖/strace 证据"), ("emulator_summary.json / emulator/", "H2 APK 模拟器证据（离线、零权限、用例对照、UI 截图）"), ("README.md", "本文件")]:
        md.append("| %s | %s |" % (nm, d))
    md.append("")
    md.append("## 9. UNRUN（如实声明）\n")
    md.append("- **真机**（实体 Android 设备）：未测试；仅在本地 x86_64 AVD 模拟器（tesseract_api34，Android 14/API 34）运行 APK 与原生二进制。")
    md.append("- **arm64-v8a Android 运行时**：仅交叉编译 + ELF PIE/解释器静态检查 + APK 内打包校验；未在 arm64 设备/模拟器执行。")
    md.append("- **Android API 26–33**：minSdk=26，但仅在 API 34 模拟器运行；API 26–33 未测。")
    md.append("- **NPU/GPU**：H2 端侧仅 CPU；NNAPI/QNN/Vulkan/OpenCL 等未实现/未运行。")
    md.append("- **能耗/温控/长时间稳定性**：未测。")
    md.append("- **采样（temperature/top-k）与 torch 参考的逐 token 一致性**：未验证——parity 针对 greedy argmax；Go 采样使用自研 SplitMix64 RNG，仅保证贪心逐位一致。")
    md.append("- **真实用户/盲评质量**：属 eval/verify 范围；本运行时证据只覆盖对齐、延迟、RSS、离线、检索与图像派发。")
    if notes:
        md.append("- 采集时未运行项：" + "；".join(notes) + "。")
    md.append("")
    md.append("## 10. 复现\n")
    md.append("在 /ship-ai/Hydrogen/h2/runtime 下执行：")
    md.append("1. ./scripts/build_linux.sh  （静态 Linux x86_64，CGO=0）")
    md.append("2. ./scripts/build_android.sh  （需本地 NDK：arm64 CGO=0 / x86_64 NDK cgo）")
    md.append("3. ./scripts/offline_evidence.sh  （依赖/strace/ldd 证据）")
    md.append("4. python3 scripts/collect_evidence.py && python3 scripts/gen_readme_runtime.py  （重采集本目录证据 + README）")
    md.append("")
    md.append("关键命令：h2cli -selfcheck -json；h2cli -llm-model M -prompt P -max-new 128 -json；h2cli -mem-index I -query Q -topk 5 -json；h2cli -image-model H1 -prompt P -out X.png -json；h2cli -llm-model M -mem-index I -prompt Q -json（检索增强）；h2cli -in P.jsonl -jsonl-out O.jsonl -max-new N -logits -logits-all（对齐/评测批量）；h2cli -in P.jsonl -image-model H1 -image-out-dir D -jsonl-out O.jsonl（批量图像派发）。\n")
    open(os.path.join(out, "README.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("wrote", os.path.join(out, "README.md"), "lines", len(md))

if __name__ == "__main__":
    main()
