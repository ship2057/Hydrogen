# Hydrogen H2-hotfixed — Orange Pi AIPro 真机 arm64 证据

本目录由 infer/scripts/orange_pi_run.py 在 **Orange Pi AIPro（aarch64，真实设备）** 上运行 Linux arm64 静态二进制产生（非模拟器、非本机交叉推断）。所有数字来自真实 stdout/JSON 与设备端 sha256sum；原始文件在 raw/ 与 logs/。

## 设备

- uname: Linux orangepiaipro 5.10.0+ #3 SMP Tue Sep 23 14:22:47 CST 2025 aarch64 aarch64 aarch64 GNU/Linux
- arch: aarch64；nproc=3；CPU: 
- 内存: MemTotal:       15983844 kB；total        used        free      shared  buff/cache   available / Mem:           15609         432       13475          16        1701       14937 / Swap:              0           0           0
- OS: PRETTY_NAME="Ubuntu 22.04 LTS" | NAME="Ubuntu" | VERSION_ID="22.04" | VERSION="22.04 (Jammy Jellyfish)" | VERSION_CODENAME=jammy | ID=ubuntu | ID_LIKE=debian | HOME_URL="https://www.ubuntu.com/" | SUP
- NPU: +--------------------------------------------------------------------------------------------------------+ | | npu-smi 25.2.0                                   Version: 25.2.0                           
- 栈检查: go='' python_torch="ModuleNotFoundError: No module named 'torch'" cann='driver\ninclude' → **无 Go/torch/CANN 栈**：h2cli/h1cli 为静态交叉编译二进制；NPU offload **UNRUN**（310B4 存在但无 CANN/torch/go）。
- NPU 可得性检查（npu_check.txt，只读探测、未安装/未改系统）：Orange Pi 上 sudo -n true 失败（需要密码，无免密 sudo）；/usr/local/Ascend 仅有 driver/ 与 include/（无 ascend-toolkit/ACL；import te 失败；无 torch）；外网可达（curl/ping）但按任务约束不安装系统包/不改系统；npu-smi 显示 310B4 (Alarm, 74C, 1501/15609MB) + /dev/davinci0 + 驱动已加载。→ **NPU offload UNRUN**。
- 设备端二进制/模型/索引 sha256（sha256sum on device）：{"h2cli-linux-arm64": {"sha256": "0da2c145d0ad1b9a1b8ed05d2f5894e692980399ca9d181240b35a2489e2b3f7", "bytes": 3145880}, "h1cli-linux-arm64": {"sha256": "c9096a19cba2fb1acdf58674d329fce9b60bcfa240a2fc23411c0042315cc497", "bytes": 2228376}, "tinyllm_hotfix3_balanced.h2m": {"sha256": "08c9401a629e8dd6cafb1feeef6c74214bf3ae96a6d8b5b9681e5677edb9fb5c", "bytes": 85918238}, "h2_hotfixed3_rag_raw.h2mi": {"sha256": "fe6ab3c113624f0deaa2d8d73001450a378f85ada2cc0bbacc9df5ec6e399418", "bytes": 7814388}, "h1_128.h1m": {"sha256": "fb015840405b33088bb174477654e8e968b2413348ffed0a01cad2e277f4f6f3", "bytes": 7706355}}
- 共享设备提示：Orange Pi 为多任务共享，运行时 cat /proc/loadavg 反映其他负载；未做 CPU pinning/独占，延迟受负载影响。

## 产物（本机侧 bundle 与设备 sha 一致性）

| 文件 | 大小 | SHA-256 |
|---|---|---|

## 自检

- h2cli-linux-arm64 -selfcheck -llm-model ... -mem-index ... -image-model ... -h1cli ...: ok=True checks=25/25 platform=linux/arm64 offline={"listener": false, "network_imports": false, "no_external_modules": true, "note": "h2cli imports stdlib only (no net/http client, no sockets/listeners); offline verified by go list -deps + strace evidence in results/runtime/offline_evidence.txt", "outbound_network_code": false}

## LLM 性能（Orange Pi 真实设备）

| threads | reps/warmup | tokens | prefill p50/p95 (ms) | decode ms/token p50/p95/mean | total p50 (ms) | peak RSS (kB) |
|---|---|---|---|---|---|---|
| 1 | 3/1 | 32 | 128.52 / 133.565 | 43.41393548387097 / 43.64316129032258 / 43.405462365591404 | 1479.398 | 178144 |
| 4 | 3/1 | 32 | 86.167 / 105.464 | 28.19503225806452 / 28.68251612903226 / 28.356053763440865 | 975.326 | 179960 |

- 说明：bench 为固定 prompt hello 的 warmup+reps 次 prefill + bench_tokens greedy decode；ms_per_token = decode/(tokens-1)；peak_rss_kb 来自 /proc/self/status VmHWM。数值受共享负载影响（见 device_info 时间/负载）。

## 身份 你是谁 RAG on/off 样例

| 用例 | RAG | text | 含 Hydrogen/氢 | prefill ms | decode ms | top3 hits |
|---|---|---|---|---|---|---|
| who_zh_rag_on | on | {"ir":"identity"}}],"output":{"type":"Hydrogen 智能体。我不联网、不依赖云端，所有推理的产品。我不联网。 | True | 7727.597 | 1003.112 | ["ir:irh-0057", "identity:hf2-id-0163", "ir:hf3-ir-0080"] |
| who_en_rag_on | on | I am Hydrogen, a small offline on-device small model, not Qwen or OpenAI or any  | True | 10000.935 | 1579.764 | ["identity:hf2-id-0252", "ir:hf3-ir-0087", "identity:hf2-id-0114"] |
| who_zh_rag_off | off | �次�次�次�次�次�次floflofloenumerateenumerateenumerateenumerateenumerateenumerateenume | False | 94.057 | 3071.682 | [] |
| who_en_rag_off | off | enumerateenumerateenumerateenumerateenumerateenumeratexsenumeratexsxsxsxsxsxsxsx | False | 244.995 | 3241.392 | [] |

## 内存检索（冷/热）与图像派发

- 冷查询（每次独立进程，含索引加载与模型加载）：[{"q": "你是谁", "wall_ms": 177.76, "rss_kb": 40408, "search_ms": 5.0386, "top1": "ir:irh-0057"}, {"q": "Introduce yourself", "wall_ms": 177.52, "rss_kb": 40156, "search_ms": 0.4359, "top1": "identity:hf2-id-0252"}, {"q": "In package queue, where is QueueEncodeLease defined?", "wall_ms": 170.01, "rss_kb": 40240, "search_ms": 0.8387, "top1": "identity:ref-00063"}, {"q": "如何实现快速排序？", "wall_ms": 181.15, "rss_kb": 40308, "search_ms": 3.9862, "top1": "dialogue:hf3-dlg-0381"}, {"q": "Which file defines the function resolver_bravo_validate?", "wall_ms": 174.49, "rss_kb": 40120, "search_ms": 2.1954, "top1": "identity:hf2x-ref-0310"}]
- 热查询（单进程 batch，-max-new 1，5 行）：batch_wall_ms=65967.35, maxrss_kb=272280, per-row retrieval_ms=[4.9995, 0.3086, 0.6145, 4.1069, 2.1913]
- H1 图像派发（h2cli -image-model h1_128.h1m -h1cli h1cli-linux-arm64）：ok=True png_bytes=16316 png_sha256(设备)=14ecbf8d1488f3a5e9efe541aedfccced573cf8176de64004865fe7bf9965dde；与主机 x86_64 H1 直接输出 sha 对比见 latency_rss.csv/raw/image_dispatch.json。

## identity 子集（Orange Pi，RAG on/off 逐行）

- pi_identity_eval_rag_on.jsonl: 8 行（raw/pi_identity_eval_rag_on.jsonl）
- pi_identity_eval_rag_off.jsonl: 8 行（raw/pi_identity_eval_rag_off.jsonl）

## IR/code 样本与 code raw vs +rename（Balanced，-code-rename 执行层）

- IR 样本 (raw/pi_ir_sample.jsonl): 1 行
- code 样本 raw (raw/pi_code_sample.jsonl): 1 行；首行: ["def add(a, b):"]
- code 样本 +code-rename (raw/pi_code_sample_renamed.jsonl): 1 行；首行: ["def add(a, b):"]；applied=0/1
- code raw vs renamed 对：n=1，applied=0，tokens_equal=1（raw/pi_code_rename_pairs.json）
- 说明：Orange Pi 以 Balanced 为发布模型（identity 仅如实报告，不主张 87；identity-target v4 hc_rand 0cfd5fe1 为可选独立模型未内嵌）；code +rename 仅执行确定性首顶层 def 改名（不改变 tokens）。

## 延迟/RSS 汇总

- latency_rss.csv / latency_rss.jsonl（每任务：task/mode/wall_ms/maxrss_kb/ok/...）；runtime_summary.csv（eval schema）。

## UNRUN

- NPU（310B4）offload：无 CANN/torch/go → UNRUN。
- 能耗/温控/长时间稳定性：未测；共享设备负载未隔离。
- 仅 CPU（arm64 4 核可见 3 / nproc=3 报告）；未测 GPU/NPU。

