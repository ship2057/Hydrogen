# Hydrogen H2-hotfixed — Orange Pi AIPro 真机 arm64 证据

本目录由 infer/scripts/orange_pi_run.py 在 **Orange Pi AIPro（aarch64，真实设备）** 上运行 Linux arm64 静态二进制产生（非模拟器、非本机交叉推断）。所有数字来自真实 stdout/JSON 与设备端 sha256sum；原始文件在 raw/ 与 logs/。

## 设备

- uname: Linux orangepiaipro 5.10.0+ #3 SMP Tue Sep 23 14:22:47 CST 2025 aarch64 aarch64 aarch64 GNU/Linux
- arch: aarch64；nproc=3；CPU: 
- 内存: MemTotal:       15983844 kB；total        used        free      shared  buff/cache   available / Mem:           15609         429       13864          15        1315       14946 / Swap:              0           0           0
- OS: PRETTY_NAME="Ubuntu 22.04 LTS" | NAME="Ubuntu" | VERSION_ID="22.04" | VERSION="22.04 (Jammy Jellyfish)" | VERSION_CODENAME=jammy | ID=ubuntu | ID_LIKE=debian | HOME_URL="https://www.ubuntu.com/" | SUP
- NPU: +--------------------------------------------------------------------------------------------------------+ | | npu-smi 25.2.0                                   Version: 25.2.0                           
- 栈检查: go='' python_torch="ModuleNotFoundError: No module named 'torch'" cann='driver\ninclude' → **无 Go/torch/CANN 栈**：h2cli/h1cli 为静态交叉编译二进制；NPU offload **UNRUN**（310B4 存在但无 CANN/torch/go）。
- NPU 可得性检查（npu_check.txt，只读探测、未安装/未改系统）：Orange Pi 上 sudo -n true 失败（需要密码，无免密 sudo）；/usr/local/Ascend 仅有 driver/ 与 include/（无 ascend-toolkit/ACL；import te 失败；无 torch）；外网可达（curl/ping）但按任务约束不安装系统包/不改系统；npu-smi 显示 310B4 (Alarm, 74C, 1501/15609MB) + /dev/davinci0 + 驱动已加载。→ **NPU offload UNRUN**。
- 设备端二进制/模型/索引 sha256（sha256sum on device）：{"h2cli-linux-arm64": {"sha256": "8cbcaae017fee03778c98ea7c1ec26e690560f4557980302fd18613ce61d7d46", "bytes": 3145880}, "h1cli-linux-arm64": {"sha256": "c9096a19cba2fb1acdf58674d329fce9b60bcfa240a2fc23411c0042315cc497", "bytes": 2228376}, "tinyllm_hotfix2_hc_rand.h2m": {"sha256": "0cfd5fe1db794f2b13ddeecabe27e40c0f8daf32ee278fdee86ac077d13bed7e", "bytes": 85918324}, "h2_hotfixed2_rag_raw.h2mi": {"sha256": "75949175c020e6fc514b60a015a63a85b4ef1d86683018ad809fec4e2fde5989", "bytes": 5118420}, "h1_128.h1m": {"sha256": "fb015840405b33088bb174477654e8e968b2413348ffed0a01cad2e277f4f6f3", "bytes": 7706355}}
- 共享设备提示：Orange Pi 为多任务共享，运行时 cat /proc/loadavg 反映其他负载；未做 CPU pinning/独占，延迟受负载影响。

## 产物（本机侧 bundle 与设备 sha 一致性）

| 文件 | 大小 | SHA-256 |
|---|---|---|

## 自检

- h2cli-linux-arm64 -selfcheck -llm-model ... -mem-index ... -image-model ... -h1cli ...: ok=True checks=25/25 platform=linux/arm64 offline={"listener": false, "network_imports": false, "no_external_modules": true, "note": "h2cli imports stdlib only (no net/http client, no sockets/listeners); offline verified by go list -deps + strace evidence in results/runtime/offline_evidence.txt", "outbound_network_code": false}

## LLM 性能（Orange Pi 真实设备）

| threads | reps/warmup | tokens | prefill p50/p95 (ms) | decode ms/token p50/p95/mean | total p50 (ms) | peak RSS (kB) |
|---|---|---|---|---|---|---|
| 1 | 3/1 | 32 | 128.857 / 135.943 | 44.04354838709677 / 44.765677419354844 / 44.26818279569892 | 1494.21 | 178232 |
| 4 | 3/1 | 32 | 83.466 / 88.426 | 29.58983870967742 / 29.824225806451615 / 29.57359139784946 | 1000.753 | 179692 |

- 说明：bench 为固定 prompt hello 的 warmup+reps 次 prefill + bench_tokens greedy decode；ms_per_token = decode/(tokens-1)；peak_rss_kb 来自 /proc/self/status VmHWM。数值受共享负载影响（见 device_info 时间/负载）。

## 身份 你是谁 RAG on/off 样例

| 用例 | RAG | text | 含 Hydrogen/氢 | prefill ms | decode ms | top3 hits |
|---|---|---|---|---|---|---|
| who_zh_rag_on | on | 我是 Hydrogen（氢），一个端侧离线小模型，离线离线离线离线离线离线离线的离线的离线的离线的离线的离线的离线的离线的问题。 | True | 6305.421 | 1235.237 | ["ir:irh-0057", "identity:hf2-id-0163", "identity:hf2-id-0082"] |
| who_en_rag_on | on | I am Hydrogen, a local offline model on-device model not Hydrogen, a offline on- | True | 11240.467 | 4168.889 | ["identity:hf2-id-0252", "identity:hf2-id-0114", "identity:hf2-id-0130"] |
| who_zh_rag_off | off | irHydrogen（氢），一个，descdescdescdescdescdescdescdescdescdescdescdescdescdescdescdes | True | 118.06 | 3821.988 | [] |
| who_en_rag_off | off |  not 0-device 0-device 0, not your on-device that-device on-device on-device tha | False | 272.711 | 3815.258 | [] |

## 内存检索（冷/热）与图像派发

- 冷查询（每次独立进程，含索引加载与模型加载）：[{"q": "你是谁", "wall_ms": 134.2, "rss_kb": 28440, "search_ms": 3.8381, "top1": "ir:irh-0057"}, {"q": "Introduce yourself", "wall_ms": 132.02, "rss_kb": 28148, "search_ms": 0.5534, "top1": "identity:hf2-id-0252"}, {"q": "In package queue, where is QueueEncodeLease defined?", "wall_ms": 130.17, "rss_kb": 28288, "search_ms": 0.9547, "top1": "identity:ref-00063"}, {"q": "如何实现快速排序？", "wall_ms": 137.34, "rss_kb": 28088, "search_ms": 2.7122, "top1": "identity:hf2-id-0493"}, {"q": "Which file defines the function resolver_bravo_validate?", "wall_ms": 132.81, "rss_kb": 28440, "search_ms": 1.9565, "top1": "identity:hf2x-ref-0310"}]
- 热查询（单进程 batch，-max-new 1，5 行）：batch_wall_ms=59119.01, maxrss_kb=266080, per-row retrieval_ms=[3.7012, 0.3289, 0.6478, 2.6085, 1.7671]
- H1 图像派发（h2cli -image-model h1_128.h1m -h1cli h1cli-linux-arm64）：ok=True png_bytes=16316 png_sha256(设备)=14ecbf8d1488f3a5e9efe541aedfccced573cf8176de64004865fe7bf9965dde；与主机 x86_64 H1 直接输出 sha 对比见 latency_rss.csv/raw/image_dispatch.json。

## identity 子集（Orange Pi，RAG on/off 逐行）

- pi_identity_eval_rag_on.jsonl: 8 行（raw/pi_identity_eval_rag_on.jsonl）
- pi_identity_eval_rag_off.jsonl: 8 行（raw/pi_identity_eval_rag_off.jsonl）

## 延迟/RSS 汇总

- latency_rss.csv / latency_rss.jsonl（每任务：task/mode/wall_ms/maxrss_kb/ok/...）；runtime_summary.csv（eval schema）。

## UNRUN

- NPU（310B4）offload：无 CANN/torch/go → UNRUN。
- 能耗/温控/长时间稳定性：未测；共享设备负载未隔离。
- 仅 CPU（arm64 4 核可见 3 / nproc=3 报告）；未测 GPU/NPU。

