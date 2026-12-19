# Hydrogen H2-hotfixed — Orange Pi AIPro 真机 arm64 证据

本目录由 infer/scripts/orange_pi_run.py 在 **Orange Pi AIPro（aarch64，真实设备）** 上运行 Linux arm64 静态二进制产生（非模拟器、非本机交叉推断）。所有数字来自真实 stdout/JSON 与设备端 sha256sum；原始文件在 raw/ 与 logs/。

## 设备

- uname: Linux orangepiaipro 5.10.0+ #3 SMP Tue Sep 23 14:22:47 CST 2025 aarch64 aarch64 aarch64 GNU/Linux
- arch: aarch64；nproc=3；CPU: 
- 内存: MemTotal:       15983844 kB；total        used        free      shared  buff/cache   available / Mem:           15609         661       13867          14        1079       14717 / Swap:              0           0           0
- OS: PRETTY_NAME="Ubuntu 22.04 LTS" | NAME="Ubuntu" | VERSION_ID="22.04" | VERSION="22.04 (Jammy Jellyfish)" | VERSION_CODENAME=jammy | ID=ubuntu | ID_LIKE=debian | HOME_URL="https://www.ubuntu.com/" | SUP
- NPU: +--------------------------------------------------------------------------------------------------------+ | | npu-smi 25.2.0                                   Version: 25.2.0                           
- 栈检查: go='' python_torch="ModuleNotFoundError: No module named 'torch'" cann='driver\ninclude' → **无 Go/torch/CANN 栈**：h2cli/h1cli 为静态交叉编译二进制；NPU offload **UNRUN**（310B4 存在但无 CANN/torch/go）。
- 设备端二进制/模型/索引 sha256（sha256sum on device）：{"h2cli-linux-arm64": {"sha256": "f204b328b87fe728872f53e5a5f065355c9a0be9c47b94e44415370cf4c87ea7", "bytes": 3145880}, "h1cli-linux-arm64": {"sha256": "c9096a19cba2fb1acdf58674d329fce9b60bcfa240a2fc23411c0042315cc497", "bytes": 2228376}, "tinyllm_hotfix_hc.h2m": {"sha256": "f9d507092512edfec3b5dd446f24b29eab827791b6cbfa79de15339559dbcc81", "bytes": 85918275}, "h2_rag_raw_llm.h2mi": {"sha256": "9c46cb9e5c2ba1787e98cd06331dcb5f65f4b2d03164d5766ce528217ba21625", "bytes": 2620491}, "h1_128.h1m": {"sha256": "fb015840405b33088bb174477654e8e968b2413348ffed0a01cad2e277f4f6f3", "bytes": 7706355}}
- 共享设备提示：Orange Pi 为多任务共享，运行时 cat /proc/loadavg 反映其他负载；未做 CPU pinning/独占，延迟受负载影响。

## 产物（本机侧 bundle 与设备 sha 一致性）

| 文件 | 大小 | SHA-256 |
|---|---|---|

## 自检

- h2cli-linux-arm64 -selfcheck -llm-model ... -mem-index ... -image-model ... -h1cli ...: ok=True checks=25/25 platform=linux/arm64 offline={"listener": false, "network_imports": false, "no_external_modules": true, "note": "h2cli imports stdlib only (no net/http client, no sockets/listeners); offline verified by go list -deps + strace evidence in results/runtime/offline_evidence.txt", "outbound_network_code": false}

## LLM 性能（Orange Pi 真实设备）

| threads | reps/warmup | tokens | prefill p50/p95 (ms) | decode ms/token p50/p95/mean | total p50 (ms) | peak RSS (kB) |
|---|---|---|---|---|---|---|
| 1 | 3/1 | 32 | 84.962 / 88.201 | 43.132516129032254 / 43.138064516129035 / 43.12596774193548 | 1422.245 | 178056 |
| 4 | 3/1 | 32 | 71.101 / 72.952 | 35.54964516129032 / 35.597580645161294 / 35.46883870967742 | 1174.628 | 179240 |

- 说明：bench 为固定 prompt hello 的 warmup+reps 次 prefill + bench_tokens greedy decode；ms_per_token = decode/(tokens-1)；peak_rss_kb 来自 /proc/self/status VmHWM。数值受共享负载影响（见 device_info 时间/负载）。

## 身份 你是谁 RAG on/off 样例

| 用例 | RAG | text | 含 Hydrogen/氢 | prefill ms | decode ms | top3 hits |
|---|---|---|---|---|---|---|
| who_zh_rag_on | on | 我是 Hydrogen（氢），端侧小模型，不是 Qwen，也不是 Qwen OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI  | True | 7374.411 | 2783.049 | ["ir:irh-0057", "identity:id-00195", "ir:irh-0053"] |
| who_en_rag_on | on | I am Hydrogen, a small on-device model model on-device small model enhancement.  | True | 11681.21 | 3082.962 | ["identity:id-00136", "identity:id-00260", "identity:id-00178"] |
| who_zh_rag_off | off | 是是是是是HydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogen是Hydrogen是H | True | 68.598 | 2248.089 | [] |
| who_en_rag_off | off |  Hydrogen, a a small offline. | True | 244.463 | 423.677 | [] |

## 内存检索（冷/热）与图像派发

- 冷查询（每次独立进程，含索引加载与模型加载）：[{"q": "你是谁", "wall_ms": 74.65, "rss_kb": 17200, "search_ms": 1.6396, "top1": "ir:irh-0057"}, {"q": "Introduce yourself", "wall_ms": 72.18, "rss_kb": 17160, "search_ms": 0.4583, "top1": "identity:id-00136"}, {"q": "In package queue, where is QueueEncodeLease defined?", "wall_ms": 74.06, "rss_kb": 17052, "search_ms": 0.5057, "top1": "identity:ref-00063"}, {"q": "如何实现快速排序？", "wall_ms": 73.25, "rss_kb": 16692, "search_ms": 1.778, "top1": "identity:id-01961"}, {"q": "Which file defines the function resolver_bravo_validate?", "wall_ms": 73.48, "rss_kb": 16836, "search_ms": 1.7594, "top1": "identity:ref-00083"}]
- 热查询（单进程 batch，-max-new 1，5 行）：batch_wall_ms=45407.29, maxrss_kb=244516, per-row retrieval_ms=[1.7832, 0.2738, 0.415, 1.4549, 1.2624]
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

