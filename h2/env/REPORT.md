# Hydrogen H2 — 环境核验报告（env/REPORT.md）

> 生成：2026-12-19（CST）/ 2026-12-18 UTC 深夜；核验人：lead。原始命令输出：`env/raw_env.txt`。教师主机只用于数据生成；本报告不包含任何密码/密钥。

## 1. 接入与路径

| 项 | 实测 |
|---|---|
| 本地工作机 | hostname `ship-2057-Ubuntu`，LAN `192.168.2.172`；本地交付镜像 `/home/ship-2057/dsh-space/tai/hydrogen_h2/` |
| 教师主机 | `ship@192.168.2.198`（LAN/Tailscale 可达；Tailscale `100.101.148.103`）；hostname `ship2057`；Ubuntu 24.04，kernel `7.0.0-42-generic` |
| 账号/权限 | uid 1000 `ship`，组含 `sudo,video,render`；`/ship-ai/Hydrogen/h2` 可写（touch 测试通过）；`/ship-ai/rongqing/shared` 只读参考 |
| 接入方式 | 已把本地 `id_ed25519.pub` 安装到教师主机 `~/.ssh/authorized_keys`，`ssh ship@192.168.2.198` 免密；密码未写入仓库/README/日志 |
| 工作根 | `/ship-ai/Hydrogen/h2/`（新；H1 不在教师主机上，远端 `h2/h1_ref` 是本地 H1 只读参考副本，不覆盖 H1） |
| 共享 | `/ship-ai/rongqing/shared/{llama.cpp,LLaMA-Factory,models,pyenv,pyenv-torch,pyenv-vllm,pyenv-vllm314}`（只读参考） |
| 旧产物 | H1 本地 `/home/ship-2057/dsh-space/tai/hydrogen_h1` 与 `tesseract_img` 均未改动（最终由 verify/H1 快照复核） |

## 2. 硬件/磁盘/内存

- **GPU0**：AMD Radeon AI PRO R9700，gfx1201，VRAM 34,208,743,424 B（32.6 GiB）；CUDA/ROCm 驱动 `ROCm 7.2.1`（`/opt/rocm-7.2.1`），`amd-smi 27.2.0+2a0e6e67`；`rocm-smi` 已弃用但可用。教师加载时 VRAM 已用 ~15.26 GB。
- **GPU1**：AMD Radeon Graphics (RAPHAEL, gfx1036, 536 MB) 核显，**不使用**；llama.cpp 指定 `-dev ROCm0`，torch 指定 `HIP_VISIBLE_DEVICES=0`。
- **CPU/RAM**：32 vCPU，45 GiB RAM（available ~43 GiB），8 GiB swap；磁盘 `/` 936G，已用 415G，**可用 482G**（47%）。
- 无 NVIDIA GPU：`nvidia-smi` 不存在；所有 GPU 计算走 ROCm/HIP。

## 3. llama.cpp 与教师模型（环境核验核心）

| 项 | 实测 |
|---|---|
| 源码 | `/ship-ai/Hydrogen/llama.cpp`，commit `e922afc6e`（2026-12-18 23:46 +0100，`mtmd : write the video buffer to ffmpeg in chunks (#34199)`） |
| 构建 | `build-rocm`（GGML_HIP=ON，AMDGPU_TARGETS=gfx1201，CMAKE_BUILD_TYPE=Release）；`llama-server` 原先缺失，本次 `cmake --build build-rocm --target llama-server -j16` 补建成功，产物 `build-rocm/bin/llama-server`（30,872 B + 共享库） |
| 环境变量 | `LD_LIBRARY_PATH=/opt/rocm-7.2.1/lib:/ship-ai/Hydrogen/llama.cpp/build-rocm/bin:$LD_LIBRARY_PATH` |
| 模型 | `/ship-ai/Hydrogen/model/Qwen4-35B-A3B-GGUF/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf` + `-00002-of-00002.gguf`（15,092,736,096 + 11,520,258,240 B，24.78 GiB）；`mmproj-F16.gguf` 899,283,200 B（多模态投影，本阶段数据生成未用；纯文本任务） |
| 模型卡 | 随附 README frontmatter `license: apache-2.0`，`base_model: Qwen/Qwen4-35B-A3B`，tags qwen4_moe；**教师数据源，权重不进入 H2 交付、不微调**（见 `compliance/TEACHER_LICENSE.md`） |
| 服务命令 | `llama-server -m ...00001-of-00002.gguf -dev ROCm0 -ngl 99 -fa on -c 4096 -np 2 --host 127.0.0.1 --port 8080`；PID `56382`；日志 `logs/llama-server.log` |
| 服务状态 | `GET /health` → `{"status":"ok"}`；`n_slots=2`，`n_ctx_slot=2048`（`-c 4096 -np 2`），`kv_unified=false`；模型加载 ~1.0 s；`/v1/chat/completions` 正常；`server` 监听 127.0.0.1:8080 |
| 单次对话实测 | 49 prompt + 47 gen：prompt 482.8 ms（101.5 t/s）、gen 623.3 ms（**73.80 t/s**）、total 1,106 ms；输出自称“Hydrogen（氢）教师模型”（system prompt 指定）；VRAM used ~15.26 GB |
| llama-bench | `pp512 = 3267.62 ± 3.15 t/s`；`tg128 = 77.44 ± 1.04 t/s`（`-dev ROCm0 -ngl 99 -fa 1 -p 512 -n 128 -r 2`；参数 56.38 B / IQ2_M / 24.78 GiB） |
| 性能目标 | **~125 t/s 目标未达**：实测 tg128 77.4 t/s（约为目标的 62%）；pp512 高于目标。**350 t/s 未验证（UNRUN）**；MTP/speculative、batch 并发吞吐、其他量化/offload 配置未系统调优。 |
| 已知限制 | `-c 4096 -np 2` → 每槽 2048 token；生成/长上下文样本需控制在 ≤~1700 输出前 token；更长上下文需重启更大 `-c`（本阶段未做，记 UNRUN/限制）；首次请求 482ms prefill 含 cache 建立。 |

## 4. Python / 工具链 / 网络

| 环境 | 版本/可用性 | 用途 |
|---|---|---|
| `/ship-ai/venv` | Python 3.12.3；numpy/tqdm/requests；**无 torch** | 数据脚本/通用 |
| `/ship-ai/rongqing/shared/pyenv` | Python 3.12.3；torch 2.15.0+cpu | CPU 参考（不用于 GPU 训练） |
| `/ship-ai/rongqing/shared/pyenv-torch` | Python 3.12.3；torch 2.12.0+rocm7.14.1（HIP 7.14）；无 numpy/tqdm/transformers | 仅 torch 训练/参考 |
| `/ship-ai/rongqing/shared/pyenv-vllm` | Python 3.12.3；torch 2.14.0+rocm10.2.0（HIP 7.17）；**numpy/transformers/tokenizers/tqdm/requests** 可用 | **H2 训练/导出/评测主环境**（`HIP_VISIBLE_DEVICES=0`） |
| `/ship-ai/rongqing/shared/pyenv-vllm314` | Python 3.14.10；torch 2.14.0+rocm10.2.0 | 备用 |
| GPU torch 冒烟 | `HIP_VISIBLE_DEVICES=0` → 1 device（R9700，31.86 GB），2048² matmul OK | 训练可用性确认 |
| Go | remote `go1.22.2 linux/amd64`；本地同版本 | 端侧 Go 运行时/记忆层 |
| Rust | remote **无 rustc**；本地 rustc 1.99.1 | H2 端侧统一用 Go（不引入 Rust 运行时） |
| gcc/cmake | gcc 13.3.0；cmake 3.28.3；ninja 未装 | 构建辅助 |
| 网络 | LAN/Tailscale SSH 可达；`https://v4.gh-proxy.org/https://github.com/...` 301 可达；pypi.org 200；**生成/训练不依赖外部网络/在线 API**；评测权重用本地缓存/已有共享 | 遵循“无外部网络依赖” |
| 端口/服务 | 8080 仅 127.0.0.1；无对外监听要求；端侧运行时不联网 | 离线核验 |

## 5. 工作区状态与边界

- `/ship-ai/Hydrogen/h2/` 已建：`env/ compliance/ data/ llm_from_scratch/ hypercube_core/ memory/ results/ verify/ logs/ models/`；`h1_ref/` 为 H1 只读参考（data 128 图 69 MB、train_export 代码 116 KB、`h1_128.h1m` 7.4 MB；**未复制 images256**，H2 图像修复实验基于 128；256 保留 H1）。
- 教师数据生成：`data-agent` 使用 `llama-server` 批量产 JSONL 到 `h2/data/`，详见 `data/README.md` 与 `compliance/`；本报告不包含生成数字（由 data-agent/verify 报告）。
- 端侧红线：H2 Go 运行时只含自研小 LLM（`.h2m`）、BM25/AST 记忆与 H1 图像模型/H1 Go；**不打包 PyTorch/Python、不打包 Qwen 权重、不调用在线 API**；训练/评测可用 torch。
- 本环境核验未运行/未证明：350 t/s 吞吐、MTP/speculative、长上下文 >2048/槽、真实手机、能效/热、ROCm 多卡/多并发稳定性、量化 int8 端侧精度（均写 UNRUN，后续按实际补测）。

## 6. 复现命令（摘要）

```bash
ssh ship@192.168.2.198
export LD_LIBRARY_PATH=/opt/rocm-7.2.1/lib:/ship-ai/Hydrogen/llama.cpp/build-rocm/bin:$LD_LIBRARY_PATH
cmake --build /ship-ai/Hydrogen/llama.cpp/build-rocm --target llama-server -j16
/ship-ai/Hydrogen/llama.cpp/build-rocm/bin/llama-server -m /ship-ai/Hydrogen/model/Qwen4-35B-A3B-GGUF/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf -dev ROCm0 -ngl 99 -fa on -c 4096 -np 2 --host 127.0.0.1 --port 8080
curl -s http://127.0.0.1:8080/health
/ship-ai/Hydrogen/llama.cpp/build-rocm/bin/llama-bench -m ...00001-of-00002.gguf -dev ROCm0 -ngl 99 -fa 1 -p 512 -n 128 -r 2 -o md
HIP_VISIBLE_DEVICES=0 /ship-ai/rongqing/shared/pyenv-vllm/bin/python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))'
```
