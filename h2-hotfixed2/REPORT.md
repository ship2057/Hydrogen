# Hydrogen H2-hotfixed — 环境与起点核验（env/REPORT.md）

> 生成：2026-12-19（CST）；工作根 remote `/ship-ai/Hydrogen/h2-hotfixed/`，本地 `/home/ship-2057/项目-未知/Hydrogen/h2-hotfixed/`。不含密码/Token。

## 1. 起点复核（H2 已读）

- 本地 H2 副本 `/home/ship-2057/项目-未知/Hydrogen/hydrogen_h2/` 与远程 `/ship-ai/Hydrogen/h2/` 哈希一致：README `35f64056…`、DESIGN `767911be…`、REPORT `64f53806…`、MANIFEST `2341efa4…`（H2 已冻结，不覆盖）。
- H2 已知短板（本轮输入）：tiny-LLM identity 13.79/10.34/20.69%（RAG 格式未训练；上下文注入后乱码）、held-out code unit-test 0%、IR exact 28–32%；教师 main 988 行；H2 超立方 permute −3.27 dB / sparse 104/150 不同已成立。
- `h2_base/` 为 H2 只读参考副本（599MB，含代码/数据/模型/记忆/runtime 源码）；新目录 `h2-hotfixed/` 独立，H1/H2 不覆盖。

## 2. 教师主机

- `ship@192.168.2.198`（Tailscale `100.101.148.103`），hostname `ship2057`，Ubuntu 24.04，32 CPU（9950X），45GiB RAM，482GB 可用；GPU0 AMD Radeon AI PRO R9700 32.6GB（ROCm 7.2.1）；无 NVIDIA。
- 教师 `Qwen4-35B-A3B` UD-IQ2_M（模型卡 apache-2.0）由 llama.cpp `e922afc6e` 本地服务：`llama-server` PID 56382，127.0.0.1:8080，`-dev ROCm0 -ngl 99 -fa on -c 4096 -np 2`；/health ok；VRAM ~15.4GB used。H2 实测 pp512 3267.62 t/s / tg128 77.44 t/s；**125 t/s 目标未达、350 t/s 未验证（UNRUN）**。
- 训练/评测：`/ship-ai/rongqing/shared/pyenv-vllm/bin/python`（torch 2.14 ROCm + numpy/transformers），`HIP_VISIBLE_DEVICES=0`；数据/工具 `/ship-ai/venv`。

## 3. Orange Pi AIPro（新增 ARM 设备）

- 接入：`HwHiAiUser@100.109.219.71`（本地 SSH key 已安装；密码未入库）。hostname `orangepiaipro`，aarch64，nproc=3（lscpu 4 CPU），15GiB RAM（14GiB available），57GB 根盘/53GB 可用；Linux 5.10 / Ubuntu 22.04 LTS。
- NPU：`/dev/davinci0`、`npu-smi 25.2.0` 可见 Ascend 310B4（16GB NPU 内存，当前 907MB used；Health=Alarm 需注意）；**无 CANN/ascend-toolkit、无 torch、无 go**，因此本轮 **NPU 卸载 UNRUN**；仅作为真实 ARM64 CPU 设备验证 Go arm64 二进制/延迟/RSS（`infer/` 产物 + `results/arm64/`），不改系统。
- 用户提到 `/home/ship/AI` 不存在；实际 HOME `/home/HwHiAiUser`。

## 4. 本轮范围与红线

- 目标：大量超立方并行试吃（Go runner）找最优配置；tiny-LLM identity >80%、短对话稳定；IR/code 提升（held-out code unit-test 从 0% 提升，区分 prompt-heldout 同函数族与 function-disjoint）；记忆/压缩/执行/permute/sparse 消融成立；端侧离线/零权限/0.75GB；APK/Orange Pi 实测。
- 红线：不微调 Qwen、不打包厂商权重；端侧无 PyTorch/Python；无在线 API；不伪造；不靠固定模板/答案硬编码（RAG 仅用 train 索引、无 eval 泄漏；source scan；held-out paraphrase；no-memory/random-retrieval 对照）；H1/H2 不覆盖。
- 冻结目标：约 14:00–14:30 CST；所有未运行项写 UNRUN；独立 verify/REPORT 0 阻塞 FAIL。
## 5. H2-hotfixed2（本轮）补充

- GitHub（H2-hotfixed，非 hotfixed2）：`ship2057/Hydrogen` main `a5d5ec0`、tag `v0.2.1-h2-hotfixed` 已 push；**Release/Prerelease 未创建**（无 gh/GITHUB_TOKEN；未认证 POST 401；public GET 200/404 on tag release）；APK 未上传；说明见 `RELEASE_NOTES_HOTFIX.md`。
- 教师服务：04:34:26 停止；06:24 左右重启 PID 445174 用于 hotfixed2 数据；06:25:50 再次停止（数据冻结后；hotfixed2 中 eval refs 复用缓存 120，无新教师调用）。
- Orange Pi NPU：`sudo -n true` 需要密码（无 passwordless sudo）；无 CANN/ascend-toolkit/te/torch；npu-smi 310B4 Alarm 74°C、/dev/davinci0 + driver 存在；未改系统/未装包 → **NPU offload UNRUN**（`results/arm64/npu_check.txt`）；Orange Pi 仅作真实 aarch64 CPU 运行。
- hotfixed2 数据冻结 06:38:18Z（teacher_train 4,488/val 363/test 348/all 5,199）；v4 模型 06:46–06:53；APK 07:00:59；评测/运行时 07:09–07:10；验证 REPORT 见 `verify/REPORT.md`。
