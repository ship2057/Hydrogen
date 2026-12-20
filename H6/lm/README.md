# H6-LM v0.1 — 固定超立方状态的语言模型

这是 H6 的**语言模型分支**，不是沙箱/IR 执行器。

## 文件
- `h6lm_core.py`：H6LM 模型（Q7 超立方、无 attention/KV、2 步/token、token head、采样）。
- `train_lm.py`：next-byte 训练 + 验证 + bigram 基线 + 生成。
- `build_corpus.py`：从 Hydrogen docs/source 去重构建 byte corpus（本机）。
- `data/`、`checkpoints/`、`results/`（checkpoint/结果在 204 与本机同步）。

## 运行（204）
```bash
cd /ship-ai/Hydrogen/h6/lm
/ship-ai/comfyui/venv/bin/python train_lm.py --device cuda --epochs 2 --batch 32 --seq 64 --lr 2e-3 \
  --data-dir /ship-ai/Hydrogen/h6/lm/data --out-dir /ship-ai/Hydrogen/h6/lm
```

## 当前阶段
Stage 1：395,392 params；state 64KB fp32；6.0MB train/0.84MB val；2 epochs；val bits/byte、bigram 对照、生成样本见 `results/`。
还没有 Transformer 对照/长上下文容量/端侧 Go；先证明 H6-LM 是语言模型。

## Stage 1 结果（已跑通）
- 模型：395,392 params；H6-S Q7 128 cells × D=128；2 步/token；state 64KB fp32（fp16 32KB）；**no attention / no KV**。
- 语料：本机去重后 534 个 Hydrogen docs/source 文件，train 6.00MB / val 0.84MB；Stage 1 只用前 800KB train / 160KB val 连续子集（不是全量），2 epochs，665s（204 R9700）。
- Val：loss 1.8577，**bits/byte 2.680**，top-1 51.76%；同 train 子集的 additive bigram 基线 **4.035 bits/byte**（H6-LM 好 1.36 bits/byte）。
- 生成：temperature 0.8/top-k 64，见 `results/samples.txt`；能生成代码/文本形态，但明显是低参数/小数据下的破碎文本，不能当可用产品。
- 模型权重：`checkpoints/h6lm_v0_1.pt`；完整 metrics：`results/metrics.json`；日志：`logs_train.txt`。

## Stage 1 边界
- 还没与同预算 Transformer/SSM 对照；没有 long-context 容量曲线；没有 H6-M 检索；没有 Go/端侧量化推理。
- 目标是“H6 可以是语言模型”的第一次可复现证据；不是“已经达到可用语言模型”。
- 下一步 Stage 2：全量/更多语料 + 参数/状态容量扫描；同预算 Transformer/Mamba 对照；长上下文与固定状态容量；再决定端侧 Go 路径。

## Stage 2A：同预算 Transformer 对照 + 长上下文
- H6-LM: 395,392 params; tiny Transformer baseline: 380,288 params（2 层 d=128 ff=320，attention；仅作 baseline，不是主链）。
- 同 800KB train / 160KB val、2 epochs、batch 32/seq 64、随机起点：
  - H6-LM: val **2.6800 bits/byte**, top1 51.76%，训练 **665s**；
  - tiny Transformer: val **3.3471 bits/byte**, top1 39.05%，训练 **3.0s**。
  - → 同参数/同训练 token 下 H6-LM 的 bits/byte 好 0.667，但训练墙钟慢约 **220×**；edge/推理延迟尚未测。
- 固定状态长上下文（H6-LM，no KV；val 160KB）：L=32→512 bits/byte 2.7435→2.6800→2.6479→2.6321→**2.6241**；top1 50.67%→52.72%。没有随上下文增长出现 KV，bits 反而缓慢下降。
- Transformer baseline max_len=128；长上下文未做 KV 对照。
- 结论：H6-LM 在“同预算/同 token 数”下是一个能学的语言模型，且固定状态长上下文没有崩；但训练慢 220×，不能据此声称端侧推理更快/更强。下一步必须量化 CPU/端侧延迟与显存，并扩大数据/参数。

## Stage 2B：Go 纯推理/端侧延迟
- 导出：`H6/lm/export_go.py` → `H6/go/lm/model_h6lm.json`（8.7MB）；Go 运行时 `H6/go/lm`，CLI `H6/go/cmd/h6lm`；无 PyTorch/Python 依赖。
- 数值 parity：4 cases（8/32/64/64 bytes），PyTorch vs Go logits 最大差 **2.136e-6**，argmax 全一致；`go test ./lm` 通过。
- Go 并发：128 个 cell 更新用 goroutine 并行；同 parity 测试 24.27s → **5.67s**（8 核，约 4.3×）。
- 端侧实测（本机 8 核，单进程；不是手机/NPU）：load 238ms；生成 64 bytes 3312ms；**51.75 ms/byte（约 19 byte/s）**；最大 RSS **39.6MB**；模型 JSON 8.7MB；state 64KB 固定；无 attention/KV。
- 生成样例仍严重重复（“refiner refiner…”）：低参数/800KB/2 epochs 的 stage-1 模型，不能当可用 LM。
- 结论：Go 运行时已可独立跑、内存很小、无 KV；但当前每字节 52ms，端侧交互仍慢，且生成质量差；尚未和 Transformer 做 Go/CPU 公平延迟对照。

## Stage 0 严格 3-seed 基线（空载 GPU、同数据/步数）
| 模型 | 参数 | bits/byte（3 seeds） | top1 | loss | 训练时间 |
|---|---:|---|---:|---:|---:|
| H6-LM | 395,392 | **2.6913 ± 0.0212** | 51.72% | 1.8655 | **347.6s** |
| tiny Transformer | 380,288 | 3.3645 ± 0.0252 | 38.67% | 2.3321 | **3.03s** |
- 同 800KB train / 160KB val、2 epochs、batch 32/seq 64、同随机种子集合；H6-LM 训练时无其他 GPU 任务（Stage0 独占），Transformer 随后训练；
- H6-LM bits/byte 优 0.673，top1 高 13.05pp，但训练墙钟约 **115×**；这修正了 Stage2A 并发时的 220×。
- 仍是 tiny/未调优 Transformer baseline；GRU/SSM 对照在 Stage1 后补跑；不能据此声称通用优势。

## Stage 1 结果（全量/缩放，负结果为主）
- 全量 6MB train / 0.84MB val，1 epoch，H6 395k：**2.1181 bits/byte**，top1 59.86%，训练 **1301.5s**；
- 同数据 tiny Transformer 380k：**2.3027 bits/byte**，top1 56.63%，训练 **43.0s**（H6 好 0.185 bits，但慢 30×）；
- 同数据 **GRU 396,912**（fixed state、无 attention/KV）：**2.0330 ± 0.0097 bits/byte**，top1 61.50%，训练 **44.1s**；
  → **GRU 比 H6 好 0.085 bits，且训练快约 30×**。
- 缩放 D=256/1.413M、800KB、1 epoch：H6 **2.889** vs tiny TF D256 1.219M **3.533**；但 GRU 396k 在 800KB（2 epochs）已 **2.606**；H6 大模型仍落后。
- 结论：H6-LM 能学、能随数据改善，但当前架构没有超过同预算 GRU；对 tiny Transformer 的优势不能当成架构优势。Stage 1 质量/效率门槛未通过。
- 下一步不应继续堆 H6 当前 recurrent-summary 架构；要么改架构（空间 token cache/输出路由/训练目标），要么停止端侧 LM 路线；先把结论落盘。
