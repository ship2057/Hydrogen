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
