# H6-LM v0.1 规范（端侧语言模型，非沙箱）

## 0. 目标
- H6 本体是**自回归语言模型**：token in → 固定超立方状态 → token out；无外部 LLM、无 Transformer 主链、无 KV cache。
- H6-R：字节 tokenizer/路由；H6-S：真 Q7 状态核（128 cells，7 XOR 邻居，2 步/token）；H6-O：学到的 token 输出头 + 采样。
- 不是代码修复沙箱，不是 IR 执行器；旧 H6/ir、H6/go 沙箱保留为工具/归档，不进入 LM 主链。

## 1. 结构
```text
bytes → H6-R byte tokenizer (0..255)
      → H6-S fixed state: N=128 cells × D=128; 2 local hypercube steps/token
      → H6-O learned readout: mean-pool state → LayerNorm → vocab logits → sample
```
- 每个 token 更新所有 cell：`h, mean(7 neighbors), token_emb(token), cell_pos` → MLP/GELU/LayerNorm → tanh candidate + sigmoid gate → new h。
- 状态跨 token 保留；**没有 attention，没有 KV cache**；状态大小固定：128×128×4 = 64KB（fp32）。
- 输出头是 H6 自己的可学习线性头（不是外部 LLM；与之前“H6-O 只确定性 JSON”的沙箱约束不同）。

## 2. 训练
- 字节级交叉熵（next-byte），AdamW + cosine；B=32, L=64, 2 epochs；无 teacher/LLM。
- 语料：Hydrogen 自身 docs/source 的 534 个唯一文件（约 6.0MB train / 0.84MB val；按文件拆分，去重；见 data/corpus_manifest.json）。
- 基线：uniform 8 bits/byte；additive-smoothed bigram；H6-LM。
- 指标：val loss、bits/byte、top-1；生成样本（temperature 0.8, top-k 64）。

## 3. 阶段边界（stage 1）
- 这是**最小可行语言模型**：参数约 0.4M；语料很小；目标是证明“固定超立方状态 + 无 attention/KV 的 next-token 学习”能跑通并生成，不是通用能力。
- 还没有：长上下文容量实验、与同预算 Transformer/SSM 对照、量化/Go 推理、端侧 0.75GB 部署、H6-M 检索、更多数据/参数。
- 下一步：扩参数/数据，做长上下文与固定状态容量曲线；再和同预算小 Transformer 对照；最后再做 Go/端侧。
