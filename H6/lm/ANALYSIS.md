# H6-LM 为什么输给同预算 GRU / tiny Transformer

## 结果对照（全量 6MB，1 epoch；同 byte 级 next-token）
| 模型 | 参数 | state | bits/byte | top1 | 训练时间 |
|---|---:|---|---:|---:|---:|
| GRU | 396,912 | 336 floats | **2.0330** | 61.5% | **44.1s** |
| H6-LM（recurrent Q7） | 395,392 | 64KB | 2.1181 | 59.9% | 1301.5s |
| H6-SpatialCache（window 32） | 434,656 | 8KB | 2.3926 | 55.9% | 7.1s |
| tiny Transformer | 380,288 | KV grows | 2.3027 | 56.6% | 43.0s |

800KB 子集、2 epochs：H6 2.6913±0.0212；GRU 2.6107±0.0058；Spatial 3.0764（约）。

## 证据
1. **GRU 在每个位置都优于 H6**（160KB val，按 token 位置）：
   - 0-15: H6 2.407 vs GRU 2.341
   - 16-31: 2.056 vs 1.977
   - 32-47: 2.046 vs 1.954
   - 48-62: 2.031 vs 1.947
   → 不是“后面长程才崩”；H6 整体每个位置都差 0.06-0.09 bits。
2. **去掉 mean-pool 的空间 token cache 反而更差**：Spatial 8KB 窗口 32，全量 2.393；H6 recurrent 2.118；GRU 2.033。
   → “mean-pool 压信息”是问题之一，但不是唯一原因；有限窗口丢长程，纯窗口不如递归。
3. **容量不是主因**：H6 有 64KB state（16k 维），GRU 只有 336 维；H6 容量更大却更差。
4. **拓扑不是语言先验**：Q7 的 7 邻居局部均值适合 H6-S 的 count/reg/IR 状态计算；语言需要顺序/长程/可寻址读写，Q7 地址与 token 顺序不对齐，2 步/token 只传播 2 跳。
5. **读出与写入同质化**：每个 token 被广播到 128 个 cell，cell 用同一 MLP；读出是 mean-pool（对 cell 置换不变），cell_pos 只作静态输入；没有“按内容/位置读写某个 cell”的路由。GRU 直接用 168 维隐藏状态读出门，有成熟门控。
6. **训练效率/优化**：H6 每 token 2 步 × 128 cell MLP；GRU 1 次 GRU；同 token/同优化步数下 H6 慢约 30×，梯度路径更长；H6 全量 1 epoch 仍差 0.085 bits，不能归因于“还没训够”的强证据。
7. **H6 的赢面只在 tiny Transformer 上**：H6 2.118 vs TF 2.303，但 GRU 2.033 更强、更快。tiny Transformer 未调优，不能把它当 Transformer 上限。

## 结论
- **当前 H6-LM 的“广播 token + 局部邻居均值 + 全局 mean-pool”架构，不是语言模型的好 inductive bias。**
- 简单空间 token cache（有限窗口 MLP）更差；说明 H6 的递归状态比纯窗口有用，但仍不如 GRU。
- H6-S 的超立方结构对 count/IR 微任务有增益，但**尚未转化为语言建模优势**。
- 如果继续 H6-LM，必须换机制：可寻址的空间记忆 + 学习式读/写路由 + 多步/分层混合，而不是继续堆 cell 数、数据或当前 mean-pool；否则应停止 H6-LM，保留 H6-S 状态核。

## 限制
- 空间 cache 只是 W=32 窗口 MLP 简化版，不是完整可寻址超立方记忆；没有测 W=64/128、学习路由、层次记忆。
- GRU 是强 baseline；tiny Transformer 没调优；训练时间受并发/实现影响，但全量 H6 1 epoch 1301s vs GRU 44s 是明显差距。
