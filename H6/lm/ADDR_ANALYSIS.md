# H6-LM v0.2：最小可寻址空间记忆的负结果

## 实现了什么
`h6_addr.py` / `train_addr.py`：
- H6-R：从 token 生成 learnable sparse write addresses（top-8）和 read query；
- H6-S：128×128 Q7 memory；write 只更新 top-8 cell；
- 多步：2 步局部邻居混合；
- 读：层级读（8 个 group 先 top-2，再 cell top-8），非 mean-pool；
- H6-O：token head；无 attention、无 KV；state 64KB。

## 结果（800KB train /160KB val，2 epochs，3 seeds）
| 模型 | 参数 | bits/byte | top1 | 训练 |
|---|---:|---:|---:|---:|
| GRU | 396,912 | **2.6107 ± 0.0058** | 53.7% | 13.2s |
| H6-LM v0.1（broadcast + mean-pool） | 395,392 | 2.6913 ± 0.0212 | 51.7% | 347.6s |
| H6-LM v0.2（最小可寻址） | 407,872 | 3.0991 ± 0.0238 | 44.7% | ~385s |

v0.2 明显差于 v0.1 和 GRU；全量 6MB 未继续跑（避免浪费 GPU）。

## 为什么这个最小版本失败
1. **写入是破坏性的**：top-8 写直接用当前 token 覆盖，没有写门、保留门、淘汰策略；记忆很快被最近的 token 覆盖。
2. **读 query 只来自当前 token**：没有 recurrent read controller/query state；无法做“先读历史再决定读什么”。
3. **地址路由不看记忆/状态**：write/read router 只看 token，不能根据已存内容规划地址；写/读地址无法学习到序列语义。
4. **稀疏 top-k 梯度弱**：路由只对 top-k 有梯度，地址探索困难；训练早期可能只学会局部覆盖。
5. **没有读出到写回的闭环**：H6-S 的 read r 只进 head，没有反馈到下一次路由/写门；无控制回路。
6. **层级读增加了稀疏 mask**：group top-2 + cell top-8 使早期可见内容更少。

## 结论
- “可寻址”本身不足以救 H6-LM；最小 v0.2 的稀疏读/写必须配合**写门/保留门、状态条件路由、recurrent read controller、读回写闭环**，否则比 mean-pool 更差。
- 这次仍不是完整目标架构；但说明“加上 address 就会好”的假设不成立。
- 当前仍不建议继续堆 v0.1/v0.2；若再做，下一版必须是控制器/门控记忆，而不是只加 top-k 地址；否则停在 H6-S 状态核。
