# H6-LM v0.4：隔离记忆槽 + 路由/控制器（负结果）

## 设计
`h6_slot.py`：
- H6-R：1 层 GRU controller（hidden 192），输入 token + 上一次 read；输出稀疏 write address/read query/write gate；
- H6-S：128 个 Q7 cell，每个 cell 一个隔离的 D=96 记忆槽（state 50,304 B 固定）；
- 写：top-4 稀疏地址 + sigmoid 写门/保留门（无 top-k 覆盖）；
- 2 步 Q7 邻居混合；
- 读：query 对 slots 打分，top-4 稀疏读出；
- 读反馈：本次 read 进入下一步 controller 输入（读→控制闭环）；
- H6-O：head([controller h, read])；无 attention/KV。
- 参数 382,850；state ~50KB。

## 结果（800KB/2 epochs，3 seeds）
| 模型 | 参数 | bits/byte | top1 | 训练 |
|---|---:|---:|---:|---:|
| GRU | 396,912 | **2.6107** | 53.7% | 13.2s |
| H6-LM v0.1（mean-pool） | 395,392 | 2.6913 | 51.7% | 347.6s |
| H6-LM v0.4（slot+controller） | 382,850 | **3.0144 ± 0.0161** | 46.1% | ~67s |

v0.4 比 v0.2/v0.3 好（3.099/3.059），但比 v0.1 差 0.32 bits，比 GRU 差 0.40 bits。

## 说明
- 这是第一次真正把“隔离槽 + 可学习地址 + 写门/保留 + read feedback”组合起来；仍不如简单 v0.1 与 GRU。
- 可能原因：top-4 稀疏地址梯度弱；写/读噪声；内存内容没有形成可泛化的 key-value；GRU controller 只有 1 层；Q7 均匀混合并不产生语言上有用的路由；训练 5×慢于 GRU。
- 这不能证明完整 H6 理论失败（仍无 hierarchy/H6-M/多控制器），但当前最小完整实现没有显示正信号。
- 结论：不建议继续在 H6-LM 上大投入；除非有全新的、非 top-k/非固定槽、且可解释的读写机制。
