# H6 3D 空间 KV 记忆小任务（非 LM bits）

任务：64 个 3D 坐标槽（4×4×4）；写入 M 个（坐标→值）对；查询一个坐标，回忆值；16 类值。训练 M=8，测试 M=1..32。

架构：
- 3D 坐标是地址/布局，不是通信图；H6-S 64 个槽，槽内是 D=128 向量；
- 动态 Key-Query：query/坐标通过 coord_enc 与固定槽 key 打分，top-k 读；
- 写门/保留：top-k 写 + sigmoid 写门；
- 无固定 7 邻居平均；无 attention；无 KV。
- 当前 v0.4-minimal 未实现多步读/读→写反馈，仅写门。

结果（2000 steps，batch 64；除 topk 变体外 3 seeds）：
| 模型 | 参数 | M=1 | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| H6-SpatialKV top-1 | 38,161 | 1.0 | .639 | .424 | .331 | .263 | .182 |
| H6-SpatialKV top-4 | 38,161 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| H6-SpatialKV top-8 | 38,161 | 1.0 | .965 | .894 | .764 | .603 | .380 |
| GRU | 152,848 | 1.0 | .611 | .368 | .255 | .203 | .121 |
| Transformer (KV) | 269,840 | 1.0 | 1.0 | 1.0 | .999 | .997 | .996 |
| MeanKV（无槽） | 6,672 | 1.0 | .520 | .332 | .259 | .213 | .149 |
| H6 top-1 zero-address | 38,161 | 1.0 | .514 | .332 | .242 | .186 | .128 |
| H6 top-4 zero-address | 38,161 | 1.0 | .503 | .319 | .203 | .154 | .109 |

关键：
- H6 top-4 在 M=1..32 全部 100%，与 Transformer KV 同水平；参数仅 38k、固定 state 32KB；
- H6 top-1 只有 33.1%（M=8），top-8 反而 76.4% → 稀疏地址宽度是关键；
- 把槽 key 归零（zero address）后 top-4 从 1.0 掉到 .203（M=8）→ 3D 地址/槽是可归因的，不是摆设；
- 但 Transformer 也 100%，所以**没有“同内存下 recall 明显更好”**；H6 只证明“小参数 + 固定状态也能做到”，未证明优势。
- 任务仍是 table lookup 型；M≤32，未测干扰/长上下文/多步读写/读→写反馈。

## 扩展 benchmark（同预算、M=64/128/256、覆盖/淘汰、k 扫描、3 seeds）
任务混合：clean（M=64唯一坐标）与 overwrite（K=64 键、M=256 次写，查最新值）；训练 1200 steps。
同预算模型：H6 38,161 / GRU 39,568 / Transformer 40,048（d=64,1层,ff=160）。H6 state 256×128×4=128KB 固定；Transformer 有 KV。

结果（3 seeds；clean M=64/128/256，overwrite M=256）：
- H6 top-4：.664/.539/.382，overwrite .913；zero-address：clean64 .081 / overwrite .086
- H6 top-2：.755/.?/.446，overwrite .850（见 results_bench.json）
- H6 top-1：.167/.110/.185
- H6 top-8：.666/.364/.855
- GRU：约 .08/.06/.07，overwrite .08
- Transformer（同预算小模型）：约 .25/.19/.13，overwrite .11
- MeanKV 无槽：约 .10/.09/.07，overwrite .09

结论：
- 同参数预算下，H6 空间 KV 明显优于 GRU 和同预算 Transformer；overwrite/淘汰任务 H6 top-4 .913，baseline .08-.11；zero-address 掉到 .08 → 地址/槽因果成立。
- H6 随 M 上升（clean）从 .66 掉到 .38；固定 256 槽/干扰变强时容量/干扰是瓶颈。
- top-k 很关键：top-1 崩；top-2 适合 clean；top-4 适合 overwrite；top-8 overwrite 降到 .855。
- 这是合成空间 KV 任务，不是 LM；Transformer 是 40k 小模型；不能宣称通用优势。
- 当前只实现写门；多步读/读→写反馈仍未加入。
