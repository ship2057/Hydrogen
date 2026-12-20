# Stage 0 稳定性分析（基于现有数据；204 已下线，未再跑）

## 数据状态
- 204 在 Stage 0 运行中下线；本地没有 `results_stage0.json`。以下数值取自会话中的 Stage0 日志；完整的 Stage0 JSON / overwrite kscan 未取回。
- 已取回：clean 上 H6 top2/top4 各 5 seeds；overwrite 上 H6 top2/top4 各 5 seeds；clean 上 40k/160k/400k GRU/Transformer 3 seeds；overwrite 上 40k/160k/400k GRU/Transformer 3 seeds；clean kscan top1/2/4/8；overwrite kscan 只有 top1。

## H6 稳定性（38k，256 slots）
| 配置 | clean(M=64) | overwrite(M=256) |
|---|---:|---:|
| top2 | **0.910 ± 0.035**（5 seeds） | 0.908 ± 0.161（1 seed 0.571） |
| top4 | 0.812 ± 0.042（5 seeds） | **0.929 ± 0.050**（5 seeds） |

- top2 在 clean 上最好且稳定；overwrite 有一个 seed 崩到 0.571，mean 被拉低，不能算稳定。
- top4 两个任务都稳定；overwrite 最好；clean 比 top2 低约 0.098。
- **没有单一 k 在两个任务上都最优**：top2 适合 clean，top4 适合 overwrite；需要自适应 k/控制器。

## k 扫描（38k，3 seeds）
- clean: top1 0.112，top2 0.881，top4 0.784，top8 0.695；
- overwrite: top1 0.133；top2/4/8 未取回（但 5-seed top2/top4 已说明 top4 更好且更稳）。
- top1 崩；top8 退化；top2 更适合 clean，top4 更适合 overwrite。

## 同预算/更强基线
| 任务 | 模型 | 均值 |
|---|---|---:|
| clean | H6 top2 38k | **0.910** |
| clean | GRU 40k / TF 40k | ~0.08 / 0.25 |
| clean | TF 160k | ~0.81 |
| clean | TF 400k | **0.969** |
| overwrite | H6 top4 38k | **0.929** |
| overwrite | GRU/TF 40k | ~0.08 / 0.07 |
| overwrite | GRU/TF 160k | ~0.08 / 0.07 |
| overwrite | GRU/TF 400k | ~0.10 / 0.07 |

- 同 40k 预算：H6 在两个任务都远胜 GRU/TF；
- 160k TF 在 clean 仍低于 H6 top2（0.81 vs 0.91）；
- 400k TF 在 clean 超过 H6（0.969 vs 0.910）；但 overwrite 全部 Transformer/GRU 只有 0.06–0.10，H6 0.929。
- 这说明：H6 在**覆盖/更新型 KV 记忆**上很强；在 clean 任务上 400k Transformer 更强；H6 38k 需要 scaling/机制改进才能追 clean。

## 结论
- Stage 0 部分通过：同预算优势成立；top4 稳定；地址/槽因果此前成立；
- 但 top2 overwrite 不稳定；没有单一 k；400k TF clean 超过 H6；
- 下一步应先做**自适应 k/写读门控**（控制回路），而不是继续调大 H6；
- 204 回来后需补：overwrite kscan top2/4/8、Stage0 JSON、zero-address 在 Stage0 协议的复测。
