# H6-LM v0.3：参考 Tesseract W1 的固定槽势场门（负结果）

## Tesseract 里“唯一看起来成功”的是什么
- `tesseract_w` 的 **W1 稀疏势场门**：`Wsrc·h_src - Wtgt·h_tgt + Bg` → sigmoid gate；readout `Wv h_target + bv + g*(Wv h_src)`；固定副本配对 `m(i)=(i+40)%80`，新增 65 参数；masked 0.999917。
- 但 Tesseract 自己写明：**固定副本配对、k=1、读出级直通**；不是内容寻址/一般路由。N1/C1/CAM 等未通过；W1 是唯一 PASSED，但它的“成功”依赖已知副本配对。

## v0.3 实现
`h6_w1.py`：
- 固定 token→memory slot（slot=token id），不是学习 top-k；
- 读出时源 = 当前 token 的**上一次出现**的隐状态 z；
- W1 势场门：`q = Wsrc·s - Wtgt·z + Bg`，`logits = head(z) + g * Wv s`；
- 写门/保留门 `beta` 更新 slot；
- H6-S 递归 2 步不变；无 attention/KV；state 196KB；参数 395,522。

## 结果（800KB/2 epochs，3 seeds）
| 模型 | 参数 | bits/byte | top-1 |
|---|---:|---:|---:|
| GRU | 396,912 | **2.6107** | 53.7% |
| H6-LM v0.1（mean-pool） | 395,392 | 2.6913 | 51.7% |
| H6-LM v0.2（min address） | 407,872 | 3.0991 | 44.7% |
| H6-LM v0.3（W1 gate） | 395,522 | 3.0587 ± 0.0171 | 45.5% |

v0.3 比 v0.2 略好 0.04 bits，但比 v0.1 差 0.37 bits，仍远不如 GRU。

## 为什么 W1 门不能直接迁移
1. W1 的 source 是**保证存在的副本**；LM 里“当前 token 上次出现”只是同一个字节，不是同一上下文的副本，source 隐状态/下一 token 分布未必相关。
2. W1 是读出门，base B0 已经强；在 H6 base 弱、且源不一定对时，加源 logits 是噪声，base 需要额外训练去抵消。
3. W1 使用固定副本对位，未做内容匹配；LM 需要的不是“上次出现同一个字节”，而是“哪个历史上下文能预测下一个”。
4. 写门 beta 与源读取可能让源变稀疏；但我们并没有看到读门带来增益。

## 结论
- W1 的 0.9999 不是“可寻址记忆/routing 成功”，它是**固定副本配对读出级直通**；把它当 LM 的 v0.3 蓝图失败。
- v0.3 没有复现 W1 的增益；H6-LM 仍不如 v0.1，更不如 GRU。
- 若继续，必须做**内容匹配/学习式查询**，而不是固定 token 槽；但这条已偏离 W1，且 H6 当前证据不支撑端侧 LM。建议停在 H6-S 状态核。
