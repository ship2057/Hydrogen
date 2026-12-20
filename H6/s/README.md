# Hydrogen H6-S v0.1 — 真超立方 Q7 状态核（true hypercube state core）

> H6-S v0.1：N=128 cells，d=7，每个 cell 的邻居严格为地址 `addr XOR 2^k`（k=0..6），直径 7；**无 attention、无 KV cache、无 LLM/teacher**。数据、verifier、trainer 配方与 cell update 复用 H5-S v2，但**邻接与拓扑完全替换为真 Q7，不使用 H5 ring 邻接**。本目录自包含：`h6s_core.py`（模型/数据/verifier/execute API）、`train_h6s.py`、`eval_h6s.py`、`test_topology.py`、`summarize_h6s.py`、`test_api.py`、`execute.py`、`run_seed.sh`、`run_all.sh`。

- 本机：`/home/ship-2057/项目-未知/Hydrogen/H6/s/`
- 远端：`/ship-ai/Hydrogen/h6/s/`（主机 204，`ship@192.168.2.204`）
- 训练环境：torch 2.14.1+rocm7.2，`/ship-ai/comfyui/venv/bin/python`，单卡 AMD Radeon AI PRO R9700（`torch.cuda.device_count()` 报告 2 个设备，其中 device 1 是 CPU/iGPU，实际训练只用 device 0）。

## 0. 结论摘要

1. **真 Q7 拓扑已实现并验证**（`test_topology.py` PASS，`results/test_topology.json`）：N=128、每个 cell 度=7、对称、无自环、邻居集合恰为 `{i XOR 2^k | k=0..6}`、BFS 直径=7、平均距离=3.5、非全连接。与顺序 ring 只重合 64/128 条边，每个 cell 只含两个顺序 ring 邻居中的一个（所以不是 ring）。同 N、同度=7 的 random 7-regular 对照图直径=4。
2. **主配置**（count 用 Q7 内的 33-cell 诱导路径地址子集 "snake33" + 均匀 cell；register 用 Q3 子立方体；IR 用诱导 P4；649,473 参数；3 seeds；每 seed 20,000 steps × B=512 = 10,240,000 trajectories；评测 n=2048，eval seed 20261220）：
   - **count_char**：in-dist（len 4-20）**100.00 ± 0.00%**；held-out 长度 21-32 **99.97 ± 0.03%**；`strawberry`/`r` = **3**（3/3 seeds `verified: true`）；27/27 curated 全对。
   - **register**（8 regs mod 16，set/add/xor/sub）K=4/8/16 exact all-8：**100.00 ± 0.00 / 99.97 ± 0.06 / 99.90 ± 0.10%**。
   - **IR stack VM**（push/pop/add/sub/xor/dup/swap）K=8/16 top-of-stack：**91.96 ± 2.61 / 81.80 ± 2.78%**；all-4 stack：60.03 ± 4.32 / 46.94 ± 3.32%。
3. **与 H5-S v2 ring 已落盘 3-seed 结果基本持平**（同数据/verifier/trainer/预算/n=2048）：count_char len 21-32 99.90 ± 0.17%；register K4/8/16 100.00 / 99.90 ± 0.10 / 99.77 ± 0.15%；IR K8/16 top 91.37 ± 2.23 / 82.23 ± 3.56%；all-4 62.34 ± 1.18 / 48.54 ± 0.96%。
4. **负结果（如实保留）**：count 用 64-cell **Q6 完整子立方体** + per-cell `counter_pos`：in-dist 100%，但长度 21-32 仅 **76.71%**（1 seed；`test_api.py` 在 `'a'*24` 判为 22 而失败）；snake33 + `counter_pos` learned：**86.57%**。去掉 `counter_pos`（位置无关的均匀 cell 规则）后恢复 **99.97%**。即：Q6 子立方体上 per-cell 位置嵌入不能泛化到未训练的长度位置；在本架构中长度泛化依赖位置无关的局部规则。
5. **同度/同参数 random 图消融**（random 7-regular，N=128、度=7、649,473 参数、同预算；3 seeds）：count_char in-dist **76.58 ± 0.60%**、len 21-32 **60.95 ± 0.87%**（per-seed 75.93/77.10/76.71%），`strawberry`/`r` 仅 2/3 seeds 正确（seed1 输出 27，错），count curated 20/27、17/27、16/27；register K4/8/16 **100.00 / 99.87 ± 0.06 / 99.97 ± 0.06%**（几乎不受影响）；IR K8/16 top **88.12 ± 0.89 / 77.73 ± 0.83%**。random 图中激活区内部边数远少于 Q7（snake33 27 条且不成路径、register 1、IR 0），说明 Q7 的结构化局部连通是 count/IR 提升的来源；详见 §3.5。
6. **合规/范围**：未修改 H5、APK/EXE、H5-Code；未调用/训练任何 LLM/Transformer/teacher；未删除文件；未 poweroff。H6-S v0.1 仅验证 register/IR/count 真超立方状态核，尚未包含代码执行/AST、CRUXEval、权重导出、APK/EXE（属于后续 H6 路线）。

## 1. 架构与拓扑

### 1.1 Q7 邻接与 cell update

- 全局图：Q7，`N = 2^7 = 128`；cell `i` 的 7 个邻居为 `i XOR (1<<k)`，k=0..6。度=7、对称、无自环、直径=7、平均距离=3.5。
- cell state：D=128（fp32 名义 128×128×4 = 65,536 B = 64 KB）；MLP hidden=256。
- 每步更新（与 H5-S v2 相同的 MLP/gating 配方，只换邻接与聚合方式）：

```
msg_i   = (1/7) * Σ_{j ∈ N_Q7(i)} h_j          # 严格 7 个 Q7 邻居的均值；未激活邻居状态为 0
x_i     = [ h_i ; msg_i ; u_t ; e_i ; flags_i ] # u_t=广播输入, e_i=cell-type(+可选位置), flags=路由
hidden  = GELU(fc2(LayerNorm(GELU(fc1(x_i)))))
cand    = tanh(cand_head(hidden) + skip_h(h_i) + skip_m(msg_i) + skip_u(u_t))
gate    = sigmoid(gate_head(hidden))
h_i'    = (1-gate)*h_i + gate*cand
```

- 读出：count 用 33 个读出 cell 的 `count_head(h)`（每 cell 一个 logit，argmax=count）；register 每 cell `reg_head` 16 类；IR stack 每 cell `stack_head` 16 类（local 0 = top）；tape 辅助 `tape_head` 重建字符。
- 无 attention、无 KV cache、无全连接（除每 cell 的局部 MLP 与读出线性层外）；无 LLM/Transformer/teacher 参与。
- 初始 state：count 在 path 第 0 个 cell 放 `start_vec`；register 用 `reg_val_emb(init)`；IR 全零；其余 cell 为 0。

### 1.2 任务激活区域（地址子集/子立方体；每个 cell 在 Q7 中仍有 7 个邻居）

| 任务/区域 | 激活地址（0..127） | 数量 | 活跃子图 / 活跃度 | 说明 |
|---|---|---|---|---|
| count counter（主配置 snake33） | `[49, 33, 32, 34, 50, 54, 52, 60, 56, 24, 16, 80, 81, 65, 73, 9, 11, 43, 59, 63, 31, 30, 14, 12, 4, 5, 7, 71, 70, 66, 74, 90, 91]` | 33 | Q7 内**诱导路径**（snake-in-the-box）：32 条 XOR 边，活跃度 1,2,…,2,1 | 均匀 cell、无 counter_pos；读出=路径顺序 33 cell（count k ↔ 第 k 个） |
| count counter（Q6 消融） | 0..63 | 64 | Q6 子立方体（bit6=0），活跃度 6 | `counter_pos` learned；读出=Gray 码 33 cell `g(k)=k^(k>>1)` |
| count tape（写缓冲） | 主配置：`[0, 1, 2, 3, 6, 8, 10, 13, 15, 17, 18, 19, 20, 21, 22, 23, 25, 26, 27, 28, 29, 35, 36, 37, 38, 39, 40, 41, 42, 44, 45, 46]`；Q6：64..95 | 32 | 不 step | 每步写入 `tape_in(char_emb)`，只受 tape_head 辅助损失监督 |
| register | 96..103 | 8 | Q3 子立方体（bit6=1,b5=1,b4=0,b3=0，低 3 位=r），活跃度 3 | 8 regs，目标寄存器由 flags 的第 0 维标记 |
| IR stack | 104, 105, 107, 111 | 4 | Q3 内诱导 P4：104–105–107–111，活跃度 1,2,2,1 | local 0=104=top；`stack_pos` 区分 4 个位置 |
| scratch | 112..127 | 16 | 永不 step | 保留 |

- 关键点：每个任务的 cell 都在完整 Q7 中取 7 邻居均值；非激活邻居状态恒为 0（不 step），但邻居数仍是 7（没有改成 ring 的 2 邻居/全连接）。count 主配置的激活子图是 Q7 的 33-cell 诱导路径（snake-in-the-box），每条边都是合法的 `XOR 2^k` 边；register 是 Q3 子立方体；IR 是 Q3 内的诱导 P4。
- 为什么 count 主配置用 snake33 而不是 Q6 子立方体：见 §4 负结果。Q6 子立方体 + per-cell 位置嵌入能记住训练长度但无法泛化到 21-32；snake33 的 33-cell 诱导路径让 cell 类型均匀（无位置嵌入），局部规则与位置无关，恢复长度泛化（99.97%）。该激活区仍是 Q7 的地址子集，不是 H5 的顺序 ring 邻接。
- 状态字节：名义 65,536 B；激活状态（fp32）：counter 16,896 B（33 cells；Q6 为 32,768 B）+ tape 16,384 B（32 cells）+ register 4,096 B（8 cells）+ IR 2,048 B（4 cells）。
- 参数量：**649,473**（snake33，= H5-S v2 骨架 645,249 + 33×128 `counter_pos` 表；`counter_pos_mode=none` 时该参数表仍存在但不参与加法）；Q6 模式 **653,441**（+64×128）。H5-S v2 为 645,249。

### 1.3 数据 / verifier / trainer

- `h6s_core.py` 中的 `sample_char / sample_reg / sample_ir`、`simulate_reg / simulate_reg_ref / simulate_ir_ref` 与 H5-S v2 逐字一致（H5-S v2 的 `H5S2` 类与 ring 邻接未复用；仅复用数据/verifier/cell-update 配方/readout 配方/训练循环）。
- 训练配方与 H5-S v2 相同：4 轮 × 5000 steps × B=512 = **20,000 steps/seed = 10,240,000 trajectories/seed**（char 4,096,000；reg 4,096,000；IR 2,048,000）；task 比例 char/reg/ir = 40/40/20；AdamW lr=1e-3、wd=1e-4、β=(0.9,0.95)、cosine、warmup=300、clip=1.0；noise=0.02、u_drop=0.05、mask_drop=0.05；fail_frac=0.25、mine_n=1024、replay_cap=20000；tape_w=0.1、stack_w=0.25；bf16 autocast + gradient checkpointing。
- 课程：r0 char 4-8 / reg 1-6 / ir 4-8；r1 char 4-12 / reg 1-10 / ir 4-12；r2 char 4-16 / reg 1-14 / ir 4-16；r3 char 4-20 / reg 1-16 / ir 4-16（评测 held-out 长度 21-32 从未训练）。
- 训练耗时（单卡 R9700，含评测外的纯训练 wall time）：Q6 seed 20261219 = 1373 s；snake33+pos seed 20261219 = 932 s；主配置 snake33+uniform 3 seeds = 928 s / 935 s / 939 s。
- 评测：`eval_h6s.py` 复用 H5-S v2 的 n=2048、eval seed 20261220 与相同条件（in-dist len 4-20、len 21-32 及 per-length；register per-K 1..16 与 K4/8/16 消融；IR per-K 4..16 与 K8/16 消融；curated；batch=1 latency）。

## 2. 拓扑证明（`results/test_topology.json`）

`test_topology.py` 构造全局邻接并做 BFS/对称性/精确邻居集合检查，结果 **PASS**（本地与 204 生成的 JSON 逐字节一致）：

```
[Q7 hypercube] {'n': 128, 'degrees': [7], 'symmetric': True, 'self_loops': 0,
                'diameter': 7, 'avg_distance': 3.5, 'ring_edges_present': 64, 'complete': False}
  n_128=True  degree_all_7=True  symmetric=True  no_self_loops=True  diameter_7=True
  avg_distance_3.5=True  neighbours_exact_xor_powers_of_two=True  not_complete=True
  not_ring_degree2=True  ring_edges_not_all_present=True  each_cell_has_only_one_of_two_ring_neighbours=True
  active regions: count Q6 64 cells active-degree [6] | register Q3 8 cells active-degree [3]
                  | IR P4 4 cells active-degree [1, 2, 2, 1]
  snake33 counter subset: 33 cells, active-degree [1, 2] edges 32 induced path = True
[H5 ring] {'n': 128, 'degrees': [2], 'diameter': 64, 'avg_distance': 32.0, 'ring_edges_present': 128}
[random 7-regular] {'n': 128, 'degrees': [7], 'symmetric': True, 'self_loops': 0,
                    'diameter': 4, 'avg_distance': 2.6636962890625, 'ring_edges_present': 7, 'connected': True}
  random active-region edges: {'count_counter': 106, 'count_snake33': 27, 'register': 1, 'ir_stack': 0}
  vs hypercube: count(Q6) 192, count(snake33) 32, register 12, ir 3
PASS
```

- 证明要点：
  1. 对每个 i，`set(adj[i]) == {i XOR (1<<k) | k=0..6}` 且 `len(adj[i])==7`（脚本断言）。
  2. 对称性（`i∈adj[j] ⇔ j∈adj[i]`）、无自环、连通。
  3. 从每个顶点 BFS，最大最短路径长度 = 7（Q7 直径 = d）；平均距离 = 3.5（= d/2）。
  4. 非全连接（度 7 < 127）；非 ring（度 7≠2；顺序 ring 的 128 条边中只有 64 条恰为 XOR-1 边；每个 cell 只含其两个 ring 邻居中的一个）。
  5. 激活区校验：Q6 计数区对低 6 位封闭（Q6 子立方体）；register 对低 3 位封闭（Q3 子立方体）；IR 4 cell 的诱导子图恰有 3 条边（P4）；snake33 的 33 个 cell 之间恰有 32 条 Q7 边、非相邻 cell 之间无 XOR 边（诱导路径），且与 register/IR/tape 地址不重叠。
  6. 对照图：H5 顺序 ring（度 2、直径 64、128 条 ring 边）与 random 7-regular（seed=12345，由 Q7 做 20,000 次保度 2-edge swap 得到；度 7、对称、无自环、连通、直径 4、平均距离 2.664、非 hypercube、非 ring）。random 图中激活区内部边数显著下降：snake33 27 条（且不构成路径，活跃度分布 0..5）、register 1 条、IR 0 条（Q7 分别为 32/12/3）。
- 完整邻接表（128×7）、ring/random 对照邻接与所有 checks 在 `results/test_topology.json`；stdout 在 `results/test_topology.txt`。

## 3. 结果

评测条件：每个 checkpoint `eval_h6s.py --n 2048 --eval_seed 20261220`；3-seed 为 mean ± sample std（n=3）。H5-S v2 ring 为已落盘 `/ship-ai/Hydrogen/h5/s2/results/eval_h5s_v2.json` 的 3-seed 结果（seed 20261219/20261220/20261221）。

### 3.1 主对照表

| condition | H6 Q6-subcube (pos), 1 seed | H6 snake33 (pos), 1 seed | **H6 snake33 (uniform), 3 seeds** | H6 random 7-regular, 3 seeds | H5-S ring (saved), 3 seeds |
|---|---|---|---|---|---|
| count_char in-dist len 4-20 | 100.00 | 100.00 | **100.00 ± 0.00** | 76.58 ± 0.60 | 100.00 ± 0.00 |
| count_char len 21-32 | 76.71 | 86.57 | **99.97 ± 0.03** | 60.95 ± 0.87 | 99.90 ± 0.17 |
| register K=4 exact all-8 | 100.00 | 100.00 | **100.00 ± 0.00** | 100.00 ± 0.00 | 100.00 ± 0.00 |
| register K=8 exact all-8 | 100.00 | 99.90 | **99.97 ± 0.06** | 99.87 ± 0.06 | 99.90 ± 0.10 |
| register K=16 exact all-8 | 100.00 | 99.80 | **99.90 ± 0.10** | 99.97 ± 0.06 | 99.77 ± 0.15 |
| IR K=8 top-of-stack | 92.19 | 93.95 | **91.96 ± 2.61** | 88.12 ± 0.89 | 91.37 ± 2.23 |
| IR K=8 all-4 stack | 56.64 | 59.96 | **60.03 ± 4.32** | 50.00 ± 2.04 | 62.34 ± 1.18 |
| IR K=16 top-of-stack | 80.47 | 82.91 | **81.80 ± 2.78** | 77.73 ± 0.83 | 82.23 ± 3.56 |
| IR K=16 all-4 stack | 43.65 | 46.29 | **46.94 ± 3.32** | 39.45 ± 1.31 | 48.54 ± 0.96 |

- H6 主配置 3 seeds 的 per-seed（n=2048）：char len21-32 = 99.95 / 99.95 / 100.00；register K16 exact = 99.9 / 99.8 / 100.0；IR K16 top = 84.08 / 78.71 / 82.62。H5-S ring 3 seeds：char len21-32 = 100.00 / 99.71 / 100.00；IR K16 top = 86.33 / 80.37 / 79.98。
- 与 H5-S ring seed1（20261219）单 seed 对照：H6 主配置 seed1 vs H5-S ring seed1：char 100.00/99.95 vs 100.00/100.00；register K4/8/16 100/99.9/99.9 vs 100/100/99.9；IR K8/16 top 94.73/84.08 vs 93.95/86.33。

### 3.2 count_char 逐长度（held-out 21-32，训练从未见过）

| group | 21 | 22 | 23 | 24 | 25 | 26 | 27 | 28 | 29 | 30 | 31 | 32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H6 Q6-subcube (pos) | 91.2 | 87.9 | 84.2 | 77.1 | 76.0 | 79.5 | 75.0 | 74.8 | 72.1 | 70.3 | 72.9 | 68.6 |
| H6 snake33 (pos) | 99.8 | 100.0 | 99.8 | 99.0 | 92.6 | 91.4 | 85.0 | 82.0 | 78.1 | 73.4 | 76.2 | 70.1 |
| **H6 snake33 (uniform), 3 seeds** | 99.9 | 100.0 | 100.0 | 100.0 | 99.9 | 100.0 | 100.0 | 100.0 | 100.0 | 99.9 | 100.0 | 100.0 |
| H6 random 7-regular (3 seeds) | 71.8 | 69.3 | 67.8 | 60.5 | 58.9 | 61.1 | 58.5 | 60.0 | 58.7 | 57.9 | 57.4 | 52.9 |
| H5-S ring (saved, 3 seeds) | 100.0 | 100.0 | 100.0 | 99.9 | 100.0 | 100.0 | 100.0 | 99.9 | 99.8 | 99.8 | 99.7 | 99.6 |

### 3.3 消融（主配置 3 seeds，n=2048）

count_char（in-dist len 4-20）：

| mode | H6 snake33 (uniform) 3 seeds | H5-S ring 3 seeds |
|---|---|---|
| full | 100.00 ± 0.00 | 100.00 ± 0.00 |
| state_zero | 17.38 ± 0.00 | 17.38 ± 0.00 |
| init_zero | 8.90 ± 2.15 | 9.49 ± 1.23 |
| answer_zero | 17.38 ± 0.00 | 17.38 ± 0.00 |
| input_zero | 17.38 ± 0.00 | 15.32 ± 3.58 |
| no_neighbor | 17.85 ± 0.38 | 17.89 ± 0.37 |
| tape_zero | 100.00 ± 0.00 | 100.00 ± 0.00 |
| route_noise (u_drop 0.05 + noise 0.02) | 100.00 ± 0.00 | — |
| route_noise_strong (u_drop 0.2) | 99.79 ± 0.10 | — |

register exact all-8（3 seeds）：

| mode | K=4 | K=8 | K=16 |
|---|---|---|---|
| full | 100.00 | 99.97 | 99.85 |
| state_zero / init_zero / answer_zero | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0.02 / 0 |
| input_zero | 0.08 | 0.00 | 0.00 |
| no_neighbor | 99.98 | 99.89 | 99.64 |
| mask_off_route | 0.10 | 0.00 | 0.00 |
| route_noise | 82.93 | 70.77 | 54.79 |

IR top-of-stack（3 seeds）：

| mode | K=8 | K=16 |
|---|---|---|
| full | 91.85 | 82.24 |
| state_zero | 13.33 | 13.82 |
| init_zero | 91.85 | 82.24 |
| answer_zero | 13.33 | 13.82 |
| input_zero | 5.96 | 6.22 |
| no_neighbor | 82.68 | 72.43 |
| route_noise | 91.68 | 82.03 |

（注：消融表 full 与 §3.1 per-K 表的样本生成子种子不同，故数值略有差异；H5-S v2 同样如此。）

- register 对邻居不敏感（no_neighbor 99.6-99.98%），这与 H5-S ring 的 no_neighbor 99.98/99.93% 一致：寄存器任务主要是每 cell 自更新 + flag 选通。
- IR 依赖邻居（no_neighbor 从 91.85/82.24 降到 82.68/72.43），input_zero 降到 ~6%，与 H5-S ring 一致。
- count 依赖邻居（no_neighbor 17.85%）与输入（input_zero 17.38%）；tape_zero 仍 100%，与 H5-S 一致（计数不需要 tape 读出）。

### 3.4 其它评测（主配置）

- curated：count_char 27/27（3/3 seeds，含 `strawberry/r=3`、`strawberry/s=1`、长度 20/21/24/32 全对）；register curated 5/6、5/6、6/6；IR curated 6/7、3/7、7/7（H5-S ring 对应 register 5/6、5/6、6/6；IR 6/7、4/7、5/7）。curated 的 register/IR 未过项为个别长程序/深栈样例，非训练目标分布；如实保留。
- IR per-K（3 seeds，top / all-4）：K4 99.58 / 80.08；K6 95.70 / 67.15；K8 91.96 / 60.03；K10 89.32 / 54.36；K12 86.91 / 51.92；K14 83.24 / 51.20；K16 81.80 / 46.94。
- register per-K（3 seeds，exact all-8）：K1-6 100.00；K7 99.93；K8 99.97；K9 99.90；K10 99.93；K11 99.97；K12 99.93；K13 99.80；K14 99.80；K15 99.93；K16 99.90。
- batch=1 latency（seed1 eval，100 reps，20 warmup）：char len10 15.08 ms mean / 14.10 p50；reg K4 5.59 / 5.23 ms；IR K7 9.30 / 8.99 ms（同一 eval 脚本下 H5-S v2 为 17.23/17.04、8.15/7.39、12.32/11.40 ms；仅供参考，不同时间/负载）。
- API/契约测试：`test_api.py` 在 3 个主配置 seed 上全部通过（`strawberry/r=3`、line format、长度 24/32、`verified`、abstain、arith alias、K16 register、IR top/stack）；`execute.py --example` 三个任务全部 `verified: true`。Q6 消融 checkpoint 在 `test_api.py` 的 `'a'*24` 失败（answer 22，expected 24）——与 len21-32 76.71% 的负结果一致。

### 3.5 random 7-regular 消融（同 N=128、同度=7、同参数 649,473、同预算；snake33+uniform 主配置）

- 构造：从 Q7 出发做 20,000 次保度 2-edge swap（`graph_seed=12345`），得到 random 7-regular 简单图；全局 N=128、度=7、对称、无自环、连通、直径=4、平均距离=2.664（`results/test_topology.json`）。激活区地址与主配置完全相同（snake33 counter、register 96..103、IR 104/105/107/111、tape 缓冲）；3 个训练 seed 共用该图实例；参数 649,473、课程/预算/评测与主配置一致。
- 结果（3 seeds，n=2048）：

| condition | H6 Q7 hypercube (3 seeds) | H6 random 7-regular (3 seeds) | H5-S ring (saved, 3 seeds) |
|---|---|---|---|
| count_char in-dist len 4-20 | 100.00 ± 0.00 | 76.58 ± 0.60 | 100.00 ± 0.00 |
| count_char len 21-32 | 99.97 ± 0.03 | 60.95 ± 0.87 | 99.90 ± 0.17 |
| register K=4 exact all-8 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| register K=8 exact all-8 | 99.97 ± 0.06 | 99.87 ± 0.06 | 99.90 ± 0.10 |
| register K=16 exact all-8 | 99.90 ± 0.10 | 99.97 ± 0.06 | 99.77 ± 0.15 |
| IR K=8 top-of-stack | 91.96 ± 2.61 | 88.12 ± 0.89 | 91.37 ± 2.23 |
| IR K=8 all-4 stack | 60.03 ± 4.32 | 50.00 ± 2.04 | 62.34 ± 1.18 |
| IR K=16 top-of-stack | 81.80 ± 2.78 | 77.73 ± 0.83 | 82.23 ± 3.56 |
| IR K=16 all-4 stack | 46.94 ± 3.32 | 39.45 ± 1.31 | 48.54 ± 0.96 |

- per-seed random：count in-dist / len21-32 = 75.93/61.33、77.10/59.96、76.71/61.57；`strawberry`/`r` = 27 (verified=False)、3 (True)、3 (True)；count curated = 20/27、17/27、16/27；register K16 = 99.9/100/100；IR K16 top = 78.61/76.95/77.64。
- random 图中激活区内部边数：snake33 27 条（Q7 为 32 条诱导路径；random 中活跃度分布 0..5，不是路径）、register 1 条（Q7 为 12 条 Q3 子立方体边）、IR 0 条（Q7 为 3 条 P4 边）。
- 解读：
  - **register 几乎不受影响**（K16 99.97 vs 99.90；no_neighbor 消融 99.64）→ 寄存器靠每 cell 自更新 + flag 选通，邻居结构不重要。
  - **IR**：random 的 top（K8 88.12 / K16 77.73）≈ 主配置 no_neighbor 消融（82.68 / 72.43）一档，明显低于 Q7 full（91.96 / 81.80）；random 中 4 个栈 cell 内部 0 条边（彼此孤立），模型主要靠各 cell 自身循环状态+广播指令，all-4 从 60.03 降到 50.00（K8）。这说明 Q7 的 P4 边贡献了约 +3.8/+4.1 个点 top 与 +10 个点 all-4。
  - **count**：random 图中 33-cell 激活区只有 27 条随机边且不构成路径，in-dist 76.58%（per-seed 75.9-77.1%），len21-32 60.95%（52.9-71.8%），`strawberry/r` 在 seed1 输出 27；主配置 no_neighbor 17.85%、init_zero 8.90%。random 结果介于 no_neighbor 与 Q7 full 之间，说明 33-cell 诱导路径是 Q7 拓扑带来的关键结构；random 图无法提供同等的局部路径/子立方体结构。random count ablations（3 seeds）：full 76.58 / init_zero 51.25 / state_zero 17.38 / input_zero 15.51 / no_neighbor 19.34 / tape_zero 76.58。
- 训练耗时（random，单卡）：1008.6 s / 945.9 s / 1433.0 s（第 3 个 seed 期间 204 上 GPU 负载较高）。

## 4. 限制与负结果

1. **Q6 完整子立方体计数失败（负结果）**：64-cell Q6 子立方体 + per-cell `counter_pos` 在 in-dist 达到 100%，但 len 21-32 仅 76.71%（单 seed），test_api 在 `'a'*24` 失败。原因：per-cell 位置嵌入让每个位置有独立参数，训练只覆盖长度 ≤20 的位置，长度 21-32 的输出位置未经训练；另外 Q6 的 Gray 读出路径存在弦边串扰。该设计作为消融/负结果保留在 `results/eval_h6s.json` 与 ckpt `h6s_seed20261219.pt`。
2. **snake33 + 学习位置嵌入**：in-dist 100%，len 21-32 86.57%，仍低于均匀 cell 的 99.97%。说明位置嵌入本身不是问题（in-dist 可拟合），但对长度外推不利。
3. **count 主配置的代价**：snake33 的激活子图是 Q7 的诱导路径（snake-in-the-box），每个 cell 虽仍有 7 个 Q7 邻居，但只有 2 个（端点为 1 个）是激活的，其余 5 个为 0。也就是说，count 任务利用了 Q7 能容纳 33-cell 诱导路径这一结构性质，但没有利用超立方体的高连通性；Q6 完整子立方体计数则是当前架构下的负结果。这一点在结论中明确写出，不把 snake33 说成"完整超立方计数"。
4. **register/IR 的活跃子图**：register 用 Q3 子立方体（活跃度 3），IR 用诱导 P4（活跃度 1/2）。IR 的 4-cell 栈状态精确率有限：all-4 仅 60.03%（K8）/46.94%（K16），top-of-stack 91.96%/81.80%；这是 4-cell 栈容量与 1-hop 均值聚合的限制，与 H5-S ring 相近（62.34%/48.54%）。
5. **random 图消融**：random 7-regular 图在全局上同 N/同度，但激活区内部边数远少于 Q7（snake33 27 vs 32 且不成路径、register 1 vs 12、IR 0 vs 3）；实测 count in-dist 76.58%、len21-32 60.95%，IR K8/16 top 88.12/77.73%，register 不变（99.87-100%）。与 no_neighbor 对照一致：random 图切断了 IR/计数所需的活跃区内部连通。它检验的是"结构化局部连通"是否必要，而非"同度随机图也能做到"。3 个训练 seed 共用同一个 random 图实例（graph_seed=12345）；未扫多个随机图实例。
6. **评测范围**：仅 register（8 regs mod 16，K≤16）、IR（4-deep stack，K≤16）、count_char（len≤32）；未做代码执行/AST/Python 子集执行/CRUXEval（H6 后续路线）；未做权重导出/量化/移动端/APK/EXE；未做多任务联合推理以外的代码能力。
7. **单卡与延迟**：所有训练/评测在 204 的单卡 R9700 上；batch=1 延迟只是本机测量；未测多线程/移动端/NPU。random 的 3 seeds 顺序训练，未做多种子并行吞吐对比。
8. **H5-S ring 基线来源**：使用已落盘 `eval_h5s_v2.json`（同一 204 主机、同数据/verifier/trainer/评测条件、3 seeds），本轮未重新训练 H5-S ring；H5-S v2 的 645,249 参数与本模型 649,473 参数只差 counter_pos 表。
9. **data/verifier 复用**：数据生成与 verifier 从 H5-S v2 逐字复制，未重新设计任务；因此本结果验证的是拓扑替换，而非新任务能力。

## 5. 复现与文件清单

```bash
# 在 204: /ship-ai/Hydrogen/h6/s
PY=/ship-ai/comfyui/venv/bin/python
$PY h6s_core.py --selftest                       # 数据/verifier 自检 + Q7 邻接断言
$PY test_topology.py --out results/test_topology.json   # 拓扑证明 + ring/random 对照
bash run_seed.sh 20261219 results/h6s_snake_none_seed20261219.pt 20000 logs/h6s_snake_none_seed20261219.log hypercube snake33 none
bash run_seed.sh 20261220 results/h6s_snake_none_seed20261220.pt 20000 logs/h6s_snake_none_seed20261220.log hypercube snake33 none
bash run_seed.sh 20261221 results/h6s_snake_none_seed20261221.pt 20000 logs/h6s_snake_none_seed20261221.log hypercube snake33 none
# 负结果/消融：
bash run_seed.sh 20261219 results/h6s_seed20261219.pt 20000 logs/h6s_seed20261219.log hypercube q6 learned
bash run_seed.sh 20261219 results/h6s_snake_seed20261219.pt 20000 logs/h6s_snake_seed20261219.log hypercube snake33 learned
# random 7-regular × 3 seeds（graph_seed=12345）：
bash run_seed.sh 20261219 results/h6s_random_seed20261219.pt 20000 logs/h6s_random_seed20261219.log random snake33 none
# ...
# 评测与汇总：
$PY eval_h6s.py --ckpt 'results/h6s_snake_none_seed*.pt' --out results/eval_h6s_snake_none.json --n 2048
$PY eval_h6s.py --ckpt 'results/h6s_seed*.pt' --out results/eval_h6s.json --n 2048
$PY eval_h6s.py --ckpt 'results/h6s_snake_seed*.pt' --out results/eval_h6s_snake.json --n 2048
$PY eval_h6s.py --ckpt 'results/h6s_random_seed*.pt' --out results/eval_h6s_random.json --n 2048
$PY test_api.py --ckpt results/h6s_snake_none_seed20261219.pt
$PY execute.py --ckpt results/h6s_snake_none_seed20261219.pt --example
# 本机汇总（等价于在 204 上跑 summarize_h6s.py --h5s /ship-ai/Hydrogen/h5/s2/results/eval_h5s_v2.json）：
python3 summarize_h6s.py --q6 results/eval_h6s.json --snake results/eval_h6s_snake.json \
  --snake_none results/eval_h6s_snake_none.json --random results/eval_h6s_random.json \
  --h5s '/home/ship-2057/项目-未知/Hydrogen/H5/s2/results/eval_h5s_v2.json' --out results/summary_h6s.json
```

文件：
- 代码：`h6s_core.py`、`train_h6s.py`、`eval_h6s.py`、`test_topology.py`、`summarize_h6s.py`、`test_api.py`、`execute.py`、`run_seed.sh`、`run_all.sh`
- 拓扑证据：`results/test_topology.json`、`results/test_topology.txt`
- 主配置 ckpt/train/eval：`results/h6s_snake_none_seed{20261219,20261220,20261221}.pt`、`*_train.json`、`eval_h6s_snake_none_seed*.json`、`results/eval_h6s_snake_none.json`
- 消融：`results/h6s_seed20261219.pt`（Q6）、`results/h6s_snake_seed20261219.pt`（snake33+pos）、`results/h6s_random_seed{20261219,20261220,20261221}.pt`（random 7-regular）；对应 `eval_h6s.json`、`eval_h6s_snake.json`、`eval_h6s_random.json`、`eval_h6s_random_seed*.json`
- 汇总：`results/summary_h6s.json`、`results/summary_h6s.md`（含全部 4 组 vs H5-S ring）
- API/契约证据：`results/test_api_snake_none_seed*.log`（exit=0）、`results/test_api_q6_seed20261219.log`（exit=1，`'a'*24` → 22 的负结果证据）、`results/execute_example_snake_none_seed20261219.jsonl`（3 任务 verified=true）
- 日志：`logs/h6s_snake_none_seed*.log`、`logs/h6s_seed20261219.log`、`logs/h6s_snake_seed20261219.log`、`logs/h6s_random_seed*.log`、`logs/chain_seeds.log`、`logs/supervisor_*.log`
- 早期 smoke 产物：`results/smoke.pt`、`results/smoke_random.pt`（60/30 steps 冒烟，非正式结果）

## 6. 合规声明

- 未修改 `H5/`（包括 H5-S/H5-R/H5-M/H5-O/H5-Code）、APK/EXE、`H5/archive/H5-Code-LLM`。
- 未调用/加载/训练任何 LLM、Transformer、teacher 或外部答案模型；`h6s_core.py` 仅含 embedding、局部 MLP/gating、Linear readout 与固定邻接 buffer（无 attention/KV）。
- 未删除文件；未 poweroff；204 主机保持开启。
- 所有数字来自本轮实际训练/评测输出（`results/*.json`、`logs/*.log`）；负结果（Q6 长度泛化失败、snake33+pos 外推下降、curated 未过项、random 消融）均如实记录。
