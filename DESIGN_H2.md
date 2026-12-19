# Hydrogen H2 — 设计说明（DESIGN_H2 v1.0，2026-12-19 冻结）

> 工作根：教师主机 `/ship-ai/Hydrogen/h2/`；本地交付镜像 `/home/ship-2057/dsh-space/tai/hydrogen_h2/`。H2 不覆盖 H1（`hydrogen_h1/`）与 `tesseract_img/`。本文件为冻结设计；最终实测数字与边界以 `README.md`、`results/eval/README.md`、`verify/REPORT.md` 为准。
> 许可证：H2 新增代码 AGPL-3.0。教师模型 Qwen4-35B-A3B（随附模型卡 `license: apache-2.0`）只作数据源，权重不进入 H2 交付、不被微调。

## 0. 目标与边界

- H2 的目标是“**可审计的端侧混合小系统**”：小 LLM 负责简单对话/意图/IR 与短代码，超立方负责记忆/压缩/局部精修与内容寻址，BM25/AST 负责 1M 级代码/文本检索；图像继续用 H1 128/256。
- H2 **不承担通用聊天/代码 SOTA**；开放域聊天外挂 llama.cpp（仅本地/离线，不随端侧包）；H2 不做在线 API、不把厂商权重打包、不把 PyTorch/Python 运行时放进端侧。
- 第一步只交付最小闭环与真实负结果；未运行项全部 UNRUN（§9），不伪造。

## 1. 总体架构

| 层 | H2 实现 | 输入/输出 | 端侧形态 |
|---|---|---|---|
| L1 记忆/索引 | BM25 倒排 + AST/符号索引 + 抽取式压缩摘要；1M token 级代码/文本 | 查询 → top-k 文档/符号/摘要 | Go `h2mem` / `h2cli -mem` |
| L2 小 LLM | 从零训练 10–50M 参数 decoder-only Transformer（BPE 分词、RMSNorm/RoPE/SwiGLU） | 对话/意图/IR JSON/短代码 token | Go `h2cli -llm`；`.h2m` |
| L3 压缩/态 | 压缩上下文 z（低维瓶颈）或原始上下文；不保存历史 KV | 文本/记忆证据 → 固定态 | Go/H1 兼容 |
| L4 超立方 | H2 修复版：16×16 单元、D=8、T=4；固定地址内容记忆；逐单元内容/布局条件路由；熵/负载均衡 | 文本+记忆 → canvas/路由 → patch 图像/隐藏态精修 | 训练在 PyTorch；端侧 Go（图像沿用 H1 Go，代码/IR 由小 LLM+超立方精修） |
| L5 头 | 图像 patch 解码（H1 保留）；代码头（IR→函数/补全/补丁）；身份/对话头（小 LLM） | 任务输出 | Go |

## 2. 超立方 H2 修复（核心研究项）

### 2.1 为什么 H1 的 `permute_memory` 不掉点
H1 的记忆读出是 `wv = Σ_j w_j · value[slot_j]`，`s_j = argmax/softmax(cos(q, key[slot_j]))`。若把键和值按同一置换 π 一起搬动（`key'[i]=key[π(i)], value'[i]=value[π(i)]`），则每个地址上的“键-值绑定”不变，top-k 与权重随之换位，加权和不变 → 输出逐字节相同。这是**纯内容寻址 + 无地址读出**的必然结果，但也意味着 H1 无法证明“记忆地址/绑定”在起作用；用户 H2 判据要求 `permute_memory` 必须掉点。

### 2.2 H2 方案：固定地址 + 内容寻址（address-conditioned content store）
- 每个槽 i 有**固定地址**：`addr_key[i]`、`addr_value[i]`（不参与 `permute_memory`；初始化来自 H1 的 canonical 形状/颜色/角色地址，训练中作为地址参数保留）。
- 记忆键/值 = 可学习内容 + 固定地址：`K[i] = K_content[i] + A_key[i]`，`V[i] = V_content[i] + A_value[i]`。
- 检索仍按 `q` 与 `K[i]` 的余弦（内容寻址）；读出为 `Σ w_i · V[i]`（地址信息进入值）。
- `permute_memory` 消融：对 **payload** `K_content/V_content` 做一致置换（保留地址行），地址-内容绑定被打断 → 读出/图像必须变化并掉点；同时报告“若连地址一起置换”的理论不变性，明确 H2 语义与 H1 不同。
- `random_retrieval`：随机槽，重新计算 cos/weights；应掉点。`no_memory`/`no_mem`：置零记忆证据/默认 canvas；应掉点。
- 目标：`permute_memory`、`random_retrieval` 均显著掉点（报告 ΔPSNR/SSIM、像素变化、槽位映射）。如果训练后 `permute_memory` 仍不掉点，则 H2 判据失败，如实记录并回退/改设计，不宣称修复。

### 2.3 路由：从“坍缩 one-hot”到“内容/布局条件 + 熵/负载均衡”
H1 路由 `route_fc2(GELU(route_fc1(ctx)))` 只依赖压缩上下文，权重在 4 个 local_dims 上 softmax 后坍缩为近似 one-hot（熵≈0），top-1 维几乎恒定，`sparse`（top-2 重归一）与 full 字节一致。H2 约束：
- 路由 logits 由 `[ctx, per-cell features, coord, layout mask]` 计算（逐单元、逐 prompt 变化）；布局条件仍保留（pair/two → 垂直维；其余 → local_dims）。
- 训练目标加 **熵下限项**（鼓励有效权重熵 ≥ 目标）与 **batch 负载均衡项**（Switch 风格：各维平均使用率接近均匀）；可加路由多样性/温度。
- 验收度量：每层/每步的有效权重熵（bits）、max prob、top-1 维跨 prompt/cell 分布、`sparse` 与 full 的像素/字节差异、`random_routing`/`fixed_routing` 掉点、`no_exec` 掉点；**必须报告实际值**，不以单个指标代替。
- `sparse`：effective top-2 重归一；必须与 full 有可测差异（目标：非字节一致且掉点或可解释），否则视为路由仍坍缩。
- 如果训练后仍坍缩，则 H2 失败如实记录；H2 不以 H1 的“路由已成立”为结论。

### 2.4 消融矩阵（H2-128；150 zh even scenes，t0000..t0298）
`full`、`no_exec`、`no_mem`、`no_comp`、`broken_compress`、`no_pair`、`shuffled_pair`、`fixed_pair`、`random_retrieval`、`permute_memory`、`sparse`、`random_routing`、`fixed_routing`；另 H1-128 基线。图像 PSNR/SSIM（H2 本地）+ LPIPS/CLIP（复用 H1 eval 缓存，复制 preds）。

## 3. 从零小 LLM（L2）

- 自研 decoder-only Transformer：BPE 4096（byte-level，从 H2 语料训练）、6 层、d_model=512、8 头、FFN=1408、RoPE、RMSNorm、SwiGLU、tied embeddings、ctx 512，约 **21.4M 参数**；随机初始化（seed 20261219），不加载/不微调 Qwen 权重。
- 训练数据：`data/teacher_{train,val,test}.jsonl`（身份/对话、IR、代码、图像条件、记忆、长上下文）+ 确定性合成 bootstrap；训练/验证/测试按 data-agent split 隔离，无测试泄漏；AGPL 数据/脚本可复现。
- 目标：简单身份/对话（Hydrogen/氢，你好/你是谁/能做什么/边界）、意图→`h2.ir.v0` JSON、IR→短 Python 函数/补全/补丁。**不承担全量通用聊天/代码生成**。
- 第二个变体：相同小 LLM + 紧凑超立方 token 精修（T=4，内容路由 + 熵/负载均衡）；`no_exec`(T=0)/`random_routing` 消融；比较代码/IR 指标是否掉点；负结果如实写。
- 导出 `.h2m`：magic+version、manifest（config/tokenizer/merges）、float32（可选 int8）权重、sha256 trailer；Python 参考 `infer_ref.py`；Go 推理由 android-agent 实现并做 token/logit 对齐。

## 4. 代码 / 图像执行

- 代码：IR→短 Python 函数/补全/补丁；`data/code_eval_tasks.jsonl`（≥100 held-out，entrypoint+unit tests）；`python3 -m py_compile` 编译率 + 单测通过率；比较 `tiny_llm` baseline vs `tiny_llm_hypercube` vs `teacher_qwen4`（只读参考，不交付）；**断超立方必须掉点**，否则如实记录。
- 图像：H1 128/256 保留（H2 不替换 256）；H2-128 超立方修复实验；tiny SR 为可选/本阶段 UNRUN。
- 1M 上下文：不保存历史 KV；BM25/AST/压缩摘要检索；报告 hit@k、延迟、压缩损失。
- 端侧预算：目标总 ~0.75 GB；H2 小 LLM 只占小头（float32 21.4M≈86 MB；int8 约 21 MB），超立方/记忆/压缩/索引占大头；H1 模型 7.7 MB + Go runtime 2.2 MB；最终以 `results/runtime` 实测为准。

## 5. 记忆层（L1）

- BM25：Go 标准库倒排索引；0 外部依赖；同义词/小写/空白标准化；`h2mem` build/query JSON。
- AST/符号：Go `go/parser`（.go 文件函数/类型/方法）；Python 用 `ast`/正则提取 def/class/import；文件/符号路由；AST 命中单独报告。
- 压缩：抽取式摘要（BM25/符号关键句）+ 压缩索引；检索在 raw 与 compressed 上分别跑；报压缩比、hit@k、延迟。
- 语料：data-agent 的 1M token 代码/文本 + memory-agent 确定性合成语料（已知 query→doc 真值）；不混测试泄漏；来源记录。
- 目标：查询 p50/p95 ms 级（对照 H1 3 ms 基线）；hit@1/5/10；索引字节；无标签泄漏（查询/文档文本 only）。

## 6. 教师数据与合规

- 数据：`data/teacher_{train,val,test}.jsonl`（≥1,000 行；目标 1.2–2k），字段 `id, task, prompt, teacher_response, license_tag, source, split, meta`；任务覆盖身份/对话、IR、代码、图像/记忆条件、长上下文；去重/过滤；seed 与命令保留。
- 合规：`compliance/TEACHER_LICENSE.md` 记录 Qwen4-35B-A3B 模型卡 `apache-2.0`、教师仅用于生成训练数据、权重不打包/不微调；`compliance/SOURCES.jsonl` 逐条来源/许可；H2 交付内**不得出现 Qwen 权重/GGUF**（`models/` 只有 tinyllm/hypercube）；生成不调用外部 API；llama.cpp MIT / ROCm 记录。
- 端侧：只含自研权重与 H1 权重；无 PyTorch/Python 运行时；无在线 API。

## 7. 端侧 Go 运行时

- `h2cli`（Go 1.22，stdlib）：`-selfcheck`、`-llm-model tinyllm.h2m -prompt ... -json`、`-mem-index ... -query ... -topk k -json`；可选 `-image-model h1_128.h1m` 调用 H1 图像引擎（H1 256 保留 H1）。
- Linux 静态 x86_64；Android x86_64/arm64 PIE（NDK，仅 H1 经验；arm64 CGO=0）；零权限/无 INTERNET；不打包 Python/torch。
- 证据：`go list -deps` 无 net、`ldd` 静态、`strace` 无网络 syscall、体积/RSS/延迟；如未构建 APK/未跑真机 → UNRUN。

## 8. 评测协议

- 身份/简单对话：准确率 + 边界/拒绝；IR：JSON 合法率、schema 字段、intent 准确率；代码：编译率 + 单测通过率（n、split 明确）；图像：PSNR/SSIM + LPIPS-Alex + CLIPScore（zh/en；H1 cache 口径）；检索：hit@1/5/10、p50/p95、索引大小；端侧：体积、RSS、prefill/decode ms、无网络。
- 基线：`tiny_llm`、`tiny_llm_hypercube`、`tiny_llm_no_exec`、`teacher_qwen4`（只读参考）、`h1_128`（图像基线）。
- 统计：n、seed、subset、UNRUN 均逐行记录；不伪造/不外推；小 n 明确声明。

## 9. UNRUN / 边界（随实验更新）

- 350 t/s 教师吞吐、MTP/speculative、长上下文 >2048/槽、通用聊天/代码 SOTA、画质 SOTA、真实手机/能效、H2 APK 若未构建、256 超立方修复（仅 128 实验）、tiny SR、多 seed/超参、1M 端侧冷启动/内存峰值（按实测）。

## 10. 最终实现与结果核对（v1.0，2026-12-19 03:40Z 冻结）

| 设计项 | 最终实现/实测 | 状态 |
|---|---|---|
| 环境 | R9700 32.6GB/ROCm 7.2.1；llama.cpp e922afc6e；llama-server 自建；Qwen4-35B-A3B UD-IQ2_M；pp512 3267.62 t/s、tg128 77.44 t/s（125 目标未达；350 UNRUN） | PASS-with-UNRUN |
| 教师数据 | all_plus_fallback 1,118 = 988 teacher + 130 fallback；train 832/val 43/test 113；identity 216/IR 302/code 304/image 60/memory 49/long 57；eval identity 29、IR 50、code_eval 120、code_train_synth 212、retrieval 100；compliance apache-2.0/无权重 | PASS（main<1k 已披露） |
| 小 LLM | 从零 21,371,392 backbone（6L/512d/8h/FFN1408/ctx512/BPE4096，seed 20261219，2800 步）；+86,529 refiner（T=4）；3 个 .h2m：base 3a5e94af、hc fae2793c、hc_rand 9ac69dca；clean data train 5,127/val 412/test 477（0 重叠） | PASS（能力弱：code 单测 0%） |
| 超立方 H2-128 | fixed-address content store；permute_memory −3.27 dB/0 相同；sparse 104/150 不同/−0.157；r2 cell_nonmajority 0.617/0.529/0.627、6 维、ent 0.767/1.025/1.086 nats；random_routing −1.18、fixed −3.40、cell_shuffled −0.354；full 18.211 vs H1 18.144（LPIPS 0.4469 vs 0.4482；CLIP 0.4213 vs 0.4204） | PASS（prompt-ctx 弱；增益 modest） |
| 图像 | H1 128/256 保留；H2-128 r2 19+ 消融；H2 256/SR UNRUN；端侧仍用 H1 Go；H2 图像 FID UNRUN | PASS/部分 UNRUN |
| 代码 | code_eval 120（57 fn+63 patch，575 测试）；tiny compile 14.17/26.67/10.0%，单测 0% all；teacher 100%/98.33%，reference 100%/100%；断超立方 compile −16.67pp | PARTIAL（单测 0%） |
| 记忆 | 4,228 docs/1,050,764 h2tok；raw hit@1/5/10 47.86/72.14/78.33，summary 60.48@5；AST symbol 62.61%；warm p50 1.02ms/cold 52.8ms；data_agent 100q raw 91/97/97；无泄漏/确定性修复；teacher QA UNRUN | PASS（长上下文/事实弱） |
| 端侧 | h2cli 3.14MB（6f9720d0）；Android x86 3.47MB/arm64 3.47MB；APK 106,272,148 B e9638943 零权限；模拟器 selfcheck 25/25 + 6/6 用例 host 一致；Go↔Py ≤1.7e-5；发货集 111.8MB/全产物 304.14MB；无 Python/PyTorch | PASS（真机/arm64 运行 UNRUN） |
| 验证 | verify/REPORT：PASS-with-qualifiers，0 阻塞 FAIL；11 gates；G3/G4b partial；数据污染/APK 陈旧已发现并修复；旧 H1/tesseract 未改 | PASS-with-qualifiers |

**结论**：H2 第一阶段达到“可审计的端侧混合小系统”闭环：教师数据/合规、从零小 LLM、超立方三硬伤（permute/sparse/routing）、BM25/AST 1M 记忆、Go 端侧/零权限 APK、图像 H1 保留与 H2 修复实验、独立验证全部有真实产物；明确不足为题：小 LLM 能力远低于教师、代码单测 0%、身份/IR 质量有限、超立方与 H2-H1 图像增益 modest、记忆长上下文/压缩弱、教师 125 t/s 未达。未运行项见 README §10 与 REPORT §13，不粉饰。
