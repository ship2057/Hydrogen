# Hydrogen H1 — 端侧记忆增强混合生成架构设计契约（v1.1 冻结）

状态：v1.5 冻结（2026-12-18，CST）。Owner: lead。v1.0 的 8×8 单元初版因视觉过糊被弃用（归档 train_export/archive_v0_cells8）；v1.1 的 16×16 单元版在 pair/count 场景因记忆 canvas 居中重叠出现混色，v1.2 增加 **layout 头 + 布局感知记忆 canvas 放置**；v1.3 进一步将对象 RGB 预乘（premultiplied）并采用**局部稀疏超立方体布线**（仅低 2 位列/行维活跃）；v1.4 将**布线与 layout 绑定**：pair/two 布局仅用垂直局部维（q∈{4,5}/{5,6}，r=identity），避免左右对象经水平传播混色；其他布局用全部局部维。v1.5 在解码器加入**局部记忆 canvas 跳连（11 通道）**，使多对象颜色直接读取局部 canvas，而非只依赖全局上下文；架构自此冻结。最终架构以本文件为准；实现/训练/导出/推理/消融/验证均以本文件为契约，未运行项在 README 与 verify/REPORT.md 如实列出。

## 0. 定位与边界

H1 是端侧离线、可审计的混合小生成系统：**小模型配对编码器 + 向量库记忆 + 压缩层 + 超立方体执行层 + 神经解码器**。输入短中文/英文 prompt，输出 128×128 或 256×256 RGB 图像。

- 不是旧 NCA/38 标签换皮：旧 v4 是 38 标签查表 + 固定 prior + 2×2 种子 NCA；H1 是新训练的内容编码器、可学习内容寻址记忆卡、压缩上下文、超立方体执行与 patch 解码器，权重全部新训（不使用 tesseract_img 任何权重/prior/词表映射）。
- 不是通用文生图/扩散：概念词表有限（13 形状 × 10 颜色 + 功能/布局词，见 §2），支持词表内概念词的组合与同义词、短中英文 prompt；词表外概念/复杂句失败如实报。
- 端侧离线：Go 原生推理，无 `net/*`、无在线 API、无 PyTorch/Python 运行时；Android APK 零权限、无 INTERNET。
- 训练/评测可用 PyTorch、CLIP、Inception、LPIPS 等开发机工具；**不进 APK/交付运行时**。
- NPU/GPU：H1 端侧实现为 **CPU 回退**；NPU/GPU 后端（NNAPI/QNN/Vulkan/OpenCL/MNN/ORT）未实现/未运行，不宣称 Rust/Go 直接驱动 NPU。

## 1. 四层方程与数据流

### 1.0 架构配置（冻结）

| 项 | 128 | 256 |
|---|---:|---:|
| 单元网格 cells×cells | 16×16=256 | 32×32=1024 |
| 超立方体维度 D=log2(n) | 8 | 10 |
| 每单元解码 patch | 8×8 | 8×8 |
| 执行步数 T | 4 | 4 |
| 活跃超立方体维度（稀疏局部布线） | D=8 中 {0,1,4,5}（列低 2 位+行低 2 位） | D=10 中 {0,1,5,6} |
| 文本编码器 | d_model=128, 4 层, 4 头, FFN=256 | 同左 |
| 隐状态 d_h / d_key / z_dim | 48 / 64 / 256 | 同左 |
| raw_dim | 16×128 + 8×256 = 4096 | 同左 |
| 记忆槽 K / 查询槽 Q / top-k | 48 / 8 / 2 | 同左 |
| 参数量（full） | 1,922,186 | 同量级 |
| 单元 patch 解码器 hidden | 96 | 96 |

模型总参数 ~1.92M（1–10M 区间）；其中文本编码器 0.58M，L2 配对/路由/记忆键与压缩接口合计约 1.75M（含压缩 1.24M）；记忆/执行/解码约 0.17M。文本编码器本身低于 1M 下限，如实记录；四层合计处于 1–10M。

### 1.1 L2 小模型配对层（内容/条件编码与配对/路由生成）

- Tokenizer：确定性混合词表（145 token：13 形状别名、10 颜色别名、功能/模板词；中文最长匹配，英文小写/去标点/复数归一）；`L=16`，超出截断（复杂长句能力边界）；词表嵌入 `.h1m` 并在 `data/vocab.json` 留副本。
- 文本编码器 `E`：`Embedding(145,128) + pos(16,128)` → 4 层 Pre-LN Transformer（`d=128, heads=4, FFN=256`，GELU，双向注意力，pad 掩码）→ `H ∈ R^{16×128}`；注意力池化（可学习 query）→ `c ∈ R^{128}`。
- 内容查询：内容 token（shape/color 词，取前 8 个）的 `H_t` → `q_t = W_q H_t ∈ R^{64}`。
- 配对头：对每个内容 token 输出 `obj_slot ∈ {0,1}`（对象槽）与 `is_bg ∈ {0,1}`（颜色 token 是否背景色）。训练由 prompt 解析标签监督；**推理不传标签/目标/槽位索引**，仅用 prompt 文本。
- 布局头（layout head）：由条件 `c` 预测 5 类布局 `{center,left,right,pair,two}`（单对象居中/左/右、双对象、两个同对象）；训练由场景解析标签监督（CE 0.2）；推理仅由 prompt 文本预测，用于记忆 canvas 的空间放置（§1.2）。布局预测与记忆/配对/压缩/执行消融独立，在所有消融中均使用模型预测（no_memory 时 canvas 用默认值，布局无视觉作用）。
- 记忆检索（多次检索）：每个内容 token 的 `q_t` 与 48 个记忆键做余弦检索，`top-k=2`（总检索 ≤8×2=16=top-k 上限）；`w_{t,j} = softmax(cos(q_t,k_j)/0.1)`（在 top-2 上）。
- **训练/推理一致性（8 查询槽）**：raw 上下文固定使用 8 个查询槽；实际内容查询按 token 顺序占前 Q 个（Q≤8）。未使用的槽（qi≥Q）在 PyTorch 训练中取 `content_pos=0`（第一个 token 的隐藏态 `H[0]`）并执行同样的 top-k 检索，其证据进入 raw 上下文；canvas/配对/debug 只使用实际 Q 个查询。Go 推理按此精确复现（见 §3、§7）。
- 超立方体路由：由上下文 `z`（有压缩）或原始上下文 `r`（无压缩）生成每步 `(q^{(t)}, r^{(t)}) ∈ Δ^D`（维度权重+旋转权重）与每步 FiLM；**仅活跃维度集合参与 softmax**，其余维度 logits 置 -1e9（局部稀疏布线）；活跃集合由 layout 决定：pair/two → q 仅垂直局部维（128: {4,5}；256: {5,6}），r 仅 identity 维 {0}；其他布局 → q/r 均在 local_dims（128: {0,1,4,5}；256: {0,1,5,6}）。注：训练中路由熵项使活跃维度内路由收敛为低熵/近似稳定调度；内容依赖主要体现在 layout/配对/检索/条件；详见 §4 消融与 results 的 routing-collapse 诊断（如实报告，不宣称内容路由显著优于固定调度）。

### 1.2 L1 向量库记忆层

- 固定 `K=48` 槽位（分桶：0–15 形状、16–31 对象色、32–47 背景色；13 形状、10 颜色、10 背景色被使用，其余为 spare 槽，初始化为 0，训练可漂移）。**槽位顺序无答案语义；内容寻址**。
- 键：`mem.keys ∈ R^{48×64}`；值：`mem.values ∈ R^{48×4×8×8}`（通道：mask, R, G, B；8×8 低分辨率视觉记忆卡）。形状槽初始化 canonical 8×8 轮廓+中性色；颜色槽初始化对应 RGB 常量+mask=1；全部端到端可学习。
- 记忆库大小：`48×(64+256)×4 = 61,440 B`（~60 KB）。
- 内容融合：每个实际内容 token 检索 top-2 槽；`wv = Σ_j w_j·mem.values[slot_j]`（4×8×8 planar：mask 64, R 64, G 64, B 64）。按配对头：形状 token 把 `wv[0]`（mask）累加到对象槽 `obj_slot` 的 mask；颜色 token 把 `wv[1:4]`（RGB）累加到对象槽或背景（`is_bg`）。融合成 `M_canvas ∈ R^{11×8×8}`：`[obj0 R,G,B, mask, obj1 R,G,B, mask, bg R,G,B]`；默认对象 RGB=(0.08,0.08,0.08)，默认背景 RGB=(0.90,0.90,0.90)；mask=clip(Σ,0,1)，颜色=均值（无写入则默认）。
- 布局感知放置（8×8 记忆 canvas）：形状卡初始化半径 0.27×画布（8×8 中约 2.2 格）；按 layout 对对象 mask 做水平移位 `dx`：center 0；left：obj0 dx=-1；right：obj0 dx=+2；pair：obj0 dx=-1、obj1 dx=+2；two：obj0 在 dx=-1 与 dx=+2 各复制一份并相加（clip 0..1），obj1 置零。**对象 RGB 采用预乘（premultiplied）**：`obj_rgb = color × mask`（mask 外为 0），避免双对象/彩色背景的红蓝混色；背景 RGB 保持全画布。目标场景：left 中心≈0.29N、right≈0.71N、pair/count-two 中心≈0.30N/0.70N，与 dx=-1/+2 对齐。训练时 canvas 使用目标 layout + 目标配对（teacher forcing）；推理用 layout/配对预测；配对消融（no_pair/shuffled_pair/fixed_pair）只改 obj/bg 分配，不改 layout。
- 检索训练损失：`L_ret = CE(cos(q_t,K_key)/0.1, target_slot_t)`；target 仅用于训练/评测，不进推理。
- 防泄漏/内容寻址控制：一致置换槽位（键+值同步）→ 输出应一致（数值容差）；随机错槽/随机键 → 掉点；错误 prompt → 输出跟随错误 prompt；推理不接收目标/标签/槽位索引。

### 1.3 L3 压缩层

- 原始上下文 `r ∈ R^{4096}`：`flatten(H_raw)`（16×128，pad 位置置 0）+ 8 个查询槽的检索证据（每槽 4×8×8=256，未用槽按 §1.1 填充）→ `2048+2048=4096`。
- 有压缩：`z = Compress(r) = MLP(4096→256→256)`（GELU），`z ∈ R^{256}`（float32 1,024 B）；初始化/路由/FiLM/解码条件只读 `z`。
- 无压缩变体（no_comp）：无固定瓶颈；`r` 原样保留并直接由各读出器（init/route/film/dec 的线性头）读取，不形成 256 维共享摘要。
- 状态字节：压缩 = z 1,024 + canvas 2,816 = **3,840 B**；无压缩 = raw 16,384 + canvas 2,816 = **19,200 B**（每 prompt 固定，因 L=16/Q=8 固定；长 prompt 截断，超过 16 token 不扩展；MB 级以内）。
- 断压缩控制：`z=0`（broken_compress）→ 掉点；`no_comp` 用其 raw=0 等价。

### 1.4 L4 超立方体执行层

- 单元网格 `cells×cells`（128:16×16，256:32×32）；单元地址 `i` 的 D 位二进制；维度 `e` 邻居 `i xor 2^e`。
- 状态 `X ∈ R^{n×48}`；`X_0` 由 init MLP 从 `[canvas_up(cell)(11), ctx_init(48), c_init(48), coord(8)]` 得到（canvas 8×8 bilinear 上采样；coord 8 维见代码）。
- 路由表：`route` 头输出每步 `q^{(t)} ∈ Δ^D`、`r^{(t)} ∈ Δ^D`（仅在 local_dims 上非零）；有效邻域权重 `w_e^{(t)} = Σ_{d+s≡e (mod D)} q_d^{(t)} r_s^{(t)}`（循环卷积；旋转由 r 实现）。
- 执行（同步更新）：`m_i^{(t)} = W_msg (Σ_e w_e^{(t)} X_{i xor 2^e}^{(t)})`；`X_{t+1} = X_t + α·MLP( LN(X_t + m_t) ⊙ (1+γ_t) + β_t )`，`t=0..T-1`，T=4；`W_msg`/`MLP`（48→96→48）共享；`(γ_t,β_t)` 由上下文生成；`α` 可学习标量。每步 `O(n·D + n·d²)` 线性于单元数；无 n²、无历史 KV。Go 必须用 `oldX` 快照同步更新（不可原地顺序更新）。
- 消融（Go 推理干预；文档化为准；注意解码器含 canvas 跳连，因此 no_memory/random_retrieval 会直接影响解码器局部输入，no_exec 仍保留 X0 与 canvas 跳连）：
  - `no_exec`：跳过执行层（T=0，直接解码 X0）；`mlp_only`：训练变体，T 步逐单元 MLP 但 `m=0`。
  - `random_routing`：在完整 local_dims 上确定性随机 q/r（不随 layout 收窄，故 pair 会混色）；`fixed_routing`：q=onehot(local_dims[t mod 4]), r=onehot(local_dims[0])（不随 layout 收窄）；`sparse`：有效权重保留 top-2 重归一（全模型 dense over local dims；若已 one-hot 则等价）。
  - `random_retrieval`：槽替换 RNG `SplitMix64(seed ^ 0xA11CE ^ (qi*131+7))`，每查询 2 次 `next()%48`；替换后重算 cos 与 softmax(cos/0.1)；对实际 Q 与填充槽均适用。
  - `permute_memory`：`SplitMix64(seed ^ 0x5EED1234)` Fisher-Yates（i=47..1），`new[i]=old[perm[i]]`，键值一致置换。
  - `no_pair`：所有内容 token→obj0、非背景；`shuffled_pair`：实际 Q 个查询的 obj/bg 分配循环右移 1；`fixed_pair`：形状按序→obj0,obj1；颜色按序→obj0,obj1；永不为背景（固定位置规则，bg/异序模板应掉点）。
  - `broken_compress`：ctx 置零（full: z=0；no_comp: r=0）；`no_memory`：跳过检索、canvas=默认、证据=0。
  - 路由 RNG：`random_routing` 每步 `SplitMix64(seed ^ 0xBADF00D ^ (t*7919+17))` 生成 q/r 的指数随机权重并 softmax。

### 1.5 解码器与输出

- 每单元解码为 8×8 RGB patch：`D([X_T(48), coord(8), c_dec(48), ctx_dec(48), canvas_up(11)]) → 96 → 96 → 192`（GELU，sigmoid；canvas_up 为局部记忆 canvas 跳连）；按单元 row-major 拼成 `cells*8 = 128/256` 全图；无卷积后处理。PNG 为 8-bit RGBA（alpha=255，Go image/png；PIL 读为 RGB 等价）。

### 1.6 训练目标

`L = MSE + 0.2·L1 + 0.2·L_ret + 0.2·(L_pair_obj + L_pair_bg) + 0.2·L_layout + 0.001·(H(q)+H(r)+H(eff))`；AdamW(lr=1e-3, wd=0.01)，warmup 150 + cosine 到 5e-5，batch 32，128 主模型 2000 步；256 从 128 迁移（匹配形状张量）微调 75 步（batch 24；因端到端时限提前停止；val75 mse 0.01077；步数见 README）；消融训练变体 750 步（与 full@750 检查点 h1_128_full_s750 同预算比较；full 主模型 2000 步另报）。训练时 canvas 使用解析配对/layout（teacher forcing），配对/布局头用 CE 学习；推理用 argmax。Checkpoint 按验证集（held-out 组合）图像损失选择；最终指标用独立测试集。

## 2. 概念词表与数据契约

- 形状（13）：圆/圆形/圆圈 circle；圆环/环/环形 ring；方块/方形/正方形/圆角方块 square；三角/三角形 triangle；菱形/钻石 diamond；星形/星星/五角星 star；爱心/心形/心 heart；十字/叉号/叉 cross；加号/加 plus；六边形/六角形 hexagon；条纹/条带 stripes；网格/棋盘/格子 checker/checkerboard/grid；圆点/波点/点 dots。
- 颜色（10）：红/红色 red、蓝/蓝色 blue、绿/绿色 green、黄/黄色 yellow、紫/紫色 purple、橙/橙色/橘色 orange、青/青色/天蓝 cyan、粉/粉色/粉红 pink、白/白色 white、黑/黑色 black。
- 功能/布局词：在、上、的、和、与、跟、背景、左、右、中间、左边、右边、中心、大、小、一个、两个、两、有、是、图案、颜色、放、请、画、里、中、左边是、右边是；a/an/the/on/in/with/and/background/left/right/center/middle/big/large/small/two/one/of/at/to/is/are/rounded/polka/pattern/color/draw/please/there/leftmost/rightmost。
- 场景模式：单对象（可带背景色、大/小、左/右/中、两个同对象、省略颜色=默认黑）；双对象（对象 0 左、对象 1 右，可带背景色）；省略位置=居中，省略背景=浅灰默认。
- 模板：单对象 plain（{c}{s}/{c}的{s}/{c}{s}图案；en {c} {s}/a {c} {s}/the {c} {s}）、bg（{c}{s}在{bg}背景上/{bg}背景上的{c}{s}；en on/in）、size、pos、count（两个/two …s）、default（仅形状）、pair plain/bg；**held-out 模板**：单 bg 异序（在{bg}背景上有一个{c}{s}；on {bg} background, a {c} {s}；there is …）、pair 异序（左边是…右边是…；on the left is … and on the right is …）。held-out 模板只在 test 出现。
- 数据：程序化渲染（2× 超采样抗锯齿、阴影、描边、轻微背景渐变），128 与 256 同场景配对。train 6000 / val 300 / test 300 scenes；每 scene 2 prompts（zh+en）→ train 12000 / val 600 / test 600 prompts。
- 留出组合：`(shape*3+color*7)%5==0` 的 26 个 (shape,color) 组合仅出现在 val/test（train 中每个形状、每个颜色仍各自出现）；val 全部 held-out 组合；test 260/300 scenes 含 held-out 组合。test 另含 60 scenes held-out 模板、40 scenes 省略颜色（shared-label v4 对比用）、13 scenes count=2、7 left/6 right。
- 数据文件：`data/scenes_{train,val,test}.jsonl`（id,split,mode,objects,bg,size,position,count,color_omitted,heldout_pair,heldout_template,seed,is_train,targets{128,256},prompts[{lang,text,template,heldout_template,tokens,token_ids,token_targets}]）；`token_targets` 为每内容 token 的解析标签（index,text,kind,concept,slot,role,obj_slot,is_bg），仅训练/评测；`data/vocab.json`；图像 `data/images{128,256}/{train,val,test}/`。
- 提示与目标语义一致性校验（count/pair/position）已脚本检查；test bg 场景位置统一居中。

## 3. 模型文件与推理接口

- 模型文件 `*.h1m`：64B header（magic `H1M1`、version、manifest_len、vocab_len、weights_len、total_len、flags、reserved）+ manifest JSON + vocab JSON + float32 weights + 32B trailer=sha256(header||manifest||vocab||weights)。
- manifest：config、tensors[{name,shape,offset,numel}]（PyTorch 形状/行主序）、num_params、weights_sha256、vocab_sha256、state_accounting、source_checkpoint/sha/step、variant。
- 双 hash：`content_sha256`=trailer=`model_sha256`；`file_sha256`=整文件=`model_file_sha256`。selfcheck 校验 header/长度/trailer/manifest/tensor 布局/权重有限/参数数/config/vocab/内存/线程/离线。
- CLI `h1cli`：`-model <h1m> -prompt <text> -out <png> -json -debug -ablate <...> -seed <int> -selfcheck -bench -reps N -warmup N -list-vocab`。
  - 错误：空/空白 prompt、无 shape 词、无内容词、未知 ablate/flag、坏模型 → JSON `{"ok":false,"error":"..."}` exit 1，不写 PNG。词表外概念（如 猫/hello）无 shape 词被拒绝。
  - 生成 JSON 顶层：ok,prompt,tokens,size,res,variant,ablate,seed,model_sha256,model_file_sha256,model_bytes,params,state,ms_generate,ms_forward,ms_clamp,ms_png,ms_total,png_bytes,out,peak_rss_kb,vm_rss_kb,threads,gomaxprocs,process_ms；`-debug` 追加 retrieval{queries[{qi,token_index,token,q[64],top[{slot,cosine,weight}]}],count}、pairing[{token_index,token,obj_slot,obj_prob[2],is_bg,bg_prob[2]}]、layout{class,name,probs[5]}、routing{steps[{t,dim_weights,rot_weights,effective,active[2]}]}、canvas[704 planar]、canvas_sha256(float32 LE)。
  - `-selfcheck` 输出 {ok,model{path,file_sha256,content_sha256,model_sha256,model_file_sha256,bytes,model_bytes,params,variant,res,vocab_sha256,weights_sha256,tensors,config},checks[],offline,memory,threads,gomaxprocs,go_version,platform,process_ms}。
  - `-bench`：默认 prompt 红色圆形；warmup+reps；JSON {ok,prompt,size,reps,warmup,cold_first_ms,gen_ms{median,p95,mean,min,max},forward_ms,total_ms,peak_rss_kb,model_sha256,model_file_sha256,params,state,...}。
  - 确定性：同 model/prompt/ablate/seed 输出 PNG 字节一致；`-debug` 不改变生成数学与 PNG。
- **对齐目标**：Go 与 PyTorch（同步更新、8 查询槽证据、planar canvas）像素差 ≤2/255 且 >99.9% 像素 ≤1 LSB；独立验证报告实测。

## 4. 消融与评估计划

### 4.1 条件
| 编号 | 条件 | 实现 | 判据 |
|---|---|---|---|
| A0 | full | 主模型 | 基线 |
| A1 | no_mem | 训练变体（无检索/无 canvas/无配对；仅文本条件+超立方体） | 掉点 |
| A2 | no_comp | 训练变体（raw 上下文直读，无 z 瓶颈；状态 19,200B） | 质量/状态与 A0 比较 |
| A3 | mlp_only | 训练变体（无超立方体消息，仅 T 步逐单元 MLP） | 掉点 |
| A4 | no_exec | 全模型推理 T=0 | 掉点 |
| A5 | random_routing | 全模型随机路由（完整 local_dims，不随 layout 收窄） | 掉点（pair/two 混色） |
| A6 | fixed_routing | 全模型固定循环路由（完整 local_dims） | 与 A0 比较；pair/two 掉点 |
| A7 | sparse | 全模型 top-2 有效维 | 质量/延迟比较 |
| A8 | no_memory | 全模型推理断记忆 | 掉点 |
| A9 | random_retrieval | 全模型错误槽检索 | 掉点 |
| A10 | broken_compress | 全模型 z=0 | 掉点 |
| A11 | no_pair / shuffled_pair / fixed_pair | 全模型推理配对干预 | 单对象 no-pair 不崩塌/范围；双对象与 bg 掉点；fixed 位置规则在异序/双对象掉点 |
| A12 | permute_memory | 一致槽位置换 | 输出一致（数值容差） |
| A13 | wrong_prompt / random_label | 错误 prompt 对照 | 跟随错误 prompt，对预期目标变差 |
| A14 | v4 baseline | 只读 v4 CLI | 能力/CLIP/FID/属性对照 |

### 4.2 指标与协议
- 生成：对 test 600 prompts（300 scenes × zh/en）生成 128（full）与 256（full_256）；ablations 用 128 子集（默认 zh 全部 300 + en 抽样或全部，结果 README 写明）。
- 图像：MSE/PSNR/SSIM（对配对目标，仅参考；prompt→图像非唯一）、FID（InceptionV3，sz=299，pool3；主 FID=zh 300 生成 vs 300 真实目标；en 补充）、CLIPScore（中文 Chinese-CLIP，英文 OpenAI CLIP）、LPIPS-Alex（子集）、独立属性分类器（形状/对象色/背景色/数量，仅在真实训练集上训练；单对象/双对象分别统计）、prompt-following 准确率、人工盲评包（生成；独立人类盲评 UNRUN，如实标注）。
- 记忆：每内容 token top-1/top-2/top-4 检索准确率、角色混淆、每 prompt 检索次数、一致置换一致性、随机检索掉点；配对准确率（obj_slot / is_bg）。
- 压缩：状态字节、质量差（full vs no_comp vs broken_compress）。
- 执行：路由熵/活跃维/跨 prompt 偏差（collapsed 诊断）、T=0/…、random/fixed/sparse、mlp_only。
- 端侧：主机固定单线程 pinned 延迟中位/P95、峰值 RSS、模型/运行时/APK 体积、静态链接/仅需算子/裁剪说明；Android 模拟器飞行模式生成/保存/自检/bench；真机/NPU/GPU UNRUN。

### 4.3 对照 v4（只读）
- v4 仅 38 标签、32/64；H1 支持颜色/背景/双对象/大小/位置等组合与 128/256。
- 能力：v4 对“红色圆形/红色圆形在蓝色背景上/两个蓝色星形/red circle/two blue stars”等词表外输入 100% 拒绝；H1 生成并评估。
- 共享形状（12：圆/圆环/圆角方块/三角/菱形/加号/十字/六边形/爱心/条纹/网格/圆点）：同形状 prompt（省略颜色；v4 64×64 seeds 42..46；**H1-128 下采样到 64 为主**；H1-256down64 为可选、v4 compare 未运行）对 H1 真实 64 目标（默认色 test 场景 128→64）计算 FID/CLIP/属性；H1 原生 128/256 FID 另报。
- 不声称 v4 在其自身 canonical 目标 PSNR 上被超过；H1 对自身配对目标的 PSNR/SSIM 与 v4 对 canonical 的 PSNR 不可直接比较，口径明确。

## 5. 预算（目标；实测填 results）

| 项 | 目标/上限 |
|---|---|
| 文本编码器 | 1–10M 预算；设计 0.58M（低于下限，如实记录）；配对层+压缩合计 ~1.75M |
| 总参数 | ≤10M（~1.92M） |
| 模型文件 | ~7.7 MB（float32+manifest+vocab） |
| 记忆库 | ≤1 MB（61,440 B） |
| 压缩上下文 | ≤1 MB（固定 3,840 B；无压缩 19,200 B） |
| 运行时 | 静态 Go 二进制，~2.5–4 MB；**不得远大于模型** |
| APK | 两模型+运行时+Java，~20–25 MB 量级（实测） |
| 延迟 | 128 单线程目标 ≤200 ms；256 ≤800 ms（主机 CPU；实测） |

## 6. 写入范围（防冲突）

- lead：`DESIGN_H1.md`、`README.md`、`data/**`、`train_export/**`（除 `analysis/`）、`infer_go/**`、`results/**`（除 `metrics/`、`blind_pack/`、`retrieval/`）、`android/**` 集成审阅。
- eval-agent：`analysis/**`、`results/metrics/**`、`results/blind_pack/**`。
- android-agent：`android/**`。
- verifier：`verify/**`；只读其他全部；不改交付物。
- memory-agent：`memory/**`、`results/retrieval/**`。
- 所有人：不改 `tesseract_img/**` 旧产物；不改 `hydrogen_h1/` 之外目录；不伪造；未运行写 UNRUN。
