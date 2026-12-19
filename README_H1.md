# Hydrogen（氢）H1 — 端侧离线记忆增强混合生成系统

> 工作区：`/home/ship-2057/dsh-space/tai/hydrogen_h1/`。旧 `tesseract_img` v1–v4 全部原样保留、未覆盖（独立快照校验，见 `verify/REPORT.md`）。
> 状态：H1 交付（2026-12-18/19 CST）。本 README 所有数字来自 `results/`、`verify/`、`android/` 的实测产物；未运行项在 §9 明列。

## 0. TL;DR

- **H1 = 小模型配对编码器 + 48 槽内容寻址记忆 + 压缩上下文 + 布局条件局部超立方体执行 + patch 解码器**；短中文/英文 prompt → 128×128 或 256×256 小图，纯 Go 端侧离线推理。
- **128 主模型**：`h1_128.h1m` 7,706,355 B / 1,922,186 参数 / 状态 3,840 B（压缩）或 19,200 B（无压缩）/ 记忆库 61,440 B；文本编码器 0.56M 参数；四层合计 1.92M。
- **256 模型**：`h1_256.h1m` 7,714,607 B / 1,924,250 参数；从 128 迁移 75 步（提前停止）。
- **运行时**：`h1cli-linux-amd64` 2,228,376 B（静态、stripped、无 net）；Android x86_64 2,435,384 B / arm64 2,490,689 B；**运行时/模型 = 0.289**（运行时远小于模型）。
- **Android APK**：`android/dist/hydrogen-h1-debug.apk` 20,444,363 B / sha256 `4c8cfc79…1a70`；零权限、无 INTERNET；飞行模式模拟器测试（见 §6）。
- **独立重放**：Go 对 PyTorch 参考 + 独立 NumPy 重放；128 最终模型 87 open prompts 100% 像素 ≤1 LSB（11/3,440,640 像素差 1 LSB，PSNR min 95.05 dB）；600 test 与消融重放见 `verify/REPORT.md`。
- **关键结论（含负结果）**：记忆/配对/压缩/执行层消融见 §5；**超立方体执行层（断执行）明显掉点**；**随机路由仅小幅掉点**、路由表在活跃维内坍缩为稳定调度（内容依赖由 layout/配对/检索承担）——如实报告，不宣称内容路由成立；记忆与压缩消融成立；V4 对照与 FID/CLIP/属性/盲评口径见 §5。

## 1. 定位与边界

- 目标：端侧离线、可审计的“多次文本记忆 + 长上下文低成本 + 内容驱动配对 + 小图生成”混合小系统；不是通用文生图/扩散/大模型。
- **不做/不支持**：开放域任意中文/英文理解、复杂句/多对象(>2)/关系/否定/程度、词表外概念、3 个及以上对象、精确几何布局学习、透明 alpha、任意分辨率、语种扩展；复杂/不支持案例失败如实报（§5.5）。
- 文本能力边界：词表内 13 形状 + 10 颜色 + 功能/布局词（145 token）的任意短组合与同义词、中英双语；prompt >16 token 截断；未见概念/词表外字符 → UNK/拒绝（无 shape 词）。
- 端侧离线：Go 标准库；无 `net/*`、无在线 API、无 PyTorch/Python 运行时；Android 零权限。训练/评测用的 PyTorch、CLIP、Inception、LPIPS 仅在开发机，不进 APK。
- NPU/GPU：H1 端侧实现为 **CPU 回退**；NNAPI/QNN/Vulkan/OpenCL/MNN/ORT 后端未实现/未运行；不宣称 Go/Rust 直接驱动 NPU。

## 2. 四层架构（冻结 v1.5；完整方程见 [DESIGN_H1.md](DESIGN_H1.md)）

| 层 | 实现 | 关键设计 |
|---|---|---|
| L2 小模型配对层 | 4 层 Pre-LN Transformer（d=128, 4 头, FFN=256，文本编码器 0.56M 参数）+ 内容查询头 + 配对头（obj_slot / is_bg）+ layout 头（center/left/right/pair/two）+ 路由/FiLM | 替换固定配对/38 标签查表/离散哈希；推理只用 prompt 文本，不接收标签/目标/槽位索引 |
| L1 向量库记忆层 | 48 固定槽（形状 0–15 / 对象色 16–31 / 背景色 32–47），键 48×64，值 48×4×8×8 视觉记忆卡（mask,R,G,B）；每内容 token top-k=2（总 ≤16）余弦检索 | 内容寻址；一致槽位置换不变；键/值可学习；记忆卡初始化 canonical 轮廓/颜色，训练微调 |
| L3 压缩层 | 原始上下文 r=flatten(H_raw)(16×128=2048)+8 查询槽证据(8×256=2048)=4096 → MLP 4096→256→256 → z(1,024 B) | 压缩态 3,840 B（含 8×8×11 canvas 2,816 B）；无压缩变体直读 raw（19,200 B）；固定 8 查询槽（未用槽取 H[0] 证据，训练/推理一致） |
| L4 超立方体执行层 | 16×16（128）/ 32×32（256）单元；D=8/10；T=4；d_h=48；局部稀疏布线：普通布局 local_dims={0,1,4,5}/{0,1,5,6}，pair/two 布局仅垂直维 {4,5}/{5,6}+identity；循环卷积路由 w_e；同步更新 | O(n·k) 线性；无 n²/历史 KV；解码器带 11 通道局部记忆 canvas 跳连；预乘对象 RGB；layout 感知位移/复制 |
| 解码 | 每单元 8×8 RGB patch：`[X_T(48), coord(8), c_dec(48), ctx_dec(48), canvas_up(11)] → 96 → 96 → 192`；无卷积后处理 | 128=16×16×8×8；256=32×32×8×8 |

**参数量分解（128）**：文本编码器 559,168；pair/layout 1,161；记忆 15,360；压缩 1,114,624；init/route/film 157,904；超立方体 11,761；解码器 62,208；合计 **1,922,186**（256 为 1,924,250，路由输出维 D 8→10）。

**状态字节**：记忆 61,440 B；压缩上下文 3,840 B（z 1,024 + canvas 2,816）；无压缩 19,200 B；执行状态 X 49,152 B（128）/196,608 B（256）；均 MB 级以内。

## 3. 数据与训练（`train_export/`、`data/`）

- **数据**：程序化合成 128+256 成对场景（2× 超采样抗锯齿、阴影、描边、渐变背景）；13 形状 × 10 颜色；train 6000 / val 300 / test 300 scenes，每 scene 中英 2 prompts → 12000/600/600 prompts。
- **留出**：26 个 `(shape*3+color*7)%5==0` 的 (shape,color) 组合仅出现在 val/test（每个形状/颜色在 train 仍各自出现）；val 全部 held-out 组合；test 260/300 含 held-out 组合；test 另含 60 scenes held-out 模板（bg 异序 / pair 异序）、40 scenes 省略颜色（v4 对比用）、13 scenes count=2、13 scenes left/right。
- **实际训练预算**：128 主模型 2000 步（batch 32，AdamW lr 1e-3→5e-5，warmup 150，CPU 6 线程，~16.3 min）；256 从 128 迁移 75 步（计划 150，因总时限提前停止；val75 mse 0.01077）；消融变体 750 步（与 `full_s750` 同预算）；`no_comp` 模型 8,654,297 B / 2,159,242 参数。
- **验证集（held-out 组合）**：128 best@2000 val MSE 0.00933 / L1 0.03914；检索 top-1/top-2 1.00；配对 obj/bg 1.00；layout 1.00。256 best@75 val MSE 0.01077 / L1 0.04561。
- **损失**：MSE + 0.2·L1 + 0.2·检索 CE + 0.2·(pair obj+bg CE) + 0.2·layout CE + 0.001·路由熵。训练时 canvas 用目标 layout/配对（teacher forcing）；推理用预测。
- **复现**：见 `train_export/README.md`；日志 `results/runs/h1_*`；checkpoint `train_export/checkpoints/`。

## 4. 端侧推理壳（`infer_go/`；Go 1.22，无 CGO Linux/arm64）

- **CLI**：`h1cli -model <h1m> -prompt <text> -out <png> [-json] [-debug] [-ablate ...] [-selfcheck] [-bench] [-list-vocab]`；错误 JSON + exit 1、不写 PNG；`-debug` 不改变 PNG/数值。
- **模型文件**：`.h1m` = 64B header + manifest JSON + vocab JSON + float32 weights + 32B SHA256 trailer；双 hash（file/content）；selfcheck 14 项（header/双 hash/tensor 布局（full 101 / no_comp 97）/权重有限/参数数/config/vocab/内存/线程/离线）。
- **离线**：`go list -deps` 72 包、0 个 `net/*`；Linux 二进制静态 stripped；`strace -f -e trace=network` 生成/自检 0 AF_INET/AF_INET6 socket/connect/bind/listen（`results/offline/`）。
- **自检**：128/256 均 `ok=true`（14/14）。**复现**：`infer_go/README.md`；重建 `bash infer_go/scripts/build.sh`。

## 5. 结果

### 5.1 主结果（test；128 n=600 prompts / 256 n=600；指标口径见 `results/metrics/README.md`）

| tag | n | PSNR | SSIM | 备注 |
|---|---:|---:|---:|---|
| `full` (128) | 600 | 18.65 | 0.696 | 主模型；zh 18.09 / en 19.21 |
| `full_256` | 600 | 18.33 | 0.779 | 256；SSIM 高于 128 因更平滑，PSNR 略低 |
| `full_sub150` | 150 | 18.14 | 0.681 | full 在 150 zh 子集（公平对比用） |
| `full_s750` | 150 | 17.20 | 0.660 | 750 步同预算检查点 |

- 配对目标 PSNR 仅作参考（prompt→图像非唯一，布局/抖动/细节有自由度）；prompt 跟随/属性/CLIP/FID 见下。
- FID/CLIP/LPIPS 与 v4 对照：详见 `results/metrics/README.md` 与 `results/metrics/{main,fid,clip,lpips,attr,image_metrics,v4_compare,v4_capability,v4_fid,v4_clip,v4_attr}.csv`；口径与 caveat 以该 README 为准。

**128 主表（test；n=600 = 300 scenes × zh/en）**：

| 指标 | 数值 | 说明 |
|---|---:|---|
| PSNR / SSIM（对配对目标） | **18.65 dB / 0.696** | 128；同子集 150 zh = 18.14 / 0.681 |
| 256（n=600） | **18.33 dB / 0.779** | 256；75 步迁移微调 |
| FID（InceptionV3 pool3；越低越好） | **full_128 zh 256.76 / en 257.93 / all 255.17**；**full_256 zh 296.67 / en 299.50 / all 295.30** | 300v300（all 600v600）；真实 split-half 基线 42.05/46.08 → H1 分布仍远（图像软/糊）；小样本描述性；见 results/metrics/README |
| CLIPScore（zh Chinese-CLIP / en OpenAI CLIP） | **zh 1.0449（n=300）/ en 0.7001（n=300）** | 2.5·max(cos,0)；full_256：1.0361 / 0.6969；不同编码器不可横向比较；CLIP 对模糊/配对不敏感（见下） |
| LPIPS-Alex（配对，越低越好） | **full 0.4385（n=600）/ full_256 0.4065（n=600）** | 3,900/3,900 行 ok；full_s750 0.4916；sub150 0.4482；消融见下 |

**独立属性分类器**（仅用真实 train 集训练；真实 test 目标上准确率：单对象 shape 98%、color 100%、bg 100%、count 100% — 分类器本身可用；生成图上的低分反映 H1 画质/细节边界，也含锐利训练域→模糊生成域的 domain gap）：

| tag | n | shape 单对象 | color 单对象 | bg | count | pair-any shape | pair-any color |
|---|---:|---:|---:|---:|---:|---:|---:|
| `full` (128) | 600 | 50.0% | 81.0% | 88.2% | 90.0% | 38% | 60% |
| `full_256` | 600 | 43.3% | 74.8% | 86.7% | 91.5% | 37% | 53.5% |
| `full_s750` | 150 | 39.0% | 61.0% | 83.3% | 82.0% | 32% | 46% |
| `full_sub150` | 150 | 42.0% | 81.0% | 85.3% | 82.0% | 36% | 60% |
| `permute_memory` | 150 | 42.0% | 81.0% | 85.3% | 82.0% | 36% | 60% |
| `no_mem` | 150 | 8.0% | 30.0% | 60.7% | 69.3% | 16% | 16% |
| `no_comp` | 150 | 36.0% | 67.0% | 78.7% | 86.7% | 42% | 34% |
| `mlp_only` | 150 | 34.0% | 50.0% | 83.3% | 89.3% | 22% | 44% |
| `no_exec` | 150 | 7.0% | 44.0% | 82.7% | 71.3% | 12% | 32% |
| `no_memory` | 150 | 5.0% | 9.0% | 64.7% | 69.3% | 10% | 24% |
| `random_retrieval` | 150 | 8.0% | 26.0% | 48.0% | 72.7% | 26% | 30% |

**128 单对象每形状准确率（`full`，n=400 单对象提示）**：triangle 95%、square 94%、ring 82%、heart 80%、cross 75%、circle 75%、plus 55%、diamond 41%、star 38%、hexagon 17%、dots 10%、stripes 8%、checker 0%。

> 诚实结论：H1 对**简单几何形状 + 颜色 + 背景 + 单对象布局**有效；对**高频纹理（checker/stripes/dots）与复杂轮廓（hexagon/star/diamond）分辨率不足**（16×16 单元 + 8×8 patch 解码器）；256 因 75 步微调，shape/color 略低于 128。属性分类器在真实目标上 98–100%，因此低分不是分类器坏，而是生成图确实糊/纹理丢失，另含锐利域→模糊域 domain gap。

### 5.2 消融（128；150 zh prompts，每 2 个 test scene 取 1；`full_sub150` 为全模型同子集；`full_s750` 为 750 步同预算检查点）

| 条件 | 类型 | n | 图像 PSNR dB | ΔPSNR vs full(同子集) | ΔPSNR vs full_s750(同预算) | 关键观察 |
|---|---|---:|---:|---:|---:|---|
| `full` (2000 步) | 主模型 | 600 | 18.65 | — | — | 参考；同子集 `full_sub150` = 18.14 |
| `full_s750` | 750 步检查点 | 150 | 17.20 | −0.94 | 0.00 | 预算增益 +0.94 dB |
| `no_mem` | 训练变体（无检索/canvas/pair） | 150 | 14.26 | −3.89 | −2.94 | 记忆层必需 |
| `no_comp` | 训练变体（raw 直读，无 z；状态 19,200 B / 5×） | 150 | 16.42 | −1.73 | −0.78 | 压缩不仅省状态，同预算下还更好 |
| `mlp_only` | 训练变体（无超立方体消息） | 150 | 16.73 | −1.42 | −0.47 | 执行层消息有效（各类别均降） |
| `no_mem_broken_compress` | no_mem + z=0（2×2 无记忆无压缩） | 150 | 13.39 | −4.76 | −3.81 | 2×2 最差格 |
| `no_comp_no_memory` | no_comp + 断记忆 | 150 | 11.75 | −6.39 | −5.45 | 文本条件无法独立支撑 |
| `no_exec` | 推理 T=0（解码 X0） | 150 | 14.12 | −4.02 | −3.08 | 执行层明显有效 |
| `random_routing` | 随机 cell 配对 + 随机 q/r | 150 | 17.49 | −0.65 | +0.29 | 掉点但幅度中等（pair −0.96 / count2 −1.68） |
| `fixed_routing` | 全局固定循环维（t mod D） | 150 | 17.81 | −0.33 | +0.61 | 小幅掉点；pair −0.37 |
| `sparse` | effective top-2 重归一 | 150 | 18.14 | 0.00 | +0.94 | 与 full 等价（路由近 one-hot） |
| `no_memory` | 推理断记忆（canvas 默认、证据=0） | 150 | 12.42 | −5.73 | −4.78 | 掉点最大组之一 |
| `random_retrieval` | 随机槽（重算 cos/weights） | 150 | 11.76 | −6.38 | −5.44 | 检索内容关键；top1 93.9%→0.67% |
| `broken_compress` | z=0 | 150 | 11.84 | −6.31 | −5.36 | 压缩上下文关键 |
| `no_pair` | 全部→obj0、非背景 | 150 | 17.10 | −1.04 | −0.10 | pair −2.68 / bg −0.49；单对象类别 0 变化 |
| `shuffled_pair` | 查询配对循环右移 1 | 150 | 17.36 | −0.79 | +0.16 | pair −1.91；单对象类别 0 变化 |
| `fixed_pair` | 形状/颜色按序配对、永不为背景 | 150 | 17.72 | −0.42 | +0.52 | bg −0.77 / pair −0.58；单对象 0 变化 |
| `permute_memory` | 键/值一致槽位置换 | 150 | 18.14 | 0.00 | +0.94 | 150/150 PNG 字节完全一致（内容寻址） |

> 分类型 PSNR（150 zh；bg=45, pair=50, count2=7, plain=16, pos=5, size=7, default=20）：full `bg 17.48 / pair 17.40 / count2 18.79 / plain 21.35`；no_pair `bg 16.99 / pair 14.72`；shuffled_pair `bg 16.98 / pair 15.49`；fixed_pair `bg 16.71 / pair 16.82`；随机路由 `pair 16.44 / count2 17.11`；no_exec `pair 14.30 / plain 16.10`；no_mem `bg 12.47 / plain 18.23`；no_comp `bg 14.43 / pair 15.58 / plain 21.03`；mlp_only `pair 15.67 / bg 15.59`。

> 注：1) `full` 600 与 150 子集口径不同（18.65 vs 18.14），同子集比较看 `full_sub150` 与 Δ 列；2) 训练变体 750 步 vs `full_s750` 同预算；3) `random_routing`/`fixed_routing` 的 q/r 用完整 local_dims（不随 layout 收窄），故 pair 掉点更明显；`sparse` 在 full 上因 effective 近 one-hot 等价；4) 单对象无 bg 下 `no_pair`/`shuffled_pair` 不崩塌，双对象/背景明确掉点，符合范围声明。

**读法（如实）**：
- **记忆**：`no_mem` 训练变体 / `no_memory` 推理断记忆 / `random_retrieval` 均明显掉点；一致置换 `permute_memory` 输出一致 → 内容寻址成立，无槽位/答案索引泄漏。
- **压缩**：`no_comp` 训练变体保留质量（与 full 接近，状态 19,200 B vs 3,840 B，5× 更大）；`broken_compress` 明显掉点 → 压缩上下文承载有效条件。
- **执行层**：`no_exec`（T=0）明显掉点；`mlp_only`（训练变体、无超立方体消息）掉点；**`random_routing` 仅小幅掉点、`fixed_routing` 接近 full、`sparse` 与 full 等价** → 执行层作为残差精修是有效的，但路由表在活跃维内坍缩为稳定调度、内容条件性弱；按“只在 fixed 高不算路由成立”的标准，**不宣称内容路由成立**；内容驱动的配对/layout 由 L2 头承担。
- **配对/layout**：`no_pair` 在双对象/bg 明显掉点；`shuffled_pair` 双对象明显掉点；`fixed_pair` 在 bg/异序掉点；单对象无 bg 下 `no_pair`/`shuffled_pair` 不崩塌（范围声明）；layout 头准确率 1.00，held-out 异序 bg 模板有 layout 误判（§5.5）。
- 训练变体 750 步 vs full 2000 步：同预算 `full_s750` 行给出公平参照；超出 750 步的 full 增益见两行差异。

### 5.3 记忆 / 检索 / 压缩 / 执行诊断

- **检索准确率**（600 test prompts → 1,790 内容查询 / 3,580 次 top-2 检索；独立余弦复算 max diff 9e-8，槽位 0 失配）：

| 角色 | n | top-1 | top-2 | top-4 |
|---|---:|---:|---:|---:|
| shape | 800 | 100.00% | 100.00% | 100.00% |
| objcolor | 720 | 98.47% | 100.00% | 100.00% |
| bgcolor | 270 | 85.19% | 97.78% | 100.00% |
| **合计** | **1790** | **97.15%** | **99.66%** | **100.00%** |

- **配对（推理预测 vs 解析标签）**：obj_slot 89.74%（1,520）；is_bg 95.05%（990）；role 97.26%；exact 89.05%。按角色：shape obj 89.0%；objcolor obj 90.6% / is_bg 98.75%；bgcolor is_bg 85.19%（与检索 bgcolor top-1 同源，bgcolor 易被 objcolor 槽吸引）。
- **内容寻址/置换**：`permute_memory` 150/150 PNG 字节完全一致；查询槽位全部改变（445/445）但权重/余弦/canvas 完全一致（max diff 0）；一致映射 `SplitMix64(seed^0x5EED1234)` 复现 445/445。
- **断检索**：`random_retrieval` 槽位 100% 改变、cos/weights 独立复算一致；检索 top-1 93.93%→0.67%、top-2 99.33%→1.80%；图像 PSNR 18.14→11.76（−6.38 dB）；canvas 150/150 改变。
- **压缩状态**：600 test prompts 全部 `compressed=3,840 B / raw=19,200 B / memory=61,440 B`（固定，不随 Q 增长）；`no_comp` 为 19,200/19,200/61,440；`no_mem` memory=0；L=8/16 一致，>16 token 截断（L32 例截到 16 token）；逻辑（未填充）raw 随 token 数增长（L8 8,960 B → L16 19,200 B），压缩态恒 3,840 B。
- **执行/路由诊断**：q/r 权重按 layout 条件化（pair/two → q 仅垂直维 {4,5}、r={0}；其他 → local_dims {0,1,4,5}），有效权重与循环卷积一致（max diff 6e-8）；**effective 权重坍缩为近似 prompt 无关的 one-hot**（跨 prompt max dev 9.2e-4，eff_max≈1，eff_second≈1e-6，active top-1 恒定）；q/r 有布局差异但未转化为有效布线差异 → **内容路由未成立（负结果）**；执行层作用主要来自残差精修（no_exec −4.02 dB / mlp_only 同预算 −0.47 dB）。
- **防泄漏**：推理 API 只接收 prompt 文本；Go 源码不读 target/label/answer-index；600 debug 中无目标路径/标签字段；重复 prompt 对照（同文本不同目标）输出一致；错误 prompt 对照随 prompt 变化；权重/词表/tokenizer 独立复算；`leakage_audit.verdict=PASS`。
- 证据：`results/retrieval/{retrieval_accuracy,role_confusion,pairing_accuracy,pairing_role_confusion,pairing_is_bg_confusion,slot_permutation,ablation_retrieval_drop,ablation_image_metrics,state_accounting}.csv`、`retrieval_audit_summary.json`、`README.md`；独立实现/单测见 `memory/`（53 单测通过）。

### 5.4 对照 v4（只读；v4 仅 38 标签、32/64、查表+prior NCA）

| 对照项 | v4（只读基线） | H1 | 结论 |
|---|---|---|---|
| 开放短 prompt 能力（18 探针：颜色/背景/双对象/位置/英文组合/计数） | **0/18 接受**（全部 `unknown label` 拒绝；38 标签封闭词表；英文仅 canonical shape 别名可解析，如 `circle`） | **18/18 接受**（颜色/背景/双对象/位置/英文组合/计数；部分画质弱/失败见 §5.5） | H1 覆盖 v4 不能处理的开放短组合；能力范围明显更宽 |
| 共享 12 形状（圆/圆环/方块/三角/菱形/加号/十字/六边形/爱心/条纹/网格/圆点；zh+en 24 prompts） | 24/24 可解析；5 seeds(42–46) → 60 图；zh/en 同 canonical 同 seed 60/60 字节一致 | 24/24 可生成（H1-128 颜色省略 canonical 提示；H1-128down64 24 图） | 双方均可生成；v4 是 38 标签 canonical 查表+prior NCA，H1 是开放短 prompt 生成 |
| FID vs real64_shared39（39 张 H1 真实 64 目标；v4 60 图 vs H1down64 24/78 图；真实 split-half 59.62） | **331.22**（5 seeds；seed42 仅 349.61） | **385.17**（canonical 24 图；小样本奇异协方差 `LinAlgWarning`）/ 374.68（test preds 78 图） | **该口径 v4 更低/更好**；H1 在共享标签保真度上不优于 v4（图软/糊）；n 小、非等样本，仅描述性 |
| FID vs real64_default40（40 张省略颜色真实目标） | 330.15 | —（H1down64 未对 default40 单独算） | 同量级；v4 分布与 H1 真实目标不匹配 |
| H1 原生 FID（自身真实分布） | — | 128 255.17（600v600；zh 256.76/en 257.93）；256 295.30（zh 296.67/en 299.50）；真实 split-half 42.05/46.08 | H1 输出分布仍远离真实目标；FID 对模糊/小样本敏感（`mlp_only` 238 反而低于 full 257，故 FID 不作唯一排序） |
| CLIPScore 共享提示对照 | canonical 24 图：**0.8327**；colour-omitted test prompts（n=51）：0.8491 | canonical 24 图：**0.7991**（down64 0.7896）；test prompts（n=80）：0.7836 | **v4 更高/更好**（v4 为对应 canonical 目标精修，H1 为开放提示）；n 不同仅描述 |
| 属性分类（共享形状/颜色/bg/count） | canonical：shape 58.33%（n=24；颜色/bg/count 不适用，v4 输出为彩色非 default 目标）；test prompts：shape 70.59%（n=51） | canonical：shape 58.33%、color 100%、bg 100%、count 100%（n=24，default 目标）；test prompts：shape 55.0%、color 100%、bg 100%、count 100%（n=80） | canonical shape 打平；test prompts shape 上 v4 更高；颜色/bg/count 因目标为默认色/默认背景，H1 100% 不构成优势（v4 体系无 default 概念） |
| 结论 | 在自身 38 canonical 目标上清晰、可复现（v4 原报告自报：32×32 PSNR 28.30 dB / 64×64 PSNR 32.44 dB；只读引用、未重跑训练）；对颜色/背景/双对象/位置/计数/128/256 无能力；英文仅 canonical shape 别名 | 开放短组合、双语、背景/位置/双对象/计数、128/256；但图像软/糊、纹理与复杂轮廓弱、pair 保真度低 | **H1 在“能力范围/开放提示/分辨率”上明显优于 v4；在“共享标签逐图保真度/FID”上不优于 v4**。不声称 H1 在 v4 自身 canonical 目标 PSNR 上胜出；两者定位不同，按实际能力与局限报告 |

口径：v4 对颜色/背景/双对象/风格等词表外 prompt 100% 拒绝；共享形状（12）在 64×64 下比较 CLIP/FID/属性；H1 128 下采样 64 为主（256down64 未运行）；v4 在其自身 38 canonical 目标上的 PSNR 优势不直接可比，未声称被超过。

### 5.5 定性、支持范围与失败案例（`results/qualitative/`、`results/grids/`、`results/metrics/blind_pack/` 或 `results/blind_pack/`）

- **探针集**：22 条（18 接受 + 4 拒绝；`results/qualitative/summary.csv` + PNG/JSON）。
- **可用（目视/调试/属性）**：单对象简单形状+颜色（红圆/红圆/红色圆圈/大绿方块/小黄爱心/蓝圆环在右边/大红圆在左边）；背景色（红色圆形在蓝色背景上；英文 a red circle on a blue background；on green background, a red heart）；数量（两个蓝色星形 / two blue stars → 两个蓝团）；双对象颜色分离（红色圆形和蓝色三角 → 左红右蓝团；英文同；形状/边界仍弱）；layout 头在大多数标准模板上 1.00（中心/左/右/pair/two）。
- **明确失败/边界（如实）**：
  1. **held-out 异序 bg 模板（语言相关）**：中文措辞（`在{bg}背景上有一个…` / `在{bg}背景上放一个…`）**40/40 失败**：bgcolor 检索全部被当作 objcolor、is_bg=false，layout 33/40 误判 pair、7/40 center（`在蓝色背景上有一个红色圆形` 即此例）；**英文同义措辞（`on {bg} background, a …` / `there is a … on {bg} background`）40/40 正确**（bgcolor→bg 槽、is_bg=true、layout center）。全测试集 40 个 bgcolor top-1 错误与 40 个 is_bg 错误全部来自这 40 条中文 held-out 措辞。
  2. **pair 异序模板（中英均失败）** `左边是绿色方块右边是紫色圆环` / `on the left is ... and on the right is ...`：20 场景 × 中英 = 40 prompts；zh PSNR 8.76 dB（20 prompts）、en 10.38（20）、合计 9.57（even-zh 10 prompts = 9.22）；形状 obj_slot 错误：en 29/40、zh 20/40；objcolor obj_slot 错误 en 24/40、zh 4/40。
  3. **3 对象** `红色圆形和蓝色三角和绿色方块`：仅 pair 布局（2 对象），第 3 个被忽略/混入；不支持。
  4. **关系/组合** `红色圆形在蓝色背景的左边`：layout 判 left 但 bg+position 组合未训练，背景/位置错误；不支持。
  5. **高频纹理/复杂形状**：checker/stripes/dots/hexagon/star/diamond 等细节丢失（见 §5.1 属性表）；256 更弱。
  6. 词表外概念/复杂句/否定/程度/多语言：拒绝或失败；不宣称开放域理解。
- 样本：`results/qualitative/*.png`、`results/samples/qa/qualitative_grid.png`；目标对照网格 `results/grids/{full_128_zh,full_128_en,full_256_zh}.png`。
- **人工盲评**：UNRUN（无独立人类评审；已由 eval-agent 生成盲评包/匿名 A/B 表/评分模板，见 `results/metrics/README.md` 与 `results/blind_pack/` 或 `results/metrics/blind_pack/`）。

### 5.6 人工盲评

- **人工盲评：UNRUN**。已由 eval-agent 生成盲评包（匿名 A/B、prompt/target/generated、隐藏 key、空白评分模板）于 `results/blind_pack/`（或 `results/metrics/blind_pack/`；以 `results/metrics/README.md` 为准）；**没有独立人类评审，也没有伪造评分**。
- 代理指标：FID/CLIPScore/LPIPS-Alex/独立属性分类器 + 单人（开发者/AI）目视 QA（§5.5、`results/grids/`）；这些不能替代人类盲评，报告口径已明确区分。

### 5.7 延迟、内存与体积（实测；非能效结论）

**主机 CPU 单线程（`taskset -c 0`、`GOMAXPROCS=1`；2026-12-18 23:19–23:20 CST；共享主机 loadavg 10.3→13.4，非安静主机，仅量级参考）**：

| 配置 | gen 中位 | gen p95 | forward 中位 | total 中位 | cold_first | bench 峰值 RSS | 模型/运行线程 |
|---|---:|---:|---:|---:|---:|---:|---|
| 128 full | **125.04 ms** | 148.49 | 124.87 | 137.73 | 135.78 | 37,288 KB | 7.71 MB / 3 threads |
| 256 full | **454.99 ms** | 509.43 | 454.25 | 507.28 | 484.33 | 39,216 KB | 7.71 MB / 3 threads |
| 128 no_exec | 65.24 ms | 88.11 | 65.09 | 76.62 | 96.26 | 38,608 KB | 消融参考 |
| 128 random_routing | 139.20 ms | 189.31 | 139.01 | 154.04 | 142.06 | 37,916 KB | 消融参考 |
| 128 fixed_routing | 120.65 ms | 149.19 | 120.42 | 133.43 | 105.73 | 37,500 KB | 消融参考 |
| 128 sparse | 143.09 ms | 170.95 | 142.77 | 158.10 | 161.92 | 38,148 KB | 消融参考 |
| 128 no_memory | 126.32 ms | 154.37 | 126.21 | 135.75 | 166.59 | 36,876 KB | 消融参考 |
| 128 broken_compress | 127.79 ms | 143.24 | 127.60 | 136.78 | 111.31 | 37,432 KB | 消融参考 |
| 128 no_pair | 131.03 ms | 159.59 | 130.87 | 152.30 | 145.57 | 38,080 KB | 消融参考 |
| 128 random_retrieval | 136.29 ms | 148.12 | 136.17 | 146.41 | 167.81 | 37,284 KB | 消融参考 |

- 定义：`gen` = tokenize+forward+clamp；`forward` = Forward 内部（tokenize+网络+解码+clamp）；`total` = gen+PNG 编码。`-bench` 每 rep 独立；`cold_first` 为首个 warmup 调用。峰值 RSS 为 Go 进程 VmHWM（含模型 7.7MB + Go 运行时/缓冲；非 Java UI 进程）。
- 128 主模型约 0.13 s、256 约 0.45 s；`no_exec` 约 65 ms（但掉点 4.0 dB）；消融间差异含负载噪声，不作精细结论。更安静主机/真机延迟未运行；真实 Android 延迟见 §6。

**体积（实测）**：

| 项 | 字节 | 说明 |
|---|---:|---|
| h1_128.h1m | 7,706,355 | 1,922,186 参数 + manifest 8,292 B + vocab 9,031 B + 64B header + 32B trailer |
| h1_256.h1m | 7,714,607 | 1,924,250 参数 |
| variants（full_s750/no_mem/no_comp/mlp_only） | 7,706,364 / 7,706,365 / 8,654,297 / 7,706,371 | no_comp 2,159,242 参数（raw 读出器更大） |
| h1cli-linux-amd64 | 2,228,376 | 静态 stripped ELF；**0.289× 模型** |
| h1cli-android-x86_64 / arm64 | 2,435,384 / 2,490,689 | PIE（x86_64 NDK cgo；arm64 CGO=0），无 glibc |
| hydrogen-h1-debug.apk | 20,444,363 | sha256 `4c8cfc79…1a70`；含 2 模型 15.42 MB + 2 ABI 原生库 4.93 MB + dex/资源/签名 |
| 记忆库 | 61,440 | 48×(64+256)×4 B |
| 压缩上下文 / 无压缩 | 3,840 / 19,200 | z 1,024 + canvas 2,816 / raw 16,384 + canvas 2,816 |

- **运行时/模型红线**：Linux 运行时 2.23 MB = 0.289× 单模型（7.71 MB）；Android 单 ABI 原生库 2.44–2.49 MB；APK 主体是两套 float32 模型（15.42 MB），**运行时远小于模型**。
- **裁剪/静态链接/仅所需算子**：Go 仅导入推理所需标准库（`go list -deps` 72 包、无 net、无 CGO Linux/arm64）；`-trimpath -ldflags='-s -w'` 静态 stripped；无 Python/PyTorch/LibTorch；算子集固定且最小（Embedding/Linear/LayerNorm/GELU/softmax/attention/LayerNorm+MLP/超立方体索引/sigmoid/PNG）。可选进一步裁剪（未实测，不作为已交付）：模型 float16/int8 量化（预计 7.7→3.9/1.9 MB，需 Go 半精度/量化算子与精度复核）；单 ABI APK 拆分（去掉 arm64 或 x86_64 之一，估计省 ~2.4 MB）；按需裁剪词表/形状（会损失能力）。
- 离线证据：`results/offline/`（go deps 无 net、静态 ELF、strace 生成 0 网络 syscall）；Android 证据见 §6。

## 6. Android APK（`android/`；详见 `android/README.md`）

| 项 | 实测 |
|---|---|
| APK | `android/dist/hydrogen-h1-debug.apk`，**20,444,363 B（19.50 MB）**，sha256 `4c8cfc799f6a3279dc8ed7d1d40c001a1f61868d5c6022ec58c34b39681e1a70` |
| 包名/版本/SDK | `org.hydrogen.h1` / Hydrogen H1 / versionCode 1, versionName 1.0-h1 / minSdk 26, targetSdk 34 / x86_64 AVD |
| 权限/网络 | **0 权限**（manifest 无 `<uses-permission>`；无 INTERNET）；设备 `dumpsys` 无 `android.permission.*`；无网络 API 引用（仅 MediaStore `android/net/Uri`）；`go list -deps` 无 net |
| 签名 | debug keystore（新 H1 调试密钥，非 release），`CN=Hydrogen H1 Debug`，cert SHA-256 `c2f5cbbb…9e57`；apksigner v2+v3 通过；zipalign 通过；`debuggable=true` |
| 资产/原生库 | assets `h1_128.h1m`/`h1_256.h1m`/`manifest.json` 与 `infer_go/models/` 字节一致；`libh1.so` x86_64 2,435,384 B（`91b318ad…`，NDK cgo PIE）与 arm64 2,490,689 B（`e47d36fa…`，CGO=0 PIE）与 `infer_go/bin/h1cli-android-*` 字节一致；均 `PT_INTERP=/system/bin/linker64`、不链 glibc；arm64 仅静态校验/打包，**未运行** |
| 静态检查 | 独立 `verify_static.py` **75/75 PASS**；verifier 独立 APK 审计 0 issue |
| 模拟器环境 | 无头 AVD `tesseract_api34`（Android 14/API 34/x86_64，2 vCPU/3GB，swiftshader，KVM）；**飞行模式**：`airplane_mode_on=1`、`Active default network: none`、wifi disabled、ping 8.8.8.8/1.1.1.1 失败；先断网再安装/生成 |
| 端到端测试 | 设备+证据核验总 **PASS=269 / FAIL=0 / UNRUN=5**；`verify_evidence.py` **PASS=233 / 0 / 5**；9 个 autorun（128 zh/en、128 bg、256 zh/en、无 `-debug`、未知 猫/hello、空 prompt）、bench 128/256、UI 流程（8 chips → 生成 → 保存 → 重新自检 → 基准） |
| 生成/保存对拍 | 6/6 成功生成 PNG 与冻结 host CLI **字节一致**；`-debug` 与无 `-debug` 字节一致；设备 debug JSON == host debug JSON；`猫`/`hello`/空 prompt 错误文本与 host 一致、不写 PNG；保存到 MediaStore `Pictures/HydrogenH1` 与生成图字节一致；自动保存/按钮保存同 sha |
| 自检 | 40/40（native 28/28 + app 12/12）；`assets_verified=True`、`offline_all_models=True`；两模型 file/content hash/params 与 manifest 一致 |
| 设备延迟（模拟器，主机高负载，仅量级） | 128 红色圆形 264.69 ms / 26,264 kB；128 red circle 176.44 ms；128 bg 194.98 ms；256 bg 594.33 ms / 34,968 kB；256 two blue stars 794.61 ms / 35,188 kB；冷启动首帧 2,947 ms、selfcheck 完成 4,040 ms |
| 设备 bench | 128 中位 217.10 ms / p95 256.37 / RSS 39,452 kB；256 中位 556.07 ms / p95 648.80 / RSS 39,276 kB（reps 15/5，共享主机负载下） |
| 截图/证据 | 23 张截图 `android/screenshots/`；`android/test_results/{summary.json,checks.json,CLI_CROSSCHECK.tsv,apk_case_table.csv,run_*,bench_*,ui_chip_flow}`；`android/logs/`（含断网、权限、哈希、selfcheck、设备/主机 bench、logcat） |
| 后端 | **CPU 回退**（Go 原生）；NPU/GPU/NNAPI/QNN/Vulkan/OpenCL/MNN/ORT **未实现/未运行** |
| UNRUN | 真机、arm64 运行时、API 26–33、release/R8/Play、MediaStore API<29、能耗/热/电池、真实手机延迟 |

- 说明：构建期间新增 `layout` 到 `last_run` 并修复 `verify_evidence.py` 的初始化顺序 bug 后重建 APK（同 20,444,363 B，hash `4c8cfc79…` 取代 23:08 的 `d03525e0…`）；最终模拟器 run 使用 `4c8cfc79…`，`checks` 独立重跑（不重跑设备，原始设备证据未变）；`emulator_test_final.log` 末尾为 `PASS=269 FAIL=0 UNRUN=5`。
- 复现：`cd android && ./scripts/build_apk.sh && ./scripts/run_emulator_test.sh`；详见 `android/README.md`。

## 7. 独立验证与旧产物保全（`verify/REPORT.md`）

- **独立验证结论：PASS — 无阻塞 FAIL、无未解决阻塞**（`verify/REPORT.md`，verifier 独立实现；验证期 21:15–23:55 CST）。
- **旧工作区保全**：`tesseract_img/**` 与全部旧顶层文件 25,836 文件 + 2 symlink 字节不变（changed=0/removed=0/added=0）；期间 eval-agent v4 探针曾误写 11 个默认 `-out` PNG 到 `tesseract_img/`，已全部删除并恢复（+11/−11 瞬态在 REPORT §1 记录）；最终校验通过。
- **模型结构**：6 个模型（128/256/4 变体）header/trailer/file SHA、manifest、101/97 tensor 布局、权重有限性、参数数、vocab/state 全部 0 issue；本地模型 hash 与 README/Android/verify 一致。
- **独立重放（独立 NumPy 参考 vs Go CLI）**：128 open 87 prompts、128 test 200、256 60、11 消融×2 seeds×14 prompts：**最坏 1 LSB；100.000% 像素 ≤1 LSB；0 像素 >1 LSB；PSNR ≥92 dB**；tokens/检索槽/配对/layout/路由/canvas/state 全部匹配（浮点差 ≤4.4e-7）。
- **内容寻址/防泄漏**：一致槽位置换 150/150 PNG 字节一致；随机槽/打乱键掉 ~7 dB；错误 prompt 跟随错误 prompt 100%；推理 flags/源码/strace/依赖无 target/label/slot/answer 输入。
- **CSV/指标复算**：3,900 行 image_metrics（MSE/PSNR/SSIM）、3,900 行 attr 独立复算一致；FID/CLIP/LPIPS/v4 对照独立审计（见 REPORT §7–§8 与 `results/metrics/README.md`）；消融表、检索表复算一致。
- **Android**：APK 静态 0 issue（零权限/无 INTERNET/v2+v3 debug 签名/资产与库字节一致/PIE/无网络 API）；模拟器证据独立复验（device PNG vs host CLI 字节一致、保存 MediaStore、自检、bench、截图、飞行模式网络断开）。细节见 `verify/REPORT.md` §10 与 `android/README.md`。
- **负结果/质量 caveat 被独立确认**：图像小、软/模糊；单对象 shape 50%、pair-any 38%；pair 异序模板失败；bgcolor pairing 85.19%；256 仅 75 步；路由坍缩、random routing 仅 −0.65 dB（执行层主要靠残差；不宣称内容路由）。
- UNRUN：真机、arm64 运行（仅打包静态校验）、API 26–33、release、NPU/GPU、人工盲评、H1-256down64 v4 对照、移动端能效/延迟、多 seed/超参/更大模型；完整列表见 REPORT §13。
- 验证脚本/原始证据：`verify/scripts/`、`verify/out/`、`verify/old_snapshot/`；复现 `bash verify/verify.sh`。

## 8. 复现命令（摘要）

```bash
cd /home/ship-2057/dsh-space/tai/hydrogen_h1
# 数据（图像已生成；完整重建约 15 min）与前缀校验
cd train_export && python3 datagen.py --out ../data --train-n 6000 --val-n 300 --test-n 300 --workers 6 && cd ..
# 训练/导出（实际运行配置见 train_export/README.md 与 results/runs/*.log）
bash infer_go/scripts/build.sh
./infer_go/bin/h1cli-linux-amd64 -model infer_go/models/h1_128.h1m -selfcheck -json
./infer_go/bin/h1cli-linux-amd64 -model infer_go/models/h1_128.h1m -prompt '红色圆形在蓝色背景上' -out out.png -json -debug
# 预测/消融/指标
bash scripts/gen_preds_passA.sh && bash scripts/gen_preds_passB.sh
nice -n 19 python3 analysis/run_eval.py --threads 4
bash scripts/offline_check.sh && bash scripts/host_bench.sh && python3 scripts/sizes_csv.py
# Android
(cd android && ./scripts/build_apk.sh && ./scripts/run_emulator_test.sh)
# 独立验证
bash verify/verify.sh
```

## 9. 未运行 / 边界（如实；完整见 `verify/REPORT.md` 与各 README）

- 真实 Android 手机（arm64/x86_64）未运行；arm64 仅静态打包/校验；API 26–33、release/R8/Play、MediaStore API<29、能效/热/电池未运行；Android 延迟来自共享主机模拟器，仅量级参考。
- NPU/GPU 后端未实现/未运行；仅 CPU 回退；未测能效。
- 人工盲评未运行（已生成盲评包与评分模板；无独立人类评审）；仅单人（AI/开发者）目视 QA。
- 文本：开放域/复杂句/关系/组合语义/3+ 对象/否定/程度/词表外概念 不支持/失败；held-out 异序 bg 模板 layout 误判；双对象形状/边界仍弱；256 为 75 步迁移微调，细节弱于 128 且未充分训练；FID 为 300 样本小样本（有 split-half 基线 caveat）。
- 训练：128 单 seed；256 提前停止；消融变体 750 步 vs full 2000 步（另给 full_s750 同预算）；未做多 seed 方差、超参扫描、更大模型、卷积/注意力解码器对比；MX250 GPU 与 torch CUDA 内核不兼容，全部 CPU。
- 路由：`random_routing` 掉点幅度小、路由表内容条件性弱（负结果）；执行层主要作为残差精修；未实现/未宣称内容路由。
- v4 对照：H1-256down64 未运行；FID 跨分布/分辨率口径见 results/metrics/README；未重跑 v4 训练。
- 旧 `tesseract_img` 未改；未重跑其 v1–v4 测试。

## 10. 文件索引

| 路径 | 内容 |
|---|---|
| `DESIGN_H1.md` | 四层方程、接口、数据契约、预算、消融计划、写入范围（v1.5 冻结） |
| `train_export/` | 数据生成、Tokenizer、PyTorch 模型、训练、导出、预测生成、README |
| `infer_go/` | Go 推理库/CLI、自检、离线、构建脚本、README、模型与二进制 |
| `memory/` | 独立 Python 记忆/压缩参考实现、单测、检索审计（memory-agent） |
| `android/` | APK、源码、构建/模拟器脚本、日志、截图、README |
| `results/` | preds/debug、metrics、retrieval、ablations、latency、offline、sizes、runs、grids、qualitative、blind_pack、README |
| `verify/` | 独立验证脚本/原始证据/REPORT.md、旧产物快照 |
| `analysis/` | 评估 harness（CLIP/FID/LPIPS/属性分类/v4 对照/盲评包/README） |
| `scripts/` | 预测、离线、host bench、sizes、grid、qualitative、256 收尾脚本 |
| `data/` | 合成数据（128/256 图像、scenes JSONL、vocab.json、preview） |
