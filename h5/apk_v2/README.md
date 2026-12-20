# H5-Chat v2 Preview — APK 交付（端侧 H5-R → H5-S → H5-O）

> **五问审计与已知失败**：见 [AUDIT_5Q.md](AUDIT_5Q.md)。当前 APK 只适合作为窄任务研究预览，不是通用聊天助手；截图中的重复字符/数字计数/通用中文失败未被 59/59 自测覆盖。

| 项 | 值 |
|---|---|
| APK 文件 | `hydrogen-h5-chat-v2-preview.apk` |
| 大小 | 32,797,975 B（31.28 MiB） |
| SHA-256 | `e09b913b6eaeb25caa517c97ffc9556575a46d9c4670c40b7502682ee55f90f1` |
| 包名 / versionName / versionCode | `org.hydrogen.h5` / `0.4-preview-v2` / `2` |
| 应用名 | **H5-Chat v2 Preview** |
| minSdk / targetSdk | 26 / 34 |
| 签名 | H5 debug key（`H5/android_v2/keys/h5debug.keystore`，alias `h5debugkey`；debug 签名，非发布） |
| 权限 | **零权限**：无 `uses-permission`，无 `INTERNET`（`aapt dump permissions` 仅 `package: org.hydrogen.h5`） |
| 构建 | `H5/android_v2/scripts/build_h5_apk.sh`（aapt2 → javac → d8 → zip → zipalign → apksigner；**BUILD_CHECKS_PASSED**，全部 APK 条目 sha 与输入一致） |
| 模拟器测试 | **59/59 checks PASSED**（Android 14 / API 34，x86_64，AVD `tesseract_api34`，离线） |

## 1. 端侧回路（不是 LLM-only，不是 H3 RAG）

```
用户问题
  └─► H5-R v2（纯 Java，2 enc + 2 dec Transformer + pointer/copy head，839,553 params）
        输出路由：count_char|text|target  或  register|init=8|program=[(op,reg,arg)…]
  └─► 端侧路由闸门（防止 H5-R 对域外输入乱路由）
        count：text+target 必须出现在问题中 + 计数意图词；register：含数字 + 寄存器/模16/加/减/异或等线索
        不通过 → H5-O 状态 `{"task":"chat"}`（域外；**当前会走 H5-O 聊天库，可能答非所问**）或 `{"task":"abstain",…}`（route_off 消融）
  └─► H5-S v2（纯 Java，128 cells × d=128，645,249 params，无 attention/KV；state 64 KB fp32）
        count_char：65 个活动单元（32 tape + 33 counter）逐字符迭代 → count_head → 0..32
        register/arith：8 个寄存器单元逐条执行 mod 16 程序 → reg_head → 8 个寄存器
  └─► 组装 [STATE] JSON（count_char 状态 / register·arith 状态：init、program 字符串 op、registers、answer、verified）
  └─► H5-O v3.2（Go 端侧运行时 libh2cli.so，H3 端侧运行时未修改；**-no-mem-context**，不加载任何检索索引）
       提示词严格为：`[STATE]` + 紧凑 JSON + `[/STATE]` + 换行 + 原始用户问题
       输出：`strawberry 里有 3 个字母 r。` / `执行后最终结果 r0 = 12。` / chat 状态短回复
  └─► 输出异常守卫：检测空输出/重复循环（如长度≥8 的同字符 run、低多样性长串），域外 chat 状态触发时显示本地安全提示并记录 guard
```

- **H5-S 与 H5-R 是因果的**：见 §5 消融（H5-S state_zero → 答案 0；H5-R route_off → abstain 无答案；去掉 [STATE] → H5-O 输出空/乱答，不回答 3）。
- **H5-O 在状态任务上只做 [STATE] 格式化**：没有 [STATE] 时是 OOD（v3.2 评测 absent-state 非 chat base-match 0.00%，非 chat dropout base-match 1.47%）。APK 始终发送 [STATE]。**但 `state=chat` 时 H5-O 走 636 对短句聊天库，已不是纯格式化；域外自由聊天会答非所问，见 `AUDIT_5Q.md`。这是当前 APK 的已知缺陷。**
- **H5-M 仅在主机端**：APK **不内置**任何检索索引（无 `.h2mi`、无 H3 RAG/BM25 索引）；H3 RAG 未被当作 H5-M。H5-O 以 `-no-mem-context` 运行。
- **H3-Lite/H4/H1 权重不在 APK**：assets 仅 4 个文件（见 §2）；Go 运行时仅执行 H5-O。
- 无 LLM 回退、无联网 API、无工具调用、单轮（无多轮历史）、CPU 2 线程、greedy。

## 2. APK 内容与模型来源

| 资产 | 大小 (B) | SHA-256 | 来源 / 说明 |
|---|---|---|---|
| `assets/models/h5_o.h2m` | 19,799,761 | `4c8bf331e28298139d5a93f3dab52b43c709bebdfb92e604e8063732322144e1` | **H5-O v3.2**（新权重，从零，4,937,920 params，3 层 d=320 vocab 4096；1600 步，val 0.2862；chat 10% 混合；无 H3/H4/H3-Lite 权重） |
| `assets/models/h5_s_v2.bin` | 2,584,693 | `bfaa0f1f3b18c32c5c40c0d34fed9d41570e2e31e27397d49c523422e5c2a387` | **H5-S v2 最佳 seed（20261219）FINAL 10.24M 权重**（3 seeds 均完成；20,000 步 × B512；128 cells d=128，645,249 params），由 `h5s_v2_seed20261219.pt`（sha256 `89e00c291e97d10f3a63432b7cc21db06d625921929e04671c21abfbff215608`）转换；h5s-v2 官方导出 `h5s_v2_weights.bin` sha `84ba439e…` 为同一权重（50 张量），本 APK 包为同一 state_dict 的 60 个浮点张量（含未用 tape_head，Java 仅绑定所需张量） |
| `assets/models/h5_r_v2.bin` | 3,361,748 | `380e27321d37798c0e9ae3c027de1e1a89b1036c1b2462f20195b3ab1468707b` | **H5-R v2 primary final 权重**（augmented data, 4096 steps；839,553 params，d=128 2+2，copy head）；h5r-v2 官方导出 `h5r_v2_weights.bin` sha `3ce23fe72bbfad4c…`，源 ckpt `h5r_v2_d128_aug_seed20261220.pt` |
| `assets/models/h5_r_itos.txt` | 3,372 | `427e2df7e62f1e6e1f037ab218d3c8ac05f1b265a3ab89f7eab59de33ce77b6c` | H5-R 输入 tokenizer 词表（544 tokens，来自 checkpoint `itos`） |
| `lib/{x86_64,arm64-v8a}/libh2cli.so` | 3,495,640 / 3,473,729 | x86_64 `a000523f7fac7b2c…` / arm64 `f0a7a4e1d129c9c3…` | H3 端侧 Go PIE 运行时（未修改），只执行 H5-O；**arm64 运行时未在真机运行（UNRUN）** |

> 注：H5-R 输入由 h5r-v2 官方 primary final 导出（`h5r_v2_weights.bin` + `h5r_v2_manifest.json`）经 `convert_h5r_export.py` 转换；Java 输出与官方 `h5r_v2_refs.json` 8/8 逐位一致。H5-S 输入由 seed1 FULL 10.24M ckpt `h5s_v2_seed20261219.pt` 经 `convert_h5s_export.py` 等价转换，并用 h5s-v2 官方 full `ref_dump.json` 12/12 与 Python 参考逐位校验。3 seeds 均已完成（每个 10.24M）；seed 20261219 为最佳（char 100% / len21–32 100% / reg K16 99.90% / IR K16 86.33%，优于 seed2 的 99.71/99.61/80.37 与 seed3 的 100/99.80/79.98），故 APK 保留 seed 20261219，无需替换。

## 3. 端侧两条计算链的实际输出（模拟器实测，APK 内 Java 实现）

| 用例 | H5-R 路由 | H5-S 状态计算 | [STATE]（节选） | H5-O v3.2 输出 |
|---|---|---|---|---|
| 草莓计数（中文）「单词 strawberry 里面有几个字母 r?」 | `count_char|strawberry|r` | count=3 ✓（truth=3） | `{"task":"count_char","text":"strawberry","target":"r","answer":3,"verified":true}` | **strawberry 里有 3 个字母 r。** |
| 草莓计数（英文）「How many times does the letter r appear in the word strawberry?」 | `count_char|strawberry|r` | count=3 ✓ | 同上 | **strawberry 里有 3 个字母 r。** |
| 计数「在单词 mississippi 中，字母 s 出现了几次？」 | `count_char|mississippi|s` | count=4 ✓ | answer=4 | **mississippi 里有 4 个字母 s。** |
| 算术（中文）「初始时 R0=3，其他寄存器都是 0。依次执行：加上 4。求 R0 的值（模 16）。」 | `register|init=0…0|program=[set,0,3;add,0,4]` | r0=7 ✓（全部 8 寄存器匹配参考模拟器） | `{"task":"arith","init":[0…],"program":[["set",0,3],["add",0,4]],"registers":[7,0,…],"answer":7,"verified":true}` | **执行后最终结果 r0 = 7。** |
| 算术（中文）「初始时 R0=7，其他寄存器都是 0。依次执行：加上 5。求 R0 的值（模 16）。」 | `register|init=0…0|program=[set,0,7;add,0,5]` | r0=12 ✓ | answer=12，registers=[12,0,…] | **执行后最终结果 r0 = 12。** |
| 算术（英文）「Compute the result modulo 16: start with 7, then add 5.」 | `register|init=0…0|program=[0,0,7;1,0,5]` | r0=12 ✓ | answer=12 | **执行后最终结果 r0 = 12。** |
| 寄存器程序（K=4）「R0=2, R1=3, R2=9, R3=12, R4=9, R5=7, R6=11, R7=0. R0 = R0 + 9. Then R2 = R2 + 15. Then xor register 3 with 5. Then R1 -= 7.」 | `register|init=2,3,9,12,9,7,11,0|program=[1,0,9;1,2,15;2,3,5;3,1,7]` | registers=[11,12,8,9,9,7,11,0] ✓ | registers/answer=11 | **执行后最终结果 r0 = 11。** |

- 端侧耗时（模拟器 x86_64，冷/热混合）：H5-R ≈ 0.4–2.2 s，H5-S ≈ 0.1–2.1 s（短字符串 <0.5 s），H5-O ≈ 0.7–1.4 s；单轮总计 ≈ 3–7 s。
- 聊天（域外 → `{"task":"chat"}`，不经过 H5-S）：`你好` → 「你好！见到你很开心，今天有什么想分享的吗？」；`今天好累啊` → 「辛苦啦，先深呼吸一下，给自己一点休息时间。」；`我有点难过` → 「先允许自己难过一会儿，慢慢来，会好起来的。」；`介绍一下你自己` → 「我是你的聊天伙伴，很高兴认识你！」；`讲个笑话吧` → 番茄笑话；`How are you?` → 英文问候。**以上 6 句是 in-bank 短句库；全部无循环、无身份模板、无拒答。域外自由聊天不保证（截图中 `展示你的能力`/`编写GO语言微服务` 会输出无关文本或乱码），见 `AUDIT_5Q.md`。**
- 直接 `[STATE]` 输出来自状态 JSON；v3.2 为答案导向（不逐字输出 8 寄存器/4 栈列表），因此 APK 在气泡下方显示完整 `[STATE]` 供核对（H5-O 文本仍只来自状态）。

## 4. 端口实现与逐位校验

| 组件 | 实现 | 校验 |
|---|---|---|
| H5-R v2 | `H5R.java`（纯 Java）：`tokenize_prompt` 精确复刻（引号/空白/非 ASCII/词表/数字规则，max_src 256）、2 enc + 2 dec（pre-norm、4 head、GELU、causal mask、cross-attn）、pointer/copy head（logaddexp 融合、gate clamp、copy map）、受限贪心解码（状态机 allowed_next，≤64 步） | **Java vs Python(torch)**：primary final 官方 `h5r_v2_refs.json` **8/8** 全等（src_ids/route token ids/路由）；此前 seed1 ckpt 18/18 全等，2048-step 官方导出 11/11 全等；模拟器结果与主机 Java 完全一致 |
| H5-S v2 | `H5S.java`（纯 Java）：任务寻址环形区域（char 65 / reg 8 / IR 4 单元）、每步 concat(h, neighbor_mean, u, cell_emb, flags) → fc1→GELU→LN→fc2→GELU→cand/skip→tanh、gate sigmoid → 残差更新；精确 GELU(erf A&S 7.1.26)；支持 state_zero/init_zero/answer_zero/input_zero/tape_zero/no_neighbor 消融 | **Java vs PyTorch**：char_early final state max|diff|=1.9e-6、count logits max|diff|=5e-5、argmax 一致；seed1 r0/r1 官方 ref 各 12/12；**seed1 FULL 官方 ref_dump 12/12**（strawberry/r=3、长串 24、K=2→12、K=3→14、K=16→15、IR K5→14、IR K16→12，全部 verified=true）；另自测 14/14；APK 内 Java 与主机 Java 完全一致 |
| H5-O v3.2 | 复用未修改的 Go `libh2cli.so`（`-llm-model`、`-no-mem-context`、`-max-new 128`、`-threads 2`、`-json`），无索引、无 context 模板 | h2cli selfcheck 17/17；主机 Go 与模拟器端 Go 输出逐字一致（16/16 用例）；APK 内 `[STATE]` 前缀与 h5o-v3 约定一致 |
| 端侧路由闸门 + 守卫 | `MainActivity.validCountRoute` / `looksArithmetic` / `looksDegenerate`；H5-O 原始问题直通（无问题改写适配器，`H5O_QUESTION_ADAPTER=false`） | 见 §5 消融与误路由用例 |

## 5. 消融与因果性（模拟器实测）

| 消融 | 结果 | 说明 |
|---|---|---|
| **H5-S off**（count 用 state_zero） | 同一路由 `count_char|strawberry|r`；H5-S 输出 0（≠3）；H5-O 输出 **「strawberry 里有 0 个字母 r。」** | 答案由 H5-S 状态决定；H5-O 不会纠正/编造 3 |
| **H5-R off**（route_off） | 无路由 → `{"task":"abstain","reason":"invalid_route","verified":false}`；H5-O 输出 **「抱歉，这个请求我不能协助，原因：invalid_route。」**，不含答案 3 | 路由是必要条件 |
| **state_drop**（H5-O 不带 [STATE]） | 同问题直接问 H5-O → 空输出（guard=degenerate），无 3；v3.2 评测 absent-state 非 chat base-match 0.00% | H5-O 只格式化状态，不知道答案 |
| H5-S 内部消融（主机 PyTorch，seed1 full n=1024/2048） | char：full 100% vs state_zero 17.38% / init_zero 8.20% / answer_zero 17.38% / input_zero 11.18% / no_neighbor 17.53%（`no_neighbor` 是置零邻居，不是 shuffle；17% 是常值预测 0 的多数类基线，不是泄漏；`tape_zero` 仍 100% 说明计数走 counter ring、tape 不参与计数）；register K4/K16：full all-8 100% / 99.95%，state_zero/init_zero/answer_zero/input_zero/mask_off_route 均 ≈0%；IR top K8 93.95% / K16 86.33% | 状态与邻接/输入更新是因果的 |

## 6. 模型质量与已知限制（如实）

- **H5-S v2（3 seeds 均完成 10.24M；APK 采用最佳 seed 20261219 FULL，当前 APK）**：每 seed 20,000 步 × B512 = 10.24M 轨迹（char 4.096M / reg 4.096M / ir 2.048M，4 轮课程 + failure-mining replay + route noise）。**3-seed mean±std**：char in-dist **100.00±0.00%**、len21–32 **99.90±0.17%**、register K16 全 8 exact **99.77±0.15%**（K4 100%、K8 99.90%）、IR top K8 91.37±2.23% / K16 82.23±3.56%。APK 所用 seed 20261219（eval n=2048）：char 100% / len21–32 100% / reg K16 99.90% / IR K8 93.95% / K16 86.33%，为三 seed 中最佳（seed2: 99.71/99.61/80.37；seed3: 100/99.80/79.98），官方 `ref_dump.json` 12/12 全部 verified=true，故无需更换。**已知限制**：极少数 K16 全 8 错误（~0.1%，answers reg0 仍正确、verified 如实为 false）；IR 未接入 APK 的 UI 路由（H5-R v2 只输出 count/register），H5-S Java 支持 IR 但自检未覆盖。
- **H5-R v2（primary final：augmented data 4096-step，当前 APK）**：路由 exact seen **100%**（count/register/arith 各 100%）；held-out templates 96.35%；paraphrase 70.83%；novel 68.75%；distractor 53.12%；unseen words 98.44%；long text 91.15%；arith_expr 58.85%。与 H5-S seed1 full 的端到端（H5-R→H5-S，h5r-v2 final e2e，`h5r_v2_e2e_final.json`）：routed answer exact seen **99.90%**、templates 98.49%、paraphrase 87.96%、novel 83.81%、distractor 81.32%、unseen words 99.73%、long text 98.78%、register K16 96.29%、arith_expr 34.91%；route-off 0%，oracle 99.88–100%。中文「初始时 R0=7，其他寄存器都是 0。依次执行：加上 5。求 R0 的值（模 16）。」与英文「Compute the result modulo 16: start with 7, then add 5.」均正确路由到 init=[0]*8、program=[set,0,7;add,0,5]（实测 r0=12）。**注意**：口语化短句「从 7 开始，加上 5，所有操作按模 16 计算。」不在训练分布内，final 会路由到 init=[0,7,0…]（虽 r0 仍算出 12，但 init 非规范），因此不作为演示/证据用例。**已知限制**：未加引号的计数文本若恰为模板词表词（如 banana、letter）可能被错误拷贝，加引号（如 `"banana"`）可强制字符级拷贝；register 的改写/生词句式（paraphrase/novel ~47%）与 distractor 仍偏弱；复杂算术表达式直译（arith_expr 58.85%）不用于 APK 演示。
- **H5-O v3.2**：count 100%（44/44）、arith answer 97.5%（H5-R arith 28/28）、register 100%（60/60，K1–16）、IR 100%（48/48）、abstain 100%（46/46）、chat 87.5%（14/16 非空；2 个空回复，无循环/无误拒）；非弃答误拒 0/324、身份/套话 0。**chat 仅短句模板库风格，可能答非所问**（如「最近压力好大，想找人聊聊」→「，愿你今天开心。」），不是通用助手；不支持知识问答。
- **范围**：单轮；无多轮历史/记忆；H5-M 不在端侧；不联网；无 LLM 回退；CPU only；greedy；不支持否定/复杂多步算术；count 上限 32 字符；register mod 16。
- **UNRUN**：真机 Android、arm64-v8a 运行时（已打包未运行）、API 26–33、非 greedy 采样、能耗/温控/长稳、NPU/GPU、无障碍/深色模式。

## 7. 模拟器证据（59/59）

- 设备：AVD `tesseract_api34`（Android 14 / API 34，x86_64，headless）；离线：`airplane_mode_on=1`、无默认网络、`ping 8.8.8.8` → `Network is unreachable`。
- 干净安装（先 uninstall）；assets 首次复制；零权限/无 INTERNET 由 aapt 与 dumpsys 双重确认；设备内 `libh2cli.so` sha 与 APK 内一致；logcat 无 FATAL。
- autorun 17 项：selfcheck 7/7；草莓中文/英文=3；mississippi=4；算术中文 R0=3+4→7；中文 7+5（in-dist 提示）r0=12；算术英文 7+5→12；寄存器 K=4 r0=11；**in-bank chat 6/6**（不是开放聊天）；H5-S off / H5-R off / state_drop 消融。
- 真实 UI：`adb shell input text` 键入 `Hello H5` → 点「发送」；`am start --es prefill` 填框 → 点「发送」完成草莓计数、算术、聊天；点「自检」按钮 7/7。截图见 `screenshots/v2_ui_*.png`。
- 主机 parity：模拟器 vs 主机（同 Java H5-R/H5-S + Linux h2cli）17/17 用例 route/state_json/src_ids/route_tokens/H5-O text 逐位一致；Java vs PyTorch 见 §4；`torch_parity.json` 17/17 OK（Python 侧用 seed1 full ckpt 与 primary H5-R ckpt）。
- 机器可读汇总：`emulator_summary.json`；详细证据：`EMULATOR_EVIDENCE.md`；原始结果：`../android_v2/test_results/`（`pulled/`、`host/`、`emulator/`、`screenshots/`）；日志：`../android_v2/logs/` 与 `evidence_logs/`。

## 8. 复现

```bash
cd /home/ship-2057/dsh-space/tai
# 1) 转换/准备输入（当前 inputs/ 已放好；换权重时）
python3 H5/android_v2/scripts/convert_h5s_export.py <manifest.json> <weights.bin> H5/android_v2/inputs/h5_s_v2.bin
python3 H5/android_v2/scripts/convert_h5r_export.py <manifest.json> <weights.bin> H5/android_v2/inputs/h5_r_v2.bin H5/android_v2/inputs/h5_r_itos.txt
cp H5/o3/h5_o_v3.h2m H5/android_v2/inputs/h5_o_v3.h2m
# 2) 构建（输出 H5/apk_v2/hydrogen-h5-chat-v2-preview.apk）
H5/android_v2/scripts/build_h5_apk.sh
# 3) 模拟器离线测试 + evidence（需 tesseract_api34 已启动）
python3 H5/android_v2/scripts/run_v2_emulator_test.py
# 4) Java vs PyTorch 额外 parity（可选）
python3 H5/android_v2/scripts/host_torch_parity.py --r-ckpt H5/android_v2/work/ckpt/h5r_v2_aug_final.pt --s-ckpt H5/android_v2/work/ckpt/h5s_full.pt --cases H5/android_v2/scripts/v2_cases.json --out H5/android_v2/test_results/host/torch_parity.json
```

## 9. 文件清单

- `hydrogen-h5-chat-v2-preview.apk` — 交付 APK
- `screenshots/` — `v2_ui_home.png`、`v2_ui_strawberry.png`、`v2_ui_arith.png`、`v2_ui_chat_zh.png`、`v2_ui_typed_en.png`、`v2_ui_selfcheck.png`
- `emulator_summary.json` — 59 项检查、17 个 autorun、UI、host parity、局限
- `torch_parity.json` — 端侧结果 vs Python torch 17/17
- `EMULATOR_EVIDENCE.md` — 人类可读证据表
- `evidence_logs/` — 构建日志、aapt、logcat、host reference、评测摘要
- `SHA256SUMS` — 所有交付文件校验和
- 源码/脚本：`H5/android_v2/`（`app/src/org/hydrogen/h5/{MainActivity,H5S,H5R,H5Bundle}.java`、`scripts/`、`inputs/`、`work/`）
