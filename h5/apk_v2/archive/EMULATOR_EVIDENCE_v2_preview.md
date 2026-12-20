# H5-Chat v2 Preview — 模拟器证据

- 日期：2026-12-20（CST）
- APK：`hydrogen-h5-chat-v2-preview.apk`，32,797,975 B，sha256 `e09b913b6eaeb25caa517c97ffc9556575a46d9c4670c40b7502682ee55f90f1`
- 设备：AVD `tesseract_api34`，Android 14 / API 34，x86_64，headless，离线（`airplane_mode_on=1`，无默认网络，`ping 8.8.8.8` → `Network is unreachable`）
- 干净安装：先 `adb uninstall org.hydrogen.h5` 再安装；首次启动复制 4 个 assets（H5-O 19.8 MB、H5-S 2.58 MB、H5-R 3.36 MB、itos 3.4 KB）
- 包信息：`versionName=0.4-preview-v2`、`versionCode=2`、label `H5-Chat v2 Preview`、minSdk 26 / targetSdk 34、**零 uses-permission、无 INTERNET**
- logcat：无 `FATAL EXCEPTION` / `AndroidRuntime`；设备内 `libh2cli.so` sha256 `a000523f7fac7b2c…` 与 APK 内一致
- 汇总：**59/59 checks PASSED**（`emulator_summary.json`）；原始结果：`../android_v2/test_results/`；日志：`evidence_logs/`

## 1. 自检（自检按钮 + autorun）

`H5-R v2 + H5-S v2 + H5-O v3.2 + libh2cli.so`：**7/7**

| # | 检查 | 结果 |
|---|---|---|
| 1 | H5-S count(strawberry, r) == 3 | ✓ 3 |
| 2 | H5-R route("How many r are in strawberry?") == count_char|strawberry|r | ✓ |
| 3 | H5-S register(init=[0]*8, [set 0 7, add 0 5]) r0 == 12 | ✓ [12,0,0,0,0,0,0,0] |
| 4 | H5-R route("初始时 R0=3…加上 4…") 为合法 register 路由 | ✓ program=[0,0,3;1,0,4] |
| 5 | h2cli selfcheck（仅 H5-O，无 memory index） | ✓ 17/17，exit 0 |
| 6 | H5-O 格式化草莓状态 → 含 3 且非退化 | ✓ 「strawberry 里有 3 个字母 r。」 |
| 7 | state-drop：H5-O 不带 [STATE] 不回答 3 | ✓ 回答「r = 102。」（非 3，非退化） |

## 2. Autorun 管线用例（真实 APK 内 Java H5-R/H5-S + libh2cli H5-O）

| 用例 | 问题 | H5-R 路由 | H5-S | H5-O 输出 | 耗时 R/S/O (ms) |
|---|---|---|---|---|---|
| strawberry | 单词 strawberry 里面有几个字母 r? | count_char|strawberry|r | 3 ✓ | strawberry 里有 3 个字母 r。 | 662 / 976 / 936 |
| strawberry_en | How many times does the letter r appear in the word strawberry? | count_char|strawberry|r | 3 ✓ | strawberry 里有 3 个字母 r。 | 562 / 980 / 1141 |
| count_mississippi | 在单词 mississippi 中，字母 s 出现了几次？ | count_char|mississippi|s | 4 ✓ | mississippi 里有 4 个字母 s。 | 496 / 867 / 1151 |
| arith_r0_zh | 初始时 R0=3，其他寄存器都是 0。依次执行：加上 4。求 R0 的值（模 16）。 | register|init=0…|program=[set,0,3;add,0,4] | regs=[7,0,…] ✓ | 执行后最终结果 r0 = 7。 | 655 / 129 / 1762 |
| arith_en | Compute the result modulo 16: start with 7, then add 5. | register\|init=0…\|program=[set,0,7;add,0,5] | regs=[12,0,…] ✓ | 执行后最终结果 r0 = 12。 | 623 / 238 / 1594 |
| register_en | R0=2, R1=3, …, R7=0. R0 = R0 + 9. Then R2 = R2 + 15. Then xor register 3 with 5. Then R1 -= 7. | register|init=2,3,9,12,9,7,11,0|program=[add,0,9;add,2,15;xor,3,5;sub,1,7] | regs=[11,12,8,9,9,7,11,0] ✓ | 执行后最终结果 r0 = 11。 | 1742 / 272 / 1557 |
| chat_hello | 你好 | （乱路由被闸门拒绝） | 未运行 | 你好！见到你很开心，今天有什么想分享的吗？ | 217 / 0 / 854 |
| chat_tired | 今天好累啊 | （被拒绝） | 未运行 | 辛苦啦，先深呼吸一下，给自己一点休息时间。 | 371 / 0 / 840 |
| chat_sad | 我有点难过 | （被拒绝） | 未运行 | 先允许自己难过一会儿，慢慢来，会好起来的。 | 349 / 0 / 937 |
| chat_identity | 介绍一下你自己 | （被拒绝） | 未运行 | 我是你的聊天伙伴，很高兴认识你！ | 311 / 0 / 1144 |
| chat_joke | 讲个笑话吧 | （被拒绝） | 未运行 | 番茄走路摔了一跤，站起来说：哎呀，我变成番茄酱了。 | 194 / 0 / 972 |
| chat_en | How are you? | （被拒绝） | 未运行 | I am doing great, thanks for asking! How about you? | 188 / 0 / 1041 |
| **ablate_h5s_off** | 单词 strawberry 里面有几个字母 r? | count_char|strawberry|r | state_zero → 0 ✗（truth 3） | **strawberry 里有 0 个字母 r。**（H5-S 因果） | 470 / 0 / 1489 |
| **ablate_route_off** | 同上 | 无（route_off） | 未运行 | **抱歉，这个请求我不能协助，原因：invalid_route。**（无答案 3） | 0 / 0 / 975 |
| **ablate_state_drop** | 同上 | count_char|strawberry|r | 3 ✓（state 仍计算） | 空输出（不带 [STATE]；guard=degenerate，无 3） | 500 / 795 / 745 |
| arith_zh_k2 | 初始时 R0=7，其他寄存器都是 0。依次执行：加上 5。求 R0 的值（模 16）。 | register\|init=0,0,0,0,0,0,0,0\|program=[set,0,7;add,0,5] | regs=[12,0,0,0,0,0,0,0] ✓ | 执行后最终结果 r0 = 12。 | 673 / 116 / 1503 |

> 注：H5-O v3.2 的 chat/abstain/register 输出均为状态驱动；chat 用例的 H5-R 输出是乱路由（如 register [0,0,0] / count `ee`），但闸门（计数需 text+target+意图词；register 需数字+算术线索）全部拒绝并改用 `{"task":"chat"}`，因此不会用错误路由做计算。

## 3. 真实 UI 测试（截图在 `screenshots/`）

| 测试 | 方式 | 结果 | 截图 |
|---|---|---|---|
| 真实键入英文 | `adb shell input text "Hello%sH5"` → 点「发送」（耗时 3.1 s） | EditText 值 `Hello H5`；H5-O chat 回复「 Nice to meet you. What would you like to talk about?」；无循环 | `v2_ui_typed_en.png` |
| 草莓计数 | `am start --es prefill "单词 strawberry 里面有几个字母 r?"` → 点「发送」（3.1 s） | 气泡显示 H5-R 路由、H5-S count=3 ✓、H5-O 10 tok；「strawberry 里有 3 个字母 r。」；下方显示完整 [STATE] | `v2_ui_strawberry.png` |
| 算术 | prefill「初始时 R0=7，其他寄存器都是 0。依次执行：加上 5。求 R0 的值（模 16）。」→ 点「发送」（约 3 s） | H5-R 路由 register|init=0…|program=[0,0,7;1,0,5]；H5-S r0=12 ✓；「执行后最终结果 r0 = 12。」；状态 JSON 显示 registers/answer | `v2_ui_arith.png` |
| 聊天 | prefill「你好」→ 点「发送」（1.6 s） | 「你好！见到你很开心，今天有什么想分享的吗？」 | `v2_ui_chat_zh.png` |
| 自检按钮 | 点「自检」→ 等待结果 | 7/7 通过；显示 H5-R/H5-S/H5-O 与逐项结果 | `v2_ui_selfcheck.png` |
| 主页 | 冷启动 | 标题 `H5-Chat v2 Preview`、端侧管线说明、演示提示已改为可正常工作的示例 | `v2_ui_home.png` |

## 4. 主机 parity（同 Java H5-R/H5-S + Linux h2cli）

- 17/17 用例：模拟器的 `src_ids`、`route_tokens`、`route`、`state_json`、`h5o_question`、H5-O `text`/`n_generated` 与主机逐位一致（含 3 个消融与 chat 用例）。
- Java vs PyTorch：
  - **H5-R final（primary，augmented 4096-step）**：官方 `h5r_v2_refs.json` 8/8 的 src_ids、route token ids、路由与 Python `H5RSeq2Seq.generate` 完全一致（含 copy head，含两条 in-dist 算术 demo）；此前 seed1 ckpt 18/18、2048-step 11/11 亦全等。
  - **H5-S seed 20261219 FULL 10.24M（3-seed 最佳）**：官方 full `ref_dump.json` 12/12（strawberry/r=3、strawberry/s=1、z=0、长串 24、K=2→12、K=3→14、K=16→15、IR K5→14、IR K16→12，全部 verified=true）；Java 与 torch 的 state/logits 误差在 2e-6 / 5e-5 量级，argmax 一致；主机自测 14/14。
  - `torch_parity.json`：17/17 OK（端侧 route/H5-S 结果 vs Python 参考，Python 侧为 primary H5-R + H5-S seed1 full；域外用例只校验路由一致）。

## 5. 诚实结论与限制

- 本 APK 是**端侧 H5-R → H5-S → H5-O 的真实三段回路**：H5-R/H5-S 为纯 Java 新权重端口，H5-O 为端侧 Go 运行时加载的新权重 [STATE] 格式化器；没有 H3 RAG/索引、没有 H3-Lite/H4 权重、没有 LLM 回退、没有联网。
- H5-O 只格式化状态：state-drop 消融中不带 [STATE] 的输出不是 3（v3.2 评测 absent-state 非 chat base-match 0.00%），且 H5-S off 时 H5-O 会照着错误状态说 0，证明答案来自 H5-S 状态而非 H5-O 自身知识。
- **H5-S 为 3 seeds 中最佳 seed 20261219 FULL 10.24M**（20,000 步 × B512，4 轮课程；char 100% in-dist/len21–32 100%、register K16 all-8 99.90%、IR top K8 93.95%/K16 86.33%）。3 seeds 均已完成（各 10.24M）；3-seed mean±std：char 100.00±0.00%、len21–32 99.90±0.17%、reg K16 99.77±0.15%、IR K8 91.37±2.23 / K16 82.23±3.56；seed2/3 的 reg K16 为 99.61/99.80、IR K16 80.37/79.98，均不及 seed 20261219，故无需重建 APK。极少数 K16 全 8 错误（~0.1%，reg0 仍对、verified=false 如实报告）。H5-S 在 APK 中支持 count/register（IR 未接 UI 路由）。
- **H5-R 为 primary final（augmented data 4096-step）**：seen 100%、templates 96.35%、paraphrase 70.83%、novel 68.75%、distractor 53.12%、unseen words 98.44%、long text 91.15%、arith_expr 58.85%。中文「初始时 R0=7…加上 5…」与英文 7+5、中文 R0、英文寄存器 K=4、strawberry/mississippi 均实测正确。**注意**：口语化短句「从 7 开始，加上 5，所有操作按模 16 计算。」不在训练分布内，final 路由到 init=[0,7,0…]（r0 仍为 12，但 init 非规范），未作为证据用例。已知限制：未加引号的计数文本若恰为模板词表词（如 banana、letter）可能被错误拷贝（加引号 `"banana"` 可强制字符级拷贝）；register 改写/生词句式（~47%）与 distractor 仍偏弱；复杂算术表达式直译（58.85%）不用于演示。
- **H5-O v3.2 chat** 仅 16 条 held-out 的短句模板风格，14/16 非空，可能答非所问/很简短；不是通用助手，不提供知识问答。2 个已知空回复：`谢谢你听我说这些。`、`晚安啦，明天见。`。v3.2 的 register/arith 输出为答案导向，不再逐字输出 8 寄存器列表（APK 在状态行展示）。
- 单轮、CPU 2 线程、greedy；真机、arm64-v8a 运行时、API 26–33、非 greedy、能耗/温控/NPU 均 UNRUN。
- 设备 AVD 为模拟器 x86_64；端侧延迟约 3–7 s/轮（R≈0.2–1.7 s，S≈0.1–1.0 s，O≈0.8–1.8 s），未做真机性能评估。

## 6. 复现命令

```bash
cd /home/ship-2057/dsh-space/tai
python3 H5/android_v2/scripts/run_v2_emulator_test.py   # 需要 tesseract_api34 已启动；默认读 H5/android_v2/inputs 与 H5/apk_v2/*.apk
python3 H5/android_v2/scripts/host_torch_parity.py --r-ckpt H5/android_v2/work/ckpt/h5r_v2_aug_final.pt --s-ckpt H5/android_v2/work/ckpt/h5s_r1.pt --cases H5/android_v2/scripts/v2_cases.json --out H5/android_v2/test_results/host/torch_parity.json
```
