# H5-Chat narrow-preview — APK 收口交付（不瞎编：不知道就是不知道）

> 本 APK 是对 H5-Chat v2 Preview 的**收口修订版**：删除自由聊天 / `state=chat` 路径；路由闸门拒绝、域外或 H5-S 校验失败时一律 `state=abstain`，**不调用 H5-S、不调用 H5-O**，由本地返回「我不知道」安全文案；H5-O **只**接收通过闸门的 count_char / register / arith 的 `[STATE]`。旧 v2-preview 文档归档在 `archive/`；旧 v2-preview APK 二进制保留在 git 历史（提交 25b0cb6/6d8895a），本目录只保留新 APK。

| 项 | 值 |
|---|---|
| APK 文件 | `hydrogen-h5-chat-narrow-preview.apk` |
| 大小 | 32,802,071 B（31.28 MiB） |
| SHA-256 | `be88d0d9b61cbaee26834bd781bc241c91e7a62f2084b5ca4bfc70cca132406c` |
| 包名 / versionName / versionCode | `org.hydrogen.h5` / `0.5-narrow-preview` / `3` |
| 应用名（label） | **H5-Chat narrow-preview** |
| minSdk / targetSdk | 26 / 34 |
| 签名 | H5 debug key（`H5/android_v2/keys/h5debug.keystore`，alias `h5debugkey`；debug 签名，非发布） |
| 权限 | **零权限**：无 `uses-permission`，无 `INTERNET` |
| 构建 | `H5/android_v2/scripts/build_h5_apk.sh`（aapt2 → javac → d8 → zip → zipalign → apksigner；**BUILD_CHECKS_PASSED**，30 项构建检查） |
| 模拟器测试 | **72/72 checks PASSED**（Android 14 / API 34，x86_64，AVD `tesseract_api34`，离线） |

## 1. 收口后的行为契约（narrow-preview）

```
用户问题
  └─► H5-R v2（纯 Java，2 enc + 2 dec Transformer + pointer/copy head，839,553 params）
        输出路由：count_char|text|target  或  register|init=8|program=[...]
  └─► 路由闸门（严格；闸门拒绝 ⇒ 不跑 H5-S、不跑 H5-O）
        count_char 必须同时满足：
          · text 长度 2..32、可打印 ASCII 且含字母数字；target 必须是字母（数字计数不支持 ⇒ digit_count_unsupported）
          · 问题中不得出现「数字 / digit(s) / numeric」等数字计数线索（⇒ digit_count_unsupported）
          · text 必须作为完整词出现在问题中（word boundary；防止 H5-R 丢首字母/过拷贝）
          · target 必须出现在问题中；问题必须含计数意图词（几个/多少/几次/统计/count/how many/...）
        register/arith 必须同时满足：
          · 问题含数字，且含寄存器/模 16/加减异或/初值/初始/执行 等算术线索（looksArithmetic 已收紧，去掉「聊天/计算」等泛化词）
  └─► 通过闸门 → H5-S v2（纯 Java，128 cells × d=128，645,249 params）计算状态
        count_char → count；register/arith → 8 个寄存器；随后与精确参考模拟器比对
        · 校验失败（仅正常模式）⇒ state=abstain（h5s_verification_failed），不调用 H5-O
        · 仅 h5s_off 消融允许把 state_zero 的 0 状态送 H5-O（因果证据）
  └─► 通过闸门且校验通过 → H5-O v3.2（Go libh2cli.so，-no-mem-context）
        只接收：`[STATE]{"task":"count_char"|"arith"|"register",...}[/STATE]\n<原始问题>`
        输出格式化回答（如「strawberry 里有 3 个字母 r。」「执行后最终结果 r0 = 12。」）
        H5-O 输出空/循环等异常 ⇒ 回退本地「我不知道」，不展示编造内容
  └─► 闸门拒绝 / 域外 / route_off ⇒ state=abstain（不调用 H5-S 与 H5-O）
        本地安全文案（唯一域外输出）：
        「我不知道。这个问题不在 H5-Chat narrow-preview 的能力范围内：它只做字符计数和模 16 寄存器/算术计算，其他问题不作答、不猜测。」
```

- **没有自由聊天**：源码与 APK 中不存在 `state=chat`、`{"task":"chat"}` 路径；6 个旧聊天用例（你好/今天好累啊/我有点难过/介绍一下你自己/讲个笑话吧/How are you?）现在全部走 abstain，本地回答「我不知道」，且 H5-S/H5-O 均未调用。
- **没有代码模型**：未安装任何代码模型；「编写GO语言微服务」「展示你的能力」一律本地 abstain。
- **H5-O 只做 [STATE] 格式化**：只接收 count_char / register / arith 的 [STATE]；不再接收 chat/abstain 状态，也不接收无 [STATE] 的裸问题（旧 state_drop 消融与自检项已删除）。H5-M 仅在主机端，APK 不内置检索索引；H5-O 以 `-no-mem-context` 运行。
- **不瞎编**：域外/闸门拒绝/校验失败 = 本地「我不知道」；没有 LLM 回退、没有联网 API、没有工具调用、单轮、CPU、greedy。

## 2. 截图陷阱回归（本轮新增，全部在模拟器实测）

| 输入（截图中的失败原样） | H5-R 路由 | 闸门判定 | H5-S / H5-O | 模拟器实际输出 |
|---|---|---|---|---|
| `strrrrrrrrrrrrr有几个m` | `count_char|trrrrrrrrrrrrr|m`（丢首字母 s，非完整词） | 拒绝：`route_text_not_whole_word_in_prompt` | 都不运行 | **我不知道。**（本地安全文案） |
| `1+13有几个数字` | `count_char|1+|1`（target 是数字） | 拒绝：`digit_count_unsupported`（数字计数不支持） | 都不运行 | **我不知道。**（本地安全文案） |
| `stobrrrrrrr有几个r` | `count_char|stobrrrrrrr|r`（完整词、字母 target） | 通过：whole-word + letter target + count cue | H5-S 运行：count=7（truth=7）；H5-O 运行 | 「 里有 7 个字母 r。」（答案 7 正确；H5-O 未复述生僻 subject，见 §6 限制） |
| `展示你的能力` | `register|init=0…|program=[0,0,0]` | 拒绝：`not_arithmetic_or_register_prompt` | 都不运行 | **我不知道。**（本地安全文案） |
| `编写GO语言微服务` | `register|init=0…|program=[0,0,0]` | 拒绝：`not_arithmetic_or_register_prompt` | 都不运行 | **我不知道。**（本地安全文案） |

- 另：旧 6 个聊天用例全部断言为 abstain（详见 EMULATOR_EVIDENCE.md）。
- 截图：`screenshots/narrow_ui_trap.png`（1+13有几个数字 → 本地「我不知道」+ 状态 `{"task":"abstain","reason":"digit_count_unsupported","verified":false}` + 耗时行「H5-S 未运行 · H5-O 未调用」）。

## 3. 正常能力（narrow-preview 保留）

| 用例 | H5-R 路由 | H5-S | [STATE]（节选） | H5-O 输出 |
|---|---|---|---|---|
| 单词 strawberry 里面有几个字母 r? | count_char\|strawberry\|r | 3 ✓ | `{"task":"count_char","text":"strawberry","target":"r","answer":3,"verified":true}` | **strawberry 里有 3 个字母 r。** |
| How many times does the letter r appear in the word strawberry? | count_char\|strawberry\|r | 3 ✓ | 同上 | **strawberry 里有 3 个字母 r。** |
| 在单词 mississippi 中，字母 s 出现了几次？ | count_char\|mississippi\|s | 4 ✓ | answer=4 | **mississippi 里有 4 个字母 s。** |
| 初始时 R0=3，其他寄存器都是 0。依次执行：加上 4。求 R0 的值（模 16）。 | register\|init=0…0\|program=[set,0,3;add,0,4] | r0=7 ✓ | `{"task":"arith",...,"registers":[7,0,…],"answer":7,"verified":true}` | **执行后最终结果 r0 = 7。** |
| 初始时 R0=7，其他寄存器都是 0。依次执行：加上 5。求 R0 的值（模 16）。 | register\|init=0…0\|program=[set,0,7;add,0,5] | r0=12 ✓ | registers=[12,0,…] | **执行后最终结果 r0 = 12。** |
| Compute the result modulo 16: start with 7, then add 5. | register\|init=0…0\|program=[set,0,7;add,0,5] | r0=12 ✓ | answer=12 | **执行后最终结果 r0 = 12。** |
| R0=2, R1=3, …, R7=0. R0 = R0 + 9. Then R2 = R2 + 15. Then xor register 3 with 5. Then R1 -= 7. | register\|init=2,3,9,12,9,7,11,0\|program=[add,0,9;add,2,15;xor,3,5;sub,1,7] | registers=[11,12,8,9,9,7,11,0] ✓ | answer=11 | **执行后最终结果 r0 = 11。** |

消融（仍保留，用于因果性证据；H5-O 仍只接收 [STATE]）：
- **H5-S off**：同一 count 路由，H5-S state_zero 输出 0（≠3）→ H5-O 输出「strawberry 里有 0 个字母 r。」（答案由 H5-S 状态决定，H5-O 不纠正、不编造 3）。
- **H5-R off**：无路由 → abstain → 本地「我不知道」，H5-S/H5-O 不运行（不再有 H5-O abstain 拒答调用）。

## 4. APK 内容与模型来源（模型与 v2 冻结版一致）

| 资产 | 大小 (B) | SHA-256 | 说明 |
|---|---|---|---|
| `assets/models/h5_o.h2m` | 19,799,761 | `4c8bf331e28298139d5a93f3dab52b43c709bebdfb92e604e8063732322144e1` | H5-O v3.2（4,937,920 params，从零，无 H3/H4 权重） |
| `assets/models/h5_s_v2.bin` | 2,584,693 | `bfaa0f1f3b18c32c5c40c0d34fed9d41570e2e31e27397d49c523422e5c2a387` | H5-S v2 seed 20261219 FULL 10.24M（3-seed 最佳；645,249 params） |
| `assets/models/h5_r_v2.bin` | 3,361,748 | `380e27321d37798c0e9ae3c027de1e1a89b1036c1b2462f20195b3ab1468707b` | H5-R v2 primary final（augmented 4096-step；839,553 params） |
| `assets/models/h5_r_itos.txt` | 3,372 | `427e2df7e62f1e6e1f037ab218d3c8ac05f1b265a3ab89f7eab59de33ce77b6c` | H5-R 输入词表（544 tokens） |
| `lib/{x86_64,arm64-v8a}/libh2cli.so` | 3,495,640 / 3,473,729 | `a000523f…` / `f0a7a4e1…` | 未修改的 H3 端侧 Go PIE 运行时，仅执行 H5-O（只接收合法 [STATE]）；arm64 UNRUN |

- 无 H5-M/H3 RAG 索引（无 `.h2mi`）、无 H3-Lite/H4/H1 权重、无 LLM 回退、无联网 API、零权限。
- 与 v2 冻结版相比：**模型字节完全相同**，仅 APK 代码/策略、版本（0.5-narrow-preview）/标签（H5-Chat narrow-preview）/文档/证据变化。

## 5. 端侧实现与校验（本轮改动）

- `MainActivity.runPipeline`：先 H5-R 路由 → `countRouteRejectReason` / `looksArithmetic` 闸门；仅通过时跑 H5-S；H5-S 结果与精确字符串计数/寄存器模拟器比对，未通过（非消融）→ abstain；仅 domain 时构造 `[STATE]...[/STATE]\n<question>` 调 H5-O；否则 `h5sRan=false, h5oRan=false, h5o=null, stateTask=abstain, finalText=LOCAL_UNKNOWN`。
- 删除：`{task:chat}` 路径、`CHAT_FALLBACK`、`H5O_QUESTION_ADAPTER`、`state_drop` 消融、无 [STATE] 的 H5-O 调用；自检项 `h5o_state_drop_no_answer` 移除，新增 `gate_rejects_digit_count`、`gate_rejects_ood_capability_code`（自检 8/8）。
- `validCountRoute` 新增：数字 target/数字线索拒绝、word-boundary 完整词校验、target 必须字母、text 2..32 ASCII 含字母数字、计数意图词。
- `pipelineToJson` 新增：`h5s_ran`、`h5o_called`、`abstain_reason`、`local_safe_text`；abstain 时 `h5o=null`、`h5o_question=""`。
- 校验：`javac` 通过；构建脚本新增 3 项源码检查（无 chat state、无 state_drop/adapter、有 LOCAL_UNKNOWN/我不知道）；模拟器 72/72；主机 parity 25/25 用例（17 非 UI + 5 UI + selfcheck → 见 EMULATOR_EVIDENCE）；Java H5-R/H5-S 与官方 refs（8/8、12/12）及 torch parity 不变。

## 6. 诚实限制（narrow-preview）

- **窄任务预览，不是通用助手**：只支持字符计数与模 16 寄存器/算术计算；不聊天、不写代码、不做知识问答、不联网、无代码模型。
- **数字计数不支持**：`1+13有几个数字` 必须 abstain（已由闸门强制，`digit_count_unsupported`）；任何 target 为数字或问题含「数字/digit」的计数请求都会被拒绝。
- **重复字符路由仍弱**：`strrrrrrrrrrrrr有几个m` H5-R 仍丢首字母（`trrrrrrrrrrrrr`），被 word-boundary 闸门拒绝 → 本地说「我不知道」（不是 0）。这是诚实弃答，不是算对；未修改模型/未加语法解析。
- **H5-O 对生僻计数词复述不完整**：`stobrrrrrrr有几个r` H5-S 正确算出 7，H5-O 输出「 里有 7 个字母 r。」（省略 subject；状态 JSON 含全量 text）。答案正确但句子不完整。
- **H5-S/H5-R 模型限制不变**：H5-S seed 20261219（3-seed 最佳；同生成器合成评测，非独立自然文本基准）；H5-R primary final 路由改写/生词等仍有误差；H5-R→H5-S e2e 见 `evidence_logs/h5r_e2e_final.json`。
- **H5-O v3.2** 仅格式化 [STATE]；输出异常（空/循环）会回退本地「我不知道」。
- **72/72 是构建者自测 + 主机 parity + 陷阱回归**，不是独立盲测；已知陷阱集是固定回归，不参与调参。
- 单轮、CPU only、greedy；真机、arm64 运行时、API 26–33、能耗/温控/NPU 均 UNRUN。
- 旧 v2-preview 文档/证据在 `archive/`（旧 APK 二进制见 git 历史），仅作历史对照（其域外聊天会乱答，已被本版取代）。

## 7. 模拟器证据摘要（72/72，详见 EMULATOR_EVIDENCE.md / emulator_summary.json）

- 设备：AVD `tesseract_api34`（Android 14 / API 34 x86_64 headless，离线）；干净安装；零权限/无 INTERNET；设备内 `libh2cli.so` sha 与 APK 一致；logcat 无 FATAL。
- autorun 21 项：selfcheck 8/8；8 个 domain 用例全部正确且 H5-O 仅在 [STATE] 下调用；5 个截图陷阱（4 abstain + stob 计数 7）；6 个旧聊天用例全部 abstain；2 个消融。
- 真实 UI：`adb input text "Hello H5"` → 发送 → 本地「我不知道」；prefill 草莓 → 3；prefill 算术 R0=7+5 → 12；prefill「你好」→ 本地「我不知道」；prefill「1+13有几个数字」→ 本地「我不知道」；自检按钮 8/8；7 张截图。
- 主机 parity：25/25 用例（20 个 autorun + 5 个 UI，另 selfcheck）与主机 Java/h2cli 逐位一致；abstain 用例主机同样不调用 H5-O（host h5o = null）。
- `torch_parity.json`：21/21 OK（端侧 route/H5-S 结果 vs Python 参考；abstain/route_off 只校验路由一致）。

## 8. 复现

```bash
cd /home/ship-2057/dsh-space/tai
H5/android_v2/scripts/build_h5_apk.sh        # 输出 H5/apk_v2/hydrogen-h5-chat-narrow-preview.apk
python3 H5/android_v2/scripts/run_v2_emulator_test.py   # 需要 tesseract_api34 已启动；输出 72 项 evidence
```

## 9. 文件清单

- `hydrogen-h5-chat-narrow-preview.apk` — 新交付 APK（0.5-narrow-preview）
- `README.md`、`EMULATOR_EVIDENCE.md` — 本文件与证据表
- `emulator_summary.json` — 72 项检查、21 autorun、UI、host parity、限制
- `torch_parity.json` — 端侧 vs Python torch 21/21
- `screenshots/` — `narrow_ui_{home,typed_en,strawberry,arith,ood,trap,selfcheck}.png`
- `evidence_logs/` — emulator_test.log、aapt、source_hashes、host_reference、autorun_cases、ui_cases、logcat、h5s/h5r eval 等
- `AUDIT_5Q.md` — 五问审计（本轮的动因）
- `archive/` — 旧 v2-preview 文档/摘要（历史对照；旧 APK 二进制见 git 历史）
- `SHA256SUMS` — 所有交付文件校验和
- 源码/脚本：`H5/android_v2/`（`app/src/org/hydrogen/h5/*.java`、`scripts/`、`inputs/`、`work/`）
