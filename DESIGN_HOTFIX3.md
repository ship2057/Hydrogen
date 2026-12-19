# Hydrogen H2-hotfixed3 — 设计（停止身份特化；平衡复杂任务 + 超立方执行层）

> 接纳 H2-hotfixed2 真实结论：v4 identity 87.69 但 IR/code/memory/dialogue 全面回归。本轮不覆盖旧目录；AGPL-3.0；身份模型独立保留。

## 1. 模型分工

- **Identity-Target**：v4 hc_rand `0cfd5fe1`（frozen strict 87.69 / Go 87.69）独立保留；h3 新索引重评 85.82；不内嵌 APK；不宣称 Balanced=87.69。
- **Balanced/Complex 主模型**：v5 从零训练，identity≤20%（loaded 14.0%），IR/code 25–30%，memory+long 20–25%，dialogue 10–15%；无 identity 3.0 oversample；无 nameaug；课程 IR+code→all。
- **图像 H1**：H2 r2 18.2107 保留；H1 128 图像分支。
- 发布：Balanced=`tinyllm_hotfix3_hc.h2m`（copy `tinyllm_hotfix3_balanced.h2m`，08c9401a）；Identity v4 可选独立；v3 hc_rand 回退保留。

## 2. 数据

- 7,708（train 6,647/val 552/test 509）：identity 2,661（不补）、dialogue 443（新 task）、IR 1,773、code 1,604（40 新 FD 家族）、memory 957、long 270（timebox +150；低于 +400 目标，如实）；lead 47；code_fd 850；synth 1,587；baseline 5,199 保留。
- containment 0（raw-all-short + normalized/compact/token3 + qline/ids/answers + val/test + code_fd 0 overlap；renamed probes 纳入）；eval 集未变。
- 审计：teacher_split 0；code 1,604/1,604 tests pass；code_fd 850 refs pass；weight scan empty。

## 3. 训练/课程

- stage1 8,000 = IR 4,000 + code 4,000，1200 步；stage2 14,000 = identity 1,960 (14%)/dialogue 1,540 (11%)/IR 3,780 (27%)/code 3,850 (27.5%)/memory 1,750 (12.5%)/long 1,120 (8%)，1600 步 init_from s1；总 2800 步、bs16×ga2、early_stop=0、lr 1e-3→1e-4/8e-4→5e-5、max_seq 1024、K3/C600、seed 20261225。
- 变体 base/hc/hc_rand/nomem；hc 为 T4 content refiner；nomem 为无记忆消融（排除发布选型；理由：Balanced 要求 RAG/memory；规则史披露）。

## 4. 选型（修 bug 史）

- 预注册公式（llm 07:40，权威；identity 排除）：0.30*IR(0.4valid+0.4intent+0.2field)+0.30*Code(0.4 PHcompile+0.3 PHpassall+0.3 FDpassall raw)+0.20*Memory(0.5 retrieval_answer_all+0.5 compression_required_all)+0.20*dialogue；候选 base/hc/hc_rand（nomem 消融）；lead bucket 规则=敏感性。
- 09:04 草稿 bug：code_by_set.pass_all_rate 字符串/整数 bug→0 + memory None → 暂选 base；09:07 修正 PH passall=test_pass_rate（98.5）且 memory=0 → **hc 0.610136 > base 0.596998 > hc_rand 0.590104**；+exec hc 0.617939；bucket 敏感性 hc 0.70412；rules_agree=true；copy hc→base(09:05)→hc(09:07)；无公式变更，仅 bug 修复；已披露。
- 结论：Balanced=hc `08c9401a`；trial-best 未用于发布（预注册）；trial-best 单独报告。

## 5. 目标结果（官方）

- IR **PASS**（hc 97.21/93.85/81.69；base 99.44/94.97；hc_rand 96.65/91.62；H2 92.18/65.92）→ 首次超过 H2；无需 IR 回退。
- code PH **PASS**（hc compile 98.5/pass-all 98.5；base 100/98.5；hc_rand 100/99.5）。
- FD **PASS via execution layer**（raw 0；exec rename hc 13/150=8.67%，base 9/150=6.0%，hc_rand 13/150；nomem 1.33%；raw FAIL 披露）。
- dialogue **FAIL**（53.57/62.50/53.57/65.18；v3 hc_rand h3 72.32/old 75.0；回退 old-index 75.0 作为 mixed policy 单列）。
- memory **FAIL**（RAG-on 0/0/0/0；nomem ablation JSON 1.0/sel .509/answer .0909；RAG-off 反升，RAG 伤 JSON 格式；RAG-off 掉点不成立，披露）。
- identity：Balanced 86.94（base 87.31/hc_rand 87.69/nomem 81.34）单独；v4 identity 独立。

## 6. 超立方/执行层消融

- LLM：hc composite 0.6101 > no_exec(base) 0.5970（drop 0.0131）> random_routing(hc_rand) 0.5901（drop 0.0200）→ no_exec/random 掉点成立。
- RAG：off/random/summary(new idx)/broken(new idx)/permute/sparse(derived idx)；image H2 r2 cell_shuffled_routing/permute_memory/sparse/no_exec/random_routing/broken/full（image-only 标注）；细节 eval README §0f。
- 符号执行层：code 函数名 rename/repair；PH raw 98.5→repair 97.5（PH 用 raw）；FD raw 0→repair 8.67%；PH-renamed raw 0→exec 95–96%；Go -code-rename 与 Python 8/8；FD-renamed exec 6.7–8.0%。
- IR fallback 未触发；dialogue fallback 单列；memory fallback nomem 单列；mixed policy 不混入 raw Balanced。

## 7. 试吃/端侧/验证

- 122 旧行保留（hotfixed1 数据，不可比）+ 100 新 LLM gen0（v5 balanced）=222（LLM 208 + image 14）；无 evolution（时间）；任务桶代理（identity/refusal,dialogue,IR valid+intent,code compile+unit,memory）+ no_refiner/random_routing/no_RAG 消融；primary=task_composite；预注册 proxy 排名单列；trial-best 未用于发布；数据版本记录。
- APK `hydrogen-h2-hotfix3-debug.apk`（org.hydrogen.h2.hotfix3；内嵌 Balanced hc 08c9401a + index fe6ab3c1 + h1_128；-code-rename；零权限/无 INTERNET）；emulator 7/7；Go hc 86.94/base 87.31；Orange Pi arm64；NPU UNRUN；真机/能耗/盲评 UNRUN。
- 独立 verify REPORT 见 `verify/REPORT.md`；旧 H1/H2/h2-hotfixed/h2-hotfixed2 未改；hotfixed3 未 push GitHub。
