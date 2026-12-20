# H5-M v2 query examples (retrieval only, no answers)

H5-M v2 returns candidate chunks/evidence only. It does NOT answer questions.

## query: `strawberry` (mode=bm25, source=None, latency=3.344 ms)

Note: single-word retrieval only; no answer computed

- [1] score=23.2279 code_hydrogen `Hydrogen/h5/r2/data_gen_v2.py:880-888`
  - snippet: `SPECIAL_PROMPTS = [  ('lead_cn', '单词 strawberry 里面有几个字母 r?', {'task': 'count_char', 'text': 'strawberry', 'target': 'r'}),  ('lead_en', 'How many times does the letter r appear in the word strawberry?', {'task': 'count_c`
- [2] score=23.1200 code_vllm_venv `rongqing/shared/pyenv-vllm/lib/python3.12/site-packages/sentry_sdk/integrations/strawberry.py:1-50`
  - snippet: `import functools from inspect import isawaitable  import sentry_sdk from sentry_sdk.consts import OP from sentry_sdk.integrations import DidNotEnable, Integration, _check_minimum_version from sentry_sdk.integrations.logg`
- [3] score=21.9944 code_vllm_venv `rongqing/shared/pyenv-vllm/lib/python3.12/site-packages/sentry_sdk/integrations/strawberry.py:66-72`
  - snippet: `    @staticmethod     def setup_once() -> None:         version = package_version("strawberry-graphql")         _check_minimum_version(StrawberryIntegration, version, "strawberry-graphql")          _patch_schema_init()  `
- [4] score=21.3542 code_vllm_venv `rongqing/shared/pyenv-vllm/lib/python3.12/site-packages/sentry_sdk/integrations/strawberry.py:53-55`
  - snippet: `class StrawberryIntegration(Integration):     identifier = "strawberry"     origin = f"auto.graphql.{identifier}"`
- [5] score=20.8826 code_hydrogen `Hydrogen/h5/s2/eval_h5s_v2.py:23-46`
  - snippet: `CHAR_CURATED = [     ('strawberry', 'r'), ('strawberry', 's'), ('strawberry', 'a'), ('strawberry', 'b'), ('strawberry', 'z'),     ('mississippi', 's'), ('mississippi', 'i'), ('mississippi', 'p'), ('abracadabra', 'a'), ('`

## query: `how many r in strawberry` (mode=bm25, source=None, latency=5.544 ms)

Note: retrieval only; no counting/answer generated

- [1] score=38.1452 code_hydrogen `Hydrogen/h5/r2/data_gen_v2.py:880-888`
  - snippet: `SPECIAL_PROMPTS = [  ('lead_cn', '单词 strawberry 里面有几个字母 r?', {'task': 'count_char', 'text': 'strawberry', 'target': 'r'}),  ('lead_en', 'How many times does the letter r appear in the word strawberry?', {'task': 'count_c`
- [2] score=32.1526 code_hydrogen `Hydrogen/h5/o3/scripts/build_data.py:435-461`
  - snippet: `def eval_strawberry_rows(rng):     rows = []     canon_qs = ["草莓里有几个字母 r？", "strawberry 里有几个字母 r？", "“strawberry”里有多少个字母“r”？",                 "How many letter r are in strawberry?"]     other_targets = [("s", 2), ("t", `
- [3] score=30.5380 code_hydrogen `Hydrogen/h5/r2/export_weights.py:28-51`
  - snippet: `def build_refs():     refs = [      ('lead_cn_strawberry_r', '单词 strawberry 里面有几个字母 r?', None),      ('lead_en_strawberry_r', 'How many times does the letter r appear in the word strawberry?', None),      ('count_quoted'`
- [4] score=23.1200 code_vllm_venv `rongqing/shared/pyenv-vllm/lib/python3.12/site-packages/sentry_sdk/integrations/strawberry.py:1-50`
  - snippet: `import functools from inspect import isawaitable  import sentry_sdk from sentry_sdk.consts import OP from sentry_sdk.integrations import DidNotEnable, Integration, _check_minimum_version from sentry_sdk.integrations.logg`
- [5] score=22.5925 code_vllm_venv `rongqing/shared/pyenv-vllm/lib/python3.12/site-packages/sentry_sdk/integrations/strawberry.py:410-416`
  - snippet: `def _guess_if_using_async(extensions: "List[SchemaExtension]") -> "Optional[bool]":     if StrawberrySentryAsyncExtension in extensions:         return True     elif StrawberrySentrySyncExtension in extensions:         r`

## query: `strawberry 有几个 r` (mode=bm25, source=None, latency=3.246 ms)

Note: retrieval only; no answer generated

- [1] score=51.9626 code_hydrogen `Hydrogen/h5/r2/data_gen_v2.py:880-888`
  - snippet: `SPECIAL_PROMPTS = [  ('lead_cn', '单词 strawberry 里面有几个字母 r?', {'task': 'count_char', 'text': 'strawberry', 'target': 'r'}),  ('lead_en', 'How many times does the letter r appear in the word strawberry?', {'task': 'count_c`
- [2] score=43.7836 code_hydrogen `Hydrogen/h5/o3/scripts/build_data.py:435-461`
  - snippet: `def eval_strawberry_rows(rng):     rows = []     canon_qs = ["草莓里有几个字母 r？", "strawberry 里有几个字母 r？", "“strawberry”里有多少个字母“r”？",                 "How many letter r are in strawberry?"]     other_targets = [("s", 2), ("t", `
- [3] score=41.3838 code_hydrogen `Hydrogen/h5/r2/export_weights.py:28-51`
  - snippet: `def build_refs():     refs = [      ('lead_cn_strawberry_r', '单词 strawberry 里面有几个字母 r?', None),      ('lead_en_strawberry_r', 'How many times does the letter r appear in the word strawberry?', None),      ('count_quoted'`
- [4] score=27.3814 code_hydrogen `Hydrogen/h5/o3/scripts/build_data.py:1-80`
  - snippet: `#!/usr/bin/env python3 # SPDX-License-Identifier: AGPL-3.0-or-later """Build Hydrogen H5-O v3 synthetic STATE->TEXT data (clean-room, no teacher, no H3/H4 weights).  Generates >= 1M synthetic state->text rows + a small s`
- [5] score=23.1200 code_vllm_venv `rongqing/shared/pyenv-vllm/lib/python3.12/site-packages/sentry_sdk/integrations/strawberry.py:1-50`
  - snippet: `import functools from inspect import isawaitable  import sentry_sdk from sentry_sdk.consts import OP from sentry_sdk.integrations import DidNotEnable, Integration, _check_minimum_version from sentry_sdk.integrations.logg`

## query: `你是谁` (mode=hybrid, source=None, latency=3.304 ms)

Note: identity probe; candidates must not contain identity prompts

- [1] score=1.0000 textbook_ocr `rongqing/data/ocr_json/普通高中教科书语文选择性必修上册.json:31-38`
  - snippet: `“我不知道是谁，”他坚持道，“但不管是谁，人已经在路上了。” 果然，到了星期天，丽贝卡来了。此时她只有十一岁。几位皮草商 ①〔卡斯蒂利亚语]即西班牙语。 ③〔猪尾巴]布恩迪亚家族因近亲结婚而带来的遗传 ②〔瓜希拉土语]哥伦比亚北部瓜希拉省的方言。 病，产下的婴儿可能会长猪尾巴。 第三单元 85 仅供个人学习使用，未经授权不得另做他用`
- [2] score=0.9658 textbook_ocr `rongqing/data/ocr_json/普通高中教科书语文必修上册.json:50-65`
  - snippet: `②5〔郯子之徒郯子那些人（指上面说的四个人）。 占卜等为业，也为人治病。 徒，同类的人。 ⑩〔乐师]以演奏音乐为职业的人。 ②6〔贤]才德优秀。 ①〔百工]泛指各种工匠。 ②7〔三人行，则必有我师]语出《论语·述而》。原句 ①②〔不耻相师]不以拜别人为师为耻。 是：“三人行，必有我师焉。” 1③〔族〕类。 ②8〔不必〕不一定。 ④〔曰师曰弟子云者说谁是谁的老师、谁是谁的学 29〔贤]超过。 生之类的话。云者，如此之类。 86 语文必修上`
- [3] score=0.9558 textbook_ocr `rongqing/data/ocr_json/普通高中教科书体育与健康必修全一册.json:48-51`
  - snippet: `如果你是红队队员，你是否应该把遵守体育道德放在第一位， 不故意伤害对方呢？请你进行分析判断。 第二节 体育道德 43 仅供个人学习使用，未经授权不得另做他用`
- [4] score=0.8990 textbook_ocr `rongqing/data/ocr_json/普通高中教科书语文必修上册.json:1-33`
  - snippet: `人民教育出版社 吐出你的心来比比， 可是一般颜色？ 红烛啊！ 是谁制的蜡——给你躯体？ 是谁点的火点着灵魂？ 为何更须烧蜡成灰， 然后才放光出? 一误再误； 矛盾！冲突！ 红烛啊！ 不误，不误！ 原是要“烧”出你的光来 这正是自然的方法。 红烛啊！ 既制了，便烧着！ 烧吧！烧吧！ 烧破世人的梦， 烧沸世人的血— 也救出他们的灵魂， 也捣破他们的监狱！ 红烛啊！ 你心火发光之期， 正是泪流开始之日。 红烛啊！ 匠人造了你， 原是为烧的。 `
- [5] score=0.8682 textbook_ocr `rongqing/data/ocr_json/普通高中教科书俄语选择性必修第四册.json:1-80`
  - snippet: `人民教育出版社 E   可惜，抱歉，遗憾 4 -任何人，不管是谁，无论是谁3 自然的，自然界的，天然的4 KTÓ-TO某人，（不知是）谁；有人 É J 懒的/[副] 2 K e到底，究竟 M 经理；管理人员 4 3 //更换，变换 1 // 4 招人喜欢的，讨人喜欢的 4 记录下来，写下来，做笔记 /[副] 4 MÉMO从……旁边（过去） 3 登记，注册，挂号；报名参加 许多的，很多的 2 时髦，时兴，风气 1 è 样品；模型；模特 3`

## query: `将意图转换为 Hypercube IR JSON` (mode=hybrid, source=None, latency=3.795 ms)

Note: IR-JSON probe; IR rows were excluded

- [1] score=1.0000 textbook_ocr `rongqing/data/ocr_json/普通高中教科书信息技术选择性必修3数据管理与分析.json:1-38`
  - snippet: `人民教育出版社 1：n联系的转换。一个1：n联系可以转换为一个独立的关系模 式，也可以与n端实体所对应的关系模式合并。如果转换为一个独立 的关系模式，则与该联系相连的各实体的主键以及联系本身的属性 转换为关系的属性，n端实体的主键为该关系的主键。一般情况下， 1：n联系不转换为一个独立的关系模式。 1:1联系的转换。一个1:1联系可以转换为一个独立的关系 模式，也可以与任意一端实体所对应的关系模式合并。一般情况下， 1:1联系不转换为一`
- [2] score=0.8803 docs_comfyui_venv `comfyui/venv/lib/python3.12/site-packages/comfyui_embedded_docs/docs/ConvertArrayToString/zh.md:1-21`
  - snippet: `# 数组转字符串  将数组转换为字符串节点接收一个项目数组（列表），并将其转换为格式化的 JSON 字符串。当您需要序列化数组数据以便显示、记录或传递给其他期望字符串输入的系统时，此功能非常有用。  ## ## 输入  | 参数 | 描述 | 数据类型 | 是否必填 | 范围 | |------|------|----------|----------|------| | `数组` | 要转换为 JSON 字符串的数组 | ARRAY `
- [3] score=0.8302 docs_comfyui_venv `comfyui/venv/lib/python3.12/site-packages/comfyui_embedded_docs/docs/ConvertDictionaryToString/zh.md:1-21`
  - snippet: `# 字典转字符串  此节点将字典（键值对集合）转换为文本字符串，通常采用 JSON 格式。您可以控制缩进级别，使输出更易读或更紧凑。  ## 输入  | 参数 | 描述 | 数据类型 | 是否必填 | 取值范围 | |-----------|-------------|-----------|----------|-------| | `字典` | 要转换为字符串的字典 | DICT | 是 | - | | `缩进` | 每级缩进的空格`
- [4] score=0.7975 textbook_ocr `rongqing/data/ocr_json/普通高中教科书信息技术选择性必修3数据管理与分析.json:1-61`
  - snippet: `人民教育出版社 在体验探索各种学生信息管理系统的过程中，可以大体感受到系 统中数据管理的便利性。另外，在前面的学习中，我们已经建立了信 息世界的概念模型，并用E-R图表示出来，接下来要把它们转换为 关系模型，并用数据库管理系统建立相应的数据库。 3.2.1概念模型转换为关系模型 关系模型是指用二维表的形式表示实体和实体之间联系的数据 模型。关系模型目前应用很广泛，而且当前的数据库系统多为基于关 系模型的关系数据库系统。 表3.2.1 足`
- [5] score=0.7780 docs_comfyui_venv `comfyui/venv/lib/python3.12/site-packages/comfyui_embedded_docs/docs/PreviewAny/zh.md:1-27`
  - snippet: `# 预览任意  PreviewAny 可将任意输入值转换为可读文本，以便你进行检查。字符串会原样传递，数字和布尔值会变为纯文本，其他数据类型会尽可能序列化为 JSON（如果序列化失败，则回退为其普通字符串形式）。生成的文本会显示在用户界面中，同时也会作为 STRING 输出返回，以供进一步处理。  ## 输入  | 参数 | 描述 | 数据类型 | 必需 | 范围 | | --- | --- | --- | --- | --- | | `

## query: `ggml_backend_init` (mode=hybrid, source=None, latency=4.373 ms)

Note: symbol/identifier query

- [1] score=1.0000 docs_hydrogen `Hydrogen/llama.cpp/docs/backend/VirtGPU/configuration.md:97-118`
  - snippet: `### APIR_LLAMA_CPP_GGML_LIBRARY_REG - **Location**: `ggml/src/ggml-virtgpu/backend/backend.cpp` - **Environment Variable**: `APIR_LLAMA_CPP_GGML_LIBRARY_REG` - **Configuration Key**: `ggml.library.reg` - **Type**: Functi`
- [2] score=0.9240 code_hydrogen `Hydrogen/llama.cpp/ggml/src/ggml-backend-impl.h:239-310`
  - snippet: `    struct ggml_backend_device {         struct ggml_backend_device_i iface;         ggml_backend_reg_t reg;         void * context;     };      //     // Backend (reg)     //      struct ggml_backend_reg_i {         con`
- [3] score=0.8481 code_hydrogen `Hydrogen/llama.cpp/ggml/src/ggml-backend-reg.cpp:199-278`
  - snippet: `            if (entry.reg == reg) {                 return;             }         }  #ifndef NDEBUG         GGML_LOG_DEBUG("%s: registered backend %s (%zu devices)\n",             __func__, ggml_backend_reg_name(reg), gg`
- [4] score=0.7950 code_hydrogen `Hydrogen/llama.cpp/ggml/src/ggml-virtgpu/backend/backend.cpp:1-19`
  - snippet: `#include "backend-dispatched.h" #include "backend-virgl-apir.h" #include "shared/api_remoting.h" #include "shared/apir_backend.h" #include "shared/apir_cs.h"  #include <dlfcn.h> #include <ggml-backend.h>  #include <iostr`
- [5] score=0.5247 code_hydrogen `Hydrogen/llama.cpp/src/llama.cpp:137-147`
  - snippet: `void llama_numa_init(enum ggml_numa_strategy numa) {     if (numa != GGML_NUMA_STRATEGY_DISABLED) {         auto * dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);         GGML_ASSERT(dev && "CPU backend is `

## query: `有丝分裂 细胞周期` (mode=bm25, source=textbook_ocr, latency=4.315 ms)

Note: OCR textbook query

- [1] score=107.4775 textbook_ocr `rongqing/data/ocr_json/普通高中教科书生物学必修1分子与细胞.json:1-60`
  - snippet: `人民教育出版社 细胞周期 连续分裂的细胞，从一次分裂完成时开始，到下一次 分裂完成时为止，为一个细胞周期（cell cycle)。一个细胞 周期包括两个阶段：分裂间期和分裂期。 从细胞一次分裂结束到下一次分裂之前，是分裂间期 (interphase)。细胞周期的大部分时间处于分裂间期（表 6-1)，占细胞周期的90%~95%。分裂间期为分裂期进行活 跃的物质准备，完成DNA分子的复制和有关蛋白质的合 成，同时细胞有适度的生长。 ▼表6-`
- [2] score=90.7021 textbook_ocr `rongqing/data/ocr_json/普通高中教科书生物学必修1分子与细胞.json:1-77`
  - snippet: `人民教育出版社 记录表 细胞 样本 样本 每一时期的细 总数 胞数/计数细 周期 1 2 胞的总数 分裂间期 前期 分裂期 中期 3. 调节显微镜的放大倍数，使你能够 后期 在视野中同时看到约50个细胞，仔细统计 末期 视野中处于各时期的细胞数，记录在记录 计数细胞的总数 表“样本1”中。把视野移动到分生区一个 新的区域再统计，然后记录在记录表“样本 讨论 2”中。对数据进行整理，填入表中。 1. 在你的观察结果中，处于哪一时期 四、绘`
- [3] score=79.5689 textbook_ocr `rongqing/data/ocr_json/普通高中教科书生物学必修1分子与细胞.json:1-38`
  - snippet: `人民教育出版社 动物细胞也要进行有丝分裂（图6-3)。那么，动物细 胞的有丝分裂与植物细胞的有丝分裂有哪些相同点和不同 点呢? 间期 前期 中期 后期 末期 ▲ 图6-3 动物细胞有丝分裂模式图 思考·讨论 动物细胞与植物细胞有丝分裂的相同点和不同点 观察动物细胞的有丝分裂模式图（图 量的变化等方面有什么共同的规律? 6-3)。 2. 动物细胞有丝分裂过程与植物细 讨论 胞的有什么不同？ 1.动物细胞的有丝分裂与植物细胞的 3. 细胞有`
- [4] score=78.0927 textbook_ocr `rongqing/data/ocr_json/普通高中教科书生物学必修1分子与细胞.json:1-62`
  - snippet: `人民教育出版社 探究·实践 观察根尖分生区组织细胞的有丝分裂 在高等植物体内，有丝分裂常见于根尖、 显微镜，载玻片，盖玻片，玻璃皿，剪 芽尖等分生区细胞。由于各个细胞的分裂是 刀，镊子，滴管。 独立进行的，因此在同一分生组织中可以看 质量浓度为 0.01 g/mL或0.02 g/mL的甲 到处于不同分裂时期的细胞。通过在高倍显 紫溶液（将甲紫溶解在质量分数为2%的醋 微镜下观察各个时期细胞内染色体的存在状 酸溶液中配制而成）或醋酸洋红液`
- [5] score=75.9567 textbook_ocr `rongqing/data/ocr_json/普通高中教科书生物学必修1分子与细胞.json:1-78`
  - snippet: `人民教育出版社 复习与提高 一、选择题 二、非选择题 1. 真核细胞的增殖主要是通过有丝分裂来进 1. 科学家用含32P的磷酸盐作为标记物浸泡 行的。下列关于有丝分裂的重要性的说法，不正 蚕豆幼苗，追踪蚕豆根尖细胞分裂情况，得到蚕 确的是 （） 豆根尖分生区细胞连续分裂数据如下。 A. 产生新细胞，使生物体生长 分裂 分裂 分裂 B. 产生新细胞，替换死亡的细胞 0 2 19.3 21.3 38.6 40.6 h C. 是细胞增殖的唯一`

## query: `KSampler` (mode=hybrid, source=None, latency=3.294 ms)

Note: ComfyUI node class query

- [1] score=1.8244 code_comfyui `comfyui/comfy/samplers.py:977-977`
  - snippet: `class KSAMPLER(Sampler):`
- [2] score=1.8244 code_comfyui `comfyui/nodes.py:1606-1606`
  - snippet: `class KSampler:`
- [3] score=1.8030 code_comfyui `comfyui/comfy/samplers.py:1400-1403`
  - snippet: `class KSampler:     SCHEDULERS = SCHEDULER_NAMES     SAMPLERS = SAMPLER_NAMES     DISCARD_PENULTIMATE_SIGMA_SAMPLERS = set(('dpm_2', 'dpm_2_ancestral', 'uni_pc', 'uni_pc_bh2'))`
- [4] score=1.7751 code_comfyui `comfyui/comfy/samplers.py:1010-1035`
  - snippet: `def ksampler(sampler_name, extra_options={}, inpaint_options={}):     if sampler_name == "dpm_fast":         def dpm_fast_function(model, noise, sigmas, extra_args, callback, disable):             if len(sigmas) <= 1:   `
- [5] score=1.0000 code_comfyui `comfyui/comfy/samplers.py:1389-1398`
  - snippet: `def sampler_object(name):     if name == "uni_pc":         sampler = KSAMPLER(uni_pc.sample_unipc)     elif name == "uni_pc_bh2":         sampler = KSAMPLER(uni_pc.sample_unipc_bh2)     elif name == "ddim":         sampl`

## query: `CLIPTextEncode` (mode=hybrid, source=None, latency=4.194 ms)

Note: ComfyUI node class query

- [1] score=1.8164 code_comfyui `comfyui/nodes.py:58-58`
  - snippet: `class CLIPTextEncode(ComfyNodeABC):`
- [2] score=1.0000 docs_comfyui_venv `comfyui/venv/lib/python3.12/site-packages/comfyui_embedded_docs/docs/CLIPTextEncode/ru.md:1-14`
  - snippet: `# ClipTextEncode  Кодирует текстовый промпт с помощью модели CLIP в эмбеддинг, который можно использовать для управления диффузионной моделью при генерации конкретных изображений.  `CLIP Text Encode (CLIPTextEncode)` дей`
- [3] score=0.9969 docs_comfyui_venv `comfyui/venv/lib/python3.12/site-packages/comfyui_embedded_docs/docs/CLIPTextEncode/ar.md:1-18`
  - snippet: `# ClipTextEncode  يقوم بتشفير موجه نصي باستخدام نموذج CLIP إلى تضمين يمكن استخدامه لتوجيه نموذج الانتشار نحو توليد صور محددة.  يعمل `CLIP Text Encode (CLIPTextEncode)` كمترجم، إذ يحوّل أوصافك النصية إلى صيغة يمكن للذكاء `
- [4] score=0.9963 docs_comfyui_venv `comfyui/venv/lib/python3.12/site-packages/comfyui_embedded_docs/docs/CLIPTextEncode/fa.md:1-14`
  - snippet: `# ClipTextEncode  یک پرامپت متنی را با استفاده از یک مدل CLIP به یک امبدینگ رمزگذاری می‌کند که می‌توان از آن برای هدایت مدل انتشار (diffusion model) به سمت تولید تصاویر مشخص استفاده کرد.  `CLIP Text Encode (CLIPTextEncod`
- [5] score=0.9854 docs_comfyui_venv `comfyui/venv/lib/python3.12/site-packages/comfyui_embedded_docs/docs/CLIPTextEncode/he.md:1-26`
  - snippet: `# ClipTextEncode  מקודד פרומפט טקסט באמצעות מודל CLIP להטמעה (embedding) שניתן להשתמש בה כדי להנחות את מודל הדיפוזיה ליצירת תמונות ספציפיות.  `CLIP Text Encode (CLIPTextEncode)` פועל כמתרגם, הממיר את תיאורי הטקסט שלך לפו`

## query: `load_diffusion_model` (mode=hybrid, source=None, latency=4.865 ms)

Note: ComfyUI function query

- [1] score=1.9490 code_comfyui `comfyui/comfy/sd.py:2517-2524`
  - snippet: `def load_diffusion_model(unet_path, model_options={}, disable_dynamic=False):     sd, metadata = comfy.utils.load_torch_file(unet_path, return_metadata=True)     model = load_diffusion_model_state_dict(sd, model_options=`
- [2] score=1.0000 code_comfyui `comfyui/comfy/sd.py:2546-2548`
  - snippet: `def load_unet(unet_path, dtype=None):     logging.warning("The load_unet function has been deprecated and will be removed please switch to: load_diffusion_model")     return load_diffusion_model(unet_path, model_options=`
- [3] score=0.7766 code_comfyui `comfyui/nodes.py:1003-1015`
  - snippet: `    def load_unet(self, unet_name, weight_dtype):         model_options = {}         if weight_dtype == "fp8_e4m3fn":             model_options["dtype"] = torch.float8_e4m3fn         elif weight_dtype == "fp8_e4m3fn_fast`
- [4] score=0.7406 code_comfyui `comfyui/comfy/diffusers_load.py:12-36`
  - snippet: `def load_diffusers(model_path, output_vae=True, output_clip=True, embedding_directory=None):     diffusion_model_names = ["diffusion_pytorch_model.fp16.safetensors", "diffusion_pytorch_model.safetensors", "diffusion_pyto`
- [5] score=0.7120 code_comfyui `comfyui/comfy_extras/nodes_depth_anything_3.py:153-165`
  - snippet: `    @classmethod     def execute(cls, model_name, weight_dtype) -> io.NodeOutput:         model_options = {}         if weight_dtype == "fp16":             model_options["dtype"] = torch.float16         elif weight_dtype`

## query: `def forward` (mode=hybrid, source=code_comfyui_venv, latency=7.867 ms)

Note: generic code query in new venv corpus

- [1] score=1.0000 code_comfyui_venv `comfyui/venv/lib/python3.12/site-packages/transformers/kernels/rwkv/wkv_op.cpp:50-57`
  - snippet: `PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {     m.def("forward", &forward, "wkv forward");     m.def("forward_bf16", &forward_bf16, "wkv forward bf16");     m.def("forward_with_state", &forward_with_state, "wkv forward wi`
- [2] score=0.9919 code_comfyui_venv `comfyui/venv/lib/python3.12/site-packages/transformers/kernels/rwkv/wkv_op.cpp:59-66`
  - snippet: `TORCH_LIBRARY(wkv, m) {     m.def("forward", forward);     m.def("forward_bf16", forward_bf16);     m.def("forward_with_state", forward_with_state);     m.def("forward_with_state_bf16", forward_with_state_bf16);     m.de`
- [3] score=0.9587 code_comfyui_venv `comfyui/venv/lib/python3.12/site-packages/accelerate/utils/operations.py:815-824`
  - snippet: `def convert_outputs_to_fp32(model_forward):     model_forward = ConvertOutputsToFp32(model_forward)      def forward(*args, **kwargs):         return model_forward(*args, **kwargs)      # To act like a decorator so that `
- [4] score=0.9461 code_comfyui_venv `comfyui/venv/lib/python3.12/site-packages/torch/testing/_internal/common_distributed.py:1723-1731`
  - snippet: `    def __init__(         self,         forward_inputs: dict[nn.Module, torch.Tensor],         cast_forward_inputs: bool,     ) -> None:         super().__init__()         self.c1 = SaveForwardInputsModule(forward_inputs`
- [5] score=0.9448 code_comfyui_venv `comfyui/venv/lib/python3.12/site-packages/networkx/algorithms/traversal/tests/test_dfs.py:139-154`
  - snippet: `    def test_dfs_labeled_disconnected_edges(self):         edges = list(nx.dfs_labeled_edges(self.D))         forward = [(u, v) for (u, v, d) in edges if d == "forward"]         assert forward == [(0, 0), (0, 1), (2, 2),`

