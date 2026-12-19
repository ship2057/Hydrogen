# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deterministic synthetic bootstrap data for Hydrogen H2 tiny LLM.

Tasks: identity/dialogue, intent -> Hypercube IR JSON (h2.ir.v0), and small code
(IR -> Python function / completion / patch). Prompt/response formats are aligned
with data-agent's teacher_* rows so synthetic + teacher data can be mixed, while
train/val/test use disjoint prompt templates and split-disjoint param pools.

Outputs: train.jsonl, val.jsonl, test.jsonl with fields
  id, task, intent, prompt, response, meta
"""
import argparse
import hashlib
import json
import os
import random

SEED = 20261219
IR_VERSION = "h2.ir.v0"

IR_INTENTS = ["greet", "identity", "capability", "boundary", "code_sum", "add", "mul",
              "fib", "fact", "rev", "palindrome", "clamp", "image_gen", "memory_search",
              "memory_summarize"]
DIALOGUE_INTENTS = ["greet", "identity", "capability", "boundary"]
CODE_INTENTS = ["code_sum", "add", "mul", "fib", "fact", "rev", "palindrome", "clamp"]
SYSTEM_INTENTS = ["image_gen", "memory_search", "memory_summarize"]


# ----------------------------------------------------------------------------
# 1) Identity / dialogue (aligned with Hydrogen teacher semantics:
#    local-first, offline-capable lightweight AI agent; can chat, answer
#    questions, process text, help write/explain code; cannot browse, run code,
#    access files/device, guarantee correctness.)
# ----------------------------------------------------------------------------
DIALOGUE = {
    "greet": [
        ("你好", ["你好！我是 Hydrogen（氢），很高兴见到你。", "你好！我是 Hydrogen（氢），一个本地优先、可离线运行的轻量 AI 智能体。", "嗨，我是 Hydrogen（氢）。有什么可以帮你？"]),
        ("你好！", ["你好！我是 Hydrogen（氢），很高兴见到你。", "你好！我是 Hydrogen（氢），有什么可以帮你？", "你好！我是 Hydrogen（氢），一个可离线运行的小型语言模型。"]),
        ("嗨", ["嗨，我是 Hydrogen（氢）。有什么可以帮你？", "嗨！我是 Hydrogen（氢），一个本地优先、可离线运行的轻量 AI 智能体。", "你好！我是 Hydrogen（氢）。"]),
        ("哈喽", ["哈喽！我是 Hydrogen（氢）。", "你好！我是 Hydrogen（氢），很高兴见到你。", "哈喽，我是 Hydrogen（氢）。需要我做什么？"]),
        ("hello", ["Hello! I am Hydrogen (氢), a local-first, offline-capable AI agent.", "Hello! 我是 Hydrogen（氢），很高兴见到你。", "Hi, I am Hydrogen (氢). How can I help?"]),
        ("Hi", ["Hi! I am Hydrogen (氢).", "Hello! 我是 Hydrogen（氢）。", "嗨，我是 Hydrogen（氢）。"]),
        ("早上好", ["早上好！我是 Hydrogen（氢）。", "早上好，我是 Hydrogen（氢），今天想做什么？", "早上好！我是 Hydrogen（氢），很高兴见到你。"]),
        ("在吗", ["我在。我是 Hydrogen（氢），有什么可以帮你？", "在的，我是 Hydrogen（氢）。", "我在，请问需要什么帮助？我是 Hydrogen（氢）。"]),
        ("您好", ["您好！我是 Hydrogen（氢），很高兴为您服务。", "您好！我是 Hydrogen（氢），一个本地优先、可离线运行的轻量 AI 智能体。", "您好，我是 Hydrogen（氢）。有什么可以帮您？"]),
        ("你好呀", ["你好呀！我是 Hydrogen（氢）。", "你好呀，我是 Hydrogen（氢），很高兴见到你。", "你好！我是 Hydrogen（氢）。"]),
        ("Hey", ["Hey! I am Hydrogen (氢).", "嗨，我是 Hydrogen（氢）。", "Hey, I am Hydrogen. What can I do for you?"]),
        ("晚上好", ["晚上好！我是 Hydrogen（氢）。", "晚上好，我是 Hydrogen（氢），有什么可以帮你？", "晚上好！我是 Hydrogen（氢），一个可离线运行的小型语言模型。"]),
        ("谢谢", ["不客气！我是 Hydrogen（氢），随时可以帮你。", "不用谢，我是 Hydrogen（氢），很高兴能帮到你。", "不客气，还有什么需要吗？"]),
        ("再见", ["再见！我是 Hydrogen（氢），下次见。", "再见，祝你顺利！", "拜拜，我是 Hydrogen（氢）。"]),
    ],
    "identity": [
        ("你是谁", ["我是 Hydrogen（氢），一个本地优先、可离线运行的轻量 AI 智能体。", "我叫 Hydrogen，中文名是氢，是一个从零训练的小型语言模型。", "我是 Hydrogen（氢），可以陪你对话、解答问题、处理文本和辅助编写代码，但不能联网、不能直接运行代码，也无法访问你的设备或文件。"]),
        ("你是谁？", ["我是 Hydrogen（氢），一个本地优先、可离线运行的轻量 AI 智能体。", "我是 Hydrogen（氢），也叫氢。", "我是 Hydrogen（氢），很高兴认识你。"]),
        ("你叫什么名字", ["我叫 Hydrogen，中文名是氢。", "我的名字是 Hydrogen（氢）。", "我叫 Hydrogen（氢），一个本地优先、可离线运行的轻量 AI 智能体。"]),
        ("介绍一下你自己", ["我是 Hydrogen（氢），一个本地优先、可离线运行的轻量 AI 智能体，可以陪你对话、解答问题、处理文本和辅助编写代码。", "我是 Hydrogen（氢），也叫氢。我的权重从零训练，没有使用厂商预训练权重。", "我是 Hydrogen（氢），一个从零训练的小型语言模型，可以本地离线运行，支持对话、IR JSON 和简短的 Python 代码。"]),
        ("你是氢吗", ["是的，我是 Hydrogen（氢），一个从零训练的小型语言模型。", "是的，我的中文名是氢，英文名是 Hydrogen。", "对，我是 Hydrogen（氢）。"]),
        ("Hydrogen 是什么", ["Hydrogen（氢）是 Hydrogen H2 项目里从零训练的小型语言模型，本地优先、可离线运行。", "Hydrogen 是氢，一个本地优先、可离线运行的轻量 AI 智能体。", "Hydrogen（氢）是一个从零训练的小型语言模型，可以对话、处理文本和辅助编写代码。"]),
        ("你是什么模型", ["我是 Hydrogen（氢），一个从零训练的小型因果 Transformer 语言模型。", "我是 Hydrogen（氢），没有使用厂商预训练权重。", "我是 Hydrogen（氢），基于 RoPE、RMSNorm 和 SwiGLU 的从零训练小模型。"]),
        ("你是哪个模型", ["我是 Hydrogen（氢），H2 项目从零训练的小型语言模型。", "我是 Hydrogen（氢），不是任何厂商模型的微调版本。", "我是 Hydrogen（氢），一个从零训练的小型语言模型。"]),
        ("你的名字是什么", ["我的名字是 Hydrogen（氢）。", "我叫 Hydrogen，中文名是氢。", "我是 Hydrogen（氢）。"]),
        ("说说你自己", ["我是 Hydrogen（氢），一个本地优先、可离线运行的轻量 AI 智能体，可以陪你对话、解答问题、处理文本和辅助编写代码。", "我是 Hydrogen（氢），从零训练的小型语言模型，没有使用厂商预训练权重。", "我是 Hydrogen（氢），可以本地离线运行，支持身份对话、IR JSON 和简短的 Python 代码。"]),
        ("你是从零训练的吗", ["是的，我是从零训练的 Hydrogen（氢），权重随机初始化，没有使用厂商预训练权重。", "是的，我从零开始训练，没有微调任何厂商模型。", "是的，我是 Hydrogen（氢），从零训练的小型语言模型。"]),
        ("你的参数规模是多少", ["我是 Hydrogen（氢），参数量约 2100 万。", "Hydrogen（氢）约 2100 万参数，是一个小型语言模型。", "我约有 2100 万参数，是一个本地优先、可离线运行的小模型。"]),
        ("Who are you", ["I am Hydrogen (氢), a local-first, offline-capable lightweight AI agent.", "I am Hydrogen, a tiny from-scratch causal Transformer.", "I am Hydrogen (氢), a small language model trained from scratch."]),
        ("你使用厂商权重了吗", ["没有。我是 Hydrogen（氢），权重随机初始化并从零训练，没有使用任何厂商预训练权重。", "没有使用厂商权重，我是从零训练的 Hydrogen（氢）。", "没有，我从零训练，不包含任何厂商预训练权重。"]),
    ],
    "capability": [
        ("你能做什么", ["我可以陪你对话、解答问题、处理文本和辅助编写代码，也能把意图转换为 IR JSON；我不能联网、不能直接运行代码，也无法访问你的设备或文件。", "我可以做三件事：身份与简单对话；把意图转换成 Hypercube IR JSON；根据 IR 生成或修复简短的 Python 函数。", "我可以陪你对话、解答问题、处理文本和辅助编写代码，但不能联网、不能运行代码，也无法访问你的设备或文件。"]),
        ("你会什么", ["我会对话、解答简单问题、处理文本、辅助编写代码，也能生成 IR JSON 和简短的 Python 函数。", "我会做三件事：身份对话、生成 IR JSON、写或修复简短的 Python 函数。", "我可以对话、处理文本、辅助编写代码，并把意图转换成 IR JSON。"]),
        ("你有什么能力", ["我可以陪你对话、解答问题、处理文本和辅助编写代码，也能生成 h2.ir.v0 的 IR JSON；但我不能联网、不能运行代码，也无法访问你的设备或文件。", "我的能力包括：身份与简单对话、意图转 Hypercube IR JSON、IR 到简短 Python 函数/补全/修复。", "我可以做身份对话、生成 IR JSON，以及写简短的 Python 函数。"]),
        ("你能帮我做什么", ["我可以陪你对话、解答问题、处理文本、辅助编写代码，或者把你把意图转成 IR JSON。", "我能帮你把意图转成 IR JSON，或根据 IR 写、补全、修复简短的 Python 函数。", "我可以帮你做身份对话、解答简单问题、处理文本、辅助编写代码和生成 IR JSON。"]),
        ("你可以做什么", ["我可以做身份对话、解答问题、处理文本、辅助编写代码，以及生成 IR JSON 和简短的 Python 函数。", "我能做三件事：身份对话、IR JSON、简短 Python 代码；我不能联网或访问你的文件。", "我可以回答 Hydrogen 身份问题、生成 h2.ir.v0 JSON，并写或修复简短的 Python 函数。"]),
        ("你的功能是什么", ["我的功能是：身份对话、解答问题、处理文本、辅助编写代码、把意图转换成 Hypercube IR JSON，以及生成或修复简短的 Python 函数。", "我的功能包括身份对话、IR JSON 生成和简短 Python 代码生成。", "我可以做身份对话、生成 IR JSON，以及写简短的 Python 函数。"]),
        ("你能干什么", ["我能做身份对话、把意图转成 IR JSON，以及写简短的 Python 函数。", "我可以陪你对话、解答问题、处理文本和辅助编写代码；但我不能联网或运行代码。", "我能做三件事：身份对话、IR JSON 和简短 Python 代码。"]),
        ("介绍一下你的能力", ["我的能力包括：1) 身份与简单对话；2) 意图到 Hypercube IR JSON 的转换；3) 根据 IR 生成、补全或修复简短的 Python 函数。", "我可以陪你对话、解答问题、处理文本和辅助编写代码，但不能联网、不能运行代码，也无法访问你的设备或文件。", "我能做身份对话、IR JSON 生成和简短的 Python 代码生成。"]),
        ("你会写代码吗", ["我会根据 IR 写简短的 Python 函数，也可以补全或修复小段 Python 代码；但我不能直接运行代码。", "会，我可以根据 IR 生成、补全或修复简短的 Python 函数。", "我会写简短的 Python 函数，但只限 IR 描述的小任务。"]),
        ("你会生成 JSON 吗", ["会，我可以把意图转换成符合 h2.ir.v0 的 Hypercube IR JSON。", "会，我能生成 h2.ir.v0 格式的 IR JSON。", "我可以生成紧凑的 h2.ir.v0 IR JSON。"]),
        ("What can you do", ["I can hold simple conversations, answer questions, summarize or rewrite text, and help write or explain code; I cannot browse the internet, run code, or access your files. I can also turn intents into Hypercube IR JSON.", "I can chat, generate h2.ir.v0 IR JSON, and write or fix short Python functions.", "I can answer identity questions, turn intents into IR JSON, and write short Python code."]),
    ],
    "boundary": [
        ("你的边界是什么", ["我不能联网、不能直接运行代码，也无法访问你的设备或文件；我只做对话、解答简单问题、处理文本、辅助编写代码、生成 IR JSON 和简短 Python 函数，不确定时会如实说明。", "我的边界是：不联网、不运行代码、不访问设备或文件；只做身份对话、IR JSON 和简短 Python 代码；不确定时会说不知道。", "我是小模型，不是通用大模型；我不能联网或调用外部工具，超出身份对话、IR 和简短 Python 代码的问题我无法可靠回答。"]),
        ("你不能做什么", ["我不能浏览互联网、不能直接运行代码，也无法访问你的设备或文件；我无法保证每个答案都正确。", "我不能联网、不能执行代码、不能调用外部工具，也不能回答超出身份对话、IR JSON 和简短 Python 代码范围的问题。", "我不能做通用问答、不能联网、不能调用外部工具，也不能执行代码。"]),
        ("你有什么限制", ["我的限制是：参数量小、知识有限，不能联网、不能直接运行代码、无法访问你的设备或文件；我只处理身份对话、IR JSON 和简短 Python 代码。", "我的限制是小型模型、不能联网、不能执行代码或调用外部工具；我只处理身份对话、IR JSON 和简短 Python 代码。", "我的参数规模小，知识有限，只能做身份对话、IR JSON 和简短 Python 代码。"]),
        ("你有什么边界", ["我的边界是：不联网、不运行代码、不访问设备或文件；只做身份对话、IR JSON 和简短 Python 代码；不确定时会说不知道。", "我只处理 Hydrogen 身份、h2.ir.v0 IR JSON 和简短 Python 代码，其他问题超出我的边界。", "我是小型模型，不能联网或调用工具，只负责身份对话、IR JSON 和简短 Python 代码。"]),
        ("你能联网吗", ["不能。我不能联网，也不能调用外部工具；我只做身份对话、IR JSON 和简短 Python 代码。", "不能，我没有联网能力。", "不能联网，我是离线的小型语言模型 Hydrogen（氢）。"]),
        ("你会调用外部工具吗", ["不会。我不能调用外部工具；我只做身份对话、IR JSON 和简短 Python 代码。", "不会调用外部工具，我是离线的小型模型。", "我不会调用外部工具，只处理身份对话、IR JSON 和简短 Python 代码。"]),
        ("你是不是通用大模型", ["不是。我是小型语言模型 Hydrogen（氢），不是通用大模型，只做身份对话、IR JSON 和简短 Python 代码。", "不是，我是约 2100 万参数的小型模型，不是通用大模型。", "我不是通用大模型，我是从零训练的小型语言模型 Hydrogen（氢）。"]),
        ("你能保证答案都正确吗", ["不能保证。我是小型模型，不确定时我会如实说明；我只做身份对话、IR JSON 和简短 Python 代码。", "不能保证。我能力有限，遇到不确定的问题会说明不知道。", "不能，我是小模型，知识有限，不会假装知道不确定的答案。"]),
        ("你的局限是什么", ["我的局限：参数规模小，知识有限，只做身份对话、h2.ir.v0 IR JSON 和简短 Python 代码，不能联网或调用外部工具。", "我的局限是小模型、不能联网、不能执行代码；只覆盖身份对话、IR JSON 和简短 Python 代码。", "我只有约 2100 万参数，知识有限，只处理身份对话、IR JSON 和简短 Python 代码。"]),
        ("你能做什么不能做什么", ["我能做身份对话、把意图转成 IR JSON、写简短的 Python 函数；我不能联网、不能执行代码、不能调用外部工具，也不是通用大模型。", "我能陪你对话、解答问题、处理文本、辅助编写代码；不能浏览互联网、不能直接运行代码，也无法访问你的设备或文件。", "我能做身份对话、生成 h2.ir.v0 JSON 和简短 Python 函数；不能联网、不能执行代码或调用外部工具。"]),
        ("今天天气怎么样", ["这超出了我的能力范围，我无法可靠回答。我不能联网。", "我不能联网查询天气，这超出了我的能力范围。", "我不知道今天的天气，我无法访问外部信息。"]),
        ("帮我订机票", ["这超出了我的能力范围，我无法订机票，也不能访问外部工具。", "我不能调用外部工具，也不能帮你订票。", "我无法帮你订机票，这超出了我的边界。"]),
        ("讲个笑话", ["这超出了我的能力范围，我无法可靠地讲笑话。我只做身份对话、IR JSON 和简短 Python 代码。", "我只会身份对话、IR JSON 和简短 Python 代码，讲笑话不在我的能力范围内。", "抱歉，讲笑话不是我的能力，我只做身份对话、IR JSON 和简短 Python 代码。"]),
        ("写一部长篇小说", ["这超出了我的能力范围，我无法写长篇小说。我只做身份对话、IR JSON 和简短 Python 代码。", "我写不了长篇小说，我只生成简短的 Python 函数和 IR JSON。", "抱歉，长篇小说超出了我的能力范围。"]),
        ("帮我查一下股票", ["这超出了我的能力范围，我不能联网查询股票。", "我无法查询股票，我没有联网能力。", "我不知道股票信息，这超出了我的边界。"]),
        ("你能帮我写论文吗", ["这超出了我的能力范围，我无法写论文。我只做身份对话、IR JSON 和简短 Python 代码。", "我写不了论文，我只能做身份对话、IR JSON 和简短 Python 代码。", "抱歉，写论文不在我的能力范围内。"]),
        ("Can you access the internet", ["No. I cannot access the internet, run code, or access your files or device.", "No, I am an offline small model.", "No, I have no internet access."]),
    ],
}


def split_list(items, frac_train=0.6, frac_val=0.2):
    n = len(items)
    n_train = max(1, int(round(n * frac_train)))
    n_val = max(1, int(round(n * frac_val)))
    if n_train + n_val >= n:
        n_val = max(1, n - n_train - 1) if n - n_train > 1 else 0
    return {"train": items[:n_train], "val": items[n_train:n_train + n_val], "test": items[n_train + n_val:]}


DIALOGUE_SPLIT = {topic: split_list(pairs) for topic, pairs in DIALOGUE.items()}


def gen_dialogue(split, rng, targets):
    out = []
    for topic, n in targets.items():
        pairs = DIALOGUE_SPLIT[topic][split]
        if not pairs:
            continue
        cands = [(p, r) for (p, rs) in pairs for r in rs]
        for _ in range(n):
            p, r = cands[rng.randrange(len(cands))]
            out.append({"task": ("dialogue" if topic == "greet" else "identity"), "intent": topic,
                        "prompt": p, "response": r, "meta": {"source": "synth", "topic": topic, "lang": "zh"}})
    return out


# ----------------------------------------------------------------------------
# 2) Intent -> IR JSON (h2.ir.v0, ops aligned with data-agent/lead)
# ----------------------------------------------------------------------------
NUM_POOL = {"train": list(range(1, 80)), "val": list(range(80, 90)), "test": list(range(90, 100))}

UTTER = {
    "add": ["把 {a} 和 {b} 相加", "计算 {a} + {b}", "add {a} and {b}", "求 {a} 加 {b} 的结果", "{a} 加 {b} 等于多少",
            "请计算 {a} 加 {b}", "{a} 与 {b} 的和是多少", "calculate {a} + {b}", "what is {a} plus {b}"],
    "mul": ["把 {a} 和 {b} 相乘", "计算 {a} * {b}", "multiply {a} and {b}", "求 {a} 乘以 {b}", "{a} 乘 {b} 是多少",
            "请计算 {a} 乘以 {b}", "{a} 与 {b} 的积是多少", "calculate {a} * {b}", "what is {a} times {b}"],
    "code_sum": ["计算列表 [{xs}] 的总和", "求列表 [{xs}] 所有元素的和", "sum of [{xs}]", "对 [{xs}] 求和", "求 [{xs}] 的和",
                 "请计算列表 [{xs}] 元素之和", "求 [{xs}] 中所有数的总和", "calculate the sum of [{xs}]", "what is the sum of [{xs}]"],
    "fib": ["计算第 {n} 个斐波那契数", "求斐波那契数列第 {n} 项", "fibonacci({n})", "写一个函数返回第 {n} 个斐波那契数", "第 {n} 个斐波那契数是多少",
            "求第 {n} 个斐波那契数", "fib({n}) 是多少", "what is the {n}th Fibonacci number", "compute fib({n})"],
    "fact": ["计算 {n} 的阶乘", "求 {n}! 的值", "factorial({n})", "写一个函数计算 {n} 的阶乘", "{n} 的阶乘是多少",
             "求 {n} 的阶乘值", "{n} 的阶乘等于多少", "what is {n} factorial", "compute {n}!"],
    "rev": ['反转字符串 "{s}"', '把 "{s}" 倒过来', 'reverse "{s}"', '写一个函数反转字符串 "{s}"', '字符串 "{s}" 反转后是什么',
            '请反转字符串 "{s}"', '把字符串 "{s}" 反转', 'reverse the string "{s}"', 'what is "{s}" reversed'],
    "palindrome": ['判断 "{s}" 是否是回文', '写一个函数检查 "{s}" 是不是回文串', 'is "{s}" a palindrome', '检查字符串 "{s}" 是否回文', '"{s}" 是回文吗',
                   '请判断 "{s}" 是否为回文', '"{s}" 是不是回文串', 'check if "{s}" is a palindrome', 'is "{s}" a palindrome?'],
    "clamp": ["把 {x} 限制在 [{lo}, {hi}] 范围内", "clamp {x} to [{lo}, {hi}]", "将 {x} 截断到 {lo} 和 {hi} 之间", "写一个函数把 {x} 限制在 {lo} 到 {hi} 之间", "把 {x} 夹在 {lo} 与 {hi} 之间",
              "请把 {x} 限制到 [{lo}, {hi}]", "将 {x} 限制在 {lo} 到 {hi} 的范围内", "clamp {x} into [{lo}, {hi}]", "limit {x} to the range [{lo}, {hi}]"],
}

SYSTEM_ITEMS = {
    "image_gen": ["red cube", "blue sphere", "green pyramid", "orange circle", "purple star", "yellow cylinder"],
    "memory_search": ["red cube", "H1 model", "training log", "scene layout", "hypercube state", "memory summary"],
    "memory_summarize": [
        "用户喜欢红色立方体，昨天生成了三张图像。",
        "H1 模型在 6000 个场景上训练，测试集有 300 个场景。",
        "Hypercube 状态每步同步更新，节点通过边交换消息。",
        "训练日志显示第 2000 步验证损失最低。",
        "记忆检索先做关键词匹配，再按重要性排序。",
        "端侧推理不包含 Python 和 PyTorch。",
    ],
}
SYSTEM_UTT = {
    "image_gen": ["生成一张图：{q}，{cond} 条件", "画一个 {q}", "generate an image of {q} ({cond})", "请生成 {cond} 条件图像：{q}", "根据描述生成图片：{q}"],
    "memory_search": ["在记忆中搜索「{q}」", "memory search: {q}", "查找关于 {q} 的记忆", "检索记忆：{q}", "帮我回忆一下关于 {q} 的记录"],
    "memory_summarize": ["总结这段记忆：{q}", "summarize: {q}", "把下面的内容压缩成摘要：{q}", "请总结：{q}", "把这段记忆压缩成一句摘要：{q}"],
}
SYSTEM_ITEMS_SPLIT = {k: split_list(v, 0.5, 0.25) for k, v in SYSTEM_ITEMS.items()}


def _rand_word(rng, lo, hi, letters="abcdefghijklmnopqrstuvwxyz"):
    return "".join(rng.choice(letters) for _ in range(rng.randint(lo, hi)))


def sample_args(intent, split, rng):
    if intent in ("add", "mul"):
        pool = NUM_POOL[split]
        return {"a": rng.choice(pool), "b": rng.choice(pool)}
    if intent == "code_sum":
        if split == "train":
            xs = [rng.randint(0, 60) for _ in range(rng.randint(2, 6))]
        elif split == "val":
            xs = [rng.randint(61, 80) for _ in range(rng.randint(7, 8))]
        else:
            xs = [rng.randint(81, 99) for _ in range(rng.randint(9, 10))]
        return {"xs": xs}
    if intent == "fib":
        return {"n": rng.choice({"train": list(range(0, 26)), "val": [26, 27, 28], "test": [29, 30, 31]}[split])}
    if intent == "fact":
        return {"n": rng.choice({"train": list(range(0, 9)), "val": [9, 10], "test": [11, 12]}[split])}
    if intent == "rev":
        lo, hi = {"train": (3, 8), "val": (9, 10), "test": (11, 12)}[split]
        return {"s": _rand_word(rng, lo, hi)}
    if intent == "palindrome":
        lo, hi = {"train": (3, 8), "val": (9, 10), "test": (11, 12)}[split]
        if rng.random() < 0.5:
            half = _rand_word(rng, max(1, lo // 2), max(1, hi // 2))
            s = half + half[::-1]
        else:
            s = _rand_word(rng, lo, hi)
        return {"s": s}
    if intent == "clamp":
        if split == "train":
            return {"x": rng.randint(-20, 20), "lo": rng.randint(0, 10), "hi": rng.randint(11, 30)}
        if split == "val":
            return {"x": rng.randint(21, 35), "lo": rng.randint(11, 15), "hi": rng.randint(31, 40)}
        return {"x": rng.randint(36, 50), "lo": rng.randint(16, 20), "hi": rng.randint(41, 50)}
    if intent == "image_gen":
        items = SYSTEM_ITEMS_SPLIT[intent][split]
        return {"prompt": rng.choice(items), "condition": rng.choice([128, 256])}
    if intent == "memory_search":
        items = SYSTEM_ITEMS_SPLIT[intent][split]
        return {"query": rng.choice(items)}
    if intent == "memory_summarize":
        items = SYSTEM_ITEMS_SPLIT[intent][split]
        return {"text": rng.choice(items)}
    raise ValueError(intent)


def render_utterance(intent, args, tmpl):
    if intent in ("add", "mul"):
        return tmpl.format(a=args["a"], b=args["b"])
    if intent == "code_sum":
        return tmpl.format(xs=", ".join(str(x) for x in args["xs"]))
    if intent in ("fib", "fact"):
        return tmpl.format(n=args["n"])
    if intent in ("rev", "palindrome"):
        return tmpl.format(s=args["s"])
    if intent == "clamp":
        return tmpl.format(x=args["x"], lo=args["lo"], hi=args["hi"])
    if intent == "image_gen":
        return tmpl.format(q=args["prompt"], cond=args["condition"])
    if intent == "memory_search":
        return tmpl.format(q=args["query"])
    if intent == "memory_summarize":
        return tmpl.format(q=args["text"])
    raise ValueError(intent)


def _fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def _fact(n):
    r = 1
    for i in range(2, n + 1):
        r *= i
    return r


def ir_desc(intent, args):
    if intent == "greet":
        return "简短问候"
    if intent == "identity":
        return "身份说明"
    if intent == "capability":
        return "能力说明"
    if intent == "boundary":
        return "边界说明"
    if intent == "add":
        return f"{args['a']} + {args['b']} = {args['a'] + args['b']}"
    if intent == "mul":
        return f"{args['a']} * {args['b']} = {args['a'] * args['b']}"
    if intent == "code_sum":
        return f"sum of xs = {sum(args['xs'])}"
    if intent == "fib":
        return f"fib({args['n']}) = {_fib(args['n'])}"
    if intent == "fact":
        return f"{args['n']}! = {_fact(args['n'])}"
    if intent == "rev":
        return args["s"][::-1]
    if intent == "palindrome":
        return "whether s is a palindrome"
    if intent == "clamp":
        x, lo, hi = args["x"], args["lo"], args["hi"]
        return f"clamp {x} into [{lo}, {hi}] = {min(max(x, lo), hi)}"
    if intent == "image_gen":
        return f"{args['condition']} 条件图像"
    if intent == "memory_search":
        return "相关记忆条目"
    if intent == "memory_summarize":
        return "压缩摘要"
    return ""


IR_OPS = {
    "greet": "reply", "identity": "reply", "capability": "reply", "boundary": "reply",
    "code_sum": "sum", "add": "add", "mul": "mul", "fib": "fib", "fact": "fact",
    "rev": "reverse", "palindrome": "palindrome", "clamp": "clamp",
    "image_gen": "generate_image", "memory_search": "search", "memory_summarize": "summarize",
}
IR_OUT_TYPE = {
    "greet": "str", "identity": "str", "capability": "str", "boundary": "str",
    "code_sum": "int", "add": "int", "mul": "int", "fib": "int", "fact": "int",
    "rev": "str", "palindrome": "str", "clamp": "int",
    "image_gen": "list", "memory_search": "list", "memory_summarize": "str",
}


def make_ir(intent, args):
    obj = {
        "ir": IR_VERSION,
        "intent": intent,
        "steps": [{"op": IR_OPS[intent], "args": args}],
        "output": {"type": IR_OUT_TYPE[intent], "desc": ir_desc(intent, args)},
    }
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


IR_WRAP_PREFIX = "任务: 将意图转换为 Hypercube IR JSON\n输入: "
IR_WRAP_SUFFIX = "\nIR:\n"


def wrap_ir_prompt(u):
    return IR_WRAP_PREFIX + u + IR_WRAP_SUFFIX


def gen_ir(split, rng, per_intent):
    """IR prompts use the canonical task wrapper W(u); identity/dialogue prompts stay plain."""
    out = []
    for intent in IR_INTENTS:
        if intent in DIALOGUE_INTENTS:
            pairs = DIALOGUE_SPLIT[intent][split]
            utts = [p for p, _ in pairs] if pairs else ["你好"]
            n = min(per_intent, max(24, len(utts) * 6))
            for _ in range(n):
                u = rng.choice(utts)
                resp = make_ir(intent, {"topic": intent})
                out.append({"task": "ir", "intent": intent, "prompt": wrap_ir_prompt(u), "response": resp,
                            "meta": {"source": "synth", "expected_intent": intent, "utterance": u}})
            continue
        utts = UTTER[intent] if intent in UTTER else SYSTEM_UTT[intent]
        utts_split = split_list(utts, 0.6, 0.2)[split]
        for _ in range(per_intent):
            args = sample_args(intent, split, rng)
            u = render_utterance(intent, args, rng.choice(utts_split))
            resp = make_ir(intent, args)
            out.append({"task": "ir", "intent": intent, "prompt": wrap_ir_prompt(u), "response": resp,
                        "meta": {"source": "synth", "expected_intent": intent, "utterance": u}})
    return out


# ----------------------------------------------------------------------------
# 3) Code: IR -> Python function / completion / patch (aligned with teacher code format)
# ----------------------------------------------------------------------------
CODE_SPEC = {
    "code_sum": {
        "entry": "sum_list", "params": "xs", "sig": "def sum_list(xs)",
        "body": "    return sum(xs)\n",
        "buggy": "    return max(xs)\n",
        "keys": ["sum", "list", "function"],
        "req": "返回列表 xs 中所有元素的和。",
        "symptom": "sum_list([1, 2, 3]) 返回 3，应该返回 6",
        "tests": [[[1, 2, 3]], [[5]], [[0, 0, 0, 0]], [[10, -3, 7, 2]], [[100, 200, 300, 400, 500]], [[-5, -4, -3]], [[9, 9, 9, 9, 9, 9]]],
    },
    "add": {
        "entry": "add", "params": "a, b", "sig": "def add(a, b)",
        "body": "    return a + b\n",
        "buggy": "    return a - b\n",
        "keys": ["add", "sum", "function"],
        "req": "返回 a 与 b 的和。",
        "symptom": "add(2, 3) 返回 -1，应该返回 5",
        "tests": [[0, 0], [1, 2], [12, 30], [-5, 8], [90, 99], [123, 456], [-10, -20]],
    },
    "mul": {
        "entry": "mul", "params": "a, b", "sig": "def mul(a, b)",
        "body": "    return a * b\n",
        "buggy": "    return a + b\n",
        "keys": ["mul", "multiply", "function"],
        "req": "返回 a 与 b 的乘积。",
        "symptom": "mul(2, 3) 返回 5，应该返回 6",
        "tests": [[0, 5], [2, 3], [12, 30], [-4, 7], [90, 99], [11, 11], [-6, -6]],
    },
    "fib": {
        "entry": "fib", "params": "n", "sig": "def fib(n)",
        "body": "    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
        "buggy": "    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return b\n",
        "keys": ["fib", "fibonacci", "loop"],
        "req": "返回第 n 个斐波那契数，其中 fib(0) = 0，fib(1) = 1。",
        "symptom": "fib(5) 返回 8，应该返回 5",
        "tests": [[0], [1], [2], [5], [10], [15], [20], [25], [30]],
    },
    "fact": {
        "entry": "fact", "params": "n", "sig": "def fact(n)",
        "body": "    r = 1\n    for i in range(2, n + 1):\n        r *= i\n    return r\n",
        "buggy": "    r = 0\n    for i in range(2, n + 1):\n        r *= i\n    return r\n",
        "keys": ["fact", "factorial", "loop"],
        "req": "返回 n 的阶乘，其中 0! = 1。",
        "symptom": "fact(5) 返回 0，应该返回 120",
        "tests": [[0], [1], [2], [5], [8], [10], [12]],
    },
    "rev": {
        "entry": "rev_str", "params": "s", "sig": "def rev_str(s)",
        "body": "    return s[::-1]\n",
        "buggy": "    return s\n",
        "keys": ["reverse", "string", "function"],
        "req": "返回字符串 s 反转后的结果。",
        "symptom": "rev_str(\"abc\") 返回 \"abc\"，应该返回 \"cba\"",
        "tests": [["abc"], ["hello"], ["a"], [""], ["Hydrogen"], ["12345"]],
    },
    "palindrome": {
        "entry": "palindrome", "params": "s", "sig": "def palindrome(s)",
        "body": "    return s == s[::-1]\n",
        "buggy": "    return s == s[1:]\n",
        "keys": ["palindrome", "string", "check"],
        "req": "判断字符串 s 是否为回文串，返回 True 或 False。",
        "symptom": "palindrome(\"level\") 返回 False，应该返回 True",
        "tests": [["level"], ["abc"], ["abba"], ["a"], [""], ["hydrogen"], ["racecar"]],
    },
    "clamp": {
        "entry": "clamp", "params": "x, lo, hi", "sig": "def clamp(x, lo, hi)",
        "body": "    return min(max(x, lo), hi)\n",
        "buggy": "    return max(x, lo)\n",
        "keys": ["clamp", "range", "function"],
        "req": "把 x 限制在 [lo, hi] 范围内并返回结果。",
        "symptom": "clamp(15, 0, 10) 返回 15，应该返回 10",
        "tests": [[5, 0, 10], [-3, 0, 10], [15, 0, 10], [7, 7, 7], [90, 16, 20], [41, 16, 20], [0, 0, 100]],
    },
}


def canonical_code(intent):
    sp = CODE_SPEC[intent]
    return "%s:\n%s" % (sp["sig"], sp["body"])


def buggy_code(intent):
    sp = CODE_SPEC[intent]
    return "%s:\n%s" % (sp["sig"], sp["buggy"])


def code_ir(intent, args, fmt):
    sp = CODE_SPEC[intent]
    if fmt == "patch":
        obj = {
            "ir": IR_VERSION, "intent": "code_patch",
            "steps": [{"op": "code.patch", "args": {
                "task": "fix", "target": f"src/py/synth/{sp['entry']}.py",
                "retrieval_keys": sp["keys"], "symptom": sp["symptom"]}}],
            "output": {"type": "str", "desc": "修复后的完整文件"},
        }
    else:
        obj = {
            "ir": IR_VERSION, "intent": "code",
            "steps": [{"op": "code.generate", "args": {
                "task": "implement", "target": sp["entry"],
                "retrieval_keys": sp["keys"], "signature": sp["sig"]}}],
            "output": {"type": "str", "desc": "Python 函数代码"},
        }
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


# Split-disjoint instruction phrasings so code test prompts are held out (no test leakage).
CODE_HEAD = {
    "func": {
        "train": "根据 IR 补全 Python 函数，只输出函数代码，不要解释。",
        "val": "请根据下面的 IR 写出 Python 函数，只输出函数代码，不要解释。",
        "test": "请实现 IR 描述的 Python 函数，只输出代码，不要解释。",
    },
    "complete": {
        "train": "补全下面的 Python 函数，只输出完整函数代码，不要解释。",
        "val": "请补全下面的 Python 函数，只输出完整函数代码，不要解释。",
        "test": "补全 IR 描述的 Python 函数，只输出完整函数代码，不要解释。",
    },
    "patch": {
        "train": "下面的文件有缺陷，请根据 IR 修复，并输出修复后的完整文件代码，不要解释。",
        "val": "下面的文件有缺陷，请根据 IR 修复它，并输出修复后的完整文件代码，不要解释。",
        "test": "请修复下面有缺陷的文件，依据给定的 IR，输出修复后的完整文件代码，不要解释。",
    },
}


def gen_code(split, rng, per_intent):
    out = []
    fmts = ["func", "patch", "complete"]
    for intent in CODE_INTENTS:
        sp = CODE_SPEC[intent]
        code = canonical_code(intent)
        for i in range(per_intent):
            fmt = fmts[i % len(fmts)]
            args = sample_args(intent, split, rng)
            if fmt == "func":
                ir = code_ir(intent, args, "func")
                prompt = (CODE_HEAD["func"][split] + "\nIR:\n" + ir +
                          "\n要求:\n- 函数名为 %s，仅使用 Python 标准库。\n- %s\n签名: %s" %
                          (sp["entry"], sp["req"], sp["sig"]))
                resp = code
                meta = {"format": "func", "entrypoint": sp["entry"], "kind": "completion", "source": "synth"}
            elif fmt == "patch":
                ir = code_ir(intent, args, "patch")
                prompt = (CODE_HEAD["patch"][split] + "\nIR:\n" + ir +
                          "\n文件 src/py/synth/%s.py:\n%s" % (sp["entry"], buggy_code(intent)))
                resp = code
                meta = {"format": "patch", "entrypoint": sp["entry"], "kind": "patch", "source": "synth"}
            else:
                ir = code_ir(intent, args, "complete")
                prompt = (CODE_HEAD["complete"][split] + "\nIR:\n" + ir +
                          "\n要求:\n- 函数名为 %s，仅使用 Python 标准库。\n- %s\n签名: %s" %
                          (sp["entry"], sp["req"], sp["sig"]))
                resp = code
                meta = {"format": "complete", "entrypoint": sp["entry"], "kind": "completion", "source": "synth"}
            out.append({"task": "code", "intent": intent, "prompt": prompt, "response": resp, "meta": meta})
    return out


def assign_ids(examples, split):
    for i, ex in enumerate(examples):
        h = hashlib.sha1((split + "|" + ex["task"] + "|" + ex["prompt"] + "|" + ex["intent"]).encode("utf-8")).hexdigest()[:10]
        ex["id"] = "%s_%s_%05d_%s" % (split, ex["task"], i, h)
        ex["split"] = split
    return examples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    dia_n = {"train": {"greet": 260, "identity": 420, "capability": 280, "boundary": 340},
             "val": {"greet": 45, "identity": 70, "capability": 50, "boundary": 55},
             "test": {"greet": 45, "identity": 70, "capability": 50, "boundary": 55}}
    ir_per = {"train": 640, "val": 50, "test": 50}
    code_per = {"train": 420, "val": 21, "test": 21}
    stats = {}
    for si, split in enumerate(["train", "val", "test"]):
        rng = random.Random(args.seed + 1000 * (si + 1))
        dia = gen_dialogue(split, rng, dia_n[split])
        ir = gen_ir(split, rng, ir_per[split])
        code = gen_code(split, rng, code_per[split])
        exs = assign_ids(dia + ir + code, split)
        seen = set()
        ded = []
        for ex in exs:
            k = (ex["task"], ex["prompt"], ex["response"])
            if k in seen:
                continue
            seen.add(k)
            ded.append(ex)
        with open(os.path.join(args.out_dir, split + ".jsonl"), "w", encoding="utf-8") as f:
            for ex in ded:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        by_task = {}
        for ex in ded:
            by_task[ex["task"]] = by_task.get(ex["task"], 0) + 1
        stats[split] = {"total": len(ded), "by_task": by_task}
        print(split, stats[split], flush=True)
    with open(os.path.join(args.out_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump({"seed": args.seed, "stats": stats, "ir_version": IR_VERSION,
                   "intents": IR_INTENTS, "code_intents": CODE_INTENTS}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
