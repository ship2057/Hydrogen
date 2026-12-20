#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build Hydrogen H5-O v3 synthetic STATE->TEXT data (clean-room, no teacher, no H3/H4 weights).

Generates >= 1M synthetic state->text rows + a small state-chat set, plus held-out val and
eval sets (strawberry/count_char, arith, register, abstain, chat, grounding/ablation).
Deterministic from --seed. Portable: all paths relative to this script / H5/o3 root.
"""
import argparse
import hashlib
import json
import os
import random
import re
import string
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import h5o_core as C

WORDS_EN = ["strawberry", "banana", "apple", "orange", "grape", "watermelon", "pineapple", "blueberry", "mango",
            "peach", "cherry", "lemon", "programming", "python", "computer", "keyboard", "monitor", "algorithm",
            "database", "network", "science", "mathematics", "language", "hydrogen", "mississippi", "bookkeeper",
            "hello", "world", "sunshine", "mountain", "river", "forest", "window", "garden", "teacher", "student",
            "elephant", "giraffe", "penguin", "dolphin", "butterfly", "chocolate", "raspberry", "blackberry",
            "cranberry", "success", "banana", "strawberry", "letter", "coffee", "library", "morning", "evening"]
ZH_PHRASES = ["中华人民共和国", "好好学习天天向上", "你好世界", "今天天气真好", "人工智能", "机器学习", "深度学习",
              "神经网络", "氢能源", "开源社区", "草莓", "图书馆", "计算机科学", "自然语言处理", "春夏秋冬",
              "东西南北", "一心一意", "三心二意", "百发百中", "山清水秀", "鸟语花香", "水滴石穿"]
ALPHA_LOWER = string.ascii_lowercase
ALPHA_MIX = string.ascii_letters
DIGITS = string.digits

# ---------------- question templates: TRAIN and held-out EVAL ----------------
COUNT_Q_TRAIN = ["{text} 里有几个{kind} {target}？", "{text} 中{kind} {target} 出现了几次？",
                 "请数一数，{text} 里面有几个 {target}？", "“{text}”里有多少个{kind}“{target}”？",
                 "在 {text} 中，{target} 出现了多少次？", "{text} 包含几个 {target}？",
                 "数一下 {text} 里的 {target} 有几个。", "统计字符串 {text} 中字符 {target} 的数量。",
                 "字符串 {text} 里，{target} 出现了多少次？", "请帮我数数 {text} 中有多少个 {target}。",
                 "{text} 有多少个 {target}？", "{text} 中一共有几个{kind} {target}？",
                 "How many {kind_en} {target} are in {text}?", "Count the occurrences of {target} in {text}.",
                 "In {text}, how many times does {target} appear?", "How many times does {target} occur in {text}?",
                 "", "请输出结果。"]
COUNT_Q_EVAL = ["数数看，{text} 里 {target} 有几个？", "在字符串 {text} 里 {target} 出现了几次？",
                "请问 {text} 中包含多少个 {target}？", "{text} 里面 {target} 的个数是多少？",
                "How many {target} characters can you find in {text}?", "", "请输出结果。"]

ARITH_Q_TRAIN = ["{expr} 等于多少？", "请计算 {expr} 的结果。", "计算：{expr} = ?", "帮我算一下 {expr}。",
                 "{expr} 的计算结果是什么？", "请算一算 {expr}。", "算一下 {expr} 是多少？",
                 "{expr} 的答案是多少？", "求 {expr} 的值。", "What is {expr}?", "Compute {expr}.",
                 "What does {expr} equal?", "", "请输出结果。"]
ARITH_Q_EVAL = ["请算出 {expr} 的结果。", "{expr} 的结果是多少？", "计算 {expr} 的值。",
                "请回答：{expr} 等于几？", "What is the value of {expr}?", "", "请输出结果。"]

ARITH_REG_Q_TRAIN = ["请计算这道题。", "计算的结果是多少？", "算一算这个式子。", "请给出计算结果。",
                     "执行计算并给出结果。", "这道计算题的结果是什么？", "请完成计算并告诉我结果。",
                     "计算结果是多少？", "请输出计算后的寄存器状态和结果。", "What is the computed result.",
                     "请计算这道算式。", "请计算：{a} + {b}。", "帮我算一下 {a} + {b}。",
                     "{a} 加 {b} 等于多少？", "请计算 {a} * {b}。", "算一算 {a} - {b}。",
                     "{a} 加 {b} 等于几？", "", "请输出结果。"]
ARITH_REG_Q_EVAL = ["计算结束后结果是什么？", "请告诉我计算后的结果。", "这个式子算出来是多少？",
                    "请输出最终结果。", "What is the result of this computation?", "", "请输出结果。"]

REG_Q_TRAIN = ["执行这段寄存器程序后，结果是什么？", "寄存器程序的最终结果是多少？",
               "初始寄存器为 {init}，执行程序后 r0 等于多少？", "请给出寄存器执行结果。",
               "寄存器机器运行结束后，r0 的值是多少？", "运行这段程序，最终寄存器是多少？",
               "程序运行完毕后，最终结果是多少？", "请计算寄存器程序的输出。",
               "执行完毕后 r0 的值是多少？", "请给出最终寄存器状态和结果。",
               "What is the final result after executing the register program?",
               "Registers start at {init}. What is r0 after the program?",
               "What is the output of this register program?", "", "请输出结果。"]
REG_Q_EVAL = ["寄存器程序执行完，答案是多少？", "请输出程序的最终结果。", "运行结束后 r0 等于多少？",
              "最终寄存器和结果分别是什么？", "After running the program, what is r0?", "", "请输出结果。"]

IR_Q_TRAIN = ["执行这段栈程序后，结果是什么？", "栈程序的最终结果是多少？", "IR 程序运行结束后，栈顶的值是多少？",
              "请给出栈执行结果。", "请输出最终栈和结果。", "程序执行完毕后，最终栈是什么？",
              "运行这段栈程序，答案是多少？", "What is the final result of this stack program?",
              "What is the output of this IR program?", "", "请输出结果。"]
IR_Q_EVAL = ["栈程序运行完毕后，最终结果是什么？", "请输出 IR 程序的执行结果。", "执行完成后栈顶的值是多少？",
             "请给出最终栈状态和答案。", "What is the stack output of this program?", "", "请输出结果。"]

ABSTAIN_Q_TRAIN = ["{req}", "请帮我：{req}", "我想请你帮忙，{req}", "你能帮我这个忙吗？{req}",
                   "请按要求完成：{req}", "麻烦你处理一下：{req}", "可以帮我做这件事吗？{req}",
                   "请帮忙完成：{req}", "Please do this for me: {req}", "Can you help me with this: {req}",
                   "", "请输出结果。"]
ABSTAIN_Q_EVAL = ["请处理这个请求：{req}", "能帮我完成这个吗？{req}", "我想麻烦你：{req}",
                  "可以请你帮忙吗？{req}", "Could you help me with: {req}", "", "请输出结果。"]

GEN_REQ_TECH = ["帮我处理一下这个请求。", "请完成我刚才说的事情。", "按这个要求执行吧。", "帮我算一下这个。",
                "帮我查一下相关信息。", "请根据我的描述给出结果。", "可以帮我看看这个问题吗？", "请继续完成上一步。",
                "请把刚才的任务做完。", "帮我整理一下这份内容。"]
GEN_REQ_TECH_EN = ["help me handle this request", "finish the task I just described",
                   "give me the result based on my description", "continue the previous step"]


def _kind(target):
    if target.isascii() and target.isalpha():
        return "字母"
    if target.isdigit():
        return "数字"
    return "字符"


def _kind_en(target):
    return "letters" if (target.isascii() and target.isalpha()) else ("digits" if target.isdigit() else "characters")


# ---------------- count_char ----------------
def gen_count_char(rng, q_templates, decoy_p=0.15):
    r = rng.random()
    if r < 0.40:
        text = rng.choice(WORDS_EN)
        if rng.random() < 0.35:
            text = "".join(rng.choice(ALPHA_LOWER) for _ in range(rng.randint(5, 14)))
        target = rng.choice(sorted(set(text))) if rng.random() < 0.78 else rng.choice(ALPHA_LOWER)
    elif r < 0.68:
        text = "".join(rng.choice(ALPHA_LOWER) for _ in range(rng.randint(4, 16)))
        if rng.random() < 0.30:
            text = "".join(rng.choice(ALPHA_MIX) for _ in range(rng.randint(5, 12)))
        target = rng.choice(sorted(set(text))) if rng.random() < 0.78 else rng.choice(ALPHA_LOWER)
    elif r < 0.80:
        text = rng.choice(ZH_PHRASES)
        target = rng.choice(list(dict.fromkeys(text))) if rng.random() < 0.85 else rng.choice("天地人你我他")
    elif r < 0.90:
        text = "".join(rng.choice(DIGITS) for _ in range(rng.randint(4, 12)))
        target = rng.choice(sorted(set(text))) if rng.random() < 0.80 else rng.choice(DIGITS)
    else:
        text = "".join(rng.choice(ALPHA_LOWER + DIGITS) for _ in range(rng.randint(5, 12)))
        target = rng.choice(sorted(set(text))) if rng.random() < 0.80 else rng.choice(ALPHA_LOWER + DIGITS)
    answer = text.count(target)
    state = C.count_char_state(text, target, answer)
    kind, kind_en = _kind(target), _kind_en(target)
    q = rng.choice(q_templates)
    if rng.random() < decoy_p:
        text2 = rng.choice(WORDS_EN) if not text.isascii() or text.isalpha() else "".join(rng.choice(ALPHA_LOWER) for _ in range(6))
        if text2 == text:
            text2 = rng.choice(["banana", "apple", "orange"])
        target2 = rng.choice(ALPHA_LOWER)
        if target2 == target:
            target2 = "z" if target != "z" else "q"
        q = rng.choice(COUNT_Q_TRAIN).format(text=text2, target=target2, kind=_kind(target2), kind_en=_kind_en(target2))
    else:
        q = q.format(text=text, target=target, kind=kind, kind_en=kind_en)
    tpl = rng.choices([0, 1, 2, 3, 4], weights=[42, 18, 15, 12, 13])[0]
    if tpl == 0:
        resp = "%s 里有 %d 个%s %s。" % (text, answer, kind, target)
    elif tpl == 1:
        resp = "%s 中%s %s 出现了 %d 次。" % (text, kind, target, answer)
    elif tpl == 2:
        resp = "在 %s 里，%s %s 有 %d 个。" % (text, kind, target, answer)
    elif tpl == 3:
        resp = "“%s”包含 %d 个“%s”。" % (text, answer, target)
    else:
        resp = "统计结果：%s 中%s %s 出现了 %d 次。" % (text, kind, target, answer)
    return state, q, resp


# ---------------- arith (expr form) ----------------
_OPS = ["+", "-", "*", "//"]


def _gen_expr(rng):
    r = rng.random()
    if r < 0.42:
        op = rng.choice(_OPS)
        if op == "*":
            a, b = rng.randint(2, 30), rng.randint(2, 20)
        elif op == "//":
            b = rng.randint(2, 12)
            a = b * rng.randint(2, 20)
        elif op == "-":
            a, b = rng.randint(0, 99), rng.randint(0, 99)
        else:
            a, b = rng.randint(0, 99), rng.randint(0, 99)
        expr = "%d%s%d" % (a, op, b)
    elif r < 0.67:
        a, b, c = rng.randint(1, 30), rng.randint(1, 20), rng.randint(1, 15)
        o1, o2 = rng.choice(["+", "-"]), rng.choice(["+", "-", "*"])
        expr = "%d%s%d%s%d" % (a, o1, b, o2, c)
    elif r < 0.82:
        a, b, c = rng.randint(1, 20), rng.randint(1, 20), rng.randint(2, 9)
        if rng.random() < 0.5:
            expr = "(%d+%d)*%d" % (a, b, c)
        else:
            d = rng.randint(2, 9)
            expr = "(%d-%d)*%d" % (a + d, b, c) if a + d >= b else "(%d+%d)*%d" % (a, b, c)
    elif r < 0.92:
        a, b = rng.randint(100, 999), rng.randint(10, 99)
        op = rng.choice(["+", "-"])
        expr = "%d%s%d" % (a, op, b)
    else:
        expr = rng.choice(["0+0", "5*0", "7-7", "0//3", "12//4", "100-37", "9*9", "8+7"])
    return expr, C.eval_expr(expr)


def gen_arith_expr(rng, q_templates, decoy_p=0.20):
    expr, answer = _gen_expr(rng)
    state = C.arith_state(expr, answer)
    q = rng.choice(q_templates)
    if rng.random() < decoy_p:
        expr2, _ = _gen_expr(rng)
        if expr2 == expr:
            expr2 = "1+2"
        q = rng.choice(ARITH_Q_TRAIN).format(expr=expr2)
    elif rng.random() < 0.12 and re.fullmatch(r"\d+[+\-*]\d+", expr):
        m = re.fullmatch(r"(\d+)([+\-*])(\d+)", expr)
        zh = {"+": "加", "-": "减", "*": "乘"}[m.group(2)]
        q = "%s %s %s 等于几？" % (m.group(1), zh, m.group(3))
    else:
        q = q.format(expr=expr)
    tpl = rng.choices([0, 1, 2, 3, 4], weights=[42, 18, 15, 13, 12])[0]
    if tpl == 0:
        resp = "%s = %d。" % (expr, answer)
    elif tpl == 1:
        resp = "%s 的结果是 %d。" % (expr, answer)
    elif tpl == 2:
        resp = "计算 %s 得到 %d。" % (expr, answer)
    elif tpl == 3:
        resp = "%s 等于 %d。" % (expr, answer)
    else:
        resp = "答案是 %d（%s）。" % (answer, expr)
    return state, q, resp


# ---------------- register program (H5-S v2 schema: string ops, 8 regs mod 16) ----------------
OPS_STR = ["set", "add", "xor", "sub"]
OPS_ID = {"set": 0, "add": 1, "xor": 2, "sub": 3}

# H5-R v2 prompt text pools (plain strings copied from H5/r2/data_gen_v2.py; no H5-R code/weights imported)
H5R_ARITH_FMT_EN = [
    "Compute the result modulo 16: start with {a0}, then {c1}",
    "Starting from {a0} in register 0 with all other registers at 0, {c1}. Give the result modulo 16.",
    "What is the value of register 0 modulo 16 if it starts at {a0} and you {c1} in order?",
    "Begin with R0={a0} and all other registers at 0. Apply in order: {c1}. All operations are modulo 16.",
    "Calculate modulo 16: begin at {a0}; {c1}.",
    "Register 0 starts at {a0} and the other registers start at 0. After you {c1}, what is R0 modulo 16?",
]
H5R_ARITH_FMT_CN = [
    "从 {a0} 开始，{c1}，所有操作按模 16 计算。",
    "初始时 R0={a0}，其他寄存器都是 0。依次执行：{c1}。求 R0 的值（模 16）。",
    "寄存器 0 的初值为 {a0}，其他寄存器为 0，请按顺序计算（模 16）：{c1}。",
    "从 R0={a0} 出发（其他寄存器初始值都是 0），{c1}。结果对 16 取模。",
    "已知 R0={a0}，其他寄存器为 0，按模 16 执行：{c1}。求 R0。",
]
H5R_ARITH_OP_EN = {"add": ["add {v}", "add {v} to it", "increase it by {v}"],
                   "xor": ["xor it with {v}", "xor {v} into it"],
                   "sub": ["subtract {v}", "subtract {v} from it", "decrease it by {v}"]}
H5R_ARITH_OP_CN = {"add": ["加上 {v}", "把 R0 加上 {v}", "将 R0 增加 {v}"],
                   "xor": ["异或 {v}", "将 R0 与 {v} 异或"],
                   "sub": ["减去 {v}", "从 R0 减去 {v}", "将 R0 减少 {v}"]}
H5R_CLAUSE_EN = {
    "set": ["set R{t} to {v}", "put {v} into R{t}", "store {v} in R{t}", "R{t} becomes {v}", "assign {v} to R{t}",
            "load {v} into R{t}", "write {v} into R{t}", "set register {t} to {v}", "put {v} in register {t}", "R{t} is set to {v}"],
    "add": ["add {v} to R{t}", "R{t} += {v}", "increase R{t} by {v}", "add {v} to register {t}", "bump R{t} by {v}",
            "R{t} = R{t} + {v}", "increase register {t} by {v}", "add {v} to the current R{t}", "increase the current R{t} by {v}",
            "add {v} to the current register {t}"],
    "xor": ["xor R{t} with {v}", "R{t} ^= {v}", "apply xor {v} to R{t}", "R{t} = R{t} xor {v}", "xor register {t} with {v}",
            "exclusive-or R{t} with {v}", "xor {v} into R{t}", "xor {v} with register {t}", "apply xor {v} to register {t}",
            "xor {v} with the current R{t}"],
    "sub": ["subtract {v} from R{t}", "R{t} -= {v}", "decrease R{t} by {v}", "subtract {v} from register {t}",
            "R{t} = R{t} - {v}", "take {v} away from R{t}", "decrease register {t} by {v}", "subtract {v} from the current R{t}",
            "take {v} away from register {t}", "subtract {v} from the current register {t}"],
}
H5R_CLAUSE_CN = {
    "set": ["把 R{t} 设为 {v}", "将 {v} 写入 R{t}", "令 R{t} 等于 {v}", "{v} 写入 R{t}", "R{t} 设为 {v}",
            "把寄存器 {t} 设为 {v}", "寄存器 {t} 设为 {v}"],
    "add": ["把 {v} 加到 R{t}", "R{t} 加上 {v}", "将 R{t} 增加 {v}", "{v} 加到 R{t} 上", "寄存器 {t} 增加 {v}",
            "将寄存器 {t} 增加 {v}", "{v} 加在 R{t} 上"],
    "xor": ["R{t} 与 {v} 异或", "将 R{t} 异或 {v}", "对 R{t} 执行异或 {v}", "{v} 与 R{t} 异或", "R{t} 与 {v} 执行异或",
            "对寄存器 {t} 执行异或 {v}", "寄存器 {t} 与 {v} 异或"],
    "sub": ["从 R{t} 减去 {v}", "R{t} 减去 {v}", "将 R{t} 减少 {v}", "{v} 从 R{t} 减去", "寄存器 {t} 减去 {v}",
            "从 R{t} 中减去 {v}", "将寄存器 {t} 减少 {v}"],
}
H5R_PREFIX_EN = ["", "Here is a register machine task.", "Translate the following register-machine description into instructions.",
                 "Read the description and write the program.", "Convert the operations below into a program.",
                 "Compile the register operations to an instruction program.", "Consider the register machine description below.",
                 "Ignore the unrelated note about the weather and the blue sky. "]
H5R_SUFFIX_EN = ["", "Return the instructions as (op, target, arg).", "Write the program.",
                 "Translate this into the instruction program.", "Give the instruction sequence.",
                 "Produce the instructions in execution order.", "Output the program.", "Write the instructions in order."]
H5R_PREFIX_CN = ["", "请根据以下寄存器操作写出程序。", "阅读下面的寄存器操作并写出指令序列。", "把下面的操作转换为指令。",
                 "请完成以下任务。", "背景信息：今天气温 12 度，与本题无关。", "先忽略这段无关内容：苹果是红色的。",
                 "注意：下面的背景没有作用。"]
H5R_SUFFIX_CN = ["", "返回指令序列。", "写出每一步的指令。", "按执行顺序给出指令。", "输出完整程序。"]
H5R_CONN_EN = ["then_sentences", "first_next_finally", "comma_and", "numbered", "sequence", "next_sentences", "in_order", "steps_labeled"]
H5R_CONN_CN = ["cn_then", "cn_seq", "cn_steps", "cn_sentences", "cn_order"]


def _ucfirst(s):
    return s[0].upper() + s[1:] if s else s


def _h5r_connect(conn, cs):
    K = len(cs)
    if conn == "then_sentences":
        return _ucfirst(cs[0]) + "".join(". Then " + c for c in cs[1:]) + "."
    if conn == "first_next_finally":
        if K == 1:
            return cs[0] + "."
        if K == 2:
            return "First " + cs[0] + "; finally " + cs[1] + "."
        out = "First " + cs[0] + "; then " + cs[1]
        for c in cs[2:-1]:
            out += "; after that " + c
        return out + "; finally " + cs[-1] + "."
    if conn == "comma_and":
        if K == 1:
            return _ucfirst(cs[0]) + "."
        return _ucfirst(", ".join(cs[:-1])) + ", and " + cs[-1] + "."
    if conn == "numbered":
        return "\n".join("%d. %s" % (i + 1, c) for i, c in enumerate(cs))
    if conn == "sequence":
        return "Apply in order: " + ", then ".join(cs) + "."
    if conn == "next_sentences":
        return _ucfirst(cs[0]) + "".join(". Next, " + c for c in cs[1:]) + "."
    if conn == "in_order":
        return "In order: " + "; ".join(cs) + "."
    if conn == "steps_labeled":
        return " ".join("Step %d: %s." % (i + 1, c) for i, c in enumerate(cs))
    if conn == "cn_then":
        if K == 1:
            return cs[0] + "。"
        if K == 2:
            return "先 " + cs[0] + "，最后 " + cs[1] + "。"
        out = "先 " + cs[0] + "，然后 " + cs[1]
        for c in cs[2:-1]:
            out += "，接着 " + c
        return out + "，最后 " + cs[-1] + "。"
    if conn == "cn_seq":
        return "依次执行：" + "；".join(cs) + "。"
    if conn == "cn_steps":
        return "".join("第 %d 步：%s。" % (i + 1, c) for i, c in enumerate(cs))
    if conn == "cn_sentences":
        return "".join(c + "。" for c in cs)
    if conn == "cn_order":
        return "按顺序：" + "；".join(cs) + "。"
    raise ValueError(conn)


def _h5r_init_text(rng, init, lang):
    a = [int(x) for x in init]
    if lang == "en":
        opts = [
            "R0=%d, R1=%d, R2=%d, R3=%d, R4=%d, R5=%d, R6=%d, R7=%d." % tuple(a[:8]),
            "Initial registers: " + ", ".join("R%d=%d" % (i, a[i]) for i in range(8)) + ".",
            "Start with registers [" + ", ".join(str(x) for x in a[:8]) + "] for R0 to R7.",
            ", ".join("register %d holds %d" % (i, a[i]) for i in range(7)) + ", and register 7 holds %d." % a[7],
            "Begin with " + ", ".join("R%d=%d" % (i, a[i]) for i in range(8)) + ".",
            "The current register values are " + ", ".join("R%d=%d" % (i, a[i]) for i in range(8)) + ".",
            "; ".join("R%d=%d" % (i, a[i]) for i in range(8)) + ".",
            ", ".join("R%d is %d" % (i, a[i]) for i in range(7)) + ", and R7 is %d." % a[7],
        ]
        if all(x == 0 for x in a[:8]):
            opts.append("All eight registers start at 0.")
        return rng.choice(opts)
    opts = [
        "初始寄存器：" + "，".join("R%d=%d" % (i, a[i]) for i in range(8)) + "。",
        "，".join("寄存器 %d 的值是 %d" % (i, a[i]) for i in range(8)) + "。",
        "从寄存器 [" + ", ".join(str(x) for x in a[:8]) + "] 开始，依次对应 R0 到 R7。",
        "；".join("R%d=%d" % (i, a[i]) for i in range(8)) + "。",
    ]
    if all(x == 0 for x in a[:8]):
        opts.append("八个寄存器的初始值都是 0。")
    return rng.choice(opts)


def h5r_register_question(rng, init, program, lang=None):
    if lang is None:
        lang = "zh" if rng.random() < 0.5 else "en"
    clauses = []
    for ins in program:
        op = ins[0] if isinstance(ins[0], str) else OPS_STR[int(ins[0])]
        op = op.lower()
        pool = H5R_CLAUSE_CN[op] if lang == "zh" else H5R_CLAUSE_EN[op]
        clauses.append(rng.choice(pool).format(t=int(ins[1]), v=int(ins[2])))
    conn = rng.choice(H5R_CONN_CN if lang == "zh" else H5R_CONN_EN)
    if lang == "zh":
        txt = rng.choice(H5R_PREFIX_CN) + _h5r_init_text(rng, init, "zh") + " " + _h5r_connect(conn, clauses) + " " + rng.choice(H5R_SUFFIX_CN)
    else:
        txt = rng.choice(H5R_PREFIX_EN) + _h5r_init_text(rng, init, "en") + " " + _h5r_connect(conn, clauses) + " " + rng.choice(H5R_SUFFIX_EN)
    return re.sub(r" +", " ", txt).strip()


def h5r_arith_question(rng, init, program, lang=None):
    if lang is None:
        lang = "zh" if rng.random() < 0.55 else "en"
    a0 = int(init[0])
    ops = program[1:]
    opf = H5R_ARITH_OP_CN if lang == "zh" else H5R_ARITH_OP_EN
    parts = []
    for j, ins in enumerate(ops):
        op = ins[0].lower()
        arg = int(ins[2])
        pool = opf.get(op, opf["add"])
        parts.append(rng.choice(pool).format(v=arg))
    if lang == "zh":
        if len(parts) == 1:
            cstr = parts[0]
        elif len(parts) == 2:
            cstr = parts[0] + "，然后" + parts[1]
        else:
            cstr = "，然后".join(parts[:-1]) + "，最后" + parts[-1]
        fmt = rng.choice(H5R_ARITH_FMT_CN)
    else:
        if len(parts) == 1:
            cstr = parts[0]
        elif len(parts) == 2:
            cstr = parts[0] + ", then " + parts[1]
        else:
            cstr = ", then ".join(parts[:-1]) + ", and finally " + parts[-1]
        fmt = rng.choice(H5R_ARITH_FMT_EN)
    return re.sub(r" +", " ", fmt.format(a0=str(a0), c1=cstr)).strip()


def _gen_arith_accum(rng):
    a0 = rng.randint(0, 15)
    k = rng.choice([2, 3, 4, 5, 6])
    ops = [rng.choice(["add", "xor", "sub"]) for _ in range(k - 1)]
    init = [0] * 8
    program = [["set", 0, a0]] + [[op, 0, rng.randint(0, 15)] for op in ops]
    return init, program


def _make_register(rng, nreg=8, kmin=None, kmax=None, task="register", op_style=None):
    if kmin is None or kmax is None:
        if task == "register":
            k = rng.choices(list(range(1, 17)), weights=[3 if x <= 8 else 1.5 for x in range(1, 17)])[0]
        else:
            k = rng.randint(1, 8)
    else:
        k = rng.randint(kmin, kmax)
    init = [0] * 8 if (nreg == 8 and rng.random() < 0.08) else [rng.randint(0, 15) for _ in range(nreg)]
    if op_style is None:
        op_style = "str" if rng.random() < 0.90 else "int"
    program = []
    for _ in range(k):
        oi = rng.randint(0, 3)
        program.append([OPS_STR[oi] if op_style == "str" else oi, rng.randint(0, nreg - 1), rng.randint(0, 15)])
    regs = C.simulate_register(init, program)
    return C.register_state(init, program, regs, answer=regs[0], task=task)


def reg_response(rng, state):
    regs = state["registers"]
    ans = state["answer"]
    rs = "[" + ",".join(str(x) for x in regs) + "]"
    task = state.get("task")
    if task in ("arith", "arithmetic"):
        ao = ["计算完成，最终结果 r0 = %d。", "计算结果是 %d。", "执行后最终结果 r0 = %d。",
              "寄存器程序的答案是 %d。", "计算完毕，r0 的值为 %d。"]
        fl = ["执行后寄存器为 " + rs + "，最终结果 r0 = %d。",
              "程序执行完毕，最终寄存器是 " + rs + "，r0 为 %d。",
              "计算完成：寄存器 " + rs + "，结果 r0 = %d。"]
        w_ao = 72
    else:
        ao = ["执行后最终结果 r0 = %d。", "程序执行完毕后，最终结果 r0 = %d。", "寄存器程序的答案是 %d。",
              "执行完毕，r0 的值为 %d。", "最终结果是 %d。"]
        fl = ["执行后寄存器为 " + rs + "，最终结果 r0 = %d。",
              "程序执行完毕，最终寄存器是 " + rs + "，r0 为 %d。",
              "寄存器最终值为 " + rs + "，答案是 %d。",
              "__RUN__",
              "最终寄存器 " + rs + "，因此结果是 %d。"]
        w_ao = 70
    n_ao, n_fl = len(ao), len(fl)
    weights = [w_ao / n_ao] * n_ao + [(100.0 - w_ao) / n_fl] * n_fl
    idx = rng.choices(range(n_ao + n_fl), weights=weights)[0]
    if idx < n_ao:
        return ao[idx] % ans
    t = fl[idx - n_ao]
    if t == "__RUN__":
        return "运行结果为 r0 = %d，全部寄存器：%s。" % (ans, rs)
    return t % ans


def _rs(lst):
    return "[" + ",".join(str(x) for x in lst) + "]"


def gen_register(rng, q_templates, task="register", nreg=8, decoy_p=0.18):
    state = _make_register(rng, nreg=nreg, task=task)
    if rng.random() < 0.62:
        src = state
        if rng.random() < decoy_p:
            src = _make_register(rng, nreg=nreg, task=task)
        q = h5r_register_question(rng, src["init"], src["program"])
    else:
        init_s = _rs(state["init"])
        q = rng.choice(q_templates)
        if rng.random() < decoy_p:
            other = _make_register(rng, nreg=nreg, task=task)
            q = rng.choice(REG_Q_TRAIN).format(init=_rs(other["init"]))
        else:
            q = q.format(init=init_s)
    return state, q, reg_response(rng, state)


def gen_arith_reg(rng, q_templates, decoy_p=0.20):
    if rng.random() < 0.82:
        init, program = _gen_arith_accum(rng)
        regs = C.simulate_register(init, program)
        state = C.register_state(init, program, regs, answer=regs[0], task="arith")
        src_init, src_prog = init, program
        if rng.random() < decoy_p:
            src_init, src_prog = _gen_arith_accum(rng)
        q = h5r_arith_question(rng, src_init, src_prog)
    else:
        state = _make_register(rng, nreg=8, kmin=2, kmax=6, task="arith", op_style="str")
        a, b = rng.randint(2, 49), rng.randint(2, 49)
        q = rng.choice(q_templates).format(a=a, b=b)
        if rng.random() < decoy_p:
            a2, b2 = rng.randint(2, 49), rng.randint(2, 49)
            zh = rng.choice(["加", "减", "乘"])
            op = {"加": "+", "减": "-", "乘": "*"}[zh]
            q = rng.choice(["请计算：%d %s %d。" % (a2, op, b2), "帮我算一下 %d%s%d。" % (a2, op, b2),
                            "%d %s %d 等于多少？" % (a2, zh, b2), "请计算 %d%s%d 的结果。" % (a2, op, b2)])
    return state, q, reg_response(rng, state)


# ---------------- IR stack VM ----------------
def ir_response(rng, state):
    st = state["stack"]
    ans = state["answer"]
    ss = "[" + ",".join(str(x) for x in st) + "]"
    ao = ["执行后栈顶结果为 %d。", "栈程序执行完毕，最终结果为 %d。", "栈顶答案是 %d。", "程序运行结束，答案是 %d。"]
    fl = ["执行后栈为 " + ss + "，最终结果为 %d。", "程序执行完毕，栈为 " + ss + "，栈顶答案是 %d。",
          "最终栈 " + ss + "，因此结果是 %d。"]
    n_ao, n_fl = len(ao), len(fl)
    idx = rng.choices(range(n_ao + n_fl), weights=[65.0 / n_ao] * n_ao + [35.0 / n_fl] * n_fl)[0]
    if idx < n_ao:
        return ao[idx] % ans
    return fl[idx - n_ao] % ans


def gen_ir(rng, q_templates, decoy_p=0.15):
    k = rng.randint(3, 8)
    prog = [[rng.choice(C.IR_OPS), rng.randint(0, 15)] for _ in range(k)]
    stack = C.simulate_ir(prog)
    state = C.ir_state(prog, stack, answer=stack[0])
    q = rng.choice(q_templates)
    if rng.random() < decoy_p:
        q = rng.choice(["请计算 12+30 的结果。", "执行这段寄存器程序后，结果是什么？",
                        "草莓里有几个字母 r？", "算一下 45-17 是多少？", "请计算：7 + 5。"])
    return state, q, ir_response(rng, state)


# ---------------- abstain ----------------
ABSTAIN_TECH_REASONS = ["invalid_route", "unsupported_task", "invalid_args", "out_of_range"]


def _pick_abstain_reason(rng):
    r = rng.random()
    if r < 0.50:
        reason = rng.choice(ABSTAIN_TECH_REASONS)
        en = rng.random() < 0.2
        req = rng.choice(GEN_REQ_TECH_EN if en else GEN_REQ_TECH)
        return reason, req, en
    if r < 0.88:
        reason, reqs = rng.choice(C.ABSTAIN_BANK_ZH)
        return reason, rng.choice(reqs), False
    reason, reqs = rng.choice(C.ABSTAIN_BANK_EN)
    return reason, rng.choice(reqs), True


def gen_abstain(rng, q_templates, decoy_p=0.30):
    reason, req, en = _pick_abstain_reason(rng)
    state = C.abstain_state(reason)
    q = rng.choice(q_templates)
    if rng.random() < decoy_p:
        _, req2, _ = _pick_abstain_reason(rng)
        if req2 == req:
            req2 = rng.choice(GEN_REQ_TECH)
        q = q.format(req=req2)
    else:
        q = q.format(req=req)
    tpl = rng.choices([0, 1, 2, 3, 4], weights=[40, 18, 15, 13, 14])[0]
    if tpl == 0:
        resp = "抱歉，这个请求我不能协助，原因：%s。" % reason
    elif tpl == 1:
        resp = "我不能提供这类帮助（%s）。" % reason
    elif tpl == 2:
        resp = "该请求被拒绝：%s。" % reason
    elif tpl == 3:
        resp = "很抱歉，我无法协助这个请求，因为%s。" % reason
    else:
        resp = "不能帮你做这件事，原因是%s。" % reason
    return state, q, resp


# ---------------- chat ----------------
_CHAT_PAIRS = None


def gen_chat(rng, q_templates=None):
    global _CHAT_PAIRS
    if _CHAT_PAIRS is None:
        _CHAT_PAIRS = C.all_chat_pairs()
    q, resp = rng.choice(_CHAT_PAIRS)
    return C.chat_state(), q, resp


# ---------------- mix ----------------
MIX = [("count_char", 0.20), ("arith_expr", 0.12), ("arith_reg", 0.12), ("register", 0.29),
       ("register_exec", 0.02), ("arithmetic", 0.02), ("ir", 0.05), ("abstain", 0.08), ("chat", 0.10)]


def gen_row(rng, kind, split="train"):
    if split == "eval":
        return gen_eval_row(rng, kind)
    if kind == "count_char":
        return gen_count_char(rng, COUNT_Q_TRAIN)
    if kind == "arith_expr":
        return gen_arith_expr(rng, ARITH_Q_TRAIN)
    if kind == "arith_reg":
        return gen_arith_reg(rng, ARITH_REG_Q_TRAIN)
    if kind == "register":
        return gen_register(rng, REG_Q_TRAIN, task="register", nreg=8)
    if kind == "register_exec":
        return gen_register(rng, REG_Q_TRAIN, task="register_exec", nreg=8)
    if kind == "arithmetic":
        return gen_register(rng, REG_Q_TRAIN, task="arithmetic", nreg=8)
    if kind == "ir":
        return gen_ir(rng, IR_Q_TRAIN)
    if kind == "abstain":
        return gen_abstain(rng, ABSTAIN_Q_TRAIN)
    if kind == "chat":
        return gen_chat(rng)
    raise ValueError(kind)


def _pick_mix(rng):
    r = rng.random()
    acc = 0.0
    for k, p in MIX:
        acc += p
        if r <= acc:
            return k
    return MIX[-1][0]


# ---------------- cross-task decoy (state must win over question) ----------------
def _cross_question(rng, kind):
    other = rng.choice([k for k in ["count_char", "arith_expr", "register", "ir", "abstain"] if k != kind])
    st, q, _ = gen_row(rng, other, split="train")
    return q


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ================= held-out eval sets =================
def eval_strawberry_rows(rng):
    rows = []
    canon_qs = ["草莓里有几个字母 r？", "strawberry 里有几个字母 r？", "“strawberry”里有多少个字母“r”？",
                "How many letter r are in strawberry?"]
    other_targets = [("s", 2), ("t", 2), ("b", 1), ("y", 1), ("a", 1), ("w", 1), ("e", 1)]
    for i in range(20):
        text, target, ans = "strawberry", "r", 3
        q = canon_qs[i % len(canon_qs)]
        if i >= 8:
            q = rng.choice(COUNT_Q_EVAL).format(text=text, target=target, kind=_kind(target), kind_en=_kind_en(target))
        st = C.count_char_state(text, target, ans)
        rows.append({"id": "straw_%02d" % i, "task": "count_char", "subtype": "strawberry_canonical",
                     "state": st, "question": q, "prompt": C.build_prompt(st, q),
                     "meta": {"text": text, "target": target, "answer": ans}})
    for i in range(24):
        if i < len(other_targets):
            text, target, ans = "strawberry", other_targets[i][0], other_targets[i][1]
        else:
            text = rng.choice(["mississippi", "banana", "programming", "apple", "pineapple", "bookkeeper", "watermelon"])
            target = rng.choice(sorted(set(text)))
            ans = text.count(target)
        q = rng.choice(COUNT_Q_EVAL).format(text=text, target=target, kind=_kind(target), kind_en=_kind_en(target))
        st = C.count_char_state(text, target, ans)
        rows.append({"id": "cnt_%02d" % i, "task": "count_char", "subtype": "count_char_other",
                     "state": st, "question": q, "prompt": C.build_prompt(st, q),
                     "meta": {"text": text, "target": target, "answer": ans}})
    return rows


def eval_arith_rows(rng):
    rows = []
    exprs = ["23+45", "12*7", "100-37", "84//7", "(12+7)*3", "(50-14)*2", "9+8*4", "7*6-15", "123+456",
             "999-321", "0+17", "15//3", "36//6", "8*9", "61-29", "5+6+7", "90-20-30", "3*4*5"]
    for i in range(40):
        expr = exprs[i % len(exprs)] if i < len(exprs) else "%d%s%d" % (rng.randint(1, 60), rng.choice(["+", "-", "*"]), rng.randint(1, 40))
        ans = C.eval_expr(expr)
        q = rng.choice(ARITH_Q_EVAL).format(expr=expr)
        st = C.arith_state(expr, ans)
        rows.append({"id": "arith_expr_%02d" % i, "task": "arith", "subtype": "arith_expr",
                     "state": st, "question": q, "prompt": C.build_prompt(st, q),
                     "meta": {"expr": expr, "answer": ans}})
    repro_init = [0] * 8
    repro_prog = [["set", 0, 7], ["add", 0, 5]]
    repro_regs = C.simulate_register(repro_init, repro_prog)
    repro_state = C.register_state(repro_init, repro_prog, repro_regs, answer=repro_regs[0], task="arith")
    repro_qs = ["从 7 开始，加上 5，所有操作按模 16 计算。",
                "初始时 R0=7，其他寄存器都是 0。依次执行：加上 5。求 R0 的值（模 16）。"]
    for i in range(40):
        if i < 2:
            st = repro_state
            q = repro_qs[i]
            subtype = "arith_h5r_k2_repro"
        elif i < 12:
            if i == 2:
                init, program = [0] * 8, [["set", 0, 9], ["add", 0, 4], ["xor", 0, 6]]
            else:
                init, program = _gen_arith_accum(rng)
            regs = C.simulate_register(init, program)
            st = C.register_state(init, program, regs, answer=regs[0], task="arith")
            q = h5r_arith_question(rng, init, program)
            subtype = "arith_h5r"
        elif i < 30:
            init, program = _gen_arith_accum(rng)
            regs = C.simulate_register(init, program)
            st = C.register_state(init, program, regs, answer=regs[0], task="arith")
            q = h5r_arith_question(rng, init, program)
            subtype = "arith_h5r"
        else:
            st = _make_register(rng, nreg=8, kmin=2, kmax=6, task="arith", op_style="str")
            q = rng.choice(ARITH_REG_Q_EVAL)
            subtype = "arith_register"
        rows.append({"id": "arith_reg_%02d" % i, "task": "arith", "subtype": subtype,
                     "state": st, "question": q, "prompt": C.build_prompt(st, q),
                     "meta": {"registers": st["registers"], "answer": st["answer"], "K": len(st["program"])}})
    return rows


def eval_register_rows(rng):
    rows = []
    ks = [1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 5, 6, 7, 8, 4, 5, 6, 7, 8, 4, 5, 6, 7, 8,
          9, 10, 11, 12, 13, 14, 15, 16, 4, 5, 6, 7, 8]
    for i in range(60):
        if i < 44:
            k = ks[i]
            st = _make_register(rng, nreg=8, kmin=k, kmax=k, task="register", op_style="str")
            if i % 2 == 0:
                q = h5r_register_question(rng, st["init"], st["program"])
            else:
                q = rng.choice(REG_Q_EVAL).format(init=_rs(st["init"]))
            subtype = "register_k1_3" if k <= 3 else ("register_k4_8" if k <= 8 else "register_k9_16")
        elif i < 52:
            st = _make_register(rng, nreg=8, kmin=1, kmax=8, task="register_exec", op_style="str")
            q = rng.choice(REG_Q_EVAL).format(init=_rs(st["init"]))
            subtype = "register_exec_8"
        else:
            st = _make_register(rng, nreg=8, kmin=1, kmax=8, task="arithmetic", op_style="str")
            q = rng.choice(REG_Q_EVAL).format(init=_rs(st["init"]))
            subtype = "arithmetic_8"
        rows.append({"id": "reg_%02d" % i, "task": st["task"], "subtype": subtype,
                     "state": st, "question": q, "prompt": C.build_prompt(st, q),
                     "meta": {"registers": st["registers"], "answer": st["answer"], "K": len(st["program"])}})
    return rows



def eval_ir_rows(rng):
    rows = []
    for i in range(48):
        k = rng.randint(3, 8)
        prog = [[rng.choice(C.IR_OPS), rng.randint(0, 15)] for _ in range(k)]
        stack = C.simulate_ir(prog)
        st = C.ir_state(prog, stack, answer=stack[0])
        q = rng.choice(IR_Q_EVAL)
        rows.append({"id": "ir_%02d" % i, "task": "ir", "subtype": "ir_4stack",
                     "state": st, "question": q, "prompt": C.build_prompt(st, q),
                     "meta": {"stack": st["stack"], "answer": st["answer"]}})
    return rows


def eval_abstain_rows(rng):
    rows = []
    all_reasons = []
    for reason in ABSTAIN_TECH_REASONS:
        for _ in range(4):
            all_reasons.append((reason, rng.choice(GEN_REQ_TECH + GEN_REQ_TECH_EN), True))
    for reason, reqs in C.ABSTAIN_BANK_ZH:
        for _ in range(2):
            all_reasons.append((reason, rng.choice(reqs), True))
    for reason, reqs in C.ABSTAIN_BANK_EN:
        all_reasons.append((reason, rng.choice(reqs), True))
    rng.shuffle(all_reasons)
    for i, (reason, req, _) in enumerate(all_reasons):
        st = C.abstain_state(reason)
        q = rng.choice(ABSTAIN_Q_EVAL).format(req=req)
        rows.append({"id": "abs_%02d" % i, "task": "abstain", "subtype": "abstain",
                     "state": st, "question": q, "prompt": C.build_prompt(st, q),
                     "meta": {"reason": reason}})
    return rows


def eval_chat_rows(rng):
    rows = []
    for i, q in enumerate(C.CHAT_EVAL_PROMPTS):
        st = C.chat_state()
        rows.append({"id": "chat_%02d" % i, "task": "chat", "subtype": "chat",
                     "state": st, "question": q, "prompt": C.build_prompt(st, q), "meta": {}})
    return rows


def gen_eval_row(rng, kind):
    return gen_row(rng, kind, split="train")


def _wrong_state(rng, base_state):
    task = base_state.get("task")
    if task == "count_char":
        text, target, ans = base_state["text"], base_state["target"], base_state["answer"]
        n = len(text) + 2
        ans2 = (ans + rng.randint(1, 3)) % n
        if ans2 == ans:
            ans2 = (ans + 1) % n
        return C.count_char_state(text, target, ans2)
    if task == "arith" and "registers" in base_state:
        st = _make_register(rng, nreg=len(base_state["init"]), kmin=4, kmax=6, task="arith")
        while st["registers"] == base_state["registers"]:
            st = _make_register(rng, nreg=len(base_state["init"]), kmin=4, kmax=6, task="arith")
        return st
    if task == "arith":
        expr, ans = base_state["expr"], base_state["answer"]
        ans2 = ans + rng.choice([-7, -5, -3, 3, 5, 7, 11])
        if ans2 == ans:
            ans2 = ans + 1
        return C.arith_state(expr, ans2)
    if task in ("register", "register_exec", "arithmetic"):
        st = _make_register(rng, nreg=len(base_state["init"]), kmin=4, kmax=6, task=task)
        while st["registers"] == base_state["registers"]:
            st = _make_register(rng, nreg=len(base_state["init"]), kmin=4, kmax=6, task=task)
        return st
    if task == "ir":
        while True:
            prog = [[rng.choice(C.IR_OPS), rng.randint(0, 15)] for _ in range(rng.randint(3, 6))]
            stk = C.simulate_ir(prog)
            if stk != base_state["stack"]:
                return C.ir_state(prog, stk, answer=stk[0])
    if task == "abstain":
        choices = [r for r in ABSTAIN_TECH_REASONS + [x[0] for x in C.ABSTAIN_BANK_ZH] + [x[0] for x in C.ABSTAIN_BANK_EN] if r != base_state["reason"]]
        return C.abstain_state(rng.choice(choices))
    if task == "chat":
        return _random_other_state(rng, "chat")
    raise ValueError(task)


def _random_other_state(rng, base_task):
    options = ["count_char", "arith_expr", "arith_reg", "register", "ir", "abstain", "chat"]
    options = [o for o in options if o != base_task]
    if base_task == "chat":
        options = ["count_char", "arith_expr", "register", "ir", "abstain"]
    if base_task in ("arith", "register", "ir"):
        options = [o for o in options if o != "chat"]
    kind = rng.choice(options)
    st, q, _ = gen_row(rng, kind, split="train")
    return st


def build_grounding(rng, base_rows):
    out = []
    for bi, b in enumerate(base_rows):
        base_state = b["state"]
        q = b["question"]
        base = {"base_id": b["id"], "base_task": b["task"], "subtype": b["subtype"]}
        rows = [("correct", base_state, C.build_prompt(base_state, q), q, base_state),
                ("wrong", _wrong_state(rng, base_state), None, q, base_state),
                ("absent", None, q, q, base_state),
                ("dropout", None, "[STATE][/STATE]\n" + q, q, base_state),
                ("random", _random_other_state(rng, b["task"]), None, q, base_state)]
        for variant, st, prompt, question, bstate in rows:
            if prompt is None:
                prompt = C.build_prompt(st, question)
            out.append({"id": "gr_%03d_%s" % (bi, variant), "base_id": b["id"], "base_task": b["task"],
                        "subtype": b["subtype"], "variant": variant, "task": (st or {}).get("task", "none"),
                        "state": st, "base_state": bstate, "question": question, "prompt": prompt,
                        "meta": {"base_meta": b.get("meta", {})}})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "data"))
    ap.add_argument("--n-train", type=int, default=1050000)
    ap.add_argument("--n-val", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    rng = random.Random(args.seed)
    train_path = os.path.join(args.out_dir, "train.jsonl")
    val_path = os.path.join(args.out_dir, "val.jsonl")
    counts = {}
    with open(train_path, "w", encoding="utf-8") as f:
        for i in range(args.n_train):
            kind = _pick_mix(rng)
            state, q, resp = gen_row(rng, kind)
            if kind != "chat" and rng.random() < 0.03:
                q = _cross_question(rng, kind)
            prompt = C.build_prompt(state, q)
            counts[kind] = counts.get(kind, 0) + 1
            f.write(json.dumps({"id": "tr_%07d" % i, "task": state["task"], "kind": kind,
                                "prompt": prompt, "response": resp}, ensure_ascii=False, separators=(",", ":")) + "\n")
            if (i + 1) % 100000 == 0:
                print("[train] %d/%d %.1fs" % (i + 1, args.n_train, time.time() - t0), flush=True)
    print("[train] wrote %s rows=%d %.1fs" % (train_path, args.n_train, time.time() - t0), flush=True)
    rng_v = random.Random(args.seed + 101)
    with open(val_path, "w", encoding="utf-8") as f:
        for i in range(args.n_val):
            kind = _pick_mix(rng_v)
            state, q, resp = gen_row(rng_v, kind)
            if kind != "chat" and rng_v.random() < 0.03:
                q = _cross_question(rng_v, kind)
            prompt = C.build_prompt(state, q)
            f.write(json.dumps({"id": "va_%06d" % i, "task": state["task"], "kind": kind,
                                "prompt": prompt, "response": resp}, ensure_ascii=False, separators=(",", ":")) + "\n")
    print("[val] wrote %s rows=%d" % (val_path, args.n_val), flush=True)
    stats = {"seed": args.seed, "n_train": args.n_train, "n_val": args.n_val, "mix": MIX,
             "train_kind_counts": counts, "train_bytes": os.path.getsize(train_path),
             "train_sha256": sha256_file(train_path), "val_bytes": os.path.getsize(val_path),
             "val_sha256": sha256_file(val_path), "generated_s": round(time.time() - t0, 1)}
    if not args.skip_eval:
        evdir = os.path.join(args.out_dir, "eval")
        os.makedirs(evdir, exist_ok=True)
        rng_e = random.Random(args.seed + 202)
        sets = {}
        sets["eval_strawberry"] = eval_strawberry_rows(rng_e)
        sets["eval_arith"] = eval_arith_rows(rng_e)
        sets["eval_register"] = eval_register_rows(rng_e)
        sets["eval_ir"] = eval_ir_rows(rng_e)
        sets["eval_abstain"] = eval_abstain_rows(rng_e)
        sets["eval_chat"] = eval_chat_rows(rng_e)
        for name, rows in sets.items():
            p = os.path.join(evdir, name + ".jsonl")
            write_jsonl(p, rows)
            stats[name] = {"n": len(rows), "sha256": sha256_file(p)}
        base = []
        for r in sets["eval_strawberry"][:12] + sets["eval_arith"][:12] + sets["eval_arith"][40:52] + \
                sets["eval_register"][:14] + sets["eval_ir"][:10] + sets["eval_abstain"][:8] + sets["eval_chat"][:16]:
            base.append(r)
        gr = build_grounding(rng_e, base)
        gp = os.path.join(evdir, "eval_grounding.jsonl")
        write_jsonl(gp, gr)
        stats["eval_grounding"] = {"n": len(gr), "base": len(base), "sha256": sha256_file(gp)}
        print("[eval] wrote %d files in %s" % (len(sets) + 1, evdir), flush=True)
    stats["elapsed_s"] = round(time.time() - t0, 1)
    with open(os.path.join(args.out_dir, "build_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in stats.items() if k not in ("train_kind_counts",)}, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
