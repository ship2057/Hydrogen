#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Emit deterministic code rename/repair parity vectors (synthetic prompts only; no eval rows)."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import postprocess

CASES = [
    ("请实现函数 sum_pair(a, b)：返回两数之和。只输出函数代码。\n函数签名: def sum_pair(a, b):", "def _wrong(a, b):\n    return a + b\n"),
    ("Write a Python function clamp_value(x, lo, hi). Output only code.\nSignature: def clamp_value(x, lo, hi):", "def clamp_value(x, lo, hi):\n    return max(lo, min(x, hi))\n"),
    ("请编写函数 merge_two(xs, ys)：合并两个列表。\n签名: def merge_two(xs, ys):", "```python\ndef merge_two(xs, ys):\n    return xs + ys\n```"),
    ("请写一个 Python 函数 count_upper，返回字符串中大写字母个数。\n签名: def count_upper(s):", "```python\ndef _tmp(s):\n    return sum(1 for c in s if c.isupper())\n```"),
    ("请实现函数 first_even(xs)：返回列表中第一个偶数。", "def first_even(xs):\n    for x in xs:\n        if x % 2 == 0:\n            return x\n    return None\n"),
    ("Write a function mode_value(xs) returning the most common element.\nSignature: def mode_value(xs):", "def mode_value(xs):\n    from collections import Counter\n    return Counter(xs).most_common(1)[0][0]\n"),
    ("请实现函数 is_pal(s)：判断字符串是否为回文。\n函数签名: def is_pal(s):", "return s == s[::-1]"),
    ("请实现函数 rev_list(xs)：反转列表。\n签名: def rev_list(xs):", "```\ndef reverse_it(xs):\n    return xs[::-1]\n```"),
]


def main():
    out = []
    for prompt, resp in CASES:
        r = postprocess.repair_code(resp, prompt)
        out.append({"prompt": prompt, "response_raw": resp, "entrypoint": r["entrypoint"],
                    "go_rename_text": r["go_rename_text"], "python_repair_text": r["text"],
                    "kind": r["kind"], "compiled": r["compiled"]})
    path = os.path.join(HERE, "rename_vectors_hotfixed3.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"semantics": {"go_rename": "first top-level def name -> prompt entrypoint only; no other edits",
                                "python_full": "strip fences; first-def rename; body-only prepend prompt signature; trailing-line trim if compile fails"},
                   "cases": out}, f, ensure_ascii=False, indent=2)
    print(json.dumps({"out": path, "n": len(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
