#!/usr/bin/env python3
"""Hydrogen H1 deterministic hybrid tokenizer + vocabulary contract.

Used by train_export and mirrored exactly in infer_go (Go implementation).
Vocabulary is a closed concept/function word list; open short prompts are
supported by composing these words (and their aliases). Unknown words/chars
map to <unk>; prompts longer than MAX_TOKENS are truncated.
"""
from __future__ import annotations
import json
import re
import unicodedata
from pathlib import Path

MAX_TOKENS = 16

# Concept order is part of the contract (memory slot buckets).
SHAPES = [
    ("circle",   ["圆", "圆形", "圆圈"],             ["circle"]),
    ("ring",     ["圆环", "环", "环形"],             ["ring"]),
    ("square",   ["方块", "方形", "正方形", "圆角方块"], ["square"]),
    ("triangle", ["三角", "三角形"],                 ["triangle"]),
    ("diamond",  ["菱形", "钻石"],                   ["diamond"]),
    ("star",     ["星形", "星星", "五角星"],         ["star"]),
    ("heart",    ["爱心", "心形", "心"],             ["heart"]),
    ("cross",    ["十字", "叉号", "叉"],             ["cross"]),
    ("plus",     ["加号", "加"],                     ["plus"]),
    ("hexagon",  ["六边形", "六角形"],               ["hexagon"]),
    ("stripes",  ["条纹", "条带"],                   ["stripes"]),
    ("checker",  ["网格", "棋盘", "格子"],           ["checker", "checkerboard", "grid"]),
    ("dots",     ["圆点", "波点", "点"],             ["dots"]),
]

COLORS = [
    ("red",    ["红", "红色"],         ["red"]),
    ("blue",   ["蓝", "蓝色"],         ["blue"]),
    ("green",  ["绿", "绿色"],         ["green"]),
    ("yellow", ["黄", "黄色"],         ["yellow"]),
    ("purple", ["紫", "紫色"],         ["purple"]),
    ("orange", ["橙", "橙色", "橘色"], ["orange"]),
    ("cyan",   ["青", "青色", "天蓝"], ["cyan"]),
    ("pink",   ["粉", "粉色", "粉红"], ["pink"]),
    ("white",  ["白", "白色"],         ["white"]),
    ("black",  ["黑", "黑色"],         ["black"]),
]

# Function / layout / template words (not content queries).
FUNC_ZH = [
    "在", "上", "的", "和", "与", "跟", "背景", "左", "右", "中间", "左边", "右边",
    "中心", "大", "小", "一个", "两个", "两", "有", "是", "图案", "颜色", "放", "请",
    "画", "里", "中", "一个", "左边是", "右边是",
]
FUNC_EN = [
    "a", "an", "the", "on", "in", "with", "and", "background", "left", "right",
    "center", "middle", "big", "large", "small", "two", "one", "of", "at", "to",
    "is", "are", "rounded", "polka", "pattern", "color", "draw", "please", "there",
    "leftmost", "rightmost",
]

# Memory slot buckets.
SHAPE_SLOT_BASE = 0       # 0..15
OBJCOLOR_SLOT_BASE = 16   # 16..31
BGCOLOR_SLOT_BASE = 32    # 32..47
NUM_SLOTS = 48
SHAPE_SLOTS = 16
COLOR_SLOTS = 16

SHAPE_ID = {name: i for i, (name, _, _) in enumerate(SHAPES)}
COLOR_ID = {name: i for i, (name, _, _) in enumerate(COLORS)}


def slot_for_shape(shape: str) -> int:
    return SHAPE_SLOT_BASE + SHAPE_ID[shape]


def slot_for_obj_color(color: str) -> int:
    return OBJCOLOR_SLOT_BASE + COLOR_ID[color]


def slot_for_bg_color(color: str) -> int:
    return BGCOLOR_SLOT_BASE + COLOR_ID[color]


def shape_aliases(name: str):
    for n, zh, en in SHAPES:
        if n == name:
            return zh, en
    raise KeyError(name)


def color_aliases(name: str):
    for n, zh, en in COLORS:
        if n == name:
            return zh, en
    raise KeyError(name)


def build_vocab():
    tokens = [
        {"text": "<pad>", "kind": "pad"},
        {"text": "<unk>", "kind": "unk"},
    ]
    seen = {"<pad>", "<unk>"}
    for name, zh, en in SHAPES:
        for a in zh + en:
            if a in seen:
                raise ValueError(f"duplicate token {a}")
            seen.add(a)
            tokens.append({"text": a, "kind": "shape", "concept": name,
                           "shape_id": SHAPE_ID[name], "lang": "zh" if a in zh else "en"})
    for name, zh, en in COLORS:
        for a in zh + en:
            if a in seen:
                raise ValueError(f"duplicate token {a}")
            seen.add(a)
            tokens.append({"text": a, "kind": "color", "concept": name,
                           "color_id": COLOR_ID[name], "lang": "zh" if a in zh else "en"})
    for a in FUNC_ZH:
        if a in seen:
            continue
        seen.add(a)
        tokens.append({"text": a, "kind": "func", "lang": "zh"})
    for a in FUNC_EN:
        if a in seen:
            continue
        seen.add(a)
        tokens.append({"text": a, "kind": "func", "lang": "en"})
    return {"version": 1, "max_tokens": MAX_TOKENS, "tokens": tokens,
            "shape_slot_base": SHAPE_SLOT_BASE, "objcolor_slot_base": OBJCOLOR_SLOT_BASE,
            "bgcolor_slot_base": BGCOLOR_SLOT_BASE, "num_slots": NUM_SLOTS}


def _norm_char(ch: str) -> str:
    o = ord(ch)
    if 0xFF01 <= o <= 0xFF5E:
        return chr(o - 0xFEE0)
    if o == 0x3000:
        return " "
    return ch


class Tokenizer:
    def __init__(self, vocab=None):
        if vocab is None:
            vocab = build_vocab()
        self.vocab = vocab
        self.tokens = vocab["tokens"]
        self.max_tokens = int(vocab.get("max_tokens", MAX_TOKENS))
        self.text_to_id = {t["text"]: i for i, t in enumerate(self.tokens)}
        self.pad_id = self.text_to_id["<pad>"]
        self.unk_id = self.text_to_id["<unk>"]
        # Chinese keys: tokens containing any CJK char (including mixed words like 左边是)
        self.zh_keys = sorted(
            [t["text"] for t in self.tokens if any("\u4e00" <= c <= "\u9fff" for c in t["text"])],
            key=lambda s: (-len(s), s),
        )
        self.en_keys = {t["text"] for t in self.tokens if t["text"].isascii() and t["text"].isalpha()}
        self.content_ids = {i for i, t in enumerate(self.tokens) if t["kind"] in ("shape", "color")}

    def normalize(self, text: str) -> str:
        s = "".join(_norm_char(c) for c in text)
        return s.lower()

    def _en_word(self, w: str):
        if w in self.en_keys:
            return self.text_to_id[w]
        # simple plural normalization for open short English prompts
        if w.endswith("es") and w[:-2] in self.en_keys:
            return self.text_to_id[w[:-2]]
        if w.endswith("s") and w[:-1] in self.en_keys:
            return self.text_to_id[w[:-1]]
        return self.unk_id

    def tokenize(self, text: str):
        s = self.normalize(text)
        ids = []
        i = 0
        n = len(s)
        while i < n and len(ids) < self.max_tokens:
            ch = s[i]
            # ASCII alnum run -> English word (or number -> unk)
            if ch.isascii() and ch.isalnum():
                j = i
                while j < n and s[j].isascii() and s[j].isalnum():
                    j += 1
                w = s[i:j]
                if w.isdigit():
                    ids.append(self.text_to_id.get(w, self.unk_id))
                else:
                    ids.append(self._en_word(w))
                i = j
                continue
            # CJK / other: greedy longest match against zh keys
            matched = None
            for k in self.zh_keys:
                if s.startswith(k, i):
                    matched = k
                    break
            if matched is not None:
                ids.append(self.text_to_id[matched])
                i += len(matched)
                continue
            # whitespace / punctuation / unknown: skip whitespace, unk for other letters
            if ch.isspace() or not ch.isalnum():
                i += 1
                continue
            if "\u4e00" <= ch <= "\u9fff":
                ids.append(self.unk_id)
            i += 1
        return ids[: self.max_tokens]

    def content_positions(self, ids):
        return [i for i, tid in enumerate(ids) if tid in self.content_ids]

    def decode(self, ids):
        return [self.tokens[i]["text"] for i in ids]


if __name__ == "__main__":
    tk = Tokenizer()
    print("vocab size", len(tk.tokens), "content", len(tk.content_ids))
    for s in ["红色圆形", "红色圆形在蓝色背景上", "两个蓝色星形", "红色圆形和蓝色三角",
              "在蓝色背景上有一个红色圆形", "圆", "red circle", "two red circles",
              "a blue star on a green background", "red circle and blue triangle",
              "on blue background, a red circle", "左侧的红色圆形", "猫"]:
        ids = tk.tokenize(s)
        print(s, "->", tk.decode(ids), ids)
