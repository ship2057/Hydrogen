#!/usr/bin/env python3
"""Hydrogen H1 procedural dataset generator (128 and 256 paired scenes).

Builds deterministic scenes with held-out (shape,color) combinations and
held-out template wordings for the test split. Renders anti-aliased targets.
No downloads, no external data.
"""
from __future__ import annotations
import argparse
import json
import math
import os
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vocab import (SHAPES, COLORS, SHAPE_ID, COLOR_ID, Tokenizer,
                   slot_for_shape, slot_for_obj_color, slot_for_bg_color, build_vocab)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

SHAPE_NAMES = [s[0] for s in SHAPES]
COLOR_NAMES = [c[0] for c in COLORS]

# RGB palette (0-255).
PALETTE = {
    "red": (216, 52, 48), "blue": (40, 96, 208), "green": (46, 156, 82),
    "yellow": (244, 198, 48), "purple": (132, 70, 188), "orange": (236, 128, 42),
    "cyan": (38, 176, 196), "pink": (236, 118, 168), "white": (242, 242, 242),
    "black": (30, 30, 34),
}
DEFAULT_BG = (232, 232, 232)
DEFAULT_OBJ = (30, 30, 34)

# Held-out (shape,color) pairs: never in train; every shape/color still appears in train.
def is_heldout_pair(shape: str, color: str) -> bool:
    return (SHAPE_ID[shape] * 3 + COLOR_ID[color] * 7) % 5 == 0

HELDOUT_PAIRS = [(s, c) for s in SHAPE_NAMES for c in COLOR_NAMES if is_heldout_pair(s, c)]
SEEN_PAIRS = [(s, c) for s in SHAPE_NAMES for c in COLOR_NAMES if not is_heldout_pair(s, c)]


def _hex_rgb(color):
    return np.array(PALETTE[color], dtype=np.float32) / 255.0


def lighten(rgb, f):
    return tuple(int(round(255 - (255 - c) * (1.0 - f))) for c in rgb)


def darken(rgb, f):
    return tuple(int(round(c * f)) for c in rgb)


def _shape_mask(shape, S, cx, cy, r):
    """Return PIL L mask (0..255) for shape at high-res canvas S."""
    m = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(m)
    if shape == "circle":
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
    elif shape == "ring":
        ro = r
        ri = r * 0.56
        d.ellipse([cx - ro, cy - ro, cx + ro, cy + ro], fill=255)
        d.ellipse([cx - ri, cy - ri, cx + ri, cy + ri], fill=0)
    elif shape == "square":
        rr = r * 0.16
        d.rounded_rectangle([cx - r, cy - r, cx + r, cy + r], radius=rr, fill=255)
    elif shape == "triangle":
        d.polygon([(cx, cy - r), (cx - 0.88 * r, cy + 0.72 * r), (cx + 0.88 * r, cy + 0.72 * r)], fill=255)
    elif shape == "diamond":
        d.polygon([(cx, cy - r), (cx + 0.82 * r, cy), (cx, cy + r), (cx - 0.82 * r, cy)], fill=255)
    elif shape == "star":
        pts = []
        for k in range(10):
            ang = -math.pi / 2 + k * math.pi / 5
            rad = r if k % 2 == 0 else r * 0.45
            pts.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
        d.polygon(pts, fill=255)
    elif shape == "heart":
        pts = []
        for k in range(64):
            t = 2 * math.pi * k / 64
            x = 16 * math.sin(t) ** 3
            y = -(13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t))
            pts.append((cx + x / 17.0 * r, cy + (y + 2.0) / 17.0 * r))
        d.polygon(pts, fill=255)
    elif shape == "cross":
        # X-shaped cross (diagonal bars)
        for sign in (-1, 1):
            w = 0.26 * r
            L = 0.95 * r
            dx, dy = math.cos(math.pi / 4) * L, math.sin(math.pi / 4) * L * sign
            nx, ny = -math.sin(math.pi / 4) * w * sign, math.cos(math.pi / 4) * w
            cs = [(cx - dx - nx, cy - dy - ny), (cx - dx + nx, cy - dy + ny),
                  (cx + dx + nx, cy + dy + ny), (cx + dx - nx, cy + dy - ny)]
            d.polygon(cs, fill=255)
    elif shape == "plus":
        w = 0.29 * r
        L = 0.92 * r
        d.rectangle([cx - L, cy - w, cx + L, cy + w], fill=255)
        d.rectangle([cx - w, cy - L, cx + w, cy + L], fill=255)
    elif shape == "hexagon":
        pts = [(cx + r * math.cos(math.pi / 6 + k * math.pi / 3), cy + r * math.sin(math.pi / 6 + k * math.pi / 3)) for k in range(6)]
        d.polygon(pts, fill=255)
    elif shape in ("stripes", "checker", "dots"):
        rr = r * 0.16
        if shape == "dots":
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
        else:
            d.rounded_rectangle([cx - r, cy - r, cx + r, cy + r], radius=rr, fill=255)
    else:
        raise ValueError(shape)
    return m


def _texture_layer(shape, S, cx, cy, r, rgb, mask):
    """Pattern fill for texture shapes (masked by mask)."""
    if shape == "stripes":
        arr = np.zeros((S, S, 3), dtype=np.float32)
        arr[:] = np.array(lighten(rgb, 0.72), dtype=np.float32) / 255.0
        band = max(2, int(round(0.16 * r)))
        yy = np.arange(S)[:, None]
        sel = np.broadcast_to(((yy + int(cy)) // band) % 2 == 0, (S, S))
        arr[sel] = np.array(rgb, dtype=np.float32) / 255.0
    elif shape == "checker":
        arr = np.zeros((S, S, 3), dtype=np.float32)
        arr[:] = np.array(lighten(rgb, 0.72), dtype=np.float32) / 255.0
        cell = max(3, int(round(0.27 * r)))
        yy, xx = np.mgrid[0:S, 0:S]
        sel = (((yy - int(cy)) // cell + (xx - int(cx)) // cell) % 2) == 0
        arr[sel] = np.array(rgb, dtype=np.float32) / 255.0
    elif shape == "dots":
        arr = np.zeros((S, S, 3), dtype=np.float32)
        arr[:] = np.array(lighten(rgb, 0.78), dtype=np.float32) / 255.0
        step = max(4, int(round(0.34 * r)))
        rad = max(1.5, 0.11 * r)
        yy, xx = np.mgrid[0:S, 0:S]
        ox = (xx - int(cx)) % step - step / 2
        oy = (yy - int(cy)) % step - step / 2
        sel = (ox * ox + oy * oy) <= rad * rad
        arr[sel] = np.array(rgb, dtype=np.float32) / 255.0
    else:
        raise ValueError(shape)
    out = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), "RGB")
    return out


def _draw_object(base_img, shape, color, cx, cy, r, S):
    rgb = PALETTE[color]
    mask = _shape_mask(shape, S, cx, cy, r)
    # shadow
    sd = Image.new("L", (S, S), 0)
    sd.paste(mask, (int(round(0.10 * r)), int(round(0.14 * r))))
    blur = max(1, int(round(0.13 * r)))
    sd = sd.filter(ImageFilter.GaussianBlur(blur))
    sd = sd.point(lambda v: int(v * 0.30))
    shadow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    shadow.putalpha(sd)
    base_img.alpha_composite(shadow)
    # outline + fill
    ow = max(2, int(round(0.045 * r)))
    try:
        eroded = mask.filter(ImageFilter.MinFilter(2 * ow + 1))
    except Exception:
        eroded = mask
    if shape in ("stripes", "checker", "dots"):
        fill_rgb = _texture_layer(shape, S, cx, cy, r, rgb, mask)
        layer = fill_rgb.convert("RGBA")
        a = eroded
    else:
        # vertical gradient fill
        top = np.array(lighten(rgb, 0.10), dtype=np.float32) / 255.0
        bot = np.array(darken(rgb, 0.86), dtype=np.float32) / 255.0
        y0, y1 = max(0, int(cy - r)), min(S, int(cy + r) + 1)
        t = np.clip((np.arange(S) - (cy - r)) / max(1.0, 2 * r), 0, 1)[:, None, None]
        grad = (top[None, None, :] * (1 - t) + bot[None, None, :] * t)
        arr = np.broadcast_to(grad, (S, S, 3)).copy()
        layer = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
        a = eroded
    layer.putalpha(a)
    base_img.alpha_composite(layer)
    # outline = mask - eroded, drawn with dark color
    out_a = Image.fromarray(np.clip(np.asarray(mask, dtype=np.int16) - np.asarray(eroded, dtype=np.int16), 0, 255).astype(np.uint8), "L")
    out_rgb = darken(rgb, 0.58)
    out_layer = Image.new("RGBA", (S, S), out_rgb + (0,))
    out_layer.putalpha(out_a)
    base_img.alpha_composite(out_layer)


def render_scene(scene, N):
    S = N * 2
    rng = random.Random(scene["seed"] * 131 + N)
    bg = scene.get("bg")
    bg_rgb = np.array(PALETTE[bg] if bg else DEFAULT_BG, dtype=np.float32) / 255.0
    # background vertical gradient + soft vignette
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    u = yy / max(1, S - 1)
    g = 1.06 - 0.12 * u
    cx0 = (xx - S / 2) / (S / 2)
    cy0 = (yy - S / 2) / (S / 2)
    vig = 1.0 - 0.07 * np.clip(cx0 * cx0 + cy0 * cy0, 0, 1.5)
    arr = bg_rgb[None, None, :] * g[:, :, None] * vig[:, :, None]
    img = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), "RGB").convert("RGBA")

    objs = scene["objects"]
    mode = scene["mode"]
    count = scene.get("count", 1)
    size = scene.get("size", "normal")
    pos = scene.get("position", "center")
    rfrac = {"normal": 0.29, "big": 0.375, "small": 0.195}[size]
    if mode == "pair" or count == 2:
        rfrac = 0.22 if mode == "pair" else 0.20
    r = rfrac * S * (1.0 + rng.uniform(-0.04, 0.04))
    y = S * 0.5 + rng.uniform(-0.02, 0.02) * S
    if mode == "pair" or count == 2:
        xs = [S * 0.30 + rng.uniform(-0.015, 0.015) * S, S * 0.70 + rng.uniform(-0.015, 0.015) * S]
    elif pos == "left":
        xs = [S * 0.29 + rng.uniform(-0.015, 0.015) * S]
    elif pos == "right":
        xs = [S * 0.71 + rng.uniform(-0.015, 0.015) * S]
    else:
        xs = [S * 0.5 + rng.uniform(-0.025, 0.025) * S]
    if count == 2:
        for k in range(2):
            _draw_object(img, objs[0]["shape"], objs[0]["color"] or "black", xs[k], y, r, S)
    elif mode == "pair":
        for k in range(2):
            o = objs[k]
            _draw_object(img, o["shape"], o["color"] or "black", xs[k], y, r, S)
    else:
        o = objs[0]
        _draw_object(img, o["shape"], o["color"] or "black", xs[0], y, r, S)
    out = img.convert("RGB").resize((N, N), Image.LANCZOS)
    return out


# ----------------------------- prompt generation -----------------------------

ZH_TEMPLATES = {
    "single_plain": ["{c}{s}", "{c}的{s}", "{c}{s}图案"],
    "single_bg": ["{c}{s}在{bg}背景上", "{bg}背景上的{c}{s}"],
    "single_size": ["大{c}{s}", "小{c}{s}"],
    "single_pos": ["{c}{s}在{pos}"],
    "single_count": ["两个{c}{s}", "两个{c}{s}图案"],
    "single_bg_wordorder": ["在{bg}背景上有一个{c}{s}", "在{bg}背景上放一个{c}{s}"],
    "pair_plain": ["{c1}{s1}和{c2}{s2}", "{c1}{s1}与{c2}{s2}"],
    "pair_bg": ["{c1}{s1}和{c2}{s2}在{bg}背景上", "{bg}背景上的{c1}{s1}和{c2}{s2}"],
    "pair_wordorder": ["左边是{c1}{s1}，右边是{c2}{s2}", "左边是{c1}{s1}右边是{c2}{s2}"],
    "default_plain": ["{s}", "{s}图案"],
}
EN_TEMPLATES = {
    "single_plain": ["{c} {s}", "a {c} {s}", "the {c} {s}"],
    "single_bg": ["{c} {s} on {bg} background", "a {c} {s} on a {bg} background"],
    "single_size": ["big {c} {s}", "small {c} {s}", "a {c} {s}"],
    "single_pos": ["{c} {s} on the {pos}"],
    "single_count": ["two {c} {s}s", "two {c} {s}"],
    "single_bg_wordorder": ["on {bg} background, a {c} {s}", "there is a {c} {s} on {bg} background"],
    "pair_plain": ["{c1} {s1} and {c2} {s2}", "a {c1} {s1} and a {c2} {s2}"],
    "pair_bg": ["{c1} {s1} and {c2} {s2} on {bg} background", "on {bg} background, a {c1} {s1} and a {c2} {s2}"],
    "pair_wordorder": ["on the left is a {c1} {s1} and on the right is a {c2} {s2}", "left is a {c1} {s1} and right is a {c2} {s2}"],
    "default_plain": ["{s}", "a {s}"],
}
POS_ZH = {"left": "左边", "right": "右边", "center": "中间"}
POS_EN = {"left": "left", "right": "right", "center": "center"}
# size templates encode big/small in the template itself; handled in prompt builder.

HELDOUT_TEMPLATES = {"single_bg_wordorder", "pair_wordorder"}


def _pick_alias(kind, concept, lang, rng):
    if kind == "shape":
        zh, en = next((z, e) for n, z, e in SHAPES if n == concept)
    else:
        zh, en = next((z, e) for n, z, e in COLORS if n == concept)
    arr = zh if lang == "zh" else en
    return rng.choice(arr)


def _pair_prompt(scene, lang, rng, template):
    o0, o1 = scene["objects"]
    kv = {}
    for key, val in (("c1", o0["color"]), ("s1", o0["shape"]), ("c2", o1["color"]), ("s2", o1["shape"])):
        if key.startswith("c"):
            kv[key] = _pick_alias("color", val, lang, rng)
        else:
            kv[key] = _pick_alias("shape", val, lang, rng)
    if scene.get("bg"):
        kv["bg"] = _pick_alias("color", scene["bg"], lang, rng)
    return template.format(**kv)


def _single_prompt(scene, lang, rng, template):
    o = scene["objects"][0]
    kv = {"s": _pick_alias("shape", o["shape"], lang, rng)}
    if o.get("color"):
        kv["c"] = _pick_alias("color", o["color"], lang, rng)
    if scene.get("bg"):
        kv["bg"] = _pick_alias("color", scene["bg"], lang, rng)
    if scene.get("position"):
        kv["pos"] = POS_ZH[scene["position"]] if lang == "zh" else POS_EN[scene["position"]]
    # For size templates choose the matching big/small wording.
    if template in ("single_size",):
        tpl = rng.choice(ZH_TEMPLATES[template] if lang == "zh" else EN_TEMPLATES[template])
        if scene.get("size") == "big":
            tpl = [x for x in (ZH_TEMPLATES[template] if lang == "zh" else EN_TEMPLATES[template]) if x.startswith(("大", "big", "a big")) or x.startswith("a ")]
            tpl = tpl[0] if tpl else ("大{c}{s}" if lang == "zh" else "big {c} {s}")
        else:
            tpl = [x for x in (ZH_TEMPLATES[template] if lang == "zh" else EN_TEMPLATES[template]) if x.startswith(("小", "small", "a small")) or x.startswith("a ")]
            tpl = tpl[0] if tpl else ("小{c}{s}" if lang == "zh" else "small {c} {s}")
        if scene.get("size") == "big" and lang == "en" and tpl.startswith("a "):
            tpl = "a big {c} {s}"
        if scene.get("size") == "small" and lang == "en" and tpl.startswith("a "):
            tpl = "a small {c} {s}"
        return tpl.format(**kv)
    return template.format(**kv)


def build_prompts(scene, rng, lang):
    tpls = ZH_TEMPLATES if lang == "zh" else EN_TEMPLATES
    mode = scene["mode"]
    if mode == "pair":
        if scene.get("bg"):
            name = "pair_bg"
        else:
            name = "pair_plain"
        if scene.get("heldout_template") and not scene.get("is_train"):
            name = "pair_wordorder"
        tpl = rng.choice(tpls[name])
        return _pair_prompt(scene, lang, rng, tpl), name, name in HELDOUT_TEMPLATES
    # single
    if scene.get("color_omitted"):
        name = "default_plain"
    elif scene.get("bg") and scene.get("heldout_template") and not scene.get("is_train"):
        name = "single_bg_wordorder"
    elif scene.get("bg"):
        name = "single_bg"
    elif scene.get("size") in ("big", "small"):
        name = "single_size"
    elif scene.get("position") in ("left", "right", "center"):
        name = "single_pos"
    elif scene.get("count") == 2:
        name = "single_count"
    else:
        name = "single_plain"
    tpl = rng.choice(tpls[name])
    if name == "single_pos":
        pos = scene["position"]
        # template EN "on the {pos}", ZH "{c}{s}在{pos}" (pos already localized)
        if lang == "zh":
            tpl = rng.choice(tpls[name])
    if name == "single_size":
        # explicit big/small template
        if lang == "zh":
            tpl = "大{c}{s}" if scene["size"] == "big" else "小{c}{s}"
        else:
            tpl = rng.choice(["big {c} {s}", "a big {c} {s}"]) if scene["size"] == "big" else rng.choice(["small {c} {s}", "a small {c} {s}"])
    return _single_prompt(scene, lang, rng, tpl), name, name in HELDOUT_TEMPLATES


def _concept_targets(tokens, tk, scene, prompt_info):
    """Map tokenizer content tokens to expected memory slots/pairing from parse."""
    # Count expected objects / bg.
    bg = scene.get("bg")
    objs = scene["objects"]
    shape_objs = [o["shape"] for o in objs]
    obj_colors = [o["color"] for o in objs]
    # For count two single: only object 0 represented; same shape/color.
    shape_i = 0
    obj_color_i = 0
    out = []
    bg_assigned = 0
    for pos, tid in enumerate(tokens):
        t = tk.tokens[tid]
        if t["kind"] == "shape":
            oi = min(shape_i, len(objs) - 1)
            out.append({"index": pos, "text": t["text"], "kind": "shape", "concept": t["concept"],
                        "slot": slot_for_shape(t["concept"]), "role": "shape", "obj_slot": oi, "is_bg": False})
            shape_i += 1
        elif t["kind"] == "color":
            c = t["concept"]
            if bg is not None and c == bg and bg_assigned < 1:
                out.append({"index": pos, "text": t["text"], "kind": "color", "concept": c,
                            "slot": slot_for_bg_color(c), "role": "bgcolor", "obj_slot": 0, "is_bg": True})
                bg_assigned += 1
            else:
                oi = min(obj_color_i, len(objs) - 1)
                out.append({"index": pos, "text": t["text"], "kind": "color", "concept": c,
                            "slot": slot_for_obj_color(c), "role": "objcolor", "obj_slot": oi, "is_bg": False})
                obj_color_i += 1
    return out


def make_scene(split, idx, rng, tk):
    is_train = split == "train"
    if split == "test":
        # 300 scenes as specified
        if idx < 90:
            mode = "single"; pair = rng.choice(HELDOUT_PAIRS); bg = None; size = "normal"; pos = None; count = 1; held_tpl = False
            mix = rng.random()
            if mix < 0.22: bg = rng.choice([c for c in COLOR_NAMES if c != pair[1]])
            elif mix < 0.42: pos = rng.choice(["left", "right"])
            elif mix < 0.57: size = rng.choice(["big", "small"])
            elif mix < 0.72: count = 2
        elif idx < 130:
            mode = "single"; pair = rng.choice(HELDOUT_PAIRS); bg = rng.choice([c for c in COLOR_NAMES if c != pair[1]]); size = "normal"; pos = None; count = 1; held_tpl = True
        elif idx < 170:
            mode = "pair"; pair = None; bg = None; size = "normal"; pos = None; count = 1; held_tpl = False
        elif idx < 190:
            mode = "pair"; pair = None; bg = rng.choice(COLOR_NAMES); size = "normal"; pos = None; count = 1; held_tpl = True
        elif idx < 230:
            mode = "single"; pair = rng.choice([(rng.choice(SHAPE_NAMES), None)]); bg = None; size = "normal"; pos = None; count = 1; held_tpl = False
        elif idx < 260:
            mode = "single"; pair = rng.choice(HELDOUT_PAIRS); bg = rng.choice([c for c in COLOR_NAMES if c != pair[1]]); size = "normal"; pos = None; count = 1; held_tpl = False
        else:
            mode = "pair"; pair = None; bg = rng.choice(COLOR_NAMES); size = "normal"; pos = None; count = 1; held_tpl = False
    else:
        if is_train:
            u = rng.random()
            if u < 0.32: mode = "single"; pair = rng.choice(SEEN_PAIRS); bg = None; size = "normal"; pos = None; count = 1
            elif u < 0.40: mode = "single"; pair = (rng.choice(SHAPE_NAMES), None); bg = None; size = "normal"; pos = None; count = 1
            elif u < 0.54: mode = "single"; pair = rng.choice(SEEN_PAIRS); bg = rng.choice([c for c in COLOR_NAMES if c != pair[1]]); size = "normal"; pos = None; count = 1
            elif u < 0.64: mode = "single"; pair = rng.choice(SEEN_PAIRS); bg = None; size = rng.choice(["big", "small"]); pos = None; count = 1
            elif u < 0.74: mode = "single"; pair = rng.choice(SEEN_PAIRS); bg = None; size = "normal"; pos = rng.choice(["left", "right", "center"]); count = 1
            elif u < 0.82: mode = "single"; pair = rng.choice(SEEN_PAIRS); bg = None; size = "normal"; pos = None; count = 2
            else: mode = "pair"; pair = None; bg = rng.choice(COLOR_NAMES) if rng.random() < 0.45 else None; size = "normal"; pos = None; count = 1
        else:
            # val: heldout pairs, standard templates
            u = rng.random()
            if u < 0.55: mode = "single"; pair = rng.choice(HELDOUT_PAIRS); bg = None; size = "normal"; pos = None; count = 1
            elif u < 0.72: mode = "single"; pair = rng.choice(HELDOUT_PAIRS); bg = rng.choice([c for c in COLOR_NAMES if c != pair[1]]); size = "normal"; pos = None; count = 1
            elif u < 0.82: mode = "single"; pair = rng.choice(HELDOUT_PAIRS); bg = None; size = "normal"; pos = rng.choice(["left", "right"]); count = 1
            elif u < 0.90: mode = "single"; pair = rng.choice(HELDOUT_PAIRS); bg = None; size = rng.choice(["big", "small"]); pos = None; count = 1
            else: mode = "pair"; pair = None; bg = rng.choice(COLOR_NAMES) if rng.random() < 0.5 else None; size = "normal"; pos = None; count = 1
        held_tpl = False
    color_omitted = False
    objects = []
    if mode == "pair":
        if is_train or split == "val":
            a = rng.choice(SEEN_PAIRS)
            b = rng.choice(SEEN_PAIRS)
            tries = 0
            while (a == b or a[0] == b[0]) and tries < 20:
                b = rng.choice(SEEN_PAIRS); tries += 1
            if not is_train and split == "val":
                a = rng.choice(HELDOUT_PAIRS); b = rng.choice(HELDOUT_PAIRS)
                while b[0] == a[0]:
                    b = rng.choice(HELDOUT_PAIRS)
        else:
            a = rng.choice(HELDOUT_PAIRS); b = rng.choice(HELDOUT_PAIRS)
            while b[0] == a[0]:
                b = rng.choice(HELDOUT_PAIRS)
        objects = [{"shape": a[0], "color": a[1]}, {"shape": b[0], "color": b[1]}]
        if bg:
            while bg in (a[1], b[1]):
                bg = rng.choice(COLOR_NAMES)
    else:
        if pair[1] is None:
            color_omitted = True
            objects = [{"shape": pair[0], "color": None}]
        else:
            objects = [{"shape": pair[0], "color": pair[1]}]
            if bg:
                while bg == pair[1]:
                    bg = rng.choice(COLOR_NAMES)
    scene = {
        "id": f"{split[0]}{idx:04d}", "split": split,
        "mode": mode, "objects": objects, "bg": bg,
        "size": size, "position": pos, "count": count,
        "color_omitted": color_omitted,
        "heldout_pair": (mode != "pair" and objects[0]["color"] is not None and is_heldout_pair(objects[0]["shape"], objects[0]["color"]))
                        or (mode == "pair" and all(is_heldout_pair(o["shape"], o["color"]) for o in objects)),
        "heldout_template": bool(held_tpl),
        "seed": (0x48593100 if split == "train" else (0x48593200 if split == "val" else 0x48593300)) + idx * 17 + 3,
        "targets": {"128": f"data/images128/{split}/{split[0]}{idx:04d}.png",
                    "256": f"data/images256/{split}/{split[0]}{idx:04d}.png"},
    }
    return scene


def _render_task(args):
    scene, out_root = args
    out_root = Path(out_root)
    paths = {}
    for N in (128, 256):
        d = out_root / f"images{N}" / scene["split"]
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{scene['id']}.png"
        img = render_scene(scene, N)
        img.save(p, optimize=False)
        paths[str(N)] = str(Path("data") / f"images{N}" / scene["split"] / f"{scene['id']}.png")
    return scene["id"], paths


def build_split(split, n, tk, seed):
    rng = random.Random(seed)
    scenes = []
    for i in range(n):
        sc = make_scene(split, i, rng, tk)
        sc["is_train"] = split == "train"
        prng = random.Random(sc["seed"] ^ 0x9E3779B9)
        prompts = []
        for lang in ("zh", "en"):
            text, tname, held = build_prompts(sc, prng, lang)
            ids = tk.tokenize(text)
            targets = _concept_targets(ids, tk, sc, {})
            prompts.append({"lang": lang, "text": text, "template": tname, "heldout_template": held,
                            "tokens": tk.decode(ids), "token_ids": ids, "token_targets": targets})
        sc["prompts"] = prompts
        scenes.append(sc)
    return scenes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DATA))
    ap.add_argument("--train-n", type=int, default=6000)
    ap.add_argument("--val-n", type=int, default=300)
    ap.add_argument("--test-n", type=int, default=300)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--splits", default="train,val,test")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    tk = Tokenizer()
    (out / "vocab.json").write_text(json.dumps(build_vocab(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    counts = {"train": args.train_n, "val": args.val_n, "test": args.test_n}
    all_scenes = []
    for split in args.splits.split(","):
        sc = build_split(split, counts[split], tk, seed=0x51F + {"train": 1, "val": 2, "test": 3}[split])
        all_scenes.extend(sc)
        (out / f"scenes_{split}.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in sc), encoding="utf-8")
        print(f"[datagen] {split}: {len(sc)} scenes; prompts={sum(len(s['prompts']) for s in sc)}; heldout_pair={sum(1 for s in sc if s['heldout_pair'])}; heldout_template={sum(1 for s in sc if s['heldout_template'])}")
    print(f"[datagen] heldout pairs ({len(HELDOUT_PAIRS)}):", HELDOUT_PAIRS)
    print(f"[datagen] seen pairs: {len(SEEN_PAIRS)}; shapes covered in train: {len(set(p[0] for p in SEEN_PAIRS))}; colors covered: {len(set(p[1] for p in SEEN_PAIRS))}")
    if not args.no_images:
        t0 = time.time()
        jobs = [(s, str(out)) for s in all_scenes]
        with Pool(args.workers) as pool:
            for k, (sid, paths) in enumerate(pool.imap_unordered(_render_task, jobs, chunksize=8)):
                if k % 500 == 0:
                    print(f"[datagen] rendered {k}/{len(jobs)} ({time.time()-t0:.1f}s)")
        print(f"[datagen] rendered {len(jobs)} scenes x2 sizes in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
