#!/usr/bin/env python3
"""Build deterministic prompt sets for replay/CLI/ablation audits from data/scenes_test.jsonl + open prompts."""
import json, os
ROOT = "/home/ship-2057/dsh-space/tai/hydrogen_h1"
OUT = os.path.join(ROOT, "verify/out")
os.makedirs(OUT, exist_ok=True)
scenes = [json.loads(l) for l in open(os.path.join(ROOT, "data/scenes_test.jsonl"))]
test_prompts = []
for s in scenes:
    for p in s["prompts"]:
        test_prompts.append({"scene_id": s["id"], "lang": p["lang"], "prompt": p["text"], "template": p["template"],
                             "heldout_template": p["heldout_template"], "mode": s["mode"],
                             "tags": [s["mode"], "pair" if s["mode"] == "pair" else ("count2" if s["count"] == 2 else s["position"]),
                                      "bg" if s["bg"] else "nobg", "heldout_tpl" if p["heldout_template"] else "std_tpl",
                                      "color_omitted" if s["color_omitted"] else "has_color"]})
open_prompts = [
    # synonyms / aliases from DESIGN section 2
    "圆形", "圆圈", "圆环", "环形", "方块", "方形", "正方形", "圆角方块", "三角形", "钻石", "星星", "五角星", "心形", "心",
    "叉号", "叉", "加", "六角形", "条带", "棋盘", "格子", "波点", "点", "橘色", "天蓝", "粉红",
    # open compositions
    "红色圆形", "红色圆形在蓝色背景上", "两个蓝色星形", "红色圆形和蓝色三角", "red circle", "red circles",
    "two red circles", "big green triangle", "a blue star on a green background", "on yellow background, a red circle",
    "左边是红色圆形右边是蓝色三角", "左侧的红色圆形", "小粉红条带", "红圆", "红色", "蓝色圆形", "绿色背景上的黄色爱心",
    "紫色六边形", "黄色加号在右边", "白色爱心和黑色十字", "红色圆形在中间", "大红色圆形", "小蓝色菱形",
    "a big red circle", "small blue diamond", "the green ring", "checkerboard", "grid", "polka dots", "rounded square",
    "a red heart and a blue cross on a green background", "on the left is a yellow star and on the right is a purple plus",
    # formatting / normalization / tokenizer edges
    "ＣＩＲＣＬＥ", "Red Circle!", "  red   circle  ", "red-circle", "RED", "2 red circles", "red circle 123",
    "圆形图案", "圆的红色", "红色圆形图案", "红色圆形在蓝色背景上图案",
    # >8 content tokens / long prompts
    "红色圆形蓝色方块绿色三角黄色菱形紫色星形", "红色圆形和蓝色方块和绿色三角和黄色菱形",
    "红色圆形蓝色方块绿色三角黄色菱形紫色星形青色圆点橙色爱心白色十字黑色加号",
    "红色圆形蓝色方块绿色三角黄色菱形紫色星形青色圆点橙色爱心白色十字黑色加号红色圆形蓝色方块",
    # errors expected
    "猫", "hello", "apple", "红色", "大", "背景", "123", "!!!", "   ", "", "反色圆", "红色圆形和", "red", "on blue background",
]
with open(os.path.join(OUT, "prompts_test.jsonl"), "w") as f:
    for p in test_prompts: f.write(json.dumps(p, ensure_ascii=False) + "\n")
with open(os.path.join(OUT, "prompts_open.json"), "w") as f:
    json.dump(open_prompts, f, ensure_ascii=False, indent=1)
# stratified replay subset for 256: every 5th test prompt (120) + all heldout_tpl (120? no: every 4th) manageable
sub = []
for i, p in enumerate(test_prompts):
    if i % 5 == 0 or p["heldout_template"] and i % 4 == 0 or "color_omitted" in p["tags"] and i % 5 == 1 or "pair" in p["tags"] and i % 5 == 2:
        sub.append(p)
seen = set(); sub2 = []
for p in sub:
    k = (p["scene_id"], p["lang"])
    if k not in seen: seen.add(k); sub2.append(p)
json.dump(sub2, open(os.path.join(OUT, "prompts_replay256.json"), "w"), ensure_ascii=False, indent=1)
print("test prompts", len(test_prompts), "open", len(open_prompts), "replay256", len(sub2))
