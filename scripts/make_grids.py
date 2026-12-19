#!/usr/bin/env python3
"""Build target-vs-generated grids for H1 results (no fabricated images)."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def font():
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"]:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, 12)
            except Exception:
                pass
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--lang", default="zh")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", default="t0000,t0005,t0025,t0050,t0075,t0100,t0120,t0150,t0175,t0200,t0225,t0250")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--title", default="")
    args = ap.parse_args()
    scenes = {s["id"]: s for s in (json.loads(l) for l in open(DATA / "scenes_test.jsonl", encoding="utf-8"))}
    ids = [x.strip() for x in args.ids.split(",") if x.strip() in scenes][: args.n]
    f = font()
    cell = args.size
    lab = 34
    W = len(ids) * cell
    H = lab + 2 * cell + 22
    canvas = Image.new("RGB", (W, H), (245, 245, 245))
    d = ImageDraw.Draw(canvas)
    if args.title:
        d.text((6, 3), args.title, fill=(20, 20, 20), font=f)
    for i, sid in enumerate(ids):
        sc = scenes[sid]
        p = next((x for x in sc["prompts"] if x["lang"] == args.lang), sc["prompts"][0])
        tgt_path = ROOT / sc["targets"][str(args.size)]
        gen_path = ROOT / "results" / "preds" / args.tag / f"{sid}_{args.lang}.png"
        x = i * cell
        lbl = f"{sid} {p['text']}"
        # two-line label
        d.text((x + 3, 18), lbl[:26], fill=(20, 20, 20), font=f)
        if len(lbl) > 26:
            d.text((x + 3, 30), lbl[26:52], fill=(20, 20, 20), font=f)
        d.text((x + 3, lab + 2), "TARGET", fill=(0, 90, 0), font=f)
        canvas.paste(Image.open(tgt_path).convert("RGB").resize((cell, cell)), (x, lab + 16))
        if gen_path.exists():
            d.text((x + 3, lab + cell + 18), "GEN", fill=(120, 0, 0), font=f)
            canvas.paste(Image.open(gen_path).convert("RGB").resize((cell, cell)), (x, lab + cell + 30))
        else:
            d.text((x + 3, lab + cell + 18), "MISSING", fill=(200, 0, 0), font=f)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    print("wrote", out, canvas.size)


if __name__ == "__main__":
    main()
