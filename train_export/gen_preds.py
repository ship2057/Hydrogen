#!/usr/bin/env python3
"""Generate H1 predictions (and debug JSON) over the test split via the Go CLI.

Usage examples:
  python3 train_export/gen_preds.py --model infer_go/models/h1_128.h1m --tag full --langs zh,en --ablate none --workers 3
  python3 train_export/gen_preds.py --model infer_go/models/h1_128.h1m --tag random_retrieval --langs zh --ablate random_retrieval --workers 3
  python3 train_export/gen_preds.py --model infer_go/models/h1_128.h1m --tag no_mem --langs zh --ablate none --workers 3
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLI = ROOT / "infer_go" / "bin" / "h1cli-linux-amd64"
DATA = ROOT / "data"
PREDS = ROOT / "results" / "preds"
DEBUG = ROOT / "results" / "debug"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--langs", default="zh,en")
    ap.add_argument("--ablate", default="none")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--split", default="test")
    ap.add_argument("--debug", action="store_true", default=True)
    ap.add_argument("--no-debug", dest="debug", action="store_false")
    ap.add_argument("--scenes", default="")
    args = ap.parse_args()
    langs = set(args.langs.split(","))
    scenes = [json.loads(l) for l in open(args.scenes or (DATA / f"scenes_{args.split}.jsonl"), encoding="utf-8")]
    if args.stride and args.stride > 1:
        scenes = scenes[:: args.stride]
    jobs = []
    for sc in scenes:
        for p in sc["prompts"]:
            if p["lang"] in langs:
                jobs.append((sc["id"], p["lang"], p["text"]))
    if args.limit:
        jobs = jobs[: args.limit]
    outdir = PREDS / args.tag
    dbgdir = DEBUG / args.tag
    outdir.mkdir(parents=True, exist_ok=True)
    dbgdir.mkdir(parents=True, exist_ok=True)
    model = str(Path(args.model).resolve())

    def run(job):
        sid, lang, text = job
        png = outdir / f"{sid}_{lang}.png"
        cmd = [str(CLI), "-model", model, "-prompt", text, "-out", str(png), "-json", "-ablate", args.ablate, "-seed", str(args.seed)]
        if args.debug:
            cmd.append("-debug")
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if r.returncode != 0:
            return (sid, lang, False, r.stdout.strip() or r.stderr.strip())
        try:
            j = json.loads(r.stdout.strip().splitlines()[-1])
        except Exception as e:
            return (sid, lang, False, f"json parse: {e}: {r.stdout[:200]}")
        if not j.get("ok", False):
            return (sid, lang, False, j.get("error", "not ok"))
        if args.debug:
            (dbgdir / f"{sid}_{lang}.json").write_text(json.dumps(j, ensure_ascii=False) + "\n", encoding="utf-8")
        return (sid, lang, True, {"ms_generate": j.get("ms_generate"), "png_bytes": j.get("png_bytes"), "size": j.get("size"), "model_sha256": j.get("model_sha256")})

    t0 = time.time()
    ok = 0; fails = []; times = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for k, res in enumerate(ex.map(run, jobs)):
            sid, lang, good, info = res
            if good:
                ok += 1
                if isinstance(info, dict) and info.get("ms_generate") is not None:
                    times.append(info["ms_generate"])
            else:
                fails.append({"scene": sid, "lang": lang, "error": info})
            if (k + 1) % 100 == 0:
                print(f"[{args.tag}] {k+1}/{len(jobs)} ok={ok} fails={len(fails)} elapsed={time.time()-t0:.1f}s", flush=True)
    summary = {"tag": args.tag, "model": model, "ablate": args.ablate, "seed": args.seed,
               "prompts": len(jobs), "ok": ok, "fails": fails, "langs": sorted(langs),
               "elapsed_s": round(time.time() - t0, 1),
               "ms_generate_mean": round(sum(times) / len(times), 2) if times else None,
               "ms_generate_min": round(min(times), 2) if times else None,
               "ms_generate_max": round(max(times), 2) if times else None}
    (ROOT / "results" / "preds" / f"{args.tag}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({k: summary[k] for k in ("tag", "prompts", "ok", "elapsed_s", "ms_generate_mean")}, ensure_ascii=False))
    if fails:
        print("FAILS:", fails[:5])
        sys.exit(1)


if __name__ == "__main__":
    main()
