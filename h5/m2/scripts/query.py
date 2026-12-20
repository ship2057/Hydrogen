#!/usr/bin/env python3
"""H5-M v2 query CLI (retrieval candidates / evidence only; no answer generation).

Examples:
  python3 query.py --query "ggml_backend_init" --k 10
  python3 query.py --query "llama model load" --mode hybrid --k 5 --source code_hydrogen
  python3 query.py --query "strawberry" --k 5 --no-text
  python3 query.py --query "有丝分裂" --k 5 --source textbook_ocr
  python3 query.py --symbol ggml_backend_init
  python3 query.py --stats
"""
import argparse
import json
import sys

from h5m_api import H5Memory, DEFAULT_ROOT


def main():
    ap = argparse.ArgumentParser(description="H5-M v2 retrieval CLI (candidates only)")
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--query", "-q", default=None)
    ap.add_argument("-k", "--k", type=int, default=10)
    ap.add_argument("--mode", choices=["bm25", "hybrid", "symbol"], default="hybrid")
    ap.add_argument("--source", default=None,
                    help="filter: code_hydrogen|code_llamafactory|docs_hydrogen|docs_llamafactory|code_comfyui|docs_comfyui|code_comfyui_venv|docs_comfyui_venv|textbook_ocr|h3_qa")
    ap.add_argument("--sources", default=None, help="comma-separated source filter")
    ap.add_argument("--type", dest="dtype", default=None, help="filter: code|doc|textbook|qa")
    ap.add_argument("--no-text", action="store_true", help="return 360-char snippet instead of full text")
    ap.add_argument("--no-snippet", action="store_true", help="omit text/snippet entirely (ids + metadata only)")
    ap.add_argument("--symbol", default=None, help="symbol index lookup by name")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--pretty", action="store_true")
    args = ap.parse_args()

    mem = H5Memory(args.root)
    if args.stats:
        s = mem.stats()
        s["load_seconds"] = mem.load_seconds
        print(json.dumps(s, ensure_ascii=False, indent=2))
        return
    if args.symbol:
        syms = mem.symbol_lookup(args.symbol, limit=args.k)
        print(json.dumps({"query": args.symbol, "mode": "symbol_index", "n": len(syms),
                          "symbols": syms, "load_seconds": mem.load_seconds},
                         ensure_ascii=False, indent=2))
        return
    if not args.query:
        ap.error("--query or --symbol or --stats is required")
    sources = args.sources.split(",") if args.sources else None
    t0 = __import__("time").perf_counter()
    res = mem.search(args.query, k=args.k, mode=args.mode, source=args.source,
                     sources=sources, dtype=args.dtype, return_text=not args.no_text,
                     snippet=not args.no_snippet)
    res["load_seconds"] = mem.load_seconds
    res["cli_total_ms"] = round((__import__("time").perf_counter() - t0) * 1000, 3)
    if not args.pretty:
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return
    print(f"query={res['query']!r} mode={res['mode']} k={res['k']} latency_ms={res['latency_ms']} load_s={mem.load_seconds}")
    for c in res["candidates"]:
        sym = (" sym=" + c["symbol"]) if c.get("symbol") else ""
        print(f"[{c['rank']:2d}] score={c['score']:.4f} bm25={c['bm25_score']:.4f} {c['source']} {c['path']}:{c['start_line']}-{c['end_line']}{sym}")
        txt = c.get("text") or c.get("snippet") or ""
        print("     " + txt[:260].replace("\n", " "))


if __name__ == "__main__":
    main()