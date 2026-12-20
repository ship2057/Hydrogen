#!/usr/bin/env python3
"""Subprocess wrapper around official LiveCodeBench testing_util.run_test.

Usage: lcb_exec_one.py payload.json
payload = {"sample": {"input_output": ...}, "generation": code, "timeout": 6}
prints {"results": [1/0/-1/-2...], "metadata": ...}
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "third_party", "lcb"))
from testing_util import run_test  # noqa: E402

def main():
    payload = json.load(open(sys.argv[1], "r", encoding="utf-8"))
    res, meta = run_test(payload["sample"], test=payload["generation"], debug=False, timeout=int(payload.get("timeout", 6)))
    norm = []
    for x in res:
        try:
            if hasattr(x, "item"):
                x = x.item()
        except Exception:
            pass
        if isinstance(x, bool):
            norm.append(1 if x else 0)
        elif isinstance(x, (int, float)):
            norm.append(int(x) if x > 0 else int(x))
        else:
            norm.append(-3)
    out = {"results": norm}
    try:
        json.dumps(meta)
        out["metadata"] = meta
    except Exception:
        out["metadata"] = {"repr": repr(meta)[:500]}
    print(json.dumps(out, default=str))

if __name__ == "__main__":
    main()
