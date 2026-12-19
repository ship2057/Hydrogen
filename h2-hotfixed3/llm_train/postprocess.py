#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""H2-hotfixed3 execution layer: deterministic code function-name rename/repair (Python reference).

Semantics (from PROMPT only; no eval ids/answers):
  1) extract requested entrypoint from prompt signature `def X(` (or common name patterns)
  2) strip markdown code fences; if no top-level def and prompt has a signature, prepend signature and indent body
  3) if top-level def(s) exist but requested X is absent: rename ONLY the first top-level def's name to X (word-boundary)
  4) if requested X is already defined: no change
  5) compile-validate; if compile fails, trim trailing non-code lines (max 8) until it compiles (reported as kind=trim)

`go_rename` subset (android -code-rename) is steps 1+3 only. Python full adds fence strip/prepend/trim/compile validation.
"""
import argparse
import json
import os
import re
import sys

DEFAULT_SIG_RE = re.compile(r"def\s+([A-Za-z_]\w*)\s*\(")
TOP_DEF_RE = re.compile(r"^def\s+([A-Za-z_]\w*)\s*\(", re.M)
FENCE_RE = re.compile(r"```(?:python|py)?\s*(.*?)```", re.S | re.I)
NAME_PATS = [
    re.compile(r"(?:函数签名|签名|Signature|signature)\s*[:：]?\s*def\s+([A-Za-z_]\w*)\s*\("),
    re.compile(r"def\s+([A-Za-z_]\w*)\s*\("),
    re.compile(r"(?:函数|方法|function)\s*(?:名为|叫做|named|name)?\s*([A-Za-z_]\w*)"),
    re.compile(r"名为\s*([A-Za-z_]\w*)"),
    re.compile(r"(?:实现|编写|写一个|写|define|implement|write)\s*(?:一个|a|an)?\s*(?:Python\s*)?(?:函数|function)?\s*([A-Za-z_]\w*)"),
]
STOP = {"python", "function", "def", "implement", "write", "define", "the", "a", "an", "return", "code", "only"}


def extract_entrypoint(prompt):
    p = prompt or ""
    for rx in NAME_PATS:
        for m in rx.finditer(p):
            name = m.group(1)
            if name.lower() not in STOP:
                return name
    return ""


def extract_signature(prompt):
    for line in (prompt or "").splitlines():
        m = re.search(r"def\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*:\s*$", line.strip())
        if m:
            return "def %s(%s):" % (m.group(1), m.group(2)), m.group(1)
    return "", ""


def strip_fences(text):
    t = text or ""
    m = FENCE_RE.search(t)
    if m:
        return m.group(1).strip("\n"), True
    if "```" in t:
        parts = t.split("```")
        if len(parts) >= 2:
            body = parts[1]
            if "\n" in body:
                body = body.split("\n", 1)[1]
            return body.strip("\n"), True
    return t, False


def _compiles(text):
    try:
        compile(text, "<repair>", "exec")
        return True
    except Exception:
        return False


def repair_code(response, prompt):
    """Return dict(text, changed, kind, entrypoint, compiled, go_rename_text)."""
    raw = response or ""
    ep = extract_entrypoint(prompt)
    sig, sig_ep = extract_signature(prompt)
    ep = ep or sig_ep
    # --- go_rename subset: first top-level def name -> ep (no other edits) ---
    defs = TOP_DEF_RE.findall(raw)
    go_text = raw
    if ep and defs and ep not in defs:
        go_text = TOP_DEF_RE.sub(lambda m: m.group(0).replace(m.group(1), ep, 1), raw, count=1)
    # --- python full repair ---
    text, fenced = strip_fences(raw)
    kind = "fence_strip" if fenced else "none"
    defs2 = TOP_DEF_RE.findall(text)
    changed = fenced
    if ep and not defs2:
        body = [ln for ln in text.splitlines() if ln.strip()]
        if body and sig:
            ind = "\n".join(("    " + ln) if ln.strip() else ln for ln in body)
            text = sig + "\n" + ind
            changed = True
            kind = "prepend_signature"
    elif ep and defs2 and ep not in defs2:
        text = TOP_DEF_RE.sub(lambda m: m.group(0).replace(m.group(1), ep, 1), text, count=1)
        changed = True
        kind = "rename"
    if changed:
        if ";" in kind:
            pass
    compiled = _compiles(text)
    if changed and not compiled:
        lines = text.rstrip().splitlines()
        for _ in range(8):
            if not lines:
                break
            lines = lines[:-1]
            cand = "\n".join(lines) + "\n"
            if _compiles(cand):
                text = cand
                kind = kind + "+trim"
                compiled = True
                break
    return {"text": text if changed else raw, "changed": bool(changed or (ep and defs and ep not in defs)),
            "kind": kind, "entrypoint": ep, "compiled": compiled, "go_rename_text": go_text}


def apply_to_preds(rows_path, preds_path, out_path):
    rows = [json.loads(l) for l in open(rows_path, encoding="utf-8") if l.strip()]
    preds = [json.loads(l) for l in open(preds_path, encoding="utf-8") if l.strip()]
    by_id = {str(r.get("id")): r for r in rows}
    out = []
    cnt = {}
    for p in preds:
        rid = str(p.get("id"))
        r = by_id.get(rid)
        resp = p.get("response", "")
        if r is None:
            out.append({**p, "repair": {"changed": False, "kind": "no_row"}})
            continue
        rp = repair_code(resp, r.get("prompt", ""))
        cnt[rp["kind"]] = cnt.get(rp["kind"], 0) + 1
        out.append({**p, "response_raw": resp, "response": rp["text"], "repair": {k: rp[k] for k in ("changed", "kind", "entrypoint", "compiled")}})
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            for o in out:
                f.write(json.dumps(o, ensure_ascii=False) + "\n")
    return out, cnt


SELF_TESTS = [
    ("请实现函数 sum_pair(a, b)：返回两数之和。只输出函数代码。\n函数签名: def sum_pair(a, b):",
     "```python\ndef _wrong(a, b):\n    return a + b\n```", "sum_pair", "def sum_pair(a, b):\n    return a + b"),
    ("Write a Python function clamp_value(x, lo, hi). Output only code.\nSignature: def clamp_value(x, lo, hi):",
     "return lo", "clamp_value", "def clamp_value(x, lo, hi):\n    return lo"),
    ("请编写函数 merge_two(xs, ys)：合并两个列表。\n签名: def merge_two(xs, ys):",
     "def merge_two(xs, ys):\n    return xs + ys\n\nprint('x')", "merge_two", None),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds")
    ap.add_argument("--rows")
    ap.add_argument("--out")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        ok = 0
        for prompt, resp, ep, want in SELF_TESTS:
            r = repair_code(resp, prompt)
            good = (r["entrypoint"] == ep) and (want is None or r["text"].startswith(want))
            print("SELFTEST", "PASS" if good else "FAIL", ep, r["kind"], r["compiled"], repr(r["text"][:60]))
            ok += int(good)
        print("self-test %d/%d" % (ok, len(SELF_TESTS)))
        return
    if not (args.preds and args.rows):
        ap.error("need --preds/--rows or --self-test")
    out, cnt = apply_to_preds(args.rows, args.preds, args.out)
    print(json.dumps({"n": len(out), "kinds": cnt, "out": args.out}, ensure_ascii=False))


if __name__ == "__main__":
    main()
