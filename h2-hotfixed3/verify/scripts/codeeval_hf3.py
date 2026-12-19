#!/usr/bin/env python3
"""Independent reimplementation of official eval code semantics (H2-hotfixed3 verifier):
strip_fences -> extract_code (from first def/class/async def else import/from) -> compile_best (signature wrap if no def,
truncate trailing lines until AST compiles) -> entry must be defined -> execute test_code in subprocess -> pass."""
import ast, os, re, subprocess, sys, tempfile
def strip_fences(s):
    s=str(s or "")
    F=chr(96)*3
    if F in s:
        m=re.search(F+r"(?:python|py)?\s*\n?(.*?)"+F, s, re.S)
        if m: return m.group(1)
        parts=s.split(F)
        if len(parts)>=2:
            body=parts[1]
            if "\n" in body: body=body.split("\n",1)[1]
            return body
    return s
def extract_code(resp):
    s=strip_fences(resp)
    m=re.search(r"(?m)^[ \t]*(def|class|async def)\s+", s)
    if m: s=s[m.start():].lstrip("\n")
    else:
        m=re.search(r"(?m)^[ \t]*(import|from)\s+", s)
        if m: s=s[m.start():].lstrip("\n")
    return s.rstrip()+"\n"
def compile_code(code):
    lines=code.rstrip("\n").split("\n")
    if not lines: return False, code
    for k in range(len(lines),0,-1):
        cand="\n".join(lines[:k])+"\n"
        try:
            tree=ast.parse(cand)
            if len(tree.body)==0: continue
            compile(tree,"<gen>","exec")
            return True, cand
        except SyntaxError: continue
    return False, code
def compile_best(resp, entry, signature=""):
    raw=strip_fences(resp)
    has_def=bool(entry and re.search(r"(?m)^[ \t]*(def|class|async def)\s+", raw))
    cands=[]
    if has_def: cands.append(extract_code(raw))
    else:
        sig=(signature or "").strip()
        if sig.startswith("def ") or sig.startswith("async def "):
            sig2=sig if sig.endswith(":") else sig+":"
            body=raw.lstrip("\n")
            if body.strip(): cands.append(sig2+"\n"+body)
    cands.append(extract_code(raw))
    for c in cands:
        ok,cc=compile_code(c)
        if ok: return True, cc
    return False, extract_code(raw)
def eval_one(resp, row, timeout=3):
    entry=row.get("entrypoint") or (row.get("meta") or {}).get("entrypoint") or ""
    sig=row.get("signature") or (row.get("meta") or {}).get("signature") or ""
    okc, compiled=compile_best(resp, entry, sig)
    if not okc: return False, False, False
    if not entry: return True, False, False
    has_entry=bool(re.search(r"(?m)^[ \t]*(def|class)\s+"+re.escape(entry)+r"\b", compiled))
    if not has_entry: return True, False, False
    test_code=row.get("test_code") or ""
    tests=row.get("tests")
    if not test_code and not tests: return True, False, False
    if test_code:
        with tempfile.TemporaryDirectory(prefix="hfx3c_") as td:
            try:
                open(os.path.join(td,"solution.py"),"w",encoding="utf-8").write(compiled)
                r=subprocess.run([sys.executable,"-c",test_code],cwd=td,capture_output=True,timeout=timeout)
                return True, True, (r.returncode==0)
            except Exception:
                return True, True, False
    return True, True, False
