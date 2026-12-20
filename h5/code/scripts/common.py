"""Shared utilities: JSON extraction, sandboxed test execution, normalization, dedup."""
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile

HARNESS = r"""
import json, sys
sol_path, tests_path = sys.argv[1], sys.argv[2]
code = open(sol_path, encoding="utf-8").read()
tests = json.load(open(tests_path, encoding="utf-8"))
ns = {"__name__": "__solution__"}
try:
    exec(compile(code, "solution.py", "exec"), ns)
except Exception as e:
    print(json.dumps({"compiled": False, "passed": 0, "total": len(tests), "error": "compile/exec: " + repr(e)[:300], "failed": []}))
    sys.exit(0)
failed = []
for i, t in enumerate(tests):
    try:
        exec(t, ns)
    except Exception as e:
        failed.append({"i": i, "test": t[:160], "error": repr(e)[:200]})
print(json.dumps({"compiled": True, "passed": len(tests) - len(failed), "total": len(tests), "failed": failed[:3]}))
"""


def clean_text(s):
    return re.sub(r"\s+", " ", (s or "")).strip()


def extract_json(text):
    """Extract first JSON value from an LLM reply (handles fences / prose)."""
    if text is None:
        return None
    t = text.strip()
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()
    candidates = []
    if t.startswith("```"):
        t2 = re.sub(r"^```[a-zA-Z]*\s*", "", t)
        t2 = re.sub(r"\s*```$", "", t2)
        candidates.append(t2.strip())
    candidates.append(t)
    m = re.search(r"```(?:json)?\s*(.*?)```", t, flags=re.S)
    if m:
        candidates.append(m.group(1).strip())
    for cand in candidates:
        try:
            return json.loads(cand)
        except Exception:
            pass
    for open_ch, close_ch in (("[", "]"), ("{", "}")):
        start = t.find(open_ch)
        if start == -1:
            continue
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(t)):
            ch = t[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    snippet = t[start:i + 1]
                    try:
                        return json.loads(snippet)
                    except Exception:
                        break
    return None


def run_tests(code, tests, timeout=8.0, entry_point=None):
    """Execute solution code against list of assert-expression strings in a subprocess."""
    tests = [t for t in (tests or []) if isinstance(t, str) and t.strip()]
    if not tests:
        return {"compiled": False, "passed": 0, "total": 0, "error": "no tests", "failed": []}
    with tempfile.TemporaryDirectory(prefix="h5code_") as td:
        sol = os.path.join(td, "solution.py")
        tst = os.path.join(td, "tests.json")
        har = os.path.join(td, "harness.py")
        with open(sol, "w", encoding="utf-8") as f:
            f.write(code)
        with open(tst, "w", encoding="utf-8") as f:
            json.dump(tests, f)
        with open(har, "w", encoding="utf-8") as f:
            f.write(HARNESS)
        try:
            p = subprocess.run([sys.executable, "-I", har, sol, tst], capture_output=True,
                               text=True, timeout=timeout, cwd=td)
        except subprocess.TimeoutExpired:
            return {"compiled": True, "passed": 0, "total": len(tests), "error": "timeout", "failed": []}
        out = (p.stdout or "").strip().splitlines()
        if not out:
            return {"compiled": False, "passed": 0, "total": len(tests),
                    "error": "no output: " + (p.stderr or "")[-200:], "failed": []}
        try:
            return json.loads(out[-1])
        except Exception:
            return {"compiled": False, "passed": 0, "total": len(tests),
                    "error": "bad harness output: " + out[-1][:200], "failed": []}


def check_code_syntax(code, entry_point=None):
    """Return (ok, msg). Checks syntax and that entry_point is defined at top level."""
    if not isinstance(code, str) or not code.strip():
        return False, "empty code"
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, "syntax error: " + str(e)[:160]
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    names.add(t.id)
    if entry_point and entry_point not in names:
        return False, "entry point %r not defined at top level (found %s)" % (entry_point, sorted(names)[:6])
    return True, "ok"


def sha1(s):
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def norm_prompt(s):
    s = (s or "").lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^a-z0-9_ ]+", "", s)
    return s.strip()


def ngrams(tokens, n=8):
    if len(tokens) < n:
        return {tuple(tokens)}
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b))


def tokenize(s):
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+", (s or "").lower())


def code_from_reply(text):
    """Extract python code block or raw code from assistant reply."""
    if not text:
        return ""
    fence = chr(96) * 3
    m = re.findall(fence + r"(?:python|py)?\s*(.*?)" + fence, text, flags=re.S)
    if m:
        return m[-1].strip()
    return text.strip()