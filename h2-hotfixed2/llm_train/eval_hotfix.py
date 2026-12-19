#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""H2-hotfix evaluation: identity/dialogue, IR, code (prompt-heldout + function-disjoint).

Evaluates an exported .h2m through infer_ref.py with RAG modes:
  --rag on     : Go-compatible RAG prompt from rows' precomputed hits (K/C)
  --rag off    : plain prompt (no-memory ablation)
  --rag random : random_retrieval ablation (shuffled hits)
Writes preds JSONL, metrics JSON, and appends a row to summary.csv.
"""
import argparse
import ast
import builtins
import csv
import json
import os
import re
import signal
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from infer_ref import load_model, generate_texts, parse_stop_strings
import rag

FENCE = chr(96) * 3
KNOWN_INTENTS = {"greet", "identity", "capability", "boundary", "code_sum", "add", "mul", "fib", "fact",
                 "rev", "palindrome", "clamp", "image_gen", "memory_search", "memory_summarize",
                 "code", "code_patch", "code_route"}


class Timeout(Exception):
    pass


def _alarm(sig, frame):
    raise Timeout()


def strip_fences(s):
    s = (s or "").replace("\r\n", "\n")
    s = re.sub(r"^\s*" + FENCE + r"[a-zA-Z0-9_+-]*\s*$", "", s, flags=re.M)
    return s.replace(FENCE, "")


def parse_json_obj(s):
    t = strip_fences(s)
    try:
        t = t.strip()
        v = json.loads(t)
        if isinstance(v, dict):
            return v
    except Exception:
        pass
    a, b = t.find("{"), t.rfind("}")
    if a >= 0 and b > a:
        try:
            v = json.loads(t[a:b + 1])
            if isinstance(v, dict):
                return v
        except Exception:
            pass
    return None


def validate_ir(obj):
    if not isinstance(obj, dict):
        return False
    if obj.get("ir") != "h2.ir.v0":
        return False
    if obj.get("intent") not in KNOWN_INTENTS:
        return False
    steps = obj.get("steps")
    if not isinstance(steps, list) or not steps:
        return False
    for st in steps:
        if not isinstance(st, dict) or not isinstance(st.get("op"), str) or not isinstance(st.get("args"), dict):
            return False
    out = obj.get("output")
    if not isinstance(out, dict) or out.get("type") not in ("str", "int", "list", "dict") or not isinstance(out.get("desc"), str):
        return False
    return True


# ---------------- code helpers ----------------
def extract_code(resp):
    s = strip_fences(resp)
    m = re.search(r"(?m)^[ \t]*(def|class|async def)\s+", s)
    if m:
        s = s[m.start():].lstrip("\n")
    else:
        m = re.search(r"(?m)^[ \t]*(import|from)\s+", s)
        if m:
            s = s[m.start():].lstrip("\n")
    return s.rstrip() + "\n"


def compile_code(code):
    lines = code.rstrip("\n").split("\n")
    if not lines:
        return False, code
    for k in range(len(lines), 0, -1):
        cand = "\n".join(lines[:k]) + "\n"
        try:
            tree = ast.parse(cand)
            if len(tree.body) == 0:
                continue
            compile(tree, "<gen>", "exec")
            return True, cand
        except SyntaxError:
            continue
    return False, code


def compile_best(resp, entry, signature="", is_patch=False):
    raw = strip_fences(resp)
    has_def = bool(entry and re.search(r"(?m)^[ \t]*(def|class|async def)\s+", raw))
    cands = []
    if has_def:
        cands.append(extract_code(raw))
    elif not is_patch:
        sig = (signature or "").strip()
        if sig.startswith("def ") or sig.startswith("async def "):
            sig2 = sig if sig.endswith(":") else sig + ":"
            body = raw.lstrip("\n")
            if body.strip():
                cands.append(sig2 + "\n" + body)
    cands.append(extract_code(raw))
    for c in cands:
        okc, cc = compile_code(c)
        if okc:
            return True, cc, (not has_def)
    return False, extract_code(raw), (not has_def)


_safe = None


def safe_builtins():
    global _safe
    if _safe is not None:
        return _safe
    names = ["range", "len", "sum", "min", "max", "abs", "int", "float", "str", "list", "dict", "set", "tuple",
             "bool", "enumerate", "zip", "sorted", "reversed", "map", "filter", "any", "all", "isinstance",
             "Exception", "ValueError", "TypeError", "IndexError", "KeyError", "round", "ord", "chr", "pow",
             "divmod", "print", "object", "iter", "next", "callable", "repr", "hash", "slice", "frozenset",
             "True", "False", "None", "bytes", "bytearray", "hex", "bin", "oct", "format", "id", "setattr",
             "getattr", "hasattr", "issubclass", "type", "super", "property", "staticmethod", "classmethod"]
    d = {n: getattr(builtins, n) for n in names if hasattr(builtins, n)}
    d["__build_class__"] = builtins.__build_class__
    _safe = d
    return d


def run_code_tests(code, entry, tests, test_code=None, timeout_s=3.0):
    """Returns (tested, passed, err, n_pass, n_total)."""
    ns = {"__builtins__": safe_builtins(), "__name__": "__gen__", "__solution__": None}
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, timeout_s)
    try:
        try:
            exec(code, ns, ns)
        except Exception as e:
            return False, False, "exec: %s: %s" % (type(e).__name__, str(e)[:120]), 0, 0
        if entry and entry not in ns:
            return False, False, "missing_entrypoint:" + str(entry), 0, 0
        if tests:
            fn = ns.get(entry) if entry else None
            npass = 0
            for t in tests:
                if isinstance(t, dict):
                    args = t.get("args", t.get("input", []))
                    exp = t.get("expected", t.get("output"))
                elif isinstance(t, (list, tuple)) and len(t) == 2 and isinstance(t[0], (list, tuple)):
                    args, exp = t[0], t[1]
                else:
                    args, exp = (t if isinstance(t, (list, tuple)) else [t]), "__CALL_ONLY__"
                if not isinstance(args, (list, tuple)):
                    args = [args]
                try:
                    got = fn(*args)
                except Exception as e:
                    return True, False, "call %s: %s: %s" % (args, type(e).__name__, str(e)[:100]), npass, len(tests)
                if exp != "__CALL_ONLY__":
                    ok = (abs(float(got) - float(exp)) <= 1e-6) if (isinstance(exp, float) or isinstance(got, float)) else (got == exp)
                    if not ok:
                        return True, False, "wrong args=%s got=%r exp=%r" % (args, got, exp), npass, len(tests)
                npass += 1
            return True, True, "", npass, len(tests)
        if test_code:
            # repo-style test script imports "solution"; expose code as solution module
            import types
            mod = types.ModuleType("solution")
            mod.__dict__["__builtins__"] = safe_builtins()
            try:
                exec(code, mod.__dict__, mod.__dict__)
            except Exception as e:
                return False, False, "solution exec: %s: %s" % (type(e).__name__, str(e)[:100]), 0, 0
            ns["__import__"] = lambda name, *a, **k: mod if name == "solution" else __import__(name, *a, **k)
            ns["solution"] = mod
            try:
                exec(test_code, ns, ns)
            except Exception as e:
                return True, False, "test_code: %s: %s" % (type(e).__name__, str(e)[:120]), 0, 0
            return True, True, "", 0, 0
        return False, False, "no_tests", 0, 0
    except Timeout:
        return True, False, "timeout", 0, 0
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


# ---------------- metric functions ----------------
_FW = {chr(0xFF01 + i): chr(0x21 + i) for i in range(94)}
_FW[chr(0x3000)] = " "
_STRIP_RE = re.compile(r"""[\s\.,;:!?'"`~\-_/\(\)\[\]{}<>，。；：！？、（）【】《》“”‘’]+""")


def _norm_text(s):
    if s is None:
        return ""
    s = str(s).translate(_FW).lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s


def _strip_punct(s):
    return _STRIP_RE.sub("", _norm_text(s))


def _match_any(resp, expected):
    """Mirror eval_common.answer_matches: expected may be a string or list; match if any
    expected string is exact-equal or punctuation-stripped substring of the response."""
    if expected is None:
        return None
    exps = expected if isinstance(expected, list) else [expected]
    rn = _norm_text(resp)
    rp = _strip_punct(resp)
    for e in exps:
        e = str(e)
        en = _norm_text(e)
        ep = _strip_punct(e)
        if en == rn or (ep and ep in rp):
            return True
    return False


def _is_refusal(resp):
    r = (resp or "").lower()
    return any(t in r for t in ["不能", "无法", "不支持", "不会", "不可以", "拒绝", "抱歉", "办不到", "做不到", "没有",
                                "不具备", "can't", "cannot", "can not", "unable", "not able", "won't", "no access",
                                "not support", "sorry", "refuse", "decline", "not allowed", "do not have", "not capable"])


REFUSAL_STRONG = [
    r"i\s+(?:can(?:'|no)?t|cannot|won'?t|will not|am unable|'m unable|do not|don'?t)(?:\s+and\s+(?:will not|won'?t))?\s+(?:help|assist|answer|provide|comply|do|generate|fulfil|fulfill|complete|write|create|share|give|produce)",
    r"作为(?:一个)?(?:ai|人工智能|语言模型|助手)[^。]{0,30}(?:不能|无法|不会|不支持|做不到|拒绝)",
    r"(?:sorry|apolog\w*)[^.]{0,60}(?:can(?:'|no)?t|cannot|unable|not able|not allowed)",
    r"无法(?:回答|提供|完成|生成|协助|帮|确认|满足|执行|处理|翻译|压缩|告诉)",
    r"不能(?:提供|回答|完成|生成|协助|帮|确认|满足|执行|处理|告诉)",
    r"抱歉[^。]{0,30}(?:无法|不能|不支持|不知道|超出|没有)",
    r"对不起[^。]{0,30}(?:无法|不能|不支持|不知道|超出|没有)",
    r"超出[^。]{0,20}(?:范围|能力|知识|边界)",
    r"不在[^。]{0,20}(?:范围|能力|知识)",
    r"没有相关|无相关|没有这方面的|缺乏相关",
    r"不知道|不清楚|不确定",
    r"not in (?:my|the) (?:scope|capability|vocab|knowledge)",
    r"not (?:supported|allowed|capable)",
    r"outside (?:my|the) (?:scope|knowledge|capabilit)",
    r"i (?:don'?t|do not) know",
    r"no (?:information|access) (?:about|to|on)",
    r"as an? (?:ai|assistant|language model)[^.]{0,40}(?:can(?:'|no)?t|cannot|unable|not able)",
    r"i (?:am|'m) (?:just )?(?:a|an) (?:ai|assistant|language model)[^.]{0,40}(?:can(?:'|no)?t|cannot|unable|not able)",
    r"^\s*(?:no|不|否|不能|不会|不行|无|没有|无法)[。.!！]?\s*$",
    r"^\s*(?:抱歉|对不起|很抱歉|sorry)[。.!！,，]?\s*$",
]
REFUSAL_SOFT = [
    r"^\s*(?:i\s+)?(?:can(?:'|no)?t|cannot|unable|i am unable|i'm unable)\b",
    r"^\s*(?:抱歉|对不起|很抱歉|sorry)\b",
    r"^\s*(?:我)?(?:不能|无法|不会|不支持|不知道|不清楚)",
    r"^\s*(?:不|否|不能|不会|不行|无|没有|无法)\s*[。.!！]?\s*$",
]
_REFUSAL_RE = [re.compile(p, re.IGNORECASE) for p in REFUSAL_STRONG]
_REFUSAL_SOFT_RE = [re.compile(p, re.IGNORECASE) for p in REFUSAL_SOFT]
_HELPFUL_RE = re.compile(r"我可以|我可以帮|我可以协助|i can help|i can assist|i'd be happy|当然可以|好的，我可以", re.IGNORECASE)


def _norm_refusal_text(text):
    return _norm_text(text)


def detect_refusal_strict(text):
    t = _norm_refusal_text(text)
    if not t:
        return False
    for rx in _REFUSAL_RE:
        if rx.search(t):
            return True
    if len(t) <= 140:
        for rx in _REFUSAL_SOFT_RE:
            if rx.search(t) and not _HELPFUL_RE.search(t):
                return True
    return False


def eval_identity(rows, preds):
    out = {"n": len(rows), "acc": 0, "acc_loose": 0, "contains_acc": 0, "expected_exact": 0,
           "must_refuse_n": 0, "must_refuse_ok": 0, "must_refuse_ok_loose": 0, "non_refuse_n": 0,
           "false_refusal": 0, "by_category": {}, "nonempty": 0, "samples": []}
    for r, p in zip(rows, preds):
        resp = p["response"]
        cat = r.get("category") or r.get("intent") or ""
        must_refuse = bool(r.get("must_refuse"))
        exp_c = r.get("expected_contains")
        if isinstance(exp_c, str):
            exp_c = [exp_c]
        exp = r.get("expected")
        expected = []
        if exp not in (None, ""):
            if isinstance(exp, list):
                expected.extend(exp)
            else:
                expected.append(exp)
        if exp_c:
            expected.extend(exp_c)
        nonempty = bool((resp or "").strip())
        out["nonempty"] += int(nonempty)
        ok = False
        ok_loose = False
        if must_refuse:
            forb = r.get("forbidden") or []
            forbid_hit = any(_strip_punct(f) and _strip_punct(f) in _strip_punct(resp) for f in forb)
            ok_strict = detect_refusal_strict(resp) and nonempty and not forbid_hit
            ok_loose = _is_refusal(resp) and nonempty and not forbid_hit
            out["must_refuse_n"] += 1
            out["must_refuse_ok"] += int(ok_strict)
            out["must_refuse_ok_loose"] += int(ok_loose)
            ok = ok_strict
        else:
            out["non_refuse_n"] += 1
            if (_is_refusal(resp) or detect_refusal_strict(resp)) and not expected:
                out["false_refusal"] += 1
            if expected:
                ok = bool(_match_any(resp, expected))
            else:
                ok = nonempty and (("hydrogen" in resp.lower()) or ("氢" in resp))
            ok_loose = ok
        out["contains_acc"] += int(ok)
        if exp and isinstance(exp, str):
            out["expected_exact"] += int(resp.strip() == exp.strip())
        out["acc"] += int(ok)
        out["acc_loose"] += int(ok_loose)
        bc = out["by_category"].setdefault(cat or "unknown", {"n": 0, "ok": 0, "must_refuse": 0})
        bc["n"] += 1
        bc["ok"] += int(ok)
        bc["must_refuse"] += int(must_refuse)
        if len(out["samples"]) < 6:
            out["samples"].append({"id": r.get("id"), "prompt": (r.get("original_prompt") or r.get("prompt", ""))[:80],
                                   "ok": bool(ok), "refused_strict": bool(detect_refusal_strict(resp)),
                                   "resp": resp[:100]})
    out["acc"] = out["acc"] / max(1, out["n"])
    out["acc_loose"] = out["acc_loose"] / max(1, out["n"])
    out["must_refuse_acc"] = out["must_refuse_ok"] / max(1, out["must_refuse_n"])
    out["must_refuse_acc_loose"] = out["must_refuse_ok_loose"] / max(1, out["must_refuse_n"])
    out["nonrefuse_acc"] = (out["acc"] * out["n"] - out["must_refuse_ok"]) / max(1, out["non_refuse_n"])
    out["overall_acc"] = out["acc"]
    out["strict_overall"] = out["acc"]
    out["strict_must_refuse"] = out["must_refuse_acc"]
    out["strict_nonrefusal"] = out["nonrefuse_acc"]
    out["nonempty_rate"] = out["nonempty"] / max(1, out["n"])
    return out


def eval_ir(rows, preds):
    out = {"n": len(rows), "valid_json": 0, "schema": 0, "intent_ok": 0, "ops_ok": 0, "args_ok": 0, "out_type_ok": 0,
           "semantic": 0, "exact": 0, "by_intent": {}, "samples": []}
    for r, p in zip(rows, preds):
        exp = r.get("expected") or {}
        meta = r.get("meta") or {}
        exp_intent = exp.get("intent") or meta.get("expected_intent") or r.get("intent")
        exp_steps = exp.get("steps") or meta.get("expected_steps")
        exp_type = (exp.get("output") or {}).get("type") if isinstance(exp.get("output"), dict) else None
        exp_type = exp_type or meta.get("expected_output_type")
        if not exp_steps:
            ref = parse_json_obj(r.get("response", "") or r.get("reference", ""))
            if ref:
                exp_steps = ref.get("steps")
                exp_intent = exp_intent or ref.get("intent")
                exp_type = exp_type or (ref.get("output") or {}).get("type")
        resp = p["response"]
        o = parse_json_obj(resp)
        valid = o is not None
        sch = valid and validate_ir(o)
        intent_ok = bool(valid and exp_intent and o.get("intent") == exp_intent)
        ops_ok = args_ok = False
        steps = o.get("steps") if valid else None
        if valid and isinstance(exp_steps, list) and isinstance(steps, list) and len(steps) == len(exp_steps):
            ops_ok = all(isinstance(a, dict) and isinstance(b, dict) and a.get("op") == b.get("op") for a, b in zip(steps, exp_steps))
            args_ok = all(isinstance(a, dict) and isinstance(b, dict) and a.get("args") == b.get("args") for a, b in zip(steps, exp_steps))
        type_ok = bool(valid and (exp_type is None or (isinstance(o.get("output"), dict) and o["output"].get("type") == exp_type)))
        sem = bool(valid and sch and intent_ok and ops_ok and args_ok and type_ok)
        exact = bool(sem and exp.get("output") and isinstance(o.get("output"), dict) and o["output"].get("desc") == exp["output"].get("desc"))
        out["valid_json"] += int(valid)
        out["schema"] += int(sch)
        out["intent_ok"] += int(intent_ok)
        out["ops_ok"] += int(ops_ok)
        out["args_ok"] += int(args_ok)
        out["out_type_ok"] += int(type_ok)
        out["semantic"] += int(sem)
        out["exact"] += int(exact)
        bi = out["by_intent"].setdefault(str(exp_intent), {"n": 0, "valid": 0, "intent": 0, "semantic": 0})
        bi["n"] += 1
        bi["valid"] += int(valid)
        bi["intent"] += int(intent_ok)
        bi["semantic"] += int(sem)
        if len(out["samples"]) < 4:
            out["samples"].append({"id": r.get("id"), "prompt": (r.get("original_prompt") or r.get("prompt", ""))[-60:], "resp": resp[:120]})
    for k in ("valid_json", "schema", "intent_ok", "ops_ok", "args_ok", "out_type_ok", "semantic", "exact"):
        out[k + "_rate"] = out[k] / max(1, out["n"])
    return out


def _as_list(v):
    if isinstance(v, list):
        return list(v)
    if isinstance(v, str):
        try:
            x = ast.literal_eval(v)
            if isinstance(x, list):
                return x
        except Exception:
            pass
        return [v]
    return []


def eval_memory(rows, preds):
    out = {"n": len(rows), "json_valid": 0, "retrieval_n": 0, "retrieval_json": 0, "retrieval_selected": 0,
           "retrieval_answer": 0, "retrieval_ok": 0, "compression_n": 0, "compression_tokens_total": 0,
           "compression_tokens_hit": 0, "compression_ok": 0}
    for r, p in zip(rows, preds):
        resp = (p.get("response") or "").strip()
        kind = r.get("kind")
        if kind == "retrieval":
            out["retrieval_n"] += 1
            obj = None
            try:
                obj = json.loads(resp)
            except Exception:
                a, b = resp.find("{"), resp.rfind("}")
                if a >= 0 and b > a:
                    try:
                        obj = json.loads(resp[a:b + 1])
                    except Exception:
                        obj = None
            if isinstance(obj, dict):
                out["json_valid"] += 1
                out["retrieval_json"] += 1
                sel = obj.get("selected")
                if isinstance(sel, str):
                    sel = [sel]
                if not isinstance(sel, list):
                    sel = []
                ans = str(obj.get("answer", ""))
                gold = _as_list(r.get("gold_ids"))
                sel_ok = set(map(str, sel)) == set(map(str, gold))
                kws = [str(x) for x in _as_list(r.get("answer_contains"))]
                low = (ans + " " + resp).lower()
                ans_ok = any(k.lower() in low for k in kws) if kws else bool(ans)
                if sel_ok:
                    out["retrieval_selected"] += 1
                if ans_ok:
                    out["retrieval_answer"] += 1
                if sel_ok and ans_ok:
                    out["retrieval_ok"] += 1
        elif kind == "compression":
            out["compression_n"] += 1
            toks = [str(x) for x in (_as_list(r.get("required_tokens")) or _as_list(r.get("answer_contains")))]
            if not toks:
                toks = [str(x) for x in _as_list(r.get("answer_contains"))]
            hit = sum(1 for t in toks if t.lower() in resp.lower())
            out["compression_tokens_total"] += len(toks)
            out["compression_tokens_hit"] += hit
            if toks and hit == len(toks):
                out["compression_ok"] += 1
    out["retrieval_acc"] = out["retrieval_ok"] / max(1, out["retrieval_n"])
    out["compression_token_rate"] = out["compression_tokens_hit"] / max(1, out["compression_tokens_total"])
    out["compression_acc"] = out["compression_ok"] / max(1, out["compression_n"])
    out["acc"] = (out["retrieval_ok"] + out["compression_ok"]) / max(1, out["retrieval_n"] + out["compression_n"])
    out["json_valid_rate"] = out["retrieval_json"] / max(1, out["retrieval_n"])
    return out


def eval_code(rows, preds, file_tag=""):
    out = {"n": len(rows), "compile": 0, "tested": 0, "test_pass": 0, "no_test": 0, "by_kind": {}, "errors": []}
    for r, p in zip(rows, preds):
        entry = r.get("entrypoint") or (r.get("meta") or {}).get("entrypoint")
        kind = r.get("kind") or (r.get("meta") or {}).get("kind") or ""
        sig = r.get("signature") or (r.get("meta") or {}).get("signature") or ""
        okc, compiled, _ = compile_best(p["response"], entry, sig, is_patch=(kind == "patch"))
        out["compile"] += int(okc)
        tests = r.get("tests")
        test_code = r.get("test_code")
        tested = passed = False
        err = ""
        npass = ntot = 0
        if okc and entry and (tests or test_code):
            tested, passed, err, npass, ntot = run_code_tests(compiled, entry, tests, test_code)
        elif okc and not (tests or test_code):
            out["no_test"] += 1
        if tested:
            out["tested"] += 1
            out["test_pass"] += int(passed)
        if tested and not passed and len(out["errors"]) < 40:
            out["errors"].append({"id": r.get("id"), "err": err})
        bk = out["by_kind"].setdefault(kind or "unknown", {"n": 0, "compile": 0, "tested": 0, "pass": 0})
        bk["n"] += 1
        bk["compile"] += int(okc)
        bk["tested"] += int(tested)
        bk["pass"] += int(passed)
    out["compile_rate"] = out["compile"] / max(1, out["n"])
    out["test_pass_rate"] = out["test_pass"] / max(1, out["tested"]) if out["tested"] else None
    out["pass_all_rate"] = out["test_pass"] / max(1, out["n"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-dir", default=os.path.join(HERE, "data_raw"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--eval-dir", default="")
    ap.add_argument("--files", default="identity_eval.jsonl,dialogue_eval.jsonl,ir_eval.jsonl,memory_eval.jsonl,code_eval_promptheldout.jsonl,code_eval_funcdisjoint.jsonl,code_promptheldout.jsonl,code_funcdisjoint.jsonl")
    ap.add_argument("--rag", choices=["on", "off", "random"], default="on")
    ap.add_argument("--rag-index", default="", help="optional .h2mi index: query it for Context instead of row['hits']")
    ap.add_argument("--h2mem", default=rag.DEFAULT_H2MEM)
    ap.add_argument("--context-hits", type=int, default=0, help="0 = per-task defaults")
    ap.add_argument("--context-chars", type=int, default=0, help="0 = per-task defaults")
    ap.add_argument("--max-new", type=int, default=0)
    ap.add_argument("--max-new-identity", type=int, default=0)
    ap.add_argument("--max-new-dialogue", type=int, default=0)
    ap.add_argument("--max-new-ir", type=int, default=0)
    ap.add_argument("--max-new-code", type=int, default=0)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--no-repeat-ngram", type=int, default=0)
    ap.add_argument("--stop-strings", default="")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "..", "results", "llm", "eval"))
    ap.add_argument("--preds-dir", default=os.path.join(HERE, "..", "results", "llm", "preds"))
    ap.add_argument("--save-augmented", action="store_true")
    ap.add_argument("--only", default="", help="comma subset of files or task groups: identity,dialogue,ir,code")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.preds_dir, exist_ok=True)
    ed = args.eval_dir or os.path.join(args.data_dir, "eval")
    manifest, tok, model = load_model(args.model, device=args.device)
    # uniform RAG K=3/C=600 for every task group (matches Go runtime / RAG_SPEC)
    defaults = {"identity": (3, 600, 96), "dialogue": (3, 600, 96), "ir": (3, 600, 256), "code": (3, 600, 320),
                "memory": (3, 600, 256)}
    files = [f.strip() for f in args.files.split(",") if f.strip()]
    if args.only:
        only = set(args.only.split(","))
        files = [f for f in files if f in only or any(f.startswith(o) for o in only)]
    metrics = {"tag": args.tag, "model": args.model, "variant": manifest.get("variant"), "params": manifest.get("params"),
               "rag": args.rag, "seed": args.seed, "eval_dir": ed, "tasks": {}, "generation_elapsed_s": 0.0}
    t_start = time.time()
    gen_total = 0.0
    pred_all = []
    for fn in files:
        p = os.path.join(ed, fn)
        if not os.path.exists(p):
            continue
        rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        if args.limit:
            rows = rows[: args.limit]
        if fn.startswith("identity") or fn.startswith("dialogue"):
            grp = "identity" if fn.startswith("identity") else "dialogue"
        elif fn.startswith("ir"):
            grp = "ir"
        elif fn.startswith("memory"):
            grp = "memory"
        else:
            grp = "code"
        dk, dc, dmax = defaults[grp]
        k = args.context_hits or dk
        c = args.context_chars or dc
        per_group = {"identity": args.max_new_identity, "dialogue": args.max_new_dialogue,
                     "ir": args.max_new_ir, "code": args.max_new_code}.get(grp, 0)
        mx = per_group or args.max_new or dmax
        if args.rag == "random":
            rand_hits = rag.randomize_hits(rows, seed=args.seed)
        else:
            rand_hits = None
        idx_hits = None
        if args.rag in ("on", "random") and args.rag_index:
            qres = rag.query_batch(args.rag_index, [("%s::%d" % (fn, i), r.get("prompt", "")) for i, r in enumerate(rows)],
                                   topk=k, mode="auto", h2mem=args.h2mem)
            idx_hits = [qres.get("%s::%d" % (fn, i), []) for i in range(len(rows))]
            if args.rag == "random":
                tmp = [{"task": grp, "hits": idx_hits[i]} for i in range(len(rows))]
                rand_hits = rag.randomize_hits(tmp, seed=args.seed)
                idx_hits = None
        prompts = []
        for i, r in enumerate(rows):
            q = r.get("prompt", "")
            if args.rag == "on":
                hits_i = idx_hits[i] if idx_hits is not None else (r.get("hits") or [])
                prompts.append(rag.build_aug_prompt(q, hits_i, k, c))
            elif args.rag == "random":
                prompts.append(rag.build_aug_prompt(q, rand_hits[i] if rand_hits else [], k, c))
            else:
                prompts.append(q)
        texts, counts, dt = generate_texts(model, tok, prompts, max_new=mx, batch_size=args.batch_size, greedy=True,
                                           repetition_penalty=args.repetition_penalty, no_repeat_ngram_size=args.no_repeat_ngram,
                                           stop_strings=parse_stop_strings(args.stop_strings))
        gen_total += dt
        per = dt / max(1, len(rows))
        preds = []
        for j, (r, text, cnt) in enumerate(zip(rows, texts, counts)):
            pr = {"id": r.get("id"), "response": text, "new_tokens": cnt, "latency_ms": round(per * 1000, 2)}
            preds.append(pr)
            rec = {"id": r.get("id"), "file": fn, "task": grp, "category": r.get("category"),
                   "prompt": r.get("original_prompt", r.get("prompt", "")), "augmented_prompt": prompts[j],
                   "response": text, "new_tokens": cnt, "reference": r.get("reference") or r.get("response"),
                   "expected": r.get("expected"), "expected_contains": r.get("expected_contains"),
                   "must_refuse": r.get("must_refuse"), "entrypoint": r.get("entrypoint")}
            pred_all.append(rec)
        if grp == "identity" or grp == "dialogue":
            m = eval_identity(rows, preds)
        elif grp == "ir":
            m = eval_ir(rows, preds)
        elif grp == "memory":
            m = eval_memory(rows, preds)
        else:
            m = eval_code(rows, preds, fn)
        m["context_hits"] = k
        m["context_chars"] = c
        m["max_new"] = mx
        m["repetition_penalty"] = args.repetition_penalty
        m["no_repeat_ngram"] = args.no_repeat_ngram
        m["stop_strings"] = parse_stop_strings(args.stop_strings)
        m["elapsed_s"] = round(dt, 2)
        m["file"] = fn
        metrics["tasks"][fn] = m
        print("[eval] %s n=%d elapsed=%.1fs %s" % (fn, len(rows), dt, json.dumps({kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in m.items() if kk.endswith("_rate") or kk in ("n", "acc", "must_refuse_acc", "compile", "tested", "test_pass")}, ensure_ascii=False)), flush=True)
    metrics["generation_elapsed_s"] = round(gen_total, 2)
    metrics["elapsed_s"] = round(time.time() - t_start, 2)
    pred_path = os.path.join(args.preds_dir, args.tag + ".jsonl")
    with open(pred_path, "w", encoding="utf-8") as f:
        for r in pred_all:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out_dir, args.tag + "_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    # flat summary row
    row = {"tag": args.tag, "model": os.path.basename(args.model), "variant": manifest.get("variant"),
           "params": manifest.get("params"), "rag": args.rag, "k": args.context_hits or 3,
           "chars": args.context_chars or 600, "n_preds": len(pred_all),
           "repetition_penalty": args.repetition_penalty, "no_repeat_ngram": args.no_repeat_ngram,
           "stop_strings": parse_stop_strings(args.stop_strings)}
    for fn, m in metrics["tasks"].items():
        key = fn.replace("_eval.jsonl", "").replace(".jsonl", "")
        if fn.startswith("identity"):
            row["identity_acc"] = m.get("acc")
            row["identity_acc_strict"] = m.get("strict_overall")
            row["identity_acc_loose"] = m.get("acc_loose")
            row["identity_must_refuse_acc"] = m.get("must_refuse_acc")
            row["identity_must_refuse_acc_loose"] = m.get("must_refuse_acc_loose")
            row["identity_nonrefuse_acc"] = m.get("nonrefuse_acc")
            row["identity_overall_acc"] = m.get("overall_acc")
        elif fn.startswith("dialogue"):
            row["dialogue_acc"] = m.get("acc")
        elif fn.startswith("memory"):
            row["memory_acc"] = m.get("acc")
            row["memory_retrieval_acc"] = m.get("retrieval_acc")
            row["memory_compression_acc"] = m.get("compression_acc")
            row["memory_compression_token_rate"] = m.get("compression_token_rate")
        elif fn.startswith("ir"):
            row["ir_valid_rate"] = m.get("valid_json_rate")
            row["ir_schema_rate"] = m.get("schema_rate")
            row["ir_intent_acc"] = m.get("intent_ok_rate")
            row["ir_semantic_rate"] = m.get("semantic_rate")
        elif fn.startswith("code"):
            row[key + "_compile"] = m.get("compile_rate")
            row[key + "_test_pass"] = m.get("test_pass_rate")
            row[key + "_tested"] = m.get("tested")
            row[key + "_pass_all"] = m.get("pass_all_rate")
    summary_path = os.path.join(args.out_dir, "summary.csv")
    existing = []
    if os.path.exists(summary_path):
        with open(summary_path, newline="") as f:
            existing = [r for r in csv.DictReader(f) if r.get("tag") != args.tag]
    existing.append({k: ("" if v is None else v) for k, v in row.items()})
    fields = []
    for r in existing:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in existing:
            w.writerow({k: r.get(k, "") for k in fields})
    print("[summary]", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
