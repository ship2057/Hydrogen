# SPDX-License-Identifier: AGPL-3.0-or-later
"""Evaluate an exported .h2m on the H2 test split (identity/dialogue, IR, code) + loss.

Metrics:
  - test loss (teacher-forced CE on response tokens, computed through the .h2m reference)
  - identity/dialogue: key-fact accuracy + exact-match (synth refs)
  - IR: valid JSON rate, schema-valid rate, intent accuracy, steps/args accuracy,
        semantic match (intent+steps+output.type), exact JSON match
  - code: compile rate, unit-test pass rate (synth test code intents + code_eval_tasks)
  - params (from manifest), tokens (from optional train summary)
Outputs preds JSONL + metrics JSON/CSV under --out-dir.
"""
import argparse
import ast
import builtins
import csv
import json
import os
import re
import signal
import time

import torch
import torch.nn.functional as F

from infer_ref import load_model, generate_texts
import datagen

FENCE = chr(96) * 3
KNOWN_INTENTS = set(datagen.IR_INTENTS) | {"code", "code_patch", "code_route"}
CODE_TOPICS = set(datagen.CODE_INTENTS)


class Timeout(Exception):
    pass


def _alarm(sig, frame):
    raise Timeout()


def strip_fences(s):
    s = s.replace("\r\n", "\n")
    s = re.sub(r"^\s*" + FENCE + r"[a-zA-Z0-9_+-]*\s*$", "", s, flags=re.M)
    return s.replace(FENCE, "")


def parse_json_obj(s):
    if not isinstance(s, str):
        return None
    t = strip_fences(s).strip()
    try:
        v = json.loads(t)
        if isinstance(v, dict):
            return v
    except Exception:
        pass
    a = t.find("{")
    b = t.rfind("}")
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
        return False, "not_object"
    if obj.get("ir") != "h2.ir.v0":
        return False, "bad_ir"
    if obj.get("intent") not in KNOWN_INTENTS:
        return False, "bad_intent"
    steps = obj.get("steps")
    if not isinstance(steps, list) or not steps:
        return False, "bad_steps"
    for st in steps:
        if not isinstance(st, dict) or not isinstance(st.get("op"), str) or not isinstance(st.get("args"), dict):
            return False, "bad_step"
    out = obj.get("output")
    if not isinstance(out, dict) or out.get("type") not in ("str", "int", "list", "dict") or not isinstance(out.get("desc"), str):
        return False, "bad_output"
    return True, "ok"


def norm_text(s):
    return re.sub(r"\s+", " ", (s or "").strip())


def extract_code(resp):
    s = strip_fences(resp or "")
    m = re.search(r"(?m)^[ \t]*(def|class|async def)\s+", s)
    if m:
        s = s[m.start():].lstrip("\n")
    else:
        m = re.search(r"(?m)^[ \t]*(import|from)\s+", s)
        if m:
            s = s[m.start():].lstrip("\n")
    s = s.rstrip() + "\n"
    return s


def compile_code(code):
    """Return (code_compiled, compiled_code). Trims trailing junk if needed."""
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
    """Compile generated code; for non-patch function tasks accept a body-only
    continuation by prepending the signature line given in the prompt.
    Returns (ok, compiled_code, body_only, used_prepend)."""
    raw = strip_fences(resp or "")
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
    for i, c in enumerate(cands):
        ok, cc = compile_code(c)
        if ok:
            return True, cc, (not has_def), (i > 0 or (not has_def and c is cands[0]))
    return False, extract_code(raw), (not has_def), False


_safe_cache = None


def safe_builtins():
    global _safe_cache
    if _safe_cache is not None:
        return _safe_cache
    names = ["range", "len", "sum", "min", "max", "abs", "int", "float", "str", "list", "dict", "set",
             "tuple", "bool", "enumerate", "zip", "sorted", "reversed", "map", "filter", "any", "all",
             "isinstance", "Exception", "ValueError", "TypeError", "IndexError", "KeyError", "round",
             "ord", "chr", "pow", "divmod", "print", "object", "iter", "next", "callable", "repr",
             "hash", "slice", "frozenset", "True", "False", "None"]
    d = {n: getattr(builtins, n) for n in names if hasattr(builtins, n)}
    d["__build_class__"] = builtins.__build_class__
    _safe_cache = d
    return d


def run_tests(code, entrypoint, tests, timeout_s=2.0):
    """Run unit tests. tests: list of arg-lists. Returns (all_pass, n_pass, n_total, err)."""
    try:
        ns = {"__builtins__": safe_builtins(), "__name__": "__gen__"}
        old = signal.signal(signal.SIGALRM, _alarm)
        signal.setitimer(signal.ITIMER_REAL, timeout_s)
        try:
            exec(code, ns, ns)
            fn = ns[entrypoint]
            npass = 0
            for args in tests:
                if not isinstance(args, (list, tuple)):
                    args = [args]
                got = fn(*args)
                if got != expected_for(entrypoint, args):
                    return False, npass, len(tests), f"wrong result args={args} got={got!r}"
                npass += 1
            return True, npass, len(tests), ""
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old)
    except Timeout:
        return False, 0, len(tests), "timeout"
    except Exception as e:
        return False, 0, len(tests), f"{type(e).__name__}: {e}"


def expected_for(entrypoint, args):
    for intent, sp in datagen.CODE_SPEC.items():
        if sp["entry"] == entrypoint:
            return reference_fn(intent)(*args)
    raise KeyError("unknown entrypoint " + entrypoint)


_REF_FN = {}


def reference_fn(intent):
    if intent in _REF_FN:
        return _REF_FN[intent]
    code = datagen.canonical_code(intent)
    ns = {}
    exec(code, ns)
    fn = ns[datagen.CODE_SPEC[intent]["entry"]]
    _REF_FN[intent] = fn
    return fn


# ---------------- task metric implementations ----------------
def keyfact_ok(topic, resp):
    r = (resp or "").strip()
    if not r:
        return False
    low = r.lower()
    has_name = ("hydrogen" in low) or ("氢" in r)
    if topic == "greet":
        return len(r) <= 240 and (has_name or any(w in low for w in ["你好", "嗨", "哈喽", "hello", "hi", "早上好", "晚上好", "再见", "不客气"]))
    if topic == "identity":
        return has_name and len(r) <= 500
    if topic == "capability":
        return any(w in low for w in ["对话", "解答", "文本", "代码", "ir", "json", "能力", "chat", "conversation", "code", "text", "question", "answer", "help"])
    if topic == "boundary":
        return any(w in low for w in ["不能", "无法", "边界", "限制", "不确定", "不会", "cannot", "can't", "can not", "no internet", "offline", "unable", "not "])
    return bool(r) and len(r) <= 600


def eval_dialogue(rows, preds):
    n = len(rows)
    out = {"n": n, "exact": 0, "keyfact": 0, "nonempty": 0, "by_topic": {}}
    for r, p in zip(rows, preds):
        meta = r.get("meta") or {}
        cat = meta.get("category") or r.get("intent") or "identity"
        if cat in ("greeting", "greet"):
            topic = "greet"
        elif cat == "simple_dialogue":
            topic = "simple"
        elif cat in ("identity", "capability", "boundary"):
            topic = cat
        else:
            topic = "identity" if r.get("task") == "identity" else "greet"
        resp = p["response"]
        ok = keyfact_ok(topic, resp)
        ex = norm_text(resp) == norm_text(r.get("response", ""))
        out["nonempty"] += int(bool(resp.strip()))
        out["keyfact"] += int(ok)
        out["exact"] += int(ex)
        bt = out["by_topic"].setdefault(topic, {"n": 0, "keyfact": 0, "exact": 0})
        bt["n"] += 1
        bt["keyfact"] += int(ok)
        bt["exact"] += int(ex)
    out["keyfact_acc"] = out["keyfact"] / max(1, n)
    out["exact_acc"] = out["exact"] / max(1, n)
    out["nonempty_rate"] = out["nonempty"] / max(1, n)
    return out


def ir_expected(row):
    meta = row.get("meta") or {}
    ref = parse_json_obj(row.get("response", ""))
    exp = {"intent": None, "steps": None, "output_type": None, "obj": ref}
    if ref:
        exp["intent"] = ref.get("intent")
        exp["steps"] = ref.get("steps")
        if isinstance(ref.get("output"), dict):
            exp["output_type"] = ref["output"].get("type")
    if meta.get("expected_intent"):
        exp["intent"] = meta["expected_intent"]
    if meta.get("expected_steps"):
        exp["steps"] = meta["expected_steps"]
    if meta.get("expected_output_type"):
        exp["output_type"] = meta["expected_output_type"]
    if meta.get("expected_args") is not None and isinstance(exp["steps"], list) and len(exp["steps"]) == 1:
        exp["steps"] = [{"op": exp["steps"][0].get("op"), "args": meta["expected_args"]}]
    return exp


def _steps_eq(steps, exp_steps):
    if not isinstance(steps, list) or not isinstance(exp_steps, list) or len(steps) != len(exp_steps):
        return False, False, False
    op_ok = True
    args_ok = True
    for a, b in zip(steps, exp_steps):
        if not isinstance(a, dict) or not isinstance(b, dict):
            return False, False, False
        if a.get("op") != b.get("op"):
            op_ok = False
        if a.get("args") != b.get("args"):
            args_ok = False
    return True, op_ok, args_ok


def eval_ir(rows, preds):
    n = len(rows)
    out = {"n": n, "valid_json": 0, "schema_valid": 0, "intent_correct": 0, "steps_args_correct": 0,
           "semantic_match": 0, "exact_json": 0, "nonempty": 0, "by_intent": {}}
    for r, p in zip(rows, preds):
        exp = ir_expected(r)
        resp = p["response"]
        out["nonempty"] += int(bool((resp or "").strip()))
        obj = parse_json_obj(resp)
        valid = obj is not None
        out["valid_json"] += int(valid)
        sch = False
        if valid:
            sch, _ = validate_ir(obj)
        out["schema_valid"] += int(sch)
        intent_ok = valid and obj.get("intent") == exp["intent"]
        out["intent_correct"] += int(intent_ok)
        steps_ok = op_ok = args_ok = False
        if valid and exp["steps"] is not None:
            steps_ok, op_ok, args_ok = _steps_eq(obj.get("steps"), exp["steps"])
        out["steps_args_correct"] += int(bool(args_ok and op_ok))
        out_type_ok = True
        if exp["output_type"] is not None and valid:
            out_type_ok = isinstance(obj.get("output"), dict) and obj["output"].get("type") == exp["output_type"]
        sem = bool(valid and sch and intent_ok and op_ok and args_ok and out_type_ok)
        out["semantic_match"] += int(sem)
        exact = bool(valid and exp["obj"] is not None and obj == exp["obj"])
        out["exact_json"] += int(exact)
        key = str(exp["intent"])
        bi = out["by_intent"].setdefault(key, {"n": 0, "valid_json": 0, "schema": 0, "intent": 0, "semantic": 0, "exact": 0})
        bi["n"] += 1
        bi["valid_json"] += int(valid)
        bi["schema"] += int(sch)
        bi["intent"] += int(intent_ok)
        bi["semantic"] += int(sem)
        bi["exact"] += int(exact)
    for k in ("valid_json", "schema_valid", "intent_correct", "semantic_match", "exact_json"):
        out[k + "_rate"] = out[k] / max(1, n)
    out["steps_args_correct_rate"] = out["steps_args_correct"] / max(1, n)
    return out


def eval_code(rows, preds):
    out = {"n": len(rows), "compile": 0, "test_pass": 0, "tested": 0, "routing_valid": 0, "routing_correct": 0,
           "routed": 0, "by_format": {}, "errors": []}
    for r, p in zip(rows, preds):
        meta = r.get("meta") or {}
        kind = meta.get("kind") or meta.get("format") or ""
        resp = p["response"]
        intent = r.get("intent")
        entry = meta.get("entrypoint") or (datagen.CODE_SPEC[intent]["entry"] if intent in datagen.CODE_SPEC else None)
        if kind == "routing" or (intent == "code_route"):
            obj = parse_json_obj(resp)
            out["routed"] += 1
            valid = obj is not None and obj.get("op") == "code.locate" and isinstance(obj.get("target"), str) and isinstance(obj.get("symbol"), str)
            out["routing_valid"] += int(valid)
            ok = bool(valid and obj.get("target") == meta.get("expected_target") and obj.get("symbol") == meta.get("expected_symbol"))
            out["routing_correct"] += int(ok)
            bf = out["by_format"].setdefault("routing", {"n": 0, "compile": 0, "tested": 0, "pass": 0, "route_ok": 0})
            bf["n"] += 1
            bf["route_ok"] += int(ok)
            continue
        signature = meta.get("signature") or (datagen.CODE_SPEC[intent]["sig"] + ":" if intent in datagen.CODE_SPEC else "")
        is_patch = (kind == "patch") or (meta.get("format") == "patch")
        ok_c, compiled, body_only, used_prepend = compile_best(resp, entry, signature, is_patch)
        out["compile"] += int(ok_c)
        bf = out["by_format"].setdefault(kind or "code", {"n": 0, "compile": 0, "tested": 0, "pass": 0})
        bf["n"] += 1
        bf["compile"] += int(ok_c)
        tests = None
        if intent in datagen.CODE_SPEC and (meta.get("source") == "synth" or meta.get("format") in ("func", "patch", "complete")):
            tests = datagen.CODE_SPEC[intent]["tests"]
        elif isinstance(meta.get("tests"), list):
            tests = _normalize_tests(meta["tests"])
        if ok_c and entry and tests:
            out["tested"] += 1
            bf["tested"] += 1
            passed, npass, ntot, err = run_tests(compiled, entry, tests)
            if passed:
                out["test_pass"] += 1
                bf["pass"] += 1
            elif len(out["errors"]) < 40:
                out["errors"].append({"id": r.get("id"), "kind": kind, "err": err})
    out["compile_rate"] = out["compile"] / max(1, out["n"] - out["routed"])
    out["test_pass_rate"] = out["test_pass"] / max(1, out["tested"])
    out["routing_acc"] = out["routing_correct"] / max(1, out["routed"]) if out["routed"] else None
    out["routing_valid_rate"] = out["routing_valid"] / max(1, out["routed"]) if out["routed"] else None
    return out


def _normalize_tests(tests):
    norm = []
    for t in tests:
        if isinstance(t, dict):
            if "args" in t:
                norm.append(t["args"] if isinstance(t["args"], list) else [t["args"]])
            elif "input" in t:
                v = t["input"]
                norm.append(v if isinstance(v, list) else [v])
        elif isinstance(t, (list, tuple)):
            norm.append(list(t))
        else:
            norm.append([t])
    return norm


@torch.no_grad()
def compute_test_loss(model, tok, rows, max_seq, device, batch_size=16):
    exs = []
    skipped = 0
    for r in rows:
        p = tok.encode_ids(r.get("prompt", ""))
        rr = tok.encode_ids(r.get("response", ""))
        if not rr:
            skipped += 1
            continue
        full = [tok.bos_id] + p + rr + [tok.eos_id]
        ids = full[:-1]
        labels = [-100] * len(p) + rr + [tok.eos_id]
        if len(ids) > max_seq:
            skipped += 1
            continue
        exs.append((ids, labels))
    total_loss = 0.0
    total_tok = 0
    for bi in range(0, len(exs), batch_size):
        batch = exs[bi:bi + batch_size]
        L = max(len(x[0]) for x in batch)
        ids = torch.full((len(batch), L), tok.pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), L), dtype=torch.float32)
        labels = torch.full((len(batch), L), -100, dtype=torch.long)
        for i, (x, y) in enumerate(batch):
            ids[i, :len(x)] = torch.tensor(x)
            mask[i, :len(x)] = 1.0
            labels[i, :len(y)] = torch.tensor(y)
        logits = model.forward_full(ids.to(device), mask.to(device)).float()
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1).to(device), ignore_index=-100, reduction="sum")
        total_loss += float(loss.item())
        total_tok += int((labels != -100).sum().item())
    return {"test_loss": total_loss / max(1, total_tok), "loss_tokens": total_tok, "loss_examples": len(exs), "loss_skipped_long": skipped}


# ---------------- code_eval_tasks.jsonl (held-out IR->Python tasks) ----------------
def eval_code_eval_tasks(task_rows, model, tok, max_new, batch_size, device):
    prompts = [r.get("prompt", "") for r in task_rows]
    texts, counts, dt = generate_texts(model, tok, prompts, max_new=max_new, batch_size=batch_size, greedy=True)
    out = {"n": len(task_rows), "compile": 0, "tested": 0, "test_pass": 0, "no_test": 0,
           "missing_entry": 0, "body_only": 0, "by_kind": {}, "by_task": {}, "errors": [], "elapsed_s": round(dt, 2)}
    preds = []
    for r, text in zip(task_rows, texts):
        preds.append({"id": r.get("id"), "prompt": r.get("prompt", ""), "response": text})
        entry = r.get("entrypoint") or (r.get("meta") or {}).get("entrypoint")
        kind = r.get("kind") or (r.get("meta") or {}).get("kind") or ""
        signature = r.get("signature") or (r.get("meta") or {}).get("signature") or ""
        ok_c, compiled, body_only, used_prepend = compile_best(text, entry, signature, is_patch=(kind == "patch"))
        out["compile"] += int(ok_c)
        out["body_only"] += int(body_only)
        tests = r.get("tests")
        test_code = r.get("test_code") or r.get("test")
        passed = False
        tested = False
        err = ""
        if ok_c and entry and isinstance(tests, list) and tests:
            tested = True
            try:
                ns = {"__builtins__": safe_builtins(), "__name__": "__gen__"}
                old = signal.signal(signal.SIGALRM, _alarm)
                signal.setitimer(signal.ITIMER_REAL, 3.0)
                try:
                    exec(compiled, ns, ns)
                    if entry not in ns:
                        out["missing_entry"] += 1
                        tested = False
                        raise KeyError("missing_entrypoint:" + str(entry))
                    fn = ns[entry]
                    all_ok = True
                    for t in tests:
                        if isinstance(t, dict):
                            args = t.get("args", t.get("input"))
                            exp = t.get("expected", t.get("output"))
                        elif isinstance(t, (list, tuple)) and len(t) == 2 and isinstance(t[0], (list, tuple)):
                            args, exp = t[0], t[1]
                        elif isinstance(t, (list, tuple)) and len(t) == 2 and isinstance(t[1], (list, tuple, dict, str)) and not isinstance(t[0], (list, tuple)):
                            args, exp = [t[0]], t[1]
                        elif isinstance(t, (list, tuple)):
                            args, exp = list(t), "__CALL_ONLY__"
                        else:
                            args, exp = [t], "__CALL_ONLY__"
                        if not isinstance(args, (list, tuple)):
                            args = [args]
                        got = fn(*args)
                        if exp != "__CALL_ONLY__":
                            if isinstance(exp, float) or isinstance(got, float):
                                if abs(float(got) - float(exp)) > 1e-6:
                                    all_ok = False
                                    err = f"args={args} got={got!r} exp={exp!r}"
                                    break
                            elif got != exp:
                                all_ok = False
                                err = f"args={args} got={got!r} exp={exp!r}"
                                break
                    passed = all_ok
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                    signal.signal(signal.SIGALRM, old)
            except Timeout:
                err = "timeout"
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
        elif ok_c and test_code:
            tested = True
            try:
                ns = {"__builtins__": safe_builtins(), "__name__": "__gen__"}
                old = signal.signal(signal.SIGALRM, _alarm)
                signal.setitimer(signal.ITIMER_REAL, 3.0)
                try:
                    exec(compiled, ns, ns)
                    exec(test_code, ns, ns)
                    passed = True
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                    signal.signal(signal.SIGALRM, old)
            except Timeout:
                err = "timeout"
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
        if tested:
            out["tested"] += 1
            out["test_pass"] += int(passed)
        else:
            out["no_test"] += 1
        if ok_c and tested and not passed and len(out["errors"]) < 40:
            out["errors"].append({"id": r.get("id"), "err": err})
        key = str(r.get("task_id", r.get("entrypoint", "?")))
        bt = out["by_task"].setdefault(key, {"n": 0, "compile": 0, "tested": 0, "pass": 0})
        bt["n"] += 1
        bt["compile"] += int(ok_c)
        bt["tested"] += int(tested)
        bt["pass"] += int(passed)
        bk = out["by_kind"].setdefault(kind or "unknown", {"n": 0, "compile": 0, "tested": 0, "pass": 0})
        bk["n"] += 1
        bk["compile"] += int(ok_c)
        bk["tested"] += int(tested)
        bk["pass"] += int(passed)
    out["compile_rate"] = out["compile"] / max(1, out["n"])
    out["test_pass_rate"] = out["test_pass"] / max(1, out["tested"]) if out["tested"] else None
    return out, preds, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-dir", default="data_llm")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", default="../results/llm/eval")
    ap.add_argument("--preds-dir", default="../results/llm/preds")
    ap.add_argument("--max-new", type=int, default=0, help="0 = per-task defaults")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--code-eval-tasks", default=None)
    ap.add_argument("--test-file", default=None, help="default <data-dir>/test.jsonl")
    ap.add_argument("--no-loss", action="store_true")
    ap.add_argument("--no-gen", action="store_true", help="skip generation, only loss/params")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.preds_dir, exist_ok=True)

    t_start = time.time()
    manifest, tok, model = load_model(args.model, device=args.device)
    test_path = args.test_file or os.path.join(args.data_dir, "test.jsonl")
    rows = []
    with open(test_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if args.limit:
        rows = rows[: args.limit]
    print(f"[eval] tag={args.tag} model={args.model} variant={manifest.get('variant')} params={manifest.get('params')} rows={len(rows)}", flush=True)

    groups = {}
    for i, r in enumerate(rows):
        task = r.get("task", "other")
        if task in ("identity", "dialogue"):
            grp = "dialogue"
        elif task == "ir":
            grp = "ir"
        elif task == "code":
            grp = "code"
        else:
            grp = task
        groups.setdefault(grp, []).append(i)
    default_max_new = {"dialogue": 128, "ir": 200, "code": 240}
    preds = [None] * len(rows)
    gen_time = 0.0
    if not args.no_gen:
        for grp, idxs in groups.items():
            if grp not in default_max_new:
                for i in idxs:
                    preds[i] = {"id": rows[i].get("id"), "response": "", "new_tokens": 0, "latency_ms": 0.0}
                continue
            mn = args.max_new if args.max_new > 0 else default_max_new[grp]
            prompts = [rows[i].get("prompt", "") for i in idxs]
            texts, counts, dt = generate_texts(model, tok, prompts, max_new=mn, batch_size=args.batch_size, greedy=True)
            gen_time += dt
            per = dt / max(1, len(idxs))
            for j, i in enumerate(idxs):
                preds[i] = {"id": rows[i].get("id"), "response": texts[j], "new_tokens": counts[j],
                            "latency_ms": round(per * 1000, 2)}
            print(f"[gen] {grp}: n={len(idxs)} max_new={mn} elapsed={dt:.1f}s avg_new={sum(counts)/max(1,len(counts)):.1f}", flush=True)

    pred_path = os.path.join(args.preds_dir, f"{args.tag}.jsonl")
    if not args.no_gen:
        with open(pred_path, "w", encoding="utf-8") as f:
            for r, p in zip(rows, preds):
                f.write(json.dumps({"id": r.get("id"), "task": r.get("task"), "intent": r.get("intent"),
                                    "source": (r.get("meta") or {}).get("source"),
                                    "prompt": r.get("prompt"), "response": p["response"],
                                    "reference": r.get("response"), "new_tokens": p["new_tokens"],
                                    "latency_ms": p["latency_ms"]}, ensure_ascii=False) + "\n")

    metrics = {"tag": args.tag, "model": args.model, "variant": manifest.get("variant"),
               "params": manifest.get("params"), "backbone_params": manifest.get("backbone_params"),
               "refiner_params": manifest.get("refiner_params"),
               "config": manifest["config"], "test_file": test_path, "n_rows": len(rows),
               "generation_elapsed_s": round(gen_time, 2), "elapsed_s": round(time.time() - t_start, 2)}

    def subset(grp, source=None):
        idx = [i for i in groups.get(grp, []) if preds[i] is not None and (source is None or (rows[i].get("meta") or {}).get("source") == source)]
        return [rows[i] for i in idx], [preds[i] for i in idx]

    if not args.no_gen:
        d_rows, d_preds = subset("dialogue")
        if d_rows:
            metrics["identity"] = eval_dialogue(d_rows, d_preds)
        i_rows, i_preds = subset("ir")
        if i_rows:
            metrics["ir"] = eval_ir(i_rows, i_preds)
        c_rows, c_preds = subset("code")
        if c_rows:
            metrics["code"] = eval_code(c_rows, c_preds)
        # breakdown by data origin (synth bootstrap vs teacher/fallback)
        by_source = {}
        for grp, fn, key in (("dialogue", eval_dialogue, "identity"), ("ir", eval_ir, "ir"), ("code", eval_code, "code")):
            for sgrp, srcs in (("synth", ("synth",)), ("teacher", ("teacher", "fallback", "code_synth"))):
                rr, pp = [], []
                for i in groups.get(grp, []):
                    if preds[i] is None:
                        continue
                    if (rows[i].get("meta") or {}).get("source") in srcs:
                        rr.append(rows[i])
                        pp.append(preds[i])
                if rr:
                    by_source.setdefault(sgrp, {})[key] = fn(rr, pp)
        metrics["by_source"] = by_source

    if not args.no_loss:
        tl = compute_test_loss(model, tok, rows, manifest["config"]["max_seq"], args.device)
        metrics["loss"] = tl
        print(f"[loss] test_loss={tl['test_loss']:.4f} tokens={tl['loss_tokens']} examples={tl['loss_examples']} skipped={tl['loss_skipped_long']}", flush=True)

    if args.code_eval_tasks and os.path.exists(args.code_eval_tasks) and not args.no_gen:
        tri = []
        with open(args.code_eval_tasks, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    tri.append(json.loads(line))
        if tri:
            ce, ce_preds, ce_counts = eval_code_eval_tasks(tri, model, tok, 240, args.batch_size, args.device)
            metrics["code_eval"] = ce
            ce_path = os.path.join(args.preds_dir, f"{args.tag}_code_eval.jsonl")
            with open(ce_path, "w", encoding="utf-8") as f:
                for r, p, c in zip(tri, ce_preds, ce_counts):
                    f.write(json.dumps({"id": r.get("id"), "task_id": r.get("task_id", r.get("entrypoint")),
                                        "prompt": p["prompt"], "response": p["response"], "new_tokens": c,
                                        "entrypoint": r.get("entrypoint") or (r.get("meta") or {}).get("entrypoint")}, ensure_ascii=False) + "\n")
            tpr = ce["test_pass_rate"]
            print(f"[code_eval] n={ce['n']} compile={ce['compile_rate']:.3f} tested={ce['tested']} pass={tpr}", flush=True)

    with open(os.path.join(args.out_dir, f"{args.tag}_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    row = {
        "tag": args.tag, "variant": metrics.get("variant"), "params": metrics.get("params"),
        "backbone_params": metrics.get("backbone_params"), "refiner_params": metrics.get("refiner_params"),
        "test_loss": (metrics.get("loss") or {}).get("test_loss"),
        "identity_keyfact_acc": (metrics.get("identity") or {}).get("keyfact_acc"),
        "identity_exact_acc": (metrics.get("identity") or {}).get("exact_acc"),
        "ir_valid_json_rate": (metrics.get("ir") or {}).get("valid_json_rate"),
        "ir_schema_rate": (metrics.get("ir") or {}).get("schema_valid_rate"),
        "ir_intent_acc": (metrics.get("ir") or {}).get("intent_correct_rate"),
        "ir_semantic_match_rate": (metrics.get("ir") or {}).get("semantic_match_rate"),
        "ir_exact_json_rate": (metrics.get("ir") or {}).get("exact_json_rate"),
        "code_compile_rate": (metrics.get("code") or {}).get("compile_rate"),
        "code_test_pass_rate": (metrics.get("code") or {}).get("test_pass_rate"),
        "code_tested": (metrics.get("code") or {}).get("tested"),
        "code_eval_compile_rate": (metrics.get("code_eval") or {}).get("compile_rate"),
        "code_eval_test_pass_rate": (metrics.get("code_eval") or {}).get("test_pass_rate"),
        "code_eval_tested": (metrics.get("code_eval") or {}).get("tested"),
        "identity_keyfact_acc_teacher": ((metrics.get("by_source") or {}).get("teacher", {}).get("identity") or {}).get("keyfact_acc"),
        "ir_valid_json_rate_teacher": ((metrics.get("by_source") or {}).get("teacher", {}).get("ir") or {}).get("valid_json_rate"),
        "ir_schema_rate_teacher": ((metrics.get("by_source") or {}).get("teacher", {}).get("ir") or {}).get("schema_valid_rate"),
        "ir_intent_acc_teacher": ((metrics.get("by_source") or {}).get("teacher", {}).get("ir") or {}).get("intent_correct_rate"),
        "ir_semantic_match_rate_teacher": ((metrics.get("by_source") or {}).get("teacher", {}).get("ir") or {}).get("semantic_match_rate"),
        "code_eval_compile_rate_teacher": ((metrics.get("by_source") or {}).get("teacher", {}).get("code") or {}).get("compile_rate"),
        "n_rows": metrics.get("n_rows"), "elapsed_s": metrics.get("elapsed_s"),
    }
    summary_path = os.path.join(args.out_dir, "summary.csv")
    rows_sum = []
    if os.path.exists(summary_path):
        with open(summary_path, newline="") as f:
            for r in csv.DictReader(f):
                if r.get("tag") != args.tag:
                    rows_sum.append(r)
    rows_sum.append({k: ("" if v is None else v) for k, v in row.items()})
    fields = list(row.keys())
    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows_sum:
            w.writerow({k: r.get(k, "") for k in fields})
    print("[summary-row]", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, ensure_ascii=False), flush=True)
    print("[done] metrics:", os.path.join(args.out_dir, f"{args.tag}_metrics.json"), flush=True)


if __name__ == "__main__":
    main()
