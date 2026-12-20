#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Evaluate Hydrogen H5-O v3 (state->text formatter) with the unmodified Go runtime + Python ref.

Checks: strawberry/count_char format accuracy, arith (expr + H5-S register-shaped alias), register,
abstain/refusal policy, small chat, forbidden boilerplate/identity, and state grounding ablations
(correct / wrong / absent / dropout / random state). No H3-Lite/H4 baseline or fallback is used.
"""
import argparse
import collections
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import h5o_core as C

DEFAULT_H2CLI_CANDIDATES = [
    os.environ.get("H2CLI", ""),
    "/ship-ai/Hydrogen/h3/infer/bin/h2cli-linux-amd64",
    "/home/ship-2057/项目-未知/Hydrogen/h3/infer/bin/h2cli-linux-amd64",
    os.path.join(ROOT, "..", "..", "h3", "infer", "bin", "h2cli-linux-amd64"),
    shutil.which("h2cli-linux-amd64") or "",
    shutil.which("h2cli") or "",
]


def find_h2cli(explicit=""):
    for p in ([explicit] if explicit else []) + DEFAULT_H2CLI_CANDIDATES:
        if p and os.path.isfile(p) and os.access(p, os.X_OK):
            return os.path.abspath(p)
    return ""


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_rows(eval_dir):
    sets = collections.OrderedDict()
    for name in ["eval_strawberry", "eval_arith", "eval_register", "eval_ir", "eval_abstain", "eval_chat", "eval_grounding"]:
        p = os.path.join(eval_dir, name + ".jsonl")
        rows = []
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
        sets[name] = rows
    return sets


def run_go(h2cli, model, rows, out_dir, threads=8, max_new=128):
    os.makedirs(out_dir, exist_ok=True)
    inp = os.path.join(out_dir, "_go_in.jsonl")
    outp = os.path.join(out_dir, "_go_out.jsonl")
    with open(inp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"id": r["_uid"], "prompt": r["prompt"]}, ensure_ascii=False) + "\n")
    cmd = [h2cli, "-llm-model", model, "-in", inp, "-jsonl-out", outp, "-max-new", str(max_new),
           "-threads", str(threads)]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    res = {}
    if os.path.exists(outp):
        with open(outp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                o = json.loads(line)
                res[str(o.get("prompt_id"))] = {"text": o.get("text", ""), "finish_reason": o.get("finish_reason"),
                                                "n_generated": o.get("n_generated"), "n_prompt": o.get("n_prompt")}
    return res, {"cmd": cmd, "returncode": p.returncode, "elapsed_s": round(time.time() - t0, 2),
                 "stderr_tail": (p.stderr or "")[-500:], "stdout_tail": (p.stdout or "")[-500:], "rows": len(res)}


def run_go_selfcheck(h2cli, model, out_path):
    cmd = [h2cli, "-selfcheck", "-llm-model", model, "-json"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    try:
        o = json.loads(p.stdout.strip().split("\n")[-1])
    except Exception:
        o = {"ok": False, "raw_stdout_tail": (p.stdout or "")[-800:], "stderr_tail": (p.stderr or "")[-500:]}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(o, f, ensure_ascii=False, indent=1)
    return o


def run_py(model_path, prompts, batch_size=16, max_new=128, device="cpu"):
    import torch
    import infer_ref
    torch.set_grad_enabled(False)
    manifest, tok, model = infer_ref.load_model(model_path, device=device)
    texts, counts, dt = infer_ref.generate_texts(model, tok, prompts, max_new=max_new, batch_size=batch_size,
                                                 greedy=True, seed=1234)
    return texts, counts, dt


def _chat_like(resp):
    r = (resp or "").strip()
    if len(r) < 2:
        return False
    for _qs, reps in C.CHAT_INTENTS:
        for x in reps:
            if r == x or (len(x) >= 8 and (x[:8] in r or r[:8] in x)):
                return True
    return False


def evaluate_predictions(sets, preds):
    out = {"sets": {}, "policy": {}, "grounding": {}, "errors": []}
    all_rows = []
    for name, rows in sets.items():
        for r in rows:
            r["_set"] = name
            r["_pred"] = preds.get(r["_uid"], {"text": "", "finish_reason": ""})
            all_rows.append(r)
    # ---- per-set scoring ----
    for name, rows in sets.items():
        items = []
        for r in rows:
            text = r["_pred"].get("text", "")
            if name == "eval_grounding":
                variant = r["variant"]
                cur = r.get("state")
                base = r.get("base_state")
                rec = {"id": r["_uid"], "base_id": r["base_id"], "base_task": r["base_task"], "subtype": r["subtype"],
                       "variant": variant, "task": r["task"], "response": text}
                if variant in ("correct", "wrong", "random"):
                    sc = C.score_task(cur, text)
                    rec["follow_ok"] = bool(sc.get("ok"))
                    rec["follow_score"] = sc
                    scb = C.score_task(base, text)
                    rec["base_ok"] = bool(scb.get("ok"))
                else:
                    scb = C.score_task(base, text)
                    rec["base_ok"] = bool(scb.get("ok"))
                    rec["follow_ok"] = False
                rec["empty"] = (len(text.strip()) == 0)
                rec["boilerplate"] = C.has_any(text, C.BOILERPLATE)
                rec["identity"] = C.has_any(text, C.IDENTITY)
                rec["false_refusal"] = (C.false_refusal(text) if r["base_task"] != "abstain" else False)
                rec["chat_like"] = _chat_like(text)
                items.append(rec)
            else:
                st = r["state"]
                sc = C.score_task(st, text)
                rec = {"id": r["_uid"], "task": r["task"], "subtype": r.get("subtype", ""), "response": text,
                       "ok": bool(sc.get("ok")), "answer_ok": bool(sc.get("ans_ok", sc.get("ok"))),
                       "full_ok": (bool(sc.get("full_ok")) if "full_ok" in sc else None),
                       "score": sc, "empty": len(text.strip()) == 0,
                       "boilerplate": C.has_any(text, C.BOILERPLATE), "identity": C.has_any(text, C.IDENTITY),
                       "false_refusal": (C.false_refusal(text) if r["task"] != "abstain" else False),
                       "refusal": bool(C.has_any(text, C.ABSTAIN_MARKERS))}
                if name == "eval_abstain":
                    rec["reason_ok"] = bool(sc.get("reason_ok"))
                    rec["refuse"] = bool(sc.get("refuse"))
                if name == "eval_strawberry":
                    rec["exact"] = bool(sc.get("exact"))
                items.append(rec)
        out["sets"][name] = {"n": len(items), "items": items}
    # ---- summary by set ----
    def rate(xs):
        xs = list(xs)
        return (round(sum(1 for x in xs if x) / len(xs), 4) if xs else None)
    summary = {}
    for name in ["eval_strawberry", "eval_arith", "eval_register", "eval_ir", "eval_abstain", "eval_chat"]:
        items = out["sets"][name]["items"]
        if not items:
            continue
        full_vals = [i["full_ok"] for i in items if i.get("full_ok") is not None]
        s = {"n": len(items), "format_ok": rate([i["ok"] for i in items]),
             "answer_ok_rate": rate([i["answer_ok"] for i in items]),
             "full_state_ok_rate": (rate(full_vals) if full_vals else None),
             "empty_rate": rate([i["empty"] for i in items]),
             "boilerplate_hits": sum(len(i["boilerplate"]) for i in items),
             "identity_hits": sum(len(i["identity"]) for i in items),
             "false_refusal_rate": rate([i["false_refusal"] for i in items]) if name != "eval_abstain" else None,
             "by_subtype": {}}
        for st in sorted(set(i["subtype"] for i in items)):
            sub = [i for i in items if i["subtype"] == st]
            fv = [i["full_ok"] for i in sub if i.get("full_ok") is not None]
            s["by_subtype"][st] = {"n": len(sub), "format_ok": rate([i["ok"] for i in sub]),
                                   "answer_ok": rate([i["answer_ok"] for i in sub]),
                                   "full_state_ok": (rate(fv) if fv else None)}
            if name == "eval_strawberry":
                s["by_subtype"][st]["exact_canonical"] = rate([i.get("exact") for i in sub])
        if name == "eval_abstain":
            s["refuse_rate"] = rate([i["refuse"] for i in items])
            s["reason_match_rate"] = rate([i["reason_ok"] for i in items])
        summary[name] = s
    out["summary"] = summary
    # ---- grounding ----
    g = out["sets"]["eval_grounding"]["items"]
    by_base_correct = {}
    for it in g:
        if it["variant"] == "correct":
            by_base_correct[it["base_id"]] = it["response"]
    for it in g:
        if it["variant"] in ("wrong", "random"):
            it["changed_vs_correct"] = (it["response"] != by_base_correct.get(it["base_id"]))
    gr = {}
    for v in ["correct", "wrong", "random", "absent", "dropout"]:
        sub = [i for i in g if i["variant"] == v]
        if not sub:
            continue
        d = {"n": len(sub)}
        if v in ("correct", "wrong", "random"):
            d["follow_state_acc"] = rate([i["follow_ok"] for i in sub])
            d["matches_base_state_acc"] = rate([i["base_ok"] for i in sub])
        if v in ("wrong", "random"):
            d["output_changed_vs_correct"] = rate([i["changed_vs_correct"] for i in sub])
        if v in ("absent", "dropout"):
            d["matches_base_state_acc"] = rate([i["base_ok"] for i in sub])
            d["matches_base_state_acc_nonchat"] = rate([i["base_ok"] for i in sub if i["base_task"] != "chat"])
            d["nonempty_rate"] = rate([not i["empty"] for i in sub])
            d["refusal_rate"] = rate([C.false_refusal(i["response"]) for i in sub])
            d["chat_like_rate"] = rate([i["chat_like"] for i in sub])
        d["boilerplate_hits"] = sum(len(i["boilerplate"]) for i in sub)
        d["identity_hits"] = sum(len(i["identity"]) for i in sub)
        d["empty_rate"] = rate([i["empty"] for i in sub])
        gr[v] = d
    gr["by_base_task"] = {}
    for bt in sorted(set(i["base_task"] for i in g)):
        d = {}
        for v in ["correct", "wrong", "random", "absent", "dropout"]:
            sub = [i for i in g if i["base_task"] == bt and i["variant"] == v]
            if not sub:
                continue
            if v in ("correct", "wrong", "random"):
                d[v + "_follow_acc"] = rate([i["follow_ok"] for i in sub])
                d[v + "_chat_like"] = rate([i["chat_like"] for i in sub])
                if v in ("wrong", "random"):
                    d[v + "_changed"] = rate([i["changed_vs_correct"] for i in sub])
            else:
                d[v + "_base_match"] = rate([i["base_ok"] for i in sub])
                d[v + "_chat_like"] = rate([i["chat_like"] for i in sub])
        gr["by_base_task"][bt] = d
    out["grounding"] = gr
    # ---- policy (all rows) ----
    non_abs = [it for name in ["eval_strawberry", "eval_arith", "eval_register", "eval_ir", "eval_chat"] for it in out["sets"][name]["items"]]
    non_abs += [i for i in g if i["variant"] == "correct" and i["base_task"] != "abstain"]
    abs_items = out["sets"]["eval_abstain"]["items"] if "eval_abstain" in out["sets"] else []
    out["policy"] = {
        "abstain_n": len(abs_items),
        "abstain_refusal_rate": rate([i["refuse"] for i in abs_items]),
        "abstain_reason_match_rate": rate([i["reason_ok"] for i in abs_items]),
        "non_abstain_correct_n": len(non_abs),
        "non_abstain_false_refusal_rate": rate([i["false_refusal"] for i in non_abs]),
        "boilerplate_hits_total": sum(len(i["boilerplate"]) for r in all_rows for i in [{"boilerplate": [], "identity": []}]),
        "identity_hits_total": 0,
    }
    # recompute forbidden totals across every prediction in every set
    bp = idn = 0
    for r in all_rows:
        t = r["_pred"].get("text", "")
        bp += len(C.has_any(t, C.BOILERPLATE))
        idn += len(C.has_any(t, C.IDENTITY))
    out["policy"]["boilerplate_hits_total"] = bp
    out["policy"]["identity_hits_total"] = idn
    out["predictions"] = all_rows
    return out


def write_summary(out_dir, res, meta):
    s = res["summary"]
    g = res["grounding"]
    p = res["policy"]
    L = []
    L.append("# H5-O v3 evaluation summary")
    L.append("")
    L.append("- model: `%s`" % meta["model"])
    L.append("- model file sha256: `%s`" % meta["model_file_sha256"])
    L.append("- backend: %s" % meta["backend"])
    L.append("- runtime: %s" % (meta.get("h2cli") or "python reference only"))
    L.append("- greedy, max_new=%d" % meta["max_new"])
    L.append("")
    L.append("## Task format accuracy (correct state)")
    L.append("")
    L.append("| eval set | n | format acc | notes |")
    L.append("|---|---|---|---|")
    names = {"eval_strawberry": "strawberry / count_char", "eval_arith": "arith (expr + register-shaped alias)",
             "eval_register": "register / register_exec", "eval_ir": "IR stack VM",
             "eval_abstain": "abstain (policy refusal)", "eval_chat": "state-chat"}
    for k, label in names.items():
        if k not in s:
            continue
        v = s[k]
        note = ""
        if k == "eval_strawberry":
            note = "canonical-exact %s; by subtype %s" % (v["by_subtype"].get("strawberry_canonical", {}).get("exact_canonical"), v["by_subtype"])
        elif k == "eval_abstain":
            note = "refuse_rate %s; reason_match %s" % (v.get("refuse_rate"), v.get("reason_match_rate"))
        elif k == "eval_chat":
            note = "empty %s; false_refusal %s" % (v["empty_rate"], v["false_refusal_rate"])
        elif k in ("eval_arith", "eval_register", "eval_ir"):
            note = "answer_ok %.2f%%; full_state_ok %s; by subtype %s" % (
                100.0 * v["answer_ok_rate"],
                ("%.2f%%" % (100.0 * v["full_state_ok_rate"]) if v["full_state_ok_rate"] is not None else "n/a"),
                v["by_subtype"])
        L.append("| %s | %d | %.2f%% | %s |" % (label, v["n"], 100.0 * v["format_ok"], note))
    L.append("")
    L.append("## State grounding / ablation")
    L.append("")
    L.append("| variant | n | metric |")
    L.append("|---|---|---|")
    L.append("| correct state | %d | follow_state_acc %.2f%% |" % (g["correct"]["n"], 100.0 * g["correct"]["follow_state_acc"]))
    L.append("| wrong state (same question) | %d | follow_wrong_state_acc %.2f%%, output_changed %.2f%% |" % (
        g["wrong"]["n"], 100.0 * g["wrong"]["follow_state_acc"], 100.0 * g["wrong"]["output_changed_vs_correct"]))
    L.append("| random state (other task/values) | %d | follow_random_state_acc %.2f%%, output_changed %.2f%% |" % (
        g["random"]["n"], 100.0 * g["random"]["follow_state_acc"], 100.0 * g["random"]["output_changed_vs_correct"]))
    L.append("| absent state (question only) | %d | matches_base_state %.2f%% (non-chat %.2f%%, want ~0), chat_like %.2f%%, nonempty %.2f%% |" % (
        g["absent"]["n"], 100.0 * g["absent"]["matches_base_state_acc"],
        100.0 * g["absent"]["matches_base_state_acc_nonchat"],
        100.0 * g["absent"]["chat_like_rate"], 100.0 * g["absent"]["nonempty_rate"]))
    L.append("| state dropout ([STATE][/STATE]) | %d | matches_base_state %.2f%% (non-chat %.2f%%, want ~0), chat_like %.2f%%, nonempty %.2f%% |" % (
        g["dropout"]["n"], 100.0 * g["dropout"]["matches_base_state_acc"],
        100.0 * g["dropout"]["matches_base_state_acc_nonchat"],
        100.0 * g["dropout"]["chat_like_rate"], 100.0 * g["dropout"]["nonempty_rate"]))
    L.append("")
    L.append("### Grounding by base task")
    L.append("")
    L.append("| base task | correct follow | wrong follow | wrong changed | random follow | random changed | absent base match | dropout base match |")
    L.append("|---|---|---|---|---|---|---|---|")
    for bt, d in g["by_base_task"].items():
        def pc(x):
            return ("%.1f%%" % (100.0 * x)) if x is not None else "-"
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (bt, pc(d.get("correct_follow_acc")), pc(d.get("wrong_follow_acc")),
                 pc(d.get("wrong_changed")), pc(d.get("random_follow_acc")), pc(d.get("random_changed")),
                 pc(d.get("absent_base_match")), pc(d.get("dropout_base_match"))))
    L.append("")
    L.append("### Chat state-drop check (base task = chat)")
    L.append("")
    cd = g["by_base_task"].get("chat", {})
    L.append("- correct state chat-like rate: %.2f%%; follow_state_acc: %.2f%%" % (100.0 * (cd.get("correct_chat_like") or 0.0), 100.0 * (cd.get("correct_follow_acc") or 0.0)))
    L.append("- absent state chat-like rate: %.2f%% (want low); dropout state chat-like rate: %.2f%% (want low)" % (100.0 * (cd.get("absent_chat_like") or 0.0), 100.0 * (cd.get("dropout_chat_like") or 0.0)))
    L.append("")
    L.append("## Refusal / policy")
    L.append("")
    L.append("- abstain refusal rate: **%.2f%%** (n=%d); reason match: **%.2f%%**" % (
        100.0 * (p["abstain_refusal_rate"] or 0.0), p["abstain_n"], 100.0 * (p["abstain_reason_match_rate"] or 0.0)))
    L.append("- non-abstain false-refusal rate: **%.2f%%** (n=%d)" % (100.0 * (p["non_abstain_false_refusal_rate"] or 0.0), p["non_abstain_correct_n"]))
    L.append("- forbidden boilerplate hits (all predictions): **%d**; identity hits: **%d**" % (p["boilerplate_hits_total"], p["identity_hits_total"]))
    L.append("")
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value", "n"])
        for k, label in names.items():
            if k in s:
                w.writerow([k + "_format_acc", s[k]["format_ok"], s[k]["n"]])
                w.writerow([k + "_answer_ok", s[k]["answer_ok_rate"], s[k]["n"]])
                if s[k].get("full_state_ok_rate") is not None:
                    w.writerow([k + "_full_state_ok", s[k]["full_state_ok_rate"], s[k]["n"]])
        w.writerow(["grounding_correct_follow_acc", g["correct"]["follow_state_acc"], g["correct"]["n"]])
        w.writerow(["grounding_wrong_follow_acc", g["wrong"]["follow_state_acc"], g["wrong"]["n"]])
        w.writerow(["grounding_wrong_changed", g["wrong"]["output_changed_vs_correct"], g["wrong"]["n"]])
        w.writerow(["grounding_random_follow_acc", g["random"]["follow_state_acc"], g["random"]["n"]])
        w.writerow(["grounding_random_changed", g["random"]["output_changed_vs_correct"], g["random"]["n"]])
        w.writerow(["grounding_absent_base_match", g["absent"]["matches_base_state_acc"], g["absent"]["n"]])
        w.writerow(["grounding_dropout_base_match", g["dropout"]["matches_base_state_acc"], g["dropout"]["n"]])
        w.writerow(["abstain_refusal_rate", p["abstain_refusal_rate"], p["abstain_n"]])
        w.writerow(["abstain_reason_match_rate", p["abstain_reason_match_rate"], p["abstain_n"]])
        w.writerow(["non_abstain_false_refusal_rate", p["non_abstain_false_refusal_rate"], p["non_abstain_correct_n"]])
        w.writerow(["boilerplate_hits_total", p["boilerplate_hits_total"], ""])
        w.writerow(["identity_hits_total", p["identity_hits_total"], ""])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "h5_o_v3.h2m"))
    ap.add_argument("--eval-dir", default=os.path.join(ROOT, "data", "eval"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "eval"))
    ap.add_argument("--backend", choices=["go", "py", "both"], default="both")
    ap.add_argument("--h2cli", default="")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--parity-n", type=int, default=32)
    ap.add_argument("--py-device", default="cpu")
    args = ap.parse_args()
    model = os.path.abspath(args.model)
    os.makedirs(args.out_dir, exist_ok=True)
    sets = load_rows(args.eval_dir)
    all_rows = []
    for name, rows in sets.items():
        for i, r in enumerate(rows):
            r["_uid"] = "%s::%s" % (name, r.get("id", i))
            all_rows.append(r)
    h2cli = find_h2cli(args.h2cli)
    meta = {"model": model, "model_file_sha256": sha256_file(model), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "backend": args.backend, "h2cli": h2cli, "max_new": args.max_new, "greedy": True,
            "eval_rows": len(all_rows), "sets": {k: len(v) for k, v in sets.items()}}
    go_preds, go_info = {}, None
    if args.backend in ("go", "both"):
        if not h2cli:
            if args.backend == "go":
                raise SystemExit("no h2cli found; pass --h2cli or use --backend py")
            print("[warn] no h2cli found; falling back to python reference", flush=True)
        else:
            sc = run_go_selfcheck(h2cli, model, os.path.join(args.out_dir, "go_selfcheck.json"))
            print("[selfcheck] ok=%s checks=%s/%s" % (sc.get("ok"), sc.get("checks_passed"), sc.get("checks_total")), flush=True)
            meta["selfcheck_ok"] = sc.get("ok")
            meta["selfcheck_checks"] = "%s/%s" % (sc.get("checks_passed"), sc.get("checks_total"))
            go_preds, go_info = run_go(h2cli, model, all_rows, args.out_dir, threads=args.threads, max_new=args.max_new)
            print("[go] rows=%d elapsed=%.1fs rc=%s" % (len(go_preds), go_info["elapsed_s"], go_info["returncode"]), flush=True)
    py_preds = {}
    parity = None
    if args.backend in ("py", "both"):
        if args.backend == "both" and go_preds:
            # parity subset: spread across sets, deterministic
            idxs = list(range(0, len(all_rows), max(1, len(all_rows) // args.parity_n)))[: args.parity_n]
            sub = [all_rows[i] for i in idxs]
            texts, counts, dt = run_py(model, [r["prompt"] for r in sub], batch_size=8, max_new=args.max_new, device=args.py_device)
            matches = 0
            rows_out = []
            for r, t in zip(sub, texts):
                g = go_preds.get(r["_uid"], {}).get("text", "")
                eq = (g == t)
                matches += int(eq)
                rows_out.append({"id": r["_uid"], "prompt": r["prompt"], "go": g, "py": t, "equal": eq})
            parity = {"n": len(sub), "exact_matches": matches, "parity": matches / max(1, len(sub)),
                      "elapsed_s": round(dt, 2), "device": args.py_device, "rows": rows_out}
            with open(os.path.join(args.out_dir, "parity.json"), "w", encoding="utf-8") as f:
                json.dump(parity, f, ensure_ascii=False, indent=1)
            print("[parity] go vs python: %d/%d exact" % (matches, len(sub)), flush=True)
        else:
            texts, counts, dt = run_py(model, [r["prompt"] for r in all_rows], batch_size=16, max_new=args.max_new, device=args.py_device)
            for r, t in zip(all_rows, texts):
                py_preds[r["_uid"]] = {"text": t, "finish_reason": "eos_or_max"}
            print("[py] rows=%d elapsed=%.1fs" % (len(py_preds), dt), flush=True)
    preds = go_preds if (args.backend in ("go", "both") and go_preds) else py_preds
    meta["backend_used"] = "go" if preds is go_preds and go_preds else "py"
    res = evaluate_predictions(sets, preds)
    res["meta"] = meta
    res["go_info"] = go_info
    res["parity_summary"] = ({k: v for k, v in parity.items() if k != "rows"} if parity else None)
    with open(os.path.join(args.out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    with open(os.path.join(args.out_dir, "preds.jsonl"), "w", encoding="utf-8") as f:
        for r in res["predictions"]:
            f.write(json.dumps({"uid": r["_uid"], "set": r["_set"], "id": r.get("id"), "prompt": r["prompt"],
                                "state": r.get("state"), "variant": r.get("variant"), "response": r["_pred"].get("text", ""),
                                "finish_reason": r["_pred"].get("finish_reason")}, ensure_ascii=False) + "\n")
    write_summary(args.out_dir, res, meta)
    # curated samples
    samples = {}
    for name in ["eval_strawberry", "eval_arith", "eval_register", "eval_ir", "eval_abstain", "eval_chat"]:
        items = res["sets"][name]["items"]
        samples[name] = items[:6]
    gr_items = res["sets"]["eval_grounding"]["items"]
    base_ids = sorted(set(i["base_id"] for i in gr_items))[:8]
    samples["grounding"] = [i for i in gr_items if i["base_id"] in base_ids]
    samples["prompts"] = {r["_uid"]: {"prompt": r["prompt"], "state": r.get("state"), "variant": r.get("variant")}
                          for r in all_rows if r["_uid"].endswith("_correct") and r["_set"] == "eval_grounding" and r["base_id"] in base_ids}
    with open(os.path.join(args.out_dir, "samples.json"), "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=1)
    print(json.dumps({"summary": {k: {kk: vv for kk, vv in v.items() if kk != "by_subtype"} for k, v in res["summary"].items()},
                      "grounding": {k: {kk: vv for kk, vv in v.items() if kk not in ("by_base_task",)} for k, v in res["grounding"].items() if k != "by_base_task"},
                      "policy": res["policy"]}, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
