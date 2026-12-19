# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prepare H2-hotfix training/RAG data (train-only h2mem index + top-8 hits cache).

Sources:
  --data-root: hotfixed data dir (teacher/{train,val,test}.jsonl, eval/*.jsonl,
               code_eval/*.jsonl, code_train_synth.jsonl) OR h2_base/data for early runs.
  --synth-dir: optional synthetic bootstrap (llm_train/datagen.py output).
Train/index guard: drops any train/index row whose id or prompt-form collides with
teacher_test / teacher_val (for train) or any data/eval + code_eval prompt/id.
Index docs: teacher-train rows (identity/dialogue/ir/code) + code_train_synth (+fallback);
synthetic rows are never indexed. Hits: h2mem mode auto, top-8 (leave-one-out for indexed rows).
"""
import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rag

IR_WRAP_PREFIX = "任务: 将意图转换为 Hypercube IR JSON\n输入: "
IR_WRAP_SUFFIX = "\nIR:\n"
TASKS = ("identity", "dialogue", "ir", "code")
CANON_OPS = {
    "greet": {"reply": {"topic"}}, "identity": {"reply": {"topic"}},
    "capability": {"reply": {"topic"}}, "boundary": {"reply": {"topic"}},
    "code_sum": {"sum": {"xs"}}, "add": {"add": {"a", "b"}}, "mul": {"mul": {"a", "b"}},
    "fib": {"fib": {"n"}}, "fact": {"fact": {"n"}}, "rev": {"reverse": {"s"}},
    "palindrome": {"palindrome": {"s"}}, "clamp": {"clamp": {"x", "lo", "hi"}},
    "image_gen": {"generate_image": {"prompt", "condition"}},
    "memory_search": {"search": {"query"}}, "memory_summarize": {"summarize": {"text"}},
}


def wrap_ir(u):
    return IR_WRAP_PREFIX + u + IR_WRAP_SUFFIX


def norm_ws(s):
    return " ".join((s or "").split())


def prompt_forms(p):
    p = (p or "").strip()
    forms = {p, norm_ws(p)}
    # punctuation-insensitive form (catches 'are you a general chatbot' vs '...?' and
    # 'is kayak a palindrome' vs 'is kayak a palindrome?')
    def _pn(s):
        return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", (s or "").lower())
    forms.add(_pn(p))
    if p.startswith(IR_WRAP_PREFIX):
        inner = p[len(IR_WRAP_PREFIX):]
        if inner.endswith(IR_WRAP_SUFFIX):
            inner = inner[:-len(IR_WRAP_SUFFIX)]
        forms |= {inner.strip(), norm_ws(inner)}
        forms.add(_pn(inner))
    else:
        w = wrap_ir(p)
        forms |= {w, norm_ws(w)}
    return {f for f in forms if f}


def sha256_file(path):
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def load_jsonl(path):
    out = []
    if not os.path.exists(path):
        return out
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def ir_canonical(resp, intent_hint=None):
    try:
        o = json.loads(resp)
    except Exception:
        return False
    if not isinstance(o, dict) or o.get("ir") != "h2.ir.v0":
        return False
    intent = o.get("intent")
    if intent not in CANON_OPS or (intent_hint and intent_hint != intent):
        return False
    steps = o.get("steps")
    if not isinstance(steps, list) or not steps:
        return False
    for st in steps:
        if not isinstance(st, dict) or st.get("op") not in CANON_OPS[intent] or not isinstance(st.get("args"), dict):
            return False
        if set(st["args"].keys()) != CANON_OPS[intent][st["op"]]:
            return False
        if any(isinstance(v, str) and v.startswith("$") for v in st["args"].values()):
            return False
    out = o.get("output")
    return isinstance(out, dict) and out.get("type") in ("str", "int", "list", "dict") and isinstance(out.get("desc"), str)


def norm_teacher(ex, origin="teacher", strict_ir=False):
    task = ex.get("task", "")
    meta = dict(ex.get("meta") or {})
    resp = ex.get("teacher_response")
    if resp is None:
        resp = ex.get("response")
    if resp is None:
        resp = ex.get("solution", "")
    prompt = ex.get("prompt", "")
    if not isinstance(prompt, str) or not isinstance(resp, str) or not prompt.strip() or not resp.strip():
        return None, "empty"
    if task == "image_condition":
        try:
            o = json.loads(resp.strip())
        except Exception:
            return None, "image_condition_non_ir"
        if not (isinstance(o, dict) and o.get("ir") == "h2.ir.v0" and o.get("intent") == "image_gen"):
            return None, "image_condition_non_ir"
        task = "ir"
        meta["intent"] = "image_gen"
        meta["expected_intent"] = "image_gen"
    if task not in TASKS:
        return None, "task_" + str(task)
    intent = ex.get("intent") or meta.get("intent") or meta.get("expected_intent")
    if task == "ir":
        if strict_ir and not ir_canonical(resp.strip(), intent):
            return None, "ir_noncanonical"
        if not prompt.startswith(IR_WRAP_PREFIX):
            meta["utterance"] = prompt
            prompt = wrap_ir(prompt)
        if not intent:
            try:
                intent = json.loads(resp.strip()).get("intent")
            except Exception:
                intent = None
    if task in ("identity", "dialogue"):
        cat = meta.get("category")
        if cat in ("greeting", "greet"):
            intent = intent or "greet"
        elif cat in ("simple_dialogue",):
            intent = intent or "simple"
        elif cat in ("identity", "capability", "boundary", "provenance", "how_it_works"):
            intent = intent or cat
    if task == "code":
        if ex.get("kind") and not meta.get("kind"):
            meta["kind"] = ex["kind"]
        if ex.get("entrypoint") and not meta.get("entrypoint"):
            meta["entrypoint"] = ex["entrypoint"]
        if ex.get("signature") and not meta.get("signature"):
            meta["signature"] = ex["signature"]
        if ex.get("tests") is not None and "tests" not in meta:
            meta["tests"] = ex["tests"]
    meta["source"] = origin
    meta.setdefault("teacher_id", ex.get("id"))
    return {"id": ex.get("id"), "task": task, "intent": intent, "prompt": prompt,
            "response": resp, "meta": meta, "origin": origin}, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--synth-dir", default="")
    ap.add_argument("--synth-tasks", default="ir", help="comma list of synth tasks to include ('' = all)")
    ap.add_argument("--extra-train", default="", help="extra train-only JSONL (default: <data-root>/lead_identity/train_identity.jsonl if present)")
    ap.add_argument("--max-synth-per-task", type=int, default=0, help="0 = all synth rows")
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--h2mem", default="")
    ap.add_argument("--index-dir", default=os.path.join(HERE, "rag_index"))
    ap.add_argument("--index-name", default="train")
    ap.add_argument("--existing-index", default="", help="use an already-built .h2mi instead of building")
    ap.add_argument("--existing-map", default="", help="CSV doc_id,source_id mapping for an external canonical index")
    ap.add_argument("--topk-cache", type=int, default=8)
    ap.add_argument("--guard-strict-ir", action="store_true")
    args = ap.parse_args()
    DR = args.data_root
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "eval"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "proxy"), exist_ok=True)
    h2mem = args.h2mem or (os.path.join(os.path.dirname(HERE), "memory", "bin", "h2mem-linux-amd64")
                           if os.path.exists(os.path.join(os.path.dirname(HERE), "memory", "bin", "h2mem-linux-amd64"))
                           else "/ship-ai/Hydrogen/h2-hotfixed/h2_base/memory/bin/h2mem-linux-amd64")

    def find(*cands):
        for c in cands:
            if c and os.path.exists(c):
                return c
        return None

    def tpath(split):
        return find(os.path.join(DR, "teacher", "teacher_%s.jsonl" % split),
                    os.path.join(DR, "teacher", split + ".jsonl"),
                    os.path.join(DR, "teacher_%s.jsonl" % split))

    eval_files = {}
    for fn in ("identity_eval.jsonl", "dialogue_eval.jsonl", "ir_eval.jsonl", "memory_eval.jsonl"):
        p = find(os.path.join(DR, "eval", fn), os.path.join(DR, fn))
        if p:
            eval_files[fn] = p
    code_eval_files = {}
    for fn in ("code_eval_promptheldout.jsonl", "code_eval_funcdisjoint.jsonl", "promptheldout.jsonl", "funcdisjoint.jsonl"):
        p = find(os.path.join(DR, "code_eval", fn), os.path.join(DR, fn))
        if p:
            code_eval_files[fn] = p
    p = find(os.path.join(DR, "code_eval_tasks.jsonl"))
    if p:
        code_eval_files["code_eval_tasks.jsonl"] = p
    # eval-agent supplement eval files (guard only; never train/index)
    extra_eval = {}
    extra_dir = find(os.path.join(os.path.dirname(HERE), "eval", "data"), os.path.join(DR, "..", "eval", "data"))
    if extra_dir and os.path.isdir(extra_dir):
        for fn in sorted(os.listdir(extra_dir)):
            if fn.endswith(".jsonl"):
                extra_eval["evalsup_" + fn] = os.path.join(extra_dir, fn)
    code_train_synth_p = find(os.path.join(DR, "code_train_synth.jsonl"), os.path.join(DR, "code_eval", "code_train_synth.jsonl"))
    fallback_p = find(os.path.join(DR, "lead_fallback", "lead_fallback.jsonl"))

    stats = {"data_root": DR, "inputs": {}, "guard": {}, "drops": {}, "index": {}}

    # ---------- guard sets ----------
    guard_ids, guard_forms = set(), set()
    for label, p in list(eval_files.items()) + list(code_eval_files.items()) + list(extra_eval.items()):
        rows = load_jsonl(p)
        stats["inputs"][label] = {"path": p, "n": len(rows), "sha256": sha256_file(p)}
        for r in rows:
            if r.get("id"):
                guard_ids.add(r["id"])
            guard_forms |= prompt_forms(r.get("prompt", ""))
    for label, p in extra_eval.items():
        rows = load_jsonl(p)
        stats["inputs"][label] = {"path": p, "n": len(rows), "sha256": sha256_file(p)}
        for r in rows:
            if r.get("id"):
                guard_ids.add(r["id"])
            guard_forms |= prompt_forms(r.get("prompt", ""))
    # teacher test held out; teacher val held out from train only (val rows are the val split)
    val_ids, val_forms = set(), set()
    for split in ("val", "test"):
        p = tpath(split)
        for r in load_jsonl(p):
            if split == "val":
                if r.get("id"):
                    val_ids.add(r["id"])
                val_forms |= prompt_forms(r.get("prompt", ""))
            else:
                if r.get("id"):
                    guard_ids.add(r["id"])
                guard_forms |= prompt_forms(r.get("prompt", ""))
    stats["guard"] = {"ids": len(guard_ids), "prompt_forms": len(guard_forms), "val_ids": len(val_ids), "val_forms": len(val_forms)}

    # ---------- load splits ----------
    def load_split(split):
        rows = []
        skipped = Counter()
        p = tpath(split)
        stats["inputs"]["teacher_" + split] = {"path": p, "n": len(load_jsonl(p)) if p else 0, "sha256": sha256_file(p)}
        for ex in load_jsonl(p) if p else []:
            t, why = norm_teacher(ex, "teacher", strict_ir=args.guard_strict_ir)
            if t is None:
                skipped[why] += 1
                continue
            rows.append(t)
        if split == "train":
            if code_train_synth_p:
                cts = load_jsonl(code_train_synth_p)
                stats["inputs"]["code_train_synth"] = {"path": code_train_synth_p, "n": len(cts), "sha256": sha256_file(code_train_synth_p)}
                for ex in cts:
                    ex = dict(ex)
                    ex.setdefault("task", "code")
                    t, why = norm_teacher(ex, "code_synth")
                    if t is None:
                        skipped["code_synth_" + why] += 1
                        continue
                    t["origin"] = "code_synth"
                    (t.get("meta") or {})["source"] = "code_synth"
                    rows.append(t)
            if fallback_p:
                fb = load_jsonl(fallback_p)
                stats["inputs"]["fallback"] = {"path": fallback_p, "n": len(fb), "sha256": sha256_file(fallback_p)}
                for ex in fb:
                    t, why = norm_teacher(ex, "fallback", strict_ir=True)
                    if t is None:
                        skipped["fallback_" + why] += 1
                        continue
                    rows.append(t)
            extra_p = args.extra_train or find(os.path.join(DR, "lead_identity", "train_identity.jsonl"),
                                               os.path.join(DR, "train_identity.jsonl"))
            if extra_p:
                ex_rows = load_jsonl(extra_p)
                stats["inputs"]["lead_identity_train"] = {"path": extra_p, "n": len(ex_rows), "sha256": sha256_file(extra_p)}
                for ex in ex_rows:
                    t, why = norm_teacher(ex, "lead_identity", strict_ir=True)
                    if t is None:
                        skipped["lead_identity_" + why] += 1
                        continue
                    rows.append(t)
            if args.synth_dir:
                sp = os.path.join(args.synth_dir, split + ".jsonl")
                syn = load_jsonl(sp)
                stats["inputs"]["synth_" + split] = {"path": sp, "n": len(syn), "sha256": sha256_file(sp)}
                cnt = Counter()
                allowed = set(t.strip() for t in (args.synth_tasks or "").split(",") if t.strip())
                for ex in syn:
                    t, why = norm_teacher(ex, "synth", strict_ir=True)
                    if t is None:
                        skipped["synth_" + why] += 1
                        continue
                    if allowed and t["task"] not in allowed:
                        skipped["synth_task_filtered"] += 1
                        continue
                    if args.max_synth_per_task and cnt[t["task"]] >= args.max_synth_per_task:
                        skipped["synth_cap"] += 1
                        continue
                    cnt[t["task"]] += 1
                    rows.append(t)
        return rows, skipped

    raw = {}
    for split in ("train", "val", "test"):
        rows, skipped = load_split(split)
        raw[split] = rows
        stats["drops"][split] = dict(skipped)

    # ---------- guard train/val (drop rows colliding with eval/val/test) ----------
    guard_src_ids = set()
    for split in ("train", "val"):
        kept = []
        dropped = Counter()
        b_ids = guard_ids | (val_ids if split == "train" else set())
        b_forms = guard_forms | (val_forms if split == "train" else set())
        for r in raw[split]:
            if r.get("id") in b_ids:
                dropped["guard_id"] += 1
                guard_src_ids.add(r.get("id"))
                continue
            if prompt_forms(r["prompt"]) & b_forms:
                dropped["guard_prompt"] += 1
                guard_src_ids.add(r.get("id"))
                continue
            kept.append(r)
        raw[split] = kept
        stats["drops"][split].update(dict(dropped))

    # dedup (task, prompt, response)
    for split in ("train", "val", "test"):
        seen = set()
        ded = []
        for r in raw[split]:
            k = (r["task"], r["prompt"], r["response"])
            if k in seen:
                continue
            seen.add(k)
            ded.append(r)
        raw[split] = ded

    # test guard vs train/val
    tv_forms, tv_ids = set(), set()
    for r in raw["train"] + raw["val"]:
        tv_forms |= prompt_forms(r["prompt"])
        if r.get("id"):
            tv_ids.add(r["id"])
    raw["test"] = [r for r in raw["test"] if r.get("id") not in tv_ids and not (prompt_forms(r["prompt"]) & tv_forms)]
    for r in raw["test"]:
        pass

    # ---------- index: canonical external index OR build train-only corpus/index ----------
    idx_rows = [r for r in raw["train"] if r["origin"] in ("teacher", "fallback", "code_synth", "lead_identity")]
    corpus_path = os.path.join(args.index_dir, args.index_name + "_corpus.jsonl")
    doc2src = {}
    if args.existing_index and os.path.exists(args.existing_index):
        index_path = args.existing_index
        build_info = {"reused": True}
        if args.existing_map and os.path.exists(args.existing_map):
            import csv as _csv
            with open(args.existing_map, newline="", encoding="utf-8") as _f:
                for row in _csv.DictReader(_f):
                    doc2src[row.get("doc_id")] = row.get("source_id") or row.get("doc_id")
        idx_docs = len(doc2src) if doc2src else None
        idx_by_origin, idx_by_task, idx_by_ot = {}, {}, {}
    else:
        os.makedirs(args.index_dir, exist_ok=True)
        with open(corpus_path, "w", encoding="utf-8") as f:
            for r in idx_rows:
                prefix = "train/code_synth" if r["origin"] == "code_synth" else "teacher/train"
                f.write(json.dumps(rag.build_doc(r, path_prefix=prefix), ensure_ascii=False) + "\n")
        index_path = os.path.join(args.index_dir, args.index_name + ".h2mi")
        build_info = rag.build_index(corpus_path, index_path, h2mem=h2mem)
        idx_docs = len(idx_rows)
        idx_by_origin = dict(Counter(r["origin"] for r in idx_rows))
        idx_by_task = dict(Counter(r["task"] for r in idx_rows))
        idx_by_ot = dict(Counter(r["origin"] + ":" + r["task"] for r in idx_rows))
    stats["index"] = {"path": index_path, "sha256": sha256_file(index_path),
                      "corpus": corpus_path if os.path.exists(corpus_path) else "",
                      "corpus_sha256": sha256_file(corpus_path), "corpus_docs": idx_docs,
                      "docs_by_origin": idx_by_origin, "docs_by_task": idx_by_task,
                      "corpus_docs_by_origin_task": idx_by_ot,
                      "h2mem": h2mem, "h2mem_sha256": sha256_file(h2mem), "build": build_info,
                      "existing_map": args.existing_map or "", "doc2src_size": len(doc2src)}

    # ---------- retrieve hits (top-8; leave-one-out for indexed train rows) ----------
    indexed_ids = set(doc2src.values()) if doc2src else {r["id"] for r in idx_rows}
    K = args.topk_cache

    def attach_hits(rows, label):
        queries = [(label + "::" + str(i), r["prompt"]) for i, r in enumerate(rows)]
        res = rag.query_batch(index_path, queries, topk=K + 1, mode="auto", h2mem=h2mem)
        n_self = 0
        for i, r in enumerate(rows):
            hits = res.get(label + "::" + str(i), [])
            # sanitize any hit whose source row was dropped by the eval/held-out guard
            if guard_src_ids and hits:
                before = len(hits)
                if doc2src:
                    hits = [h for h in hits if doc2src.get(h.get("doc_id"), h.get("doc_id")) not in guard_src_ids]
                else:
                    hits = [h for h in hits if h.get("doc_id") not in guard_src_ids]
                stats["hits_guard_dropped"] = stats.get("hits_guard_dropped", 0) + (before - len(hits))
            if r.get("id") in indexed_ids:
                before = len(hits)
                if doc2src:
                    hits = [h for h in hits if doc2src.get(h.get("doc_id"), h.get("doc_id")) != r["id"]]
                else:
                    hits = [h for h in hits if h.get("doc_id") != r["id"]]
                n_self += int(len(hits) < before)
            r["hits"] = hits[:K]
        return n_self

    self_drops = attach_hits(raw["train"], "train")
    attach_hits(raw["val"], "val")
    attach_hits(raw["test"], "test")

    # ---------- eval rows ----------
    eval_out = {}
    for fn, p in eval_files.items():
        rows = load_jsonl(p)
        for r in rows:
            if r.get("task") == "ir" or fn == "ir_eval.jsonl":
                if not str(r.get("prompt", "")).startswith(IR_WRAP_PREFIX):
                    r["prompt"] = wrap_ir(r.get("prompt", ""))
        attach_hits(rows, "eval_" + fn)
        eval_out[fn] = rows
    for fn, p in code_eval_files.items():
        rows = load_jsonl(p)
        for r in rows:
            r.setdefault("task", "code")
        attach_hits(rows, "eval_" + fn)
        eval_out[fn] = rows

    # ---------- write ----------
    def write_rows(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return sha256_file(path)

    out_hashes = {}
    for split in ("train", "val", "test"):
        out_hashes[split] = write_rows(os.path.join(args.out_dir, split + ".jsonl"), raw[split])
    for fn, rows in eval_out.items():
        out_hashes["eval/" + fn] = write_rows(os.path.join(args.out_dir, "eval", fn), rows)

    # proxy dev set from val split (for trial proxy metrics; NOT eval/test rows)
    proxy = {"identity": [], "ir": [], "code": []}
    _id_rows, _bd_rows = [], []
    for r in raw["val"]:
        if r["task"] in ("identity", "dialogue"):
            meta = r.get("meta") or {}
            if r.get("must_refuse") or meta.get("must_refuse") or meta.get("category") == "boundary":
                if len(_bd_rows) < 10:
                    _bd_rows.append(r)
            elif len(_id_rows) < 10:
                _id_rows.append(r)
        elif r["task"] == "ir" and len(proxy["ir"]) < 16:
            proxy["ir"].append(r)
        elif r["task"] == "code" and len(proxy["code"]) < 10:
            proxy["code"].append(r)
    proxy["identity"] = _bd_rows + _id_rows
    for k, rows in proxy.items():
        out_hashes["proxy/" + k] = write_rows(os.path.join(args.out_dir, "proxy", k + ".jsonl"), rows)

    stats["splits"] = {
        sp: {"total": len(raw[sp]), "by_task": dict(Counter(r["task"] for r in raw[sp])),
             "by_origin": dict(Counter(r["origin"] for r in raw[sp])),
             "by_origin_task": dict(Counter(r["origin"] + ":" + r["task"] for r in raw[sp])),
             "indexed_self_hits_dropped": self_drops if sp == "train" else 0}
        for sp in ("train", "val", "test")
    }
    stats["eval_counts"] = {fn: len(rows) for fn, rows in eval_out.items()}
    stats["proxy_counts"] = {k: len(v) for k, v in proxy.items()}
    stats["output_sha256"] = out_hashes
    stats["input_sha256"] = {k: v["sha256"] for k, v in stats["inputs"].items() if isinstance(v, dict) and "sha256" in v}

    # verification: no eval/heldout prompt/id in train or index
    heldout_forms = set()
    heldout_ids = set()
    for fn, rows in eval_out.items():
        for r in rows:
            heldout_forms |= prompt_forms(r.get("prompt", ""))
            if r.get("id"):
                heldout_ids.add(r["id"])
    tv_forms = set()
    for r in raw["train"] + raw["val"]:
        tv_forms |= prompt_forms(r["prompt"])
    ver = {
        "train_vs_heldout_prompt_overlap": len(set().union(*[prompt_forms(r["prompt"]) for r in raw["train"]]) & heldout_forms),
        "train_vs_heldout_id_overlap": len({r.get("id") for r in raw["train"]} & heldout_ids),
        "index_vs_heldout_prompt_overlap": len(set().union(*[prompt_forms(r["prompt"]) for r in idx_rows]) & heldout_forms),
        "index_vs_heldout_id_overlap": len((({r.get("id") for r in idx_rows} | set(doc2src.values())) & heldout_ids) if doc2src else ({r.get("id") for r in idx_rows} & heldout_ids)),
        "test_vs_trainval_prompt_overlap": len(set().union(*[prompt_forms(r["prompt"]) for r in raw["test"]]) & tv_forms),
    }
    stats["verification"] = ver

    # token budget stats for RAG k/char choices (if tokenizer available)
    if args.tokenizer and os.path.exists(args.tokenizer):
        from tokenizer import ByteBPE
        tok = ByteBPE.load(args.tokenizer)
        budget = []
        for split_name in ("val", "test"):
            for task_grp, tasks in (("identity", ("identity", "dialogue")), ("ir", ("ir",)), ("code", ("code",))):
                rows = [r for r in raw[split_name] if r["task"] in tasks]
                for k, c in ((2, 450), (2, 600), (3, 600), (3, 900), (5, 1200)):
                    lens = []
                    for r in rows[:80]:
                        p = rag.build_aug_prompt(r["prompt"], r.get("hits") or [], k, c)
                        lens.append(len(tok.encode_ids(p)))
                    if lens:
                        lens.sort()
                        budget.append({"split": split_name, "task": task_grp, "k": k, "chars": c,
                                       "n": len(lens), "mean_prompt_tokens": round(sum(lens) / len(lens), 1),
                                       "p50": lens[len(lens) // 2], "p90": lens[int(len(lens) * 0.9)],
                                       "max": max(lens), "over_384": sum(1 for x in lens if x > 384)})
        stats["token_budget"] = budget

    with open(os.path.join(args.out_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print("SPLITS", json.dumps(stats["splits"], ensure_ascii=False))
    print("INDEX", json.dumps({k: stats["index"][k] for k in ("path", "sha256", "corpus_docs", "docs_by_origin", "docs_by_task")}, ensure_ascii=False))
    print("DROPS", json.dumps(stats["drops"], ensure_ascii=False))
    print("VERIFY", json.dumps(ver, ensure_ascii=False))
    if any(v > 0 for v in ver.values()):
        print("[guard][FAIL] held-out overlap")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
