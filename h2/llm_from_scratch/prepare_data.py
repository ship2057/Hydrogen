# SPDX-License-Identifier: AGPL-3.0-or-later
"""Merge synthetic bootstrap data with data-agent teacher rows into train/val/test JSONL.

- Reads <synth-dir>/{train,val,test}.jsonl (our datagen.py output).
- Reads <teacher-dir>/teacher_{train,val,test}.jsonl when present:
  fields {id, task, prompt, teacher_response, meta, split}. Normalization:
    identity/dialogue/ir -> kept (task as-is); response = teacher_response.
    code -> kept; meta.kind (completion|patch|routing) preserved.
    image_condition -> mapped to task=ir, intent=image_gen when teacher_response parses as IR JSON.
    memory / long_context / anything else -> skipped (out of scope for the tiny LLM).
- Enforces/records prompt-level disjointness of test vs train+val (teacher test rows whose
  prompt appears in train/val are dropped; synth templates are split-disjoint by design).
- Writes merged train/val/test.jsonl + stats.json.
"""
import argparse
import hashlib
import json
import os
import re
from collections import Counter

TASKS_KEEP = {"identity", "dialogue", "ir", "code"}
IR_WRAP_PREFIX = "任务: 将意图转换为 Hypercube IR JSON\n输入: "
IR_WRAP_SUFFIX = "\nIR:\n"
# canonical (intent -> allowed step signatures): op -> required arg key set
CANONICAL_OPS = {
    "greet": {"reply": {"topic"}}, "identity": {"reply": {"topic"}},
    "capability": {"reply": {"topic"}}, "boundary": {"reply": {"topic"}},
    "code_sum": {"sum": {"xs"}}, "add": {"add": {"a", "b"}}, "mul": {"mul": {"a", "b"}},
    "fib": {"fib": {"n"}}, "fact": {"fact": {"n"}}, "rev": {"reverse": {"s"}},
    "palindrome": {"palindrome": {"s"}}, "clamp": {"clamp": {"x", "lo", "hi"}},
    "image_gen": {"generate_image": {"prompt", "condition"}},
    "memory_search": {"search": {"query"}}, "memory_summarize": {"summarize": {"text"}},
}


def fallback_ir_canonical(resp, intent_hint=None):
    """Strict canonical check for lead_fallback IR rows (generated before op alignment)."""
    try:
        obj = json.loads(resp.strip())
    except Exception:
        return False
    if not isinstance(obj, dict) or obj.get("ir") != "h2.ir.v0":
        return False
    intent = obj.get("intent")
    if intent not in CANONICAL_OPS:
        return False
    if intent_hint and intent_hint != intent:
        return False
    steps = obj.get("steps")
    if not isinstance(steps, list) or not steps:
        return False
    for st in steps:
        if not isinstance(st, dict):
            return False
        op = st.get("op")
        args = st.get("args")
        if op not in CANONICAL_OPS[intent] or not isinstance(args, dict):
            return False
        if set(args.keys()) != CANONICAL_OPS[intent][op]:
            return False
        if any(isinstance(v, str) and v.startswith("$") for v in args.values()):
            return False
        if intent in ("greet", "identity", "capability", "boundary") and args.get("topic") != intent:
            return False
    out = obj.get("output")
    if not isinstance(out, dict) or out.get("type") not in ("str", "int", "list", "dict") or not isinstance(out.get("desc"), str):
        return False
    return True


def _norm_ws(s):
    return " ".join((s or "").split())


def prompt_forms(p):
    """Idempotent prompt forms used by the eval/held-out guard.

    Returns the stripped raw prompt, its whitespace-collapsed form, the inner
    utterance if wrapped with W(u), and the W(u)-wrapped form if not. Two prompts
    collide if any of their forms are equal (so W-wrapped eval IR prompts cannot
    leak via plain training utterances and vice versa).
    """
    p = (p or "").strip()
    forms = {p, _norm_ws(p)}
    if p.startswith(IR_WRAP_PREFIX):
        inner = p[len(IR_WRAP_PREFIX):]
        if inner.endswith(IR_WRAP_SUFFIX):
            inner = inner[:-len(IR_WRAP_SUFFIX)]
        forms |= {inner.strip(), _norm_ws(inner)}
    else:
        w = wrap_ir_prompt(p)
        forms |= {w, _norm_ws(w)}
    return {f for f in forms if f}


def sha256_file(path):
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wrap_ir_prompt(u):
    return IR_WRAP_PREFIX + u + IR_WRAP_SUFFIX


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


def norm_synth(ex, split):
    meta = dict(ex.get("meta") or {})
    meta.setdefault("source", "synth")
    return {
        "id": ex.get("id"), "task": ex.get("task"), "intent": ex.get("intent"),
        "prompt": ex.get("prompt", ""), "response": ex.get("response", ""),
        "meta": meta, "split": split, "origin": "synth",
    }


def norm_teacher(ex, split, origin="teacher"):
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
        # only keep if it is a clean IR JSON; treat as ir/image_gen
        try:
            obj = json.loads(resp.strip())
            if isinstance(obj, dict) and obj.get("ir") == "h2.ir.v0" and obj.get("intent") == "image_gen":
                task = "ir"
                meta["intent"] = "image_gen"
                meta["expected_intent"] = "image_gen"
                meta["source_teacher_task"] = "image_condition"
            else:
                return None, "image_condition_non_ir"
        except Exception:
            return None, "image_condition_non_ir"
    if task not in TASKS_KEEP:
        return None, "task_" + str(task)
    intent = ex.get("intent") or meta.get("intent")
    if task == "ir" and not intent:
        intent = meta.get("expected_intent")
        if not intent:
            try:
                intent = json.loads(resp.strip()).get("intent")
            except Exception:
                intent = None
    meta["source"] = origin
    meta.setdefault("teacher_id", ex.get("id"))
    if origin == "fallback":
        # lead_fallback was generated before the canonical op alignment: keep only
        # identity rows, canonical IR rows, and code rows that define a function.
        if task == "ir" and not fallback_ir_canonical(resp):
            return None, "fallback_ir_noncanonical"
        if task == "dialogue" and not fallback_ir_canonical(resp):
            return None, "fallback_dialogue_noncanonical"
        if task == "code" and not (resp.lstrip().startswith("def ") or resp.lstrip().startswith("class ")):
            return None, "fallback_code_nondef"
    if task == "code":
        # code_train_synth rows carry kind/entrypoint/signature at top level
        if ex.get("kind") and not meta.get("kind"):
            meta["kind"] = ex["kind"]
        if ex.get("entrypoint") and not meta.get("entrypoint"):
            meta["entrypoint"] = ex["entrypoint"]
        if ex.get("signature") and not meta.get("signature"):
            meta["signature"] = ex["signature"]
        if ex.get("tests") is not None and "tests" not in meta:
            meta["tests"] = ex["tests"]
    if task == "ir" and not prompt.startswith(IR_WRAP_PREFIX):
        # canonical IR task wrapper (see SPEC.md); identity/dialogue prompts stay plain
        meta["utterance"] = prompt
        prompt = wrap_ir_prompt(prompt)
    return {
        "id": ex.get("id"), "task": task, "intent": intent,
        "prompt": prompt, "response": resp, "meta": meta, "split": split,
        "origin": origin,
    }, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth-dir", default="data_synth")
    ap.add_argument("--teacher-dir", default="/ship-ai/Hydrogen/h2/data")
    ap.add_argument("--out-dir", default="data_llm")
    ap.add_argument("--no-synth", action="store_true")
    ap.add_argument("--no-teacher", action="store_true")
    ap.add_argument("--max-teacher-per-task", type=int, default=0, help="0 = no cap (per split, per teacher task)")
    ap.add_argument("--lead-fallback", default="/ship-ai/Hydrogen/h2/data/lead_fallback/lead_fallback.jsonl")
    ap.add_argument("--no-fallback", action="store_true")
    ap.add_argument("--code-train-synth", default="/ship-ai/Hydrogen/h2/data/code_train_synth.jsonl")
    ap.add_argument("--no-code-train-synth", action="store_true")
    ap.add_argument("--strict-guard", action="store_true", help="exit non-zero if any held-out overlap remains")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    stats = {"splits": {}, "teacher_skipped": {}, "leakage": {}, "guard_dropped_examples": []}
    splits = {}
    fallback_by_split = {"train": [], "val": [], "test": []}
    if not args.no_teacher and not args.no_fallback and os.path.exists(args.lead_fallback):
        for ex in load_jsonl(args.lead_fallback):
            sp = ex.get("split", "train")
            if sp not in fallback_by_split:
                sp = "train"
            fallback_by_split[sp].append(ex)
    stats["lead_fallback_rows"] = {k: len(v) for k, v in fallback_by_split.items()}

    # ---- explicit held-out / eval guard (frozen data/eval + teacher_test/val) ----
    eval_dir = os.path.join(args.teacher_dir, "eval")
    guard = {"eval_ids": set(), "eval_forms": set(), "teacher_test_ids": set(),
             "teacher_test_forms": set(), "teacher_val_ids": set(), "teacher_val_forms": set()}
    guard_files = {}

    def add_eval_file(path, label):
        rows = load_jsonl(path)
        for r in rows:
            if r.get("id"):
                guard["eval_ids"].add(r["id"])
            guard["eval_forms"] |= prompt_forms(r.get("prompt", ""))
        guard_files[label] = {"n": len(rows), "sha256": sha256_file(path)}

    if not args.no_teacher:
        for fn in ("identity_eval.jsonl", "ir_eval.jsonl"):
            p = os.path.join(eval_dir, fn)
            if os.path.exists(p):
                add_eval_file(p, fn)
        ce_path = os.path.join(args.teacher_dir, "code_eval_tasks.jsonl")
        if os.path.exists(ce_path):
            add_eval_file(ce_path, "code_eval_tasks.jsonl")
        for r in load_jsonl(os.path.join(args.teacher_dir, "teacher_test.jsonl")):
            if r.get("id"):
                guard["teacher_test_ids"].add(r["id"])
            guard["teacher_test_forms"] |= prompt_forms(r.get("prompt", ""))
        for r in load_jsonl(os.path.join(args.teacher_dir, "teacher_val.jsonl")):
            if r.get("id"):
                guard["teacher_val_ids"].add(r["id"])
            guard["teacher_val_forms"] |= prompt_forms(r.get("prompt", ""))
    stats["eval_guard_files"] = guard_files
    stats["guard_sizes"] = {k: len(v) for k, v in guard.items()}
    # record input hashes before the build (verified again after writing outputs)
    input_paths = {
        "teacher_train": os.path.join(args.teacher_dir, "teacher_train.jsonl"),
        "teacher_val": os.path.join(args.teacher_dir, "teacher_val.jsonl"),
        "teacher_test": os.path.join(args.teacher_dir, "teacher_test.jsonl"),
        "lead_fallback": args.lead_fallback,
        "code_train_synth": args.code_train_synth,
        "code_eval_tasks": os.path.join(args.teacher_dir, "code_eval_tasks.jsonl"),
        "identity_eval": os.path.join(eval_dir, "identity_eval.jsonl"),
        "ir_eval": os.path.join(eval_dir, "ir_eval.jsonl"),
    }
    for sp in ("train", "val", "test"):
        input_paths["synth_" + sp] = os.path.join(args.synth_dir, sp + ".jsonl")
    stats["input_sha256_before"] = {k: sha256_file(p) for k, p in input_paths.items()}

    for split in ("train", "val", "test"):
        exs = []
        synth = [] if args.no_synth else load_jsonl(os.path.join(args.synth_dir, split + ".jsonl"))
        for ex in synth:
            exs.append(norm_synth(ex, split))
        skipped = Counter()
        teacher = [] if args.no_teacher else load_jsonl(os.path.join(args.teacher_dir, "teacher_%s.jsonl" % split))
        kept_teacher = []
        for ex in teacher:
            t, why = norm_teacher(ex, split, "teacher")
            if t is None:
                skipped[why] += 1
                continue
            kept_teacher.append(t)
        for ex in fallback_by_split[split]:
            t, why = norm_teacher(ex, split, "fallback")
            if t is None:
                skipped[why] += 1
                continue
            kept_teacher.append(t)
        if split == "train" and not args.no_code_train_synth and os.path.exists(args.code_train_synth):
            for ex in load_jsonl(args.code_train_synth):
                ex = dict(ex)
                if not ex.get("task"):
                    ex["task"] = "code"
                t, why = norm_teacher(ex, split, "code_synth")
                if t is None:
                    skipped["code_synth_" + why] += 1
                    continue
                t["origin"] = "code_synth"
                (t.get("meta") or {})["source"] = "code_synth"
                kept_teacher.append(t)
        if len(kept_teacher) > 0:
            # per-task cap if requested
            if args.max_teacher_per_task and args.max_teacher_per_task > 0:
                cnt = Counter()
                capped = []
                for t in kept_teacher:
                    k = t["task"] + ":" + str((t.get("meta") or {}).get("kind", ""))
                    if cnt[k] >= args.max_teacher_per_task:
                        skipped["cap_" + k] += 1
                        continue
                    cnt[k] += 1
                    capped.append(t)
                kept_teacher = capped
        exs += kept_teacher
        # guard: remove any row whose id/prompt collides with frozen eval / held-out sets
        if split in ("train", "val"):
            blocked_forms = guard["eval_forms"] | guard["teacher_test_forms"]
            blocked_ids = guard["eval_ids"] | guard["teacher_test_ids"]
            if split == "train":
                blocked_forms = blocked_forms | guard["teacher_val_forms"]
                blocked_ids = blocked_ids | guard["teacher_val_ids"]
        else:
            blocked_forms, blocked_ids = set(), set()
        if blocked_forms or blocked_ids:
            kept_guard = []
            for ex in exs:
                reason = None
                if ex.get("id") in blocked_ids:
                    reason = "guard_id"
                elif prompt_forms(ex["prompt"]) & blocked_forms:
                    reason = "guard_prompt"
                if reason:
                    skipped[reason] += 1
                    if len(stats["guard_dropped_examples"]) < 60:
                        stats["guard_dropped_examples"].append({
                            "split": split, "reason": reason, "origin": ex["origin"], "task": ex["task"],
                            "id": ex.get("id"), "prompt": ex["prompt"][:100]})
                    continue
                kept_guard.append(ex)
            exs = kept_guard
        # dedup identical (task, prompt, response)
        seen = set()
        ded = []
        for ex in exs:
            k = (ex["task"], ex["prompt"], ex["response"])
            if k in seen:
                skipped["dedup"] += 1
                continue
            seen.add(k)
            ded.append(ex)
        splits[split] = ded
        by_task = Counter(e["task"] for e in ded)
        by_origin = Counter(e["origin"] for e in ded)
        by_task_origin = Counter(e["origin"] + ":" + e["task"] for e in ded)
        stats["splits"][split] = {
            "total": len(ded), "by_task": dict(by_task), "by_origin": dict(by_origin),
            "by_origin_task": dict(by_task_origin),
            "synth_n": len(synth), "teacher_n": len(teacher),
            "teacher_kept": sum(1 for e in ded if e["origin"] == "teacher"),
            "fallback_kept": sum(1 for e in ded if e["origin"] == "fallback"),
            "code_synth_kept": sum(1 for e in ded if e["origin"] == "code_synth"),
        }
        stats["teacher_skipped"][split] = dict(skipped)

    # test leakage guard: drop any test row whose prompt forms or id collide with train/val
    def _all_forms(rows):
        s = set()
        for e in rows:
            s |= prompt_forms(e["prompt"])
        return s

    trainval_forms = _all_forms(splits["train"] + splits["val"])
    trainval_ids = {e.get("id") for e in splits["train"] + splits["val"] if e.get("id")}
    dropped = []
    clean_test = []
    for e in splits["test"]:
        if e.get("id") in trainval_ids or (prompt_forms(e["prompt"]) & trainval_forms):
            dropped.append((e["origin"], e["task"], e.get("id")))
            continue
        clean_test.append(e)
    splits["test"] = clean_test
    stats["leakage"] = {"test_dropped_trainval_overlap": len(dropped), "test_dropped_examples": dropped[:20]}
    print("leakage:", json.dumps(stats["leakage"], ensure_ascii=False))
    # refresh test split counts after the post-guard test filter
    _bt = Counter(e["task"] for e in clean_test)
    _bo = Counter(e["origin"] for e in clean_test)
    _bto = Counter(e["origin"] + ":" + e["task"] for e in clean_test)
    stats["splits"]["test"].update({"total": len(clean_test), "by_task": dict(_bt), "by_origin": dict(_bo),
                                   "by_origin_task": dict(_bto),
                                   "teacher_kept": sum(1 for e in clean_test if e["origin"] == "teacher")})

    # ---- post-build verification (must be all zero) ----
    heldout_forms = guard["eval_forms"] | guard["teacher_test_forms"] | guard["teacher_val_forms"]
    heldout_ids = guard["eval_ids"] | guard["teacher_test_ids"] | guard["teacher_val_ids"]
    kept_trainval = splits["train"] + splits["val"]
    train_forms = _all_forms(splits["train"])
    val_forms = _all_forms(splits["val"])
    train_ids = {e.get("id") for e in splits["train"] if e.get("id")}
    val_ids = {e.get("id") for e in splits["val"] if e.get("id")}
    eval_tt_forms = guard["eval_forms"] | guard["teacher_test_forms"]
    eval_tt_ids = guard["eval_ids"] | guard["teacher_test_ids"]
    ver = {
        "train_vs_eval_test_val_prompt_overlap": len(train_forms & heldout_forms),
        "train_vs_eval_test_val_id_overlap": len(train_ids & heldout_ids),
        "val_vs_eval_test_prompt_overlap": len(val_forms & eval_tt_forms),
        "val_vs_eval_test_id_overlap": len(val_ids & eval_tt_ids),
        "test_vs_trainval_prompt_overlap": len(_all_forms(splits["test"]) & trainval_forms),
        "test_vs_trainval_id_overlap": len({e.get("id") for e in splits["test"] if e.get("id")} & trainval_ids),
    }
    stats["verification"] = ver

    for split in ("train", "val", "test"):
        path = os.path.join(args.out_dir, split + ".jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for ex in splits[split]:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        print(split, json.dumps(stats["splits"][split], ensure_ascii=False), "skipped:", dict(stats["teacher_skipped"][split]), flush=True)
    with open(os.path.join(args.out_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    # input hashes after build (detect data changing under us) + output hashes
    after = {k: sha256_file(p) for k, p in input_paths.items()}
    changed = [k for k in after if after[k] != stats["input_sha256_before"].get(k)]
    stats["input_sha256_after"] = after
    stats["inputs_changed_during_build"] = changed
    stats["output_sha256"] = {sp: sha256_file(os.path.join(args.out_dir, sp + ".jsonl")) for sp in ("train", "val", "test")}
    with open(os.path.join(args.out_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print("[guard] verification:", json.dumps(ver, ensure_ascii=False), "inputs_changed:", changed)
    bad = any(v > 0 for v in ver.values()) or bool(changed)
    if bad:
        print("[guard][FAIL] held-out overlap or input mutation detected")
        if args.strict_guard:
            raise SystemExit(2)
    else:
        print("[guard][PASS] 0 held-out overlaps; inputs stable during build")


if __name__ == "__main__":
    main()
