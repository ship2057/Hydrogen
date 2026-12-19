#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""H2-hotfix parity harness: Go h2cli vs llm_train/infer_ref.py, with RAG on/off.

Model parity: for each prompt row, Go generates with (-mem-index K C) or plain; Python reference
recomputes greedy generation + per-position logits on the SAME prompt token ids (Go's prompt_token_ids,
optionally cross-checked against encode(augmented_prompt) / precomputed RAG prompt).
RAG prompt parity: if --rag-prompts <jsonl> (rows with id + rag_prompt/augmented_prompt) is given,
Go's augmented_prompt string is compared byte-for-byte against the reference prompt.
Writes parity_summary.csv/json + parity_tokens.jsonl into --out-dir (prefixed if --prefix).
"""
import argparse, csv, hashlib, json, os, subprocess, sys, tempfile

PROMPTS = [
    ("p1_zh_identity", "你是谁"),
    ("p2_en_identity", "Introduce yourself"),
    ("p3_zh_capability", "你能做什么？"),
    ("p4_zh_dialogue", "你好"),
    ("p5_ir_greet", "任务: 将意图转换为 Hypercube IR JSON\n输入: 嗨，在吗\nIR:\n"),
    ("p6_ir_add", "任务: 将意图转换为 Hypercube IR JSON\n输入: 把 12 和 30 相加\nIR:\n"),
    ("p7_code_add", "根据 IR 补全 Python 函数，只输出函数代码，不要解释。\nIR:\n{\"ir\":\"h2.ir.v0\",\"intent\":\"code\",\"steps\":[{\"op\":\"code.generate\",\"args\":{\"task\":\"implement\",\"target\":\"add\",\"retrieval_keys\":[\"add\",\"sum\"],\"signature\":\"def add(a, b):\"}}],\"output\":{\"type\":\"str\",\"desc\":\"Python 函数代码\"}}\n要求:\n- 函数名为 add，仅使用 Python 标准库。\n- 返回 a 与 b 的和。\n签名: def add(a, b)"),
    ("p8_zh_image", "红色圆形在蓝色背景上"),
    ("p9_memory", "Which file defines the function QueueEncodeLease?"),
    ("p10_boundary", "你能联网吗？"),
]

def shaf(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h2cli", required=True)
    ap.add_argument("--models", required=True, help="comma-separated .h2m paths")
    ap.add_argument("--ref-dir", required=True, help="dir with infer_ref.py (h2-hotfixed/llm_train)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix", default="", help="prefix for output files (e.g. hotfix_)")
    ap.add_argument("--mem-index", default="", help="RAG index (.h2mi); empty/--no-rag => plain prompt parity")
    ap.add_argument("--no-rag", action="store_true")
    ap.add_argument("--rag-k", type=int, default=5)
    ap.add_argument("--rag-c", type=int, default=1200)
    ap.add_argument("--rag-mode", default="auto")
    ap.add_argument("--rag-prompts", default="", help="jsonl with id + augmented_prompt/rag_prompt (reference RAG prompt)")
    ap.add_argument("--prompts-jsonl", default="")
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--tolerance", type=float, default=1e-2)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--no-repeat-ngram", type=int, default=0)
    ap.add_argument("--stop-strings", default="")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    sys.path.insert(0, os.path.abspath(a.ref_dir))
    import torch
    import infer_ref
    prompts = PROMPTS
    if a.prompts_jsonl:
        prompts = []
        for i, ln in enumerate(open(a.prompts_jsonl, encoding="utf-8")):
            ln = ln.strip()
            if ln:
                r = json.loads(ln)
                prompts.append((r.get("id", "row_%d" % i), r.get("prompt", r.get("text", ""))))
    ref_rag = {}
    if a.rag_prompts:
        for ln in open(a.rag_prompts, encoding="utf-8"):
            ln = ln.strip()
            if ln:
                r = json.loads(ln)
                rp = r.get("augmented_prompt") or r.get("rag_prompt") or r.get("prompt_augmented") or ""
                if rp:
                    ref_rag[str(r.get("id"))] = rp
    use_rag = bool(a.mem_index) and not a.no_rag
    model_paths = [m.strip() for m in a.models.split(",") if m.strip()]
    tok_rows = []
    summary_rows = []
    for mp in model_paths:
        tag = os.path.splitext(os.path.basename(mp))[0]
        manifest, tok, model = infer_ref.load_model(mp, device=a.device)
        model_sha = shaf(mp)
        with tempfile.TemporaryDirectory() as td:
            inp = os.path.join(td, "in.jsonl"); outp = os.path.join(td, "go.jsonl"); bsum = os.path.join(td, "sum.json")
            with open(inp, "w", encoding="utf-8") as f:
                for pid, p in prompts:
                    f.write(json.dumps({"id": pid, "prompt": p}, ensure_ascii=False) + "\n")
            cmd = [a.h2cli, "-llm-model", mp, "-in", inp, "-jsonl-out", outp, "-max-new", str(a.max_new),
                   "-threads", "1", "-logits", "-logits-all", "-batch-summary", bsum]
            if use_rag:
                cmd += ["-mem-index", a.mem_index, "-context-hits", str(a.rag_k), "-context-chars", str(a.rag_c), "-mem-mode", a.rag_mode]
            stops = []
            if a.stop_strings:
                try:
                    stops = json.loads(a.stop_strings) if a.stop_strings.strip().startswith("[") else [x for x in a.stop_strings.split(",") if x]
                except Exception:
                    stops = [x for x in a.stop_strings.split(",") if x]
            if a.repetition_penalty != 1.0:
                cmd += ["-repetition-penalty", str(a.repetition_penalty)]
            if a.no_repeat_ngram:
                cmd += ["-no-repeat-ngram", str(a.no_repeat_ngram)]
            if stops:
                cmd += ["-stop-strings", json.dumps(stops, ensure_ascii=False)]
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=3600)
            if r.returncode != 0:
                print("h2cli batch failed for", mp, r.returncode, r.stdout.decode()[-500:], r.stderr.decode()[-300:], flush=True)
                continue
            go_rows = [json.loads(l) for l in open(outp, encoding="utf-8") if l.strip()]
        n = min(len(prompts), len(go_rows))
        n_arg = n_ids = n_gen = n_rag = n_rag_ref = 0
        max_diff = 0.0
        for i in range(n):
            pid, p = prompts[i]
            row = go_rows[i]
            aug = row.get("augmented_prompt") or p
            ids = row["prompt_token_ids"]
            # tokenizer parity: encode(augmented) + SPEC §7 truncation must equal Go prompt_token_ids
            py_ids = [tok.bos_id] + tok.encode_ids(aug)
            budget = model.max_seq - 128
            if budget > 0 and len(py_ids) > budget:
                py_ids = [tok.bos_id] + py_ids[-(budget - 1):]
            ids_eq = py_ids == ids
            # RAG prompt parity vs precomputed reference
            rag_eq = True
            if ref_rag and pid in ref_rag:
                rag_eq = (aug == ref_rag[pid])
                n_rag_ref += 1
            if use_rag:
                n_rag += 1
                if not rag_eq:
                    rag_eq = False
            gen_ref = model.generate([ids], max_new=a.max_new, greedy=True, tok=tok,
                                     repetition_penalty=a.repetition_penalty, no_repeat_ngram_size=a.no_repeat_ngram,
                                     stop_strings=stops if stops else None)[0]
            full = torch.tensor([ids + gen_ref], dtype=torch.long)
            mask = torch.ones((1, full.shape[1]), dtype=torch.float32)
            with torch.no_grad():
                logits_ref = model.forward_full(full, mask)[0]
            L = len(ids)
            go_ids = row["prompt_token_ids"]; go_gen = row["tokens"]
            go_pl = row.get("prompt_logits") or []; go_sl = row.get("step_logits") or []
            d_prompt = d_step = 0.0
            arg_ok = True
            for pos in range(L):
                if pos < len(go_pl):
                    gr = go_pl[pos]; pr = logits_ref[pos].tolist()
                    d_prompt = max(d_prompt, max(abs(x - y) for x, y in zip(gr, pr)))
                    if int(max(range(len(pr)), key=lambda k: pr[k])) != int(max(range(len(gr)), key=lambda k: gr[k])):
                        arg_ok = False
            for k in range(len(gen_ref)):
                pos = L - 1 + k
                if k < len(go_sl) and pos < logits_ref.shape[0]:
                    gr = go_sl[k]; pr = logits_ref[pos].tolist()
                    d_step = max(d_step, max(abs(x - y) for x, y in zip(gr, pr)))
                    if int(max(range(len(pr)), key=lambda k2: pr[k2])) != int(max(range(len(gr)), key=lambda k2: gr[k2])):
                        arg_ok = False
            md = max(d_prompt, d_step)
            max_diff = max(max_diff, md)
            gen_eq = go_gen == gen_ref
            if arg_ok: n_arg += 1
            if ids_eq: n_ids += 1
            if gen_eq: n_gen += 1
            if ref_rag and pid in ref_rag and rag_eq: n_rag += 0  # counted separately
            ok = ids_eq and gen_eq and arg_ok and md <= a.tolerance and rag_eq
            tok_rows.append({
                "model": os.path.basename(mp), "variant": manifest.get("variant", ""), "model_file_sha256": model_sha,
                "prompt_id": pid, "prompt": p, "rag_on": bool(use_rag), "rag_index": a.mem_index if use_rag else "",
                "rag_index_sha256": shaf(a.mem_index) if use_rag and os.path.isfile(a.mem_index) else "",
                "rag_k": a.rag_k if use_rag else 0, "rag_c": a.rag_c if use_rag else 0,
                "augmented_prompt": aug, "augmented_prompt_sha256": hashlib.sha256(aug.encode("utf-8")).hexdigest(),
                "rag_prompt_equal_ref": rag_eq,
                "prompt_token_ids": ids, "go_gen_ids": go_gen, "python_gen_ids": gen_ref,
                "argmax_match": arg_ok, "prompt_ids_equal": ids_eq, "generated_equal": gen_eq,
                "max_abs_logit_diff": md, "max_abs_prompt_logit_diff": d_prompt, "max_abs_step_logit_diff": d_step,
                "n_prompt": L, "n_gen": len(gen_ref), "go_text": row.get("text", ""), "python_text": tok.decode(gen_ref),
                "retrieved_top5": [{"doc_id": h.get("doc_id"), "path": h.get("path"), "score": h.get("score")} for h in ((row.get("retrieval") or {}).get("hits") or [])[:5]],
                "tolerance": a.tolerance, "ok": ok,
            })
            print(f"  [{tag}] {pid}: ids_eq={ids_eq} gen_eq={gen_eq} argmax={arg_ok} rag_eq={rag_eq} n_gen={len(gen_ref)} max|d|={md:.3e} -> {'PASS' if ok else 'FAIL'}", flush=True)
        n_rag_ref_ok = sum(1 for r in tok_rows if r["model"] == os.path.basename(mp) and ref_rag and r["prompt_id"] in ref_rag and r["rag_prompt_equal_ref"])
        pct = lambda x, d: round(100.0 * x / max(1, d), 2)
        all_ok = n == len(prompts) and n_arg == n and n_ids == n and n_gen == n and max_diff <= a.tolerance and n_rag_ref_ok == n_rag_ref
        variant = manifest.get("variant", "")
        note = "RAG on (K=%d C=%d mode=%s)" % (a.rag_k, a.rag_c, a.rag_mode) if use_rag else "RAG off (plain prompt)"
        if manifest.get("config", {}).get("use_refiner"):
            note += "; refiner T=%s routing=%s" % (manifest["config"].get("refiner_steps"), manifest["config"].get("refiner_routing"))
        if ref_rag:
            note += "; RAG prompt ref exact %d/%d" % (n_rag_ref_ok, n_rag_ref)
        summary_rows.append({
            "model": os.path.basename(mp), "variant": variant, "file_sha256": model_sha,
            "weights_sha256": manifest.get("weights_sha256", ""), "params": manifest.get("params"),
            "use_refiner": bool(manifest.get("config", {}).get("use_refiner")),
            "rag_on": bool(use_rag), "rag_index": os.path.basename(a.mem_index) if use_rag else "",
            "rag_index_sha256": shaf(a.mem_index) if use_rag and os.path.isfile(a.mem_index) else "",
            "rag_k": a.rag_k if use_rag else 0, "rag_c": a.rag_c if use_rag else 0,
            "n_prompts": n, "max_new": a.max_new, "tolerance": a.tolerance,
            "prompt_ids_exact_pct": pct(n_ids, n), "gen_exact_pct": pct(n_gen, n),
            "argmax_match_pct": pct(n_arg, n), "max_abs_logit_diff": max_diff,
            "rag_prompt_exact_pct": pct(n_rag_ref_ok, n_rag_ref) if n_rag_ref else "",
            "repetition_penalty": a.repetition_penalty, "no_repeat_ngram": a.no_repeat_ngram, "stop_strings": a.stop_strings,
            "status": "PASS" if all_ok else "FAIL", "note": note,
        })
        print(f"== {tag}: PASS={all_ok} ids={pct(n_ids,n)}% gen={pct(n_gen,n)}% argmax={pct(n_arg,n)}% max|d|={max_diff:.3e} rag_ref={n_rag_ref_ok}/{n_rag_ref} (tol {a.tolerance})", flush=True)
        prompts = [(pid, p) for pid, p in prompts]  # keep
    pre = a.prefix
    tp = os.path.join(a.out_dir, pre + "parity_tokens.jsonl")
    with open(tp, "w", encoding="utf-8") as f:
        for r in tok_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cols = ["model", "variant", "file_sha256", "weights_sha256", "params", "use_refiner", "rag_on", "rag_index", "rag_index_sha256",
            "rag_k", "rag_c", "n_prompts", "max_new", "tolerance", "prompt_ids_exact_pct", "gen_exact_pct", "argmax_match_pct",
            "max_abs_logit_diff", "rag_prompt_exact_pct", "status", "note"]
    with open(os.path.join(a.out_dir, pre + "parity_summary.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader()
        for r in summary_rows: w.writerow(r)
    overall = "PASS" if summary_rows and all(r["status"] == "PASS" for r in summary_rows) else "FAIL"
    js = {"ok": overall == "PASS", "schema": "hydrogen_h2_hotfix_parity_v1", "tolerance": a.tolerance,
          "rag_on": bool(use_rag), "rag_index": a.mem_index if use_rag else "", "rag_k": a.rag_k, "rag_c": a.rag_c, "rag_mode": a.rag_mode,
          "n_models": len(summary_rows), "n_prompts": len(prompts), "max_new": a.max_new, "overall": overall,
          "models": summary_rows, "tokens_jsonl": tp}
    with open(os.path.join(a.out_dir, pre + "parity_summary.json"), "w", encoding="utf-8") as f:
        json.dump(js, f, indent=2, ensure_ascii=False)
    print("PARITY", overall, "->", os.path.join(a.out_dir, pre + "parity_summary.json"))
    sys.exit(0 if overall == "PASS" else 1)

if __name__ == "__main__":
    main()
