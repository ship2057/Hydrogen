#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Go runtime parity harness: h2cli (Go) vs llm_from_scratch/infer_ref.py (Python reference).

For each .h2m model and fixed prompt set:
  - prompt token ids (tokenizer parity)
  - greedy generated token ids (decode parity; stop at EOS)
  - per-position next-token logits (prompt positions + generated steps): argmax match + max|dlogit|
Writes:
  results/runtime/parity_tokens.jsonl   one row per (model, prompt)
  results/runtime/parity_summary.csv    one row per model (eval-agent schema)
  results/runtime/parity_summary.json   aggregate (tolerance PASS/FAIL)
Usage:
  python3 scripts/parity.py --h2cli bin/h2cli-linux-amd64 \
      --models ../models/tinyllm_base.h2m,../models/tinyllm_hc.h2m \
      --ref-dir ../llm_from_scratch --out-dir ../results/runtime \
      [--max-new 32] [--tolerance 1e-2] [--prompts-jsonl prompts.jsonl] [--device cpu]
"""
import argparse, csv, json, os, subprocess, sys, tempfile

PROMPTS = [
    ("p1_zh_hello", "你好"),
    ("p2_zh_identity", "你是谁？"),
    ("p3_zh_add", "把 12 和 30 相加，只输出结果。"),
    ("p4_zh_fib", "计算第 10 个斐波那契数。"),
    ("p5_en_symbol", "Which file defines the function resolver_bravo_validate?"),
    ("p6_zh_image", "红色圆形在蓝色背景上"),
    ("p7_en_image", "Could you draw a red circle on a blue background?"),
    ("p8_code", "def add(a, b):\n    return a + b\n解释这段代码。"),
    ("p9_ir", '补全函数。IR: {"ir":"h2.ir.v0","intent":"code","steps":[{"op":"code.generate","args":{"task":"implement","target":"add"}}],"output":{"type":"str","desc":"Python 函数代码"}}'),
    ("p10_en_identity", "Can you access the internet?"),
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h2cli", required=True)
    ap.add_argument("--models", required=True, help="comma-separated .h2m paths")
    ap.add_argument("--ref-dir", default="../llm_from_scratch")
    ap.add_argument("--out-dir", default="../results/runtime")
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--tolerance", type=float, default=1e-2)
    ap.add_argument("--prompts-jsonl", default="")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    sys.path.insert(0, os.path.abspath(args.ref_dir))
    import torch
    import infer_ref

    prompts = PROMPTS
    if args.prompts_jsonl:
        prompts = []
        for i, ln in enumerate(open(args.prompts_jsonl, encoding="utf-8")):
            ln = ln.strip()
            if not ln:
                continue
            r = json.loads(ln)
            prompts.append((r.get("id", "row_%d" % i), r.get("prompt", r.get("text", ""))))
    model_paths = [m.strip() for m in args.models.split(",") if m.strip()]
    tok_rows_path = os.path.join(args.out_dir, "parity_tokens.jsonl")
    summary_rows = []
    tok_rows = []
    for mp in model_paths:
        tag = os.path.splitext(os.path.basename(mp))[0]
        manifest, tok, model = infer_ref.load_model(mp, device=args.device)
        model_file_sha = __import__("hashlib").sha256(open(mp, "rb").read()).hexdigest()
        # Both Go and this harness apply the SPEC §7 truncation policy: [BOS]+encode(prompt); if len >
        # max_seq-128, keep [BOS] + last (max_seq-128-1) tokens. All prompts remain usable.
        usable, skipped = list(prompts), []
        prompts = usable
        # Go batch generation
        with tempfile.TemporaryDirectory() as td:
            inp = os.path.join(td, "in.jsonl")
            outp = os.path.join(td, "go.jsonl")
            with open(inp, "w", encoding="utf-8") as f:
                for pid, p in prompts:
                    f.write(json.dumps({"id": pid, "prompt": p}, ensure_ascii=False) + "\n")
            cmd = [args.h2cli, "-llm-model", mp, "-in", inp, "-jsonl-out", outp, "-max-new", str(args.max_new),
                   "-logits", "-logits-all", "-batch-summary", os.path.join(td, "sum.json")]
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=3600)
            if r.returncode != 0:
                print("h2cli batch failed for", mp, r.returncode, r.stdout.decode()[-600:], r.stderr.decode()[-400:], flush=True)
                summary_rows.append({"model": mp, "variant": manifest.get("variant", ""), "file_sha256": model_file_sha,
                                     "weights_sha256": manifest.get("weights_sha256", ""), "n_prompts": 0, "max_new": args.max_new,
                                     "tolerance": args.tolerance, "argmax_match_pct": 0.0, "prompt_ids_exact_pct": 0.0,
                                     "gen_exact_pct": 0.0, "max_abs_logit_diff": -1.0, "status": "FAIL", "note": "h2cli batch failed"})
                continue
            go_rows = [json.loads(l) for l in open(outp, encoding="utf-8") if l.strip()]
            bsum = json.load(open(os.path.join(td, "sum.json"), encoding="utf-8"))
        n = min(len(prompts), len(go_rows))
        n_arg = n_ids = n_gen = 0
        max_diff_all = 0.0
        for i in range(n):
            pid, p = prompts[i]
            row = go_rows[i]
            ids = [tok.bos_id] + tok.encode_ids(p)
            budget = model.max_seq - 128
            if budget > 0 and len(ids) > budget:
                ids = [tok.bos_id] + ids[-(budget - 1):]
            gen_ref = model.generate([ids], max_new=args.max_new, greedy=True, tok=tok)[0]
            full = torch.tensor([ids + gen_ref], dtype=torch.long)
            mask = torch.ones((1, full.shape[1]), dtype=torch.float32)
            with torch.no_grad():
                logits_ref = model.forward_full(full, mask)[0]
            L = len(ids)
            go_ids = row["prompt_token_ids"]
            go_gen = row["tokens"]
            go_prompt_logits = row.get("prompt_logits") or []
            go_step_logits = row.get("step_logits") or []
            d_prompt = d_step = 0.0
            arg_ok = True
            for pos in range(L):
                if pos < len(go_prompt_logits):
                    gr = go_prompt_logits[pos]
                    pr = logits_ref[pos].tolist()
                    d_prompt = max(d_prompt, max(abs(a - b) for a, b in zip(gr, pr)))
                    if int(max(range(len(pr)), key=lambda k: pr[k])) != int(max(range(len(gr)), key=lambda k: gr[k])):
                        arg_ok = False
            for k in range(len(gen_ref)):
                pos = L - 1 + k
                if k < len(go_step_logits) and pos < logits_ref.shape[0]:
                    gr = go_step_logits[k]
                    pr = logits_ref[pos].tolist()
                    d_step = max(d_step, max(abs(a - b) for a, b in zip(gr, pr)))
                    if int(max(range(len(pr)), key=lambda k2: pr[k2])) != int(max(range(len(gr)), key=lambda k2: gr[k2])):
                        arg_ok = False
            md = max(d_prompt, d_step)
            max_diff_all = max(max_diff_all, md)
            ids_eq = go_ids == ids
            gen_eq = go_gen == gen_ref
            if arg_ok: n_arg += 1
            if ids_eq: n_ids += 1
            if gen_eq: n_gen += 1
            ok = ids_eq and gen_eq and arg_ok and md <= args.tolerance
            py_text = tok.decode(gen_ref)
            tok_rows.append({
                "model": os.path.basename(mp), "variant": manifest.get("variant", ""), "model_file_sha256": model_file_sha,
                "prompt_id": pid, "prompt": p,
                "python_token_ids": ids, "go_token_ids": go_ids,
                "python_gen_ids": gen_ref, "go_gen_ids": go_gen,
                "argmax_match": arg_ok, "prompt_ids_equal": ids_eq, "generated_equal": gen_eq,
                "max_abs_logit_diff": md, "max_abs_prompt_logit_diff": d_prompt, "max_abs_step_logit_diff": d_step,
                "n_prompt": L, "n_gen": len(gen_ref), "python_text": py_text, "go_text": row.get("text", ""),
                "tolerance": args.tolerance, "ok": ok,
            })
            print(f"  [{tag}] {pid}: ids_eq={ids_eq} gen_eq={gen_eq} argmax={arg_ok} n_gen={len(gen_ref)} max|d|={md:.3e} -> {'PASS' if ok else 'FAIL'}", flush=True)
        pct = lambda x: round(100.0 * x / max(1, n), 2)
        all_ok = n == len(prompts) and n_arg == n and n_ids == n and n_gen == n and max_diff_all <= args.tolerance
        note = ""
        if manifest.get("config", {}).get("use_refiner"):
            note = "hypercube refiner applied (routing=%s steps=%s)" % (manifest["config"].get("refiner_routing"), manifest["config"].get("refiner_steps"))
        summary_rows.append({
            "model": os.path.basename(mp), "variant": manifest.get("variant", ""), "file_sha256": model_file_sha,
            "weights_sha256": manifest.get("weights_sha256", ""), "params": manifest.get("params"),
            "use_refiner": bool(manifest.get("config", {}).get("use_refiner")),
            "prompt_format": "bos+encode(utf8); greedy; stop at eos; max_new=%d" % args.max_new,
            "n_prompts": n, "max_new": args.max_new, "tolerance": args.tolerance,
            "argmax_match_pct": pct(n_arg), "prompt_ids_exact_pct": pct(n_ids), "gen_exact_pct": pct(n_gen),
            "max_abs_logit_diff": max_diff_all, "status": "PASS" if all_ok else "FAIL", "note": note,
            "go_batch_ms_wall": bsum.get("ms_wall"),
        })
        print(f"== {tag}: PASS={all_ok} argmax={pct(n_arg)}% ids={pct(n_ids)}% gen={pct(n_gen)}% max|d|={max_diff_all:.3e} (tol {args.tolerance})", flush=True)
    with open(tok_rows_path, "w", encoding="utf-8") as f:
        for r in tok_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cols = ["model", "variant", "file_sha256", "weights_sha256", "params", "use_refiner", "prompt_format", "n_prompts", "max_new",
            "tolerance", "argmax_match_pct", "prompt_ids_exact_pct", "gen_exact_pct", "max_abs_logit_diff", "status", "note", "go_batch_ms_wall"]
    with open(os.path.join(args.out_dir, "parity_summary.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in summary_rows:
            w.writerow(r)
    overall = "PASS" if summary_rows and all(r["status"] == "PASS" for r in summary_rows) else "FAIL"
    js = {"ok": overall == "PASS", "schema": "hydrogen_h2_go_runtime_parity_v1", "tolerance": args.tolerance,
          "n_models": len(summary_rows), "n_prompts_per_model": len(prompts), "max_new": args.max_new,
          "overall": overall, "models": summary_rows, "tokens_jsonl": tok_rows_path}
    with open(os.path.join(args.out_dir, "parity_summary.json"), "w", encoding="utf-8") as f:
        json.dump(js, f, indent=2, ensure_ascii=False)
    print("PARITY", overall, "->", os.path.join(args.out_dir, "parity_summary.json"))
    sys.exit(0 if overall == "PASS" else 1)

if __name__ == "__main__":
    main()
