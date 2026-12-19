#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""End-to-end RAG prompt parity: Go h2cli (-mem-index K C) vs llm_train/rag.py + h2mem binary.
Compares hits (doc_id/score/snippet) and augmented_prompt byte-for-byte for identity/IR/code/boundary prompts."""
import argparse, json, os, subprocess, sys, tempfile
ap = argparse.ArgumentParser()
ap.add_argument("--h2cli", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--index", required=True)
ap.add_argument("--h2mem", required=True, help="h2mem binary (llm_train/bin/h2mem-linux-amd64)")
ap.add_argument("--ref-dir", required=True, help="llm_train dir (rag.py)")
ap.add_argument("--k", type=int, default=3)
ap.add_argument("--c", type=int, default=600)
ap.add_argument("--out", default="")
a = ap.parse_args()
sys.path.insert(0, os.path.abspath(a.ref_dir))
import rag
QS = [
    "你是谁", "Introduce yourself", "你好", "你能做什么？", "你能联网吗？",
    "任务: 将意图转换为 Hypercube IR JSON\n输入: 嗨，在吗\nIR:\n",
    "任务: 将意图转换为 Hypercube IR JSON\n输入: 把 12 和 30 相加\nIR:\n",
    "根据 IR 补全 Python 函数，只输出函数代码，不要解释。\nIR:\n{\"ir\":\"h2.ir.v0\",\"intent\":\"code\",\"steps\":[{\"op\":\"code.generate\",\"args\":{\"task\":\"implement\",\"target\":\"add\",\"signature\":\"def add(a, b):\"}}],\"output\":{\"type\":\"str\",\"desc\":\"Python 函数代码\"}}\n签名: def add(a, b)",
    "Which file defines the function QueueEncodeLease?",
]
with tempfile.TemporaryDirectory() as td:
    inp = os.path.join(td, "in.jsonl"); outp = os.path.join(td, "go.jsonl"); qf = os.path.join(td, "q.jsonl"); of = os.path.join(td, "qout.jsonl"); bsum = os.path.join(td, "sum.json")
    open(inp, "w", encoding="utf-8").write("\n".join(json.dumps({"id": "q%d" % i, "prompt": q}, ensure_ascii=False) for i, q in enumerate(QS)) + "\n")
    r = subprocess.run([a.h2cli, "-llm-model", a.model, "-in", inp, "-jsonl-out", outp, "-mem-index", a.index,
                        "-context-hits", str(a.k), "-context-chars", str(a.c), "-max-new", "4", "-threads", "1", "-batch-summary", bsum],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0:
        print("h2cli failed", r.returncode, r.stderr.decode()[-300:]); sys.exit(1)
    go = [json.loads(l) for l in open(outp, encoding="utf-8") if l.strip()]
    open(qf, "w", encoding="utf-8").write("\n".join(json.dumps({"qid": "q%d" % i, "query": q}, ensure_ascii=False) for i, q in enumerate(QS)) + "\n")
    subprocess.run([a.h2mem, "-index", a.index, "-queries", qf, "-out", of, "-topk", str(a.k), "-mode", "auto", "-json"], check=True, stdout=subprocess.DEVNULL)
    hits = {json.loads(l)["qid"]: json.loads(l).get("hits") or [] for l in open(of, encoding="utf-8") if l.strip()}
ok = True
rows = []
for i, (q, g) in enumerate(zip(QS, go)):
    h = hits["q%d" % i]
    py_aug = rag.build_aug_prompt(q, h, a.k, a.c)
    go_aug = g.get("augmented_prompt") or q
    aug_eq = py_aug == go_aug
    gh = (g.get("retrieval") or {}).get("hits") or []
    hits_eq = [(x.get("doc_id"), round(x.get("score", 0), 6), x.get("snippet")) for x in h] == [(x.get("doc_id"), round(x.get("score", 0), 6), x.get("snippet")) for x in gh]
    ids = g.get("prompt_token_ids") or []
    ok = ok and aug_eq and hits_eq
    rows.append({"prompt_id": "q%d" % i, "prompt": q, "augmented_prompt_equal": aug_eq, "hits_equal": hits_eq,
                 "n_hits": len(h), "augmented_len": len(go_aug), "n_prompt_tokens": len(ids),
                 "top_hits": [{"doc_id": x.get("doc_id"), "path": x.get("path"), "score": x.get("score")} for x in h[:a.k]]})
    print(f"q{i}: aug_eq={aug_eq} hits_eq={hits_eq} n_hits={len(h)} len_aug={len(go_aug)} n_prompt_tokens={len(ids)} | {q[:26]!r}")
    if not aug_eq:
        for k, (x, y) in enumerate(zip(py_aug, go_aug)):
            if x != y:
                print("  first diff at", k, repr(py_aug[max(0, k - 30):k + 50]), "VS", repr(go_aug[max(0, k - 30):k + 50])); break
res = {"ok": ok, "model": a.model, "index": a.index, "index_sha256": rag.__dict__.get("_", ""), "k": a.k, "c": a.c,
       "n_prompts": len(QS), "rows": rows, "status": "PASS" if ok else "FAIL"}
import hashlib
res["index_sha256"] = hashlib.sha256(open(a.index, "rb").read()).hexdigest()
if a.out:
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("RAG_PROMPT_PARITY:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
