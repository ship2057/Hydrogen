import json, subprocess, tempfile, os
rows=[json.loads(l) for l in open("results/memory/rag_prompts_full.jsonl")]
empty=[r for r in rows if not (r.get("context") or "")]
print("rows", len(rows), "empty_context", len(empty), "empty_aug_eq_query", sum(1 for r in empty if r.get("augmented_prompt")==r.get("query")))
sample=rows[:40]
h2="memory/bin/h2mem-linux-amd64"; idx="memory/index/h2_hotfix_rag_raw.h2mi"
with tempfile.TemporaryDirectory() as td:
    qf=os.path.join(td,"q.jsonl"); of=os.path.join(td,"o.jsonl")
    with open(qf,"w") as f:
        for r in sample: f.write(json.dumps({"qid":r["qid"],"query":r["query"]},ensure_ascii=False)+chr(10))
    subprocess.run([h2,"-index",idx,"-queries",qf,"-topk","10","-out",of],capture_output=True)
    got={str(x["qid"]):x for x in [json.loads(l) for l in open(of)]}
T="Context:\n{context}\n\nQuestion: {prompt}\nAnswer:"
for r in sample:
    hits=got[str(r["qid"])]["hits"]; parts=[]; used=0
    for i in range(min(3,len(hits))):
        h=hits[i]; txt=h.get("snippet") or ""
        if h.get("symbol"): txt=h["symbol"]+": "+txt
        if h.get("path"): txt=h["path"]+" — "+txt
        if used+len(txt.encode())>600:
            rem=600-used
            if rem<=0: break
            rr=list(txt)
            if len(rr)>rem: txt="".join(rr[:rem])
        parts.append("[%d] %s\n"%(i+1,txt)); used+=len(txt.encode())
        if used>=600: break
    ctx="".join(parts).rstrip("\n"); aug=T.replace("{context}",ctx).replace("{prompt}",r["query"]) if ctx else r["query"]
    if aug!=r["augmented_prompt"]:
        print("MISMATCH", r["qid"], "ctx_eq", ctx==r["context"], "ctx_empty", not ctx, "stored_aug_len", len(r["augmented_prompt"]), "mine_len", len(aug))
        print(" stored:", repr(r["augmented_prompt"][:150])); print(" mine  :", repr(aug[:150]))