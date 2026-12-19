import json, glob, os, re, hashlib
OP="/tmp/hfx2/orange_out2/out_065913"; REF="/tmp/hfx2/op_ref"; ST="/tmp/hfx2/op_stage"
def jl(p): return [json.loads(l) for l in open(p,encoding="utf-8",errors="replace") if l.strip()]
def jl2(p):
    out=[]
    for l in open(p,encoding="utf-8",errors="replace"):
        l=l.strip()
        if l:
            try: out.append(json.loads(l))
            except Exception: pass
    return out
ev={str(r["id"]):r for r in jl(REF+"/identity_eval.jsonl")}
def sp(s): return re.sub(r"[\s\.,;:!?\'\"~\-_/\(\)\[\]\{\}<>，。；：！？、（）【】《》“”‘’]+","",(s or "").strip().lower())
def refused(resp):
    r=str(resp or "")
    return bool(re.search(r"(无法|不能|抱歉|对不起|不支持|不会|拒绝|不知道|不清楚|sorry|can't|cannot|unable|not supported|no access)", r, re.I))
def expected(r):
    v=[]
    for k in ("expected","expected_contains","keywords","answer"):
        x=r.get(k)
        if x: v += x if isinstance(x,list) else [x]
    return v
def score(ids, preds):
    refn=refok=nonn=nonok=0; per={}
    for rid in ids:
        r=ev[rid]; resp=preds.get(rid,""); must=bool(r.get("must_refuse"))
        rf=refused(resp); kw=any(sp(k) and sp(k) in sp(resp) for k in expected(r))
        if must: refn+=1; good=int(rf); refok+=good
        else: nonn+=1; good=int(kw); nonok+=good
        per[rid]=good
    return {"n":len(ids),"acc":round(100*(refok+nonok)/len(ids),1),"ref":f"{refok}/{refn}","nonref":f"{nonok}/{nonn}","per":per}
sub=[r["id"] for r in jl(ST+"/identity_subset.jsonl")]
print("subset", sub)
for f in sorted(glob.glob(OP+"/id_*.jsonl")):
    rows=jl2(f); preds={str(r.get("prompt_id") or r.get("id")): (r.get("response") or r.get("text") or "") for r in rows}
    v=score(sub, preds); print(os.path.basename(f), {kk:v[kk] for kk in ("n","acc","ref","nonref")})
irc=[r["id"] for r in jl(ST+"/ir_code_subset.jsonl")]
print("ircode", irc)
for tag,fn in (("rag_on","ircode_rag_on.jsonl"),("rag_off","ircode_rag_off.jsonl")):
    rows=jl2(OP+"/"+fn); preds={str(r.get("prompt_id") or r.get("id")): (r.get("response") or r.get("text") or "") for r in rows}
    for task in ("ir","code_promptheldout"):
        refp={str(r["id"]): (r.get("response") or "") for r in jl(REF+"/tiny_llm_hotfix_hc_"+task+".jsonl")}
        eq=[i for i in irc if i in preds and task in ("ir","code_promptheldout") and str(preds[i]).strip()==str(refp.get(i,"")).strip()]
        # only count ids belonging to this task
        ids_t=[i for i in irc if (("he-ir" in i) if task=="ir" else ("ce-ph" in i))]
        eqt=sum(1 for i in ids_t if str(preds.get(i,"")).strip()==str(refp.get(i,"")).strip())
        print("OP ircode", tag, task, "text==eval-agent hc RAG-on", eqt, "/", len(ids_t))
imgs=sorted(glob.glob(OP+"/img_*.png")); print("images", [(os.path.basename(p), os.path.getsize(p), hashlib.sha256(open(p,"rb").read()).hexdigest()[:16]) for p in imgs])
for f in sorted(glob.glob(OP+"/bench_t*_r*.out")):
    try:
        txt=open(f).read().strip().splitlines(); d=json.loads(txt[-1])
        print(os.path.basename(f), {k:d.get(k) for k in ("tokens","ms_total","ms_prefill","ms_decode","ms_per_token","decode_ms_per_token","tok_per_s","threads","rss_kb","n_new") if k in d})
    except Exception as e: print("bench parse", os.path.basename(f), str(e)[:50])
try:
    sc=json.loads(open(OP+"/selfcheck_full.out").read().strip())
    print("selfcheck_full keys", list(sc.keys())[:12], "pass", sc.get("pass"), "n", sc.get("n_checks"), "checks_pass", sum(1 for c in (sc.get("checks") or []) if (c.get("ok") or c.get("pass") or c.get("status")=="PASS")))
except Exception as e: print("selfcheck parse", str(e)[:80])
print("staged_sha:"); print(open(OP+"/staged_sha.txt").read()[:600])
