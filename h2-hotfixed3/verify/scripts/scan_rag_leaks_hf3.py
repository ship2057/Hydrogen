#!/usr/bin/env python3
"""Fast independent RAG leak scan for H2-hotfixed2 final corpus + index bytes vs ALL eval sets (new+old) + val/test (new+old)."""
import glob, hashlib, json, re, time
from collections import Counter, defaultdict
R="/ship-ai/Hydrogen/h2-hotfixed3"; OLD="/ship-ai/Hydrogen/h2-hotfixed2"; OLD1="/ship-ai/Hydrogen/h2-hotfixed"; OUT=R+"/verify/out/rag_leak_scan_hf3.json"
def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8", errors="replace") if l.strip()]
def norm(s): return re.sub(r"\s+"," ",(s or "").strip().lower())
_P=re.compile(r"[\s\.,;:!?\'\"\x60~\-_/\(\)\[\]\{\}<>，。；：！？、（）【】《》“”‘’]+")
def sp(s): return _P.sub("", norm(s))
def toks(s): return re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", (s or "").lower())
def tril(s):
    t=toks(s); return [tuple(t[i:i+3]) for i in range(max(0,len(t)-2))]
class TIdx:
    def __init__(self, texts):
        self.toks=[]; pos=defaultdict(list)
        for i,t in enumerate(texts):
            tk=toks(t); self.toks.append(tk)
            for j in range(len(tk)-2): pos[tuple(tk[j:j+3])].append((i,j))
        self.pos=pos
    def containing(self, pr):
        pt=toks(pr); L=tril(pr)
        if not L: return []
        best=None; bo=0
        for o,x in enumerate(L):
            lst=self.pos.get(x)
            if not lst: return []
            if best is None or len(lst)<len(best): best=lst; bo=o
        n=len(pt); out=[]; seen=set()
        for i,j in best:
            st=j-bo
            if st<0: continue
            if self.toks[i][st:st+n]==pt and i not in seen: seen.add(i); out.append(i)
        return out
def main():
    res={"checked_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"issues":[],"leaks":{}}
    corpus=R+"/memory/corpus/hotfixed3/train_docs.jsonl"
    docs=jl(corpus); res["corpus"]={"file":corpus.replace(R+"/",""),"n_docs":len(docs),"sha256":hashlib.sha256(open(corpus,"rb").read()).hexdigest(),"by_kind":dict(Counter(d.get("kind") for d in docs))}
    # guard prompts
    guards=[]
    for root,tag in ((R,"hf3"),(OLD,"hf2"),(OLD1,"hf1")):
        for f in sorted(glob.glob(root+"/data/eval/*.jsonl"))+sorted(glob.glob(root+"/data/code_eval/*.jsonl"))+sorted(glob.glob(root+"/eval/data/*.jsonl")):
            for r in jl(f):
                if r.get("prompt") is not None and str(r.get("prompt")).strip(): guards.append(("eval", str(r.get("id") or ""), str(r.get("prompt")).strip(), tag+":"+f.replace(root+"/","")))
    for tag,root in (("valtest_new",R),("valtest_old",OLD),("valtest_old1",OLD1)):
        for spn in ("val","test"):
            for r in jl(root+"/data/teacher_%s.jsonl"%spn):
                if r.get("prompt") is not None and str(r.get("prompt")).strip(): guards.append((tag,str(r.get("id") or ""),str(r.get("prompt")).strip(),spn))
    res["guard_counts"]=Counter(g[0] for g in guards)
    docs_txt=[d.get("text") or "" for d in docs]; docs_sp=[sp(t) for t in docs_txt]
    blob="\n".join(docs_txt); spblob="\n".join(docs_sp)
    docs_tri=TIdx(docs_txt)
    doc_ids={str(d.get("doc_id") or "") for d in docs}
    idxs=sorted(glob.glob(R+"/memory/index/h2_hotfixed3_rag_*.h2mi"))+sorted(glob.glob(R+"/memory/index/h2_rag_*.h2mi"))+sorted(glob.glob(R+"/memory/index/h2_hotfixed3_rag_*.h2i"))
    ib_all={p.replace(R+"/",""):open(p,"rb").read() for p in idxs}
    res["indexes"]={k:{"bytes":len(v),"sha256":hashlib.sha256(v).hexdigest()} for k,v in ib_all.items()}
    by_sha={}
    for k,v in ib_all.items():
        by_sha.setdefault(hashlib.sha256(v).hexdigest(), (k,v))
    ib={k:v for k,v in by_sha.values()}
    itxt={k:v.decode("utf-8","ignore") for k,v in ib.items()}
    itri={k:TIdx([t]) for k,t in itxt.items()}
    itok={k:set(re.findall(r"[A-Za-z0-9_-]+", t)) for k,t in itxt.items()}
    res["index_unique"]={k:hashlib.sha256(v).hexdigest()[:16] for k,v in ib.items()}
    leak=Counter(); ex={}
    seen_p=set()
    for src,gid,pr,setn in guards:
        keyp=(src,setn,gid,pr)
        if keyp in seen_p: continue
        seen_p.add(keyp)
        raw_hit = len(pr)>=2 and pr in blob
        strip_hit = len(pr)>=8 and sp(pr) and sp(pr) in spblob
        q_hit=False
        if len(pr)>=8:
            for qp in ("q: "+pr, "question: "+pr):
                if qp in blob.lower() or sp(qp) in spblob: q_hit=True; break
        ci=docs_tri.containing(pr) if len(pr)>=8 else []
        id_hit = gid and len(gid)>=4 and gid in doc_ids
        if raw_hit: leak[(src,"corpus_raw")]+=1; ex.setdefault((src,"corpus_raw"),[]).append((gid,pr[:44],setn))
        if strip_hit: leak[(src,"corpus_strip")]+=1; ex.setdefault((src,"corpus_strip"),[]).append((gid,pr[:44],setn))
        if q_hit: leak[(src,"corpus_qline")]+=1; ex.setdefault((src,"corpus_qline"),[]).append((gid,pr[:44],setn))
        if ci: leak[(src,"corpus_token3")]+=1; ex.setdefault((src,"corpus_token3"),[]).append((gid,pr[:44],docs[ci[0]].get("doc_id")))
        if id_hit: leak[(src,"corpus_id")]+=1
        for k,b in ib.items():
            if len(pr)>=2 and pr.encode("utf-8","ignore") in b: leak[(src,"index_raw:"+k)]+=1; ex.setdefault((src,"index_raw:"+k),[]).append((gid,pr[:40]))
            if len(pr)>=8 and sp(pr) and sp(pr).encode("utf-8","ignore") in b: leak[(src,"index_strip:"+k)]+=1
            if len(pr)>=8 and itri[k].containing(pr): leak[(src,"index_token3:"+k)]+=1; ex.setdefault((src,"index_token3:"+k),[]).append((gid,pr[:40]))
            if gid and len(gid)>=4 and gid in itok[k]: leak[(src,"index_id:"+k)]+=1
    res["leaks"]={f"{k[0]}|{k[1]}":v for k,v in leak.items()}
    res["examples"]={f"{k[0]}|{k[1]}":v[:6] for k,v in ex.items()}
    hard=[k for k in leak if (k[0]=="eval" or k[0]=="valtest_new") and not (k[1].startswith("index_token3:") and "broken_compress" in k[1])]
    old=[k for k in leak if k[0]=="valtest_old"]
    res["hard_issues"]=[f"{k[0]}|{k[1]}={leak[k]}" for k in hard]
    res["old_valtest_only"]=[f"{k[0]}|{k[1]}={leak[k]}" for k in old]
    if hard: res["issues"] += res["hard_issues"]
    json.dump(res,open(OUT,"w"),indent=1,ensure_ascii=False)
    print(json.dumps({k:res[k] for k in ("checked_utc","corpus","guard_counts","indexes","issues","leaks","hard_issues","old_valtest_only")},indent=1,ensure_ascii=False)[:5000])
    print("EXAMPLES", json.dumps({k:v[:3] for k,v in list(ex.items())[:8]},ensure_ascii=False)[:1500])
if __name__=="__main__": main()
