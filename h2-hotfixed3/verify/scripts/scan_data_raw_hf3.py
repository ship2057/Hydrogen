#!/usr/bin/env python3
"""Fast independent data_raw (v4 SFT) containment/guard scan: raw-all-incl-short, strip/compact, contiguous token3, Q-line, ids vs ALL eval sets + current/old val/test."""
import glob, hashlib, json, re, time
from collections import Counter, defaultdict
R="/ship-ai/Hydrogen/h2-hotfixed3"; OLD="/ship-ai/Hydrogen/h2-hotfixed2"; OLD1="/ship-ai/Hydrogen/h2-hotfixed"; OUT=R+"/verify/out/data_raw_scan_hf3.json"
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
    res={"checked_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"issues":[],"warnings":[],"ops":[]}
    trp=R+"/llm_train/data_raw/train.jsonl"; tr=jl(trp); va=jl(R+"/llm_train/data_raw/val.jsonl"); te=jl(R+"/llm_train/data_raw/test.jsonl")
    res["data_raw"]={"train":len(tr),"val":len(va),"test":len(te),"train_sha256":hashlib.sha256(open(trp,"rb").read()).hexdigest(),"by_task":dict(Counter(r.get("task") for r in tr)),"by_origin":dict(Counter((r.get("meta") or {}).get("origin") or r.get("origin") for r in tr))}
    guards=[]
    for root,tag in ((R,"hf3"),(OLD,"hf2"),(OLD1,"hf1")):
        for f in sorted(glob.glob(root+"/data/eval/*.jsonl"))+sorted(glob.glob(root+"/data/code_eval/*.jsonl"))+sorted(glob.glob(root+"/eval/data/*.jsonl")):
            for r in jl(f):
                if r.get("prompt") is not None and str(r.get("prompt")).strip(): guards.append(("eval", str(r.get("id") or ""), str(r.get("prompt")).strip()))
    for tag,root in (("valtest_new",R),("valtest_old",OLD),("valtest_old1",OLD1)):
        for spn in ("val","test"):
            for r in jl(root+"/data/teacher_%s.jsonl"%spn):
                if r.get("prompt") is not None and str(r.get("prompt")).strip(): guards.append((tag,str(r.get("id") or ""),str(r.get("prompt")).strip()))
    seen=set(); g=[]
    for x in guards:
        k=(x[0],x[1],x[2])
        if k in seen: continue
        seen.add(k); g.append(x)
    res["guard_counts"]=dict(Counter(x[0] for x in g))
    tp_blob=chr(10).join((r.get("prompt") or "") for r in tr); tp_sp_blob=chr(10).join(sp(r.get("prompt")) for r in tr)
    tr_resp_blob=chr(10).join((r.get("response") or "") for r in tr)
    tpset={norm(r.get("prompt")) for r in tr}; spset={sp(r.get("prompt")) for r in tr}; tr_ids={str(r.get("id")) for r in tr}
    tidx=TIdx([r.get("prompt") or "" for r in tr])
    valspset={norm(r.get("prompt")) for r in va+te}; vsp={sp(r.get("prompt")) for r in va+te}
    leaks=Counter(); ex={}
    for src,gid,pr in g:
        if len(pr)<2: continue
        raw=pr in tp_blob; strip=len(pr)>=8 and sp(pr) and sp(pr) in tp_sp_blob
        q=False
        if len(pr)>=8:
            for qp in ("q: "+pr,"question: "+pr):
                if qp in tp_blob.lower() or sp(qp) in tp_sp_blob: q=True; break
        ci=tidx.containing(pr) if len(pr)>=8 else []
        rid=gid and len(gid)>=4 and gid in tr_ids
        if norm(pr) in tpset: leaks[(src,"exact")]+=1; ex.setdefault((src,"exact"),[]).append((gid,pr[:40]))
        if sp(pr) in spset: leaks[(src,"strip_exact")]+=1
        if raw: leaks[(src,"raw_contains")]+=1; ex.setdefault((src,"raw_contains"),[]).append((gid,pr[:40]))
        if strip: leaks[(src,"strip_contains")]+=1; ex.setdefault((src,"strip_contains"),[]).append((gid,pr[:40]))
        if q: leaks[(src,"qline")]+=1
        if ci: leaks[(src,"token3_contains")]+=1; ex.setdefault((src,"token3_contains"),[]).append((gid,pr[:40],tr[ci[0]].get("id")))
        if rid: leaks[(src,"id")]+=1
        if len(pr)>=12 and pr in tr_resp_blob: leaks[(src,"resp_contains")]+=1; ex.setdefault((src,"resp_contains"),[]).append((gid,pr[:40]))
    res["overlap"]={f"{k[0]}|{k[1]}":v for k,v in leaks.items()}
    res["examples"]={f"{k[0]}|{k[1]}":v[:6] for k,v in ex.items()}
    hard=[k for k in leaks if k[0]=="eval" or k[0]=="valtest_new"]
    if hard: res["issues"] += [f"{k[0]}|{k[1]}={leaks[k]}" for k in hard]
    res["old_valtest_only"]=[f"{k[0]}|{k[1]}={leaks[k]}" for k in leaks if k[0]=="valtest_old"]
    # split val/test in data_raw vs train
    res["split"]={"val_in_train":sum(1 for r in va if norm(r.get("prompt")) in tpset or sp(r.get("prompt")) in spset),"test_in_train":sum(1 for r in te if norm(r.get("prompt")) in tpset or sp(r.get("prompt")) in spset)}
    if res["split"]["val_in_train"] or res["split"]["test_in_train"]: res["issues"].append(f"data_raw split overlap {res['split']}")
    json.dump(res,open(OUT,"w"),indent=1,ensure_ascii=False)
    print(json.dumps(res,indent=1,ensure_ascii=False)[:3500])
if __name__=="__main__": main()
