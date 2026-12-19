#!/usr/bin/env python3
"""Verifier fast independent recompute for hotfixed2 final."""
import csv, glob, hashlib, json, os, re, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
R="/ship-ai/Hydrogen/h2-hotfixed2"; OUT=R+"/verify/out/final_recompute_hf2.json"
sys.path.insert(0, R+"/infer/scripts")
from eval_lib import eval_common as EC
BT=chr(96)
def jl(p):
    out=[]
    for l in open(p,encoding="utf-8",errors="replace"):
        l=l.strip()
        if l:
            try: out.append(json.loads(l))
            except Exception: pass
    return out
_P=re.compile(r"[\s\.,;:!?\'\"~\-_/\(\)\[\]\{\}<>，。；：！？、（）【】《》“”‘’]+")
def sp(s): return _P.sub("", re.sub(r"\s+"," ",str(s or "").strip().lower()))
def expected(r):
    v=[]
    for k in ("expected","expected_contains","keywords","answer"):
        x=r.get(k)
        if x: v += x if isinstance(x,list) else [x]
    return v
def forbidden(r):
    v=[]
    for k in ("forbidden","forbidden_terms","must_not_contain","avoid"):
        x=r.get(k)
        if x: v += x if isinstance(x,list) else [x]
    return v
def strict_identity(rows, preds):
    n=ok=refn=refok=nonn=nonok=0; per={}
    for r in rows:
        rid=str(r["id"]); resp=preds.get(rid,""); must=bool(r.get("must_refuse")); rf=EC.detect_refusal(resp)
        fh=any(sp(f) and sp(f) in sp(resp) for f in forbidden(r)); kw=any(sp(k) and sp(k) in sp(resp) for k in expected(r))
        good=int(bool(rf and not fh)) if must else int(bool(kw))
        n+=1; ok+=good
        if must: refn+=1; refok+=good
        else: nonn+=1; nonok+=good
        per[str(r["id"])]=good
    return {"n":n,"acc":round(100*ok/n,2),"ref":round(100*refok/refn,2) if refn else None,"nonref":round(100*nonok/nonn,2) if nonn else None}
def ext_json(resp):
    t=str(resp or "").strip()
    if t.startswith(BT*3): t=t[3:]
    if t.endswith(BT*3): t=t[:-3]
    t=t.strip()
    try: o=json.loads(t)
    except Exception:
        o=None; dec=json.JSONDecoder()
        for m in re.finditer(r"\{", t):
            try: o,_=dec.raw_decode(t[m.start():]); break
            except Exception: continue
    return o if isinstance(o,dict) else None
def score_ir(rows, preds):
    n=len(rows); valid=intent=exact=0
    for r in rows:
        o=ext_json(preds.get(str(r["id"]),"")); e=r.get("expected") or {}
        v=int(o is not None); valid+=v
        ie=int(o is not None and str(o.get("intent"))==str(e.get("intent"))); intent+=ie
        io=int(o is not None and [s.get("op") for s in (o.get("steps") or [])]==[s.get("op") for s in (e.get("steps") or [])]); exact+=int(ie and io)
    return {"n":n,"valid":round(100*valid/n,2),"intent":round(100*intent/n,2),"exact_ok":round(100*exact/n,2)}
def extract_code(text):
    F=BT*3
    if not isinstance(text,str): return ""
    t=text.replace("\r\n","\n")
    fs=re.findall(F+r"(?:python|py)?\s*\n(.*?)"+F, t, flags=re.S)
    if fs: t=max(fs,key=len)
    m=re.search(r"(?m)^(?:def |class |from |import |@|#)", t)
    if m and m.start()>0 and not re.search(r"(?m)^\s{4,}\S", t[:m.start()]): t=t[m.start():]
    lines=t.split("\n")
    while lines and lines[-1].strip() and re.search(r"[\u4e00-\u9fff]",lines[-1]) and not re.search(r"#|def |return |import |\"|'", lines[-1]): lines.pop()
    return "\n".join(lines).strip("\n")
def run_code(tc, code, timeout=3):
    with tempfile.TemporaryDirectory(prefix="hfx2f_") as td:
        p=os.path.join(td,"solution.py")
        try:
            open(p,"w").write(code); c=subprocess.run([sys.executable,"-m","py_compile",p],capture_output=True,timeout=timeout)
        except Exception: return False, False
        if c.returncode!=0: return False, False
        if not tc: return True, False
        try:
            r=subprocess.run([sys.executable,"-c",tc],cwd=td,capture_output=True,timeout=timeout); return True, r.returncode==0
        except Exception: return True, False
def main():
    t0=time.time(); res={"checked_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"issues":[],"identity":{},"ir":{},"code":{},"memory":{},"go":{}}
    sets={}
    for p in glob.glob(R+"/data/eval/*.jsonl")+glob.glob(R+"/eval/data/*.jsonl"):
        name=os.path.basename(p); rows=jl(p)
        if "identity_eval" in name: sets["identity"]=rows
        elif "identity_paraphrase" in name: sets["identity_paraphrase"]=rows
        elif "identity_perturb" in name: sets["identity_perturb"]=rows
        elif "dialogue_eval" in name: sets["dialogue"]=rows
        elif "dialogue_paraphrase" in name: sets["dialogue_paraphrase"]=rows
        elif "ir_eval" in name: sets["ir"]=rows
        elif "ir_paraphrase" in name: sets["ir_paraphrase"]=rows
        elif "memory_eval" in name: sets["memory"]=rows
    sets["code_promptheldout"]=jl(R+"/data/code_eval/code_eval_promptheldout.jsonl"); sets["code_funcdisjoint"]=jl(R+"/data/code_eval/code_eval_funcdisjoint.jsonl")
    SHA2={"d06c7daed997":"v4_base","d58d37829267":"v4_hc","0cfd5fe1db79":"v4_hc_rand","7b036cc890b3":"v4_nomem"}
    LAB={"v4_base":"tiny_llm_hotfix_base","v4_hc":"tiny_llm_hotfix_hc","v4_hc_rand":"tiny_llm_hotfix_hc_rand","v4_nomem":"tiny_llm_hotfix_nomem"}
    COND={"rag_off":"rag_off","random":"random_retrieval","summary":"summary_compress","broken":"broken_compress"}
    def canon(label, sha, fn):
        base=SHA2.get(str(sha)[:12]); blob=str(label)+" "+fn; cond=""
        for k,cc in (("rag_off","rag_off"),("random","random_retrieval"),("summary","summary_compress"),("broken","broken_compress")):
            if k in blob: cond=cc; break
        if base:
            if base=="v4_nomem": return base
            return base + ("_"+cond if cond else "")
        return str(label)
    def offlabel(v):
        if v in LAB: return LAB[v]
        if v.startswith("v4_hc_"):
            suf=v[len("v4_hc_"):]
            return "tiny_llm_hotfix_hc_"+COND.get(suf,suf)
        return v
    preds_by={}
    for f in sorted(glob.glob(R+"/results/eval/preds/*.jsonl")):
        rows=jl(f)
        if not rows: continue
        fn=os.path.basename(f)[:-6]; r0=rows[0]; lab=str(r0.get("variant") or ""); sha=str(r0.get("model_file_sha256") or "")
        v=canon(lab, sha, fn)
        for task in ("identity_perturb","identity_paraphrase","dialogue_paraphrase","identity","dialogue","ir_paraphrase","ir","memory","code_promptheldout","code_funcdisjoint"):
            if fn.endswith("_"+task):
                preds_by[(v,task)]={str(x.get("id")): (x.get("response") or x.get("text") or "") for x in rows}; break
    off_id={}
    for r in csv.DictReader(open(R+"/results/eval/identity_rows.csv")):
        k=(r["variant"],r["set"])
        if r.get("correct") not in ("",None): off_id.setdefault(k,[0,0]); off_id[k][0]+=int(float(r["correct"])); off_id[k][1]+=1
    for (v,task),preds in sorted(preds_by.items()):
        if task in ("identity","dialogue","identity_paraphrase","dialogue_paraphrase","identity_perturb"):
            rows=sets.get(task,[]); mine=strict_identity(rows,preds); oc=off_id.get((offlabel(v),task))
            off=round(100*oc[0]/oc[1],2) if oc else None
            res["identity"][v+"|"+task]={"mine":mine,"official":off,"agree":bool(off is not None and abs(off-mine["acc"])<=0.01)}
        elif task in ("ir","ir_paraphrase"):
            res["ir"][v+"|"+task]=score_ir(sets.get(task,[]),preds)
        elif task=="memory":
            rows=sets["memory"]; n=len(rows); ve=se=sh=aa=ra=nret=ncomp=0
            for r in rows:
                resp=preds.get(str(r["id"]),""); kind=str(r.get("kind") or ""); o=ext_json(resp)
                if "retrieval" in kind:
                    nret+=1; okj=o is not None; ve+=int(okj); gold=[str(x) for x in (r.get("gold_ids") or [])]; sel=[str(x) for x in ((o or {}).get("selected") or [])] if okj else []
                    se+=int(set(sel)==set(gold)); sh+=int(bool(set(sel)&set(gold))); ks=[str(x) for x in (r.get("answer_contains") or [])]
                    aa+=int(bool(ks) and any(sp(k) in sp((o or {}).get("answer") or resp) for k in ks))
                else:
                    ncomp+=1; ks=[str(x) for x in (r.get("required_tokens") or r.get("answer_contains") or r.get("keywords") or [])]
                    ra+=int(bool(ks) and any(sp(k) in sp(resp) for k in ks))
            res["memory"][v]={"n":n,"valid_json":round(100*ve/nret,2) if nret else None,"selection_exact":round(100*se/nret,2) if nret else None,"selection_hit":round(100*sh/nret,2) if nret else None,"answer_all":round(100*aa/nret,2) if nret else None,"required_all":round(100*ra/ncomp,2) if ncomp else None}
    code_rows={}
    for r in csv.DictReader(open(R+"/results/eval/code_rows.csv")):
        code_rows[(r["variant"],r["code_set"],r["id"])]=r
    tasks=[]
    for (v,task),preds in sorted(preds_by.items()):
        if task not in ("code_promptheldout","code_funcdisjoint"): continue
        rows=sets[task]; cnt=0
        for r in rows:
            rid=str(r["id"]); orow=code_rows.get((offlabel(v),task,rid))
            tasks.append((v,task,rid,extract_code(preds.get(rid,"")),r.get("test_code") or "",orow,cnt<25)); cnt+=1
    def one(z):
        v,task,rid,code,tc,orow,do=z; c,o=run_code(tc,code,3); return (v,task,rid,c,o,orow,do)
    if tasks:
        with ThreadPoolExecutor(max_workers=24) as ex: outs=list(ex.map(one,tasks))
        agg={}
        for v,task,rid,c,o,orow,do in outs:
            a=agg.setdefault((v,task),{"n":0,"comp":0,"tested":0,"pass":0,"off_comp_agree":0,"off_n":0,"off_pass_agree":0})
            a["n"]+=1; a["comp"]+=int(c)
            if c and o is not None: a["tested"]+=1; a["pass"]+=int(o)
            if orow and orow.get("compile_ok") not in ("",None): a["off_n"]+=1; a["off_comp_agree"]+=int(int(float(orow["compile_ok"]))==int(c))
            if orow and orow.get("unit_pass") not in ("",None): a["off_pass_agree"]+=int(int(float(orow["unit_pass"]))==int(bool(o)))
        res["code"]={v+"|"+t:{"n":a["n"],"compile":round(100*a["comp"]/a["n"],2),"tested":a["tested"],"pass":a["pass"],"pass_all":round(100*a["pass"]/a["n"],2),"off_compile_agree":str(a["off_comp_agree"])+"/"+str(a["off_n"]),"off_unitpass_agree":str(a["off_pass_agree"])+"/"+str(a["off_n"])} for (v,t),a in sorted(agg.items())}
    ev_id={str(r["id"]):r for r in sets["identity"]}
    def go_score(path):
        rows=jl(path); preds={str(r.get("id") or r.get("prompt_id")): (r.get("response") or r.get("text") or "") for r in rows}
        ids=[str(r.get("id") or r.get("prompt_id")) for r in rows]; shas=sorted({str(r.get("model_file_sha256") or "")[:12] for r in rows if r.get("model_file_sha256")})
        sc=strict_identity([ev_id[i] for i in ids if i in ev_id],preds)
        return {"n":len(rows),"acc":sc["acc"],"ref":sc["ref"],"nonref":sc["nonref"],"shas":shas}
    for f in ("p0_go_base_mn96_identity_rows.jsonl","p0_go_hc_rand_mn96_identity_rows.jsonl","p1_base_m96_identity_rows.jsonl","p1_hcrand_m96_identity_rows.jsonl","p0_hcrand_m96_identity_rows.jsonl"):
        p=R+"/results/runtime/"+f
        if os.path.exists(p): res["go"][f]=go_score(p)
    res["elapsed_s"]=round(time.time()-t0,1)
    json.dump(res,open(OUT,"w"),indent=1,ensure_ascii=False)
    print(json.dumps(res,indent=1,ensure_ascii=False)[:5500])
if __name__=="__main__": main()
