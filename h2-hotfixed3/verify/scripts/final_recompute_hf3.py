#!/usr/bin/env python3
"""H2-hotfixed3 verifier: independent recompute from raw P1 preds/rows — v5 balanced models + retained v4/v3/H2,
identity sets (strict), IR, code PH/FD (+renamed raw & exec-rename), memory; Go rows; compare official rows/summaries."""
import csv, glob, hashlib, json, os, re, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
R="/ship-ai/Hydrogen/h2-hotfixed3"; OUT=R+"/verify/out/final_recompute_hf3.json"
sys.path.insert(0, R+"/infer/scripts")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import codeeval_hf3 as CE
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
    n=ok=refn=refok=nonn=nonok=0
    for r in rows:
        rid=str(r["id"]); resp=preds.get(rid,""); must=bool(r.get("must_refuse")); rf=EC.detect_refusal(resp)
        fh=any(sp(f) and sp(f) in sp(resp) for f in forbidden(r)); kw=any(sp(k) and sp(k) in sp(resp) for k in expected(r))
        good=int(bool(rf and not fh)) if must else int(bool(kw))
        n+=1; ok+=good
        if must: refn+=1; refok+=good
        else: nonn+=1; nonok+=good
    return {"n":n,"acc":round(100*ok/n,2),"ref":round(100*refok/refn,2) if refn else None,"nonref":round(100*nonok/nonn,2) if nonn else None}
def ext_json(resp):
    t=str(resp or "")
    if chr(96)*3 in t:
        m=re.search(chr(96)*3+r"(?:python|py)?\s*(.*?)"+chr(96)*3, t, re.S)
        if m: t=m.group(1)
    t=t.strip()
    try:
        v=json.loads(t)
        if isinstance(v,dict): return v
    except Exception: pass
    a=t.find("{"); b=t.rfind("}")
    if a>=0 and b>a:
        try:
            v=json.loads(t[a:b+1])
            if isinstance(v,dict): return v
        except Exception: pass
    return None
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
    with tempfile.TemporaryDirectory(prefix="hfx3r_") as td:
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
    t0=time.time(); res={"checked_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"issues":[],"warnings":[],"observations":[],"identity":{},"ir":{},"code":{},"memory":{},"go":{}}
    sets={}
    for p in glob.glob(R+"/data/eval/*.jsonl")+glob.glob(R+"/eval/data/*.jsonl"):
        name=os.path.basename(p); rows=jl(p)
        for key,pat in (("identity","identity_eval"),("identity_paraphrase","identity_paraphrase"),("identity_perturb","identity_perturb"),("dialogue","dialogue_eval"),("dialogue_paraphrase","dialogue_paraphrase"),("ir","ir_eval"),("ir_paraphrase","ir_paraphrase"),("memory","memory_eval")):
            if pat in name: sets[key]=rows; break
    sets["code_promptheldout"]=jl(R+"/data/code_eval/code_eval_promptheldout.jsonl"); sets["code_funcdisjoint"]=jl(R+"/data/code_eval/code_eval_funcdisjoint.jsonl")
    for nm in ("code_eval_promptheldout_renamed.jsonl","code_eval_funcdisjoint_renamed.jsonl"):
        p=R+"/eval/data/"+nm
        if os.path.exists(p): sets[nm.replace(".jsonl","").replace("code_eval_","")]=jl(p)
    # models map
    models={}
    for p in sorted(glob.glob(R+"/models/*.h2m")):
        models[os.path.basename(p)]=hashlib.sha256(open(p,"rb").read()).hexdigest()
    def canon(label, sha, fn):
        lb=str(label or "")
        if lb.startswith("tiny_llm_v4_"): return lb
        if lb.startswith("tiny_llm_hotfix3_"): return "v5_"+lb[len("tiny_llm_hotfix3_"):]
        if lb.startswith("tiny_llm_hotfix_hc_"): return "v5_"+lb[len("tiny_llm_hotfix_"):]
        if lb.startswith("tiny_llm_hotfix_"): return "v5_"+lb[len("tiny_llm_hotfix_"):]
        if lb.startswith("h2_base_tiny_llm"): return lb
        if "teacher" in lb or "teacher" in fn: return "teacher_qwen4"
        if "reference" in lb or "reference" in fn: return "reference_solution"
        # fallback by sha
        s12=(str(sha) or "")[:12]
        for nm,sh in models.items():
            if sh.startswith(s12):
                base=nm[:-4]
                if base.startswith("tinyllm_hotfix3_"): return "v5_"+base[len("tinyllm_hotfix3_"):]
                if base=="tinyllm_hotfix2_hc_rand": return "tiny_llm_v4_hc_rand"
                if base=="tinyllm_hotfix2_base": return "tiny_llm_v4_base"
                if base.startswith("tinyllm_hotfix_"): return "v5_"+base[len("tinyllm_hotfix_"):]
                return base
        return lb or fn
    preds_by={}
    for f in sorted(glob.glob(R+"/results/eval/preds/*.jsonl")):
        rows=jl(f)
        if not rows: continue
        fn=os.path.basename(f)[:-6]; r0=rows[0]; sha=str(r0.get("model_file_sha256") or ""); lab=str(r0.get("variant") or "")
        v=canon(lab, sha, fn)
        matched=None
        for task in ("code_promptheldout_renamed","code_funcdisjoint_renamed","identity_perturb","identity_paraphrase","dialogue_paraphrase","identity","dialogue","ir_paraphrase","ir","memory","code_promptheldout","code_funcdisjoint"):
            if fn.endswith("_"+task): matched=task; break
        if matched:
            preds_by[(v,matched)]={str(x.get("id")): (x.get("response") or x.get("text") or "") for x in rows}
    # official rows aggregates
    off_id={}
    for r in csv.DictReader(open(R+"/results/eval/identity_rows.csv")):
        k=(r["variant"],r["set"])
        if r.get("correct") not in ("",None): off_id.setdefault(k,[0,0]); off_id[k][0]+=int(float(r["correct"])); off_id[k][1]+=1
    IDCANON={}
    for (lab,st) in off_id: IDCANON[lab]=lab
    LBL2CAN={}
    for lab in set(k[0] for k in off_id):
        if lab.startswith("tiny_llm_v4_"): LBL2CAN[lab]=lab
        elif lab.startswith("tiny_llm_hotfix3_"): LBL2CAN[lab]="v5_"+lab[len("tiny_llm_hotfix3_"):]
        elif lab.startswith("tiny_llm_hotfix_"): LBL2CAN[lab]="v5_"+lab[len("tiny_llm_hotfix_"):]
        else: LBL2CAN[lab]=lab
    for (v,task),preds in sorted(preds_by.items()):
        if task in ("identity","dialogue","identity_paraphrase","dialogue_paraphrase","identity_perturb"):
            rows=sets.get(task,[]); mine=strict_identity(rows,preds)
            oc=None
            for (lab,st),oc_ in off_id.items():
                if st==task and LBL2CAN.get(lab)==v: oc=round(100*oc_[0]/oc_[1],2); break
            res["identity"][v+"|"+task]={"mine":mine,"official":oc,"agree":bool(oc is not None and abs(oc-mine["acc"])<=0.01)}
        elif task in ("ir","ir_paraphrase"):
            res["ir"][v+"|"+task]=score_ir(sets.get(task,[]),preds)
        elif task=="memory":
            rows=sets["memory"]; nret=ncomp=ve=se=sh=aa=ra=0
            for r in rows:
                resp=preds.get(str(r["id"]),""); kind=str(r.get("kind") or ""); o=ext_json(resp)
                if "retrieval" in kind:
                    nret+=1; okj=o is not None; ve+=int(okj); gold=[str(x) for x in (r.get("gold_ids") or [])]; sel=[str(x) for x in ((o or {}).get("selected") or [])] if okj else []
                    se+=int(set(sel)==set(gold)); sh+=int(bool(set(sel)&set(gold))); ks=[str(x) for x in (r.get("answer_contains") or [])]
                    aa+=int(bool(ks) and all(sp(k) in sp((o or {}).get("answer") or resp) for k in ks))
                else:
                    ncomp+=1; ks=[str(x) for x in (r.get("required_tokens") or r.get("answer_contains") or r.get("keywords") or [])]
                    ra+=int(bool(ks) and all(sp(k) in sp(resp) for k in ks))
            res["memory"][v]={"n":len(rows),"valid_json":round(100*ve/nret,2) if nret else None,"selection_exact":round(100*se/nret,2) if nret else None,"selection_hit":round(100*sh/nret,2) if nret else None,"answer_all":round(100*aa/nret,2) if nret else None,"required_all":round(100*ra/ncomp,2) if ncomp else None}
    # code evaluate from preds (all sets), raw compile + raw tests + exec-rename diagnostic (eval-agent rule: unique top-def rename / prepend sig)
    top_re=re.compile(r"^def\s+([A-Za-z_]\w*)\s*\(", re.M)
    name_re=[re.compile(r"(?:函数签名|签名|Signature|signature)\s*[:：]?\s*def\s+([A-Za-z_]\w*)\s*\("), re.compile(r"def\s+([A-Za-z_]\w*)\s*\("), re.compile(r"(?:函数|方法|function)\s*(?:名为|叫做|named|name)?\s*([A-Za-z_]\w*)"), re.compile(r"名为\s*([A-Za-z_]\w*)"), re.compile(r"(?:实现|编写|写一个|写|define|implement|write)\s*(?:一个|a|an)?\s*(?:Python\s*)?(?:函数|function)?\s*([A-Za-z_]\w*)")]
    STOP={"python","function","def","implement","write","define","the","a","an","return","code","only"}
    def req_ep(prompt):
        for rx in name_re:
            for m in rx.finditer(prompt or ""):
                if m.group(1).lower() not in STOP: return m.group(1)
        return ""
    def sig_of(prompt):
        for ln in (prompt or "").splitlines():
            m=re.search(r"def\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*:\s*$", ln.strip())
            if m: return "def %s(%s):"%(m.group(1),m.group(2)), m.group(1)
        return "", ""
    def exec_rename(resp, prompt):
        raw=resp or ""; ep=req_ep(prompt); sig,sep=sig_of(prompt); ep=ep or sep
        t=raw; res_=""; 
        defs=top_re.findall(raw)
        if ep and defs and ep not in defs and len(defs)==1:
            t=top_re.sub(lambda m: m.group(0).replace(m.group(1), ep, 1), raw, count=1); res_="rename_def"
        elif ep and not defs and sig:
            body=[ln for ln in raw.splitlines() if ln.strip()]
            if body: t=sig+"\n"+"\n".join(("    "+ln) if ln.strip() else ln for ln in body); res_="wrap_body"
        if not res_: return raw, ""
        # strip fences if needed
        return t, res_
    tasks=[]
    for (v,task),preds in sorted(preds_by.items()):
        if task not in ("code_promptheldout","code_funcdisjoint","code_promptheldout_renamed","code_funcdisjoint_renamed"): continue
        for r in sets.get(task,[]):
            rid=str(r["id"]); raw=preds.get(rid,""); rp,method=exec_rename(raw,r.get("prompt",""))
            tasks.append((v,task,rid,raw,rp,r,method))
    def one(z):
        v,task,rid,raw,rp,r,method=z
        c1,t1,p1=CE.eval_one(raw,r,3); c2,t2,p2=CE.eval_one(rp,r,3)
        return (v,task,rid,c1,t1,p1,method,c2,t2,p2)
    if tasks:
        with ThreadPoolExecutor(max_workers=24) as exx: outs=list(exx.map(one,tasks))
        agg={}
        for v,task,rid,c1,t1,p1,method,c2,t2,p2 in outs:
            a=agg.setdefault((v,task),{"n":0,"comp":0,"tested":0,"pass":0,"exec_applied":0,"exec_comp":0,"exec_pass":0})
            a["n"]+=1; a["comp"]+=int(c1)
            if t1: a["tested"]+=1; a["pass"]+=int(p1)
            if method:
                a["exec_applied"]+=1; a["exec_comp"]+=int(c2)
                if t2 and p2: a["exec_pass"]+=1
        res["code"]={v+"|"+t:{"n":a["n"],"compile":round(100*a["comp"]/a["n"],2),"tested":a["tested"],"pass":a["pass"],"pass_all":round(100*a["pass"]/a["n"],2),"exec_applied":a["exec_applied"],"exec_pass_all":round(100*a["exec_pass"]/a["n"],2)} for (v,t),a in sorted(agg.items())}
    # Go rows strict
    ev_id={str(r["id"]):r for r in sets["identity"]}
    def go_score(path):
        rows=jl(path); preds={str(r.get("id") or r.get("prompt_id")): (r.get("response") or r.get("text") or "") for r in rows}
        ids=[str(r.get("id") or r.get("prompt_id")) for r in rows]; shas=sorted({str(r.get("model_file_sha256") or "")[:12] for r in rows if r.get("model_file_sha256")})
        sc=strict_identity([ev_id[i] for i in ids if i in ev_id],preds)
        return {"n":len(rows),"acc":sc["acc"],"ref":sc["ref"],"nonref":sc["nonref"],"shas":shas}
    for p in sorted(glob.glob(R+"/results/runtime/p0_go_*rows*.jsonl"))+sorted(glob.glob(R+"/results/runtime/p1_*identity_rows.jsonl")):
        res["go"][os.path.basename(p)]=go_score(p)
    res["elapsed_s"]=round(time.time()-t0,1)
    json.dump(res,open(OUT,"w"),indent=1,ensure_ascii=False)
    print(json.dumps({k:res[k] for k in ("checked_utc","identity","ir","code","memory","go","elapsed_s")},indent=1,ensure_ascii=False)[:6500])
if __name__=="__main__": main()
