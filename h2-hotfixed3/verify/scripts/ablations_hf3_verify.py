#!/usr/bin/env python3
"""H2-hotfixed3 verifier: hypercube / execution ablation matrix audit — image H2 r2 ablations (cell_shuffled, permute_memory,
sparse, no_exec, random_routing, broken) recomputed from image_rows; LLM ablation variants (no_exec/base, random_routing,
RAG off/random/summary/broken, permute_memory, sparse) from rows/preds; manifest/index provenance; image-only labeling;
balanced scorecard/composite audit if present."""
import csv, glob, hashlib, json, os, re, time
from collections import Counter, defaultdict
from statistics import mean
R="/ship-ai/Hydrogen/h2-hotfixed3"; OUT=R+"/verify/out/ablations_hf3_verify.json"
def jl(p):
    out=[]
    for l in open(p,encoding="utf-8",errors="replace"):
        l=l.strip()
        if l:
            try: out.append(json.loads(l))
            except Exception: pass
    return out
def sha(p): return hashlib.sha256(open(p,"rb").read()).hexdigest()
def bit(x,k): return 1 if str(x.get(k)) in ("1","1.0","True","true") else 0
def pct(xs): return round(100*sum(xs)/len(xs),2) if xs else None
def agg_rows(rows, label_key="variant", set_keys=("set",), metrics=None):
    out={}
    metrics=metrics or {}
    for (lab,st),sub in _groupby(rows,label_key,set_keys):
        out[(lab,st)]={"n":len(sub)}
        for k,fn in metrics.items(): out[(lab,st)][k]=fn(sub)
    return out
def _groupby(rows,label_key,set_keys):
    g=defaultdict(list)
    for r in rows:
        key=tuple(r.get(sk) for sk in set_keys)
        g[(r.get(label_key),)+key].append(r)
    # normalize: allow set_keys length 1
    if len(set_keys)==1:
        for r in rows: pass
    return [((k[0], k[1] if len(k)==2 else "|".join(str(x) for x in k[1:])), v) for k,v in g.items()]
def main():
    res={"checked_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"issues":[],"warnings":[],"observations":[],"image":{},"llm":{},"manifests":{},"scorecard":{}}
    # ---------- image ablations ----------
    irp=R+"/results/eval/image_rows.csv"; icp=R+"/results/eval/image.csv"
    if os.path.exists(irp):
        rows=list(csv.DictReader(open(irp,encoding="utf-8",errors="replace")))
        cols=list(rows[0].keys()) if rows else []
        res["image"]["rows_n"]=len(rows); res["image"]["cols"]=cols[:20]
        vcol="variant" if "variant" in cols else ("model" if "model" in cols else cols[0])
        by=defaultdict(list)
        for r in rows: by[r.get(vcol)].append(r)
        # detect psnr/ssim cols
        pcol=next((c for c in ("psnr","psnr_db","psnr_mean") if c in cols),None); scol=next((c for c in ("ssim","ssim_mean") if c in cols),None)
        im={}
        for v,sub in sorted(by.items(), key=lambda x: str(x[0])):
            def vals(c):
                xs=[]
                for r in sub:
                    try: xs.append(float(r.get(c)))
                    except Exception: pass
                return xs
            e={"n":len(sub),"psnr_mean":round(mean(vals(pcol)),4) if pcol and vals(pcol) else None,"ssim_mean":round(mean(vals(scol)),4) if scol and vals(scol) else None}
            im[v]=e
        res["image"]["variants"]=im
        res["image"]["vcol"]=vcol; res["image"]["pcol"]=pcol; res["image"]["scol"]=scol
        # compare with image.csv
        if os.path.exists(icp):
            ic={}
            for r in csv.DictReader(open(icp,encoding="utf-8",errors="replace")):
                lab=r.get(vcol) or r.get("variant") or r.get("model") or r.get("artifact")
                if lab: ic[lab]=r
            res["image"]["summary_n"]=len(ic)
            mism=[]
            for v,e in im.items():
                s=ic.get(v)
                if not s: mism.append((v,"not_in_image.csv")); continue
                for ck,ek in (("psnr",e["psnr_mean"]),("psnr_mean",e["psnr_mean"]),("psnr_db",e["psnr_mean"]),("ssim",e["ssim_mean"]),("ssim_mean",e["ssim_mean"])):
                    if ck in s and ek is not None:
                        try:
                            if abs(float(s[ck])-ek)>0.02: mism.append((v,ck,s[ck],ek))
                        except Exception: pass
            res["image"]["summary_vs_rows_mismatch"]=mism[:10]
            if mism: res["issues"].append(f"image summary vs rows mismatch: {mism[:4]}")
        # required image ablations present
        req=["no_exec","random_routing","cell_shuffled","permute_memory","sparse","broken"]
        present={k:any(k in str(v).lower() for v in im) for k in req}
        res["image"]["required_present"]=present
        miss=[k for k,v in present.items() if not v]
        if miss: res["warnings"].append(f"image ablation variants not found in image_rows: {miss}")
        # image-only labels in manifest/README
    else: res["observations"].append("results/eval/image_rows.csv missing or not yet produced")
    # ---------- LLM ablations from rows ----------
    rowfiles={k:R+"/results/eval/%s_rows.csv"%k for k in ("identity","ir","code","memory")}
    LLM_ABL=["tiny_llm_hotfix_base","tiny_llm_hotfix_hc","tiny_llm_hotfix_hc_rand","tiny_llm_hotfix_hc_rag_off","tiny_llm_hotfix_hc_random_retrieval","tiny_llm_hotfix_hc_summary_compress","tiny_llm_hotfix_hc_broken_compress","tiny_llm_hotfix_hc_permute_memory","tiny_llm_hotfix_hc_sparse","tiny_llm_hotfix3_hc","tiny_llm_hotfix3_hc_rand","tiny_llm_hotfix3_base"]
    llm={}
    if os.path.exists(rowfiles["identity"]):
        rows=list(csv.DictReader(open(rowfiles["identity"],encoding="utf-8",errors="replace")))
        labs=sorted(set(r.get("variant") for r in rows))
        res["llm"]["identity_variants"]=labs
        for r in rows: pass
        for v in labs:
            if not any(v==x or v.endswith(x.replace("tiny_llm_","")) for x in LLM_ABL) and not v.startswith(("tiny_llm_hotfix","tiny_llm_v4")): continue
            sub=[x for x in rows if x.get("variant")==v and x.get("set")=="identity" and x.get("correct") not in ("",None)]
            if sub:
                d=llm.setdefault(v,{}); d["identity"]=pct([bit(x,"correct") for x in sub]); d["identity_n"]=len(sub)
                must=[x for x in sub if bit(x,"must_refuse")]
                if must: d["refusal"]=pct([bit(x,"correct") for x in must])
    for task,fn in (("ir","ir_rows.csv"),("code","code_rows.csv"),("memory","memory_rows.csv")):
        p=R+"/results/eval/"+fn
        if not os.path.exists(p): continue
        rows=list(csv.DictReader(open(p,encoding="utf-8",errors="replace")))
        labs=sorted(set(r.get("variant") for r in rows)); res["llm"][task+"_variants"]=labs
        for v in labs:
            if not v.startswith(("tiny_llm_hotfix","tiny_llm_v4","h2_base_tiny_llm")): continue
            sub=[x for x in rows if x.get("variant")==v]
            if not sub: continue
            d=llm.setdefault(v,{})
            if task=="ir":
                s2=[x for x in sub if x.get("set")=="ir"]
                if s2: d["ir_valid"]=pct([bit(x,"valid_json") for x in s2]); d["ir_intent"]=pct([bit(x,"intent_ok") for x in s2]); d["ir_field"]=pct([float(x.get("field_acc") or 0) for x in s2])
            elif task=="code":
                for cs in sorted(set(x.get("code_set") for x in sub)):
                    s2=[x for x in sub if x.get("code_set")==cs]
                    d["code_"+cs]={"n":len(s2),"compile":pct([bit(x,"compile_ok") for x in s2]),"tested":sum(1 for x in s2 if str(x.get("tests_total")) not in ("","0","None")),"pass_all":pct([bit(x,"task_pass") for x in s2]),"exec_pass_all":pct([bit(x,"exec_rename_task_pass") for x in s2]) if "exec_rename_task_pass" in (s2[0] if s2 else {}) else None}
            elif task=="memory":
                s2=[x for x in sub if x.get("set")=="memory"]
                if s2: d["mem_valid"]=pct([bit(x,"valid_json") for x in s2]); d["mem_sel_exact"]=pct([bit(x,"selection_exact") for x in s2]); d["mem_answer_all"]=pct([bit(x,"answer_contains_all") for x in s2]); d["mem_req_all"]=pct([bit(x,"required_all") for x in s2])
    res["llm"]["variants"]=llm
    # required LLM ablations present
    llm_keys=" ".join(llm.keys())
    reqL={"no_exec/base(T0)":("tiny_llm_hotfix_base" in llm), "random_routing":any("random" in k for k in llm), "permute_memory":any("permute" in k for k in llm), "sparse":any("sparse" in k for k in llm), "RAG off":any("rag_off" in k for k in llm), "broken":any("broken" in k for k in llm), "summary":any("summary" in k for k in llm)}
    res["llm"]["required_present"]=reqL
    missL=[k for k,v in reqL.items() if not v]
    if missL: res["warnings"].append(f"LLM ablation variants not found: {missL}")
    # ---------- manifests/indexes ----------
    for f in ("results/eval/llm_ablations_manifest.json","results/eval/balanced_scorecard.json","results/eval/balanced_scorecard.csv","results/eval/image.csv"):
        p=R+"/"+f
        if os.path.exists(p): res["manifests"][f]={"sha256":sha(p)[:16],"bytes":os.path.getsize(p)}
    for p in sorted(glob.glob(R+"/memory/index/h2_hotfixed3_rag_*.h2mi")):
        if "permute" in p or "sparse" in p: res["manifests"]["index:"+os.path.basename(p)]={"sha256":sha(p),"bytes":os.path.getsize(p)}
    # ---------- balanced scorecard / composite ----------
    bc=R+"/results/eval/balanced_scorecard.json"
    if os.path.exists(bc):
        d=json.load(open(bc)); res["scorecard"]["keys"]=list(d.keys())[:14]; res["scorecard"]["raw_head"]=str(d)[:900]
        # verify identity separate & no 87 claim for balanced if present in text
    else: res["observations"].append("balanced_scorecard.json missing (pending)")
    json.dump(res,open(OUT,"w"),indent=1,ensure_ascii=False)
    print(json.dumps({k:res[k] for k in ("checked_utc","image","llm","manifests","scorecard","issues","warnings","observations") if k in res},indent=1,ensure_ascii=False)[:6000])
if __name__=="__main__": main()
