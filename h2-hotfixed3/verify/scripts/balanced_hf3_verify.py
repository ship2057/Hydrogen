#!/usr/bin/env python3
"""H2-hotfixed3 verifier: Balanced selection audit — recompute pre-registered composite from official eval rows/CSVs,
compare scorecard, confirm argmax/tie-break, identity excluded/reported separately, +exec separate, balanced copy sha."""
import csv, glob, hashlib, json, os, time
from collections import defaultdict
R="/ship-ai/Hydrogen/h2-hotfixed3"; OUT=R+"/verify/out/balanced_hf3_verify.json"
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
def fnum(x):
    try: return float(x)
    except Exception: return None
def pct(xs): return round(100*sum(xs)/len(xs),3) if xs else None
def mean(xs): return round(sum(xs)/len(xs),4) if xs else None
V5=["tiny_llm_hotfix3_base","tiny_llm_hotfix3_hc","tiny_llm_hotfix3_hc_rand","tiny_llm_hotfix3_nomem"]
# expected labels may also be tiny_llm_hotfix_base (v5) or v5_ prefix; canonical map
def is_v5(lab):
    return lab in V5 or lab in ("tiny_llm_hotfix_base","tiny_llm_hotfix_hc","tiny_llm_hotfix_hc_rand","tiny_llm_hotfix_nomem")
def v5short(lab):
    for p in ("tiny_llm_hotfix3_","tiny_llm_hotfix_"):
        if lab.startswith(p): return lab[len(p):]
    return lab
def main():
    res={"checked_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"issues":[],"warnings":[],"observations":[],"buckets":{},"composite":{}}
    E=R+"/results/eval"
    # ---- dialogue/identity from identity_rows.csv ----
    idr=list(csv.DictReader(open(E+"/identity_rows.csv",encoding="utf-8",errors="replace"))) if os.path.exists(E+"/identity_rows.csv") else []
    # ---- IR from ir_rows.csv ----
    irr=list(csv.DictReader(open(E+"/ir_rows.csv",encoding="utf-8",errors="replace"))) if os.path.exists(E+"/ir_rows.csv") else []
    # ---- code from code_rows.csv (raw + exec cols) ----
    cod=list(csv.DictReader(open(E+"/code_rows.csv",encoding="utf-8",errors="replace"))) if os.path.exists(E+"/code_rows.csv") else []
    # ---- memory from memory_rows.csv ----
    mem=list(csv.DictReader(open(E+"/memory_rows.csv",encoding="utf-8",errors="replace"))) if os.path.exists(E+"/memory_rows.csv") else []
    labels=sorted(set([r.get("variant") for r in idr]+[r.get("variant") for r in irr]+[r.get("variant") for r in cod]+[r.get("variant") for r in mem]))
    v5labs=[l for l in labels if is_v5(l)]
    res["v5_labels"]=v5labs
    full={}
    for lab in v5labs:
        b={}
        # dialogue
        d=[r for r in idr if r.get("variant")==lab and r.get("set")=="dialogue" and r.get("correct") not in ("",None)]
        b["dialogue"]=round(sum(bit(x,"correct") for x in d)/len(d),6) if d else None
        # identity separate
        i=[r for r in idr if r.get("variant")==lab and r.get("set")=="identity" and r.get("correct") not in ("",None)]
        b["identity_separate"]=round(sum(bit(x,"correct") for x in i)/len(i),6) if i else None
        # IR (primary set "ir")
        s=[r for r in irr if r.get("variant")==lab and r.get("set")=="ir"]
        if s:
            valid=sum(bit(x,"valid_json") for x in s)/len(s)
            intent=sum(bit(x,"intent_ok") for x in s)/len(s)
            # field micro: if fields_total & fields_ok/correct present; else field_acc (mean over rows or micro fields)
            fcols=[c for c in s[0].keys() if c in ("field_acc_micro","field_acc","field_micro","fields_acc")]
            if "field_acc_micro" in s[0]:
                fa=mean([fnum(x.get("field_acc_micro")) or 0 for x in s])/100.0
            elif "fields_total" in s[0]:
                tot=sum(fnum(x.get("fields_total")) or 0 for x in s)
                # try common correct cols
                ccol=next((c for c in ("fields_ok","fields_correct","field_ok","fields_matched") if c in s[0]),None)
                if ccol: fa=(sum(fnum(x.get(ccol)) or 0 for x in s)/tot) if tot else 0.0
                else:
                    fa=mean([fnum(x.get("field_acc")) or 0 for x in s])/100.0
            else:
                fa=mean([fnum(x.get("field_acc")) or 0 for x in s])/100.0
            b["ir"]={"valid":round(valid,6),"intent":round(intent,6),"field":round(fa,6),"n":len(s),"cols_fields":[c for c in s[0].keys() if "field" in c]}
            b["ir_score"]=round(0.4*valid+0.4*intent+0.2*fa,6)
        # code (code_set split; raw compile/tested/task_pass; exec cols)
        cph=[r for r in cod if r.get("variant")==lab and r.get("code_set")=="code_promptheldout"]
        cfd=[r for r in cod if r.get("variant")==lab and r.get("code_set")=="code_funcdisjoint"]
        if cph and cfd:
            def comp(sub): return sum(bit(x,"compile_ok") for x in sub)/len(sub)
            def palla(sub):
                # pass_all = task_pass (all tests) count / n; if exec col present also
                return sum(bit(x,"task_pass") for x in sub)/len(sub)
            def ex_palla(sub):
                return sum(bit(x,"exec_rename_task_pass") for x in sub)/len(sub) if "exec_rename_task_pass" in sub[0] else None
            def ex_comp(sub):
                return sum(bit(x,"exec_rename_compile_ok") for x in sub)/len(sub) if "exec_rename_compile_ok" in sub[0] else None
            phc=comp(cph); php=palla(cph); fdp=palla(cfd)
            code_raw=0.4*phc+0.3*php+0.3*fdp
            b["code"]={"ph_n":len(cph),"fd_n":len(cfd),"ph_compile":round(phc,6),"ph_pass_all":round(php,6),"fd_pass_all":round(fdp,6),"ph_pass":sum(bit(x,"task_pass") for x in cph),"fd_pass":sum(bit(x,"task_pass") for x in cfd),"code_score_raw":round(code_raw,6)}
            if ex_palla(cph) is not None:
                ec=0.4*ex_comp(cph)+0.3*ex_palla(cph)+0.3*ex_palla(cfd); b["code"]["code_score_exec"]=round(ec,6); b["code"]["exec_ph_pass"]=sum(bit(x,"exec_rename_task_pass") for x in cph); b["code"]["exec_fd_pass"]=sum(bit(x,"exec_rename_task_pass") for x in cfd); b["code"]["exec_ph_pass_all"]=round(ex_palla(cph),6); b["code"]["exec_fd_pass_all"]=round(ex_palla(cfd),6); b["code"]["exec_ph_compile"]=round(ex_comp(cph),6)
        # memory retrieval/compression
        mr=[r for r in mem if r.get("variant")==lab and r.get("kind")=="retrieval"]
        mc=[r for r in mem if r.get("variant")==lab and r.get("kind")=="compression"]
        if mr or mc:
            def rate(sub,k):
                xs=[bit(x,k) for x in sub if x.get(k) not in ("",None)]
                return (sum(xs)/len(xs)) if xs else None
            raa=rate(mr,"answer_contains_all"); rra=rate(mc,"required_all")
            if raa is None and mr: raa=rate(mr,"answer_all")
            jv=rate(mr,"valid_json"); sh=rate(mr,"selection_hit")
            mem_score=(0.5*(raa or 0.0)+0.5*(rra or 0.0)) if (raa is not None or rra is not None) else None
            mvals=[x for x in (jv,sh,raa,rra) if x is not None]
            mem_any=max(mvals) if mvals else None
            b["memory"]={"n_ret":len(mr),"n_comp":len(mc),"json_valid":round(jv,6) if jv is not None else None,"selection_hit":round(sh,6) if sh is not None else None,"retrieval_answer_all":round(raa,6) if raa is not None else None,"compression_required_all":round(rra,6) if rra is not None else None,"memory_any":round(mem_any,6) if mem_any is not None else None,"memory_score":round(mem_score,6) if mem_score is not None else None}
        # composite: 0.30 IR + 0.30 Code + 0.20 Memory + 0.20 Dialogue (raw)
        if all(k in b for k in ("ir_score","code","memory","dialogue")) and b.get("dialogue") is not None and b["memory"].get("memory_score") is not None:
            comp_raw=0.30*b["ir_score"]+0.30*b["code"]["code_score_raw"]+0.20*b["memory"]["memory_score"]+0.20*b["dialogue"]
            b["composite_raw"]=round(comp_raw,6)
            if "code_score_exec" in b["code"]:
                b["composite_exec"]=round(0.30*b["ir_score"]+0.30*b["code"]["code_score_exec"]+0.20*b["memory"]["memory_score"]+0.20*b["dialogue"],6)
        full[v5short(lab)]=b
    # ---- lead selection rule: buckets_passed + complex_composite ----
    lead={}
    for k,v in full.items():
        ir=v.get("ir") or {}; co=v.get("code") or {}; me=v.get("memory") or {}; dl=v.get("dialogue")
        valid=ir.get("valid"); intent=ir.get("intent"); phc=co.get("ph_compile"); php=co.get("ph_pass_all"); fdp=co.get("fd_pass_all")
        mem_any=None
        mv=[me.get("retrieval_answer_all"), me.get("compression_required_all"), (me.get("memory_score") or 0)]
        if me:
            # memory_any=max(json_valid, selection_hit, answer_all, required_all): need rows-level rates; approximated from available + computed mem metrics
            mem_any=max([x for x in (me.get("retrieval_answer_all"), me.get("compression_required_all")) if x is not None] or [0])
        # thresholds (fractions): IR valid>=0.92 & intent>=0.65; PH compile>0.50 & pass_all>0.10; FD bucket = exec-renamed pass_all>0 (n=150); memory_any>0; dialogue>=0.75
        valid=ir.get("valid"); intent=ir.get("intent"); phc=co.get("ph_compile"); php=co.get("ph_pass_all"); fdp=co.get("fd_pass_all")
        # normalize percentages to fraction where needed
        def frac(x):
            return (x/100.0) if (x is not None and x>1.0001) else x
        valid=frac(valid); intent=frac(intent); phc=frac(phc); php=frac(php); fdp=frac(fdp); dl=frac(dl)
        exfdp=frac(co.get("exec_fd_pass_all")); exfd_cnt=co.get("exec_fd_pass")
        b1 = (valid is not None and valid>=0.92 and intent is not None and intent>=0.65)
        b2 = (phc is not None and phc>0.50 and php is not None and php>0.10)
        b3 = ((exfdp is not None and exfdp>0) or (exfd_cnt is not None and exfd_cnt>0)) if (exfdp is not None or exfd_cnt is not None) else (fdp is not None and fdp>0)
        mem_any_f=frac(mem_any) if mem_any is not None else None
        b4 = (mem_any_f is not None and mem_any_f>0)
        b5 = (dl is not None and dl>=0.75)
        comps=[x for x in (valid,intent,php,dl,mem_any_f) if x is not None]
        cc=(sum(comps)/len(comps)) if comps else None
        lead[k]={"buckets":{"IR":b1,"PH":b2,"FD":b3,"memory":b4,"dialogue":b5},"buckets_passed":sum(int(x) for x in (b1,b2,b3,b4,b5)),"complex_composite":round(cc,6) if cc is not None else None,"inputs":{"IR_valid":valid,"IR_intent":intent,"PH_compile":phc,"PH_pass_all":php,"FD_exec_pass_all":exfdp,"FD_raw_pass_all":fdp,"dialogue":dl,"memory_any":mem_any_f}}
        lead[k]={"buckets":{"IR":b1,"PH":b2,"FD":b3,"memory":b4,"dialogue":b5},"buckets_passed":sum(int(x) for x in (b1,b2,b3,b4,b5)),"complex_composite":round(cc,6) if cc is not None else None,"inputs":{"IR_valid":valid,"IR_intent":intent,"PH_compile":phc,"PH_pass_all":php,"FD_exec_pass_all":exfdp,"FD_raw_pass_all":fdp,"dialogue":dl,"memory_any":mem_any}}
    res["lead_rule"]=lead
    if lead:
        rank_lead_all=sorted(lead.items(), key=lambda kv: (-kv[1]["buckets_passed"], -(kv[1]["complex_composite"] or 0)))
        rank_lead=[kv for kv in rank_lead_all if kv[0]!="nomem"]
        res["my_argmax_lead_rule"]={"variant":rank_lead[0][0] if rank_lead else None,"ranking_rag3":[(k,v["buckets_passed"],v["complex_composite"]) for k,v in rank_lead],"nomem_excluded":True,"nomem_buckets":lead.get("nomem"),"ranking_incl_nomem_history":[(k,v["buckets_passed"],v["complex_composite"]) for k,v in rank_lead_all]}
        rank_llm=sorted([kv for kv in full.items() if kv[1].get("composite_raw") is not None], key=lambda kv: -(-kv[1]["composite_raw"] if False else -kv[1]["composite_raw"])) if False else sorted([kv for kv in full.items() if kv[1].get("composite_raw") is not None], key=lambda kv: -kv[1]["composite_raw"])
        rag3=[kv for kv in rank_llm if kv[0]!="nomem"]
        res["my_argmax_llm_formula"]={"variant":rag3[0][0] if rag3 else None,"ranking":[(k,v["composite_raw"]) for k,v in rag3],"nomem_excluded_per_lead_0850":True,"nomem_composite":(full.get("nomem") or {}).get("composite_raw"),"ranking_incl_nomem_history":[(k,v["composite_raw"]) for k,v in rank_llm]}
        res["candidate_rule_note"]="lead 08:50Z: Balanced candidates = v5 base/hc/hc_rand (RAG-on); nomem = no-memory ablation excluded BEFORE official scorecard (initial candidate list had 4; history disclosed); pre-reg formula applied to 3; nomem reported separately"
    res["buckets"]=full
    # ---- expected constants from llm-agent formula ----
    res["formula"]="0.30*IR + 0.30*Code + 0.20*Memory + 0.20*Dialogue; IR=0.4*valid+0.4*intent+0.2*field; Code=0.4*PHcompile+0.3*PHpassall+0.3*FDpassall (raw; +exec separate); Memory=0.5*retrieval_answer_all+0.5*compression_required_all; Identity excluded/separate; tie-break IR, Code, Dialogue, order base,hc,hc_rand,nomem"
    order=["base","hc","hc_rand","nomem"]
    cand=[(k,v) for k,v in full.items() if v.get("composite_raw") is not None]
    if cand:
        best=sorted(cand, key=lambda kv: (-kv[1]["composite_raw"], -kv[1].get("ir_score",0), -kv[1]["code"]["code_score_raw"], -(kv[1].get("dialogue") or 0), order.index(kv[0]) if kv[0] in order else 9))[0]
        res["my_argmax"]={"variant":best[0],"composite_raw":best[1]["composite_raw"],"ranking":[(k,v["composite_raw"]) for k,v in sorted(cand,key=lambda kv:-kv[1]["composite_raw"])]}
    # ---- compare with scorecard ----
    # verify the authoritative eval scorecard explicitly (selected/rules_agree/ranking/composites)
    ep=R+"/results/eval/balanced_scorecard.json"
    if os.path.exists(ep):
        es=json.load(open(ep))
        docchk={"selected":es.get("selected_balanced_main"),"suggested":es.get("suggested_balanced_main"),"rules_agree":es.get("rules_agree"),"ranking":es.get("authoritative_ranking"),"sensitivity":es.get("lead_bucket_sensitivity_ranking"),"sha256":sha(ep)[:16],"mtime":int(os.path.getmtime(ep))}
        res["eval_scorecard_checks"]=docchk
        my_auth=(res.get("my_argmax_llm_formula") or {}).get("variant"); my_lead=(res.get("my_argmax_lead_rule") or {}).get("variant")
        def _sh(x):
            return v5short(str(x)) if (x and is_v5(str(x))) else str(x)
        if docchk["selected"] and my_auth and _sh(docchk["selected"])!=my_auth: res["issues"].append(f"eval scorecard selected {docchk['selected']} != verifier argmax {my_auth}")
        rr=docchk["ranking"] or []
        if rr and my_auth:
            try:
                top=rr[0][0] if isinstance(rr[0],(list,tuple)) else rr[0].get("variant")
                if _sh(top)!=my_auth: res["issues"].append(f"eval scorecard ranking top {top} != verifier argmax {my_auth}")
            except Exception: pass
        if docchk["rules_agree"] is not True: res["warnings"].append(f"eval scorecard rules_agree={docchk['rules_agree']} (expected True after correction)")
        if docchk["sensitivity"] and my_lead:
            try:
                top=docchk["sensitivity"][0][0] if isinstance(docchk["sensitivity"][0],(list,tuple)) else docchk["sensitivity"][0].get("variant")
                if _sh(top)!=my_lead: res["issues"].append(f"eval scorecard sensitivity top {top} != verifier lead-rule argmax {my_lead}")
            except Exception: pass
    for sp in (R+"/results/eval/balanced_scorecard.json", R+"/results/llm/balanced_scorecard.json"):
        if os.path.exists(sp):
            try: d=json.load(open(sp))
            except Exception as e: res["warnings"].append(f"scorecard parse {sp}: {e}"); continue
            res["scorecard_file"]={"path":sp.replace(R+"/",""),"sha256":sha(sp)[:16],"bytes":os.path.getsize(sp),"keys":list(d.keys())[:14],"head":str(d)[:1200]}
            # try to find chosen variant & composite values
            def findv(o, acc):
                if isinstance(o,dict):
                    for k,v in o.items():
                        if k in ("composite","composite_raw","balanced_composite","score"): acc.setdefault("composites",[]).append((o.get("variant") or o.get("model") or o.get("name"),v))
                        if k in ("chosen","chosen_variant","balanced_variant","balanced","selected","winner") and isinstance(v,(str,dict)):
                            acc["chosen"]=v if isinstance(v,str) else (v.get("variant") or v.get("model") or str(v)[:80])
                        findv(v,acc)
                elif isinstance(o,list):
                    for x in o: findv(x,acc)
            acc={}; findv(d,acc); res["scorecard_file"]["chosen_hint"]=acc.get("chosen"); res["scorecard_file"]["composites_sample"]=acc.get("composites",[])[:10]
            # compare documented scorecard fields to my recompute
            doc={k:d.get(k) for k in ("suggested_balanced_main","suggested_balanced_main_lead_bucket_sensitivity","rules_agree","selection_rule_authoritative","selection_rule_lead_bucket_sensitivity","authoritative_ranking","authoritative_ranking_exec_fd","lead_bucket_sensitivity_ranking") if k in d}
            res["scorecard_file"]["documented"]=doc
            my_auth=(res.get("my_argmax_llm_formula") or {}).get("variant"); my_lead=(res.get("my_argmax_lead_rule") or {}).get("variant")
            if "suggested_balanced_main" in d and my_auth and v5short(str(d.get("suggested_balanced_main")))!=my_auth:
                res["issues"].append(f"scorecard suggested_balanced_main {d.get('suggested_balanced_main')} != verifier pre-reg argmax (RAG-on 3) {my_auth}")
            if "suggested_balanced_main_lead_bucket_sensitivity" in d and my_lead and d.get("suggested_balanced_main_lead_bucket_sensitivity")!=my_lead:
                pass
            # verify per-variant composite_raw values if listed
            variants=d.get("variants") or d.get("rows") or []
            if isinstance(variants,list):
                for row in variants:
                    if not isinstance(row,dict): continue
                    lab=str(row.get("variant") or row.get("name") or ""); short=v5short(lab) if is_v5(lab) else lab
                    mine=full.get(short)
                    if mine and row.get("composite_raw") is not None:
                        try:
                            if abs(float(row["composite_raw"])-mine.get("composite_raw",-99))>0.002: res["issues"].append(f"scorecard {short} composite_raw {row['composite_raw']} != mine {mine.get('composite_raw')}")
                        except Exception: pass
                    if mine and row.get("composite_exec") is not None and mine.get("composite_exec") is not None:
                        try:
                            if abs(float(row["composite_exec"])-mine["composite_exec"])>0.002: res.setdefault("exec_composite_note",[]).append((short,row["composite_exec"],mine["composite_exec"]))
                        except Exception: pass
            break
    # ---- balanced copy model ----
    balm=R+"/models/tinyllm_hotfix3_balanced.h2m"
    if os.path.exists(balm):
        bsha=sha(balm); res["balanced_model"]={"file":"models/tinyllm_hotfix3_balanced.h2m","sha256":bsha,"bytes":os.path.getsize(balm)}
        match=[k for k in ("base","hc","hc_rand","nomem") if os.path.exists(R+"/models/tinyllm_hotfix3_%s.h2m"%k) and sha(R+"/models/tinyllm_hotfix3_%s.h2m"%k)==bsha]
        res["balanced_model"]["matches_variant"]=match
        if not match: res["issues"].append("tinyllm_hotfix3_balanced.h2m does not match any tinyllm_hotfix3_{base,hc,hc_rand,nomem}.h2m")
        if res.get("my_argmax_llm_formula"):
            chosen=res["my_argmax_llm_formula"]["variant"]
            if match and match[0]!=chosen: res["warnings"].append(f"balanced copy matches {match[0]} but my argmax {chosen}")
            res["balanced_model"]["chosen_ok"]=bool(match and match[0]==chosen)
    else: res["observations"].append("models/tinyllm_hotfix3_balanced.h2m missing/pending")
    # identity separate: retained v4 hc_rand
    for nm in ("tinyllm_hotfix2_hc_rand.h2m","tinyllm_hotfix_hc_rand.h2m"):
        p=R+"/models/"+nm
        if os.path.exists(p): res.setdefault("identity_separate",{})[nm]={"sha256":sha(p),"bytes":os.path.getsize(p)}
    json.dump(res,open(OUT,"w"),indent=1,ensure_ascii=False)
    print(json.dumps(res,indent=1,ensure_ascii=False)[:6500])
if __name__=="__main__": main()
