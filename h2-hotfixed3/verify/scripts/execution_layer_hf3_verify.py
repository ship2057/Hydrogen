#!/usr/bin/env python3
"""H2-hotfixed3 verifier: execution layer audit — deterministic code rename/repair (vectors, postprocess selftest, independent
implementation, Go -code-rename if available), raw-vs-repaired code metrics recompute (PH/FD/renamed sets), IR fallback policy
& routed metrics recompute, source scan (no eval IDs/answers), headline separation checks."""
import csv, glob, hashlib, importlib.util, json, os, re, subprocess, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import codeeval_hf3 as CE
from concurrent.futures import ThreadPoolExecutor
ROOT="/ship-ai/Hydrogen/h2-hotfixed3"; OUT=ROOT+"/verify/out"
def jl(p):
    out=[]
    try:
        for l in open(p,encoding="utf-8",errors="replace"):
            l=l.strip()
            if l:
                try: out.append(json.loads(l))
                except Exception: pass
    except Exception: pass
    return out
def sha(p):
    h=hashlib.sha256(); h.update(open(p,"rb").read()); return h.hexdigest()
# ---------- independent postprocess implementation (from semantics, not importing postprocess) ----------
TOP_DEF_RE=re.compile(r"^def\s+([A-Za-z_]\w*)\s*\(", re.M)
FENCE_RE=re.compile(r"\x60\x60\x60(?:python|py)?\s*(.*?)\x60\x60\x60", re.S|re.I)
NAME_PATS=[re.compile(r"(?:函数签名|签名|Signature|signature)\s*[:：]?\s*def\s+([A-Za-z_]\w*)\s*\("), re.compile(r"def\s+([A-Za-z_]\w*)\s*\("), re.compile(r"(?:函数|方法|function)\s*(?:名为|叫做|named|name)?\s*([A-Za-z_]\w*)"), re.compile(r"名为\s*([A-Za-z_]\w*)"), re.compile(r"(?:实现|编写|写一个|写|define|implement|write)\s*(?:一个|a|an)?\s*(?:Python\s*)?(?:函数|function)?\s*([A-Za-z_]\w*)")]
STOP={"python","function","def","implement","write","define","the","a","an","return","code","only"}
def my_entry(prompt):
    for rx in NAME_PATS:
        for m in rx.finditer(prompt or ""):
            if m.group(1).lower() not in STOP: return m.group(1)
    return ""
def my_sig(prompt):
    for ln in (prompt or "").splitlines():
        m=re.search(r"def\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*:\s*$", ln.strip())
        if m: return "def %s(%s):"%(m.group(1),m.group(2)), m.group(1)
    return "", ""
def my_repair(resp, prompt):
    raw=resp or ""; ep=my_entry(prompt); sig,sep=my_sig(prompt); ep=ep or sep
    defs=TOP_DEF_RE.findall(raw); go=raw
    if ep and defs and ep not in defs:
        go=TOP_DEF_RE.sub(lambda m: m.group(0).replace(m.group(1), ep, 1), raw, count=1)
    t=raw; fenced=False
    m=FENCE_RE.search(t)
    if m: t=m.group(1).strip("\n"); fenced=True
    elif "\x60\x60\x60" in t:
        parts=t.split("\x60\x60\x60")
        if len(parts)>=2:
            body=parts[1]
            if "\n" in body: body=body.split("\n",1)[1]
            t=body.strip("\n"); fenced=True
    defs2=TOP_DEF_RE.findall(t); changed=fenced; kind="fence_strip" if fenced else "none"
    if ep and not defs2:
        body=[ln for ln in t.splitlines() if ln.strip()]
        if body and sig:
            t=sig+"\n"+"\n".join(("    "+ln) if ln.strip() else ln for ln in body); changed=True; kind="prepend_signature"
    elif ep and defs2 and ep not in defs2:
        t=TOP_DEF_RE.sub(lambda m: m.group(0).replace(m.group(1), ep, 1), t, count=1); changed=True; kind="rename"
    def comp(x):
        try: compile(x,"<r>","exec"); return True
        except Exception: return False
    compiled=comp(t)
    if changed and not compiled:
        lines=t.rstrip().splitlines()
        for _ in range(8):
            if not lines: break
            lines=lines[:-1]; cand="\n".join(lines)+"\n"
            if comp(cand): t=cand; kind=kind+"+trim"; compiled=True; break
    return {"text": t if changed else raw, "kind": kind, "entrypoint": ep, "compiled": compiled, "go_rename_text": go}
def extract_code(text):
    F=chr(96)*3
    if not isinstance(text,str): return ""
    t=text.replace("\r\n","\n")
    fs=re.findall(F+r"(?:python|py)?\s*\n(.*?)"+F, t, flags=re.S)
    if fs: t=max(fs,key=len)
    return t.strip("\n")
def run_code(tc, code, timeout=3):
    with tempfile.TemporaryDirectory(prefix="hfx3e_") as td:
        p=os.path.join(td,"solution.py")
        try:
            open(p,"w").write(code); c=subprocess.run([sys.executable,"-m","py_compile",p],capture_output=True,timeout=timeout)
        except Exception: return False, False
        if c.returncode!=0: return False, False
        if not tc: return True, None
        try:
            r=subprocess.run([sys.executable,"-c",tc],cwd=td,capture_output=True,timeout=timeout); return True, r.returncode==0
        except Exception: return True, False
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
    n=len(rows); valid=intent=0
    for r in rows:
        o=ext_json(preds.get(str(r["id"]),"")); e=r.get("expected") or {}
        valid+=int(o is not None)
        intent+=int(o is not None and str(o.get("intent"))==str(e.get("intent")))
    return {"n":n,"valid":round(100*valid/n,2) if n else None,"intent":round(100*intent/n,2) if n else None}
def main():
    res={"checked_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"issues":[],"warnings":[],"observations":[],"vectors":{},"selftest":{},"adversarial":{},"go_rename":{},"exec":{},"source_scan":{}}
    # ---------- 1) vectors ----------
    vp=ROOT+"/llm_train/rename_vectors_hotfixed3.json"
    vec=json.load(open(vp)) if os.path.exists(vp) else None
    if vec:
        cases=vec.get("cases") or []
        spec=importlib.util.spec_from_file_location("pp_h3", ROOT+"/llm_train/postprocess.py"); pp=importlib.util.module_from_spec(spec); spec.loader.exec_module(pp)
        ok_my=ok_pp=ok_go=0; mism=[]
        for i,c in enumerate(cases):
            mine=my_repair(c.get("response_raw",""), c.get("prompt",""))
            ppr=pp.repair_code(c.get("response_raw",""), c.get("prompt",""))
            exp_py=c.get("python_repair_text"); exp_go=c.get("go_rename_text"); exp_kind=c.get("kind"); exp_ep=c.get("entrypoint")
            a=(mine["text"]==exp_py); b=(ppr["text"]==exp_py)
            g=(mine["go_rename_text"]==exp_go and ppr["go_rename_text"]==exp_go)
            ok_my+=int(a); ok_pp+=int(b); ok_go+=int(g)
            if not (a and b and g and mine["kind"]==exp_kind and ppr["kind"]==exp_kind and mine["entrypoint"]==exp_ep):
                mism.append({"i":i,"kind":exp_kind,"my_text_ok":a,"pp_text_ok":b,"go_ok":g,"my_kind":mine["kind"],"pp_kind":ppr["kind"],"my_ep":mine["entrypoint"],"exp_ep":exp_ep})
        res["vectors"]={"n":len(cases),"sha256":sha(vp),"my_repair_ok":ok_my,"postprocess_ok":ok_pp,"go_rename_ok":ok_go,"mismatches":mism[:8]}
        if ok_my!=len(cases) or ok_pp!=len(cases) or ok_go!=len(cases): res["issues"].append(f"vector mismatch my={ok_my}/{len(cases)} pp={ok_pp}/{len(cases)} go={ok_go}/{len(cases)}")
        # postprocess self-test
        r=subprocess.run([sys.executable, ROOT+"/llm_train/postprocess.py","--self-test"],capture_output=True,text=True,timeout=30)
        res["selftest"]={"rc":r.returncode,"out":r.stdout[-400:],"ok":("self-test 3/3" in r.stdout)}
        if not res["selftest"]["ok"]: res["issues"].append(f"postprocess self-test failed: {r.stdout[-120:]}")
        # adversarial cases
        adv=[("请实现函数 foo(a) ：返回 a。\n函数签名: def foo(a):","def bar(a):\n    return a\n","rename","foo"),
             ("请实现函数 foo(a) ：返回 a。\n函数签名: def foo(a):","def foo(a):\n    # def not_a_def(x):\n    return a\n","none","foo"),
             ("Write a Python function clamp(x):\nSignature: def clamp(x):","return x","prepend_signature","clamp"),
             ("请实现函数 foo(a) ：返回 a。\n函数签名: def foo(a):","\x60\x60\x60python\ndef wrong(a):\n    return a\n\x60\x60\x60","rename","foo"),
             ("请实现函数 foo(a) ：返回 a。\n函数签名: def foo(a):","def wrong(a):\n    return a\n\ndef other(b):\n    return b\n","rename","foo")]
        aok=0; adet=[]
        for pr,resp,kind,epw in adv:
            mine=my_repair(resp,pr); ppr=pp.repair_code(resp,pr)
            good=(mine["text"]==ppr["text"] and mine["kind"]==kind and ppr["kind"]==kind and mine["entrypoint"]==epw and ("def "+epw+"(" in mine["text"]))
            aok+=int(good); adet.append({"kind":kind,"ep":epw,"my_kind":mine["kind"],"pp_kind":ppr["kind"],"ok":good})
        res["adversarial"]={"n":len(adv),"ok":aok,"details":adet}
        if aok!=len(adv): res["issues"].append(f"adversarial postprocess cases {aok}/{len(adv)} failed")
        # Go rename: postprocess-only utility -apply-code-rename-jsonl (android documented CLI)
        cli=ROOT+"/infer/bin/h2cli-linux-amd64"
        try:
            _p=subprocess.run([cli,"-h"],capture_output=True,text=True,timeout=15); h=_p.stdout+_p.stderr
            has="apply-code-rename-jsonl" in h
            res["go_rename"]={"binary":cli,"binary_sha":sha(cli)[:16],"apply_flag_present":has,"code_rename_flag":("code-rename" in h)}
            if has:
                outf=tempfile.NamedTemporaryFile(suffix=".jsonl",delete=False).name
                r=subprocess.run([cli,"-apply-code-rename-jsonl",vp,"-jsonl-out",outf],capture_output=True,text=True,timeout=60,cwd="/tmp")
                outs=jl(outf) if os.path.exists(outf) else []
                ok=0; okpy=0; det=[]
                for c,o in zip(cases,outs):
                    gt=o.get("go_text") or o.get("response") or ""
                    a=str(gt).strip()==str(c.get("go_rename_text") or "").strip()
                    b=str(gt).strip()==str(c.get("python_repair_text") or "").strip()
                    ok+=int(a); okpy+=int(b)
                    if not a: det.append({"kind":c.get("kind"),"ep":c.get("entrypoint"),"got":str(gt)[:80],"exp":str(c.get("go_rename_text"))[:80]})
                res["go_rename"].update({"cmd":"-apply-code-rename-jsonl vectors -jsonl-out","rc":r.returncode,"n":len(outs),"go_rename_match":ok,"python_repair_match":okpy,"mismatches":det[:4],"stderr":r.stderr[-160:]})
                if ok!=len(cases): res["issues"].append(f"Go -apply-code-rename-jsonl vs go_rename_text {ok}/{len(cases)}")
                if r.returncode!=0: res["issues"].append(f"Go rename utility rc={r.returncode}: {r.stderr[-120:]}")
            else:
                res["warnings"].append("final h2cli lacks -apply-code-rename-jsonl (android h3 bins not yet synced); Go rename vectors UNRUN at this moment")
        except Exception as e: res["go_rename"]={"error":str(e)[:200]}
    else: res["issues"].append("rename_vectors_hotfixed3.json missing")
    # ---------- 1b) renamed eval sets (execution-layer probes) ----------
    ren={}
    manp=ROOT+"/eval/data/code_eval_rename_manifest.json"
    man=json.load(open(manp)) if os.path.exists(manp) else {}
    for setname, rfn, ofn in (("promptheldout","code_eval_promptheldout_renamed.jsonl","code_eval_promptheldout.jsonl"),("funcdisjoint","code_eval_funcdisjoint_renamed.jsonl","code_eval_funcdisjoint.jsonl")):
        rp=ROOT+"/eval/data/"+rfn; op=ROOT+"/data/code_eval/"+ofn
        if not (os.path.exists(rp) and os.path.exists(op)): ren[setname]={"error":"missing"}; continue
        rr=jl(rp); oo={str(r.get("id")):r for r in jl(op)}
        bad_ep=[]; bad_prompt=[]; bad_test=[]; bad_id=[]; bad_ref=[]; oracle_n=0; oracle_ok=0; tests_total=0; tests_passed=0
        tasks=[]
        for r in rr:
            rid=str(r.get("id")); oid=rid[:-3] if rid.endswith("-rn") else None
            o=oo.get(oid) if oid else None
            if o is None: bad_id.append(rid); continue
            oep=str(o.get("entrypoint") or ""); nep=str(r.get("entrypoint") or "")
            # observed rule: new_ep = orig + "_x" * k (k = task index + 1; t0 -> _x, t1 -> _x_x, ...); manifest text says "_x" once
            if not (nep.startswith(oep+"_x") and re.fullmatch(re.escape(oep)+r"(_x)+", nep)): bad_ep.append((rid,oep,nep))
            if nep not in str(r.get("prompt") or "") or ("def "+nep) not in str(r.get("signature") or ""): bad_prompt.append(rid)
            if ("def "+nep) not in str(r.get("reference_solution") or ""): bad_ref.append(rid)
            if ("import "+nep) not in str(r.get("test_code") or ""): bad_test.append(rid)
            if str(o.get("tests")) != str(r.get("tests")): bad_test.append(rid+":tests")
            tasks.append((setname,rid,str(r.get("reference_solution") or ""),str(r.get("test_code") or "")))
        def _one(z):
            sn,rid,ref,tc=z; c,t=run_code(tc, extract_code(ref), 3); return (sn,rid,c,t)
        if tasks:
            with ThreadPoolExecutor(max_workers=24) as exx:
                for sn,rid,c,t in exx.map(_one,tasks):
                    oracle_n+=1; oracle_ok+=int(c and t)
        sha_disk=sha(rp)
        man_sha=(((man.get("sets") or {}).get(setname) or {}).get("sha256") or "")
        ren[setname]={"n":len(rr),"sha256":sha_disk,"manifest_sha":man_sha,"sha_match":(not man_sha) or (sha_disk==man_sha),"bad_ep":bad_ep[:5],"bad_prompt":bad_prompt[:5],"bad_ref":bad_ref[:5],"bad_test":bad_test[:5],"bad_id":bad_id[:5],"oracle_n":oracle_n,"oracle_ok":oracle_ok}
        if bad_ep or bad_prompt or bad_ref or bad_test or bad_id: res["issues"].append(f"renamed set {setname} rule violations: ep={bad_ep[:2]} prompt={bad_prompt[:2]} test={bad_test[:2]}")
        if oracle_ok!=oracle_n: res["issues"].append(f"renamed set {setname} oracle {oracle_ok}/{oracle_n}")
        if man_sha and sha_disk!=man_sha: res["issues"].append(f"renamed set {setname} sha != manifest")
    res["renamed_sets"]=ren
    # ---------- 2) eval_exec outputs recompute (results/llm/exec; tags per llm-agent) ----------
    ed=ROOT+"/results/llm/exec"; pdir=ROOT+"/results/llm/preds"
    if os.path.isdir(ed):
        res["exec"]={"code":[],"ir":[]}
        # map set base -> rows
        rowsmap={}
        for fn in ("code_eval_promptheldout.jsonl","code_eval_funcdisjoint.jsonl","code_eval_promptheldout_renamed.jsonl","code_eval_funcdisjoint_renamed.jsonl"):
            for base in (ROOT+"/data/code_eval/"+fn, ROOT+"/eval/data/"+fn):
                if os.path.exists(base): rowsmap[fn[:-6]]=jl(base); break
        # ---------- code repair metrics ----------
        for mf in sorted(glob.glob(ed+"/*_repair_metrics.json")):
            bn=os.path.basename(mf)[:-len("_repair_metrics.json")]
            # base set is longest matching suffix
            setbase=next((sb for sb in sorted(rowsmap,key=len,reverse=True) if bn.endswith("_"+sb)), None)
            if setbase is None: continue
            tag=bn[:-(len(setbase)+1)]
            rows=rowsmap[setbase]
            # preds file: renamed sets use <tag>_renamed preds (ptag), others tag
            ptags=[tag, tag+"_renamed"]
            preds=[]
            for pt in ptags:
                pp=os.path.join(pdir,pt+".jsonl")
                if os.path.exists(pp):
                    cand=[x for x in jl(pp) if str(x.get("file") or "")==setbase+".jsonl"]
                    if cand: preds=cand; break
            if not preds:
                res["exec"]["code"].append({"file":os.path.basename(mf),"tag":tag,"set":setbase,"status":"preds_not_found"}); continue
            # repaired preds (raw + repaired text) from exec/<tag>_code_repaired_preds.jsonl
            repmap={}
            rp_file=os.path.join(ed, tag+"_code_repaired_preds.jsonl")
            if os.path.exists(rp_file):
                for x in jl(rp_file):
                    if str(x.get("file") or "")==setbase+".jsonl": repmap[str(x.get("id"))]=x
            d=json.load(open(mf)); rep=0
            by={str(x.get("id")):x for x in preds}
            tasks=[]
            for r in rows:
                o=by.get(str(r.get("id")),{})
                rp=repmap.get(str(r.get("id")),{})
                rawtxt=rp.get("response_raw") if rp.get("response_raw") is not None else (o.get("response_raw") if o.get("response_raw") is not None else (o.get("response") or ""))
                reptxt=rp.get("response") if rp.get("response") is not None else (o.get("response") or "")
                tasks.append((str(r.get("id")),rawtxt,reptxt,r))
            def _one(z):
                rid,rawtxt,reptxt,row=z
                c1,t1,p1=CE.eval_one(rawtxt,row,3); c2,t2,p2=CE.eval_one(reptxt,row,3)
                return (rid,c1,t1,p1,c2,t2,p2)
            with ThreadPoolExecutor(max_workers=24) as exx: outs=list(exx.map(_one,tasks))
            n=len(outs); rc=sum(int(x[1]) for x in outs); rt=sum(1 for x in outs if x[2]); rp=sum(1 for x in outs if x[3])
            ec=sum(int(x[4]) for x in outs); et=sum(1 for x in outs if x[5]); ep=sum(1 for x in outs if x[6])
            mine={"n":n,"raw_compile":round(100*rc/n,2),"raw_tested":rt,"raw_pass_all":round(100*rp/n,2),"rep_compile":round(100*ec/n,2),"rep_tested":et,"rep_pass_all":round(100*ep/n,2)}
            R=d.get("raw") or {}; P=d.get("repaired") or {}
            def g(x,*ks):
                for k in ks:
                    if k in x: return x[k]
                return None
            off={"raw_compile":g(R,"compile_rate","compile_pct"),"raw_tested":g(R,"tested"),"raw_pass_all":g(R,"pass_all_rate"),"rep_compile":g(P,"compile_rate","compile_pct"),"rep_tested":g(P,"tested"),"rep_pass_all":g(P,"pass_all_rate")}
            # normalize percentages if 0..1
            for k in ("raw_compile","raw_pass_all","rep_compile","rep_pass_all"):
                if isinstance(off[k],float) and off[k]<=1.0001: off[k]=round(100*off[k],2)
            diff=[]
            for k in mine:
                if k in ("n","raw_tested","rep_tested"):
                    if off.get(k) is not None and int(off[k])!=int(mine[k]): diff.append((k,off[k],mine[k]))
                else:
                    if off.get(k) is not None and abs(float(off[k])-float(mine[k]))>0.05: diff.append((k,off[k],mine[k]))
            res["exec"]["code"].append({"file":os.path.basename(mf),"tag":tag,"set":setbase,"n":n,"mine":mine,"official":off,"diff":diff,"kinds":d.get("kinds")})
            if diff: res["issues"].append(f"exec code {os.path.basename(mf)} recompute mismatch: {diff}")
        # ---------- IR fallback ----------
        for mf in sorted(glob.glob(ed+"/*_ir_fallback_metrics.json")):
            d=json.load(open(mf))
            def tagof(side):
                # tag is file tag; balanced tag may differ; metrics JSON has balanced_tag/fallback_tag in exec_summary, not in file; try candidates
                return None
            # parse tags from exec_summary.csv if present
            tags={}
            sp=ed+"/exec_summary.csv"
            if os.path.exists(sp):
                for r in csv.DictReader(open(sp)):
                    if r.get("kind")=="ir" and r.get("balanced_tag"): tags[r.get("balanced_tag")]={"fallback":r.get("fallback_tag"),"trigger":r.get("fallback_triggered")}
            # infer tag from filename
            ftag=os.path.basename(mf)[:-len("_ir_fallback_metrics.json")]; bal_tag=ftag
            fb_tag=None
            for k,v in tags.items():
                if k==bal_tag: fb_tag=v.get("fallback")
            fbinfo={"file":os.path.basename(mf),"balanced_tag":bal_tag,"fallback_tag":fb_tag,"reported":{"balanced_valid":(d.get("balanced") or {}).get("valid_json_rate"),"balanced_intent":(d.get("balanced") or {}).get("intent_ok_rate"),"fallback_valid":(d.get("fallback") or {}).get("valid_json_rate"),"fallback_intent":(d.get("fallback") or {}).get("intent_ok_rate"),"trigger":d.get("trigger"),"routed_valid":(d.get("routed") or {}).get("valid_json_rate"),"routed_intent":(d.get("routed") or {}).get("intent_ok_rate")}}
            rows=sets_ir if (sets_ir:=jl(ROOT+"/data/eval/ir_eval.jsonl")) else []
            def ir_metrics(tag):
                pp=os.path.join(pdir,tag+".jsonl")
                if not os.path.exists(pp): return None
                ps=[x for x in jl(pp) if str(x.get("file") or "")=="ir_eval.jsonl"]
                pr={str(x.get("id")):x.get("response","") for x in ps}
                if not pr: return None
                sc=score_ir(rows, pr); return {"valid":sc["valid"],"intent":sc["intent"],"n":sc["n"]}
            mb=ir_metrics(bal_tag); mf2=ir_metrics(fb_tag) if fb_tag else None
            fbinfo["mine"]={"balanced":mb,"fallback":mf2}
            if mb:
                trig=(mb["valid"]<92.0 or mb["intent"]<65.0)
                fbinfo["mine"]["trigger"]=trig
                rep_trig=bool((d.get("fallback") or {}) and (d.get("trigger") in (True,"True","true")))
                fbinfo["mine"]["trigger_matches_reported"]=(trig==bool(d.get("trigger")))
                if fbinfo["mine"]["trigger_matches_reported"] is False: res["warnings"].append(f"IR fallback trigger mine {trig} vs reported {d.get('trigger')} ({os.path.basename(mf)})")
                # compare reported balanced valid/intent
                rv=fbinfo["reported"]["balanced_valid"]
                ri=fbinfo["reported"]["balanced_intent"]
                for nm,rv2 in (("valid",rv),("intent",ri)):
                    if rv2 is not None:
                        x=float(rv2); x=x*100 if x<=1.0001 else x
                        if abs(x-mb[nm])>0.3: res["issues"].append(f"IR fallback {os.path.basename(mf)} balanced {nm} reported {x} vs mine {mb[nm]}")
            res["exec"]["ir"].append(fbinfo)
        # source scans postprocess/eval_exec
        for rel in ("llm_train/postprocess.py","llm_train/eval_exec.py"):
            p=ROOT+"/"+rel
            if not os.path.exists(p): continue
            src=open(p,encoding="utf-8",errors="ignore").read(); nonc="\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("#","\"\"\"","'")))
            ev_ids=set()
            for f in glob.glob(ROOT+"/data/eval/*.jsonl")+glob.glob(ROOT+"/data/code_eval/*.jsonl")+glob.glob(ROOT+"/eval/data/*.jsonl"):
                for r in jl(f): ev_ids.add(str(r.get("id") or ""))
            hits=[x for x in ev_ids if x and len(x)>=5 and re.search(r"['\"]"+re.escape(x)+r"['\"]", nonc)]
            res["source_scan"][rel]={"sha256":sha(p),"eval_id_literals":hits[:6]}
            if hits: res["issues"].append(f"{rel} contains eval id literals: {hits[:4]}")
    else:
        res["observations"].append("results/llm/exec not present yet (execution-layer eval pending)")
    if not res["exec"]: res["exec"]={}
    json.dump(res,open(OUT+"/execution_layer_hf3_verify.json","w"),indent=1,ensure_ascii=False)
    print(json.dumps(res,indent=1,ensure_ascii=False)[:5500])
if __name__=="__main__": main()
