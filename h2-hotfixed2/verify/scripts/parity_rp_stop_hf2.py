#!/usr/bin/env python3
"""Verifier: independent rp/stop parity — parity_vectors_rp_stop.json (v3 hc, max_new 64) vs Go h2cli and Python infer_ref."""
import hashlib, importlib.util, json, os, subprocess, sys, time
R="/ship-ai/Hydrogen/h2-hotfixed2"; OUT=R+"/verify/out/parity_rp_stop_hf2.json"
import argparse
ap=argparse.ArgumentParser(); ap.add_argument("--vectors", default=R+"/llm_train/parity_vectors_rp_stop.json"); ap.add_argument("--out", default=""); _a=ap.parse_args()
vec=json.load(open(_a.vectors)); cases=vec["cases"]; model=vec["model"]; cli=R+"/infer/bin/h2cli-linux-amd64"
if _a.out: OUT=_a.out
res={"checked_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"vectors":{"n_cases":len(cases),"model":model,"model_sha256":vec.get("model_sha256"),"model_sha_now":hashlib.sha256(open(model,"rb").read()).hexdigest() if os.path.exists(model) else None,"max_new":vec.get("max_new"),"semantics":vec.get("semantics")},"go":{},"python":{},"issues":[]}
def trim(ids):
    ids=list(ids or [])
    while ids and ids[-1]==2: ids.pop()
    return ids
go_ok=go_bad=0; gb=[]
for i,c in enumerate(cases):
    rp=c.get("repetition_penalty",1.0); nr=int(c.get("no_repeat_ngram",0) or 0); ss=c.get("stop_strings") or []
    cmd=[cli,"-llm-model",model,"-prompt",c["prompt"],"-max-new",str(vec.get("max_new",64)),"-json","-repetition-penalty",str(rp),"-no-repeat-ngram",str(nr)]
    if ss: cmd += ["-stop-strings", json.dumps(ss, ensure_ascii=False)]
    p=subprocess.run(cmd,capture_output=True,text=True,timeout=120,cwd="/tmp")
    try: o=json.loads(p.stdout[p.stdout.find("{"):])
    except Exception: o={}
    exp=trim(c.get("generated_ids")); got=trim(o.get("tokens")); textok=(o.get("text")==c.get("text"))
    ok=(got==exp and p.returncode==0)
    if ok: go_ok+=1
    else: go_bad+=1; gb.append({"case":c.get("case"),"idx":i,"exp_n":len(exp),"got_n":len(got),"text_ok":textok,"rc":p.returncode,"exp_head":exp[:12],"got_head":got[:12],"stderr":p.stderr[-160:]})
res["go"]={"n":len(cases),"pass":go_ok,"fail":go_bad,"fail_examples":gb[:6]}
try:
    import torch
    spec=importlib.util.spec_from_file_location("infer_ref_v", R+"/llm_train/infer_ref.py"); ir=importlib.util.module_from_spec(spec); spec.loader.exec_module(ir)
    man,tens=ir.load_h2m(model); tok=ir.ManifestTokenizer(man["tokenizer"])
    dev="cuda" if torch.cuda.is_available() else "cpu"
    mod=ir.RefModel(man,tens,device=dev)
    py_ok=py_bad=0; pb=[]
    with torch.no_grad():
        for i,c in enumerate(cases):
            rp=c.get("repetition_penalty",1.0); nr=int(c.get("no_repeat_ngram",0) or 0); ss=c.get("stop_strings") or []
            try:
                pr=c["prompt"]; enc=[tok.bos_id]+tok.encode_ids(pr)
                pids_ok=(enc==list(c.get("prompt_ids") or []))
                outs=mod.generate([enc], max_new=int(vec.get("max_new",64)), greedy=True, tok=tok, repetition_penalty=rp, no_repeat_ngram_size=nr, stop_strings=ss)
                got=trim(outs[0]); exp=trim(c.get("generated_ids")); txt=tok.decode(outs[0])
                ok=(got==exp and txt==c.get("text") and pids_ok)
                if ok: py_ok+=1
                else: py_bad+=1; pb.append({"case":c.get("case"),"idx":i,"pids_ok":pids_ok,"text_ok":txt==c.get("text"),"got_n":len(got),"exp_n":len(exp),"got_head":got[:10],"exp_head":exp[:10]})
            except Exception as e:
                py_bad+=1; pb.append({"case":c.get("case"),"idx":i,"error":type(e).__name__+": "+str(e)[:120]})
    res["python"]={"n":len(cases),"pass":py_ok,"fail":py_bad,"device":dev,"fail_examples":pb[:6]}
except Exception as e:
    import traceback; res["python"]={"error":traceback.format_exc()[-800:]}
if res["go"]["fail"] or (isinstance(res["python"],dict) and res["python"].get("fail")): res["issues"].append(f"parity mismatch: go_fail={res['go']['fail']} py_fail={(res['python'] or {}).get('fail')}")
json.dump(res,open(OUT,"w"),indent=1,ensure_ascii=False)
print(json.dumps(res,indent=1,ensure_ascii=False)[:4000])
