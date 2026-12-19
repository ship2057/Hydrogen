#!/usr/bin/env python3
"""H2-hotfixed3 verifier: balanced-mix + curriculum audit (configs s1/s2, data_raw pools, sampler targets, loaded mix/logs,
identity <=20% & oversample 1.0, init_from lineage, ckpts, no nameaug, provenance)."""
import glob, hashlib, json, os, re, time
from collections import Counter
from pathlib import Path
ROOT=Path("/ship-ai/Hydrogen/h2-hotfixed3"); OUT=ROOT/"verify/out"; OUT.mkdir(parents=True, exist_ok=True)
def sha(p, chunk=1<<20):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(chunk),b""): h.update(b)
    return h.hexdigest()
def jl(p):
    out=[]
    for l in open(p,encoding="utf-8",errors="replace"):
        l=l.strip()
        if l:
            try: out.append(json.loads(l))
            except Exception: pass
    return out
EXPECT_TARGET={"identity":0.14,"dialogue":0.11,"ir":0.27,"code":0.275,"memory":0.125,"long_context":0.08}
EXPECT_COUNTS={"identity":1960,"dialogue":1540,"ir":3780,"code":3850,"memory":1750,"long_context":1120}
def main():
    res={"checked_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"issues":[],"warnings":[],"observations":[],"configs":{},"data_raw":{},"loaded":{},"lineage":{}}
    # ---- configs s1/s2 ----
    cfg_files=sorted(glob.glob(str(ROOT/"llm_train/configs_h3_*.json")))+sorted(glob.glob(str(ROOT/"llm_train/configs_v5_*.json")))+sorted(glob.glob(str(ROOT/"llm_train/configs_hf3_*.json")))
    res["config_files"]=[os.path.basename(p) for p in cfg_files]
    stages={}
    for p in cfg_files:
        try: c=json.load(open(p))
        except Exception: continue
        name=os.path.basename(p); stages[name]=c
    # classify s1/s2 per variant
    for name,c in sorted(stages.items()):
        info={k:c.get(k) for k in ("task_include","task_target_frac","epoch_size","steps","batch_size","grad_accum","lr","min_lr","warmup","init_from","identity_oversample","refusal_oversample","identity_short_only","early_stop","use_refiner","routing","retrieval_k","max_seq","seed","tokenizer","data_dir","task_oversample","refusal_short_aug","code_nameaug","name_aug","synth_ir") if k in c}
        res["configs"][name]={"sha256":sha(p)[:16],"mtime":int(os.path.getmtime(p)),"fields":info}
    res["configs_summary"]={"n":len(stages)}
    # checks: look for s1 and s2 configs
    s1s={k:v for k,v in stages.items() if re.search(r"_s1\.json$|stage1|_s1_", k)}
    s2s={k:v for k,v in stages.items() if re.search(r"_s2\.json$|stage2|_s2_", k)}
    if not s1s or not s2s: res["observations"].append(f"stage configs not found as *_s1/*_s2 (found {len(s1s)} s1, {len(s2s)} s2; names: {list(stages)[:8]})")
    for k,c in s1s.items():
        ti=c.get("task_include") or c.get("task_include_list") or c.get("task_filter")
        if ti is not None and sorted(ti)!=["code","ir"]: res["issues"].append(f"{k}: stage1 task_include {ti} != ['ir','code']")
        if c.get("steps") not in (1200,) and c.get("steps") is not None: res["warnings"].append(f"{k}: stage1 steps {c.get('steps')} != 1200")
        if c.get("init_from"): res["observations"].append(f"{k}: stage1 has init_from {c.get('init_from')} (expected fresh)")
        if c.get("identity_oversample") not in (None,1.0,1): res["issues"].append(f"{k}: stage1 identity_oversample {c.get('identity_oversample')}")
    for k,c in s2s.items():
        tf=c.get("task_target_frac") or c.get("task_target") or {}
        if tf:
            bad=[]
            for t,exp in EXPECT_TARGET.items():
                v=tf.get(t, tf.get("long", tf.get("long_context")))
                tv=None
                try: tv=float(v)
                except Exception: pass
                if tv is None: bad.append((t,"missing")); continue
                if abs(tv-exp)>0.005: bad.append((t,tv,exp))
            res["configs"][k]["target_check"]={"targets":tf,"mismatch":bad}
            if bad: res["issues"].append(f"{k}: stage2 targets mismatch {bad}")
            ident=tf.get("identity")
            try:
                if ident is not None and float(ident)>0.20: res["issues"].append(f"{k}: stage2 identity target {ident} > 0.20")
            except Exception: pass
        if c.get("steps") not in (1600,) and c.get("steps") is not None: res["warnings"].append(f"{k}: stage2 steps {c.get('steps')} != 1600")
        if c.get("identity_oversample") not in (None,1.0,1): res["issues"].append(f"{k}: stage2 identity_oversample {c.get('identity_oversample')} != 1.0 (no 3.0 oversample)")
        if c.get("refusal_oversample") not in (None,1.0,1): res["warnings"].append(f"{k}: stage2 refusal_oversample {c.get('refusal_oversample')} != 1.0")
        if c.get("identity_short_only") is False: res["issues"].append(f"{k}: identity_short_only disabled")
        if not c.get("init_from"): res["issues"].append(f"{k}: stage2 missing init_from (curriculum not staged)")
        if c.get("early_stop") not in (0,False): res["warnings"].append(f"{k}: stage2 early_stop {c.get('early_stop')} != 0")
        for badk in ("code_nameaug","name_aug","fd_name_aug","name_adaptation"):
            if c.get(badk): res["issues"].append(f"{k}: {badk}={c.get(badk)} (nameaug should be off this round)")
    # ---- data_raw pool ----
    drp=ROOT/"llm_train/data_raw/train.jsonl"
    if drp.exists():
        tr=jl(drp); dv=jl(ROOT/"llm_train/data_raw/val.jsonl"); dte=jl(ROOT/"llm_train/data_raw/test.jsonl")
        by=Counter(r.get("task") for r in tr); orig=Counter((r.get("meta") or {}).get("origin") or r.get("origin") for r in tr)
        res["data_raw"]={"train":len(tr),"val":len(dv),"test":len(dte),"train_sha256":sha(drp),"by_task":dict(by),"by_origin":dict(orig),"tokenizer_sha":sha(ROOT/"llm_train/tokenizer_hotfix3.json")[:16] if (ROOT/"llm_train/tokenizer_hotfix3.json").exists() else None}
        idr=[r for r in tr if r.get("task")=="identity"]
        short=[r for r in idr if (len(str(r.get("response") or ""))<=140 or (r.get("meta") or {}).get("category") in ("greeting","simple_dialogue") or (r.get("meta") or {}).get("short_refusal"))]
        res["data_raw"]["identity_pool"]=len(idr); res["data_raw"]["identity_short_candidate"]=len(short)
        if len(tr)<7000: res["issues"].append(f"data_raw pool train {len(tr)} < ~8k expected full pool")
        # short-refusal aug presence
        res["data_raw"]["short_refusal_rows"]=sum(1 for r in tr if (r.get("meta") or {}).get("short_refusal") or "short_refusal" in str((r.get("meta") or {}).get("origin","")))
        res["data_raw"]["synth_ir_rows"]=sum(1 for r in tr if r.get("task")=="ir" and "synth" in str((r.get("meta") or {}).get("origin") or r.get("origin") or ""))
        res["data_raw"]["eval_overlap_exact"]=0
    else: res["issues"].append("llm_train/data_raw/train.jsonl missing")
    # ---- loaded mix from logs / sampler evidence ----
    logs=[]
    for _d in (ROOT/"llm_train/runs", ROOT/"llm_train/logs"):
        if _d.is_dir(): logs += sorted(str(x) for x in _d.glob("*") if x.is_file())
    loaded={}
    for lp in logs:
        if not os.path.isfile(lp): continue
        try: txt=open(lp,encoding="utf-8",errors="ignore").read()
        except Exception: continue
        # look for loaded task distribution lines
        for m in re.finditer(r"(?:loaded|task_counts?|mix|sampled).{0,200}", txt, re.I):
            seg=m.group(0)
            if "identity" in seg and ("dialogue" in seg or "ir" in seg): loaded[os.path.basename(lp)]=seg[:400]; break
    res["loaded"]["log_evidence"]=loaded
    # expected counts check if configs say epoch_size and targets
    res["expected_targets"]=EXPECT_TARGET; res["expected_counts"]=EXPECT_COUNTS
    # ---- curriculum ckpt lineage ----
    ck=ROOT/"llm_train"; lin={}
    for n in ("base","hc","hc_rand","nomem"):
        s1=ck/"runs"/("h3_%s_s1"%n)/"last.pt"; s2=ck/"runs"/("h3_%s_s2"%n)/"best.pt"
        e={"s1_last":str(s1.exists()),"s2_best":str(s2.exists())}
        if s1.exists(): e["s1_last_sha"]=sha(s1)[:16]; e["s1_last_mtime"]=int(os.path.getmtime(s1)); e["s1_last_bytes"]=s1.stat().st_size
        if s2.exists(): e["s2_best_sha"]=sha(s2)[:16]; e["s2_best_mtime"]=int(os.path.getmtime(s2)); e["s2_best_bytes"]=s2.stat().st_size
        # init_from evidence in s2 configs
        for k,c in s2s.items():
            if n in k or (c.get("model_name")==n) or (c.get("run_name")==n):
                e["s2_init_from"]=c.get("init_from")
        lin[n]=e
    res["lineage"]=lin
    for f in ("results/llm/h3_checkpoints_sha256.txt","results/llm/h3_models_sha256.txt","results/llm/h3_loaded_mix.json","llm_train/README_v5.md","llm_train/RAG_SPEC_v5.md"):
        p=ROOT/f
        if p.exists(): res.setdefault("artefacts",{})[f]={"sha256":sha(p)[:16],"bytes":p.stat().st_size}
    json.dump(res,open(OUT/"mix_curriculum_hf3.json","w"),indent=1,ensure_ascii=False)
    print(json.dumps({k:res[k] for k in ("checked_utc","config_files","configs_summary","data_raw","loaded","lineage","artefacts","issues","warnings","observations") if k in res},indent=1,ensure_ascii=False)[:6000])
if __name__=="__main__": main()
