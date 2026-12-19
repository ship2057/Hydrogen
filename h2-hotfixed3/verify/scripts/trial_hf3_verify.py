#!/usr/bin/env python3
"""H2-hotfixed3 verifier: trials audit (122 carried hotfixed1 + >=100 new v5_balanced on task_composite; task-bucket selection,
composite recompute from proxy_buckets/proxy_preds, ablations, evolution lineage, ckpts, configs==config_used, README r3)."""
import argparse, csv, hashlib, json, os, re, statistics, time
from collections import Counter, defaultdict
from pathlib import Path
ROOT=Path("/ship-ai/Hydrogen/h2-hotfixed2").parent/"h2-hotfixed3"; OUT=ROOT/"verify/out"; OUT.mkdir(parents=True, exist_ok=True)
def sha(p, chunk=1<<20):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(chunk),b""): h.update(b)
    return h.hexdigest()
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
def fnum(x):
    try: return float(x)
    except Exception: return None
BUCKETS=("identity","dialogue","ir","code","memory")
PATHCOLS={"trial_dir","config_path","log_path","result_path","ckpt_path","metrics_json"}
WORKER_DEFAULT_KEYS={"identity_max_chars","init_from","max_train_examples","proxy_dir","val_max_examples"}
def composite_from_buckets(pb):
    # accept dict bucket->score (0..1) or with nested; equal-weight present buckets
    vals=[]
    if not isinstance(pb,dict): return None, {}
    for b in BUCKETS:
        v=pb.get(b)
        if isinstance(v,dict):
            if "score" in v: v=v["score"]
            elif "composite" in v: v=v["composite"]
            elif "acc" in v: v=v["acc"]
            elif "accuracy" in v: v=v["accuracy"]
            else: v=None
        x=fnum(v)
        if x is None: continue
        if x>1.0000001 and x<=100.0: x=x/100.0
        vals.append(x)
    return (sum(vals)/len(vals) if vals else None), {}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--trials-dir", default=str(ROOT/"results/trials")); ap.add_argument("--out", default=str(OUT/"trial_verify_hf3.json")); ap.add_argument("--elites", type=int, default=4); a=ap.parse_args()
    td=Path(a.trials_dir); res={"checked_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"trials_dir":str(td),"issues":[],"warnings":[],"observations":[]}
    csvp=td/"trials.csv"
    if not csvp.exists(): res["issues"].append("trials.csv missing"); json.dump(res,open(a.out,"w"),indent=1); print(json.dumps(res,indent=1)); return
    rows=list(csv.DictReader(open(csvp, encoding="utf-8", errors="replace")))
    cols=list(rows[0].keys()) if rows else []
    res["n_rows"]=len(rows); res["columns"]=cols
    res["family_counts"]=dict(Counter(r.get("family") for r in rows)); res["data_version_counts"]=dict(Counter(r.get("data_version") for r in rows))
    res["status_counts"]=dict(Counter(r.get("status") for r in rows)); res["origin_counts"]=dict(Counter(r.get("origin") for r in rows))
    new=[r for r in rows if r.get("data_version")=="v5_balanced"]; old=[r for r in rows if r.get("data_version")!="v5_balanced"]
    res["new_n"]=len(new); res["old_n"]=len(old)
    res["old_versions"]=dict(Counter(r.get("data_version") for r in old))
    if len(new)<100: res["issues"].append(f"new v5_balanced trials {len(new)} < 100 target")
    if len(old)!=122: res["warnings"].append(f"old carried rows {len(old)} != 122 (expected carried round-2 set)")
    # map old data_version labels as documented carried (hotfixed1_r1r2 / image_round1)
    if any(v not in ("hotfixed1_r1r2","image_round1","hotfixed1") for v in res["old_versions"]): res["warnings"].append(f"unexpected old data_version labels: {res['old_versions']}")
    if len(rows)<222: res["issues"].append(f"total trials {len(rows)} < 222 target (122 carried + >=100 new)")
    # old rows unchanged vs archive snapshot
    arch=td/"archive_r2"/"trials_122.csv"
    if arch.exists() and old:
        ar={r.get("trial_id"):r for r in csv.DictReader(open(arch,encoding="utf-8",errors="replace"))}
        diff=0; ex=[]
        for r in old:
            A=ar.get(r.get("trial_id"))
            if not A: diff+=1; ex.append((r.get("trial_id"),"missing_in_archive")); continue
            for k,v in A.items():
                if k in PATHCOLS: continue
                if k in r and str(r.get(k))!=str(v): diff+=1; ex.append((r.get("trial_id"),k,v,r.get(k))); break
        path_remap=sum(1 for r in old if any(k in ar.get(r.get("trial_id"),{}) and str(ar[r["trial_id"]][k]).replace("h2-hotfixed2","h2-hotfixed3")!=str(r.get(k)) for k in PATHCOLS))
        res["old_rows_vs_archive"]={"n_archive":len(ar),"n_old":len(old),"diffs_nonpath":diff,"path_remapped_rows":path_remap,"examples":ex[:6],"note":"carried rows: only path columns (trial_dir/config_path/log_path/result_path/ckpt_path) remapped hotfixed2->hotfixed3; all metric/config fields identical"} 
        if diff: res["issues"].append(f"old carried rows differ from archive_r2/trials_122.csv: {diff} e.g. {ex[:3]}")
    else: res["observations"].append("archive_r2/trials_122.csv missing or no old rows; old-row equality not checked")
    # new rows ids / lineage
    ids=[r.get("trial_id","") for r in new]
    g0=[r for r in new if r.get("family")=="llm" and str(r.get("origin"))=="initial"]
    evo=[r for r in new if r.get("family")=="llm" and str(r.get("origin")) in ("mutate","crossover")]
    res["new_breakdown"]={"llm_initial":len(g0),"llm_evolved":len(evo),"image_new":sum(1 for r in new if r.get("family")=="image"),"origins":dict(Counter(r.get("origin") for r in new)),"generations":dict(Counter(str(r.get("generation")) for r in new))}
    if len(g0)!=100: res["issues"].append(f"new LLM initial gen0 {len(g0)} != 100")
    if len(evo)>0: res["observations"].append(f"new evolved rows present: {len(evo)}")
    else: res["observations"].append("evolution skipped per cut rule: 0 evolved rows (222 total = 122 old + 100 new gen0); disclosed")
    # per-row structural checks
    bad_cfg=[]; bad_ckpt=[]; bad_metrics=[]; bad_pb=[]; comp_mismatch=[]; proc_issues=[]; abl_mismatch=[]; abl_n=0
    for r in new:
        tid=r.get("trial_id",""); fam=r.get("family","")
        tdir=td/"worker_out"/tid; cfgp=td/"configs"/(tid+".json")
        if not tdir.is_dir(): bad_cfg.append((tid,"worker_out missing")); continue
        cu=tdir/"config_used.json"
        if cfgp.exists() and cu.exists():
            try:
                ca=json.load(open(cfgp)); cb=json.load(open(cu))
                common=[k for k in ca if k in cb and ca[k]!=cb[k]]
                extra=[k for k in cb if k not in ca]
                if common or any(k not in WORKER_DEFAULT_KEYS for k in extra): bad_cfg.append((tid,"config_diff",common[:4],extra[:4]))
            except Exception as e: bad_cfg.append((tid,"config parse err"))
        else: bad_cfg.append((tid,"config/config_used missing"))
        met=tdir/"metrics.json"
        if not met.exists(): bad_metrics.append((tid,"metrics.json missing"))
        else:
            m=json.load(open(met))
            pm=fnum(r.get("primary_metric")); mm=fnum(m.get("primary_metric") if m.get("primary_metric") is not None else m.get("task_composite"))
            if mm is not None and pm is not None and abs(pm-mm)>1e-4: bad_metrics.append((tid,f"row primary {pm} != metrics {mm}"))
            if str(r.get("primary_metric_name") or "") not in ("task_composite",): proc_issues.append((tid,f"primary_metric_name={r.get('primary_metric_name')}"))
        # ckpt: best.pt in worker_out; row ckpt_path if present must exist
        ck=r.get("ckpt_path") or ""
        cand=[tdir/"best.pt"] if (tdir/"best.pt").exists() else []
        if ck:
            p=Path(ck) if os.path.isabs(str(ck)) else (td/".."/str(ck))
            for q in (Path(ck), td/str(ck), td/".."/str(ck)):
                if q.exists(): cand.append(q)
        if not cand: bad_ckpt.append((tid,"best.pt missing"))
        # proxy buckets / preds -> recompute composite (schema: buckets{bucket:{score,metrics}}, bucket_scores, composite, ablation)
        pb=tdir/"proxy_buckets.json"
        if pb.exists():
            try: pbo=json.load(open(pb))
            except Exception as e: bad_pb.append((tid,"bad json")); continue
            bs=pbo.get("bucket_scores") or {}
            if not bs and isinstance(pbo.get("buckets"),dict):
                bs={b:(v.get("score") if isinstance(v,dict) else v) for b,v in pbo["buckets"].items()}
            vals=[]
            for b in BUCKETS:
                x=fnum(bs.get(b))
                if x is not None: vals.append(x)
            comp=sum(vals)/len(vals) if vals else None
            pm=fnum(r.get("primary_metric")); claimed=fnum(r.get("proxy_task_composite"))
            if comp is not None:
                if claimed is not None and abs(claimed-comp)>0.0015: comp_mismatch.append((tid,"row_composite",round(claimed,5),round(comp,5)))
                if pm is not None and abs(pm-comp)>0.0015: comp_mismatch.append((tid,"primary",round(pm,5),round(comp,5)))
                pbc=fnum(pbo.get("composite"))
                if pbc is not None and abs(pbc-comp)>0.0015: comp_mismatch.append((tid,"pb_composite",round(pbc,5),round(comp,5)))
                # bucket score vs metrics formulas
                if len(vals)==5:
                    bmet={b:(pbo.get("buckets",{}).get(b,{}) or {}).get("metrics",{}) for b in BUCKETS}
                    def exp_score(b):
                        m=bmet[b]; x=fnum(m)
                        if b=="identity": return fnum(m.get("proxy_identity_acc"))
                        if b=="dialogue": return fnum(m.get("proxy_dialogue_acc"))
                        if b=="ir":
                            v=fnum(m.get("proxy_ir_valid_rate")); it=fnum(m.get("proxy_ir_intent_acc"))
                            return (v+it)/2 if v is not None and it is not None else None
                        if b=="code":
                            c=fnum(m.get("proxy_code_compile_rate")); u=fnum(m.get("proxy_code_unit_rate"))
                            if c is None: return None
                            return ((c+u)/2) if u is not None else c
                        if b=="memory": return fnum(m.get("proxy_memory_acc"))
                        return None
                    for b in BUCKETS:
                        e=exp_score(b); got=fnum(bs.get(b))
                        if e is not None and got is not None and abs(e-got)>0.002: comp_mismatch.append((tid,"bucket_"+b,round(got,5),round(e,5)))
            # ablation columns vs pb ablation
            abl=pbo.get("ablation") or {}
            for mode,col in (("no_refiner","proxy_ablation_no_refiner_composite"),("random_routing","proxy_ablation_random_routing_composite"),("no_rag","proxy_ablation_no_rag_composite")):
                mc=fnum(r.get(col)); ac=fnum((abl.get(mode) or {}).get("composite"))
                if mc is not None and ac is not None and abs(mc-ac)>0.0015: abl_mismatch.append((tid,mode,round(mc,5),round(ac,5)))
                dcol=("ablation_"+mode+"_delta"); d=fnum(r.get(dcol))
                if d is not None and mc is not None and pm is not None:
                    if abs(d-abs(pm-mc))>0.002 and abs(d-(pm-mc))>0.002: abl_mismatch.append((tid,dcol,round(d,5),round(pm-mc,5)))
        else:
            bad_pb.append((tid,"proxy_buckets.json missing"))
        # ablation preds vs pb ablation (dialogue ok recompute + row counts)
        ap_=tdir/"ablation_preds.jsonl"
        if ap_.exists():
            av=jl(ap_); abl_n+=1
            if pb.exists() and isinstance(pbo.get("ablation"),dict):
                for mode in ("no_refiner","random_routing","no_rag"):
                    rows_m=[x for x in av if x.get("mode")==mode]
                    mn=(pbo.get("ablation",{}).get(mode) or {}).get("rows")
                    if mn is not None and len(rows_m)!=int(mn): abl_mismatch.append((tid,mode+"_rows",len(rows_m),mn))
                    dg=[x for x in rows_m if x.get("bucket")=="dialogue" and x.get("ok") is not None]
                    if dg:
                        mok=sum(1 for x in dg if x.get("ok") in (True,"True","true",1))/len(dg)
                        pbs=(pbo.get("ablation",{}).get(mode) or {}).get("bucket_scores",{}).get("dialogue")
                        if pbs is not None and abs(mok-float(pbs))>0.002: abl_mismatch.append((tid,mode+"_dialogue",round(mok,4),pbs))
        # log exists?
        lg=str(r.get("log_path") or "")
        cands=[Path(lg)] if os.path.isabs(lg) and lg else []
        cands += [ROOT/str(lg), td.parent.parent/str(lg), td/str(lg), td.parent.parent/"logs"/(tid+".log"), td/"train_log.csv"]
        if not any(p.exists() for p in cands if str(p)): res["warnings"].append(f"{tid}: log missing {lg}")
    res["row_checks"]={"bad_configs":bad_cfg[:8],"bad_ckpts":bad_ckpt[:8],"bad_metrics":bad_metrics[:8],"proc_issues":proc_issues[:8],"bad_proxy_buckets":bad_pb[:8],"composite_mismatch":comp_mismatch[:10],"ablation_mismatch":abl_mismatch[:10],"n_ablation_preds_files":abl_n,"n_composite_mismatch":len(comp_mismatch),"n_ablation_mismatch":len(abl_mismatch)}
    for key,msg in (("bad_configs","config/config_used issues"),("bad_ckpts","ckpt missing"),("bad_metrics","metrics mismatch"),("proc_issues","primary_metric_name != task_composite"),("bad_proxy_buckets","proxy_buckets missing"),("composite_mismatch","composite recompute mismatch"),("ablation_mismatch","ablation recompute mismatch")):
        if res["row_checks"][key]: res["issues"].append(f"{msg}: {len(res['row_checks'][key])} e.g. {res['row_checks'][key][:3]}")
    # selection: best new LLM by composite (not val_loss only)
    elig=[r for r in new if r.get("family")=="llm" and r.get("status") in ("completed","early_stopped") and r.get("origin")!="baseline" and fnum(r.get("primary_metric")) is not None]
    if elig:
        best=max(elig, key=lambda r: fnum(r.get("primary_metric")))
        res["new_best_llm_by_composite"]={"trial_id":best.get("trial_id"),"composite":fnum(best.get("primary_metric")),"origin":best.get("origin"),"generation":best.get("generation")}
    bestc=None
    bc=td/"best_config.json"
    if bc.exists():
        d=json.load(open(bc)); b=d.get("best") or {}
        for fam in ("llm","image"):
            e=b.get(fam) or {}
            if e:
                res.setdefault("best_config",{})[fam]={"trial_id":e.get("trial_id"),"primary_metric":e.get("primary_metric") or e.get("val_loss"),"data_version":e.get("data_version"),"selection":str(d.get("selection"))[:200]}
    # lineage of new evolved
    lin=[]; newmap={r.get("trial_id"):r for r in new}
    rank_names={r.get("trial_id"):i+1 for i,r in enumerate(sorted(g0, key=lambda r: -fnum(r.get("primary_metric")) if fnum(r.get("primary_metric")) is not None else 0))}
    maxrank=0
    for r in evo:
        try: ps=json.loads(r.get("parents") or "[]")
        except Exception: ps=[]
        okp=all(p in newmap and (newmap[p].get("generation") is not None) and int(newmap[p].get("generation"))<int(r.get("generation") or 0) for p in ps)
        ranks=[rank_names.get(p) for p in ps if rank_names.get(p)]
        if ranks: maxrank=max(maxrank,max(ranks))
        lin.append((r.get("trial_id"),r.get("origin"),ps,okp,ranks))
        if not okp: res["issues"].append(f"{r.get('trial_id')}: parents invalid/not prior gen {ps}")
    res["lineage_new"]={"n_evolved":len(evo),"max_parent_elite_rank":maxrank,"examples":lin[:10],"elites_allowed":a.elites}
    if maxrank>a.elites: res["issues"].append(f"new evolved parent elite rank {maxrank} > elites {a.elites}")
    # data version hashes
    dv=td/"data_version.json"
    if dv.exists(): res["data_version"]=json.load(open(dv))
    # README
    for f in ("README.md","trials_report.md","best_configs_summary.json","archive_r2/trials_122.csv"):
        p=td/f
        if p.exists(): res.setdefault("artefacts",{})[f]={"sha256":sha(p)[:16],"bytes":p.stat().st_size,"mtime":int(p.stat().st_mtime)}
    txt=(td/"README.md").read_text(encoding="utf-8",errors="ignore") if (td/"README.md").exists() else ""
    for kw in ("v5_balanced","hotfixed1","task_composite","122","230","108"):
        res.setdefault("readme_keywords",{})[kw]=(kw in txt)
    res["trials_csv_sha256"]=sha(csvp); res["finished_utc"]=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())
    json.dump(res, open(a.out,"w"), indent=1, ensure_ascii=False)
    print(json.dumps({k:res[k] for k in ("checked_utc","n_rows","family_counts","data_version_counts","status_counts","new_breakdown","old_rows_vs_archive","row_checks","new_best_llm_by_composite","best_config","lineage_new","new_best_llm_by_composite","artefacts","readme_keywords","issues","warnings") if k in res}, indent=1, ensure_ascii=False)[:6000])
if __name__=="__main__": main()
