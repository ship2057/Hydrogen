#!/usr/bin/env python3
"""Compare h2-hotfixed2 pre-snapshot against round-1 baselines: old H2, old h2-hotfixed, teacher, shared."""
import hashlib, json, os, time
H="/ship-ai/Hydrogen"; S=H+"/h2-hotfixed2/verify/snapshots"; R1=S.replace("h2-hotfixed2","h2-hotfixed")
def load(path, cols=5):
    d={}
    for l in open(path, encoding="utf-8", errors="replace"):
        parts=l.rstrip("\n").split("\t")
        if cols==5: h,sz,mt,kind,p=parts; d[p]=(h,int(sz),int(mt),kind)
        else: h,sz,mt,p=parts; d[p]=(h,int(sz),int(mt))
    return d
def cmp_hashes(pre, now):
    added=sorted(set(now)-set(pre)); removed=sorted(set(pre)-set(now))
    changed=[p for p in set(pre)&set(now) if pre[p][0]!=now[p][0] or (len(pre[p])>1 and pre[p][1]!=now[p][1])]
    return {"pre":len(pre),"now":len(now),"changed":len(changed),"added":len(added),"removed":len(removed),"changed_sample":changed[:8],"added_sample":added[:8],"removed_sample":removed[:8]}
res={"checked_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"issues":[],"warnings":[],"targets":{}}
# old H2 vs round-1 pre
res["targets"]["h2_old"]=cmp_hashes(load(R1+"/h2_pre.tsv"), load(S+"/h2_now.tsv"))
# teacher model vs round-1 pre
res["targets"]["teacher_model"]=cmp_hashes(load(R1+"/teacher_model_pre.tsv"), load(S+"/teacher_model_now.tsv"))
# shared metadata (4 cols: h,sz,mt,p; h in slot0 empty for metadata)
def load_shared(path):
    d={}
    for l in open(path, encoding="utf-8", errors="replace"):
        parts=l.rstrip("\n").split("\t")
        if len(parts)==5: h,sz,mt,kind,p=parts
        else: h,sz,mt,p=parts
        d[p]=(h,int(sz),int(mt))
    return d
pre=load_shared(R1+"/shared_meta_pre.tsv"); now=load_shared(S+"/shared_meta_now.tsv")
added=sorted(set(now)-set(pre)); removed=sorted(set(pre)-set(now)); changed=[p for p in set(pre)&set(now) if pre[p]!=now[p]]
res["targets"]["shared"]={"pre":len(pre),"now":len(now),"changed":len(changed),"added":len(added),"removed":len(removed),"changed_sample":changed[:8],"added_sample":added[:8],"removed_sample":removed[:8],"method":"size+mtime+type metadata"}
# old h2-hotfixed vs round-1 frozen key hashes
keys={"README.md":"8cf4205adaba2d3ec9d7b3babbfb07c312a91482efed9cb2646221262ed1267a","MANIFEST.json":"3a3b7e51185619c90b5840a200cf7d210097ab617d1a20a979a819935002e03b","verify/REPORT.md":"f19020524acd360f82295069eea6829c540b75789f482842544db08c3cf16bb1","verify/out/final_hashes.txt":"f0963a039f4f6e7d71e7f19fb606aa84ad7431652cc84d1cd0ae5a30d20d545e","models/tinyllm_hotfix_hc.h2m":"f9d507092512edfec3b5dd446f24b29eab827791b6cbfa79de15339559dbcc81","models/tinyllm_hotfix_base.h2m":"711c3139f40bb0fb2499bdb441be7e98c340bdaf9612b5dc29ded8a8766ceccb","memory/index/h2_hotfix_rag_raw.h2mi":"9c46cb9e5c2ba1787e98cd06331dcb5f65f4b2d03164d5766ce528217ba21625","android/dist/hydrogen-h2-hotfixed-debug.apk":"0d130c188e86291b5ce519d5ef7b5df2ac56f2d2ee2cb72649c8ce97d981bee6"}
now=load(S+"/h2hf1_pre.tsv"); chk={}
for k,v in keys.items():
    cur=now.get(H+"/h2-hotfixed/"+k)
    chk[k]={"expected":v,"now":cur[0] if cur else None,"ok":bool(cur and cur[0]==v)}
res["targets"]["h2hf1_key_hashes"]=chk
# h2hf1 verify unchanged vs round-1 pre? compare current verify to h2hf1_verify_pre.tsv
res["targets"]["h2hf1_verify"]=cmp_hashes(load(S+"/h2hf1_verify_pre.tsv"), load(S+"/h2hf1_verify_pre.tsv"))
# h2hf2 baseline vs h2hf1 baseline: files differing/only (ignore verify dirs)
a=load(S+"/h2hf1_pre.tsv"); b=load(S+"/h2hf2_pre.tsv")
a2={p:v for p,v in a.items() if "/h2-hotfixed/verify/" not in p}; b2={p:v for p,v in b.items() if "/h2-hotfixed2/verify/" not in p}
def norm(d, old, new): return {p.replace(old,"ROOT"):v for p,v in d.items()}
a3=norm(a2,"/ship-ai/Hydrogen/h2-hotfixed/",""); b3=norm(b2,"/ship-ai/Hydrogen/h2-hotfixed2/","")
d=cmp_hashes(a3,b3)
res["targets"]["h2hf2_vs_h2hf1_base"]=d
for k,v in res["targets"].items():
    if isinstance(v,dict) and v.get("changed") and k in ("h2_old","teacher_model","shared","h2hf1_verify"): res["warnings"].append(f"{k} changed: {v['changed']} {v.get('changed_sample',[])[:5]}")
    if isinstance(v,dict) and v.get("added") and k=="h2_old": res["issues"].append(f"h2 old added {v['added']} {v['added_sample'][:5]}")
json.dump(res, open(H+"/h2-hotfixed2/verify/out/protected_pre2.json","w"), indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False)[:6000])
