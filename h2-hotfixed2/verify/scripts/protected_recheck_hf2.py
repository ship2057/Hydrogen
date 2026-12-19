#!/usr/bin/env python3
"""H2-hotfixed2 verifier: protected recheck — old H2, old h2-hotfixed (incl verify), teacher model, shared, llama.cpp,
h2-hotfixed2 own verify scope, publish git/GitHub state, local mirror."""
import hashlib, json, os, subprocess, time
H="/ship-ai/Hydrogen"; S=H+"/h2-hotfixed2/verify/snapshots"; OUT=H+"/h2-hotfixed2/verify/out"
def sha(p, chunk=1<<20):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(chunk),b""): h.update(b)
    return h.hexdigest()
def load5(path):
    d={}
    for l in open(path, encoding="utf-8", errors="replace"):
        h,sz,mt,kind,p=l.rstrip("\n").split("\t",4); d[p]=(h,int(sz),int(mt),kind)
    return d
def tree(root, excl=()):
    root=root.rstrip("/"); d={}
    for dp,dns,fns in os.walk(root):
        dns.sort(); fns.sort()
        if any((dp+"/").startswith(e) for e in excl): dns[:]=[]; continue
        for fn in fns:
            p=dp+"/"+fn
            try: st=os.lstat(p)
            except FileNotFoundError: continue
            if os.path.islink(p): d[p]=("->"+os.readlink(p),st.st_size,int(st.st_mtime),"L")
            else: d[p]=(sha(p),st.st_size,int(st.st_mtime),"F")
    return d
def cmp(pre, now, label, allow=()):
    added=sorted(set(now)-set(pre)-set(allow)); removed=sorted(set(pre)-set(now))
    changed=[p for p in set(pre)&set(now) if pre[p][0]!=now[p][0] or pre[p][1]!=now[p][1]]
    return {"label":label,"pre":len(pre),"now":len(now),"changed":len(changed),"added":len(added),"removed":len(removed),"changed_sample":changed[:6],"added_sample":added[:6],"removed_sample":removed[:6]}
res={"checked_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"issues":[],"targets":{}}
# old H2 vs round-1 pre
res["targets"]["h2_old"]=cmp(load5(H+"/h2-hotfixed/verify/snapshots/h2_pre.tsv"), tree(H+"/h2"), "h2_old")
# old h2-hotfixed vs baseline snapshot (excl verify), verify vs baseline, exceptions: none expected except teacher log? no
pre=load5(S+"/h2hf1_pre.tsv"); res["targets"]["h2hf1_files"]=cmp(pre, tree(H+"/h2-hotfixed", excl=(H+"/h2-hotfixed/verify/",)), "h2hf1")
pre=load5(S+"/h2hf1_verify_pre.tsv"); res["targets"]["h2hf1_verify"]=cmp(pre, tree(H+"/h2-hotfixed/verify"), "h2hf1_verify")
# teacher model, shared, llama.cpp
pre=load5(H+"/h2-hotfixed/verify/snapshots/teacher_model_pre.tsv"); res["targets"]["teacher_model"]=cmp(pre, tree(H+"/model"), "teacher_model")
def load_shared(path):
    d={}
    for l in open(path, encoding="utf-8", errors="replace"):
        parts=l.rstrip("\n").split("\t")
        if len(parts)==5: h,sz,mt,kind,p=parts
        else: h,sz,mt,p=parts
        d[p]=(h,int(sz),int(mt))
    return d
pre=load_shared(H+"/h2-hotfixed/verify/snapshots/shared_meta_pre.tsv"); now=load_shared(S+"/shared_meta_now.tsv")
added=sorted(set(now)-set(pre)); removed=sorted(set(pre)-set(now)); ch=[p for p in set(pre)&set(now) if pre[p]!=now[p]]
res["targets"]["shared"]={"pre":len(pre),"now":len(now),"changed":len(ch),"added":len(added),"removed":len(removed),"changed_sample":ch[:6],"added_sample":added[:6],"removed_sample":removed[:6]}
try:
    r=subprocess.run(["git","rev-parse","HEAD"],cwd=H+"/llama.cpp",capture_output=True,text=True,timeout=30); s=subprocess.run(["git","status","--porcelain"],cwd=H+"/llama.cpp",capture_output=True,text=True,timeout=30)
    res["targets"]["llama_cpp"]={"head":r.stdout.strip(),"clean":s.stdout.strip()=="","matches_pre":r.stdout.strip()=="e922afc6eaafefa3aafe1ef5a806643171b46841"}
except Exception as e: res["targets"]["llama_cpp"]={"err":str(e)}
# h2-hotfixed2 own verify scope (report counts, no constraint)
res["targets"]["h2hf2_verify"]={"n_files":len(tree(H+"/h2-hotfixed2/verify")),"note":"verifier-owned scope; grows during round"}
# publish git state
repo="/home/ship-2057/项目-未知/Hydrogen/Hydrogen"; g={}
for k,a in (("head",["rev-parse","HEAD"]),("tag_obj",["rev-parse","v0.2.1-h2-hotfixed"]),("tag_commit",["rev-parse","v0.2.1-h2-hotfixed^{commit}"]),("status",["status","--porcelain"])):
    try: r=subprocess.run(["git"]+a,cwd=repo,capture_output=True,text=True,timeout=20); g[k]=r.stdout.strip()
    except Exception as e: g[k]="ERR:"+str(e)
for name,url in (("releases","https://api.github.com/repos/ship2057/Hydrogen/releases"),("release_by_tag","https://api.github.com/repos/ship2057/Hydrogen/releases/tags/v0.2.1-h2-hotfixed")):
    try:
        r=subprocess.run(["curl","-sS","-m","15","-o","/tmp/gh2.json","-w","%{http_code}",url],capture_output=True,text=True,timeout=25); g["api_"+name]={"code":r.stdout.strip(),"body_head":open("/tmp/gh2.json","rb").read(400).decode("utf-8","replace")}
    except Exception as e: g["api_"+name]={"err":str(e)}
res["targets"]["publish"]=g
for k,v in res["targets"].items():
    if isinstance(v,dict) and (v.get("changed") or v.get("removed")):
        res["issues"].append(f"{k} changed/removed: {v.get('changed')}/{v.get('removed')} {v.get('changed_sample',[])[:3]}")
    if isinstance(v,dict) and v.get("added") and k in ("h2_old","h2hf1_files","h2hf1_verify","teacher_model","shared"):
        res["issues"].append(f"{k} added: {v.get('added')} {v.get('added_sample',[])[:3]}")
    if k=="llama_cpp" and isinstance(v,dict) and not (v.get("clean") and v.get("matches_pre")): res["issues"].append(f"llama.cpp modified: {v}")
    if k=="publish" and isinstance(v,dict):
        if v.get("api_release_by_tag",{}).get("code")=="200": res["warnings"].append("GitHub Release for v0.2.1-h2-hotfixed now EXISTS (was 404 in pre-check)")
json.dump(res, open(OUT+"/protected_recheck.json","w"), indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False)[:5000])
