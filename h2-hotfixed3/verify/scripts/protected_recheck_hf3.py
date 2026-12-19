#!/usr/bin/env python3
"""H2-hotfixed3 verifier: protected recheck — h2-hotfixed2 frozen (07:15:56Z baseline), old h2-hotfixed, old H2,
teacher model, shared, llama.cpp, h3 verify scope, publish git/GitHub."""
import hashlib, json, os, subprocess, time
H="/ship-ai/Hydrogen"; S=H+"/h2-hotfixed3/verify/snapshots"; OUT=H+"/h2-hotfixed3/verify/out"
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
    return {"label":label,"pre":len(pre),"now":len(now),"changed":len(changed),"added":len(added),"removed":len(removed),"changed_sample":changed[:8],"added_sample":added[:8],"removed_sample":removed[:8]}
res={"checked_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"issues":[],"warnings":[],"targets":{}}
# h2-hotfixed2 frozen vs h2hf2_pre snapshot (excl verify), verify vs pre
res["targets"]["h2hf2_files"]=cmp(load5(S+"/h2hf2_pre.tsv"), tree(H+"/h2-hotfixed2", excl=(H+"/h2-hotfixed2/verify/",)), "h2hf2")
res["targets"]["h2hf2_verify"]=cmp(load5(S+"/h2hf2_verify_pre.tsv"), tree(H+"/h2-hotfixed2/verify"), "h2hf2_verify")
# old h2-hotfixed vs round-2 baseline snapshots (h2hf1_pre from hotfixed2 verify snapshots, or h3 snapshot h2hf1_now)
R2=H+"/h2-hotfixed2/verify/snapshots"
base1 = (R2+"/h2hf1_pre.tsv") if os.path.exists(R2+"/h2hf1_pre.tsv") else (S+"/h2hf1_now.tsv")
res["targets"]["h2hf1_files"]=cmp(load5(base1), tree(H+"/h2-hotfixed", excl=(H+"/h2-hotfixed/verify/",)), "h2hf1")
base1v = (R2+"/h2hf1_verify_pre.tsv") if os.path.exists(R2+"/h2hf1_verify_pre.tsv") else (S+"/h2hf1_verify_now.tsv")
res["targets"]["h2hf1_verify"]=cmp(load5(base1v), tree(H+"/h2-hotfixed/verify"), "h2hf1_verify")
# old H2 vs round-2 baseline (h2_now.tsv in R2 snapshots or h3 h2_now pre)
baseH = (R2+"/h2_now.tsv") if os.path.exists(R2+"/h2_now.tsv") else (S+"/h2_now.tsv")
res["targets"]["h2_old"]=cmp(load5(baseH), tree(H+"/h2"), "h2_old")
# teacher
baseT = (R2+"/teacher_model_now.tsv") if os.path.exists(R2+"/teacher_model_now.tsv") else (S+"/teacher_model_now.tsv")
res["targets"]["teacher_model"]=cmp(load5(baseT), tree(H+"/model"), "teacher_model")
# shared
def load_shared(path):
    d={}
    for l in open(path, encoding="utf-8", errors="replace"):
        parts=l.rstrip("\n").split("\t")
        if len(parts)==5: h,sz,mt,kind,p=parts
        else: h,sz,mt,p=parts
        d[p]=(h,int(sz),int(mt))
    return d
baseS = (R2+"/shared_meta_now.tsv") if os.path.exists(R2+"/shared_meta_now.tsv") else (S+"/shared_meta_now.tsv")
pre=load_shared(baseS); now=load_shared(S+"/shared_meta_now.tsv")
added=sorted(set(now)-set(pre)); removed=sorted(set(pre)-set(now)); ch=[p for p in set(pre)&set(now) if pre[p]!=now[p]]
res["targets"]["shared"]={"pre":len(pre),"now":len(now),"changed":len(ch),"added":len(added),"removed":len(removed),"changed_sample":ch[:6],"added_sample":added[:6],"removed_sample":removed[:6]}
try:
    r=subprocess.run(["git","rev-parse","HEAD"],cwd=H+"/llama.cpp",capture_output=True,text=True,timeout=20); s=subprocess.run(["git","status","--porcelain"],cwd=H+"/llama.cpp",capture_output=True,text=True,timeout=20)
    res["targets"]["llama_cpp"]={"head":r.stdout.strip(),"clean":s.stdout.strip()=="","matches_pre":r.stdout.strip()=="e922afc6eaafefa3aafe1ef5a806643171b46841"}
except Exception as e: res["targets"]["llama_cpp"]={"err":str(e)}
res["targets"]["h3_verify"]={"n_files":len(tree(H+"/h2-hotfixed3/verify")),"note":"verifier-owned scope; grows during round"}
# publish: API (remote reachable) + local git unavailable on remote; record API codes/body + tag list names
g={}
for name,url in (("releases","https://api.github.com/repos/ship2057/Hydrogen/releases"),("release_by_tag_v022","https://api.github.com/repos/ship2057/Hydrogen/releases/tags/v0.2.2-h2-hotfixed2"),("release_by_tag_v021","https://api.github.com/repos/ship2057/Hydrogen/releases/tags/v0.2.1-h2-hotfixed"),("tags","https://api.github.com/repos/ship2057/Hydrogen/tags?per_page=30")):
    try:
        r=subprocess.run(["curl","-sS","-m","15","-o","/tmp/gh3p.json","-w","%{http_code}",url],capture_output=True,text=True,timeout=25)
        body=open("/tmp/gh3p.json","rb").read().decode("utf-8","replace"); g["api_"+name]={"code":r.stdout.strip(),"body_head":body[:500]}
        if name=="tags":
            try: g["api_tags_names"]=[t.get("name") for t in json.loads(body)]
            except Exception: pass
        if name=="releases":
            try: g["api_release_tags"]=[x.get("tag_name") for x in json.loads(body)][:10]
            except Exception: pass
    except Exception as e: g["api_"+name]={"err":str(e)}
res["targets"]["publish"]=g
res["targets"]["github"]={"readme_sha_hint":"see h2-hotfixed2 README 04f0bdf4 / MANIFEST 66eae8ca / REPORT 572be574; round-3 publish state recorded in REPORT from local git"}
for k,v in res["targets"].items():
    if isinstance(v,dict) and (v.get("changed") or v.get("removed")): res["issues"].append(f"{k} changed/removed: {v.get('changed')}/{v.get('removed')} {v.get('changed_sample',[])[:4]}")
    if isinstance(v,dict) and v.get("added") and k in ("h2hf1_files","h2hf1_verify","teacher_model","shared"): res["issues"].append(f"{k} added: {v.get('added')} {v.get('added_sample',[])[:3]}")
    if k=="llama_cpp" and isinstance(v,dict) and not (v.get("clean") and v.get("matches_pre")): res["issues"].append(f"llama.cpp modified: {v}")
json.dump(res, open(OUT+"/protected_recheck.json","w"), indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False)[:4500])
