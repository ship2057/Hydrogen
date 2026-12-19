#!/usr/bin/env python3
"""H2-hotfixed3 verifier: pre-snapshot h3 workspace + frozen h2-hotfixed2 baseline + protected dirs + git/API + Orange Pi."""
import hashlib, json, os, subprocess, time
H="/ship-ai/Hydrogen"; D=H+"/h2-hotfixed3"; S=D+"/verify/snapshots"; os.makedirs(S, exist_ok=True)
def sha(p, chunk=1<<20):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(chunk),b""): h.update(b)
    return h.hexdigest()
def tree(root, excl=()):
    root=root.rstrip("/"); rows=[]; n=0; tot=0
    for dp,dns,fns in os.walk(root):
        dns.sort(); fns.sort()
        if any((dp+"/").startswith(e) for e in excl): dns[:]=[]; continue
        for fn in fns:
            p=dp+"/"+fn
            try: st=os.lstat(p)
            except FileNotFoundError: continue
            if os.path.islink(p): rows.append(("L", st.st_size, int(st.st_mtime), p, "->"+os.readlink(p)))
            else:
                h=sha(p); rows.append(("F", st.st_size, int(st.st_mtime), p, h)); n+=1; tot+=st.st_size
    return rows,n,tot
def write_tsv(name, rows):
    with open(S+"/"+name,"w",encoding="utf-8") as f:
        for kind,sz,mt,p,h in rows: f.write("%s\t%d\t%d\t%s\t%s\n"%(h,sz,mt,kind,p))
def tree_sha(rows):
    h=hashlib.sha256()
    for kind,sz,mt,p,x in rows: h.update((p+"\t"+x+"\n").encode())
    return h.hexdigest()
res={"generated_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"warnings":[],"observations":[]}
# 1) h3 pre (excl verify) + current verify as-is
rows,n,tot=tree(D, excl=(D+"/verify/",)); write_tsv("h3_pre.tsv",rows); res["h3_pre"]={"n_files":n,"bytes":tot,"tree_sha256":tree_sha(rows)}
vrows,vn,vt=tree(D+"/verify"); write_tsv("h3_verify_pre.tsv",vrows); res["h3_verify_pre"]={"n_files":vn,"bytes":vt,"tree_sha256":tree_sha(vrows)}
# 2) h2-hotfixed2 frozen baseline NOW (excl verify) + verify
rows,n,tot=tree(H+"/h2-hotfixed2", excl=(H+"/h2-hotfixed2/verify/",)); write_tsv("h2hf2_pre.tsv",rows); res["h2hf2_pre"]={"n_files":n,"bytes":tot,"tree_sha256":tree_sha(rows)}
vrows,vn,vt=tree(H+"/h2-hotfixed2/verify"); write_tsv("h2hf2_verify_pre.tsv",vrows); res["h2hf2_verify_pre"]={"n_files":vn,"bytes":vt,"tree_sha256":tree_sha(vrows)}
# 3) old H2 / old h2-hotfixed / teacher / llama.cpp / shared
rows,n,tot=tree(H+"/h2"); write_tsv("h2_now.tsv",rows); res["h2_now"]={"n_files":n,"bytes":tot,"tree_sha256":tree_sha(rows)}
rows,n,tot=tree(H+"/h2-hotfixed", excl=(H+"/h2-hotfixed/verify/",)); write_tsv("h2hf1_now.tsv",rows); res["h2hf1_now"]={"n_files":n,"bytes":tot,"tree_sha256":tree_sha(rows)}
vrows,vn,vt=tree(H+"/h2-hotfixed/verify"); write_tsv("h2hf1_verify_now.tsv",vrows); res["h2hf1_verify_now"]={"n_files":vn,"bytes":vt,"tree_sha256":tree_sha(vrows)}
rows,n,tot=tree(H+"/model"); write_tsv("teacher_model_now.tsv",rows); res["teacher_model_now"]={"n_files":n,"bytes":tot,"tree_sha256":tree_sha(rows)}
sh={}; root="/ship-ai/rongqing/shared"
for dp,dns,fns in os.walk(root):
    for fn in fns:
        p=dp+"/"+fn
        try: s2=os.lstat(p)
        except FileNotFoundError: continue
        sh[p]=("->"+os.readlink(p) if os.path.islink(p) else "", s2.st_size, int(s2.st_mtime))
with open(S+"/shared_meta_now.tsv","w") as f:
    for p,v in sorted(sh.items()): f.write("%s\t%d\t%d\t%s\n"%(v[0],v[1],v[2],p))
res["shared_now"]={"n":len(sh)}
try:
    r=subprocess.run(["git","rev-parse","HEAD"],cwd=H+"/llama.cpp",capture_output=True,text=True,timeout=20); st=subprocess.run(["git","status","--porcelain"],cwd=H+"/llama.cpp",capture_output=True,text=True,timeout=20)
    res["llama_cpp"]={"head":r.stdout.strip(),"clean":st.stdout.strip()==""}
except Exception as e: res["llama_cpp"]={"err":str(e)}
# 4) h3 key copied-from-h2 docs (h2 v4/v3 models/index/APK/verify baseline)
keys={}
for f in ("README.md","MANIFEST.json","REPORT.md","verify/REPORT.md","models/tinyllm_hotfix2_hc_rand.h2m","models/tinyllm_hotfix_hc_rand.h2m","memory/index/h2_hotfixed2_rag_raw.h2mi","android/dist/hydrogen-h2-hotfix2-debug.apk"):
    p=H+"/h2-hotfixed2/"+f
    if os.path.exists(p): keys[f]={"sha256":sha(p),"bytes":os.path.getsize(p),"mtime":int(os.path.getmtime(p))}
res["h2hf2_key"]=keys
# 5) git publish repo state (local) + GitHub API (remote network)
repo="/home/ship-2057/项目-未知/Hydrogen/Hydrogen"; g={}
for k,a in (("head",["rev-parse","HEAD"]),("tag_obj",["rev-parse","v0.2.1-h2-hotfixed"]),("tag_commit",["rev-parse","v0.2.1-h2-hotfixed^{commit}"]),("status",["status","--porcelain"]),("tags",["tag","-l"])):
    try: r=subprocess.run(["git"]+a,cwd=repo,capture_output=True,text=True,timeout=20); g[k]=r.stdout.strip()
    except Exception as e: g[k]="ERR:"+str(e)
for name,url in (("releases","https://api.github.com/repos/ship2057/Hydrogen/releases"),("release_by_tag","https://api.github.com/repos/ship2057/Hydrogen/releases/tags/v0.2.1-h2-hotfixed"),("tags","https://api.github.com/repos/ship2057/Hydrogen/tags?per_page=20")):
    try:
        r=subprocess.run(["curl","-sS","-m","15","-o","/tmp/gh3.json","-w","%{http_code}",url],capture_output=True,text=True,timeout=25); g["api_"+name]={"code":r.stdout.strip(),"body_head":open("/tmp/gh3.json","rb").read(300).decode("utf-8","replace")}
    except Exception as e: g["api_"+name]={"err":str(e)}
res["git_github"]=g
# 6) Orange Pi state
try:
    r=subprocess.run(["ssh","-o","BatchMode=yes","-o","ConnectTimeout=10","HwHiAiUser@100.109.219.71","date -u '+%Y-%m-%dT%H:%M:%SZ'; hostname; nproc; free -m | head -2; ls -d /home/HwHiAiUser/h2hotfix* 2>/dev/null; du -sh /home/HwHiAiUser/h2hotfix* 2>/dev/null"],capture_output=True,text=True,timeout=40)
    res["orange_pi"]={"rc":r.returncode,"out":r.stdout[:1500],"err":r.stderr[:200]}
except Exception as e: res["orange_pi"]={"err":str(e)}
json.dump(res,open(S+"/pre_summary.json","w"),indent=1,ensure_ascii=False)
print(json.dumps(res,indent=1,ensure_ascii=False)[:6000])
