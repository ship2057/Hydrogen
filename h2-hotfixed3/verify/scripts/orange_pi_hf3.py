#!/usr/bin/env python3
"""Hotfixed2 verifier: independent Orange Pi arm64 run (staged final binaries/models/index)."""
import json, os, resource, subprocess, time, hashlib
D="/home/HwHiAiUser/h2hotfix3_verify/final"; OUT="/home/HwHiAiUser/h2hotfix3_verify/out_" + time.strftime("%H%M%S", time.gmtime())
os.makedirs(OUT, exist_ok=True)
def run(name, cmd, timeout=900):
    t=time.time()
    try:
        p=subprocess.run(cmd, capture_output=True, timeout=timeout); rc=p.returncode; so=p.stdout.decode("utf-8","replace"); se=p.stderr.decode("utf-8","replace")
    except subprocess.TimeoutExpired: rc=-9; so=""; se="TIMEOUT"
    wall=time.time()-t; ru=resource.getrusage(resource.RUSAGE_CHILDREN)
    open(os.path.join(OUT,name+".out"),"w").write(so); open(os.path.join(OUT,name+".err"),"w").write(se)
    print(json.dumps({"name":name,"rc":rc,"wall_s":round(wall,3),"maxrss_kb":ru.ru_maxrss}), flush=True)
os.chdir(D)
open(os.path.join(OUT,"device.txt"),"w").write(subprocess.run("uname -a; nproc; grep -c processor /proc/cpuinfo; free -m | head -2; df -h / | tail -1; npu-smi info 2>&1 | head -25", shell=True, capture_output=True, text=True).stdout)
CLI=D+"/h2cli-linux-arm64"; H1=D+"/h1cli-linux-arm64"
MODELS={n:D+"/tinyllm_hotfix3_%s.h2m"%n for n in ("balanced","hc","hc_rand","base","nomem") if os.path.exists(D+"/tinyllm_hotfix3_%s.h2m"%n)}
IDMODEL=D+"/tinyllm_hotfix2_hc_rand.h2m"  # retained identity model (v4 0cfd5fe1)
RAW=D+"/h2_hotfixed3_rag_raw.h2mi"; SUM=D+"/h2_hotfixed3_rag_summary.h2mi"; BRK=D+"/h2_hotfixed3_rag_broken_compress.h2mi"; H1M=D+"/h1_128.h1m"
os.system("sha256sum h2cli-linux-arm64 h1cli-linux-arm64 tinyllm_hotfix3_*.h2m tinyllm_hotfix2_hc_rand.h2m h2_hotfixed3_rag_*.h2mi h1_128.h1m > "+OUT+"/staged_sha.txt 2>/dev/null")
run("selfcheck",[CLI,"-selfcheck","-json"])
hc=MODELS.get("balanced") or MODELS.get("hc") or list(MODELS.values())[0]  # primary = Balanced copy when staged
run("selfcheck_full",[CLI,"-selfcheck","-llm-model",hc,"-mem-index",RAW,"-image-model",H1M,"-json"])
for T in (1,4):
    for i in (1,2,3):
        run("bench_t%d_r%d"%(T,i),[CLI,"-llm-model",hc,"-prompt","你是谁","-max-new","32","-threads",str(T),"-json"])
# identity subsets: hc & hc_rand; RAG on/off; max_new 96 & 160; optional rp/stop flags if supported
for mname in [m for m in ("balanced","hc","hc_rand") if m in MODELS]:
    if mname not in MODELS: continue
    for mn in (96,160):
        for cond, extra in (("rag_on",["-mem-index",RAW,"-context-hits","3","-context-chars","600","-mem-mode","auto"]),("rag_off",[])):
            run("id_%s_m%d_%s"%(mname,mn,cond),[CLI,"-llm-model",MODELS[mname],"-in",D+"/identity_subset.jsonl","-jsonl-out",os.path.join(OUT,"id_%s_m%d_%s.jsonl"%(mname,mn,cond)),"-max-new",str(mn),"-threads","4"]+extra)
if os.path.exists(IDMODEL):
    for cond, extra in (("rag_on",["-mem-index",RAW,"-context-hits","3","-context-chars","600","-mem-mode","auto"]),("rag_off",[])):
        run("id_identityv4_m96_%s"%cond,[CLI,"-llm-model",IDMODEL,"-in",D+"/identity_subset.jsonl","-jsonl-out",os.path.join(OUT,"id_identityv4_m96_%s.jsonl"%cond),"-max-new","96","-threads","4"]+extra)
for cond, extra in (("rag_on",["-mem-index",RAW,"-context-hits","3","-context-chars","600","-mem-mode","auto"]),("rag_off",[])):
    run("ircode_%s"%cond,[CLI,"-llm-model",hc,"-in",D+"/ir_code_subset.jsonl","-jsonl-out",os.path.join(OUT,"ircode_%s.jsonl"%cond),"-max-new","160","-threads","4"]+extra)
for i in (1,2,3):
    run("mem_query_r%d"%i,[CLI,"-llm-model",hc,"-prompt","你是谁","-max-new","32","-mem-index",RAW,"-context-hits","3","-context-chars","600","-threads","4","-json"])
for i in (1,2):
    run("image_via_h2cli_r%d"%i,[CLI,"-llm-model",hc,"-image-model",H1M,"-h1cli",H1,"-prompt","a red circle on a white background","-out",os.path.join(OUT,"img_h2_%d.png"%i),"-threads","4","-json"])
print("DONE", OUT)
