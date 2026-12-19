#!/usr/bin/env python3
"""Independent H2 environment/claim collector. Own commands; writes verify/out/env_audit.json."""
import hashlib, json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path
H2 = Path("/ship-ai/Hydrogen/h2"); OUT = H2 / "verify/out"; OUT.mkdir(parents=True, exist_ok=True)
def run(cmd, timeout=60, shell=False):
    try:
        r = subprocess.run(cmd, shell=shell, capture_output=True, text=True, timeout=timeout)
        return {"cmd": cmd if isinstance(cmd, str) else " ".join(cmd), "rc": r.returncode, "out": r.stdout.strip(), "err": r.stderr.strip()[-500:]}
    except Exception as e:
        return {"cmd": str(cmd), "rc": None, "out": "", "err": f"{type(e).__name__}: {e}"}
res = {"collected_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "issues": [], "observations": []}
res["host"] = {"hostname": run(["hostname"]), "uname": run(["uname", "-a"]), "whoami": run(["whoami"]), "date": run(["date", "-u", "+%FT%TZ"])}
res["cpu_mem"] = {"cpu": run("lscpu | grep -E 'Model name|^CPU\\(s\\)|Thread|Socket|Core'", shell=True), "mem": run(["free", "-h"]), "loadavg": open("/proc/loadavg").read().strip()}
res["disk"] = run(["df", "-h", "/ship-ai/Hydrogen", "/ship-ai"])
res["gpu"] = {"rocm_smi": run(["rocm-smi", "--showproductname", "--showmeminfo", "vram"], timeout=30), "amdsmi": run("amdsmi --list 2>&1 | head -20", shell=True, timeout=30), "nvidia": run(["nvidia-smi"], timeout=10)}
# torch via pyenv
res["pyenv"] = run(["/ship-ai/rongqing/shared/pyenv-vllm/bin/python", "-c",
  "import sys,torch,numpy,transformers; print('python',sys.version.split()[0]); print('torch',torch.__version__); print('cuda_available',torch.cuda.is_available()); print('device_count',torch.cuda.device_count()); print('device_names',[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else []); print('numpy',numpy.__version__); print('transformers',transformers.__version__)"], timeout=60)
res["tools"] = {k: run(cmd, timeout=15) for k, cmd in {"go": ["go", "version"], "gcc": ["gcc", "--version"], "cmake": ["cmake", "--version"], "rustc": ["rustc", "--version"], "git": ["git", "--version"]}.items()}
res["llama_cpp"] = {"head": run(["git", "-C", "/ship-ai/Hydrogen/llama.cpp", "rev-parse", "HEAD"]), "describe": run(["git", "-C", "/ship-ai/Hydrogen/llama.cpp", "describe", "--always", "--dirty"]), "status": run(["git", "-C", "/ship-ai/Hydrogen/llama.cpp", "status", "--short"]), "log": run(["git", "-C", "/ship-ai/Hydrogen/llama.cpp", "log", "-1", "--format=%H %ci %s"]), "bins": run("ls -la /ship-ai/Hydrogen/llama.cpp/build-rocm/bin/", shell=True), "server_version": run(["/ship-ai/Hydrogen/llama.cpp/build-rocm/bin/llama-server", "--version"], timeout=20), "bench_version": run(["/ship-ai/Hydrogen/llama.cpp/build-rocm/bin/llama-bench", "--version"], timeout=20), "rocm_build_flags": run("ls /ship-ai/Hydrogen/llama.cpp/build-rocm/CMakeCache.txt && grep -E 'GGML_HIP|AMDGPU|CMAKE_BUILD_TYPE|GGML_CUDA|HIP' /ship-ai/Hydrogen/llama.cpp/build-rocm/CMakeCache.txt | head -20", shell=True)}
res["teacher_model"] = {"files": [], "dir": "/ship-ai/Hydrogen/model/Qwen4-35B-A3B-GGUF"}
for dp, dns, fns in os.walk("/ship-ai/Hydrogen/model"):
    for fn in sorted(fns):
        p = os.path.join(dp, fn); st = os.stat(p)
        res["teacher_model"]["files"].append({"path": p, "bytes": st.st_size, "mtime": int(st.st_mtime)})
res["teacher_model"]["files"].sort(key=lambda x: x["path"])
res["teacher_model"]["n_files"] = len(res["teacher_model"]["files"]); res["teacher_model"]["total_bytes"] = sum(f["bytes"] for f in res["teacher_model"]["files"])
# teacher server
def http(url, timeout=8):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r: return {"status": r.status, "body": r.read().decode("utf-8", "replace")[:4000]}
    except Exception as e: return {"error": f"{type(e).__name__}: {e}"}
res["teacher_server"] = {"health": http("http://127.0.0.1:8080/health"), "models": http("http://127.0.0.1:8080/v1/models"), "props": http("http://127.0.0.1:8080/props"), "log_tail": ""}
try: res["teacher_server"]["log_tail"] = "\n".join(open(H2 / "logs/llama-server.log", errors="replace").read().splitlines()[-40:])
except Exception as e: res["teacher_server"]["log_tail"] = f"ERR {e}"
res["processes"] = run("ps -eo pid,user,pcpu,pmem,etime,args --sort=-pcpu | grep -E 'llama|python|vllm|train' | grep -v grep | head -20 | cut -c1-220", shell=True)
res["h2_perms"] = run("ls -ld /ship-ai/Hydrogen/h2 /ship-ai/Hydrogen/h2/* /ship-ai/Hydrogen/h2/verify; echo '---'; find /ship-ai/Hydrogen/h2 -maxdepth 1 -type d -printf '%m %u %g %p\\n' | sort", shell=True)
res["h2_files"] = run("find /ship-ai/Hydrogen/h2 -maxdepth 3 -type f -not -path '*/h1_ref/*' -not -path '*/verify/*' -printf '%TY-%Tm-%Td %TH:%TM %10s %p\\n' | sort -k3 | head -80", shell=True)
json.dump(res, open(OUT / "env_audit.json", "w"), indent=1, ensure_ascii=False)
# concise print
for k in ("host", "cpu_mem", "gpu", "pyenv", "tools", "llama_cpp", "teacher_server", "processes", "h2_perms"):
    v = res[k]
    print("==", k, "==")
    if isinstance(v, dict):
        for kk, vv in v.items():
            s = vv if isinstance(vv, str) else json.dumps(vv, ensure_ascii=False)
            print(f"  {kk}: {s[:500]}")
print("teacher_model:", res["teacher_model"]["n_files"], "files", res["teacher_model"]["total_bytes"], "bytes")
print("issues:", res["issues"])
