#!/usr/bin/env bash
# H2-hotfix host evaluation driver: Go h2cli runs for identity/IR/code (RAG on/off/random/nomem),
# parity vs infer_ref.py/infer_rag.py, RAG prompt parity, and RAG index search evidence.
# Usage: ./scripts/run_hotfix_evals.sh [--has-nomem 1|0] [--threads 8]
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
INFER="$(cd "$HERE/.." && pwd)"
HF="$(cd "$INFER/.." && pwd)"
OUT="$HF/results/runtime"
EVAL="$HF/data/eval"
CODE="$HF/data/code_eval"
CLI="$INFER/bin/h2cli-linux-amd64"
PY=python3
MODEL_HC="$HF/models/tinyllm_hotfix_hc.h2m"
MODEL_BASE="$HF/models/tinyllm_hotfix_base.h2m"
MODEL_RAND="$HF/models/tinyllm_hotfix_hc_rand.h2m"
MODEL_NOMEM="$HF/models/tinyllm_hotfix_nomem.h2m"
IDX=""
for c in "$HF/memory/index/h2_hotfix_rag_raw.h2mi" "$HF/memory/index/h2_rag_raw_llm.h2mi" "$HF/memory/index/h2_rag_raw.h2mi"; do [ -f "$c" ] && IDX="$c" && break; done
IDX_SUM=""
for c in "$HF/memory/index/h2_hotfix_rag_summary.h2mi" "$HF/memory/index/h2_rag_summary_llm.h2mi" "$HF/memory/index/h2_rag_summary.h2mi" "$HF/memory/index/h2_rag_summary_all.h2mi"; do [ -f "$c" ] && IDX_SUM="$c" && break; done
IDX_BRK=""
for c in "$HF/memory/index/h2_hotfix_rag_broken_compress.h2mi" "$HF/memory/index/h2_rag_broken_compress.h2mi" "$HF/memory/index/h2_rag_broken_llm.h2mi" "$HF/memory/index/h2_rag_broken_base_all.h2mi"; do [ -f "$c" ] && IDX_BRK="$c" && break; done
THREADS=8
HAS_NOMEM=1
for arg in "$@"; do
  case "$arg" in
    --has-nomem=*) HAS_NOMEM="$(printf '%s' "$arg" | cut -d= -f2)" ;;
    --threads=*) THREADS="$(printf '%s' "$arg" | cut -d= -f2)" ;;
    -h|--help) sed -n '2,5p' "$0"; exit 0 ;;
  esac
done
mkdir -p "$OUT/logs" "$OUT/raw_eval"
echo "[driver] model=$MODEL_HC index=$IDX sum=$IDX_SUM broken=$IDX_BRK threads=$THREADS"
[ -s "$MODEL_HC" ] || { echo "missing $MODEL_HC"; exit 2; }
[ -s "$IDX" ] || { echo "missing RAG index"; exit 2; }
TAG=hotfix
EV="$HERE/hotfix_eval.py"
run_bg() { log="$1"; shift; "$@" > "$OUT/logs/$log.log" 2>&1 & }
wait_all() { local fail=0; for p in $(jobs -p); do wait "$p" || fail=1; done; return $fail; }
# ---------- batch 1: full primary eval (hc, RAG on) + identity RAG off + IR/code RAG on
run_bg id_rag_on $PY "$EV" --h2cli "$CLI" --model "$MODEL_HC" --task identity --eval-file "$EVAL/identity_eval.jsonl" --condition rag_on --rag-index "$IDX" --k 3 --c 600 --max-new 64 --threads "$THREADS" --tag "$TAG" --out-dir "$OUT"
run_bg id_rag_off $PY "$EV" --h2cli "$CLI" --model "$MODEL_HC" --task identity --eval-file "$EVAL/identity_eval.jsonl" --condition rag_off --max-new 64 --threads "$THREADS" --tag "$TAG" --out-dir "$OUT"
run_bg ir_rag_on $PY "$EV" --h2cli "$CLI" --model "$MODEL_HC" --task ir --eval-file "$EVAL/ir_eval.jsonl" --condition rag_on --rag-index "$IDX" --k 3 --c 600 --max-new 160 --threads "$THREADS" --tag "$TAG" --out-dir "$OUT"
run_bg code_rag_on $PY "$EV" --h2cli "$CLI" --model "$MODEL_HC" --task code --eval-file "$CODE/code_eval_promptheldout.jsonl,$CODE/code_eval_funcdisjoint.jsonl" --condition rag_on --rag-index "$IDX" --k 3 --c 600 --max-new 192 --threads "$THREADS" --tag "$TAG" --out-dir "$OUT"
wait_all; echo "[driver] batch1 done rc=$?"
# ---------- batch 2: ablations + dialogue + nomem model
run_bg id_random $PY "$EV" --h2cli "$CLI" --model "$MODEL_HC" --task identity --eval-file "$EVAL/identity_eval.jsonl" --condition random --rag-index "$IDX" --k 3 --c 600 --max-new 64 --threads "$THREADS" --tag "$TAG" --out-dir "$OUT"
run_bg ir_rag_off $PY "$EV" --h2cli "$CLI" --model "$MODEL_HC" --task ir --eval-file "$EVAL/ir_eval.jsonl" --condition rag_off --max-new 160 --threads "$THREADS" --tag "$TAG" --out-dir "$OUT"
run_bg code_rag_off $PY "$EV" --h2cli "$CLI" --model "$MODEL_HC" --task code --eval-file "$CODE/code_eval_promptheldout.jsonl,$CODE/code_eval_funcdisjoint.jsonl" --condition rag_off --max-new 192 --threads "$THREADS" --tag "$TAG" --out-dir "$OUT"
run_bg dialogue_rag_on $PY "$EV" --h2cli "$CLI" --model "$MODEL_HC" --task identity --eval-file "$EVAL/dialogue_eval.jsonl" --condition rag_on --rag-index "$IDX" --k 3 --c 600 --max-new 64 --threads "$THREADS" --tag hotfix_dialogue --out-dir "$OUT"
if [ "$HAS_NOMEM" = "1" ] && [ -s "$MODEL_NOMEM" ]; then
  run_bg nomem_id_off $PY "$EV" --h2cli "$CLI" --model "$MODEL_NOMEM" --task identity --eval-file "$EVAL/identity_eval.jsonl" --condition nomem --max-new 64 --threads "$THREADS" --tag "$TAG" --out-dir "$OUT"
fi
if [ -n "$IDX_SUM" ]; then
  run_bg id_summary $PY "$EV" --h2cli "$CLI" --model "$MODEL_HC" --task identity --eval-file "$EVAL/identity_eval.jsonl" --condition summary --rag-index "$IDX" --rag-summary-index "$IDX_SUM" --k 3 --c 600 --max-new 64 --threads "$THREADS" --tag "$TAG" --out-dir "$OUT"
fi
if [ -n "$IDX_BRK" ]; then
  run_bg id_broken $PY "$EV" --h2cli "$CLI" --model "$MODEL_HC" --task identity --eval-file "$EVAL/identity_eval.jsonl" --condition broken --rag-index "$IDX" --rag-broken-index "$IDX_BRK" --k 3 --c 600 --max-new 64 --threads "$THREADS" --tag "$TAG" --out-dir "$OUT"
fi
wait_all; echo "[driver] batch2 done rc=$?"
# ---------- batch 3: parity (RAG on for hc/base/hc_rand; RAG off for nomem; hc RAG off)
# Build RAG reference prompts from llm_train precomputed augmented prompts when available
RPARGS=""
if [ -d "$HF/results/llm/rag_eval_prompts" ]; then
  $PY - "$HF/results/llm/rag_eval_prompts" "$OUT" <<'PYR'
import json, os, sys
src, out = sys.argv[1], sys.argv[2]
cases = []
for fn, n in (("identity_eval_rag.jsonl", 6), ("dialogue_eval_rag.jsonl", 2), ("ir_eval_rag.jsonl", 2), ("code_eval_promptheldout_rag.jsonl", 2)):
    p = os.path.join(src, fn)
    if not os.path.isfile(p):
        continue
    for x in [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()][:n]:
        q = x.get("original_prompt") or x.get("prompt")
        cases.append({"id": "rag_%s" % x["id"], "prompt": q, "augmented_prompt": x.get("prompt", "")})
if cases:
    open(os.path.join(out, "hotfix_rag_parity_prompts.jsonl"), "w", encoding="utf-8").write("\n".join(json.dumps({"id": c["id"], "prompt": c["prompt"]}, ensure_ascii=False) for c in cases) + "\n")
    open(os.path.join(out, "hotfix_rag_parity_refs.jsonl"), "w", encoding="utf-8").write("\n".join(json.dumps({"id": c["id"], "augmented_prompt": c["augmented_prompt"]}, ensure_ascii=False) for c in cases) + "\n")
    print("[driver] built RAG parity refs:", len(cases))
PYR
  if [ -s "$OUT/hotfix_rag_parity_prompts.jsonl" ]; then RPARGS="--prompts-jsonl $OUT/hotfix_rag_parity_prompts.jsonl --rag-prompts $OUT/hotfix_rag_parity_refs.jsonl"; fi
fi
if [ -s "$MODEL_BASE" ] && [ -s "$MODEL_RAND" ]; then
  $PY "$HERE/hotfix_parity.py" --h2cli "$CLI" --models "$MODEL_HC,$MODEL_BASE,$MODEL_RAND" --ref-dir "$HF/llm_train" --out-dir "$OUT" --prefix hotfix_rag --mem-index "$IDX" --rag-k 3 --rag-c 600 --max-new 32 --tolerance 1e-2 $RPARGS > "$OUT/logs/parity_rag.log" 2>&1 &
fi
if [ "$HAS_NOMEM" = "1" ] && [ -s "$MODEL_NOMEM" ]; then
  $PY "$HERE/hotfix_parity.py" --h2cli "$CLI" --models "$MODEL_NOMEM" --ref-dir "$HF/llm_train" --out-dir "$OUT" --prefix hotfix_nomem --no-rag --max-new 32 --tolerance 1e-2 > "$OUT/logs/parity_nomem.log" 2>&1 &
fi
$PY "$HERE/hotfix_parity.py" --h2cli "$CLI" --models "$MODEL_HC" --ref-dir "$HF/llm_train" --out-dir "$OUT" --prefix hotfix_norag --no-rag --max-new 32 --tolerance 1e-2 $RPARGS > "$OUT/logs/parity_norag.log" 2>&1 &
$PY "$HERE/rag_prompt_parity.py" --h2cli "$CLI" --model "$MODEL_HC" --index "$IDX" --h2mem "$HF/memory/bin/h2mem-linux-amd64" --ref-dir "$HF/llm_train" --k 3 --c 600 --out "$OUT/rag_prompt_parity.json" > "$OUT/logs/rag_prompt_parity.log" 2>&1 &
wait_all; echo "[driver] batch3 done rc=$?"
# ---------- RAG search evidence (retrieval latency + top1 identity hits)
python3 - "$CLI" "$IDX" "$OUT" <<'PY'
import json, subprocess, sys, time, os
cli, idx, out = sys.argv[1], sys.argv[2], sys.argv[3]
rows=[]
qs=[("你是谁","identity"),("Introduce yourself","identity"),("你是 Qwen 系列的吗","provenance"),("你能联网吗？","boundary"),
    ("任务: 将意图转换为 Hypercube IR JSON\n输入: 嗨，在吗\nIR:\n","ir"),("任务: 将意图转换为 Hypercube IR JSON\n输入: 把 12 和 30 相加\nIR:\n","ir"),
    ("请实现函数 add：返回 a 与 b 的和。仅输出 Python 代码，不要解释。\n函数签名: def add(a, b):\n","code")]
for q, kind in qs:
    t0=time.time()
    p=subprocess.run([cli,"-mem-index",idx,"-query",q,"-topk","5","-json"],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    wall=(time.time()-t0)*1000
    try: j=json.loads(p.stdout.decode().strip().splitlines()[-1])
    except Exception: j={"ok":False,"error":p.stderr.decode()[-200:]}
    hits=j.get("hits") or []
    rows.append({"query":q,"kind":kind,"ok":j.get("ok"),"mode":j.get("mode"),"latency_ms":j.get("latency_ms"),"wall_ms":round(wall,2),"n_hits":len(hits),
                 "top5":[{"doc_id":h.get("doc_id"),"path":h.get("path"),"score":h.get("score"),"snippet":(h.get("snippet") or "")[:120]} for h in hits[:5]]})
import csv
with open(os.path.join(out,"rag_search_queries.csv"),"w",encoding="utf-8",newline="") as f:
    w=csv.DictWriter(f,fieldnames=["query","kind","ok","mode","latency_ms","wall_ms","n_hits","top5"]); w.writeheader()
    for r in rows: w.writerow({**r,"top5":json.dumps(r["top5"],ensure_ascii=False)})
lat=[r["latency_ms"] for r in rows if isinstance(r.get("latency_ms"),(int,float))]
wall=[r["wall_ms"] for r in rows if isinstance(r.get("wall_ms"),(int,float))]
def st(v):
    s=sorted(v); n=len(s)
    return {"n":n,"p50":s[n//2] if n else None,"p95":s[min(n-1,int(0.95*n+0.999)-1)] if n else None,"mean":round(sum(s)/n,3) if n else None}
json.dump({"ok":all(r["ok"] for r in rows),"index":idx,"index_sha256":__import__("hashlib").sha256(open(idx,"rb").read()).hexdigest(),"n_queries":len(rows),
           "latency_ms_search_only":st(lat),"wall_ms_cli_cold":st(wall),"rows":rows},open(os.path.join(out,"rag_search_summary.json"),"w",encoding="utf-8"),indent=2,ensure_ascii=False)
print("[driver] rag search evidence:", len(rows), "queries; search p50", st(lat)["p50"], "ms; wall p50", st(wall)["p50"], "ms")
PY
# ---------- bench (host, hotfix_hc, t1 pinned & auto)
$PY - "$CLI" "$MODEL_HC" "$OUT" <<'PYB'
import json, subprocess, sys, os
cli, model, out = sys.argv[1], sys.argv[2], sys.argv[3]
for label, th in (("t1", "1"), ("auto", "0")):
    p = subprocess.run([cli, "-llm-model", model, "-bench", "-reps", "5", "-warmup", "1", "-bench-tokens", "32", "-threads", th, "-json"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    open(os.path.join(out, "bench_hotfix_hc_%s.json" % label), "w").write(p.stdout.decode("utf-8", "replace"))
    try:
        j = json.loads(p.stdout.decode())
        print("[driver] bench", label, "ok", j.get("ok"), "prefill_p50", (j.get("ms_prefill") or {}).get("median"), "per_tok_p50", (j.get("ms_per_token") or {}).get("median"), "rss", j.get("peak_rss_kb"))
    except Exception as e:
        print("[driver] bench", label, "parse fail", e)
PYB
echo "[driver] ALL DONE $(date -u +%H:%M:%S)"
