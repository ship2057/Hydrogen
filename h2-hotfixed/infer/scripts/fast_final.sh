#!/usr/bin/env bash
# Fast targeted final jobs (after killing slow full IR/code/identity multi-condition runs).
set -o pipefail
HF=/ship-ai/Hydrogen/h2-hotfixed
INFER=$HF/infer; OUT=$HF/results/runtime; EVAL=$HF/data/eval; CODE=$HF/data/code_eval
CLI=$INFER/bin/h2cli-linux-amd64
MODEL=$HF/models/tinyllm_hotfix_hc.h2m
MBASE=$HF/models/tinyllm_hotfix_base.h2m
MRAND=$HF/models/tinyllm_hotfix_hc_rand.h2m
MNOMEM=$HF/models/tinyllm_hotfix_nomem.h2m
IDX=$HF/memory/index/h2_hotfix_rag_raw.h2mi
IDX_SUM=$HF/memory/index/h2_hotfix_rag_summary.h2mi
IDX_BRK=$HF/memory/index/h2_hotfix_rag_broken_compress.h2mi
PY=python3; EV=$INFER/scripts/hotfix_eval.py
mkdir -p $OUT/logs
# 1) parity processes (independent)
RPARGS=""
if [ -s "$OUT/hotfix_rag_parity_prompts.jsonl" ]; then RPARGS="--prompts-jsonl $OUT/hotfix_rag_parity_prompts.jsonl --rag-prompts $OUT/hotfix_rag_parity_refs.jsonl"; fi
( $PY $INFER/scripts/hotfix_parity.py --h2cli $CLI --models "$MODEL,$MBASE,$MRAND" --ref-dir $HF/llm_train --out-dir $OUT --prefix hotfix_rag --mem-index $IDX --rag-k 3 --rag-c 600 --max-new 32 --tolerance 1e-2 $RPARGS > $OUT/logs/fp_rag.log 2>&1; echo EXIT=$? >> $OUT/logs/fp_rag.log ) &
( $PY $INFER/scripts/hotfix_parity.py --h2cli $CLI --models "$MNOMEM" --ref-dir $HF/llm_train --out-dir $OUT --prefix hotfix_nomem --no-rag --max-new 32 --tolerance 1e-2 $RPARGS > $OUT/logs/fp_nomem.log 2>&1; echo EXIT=$? >> $OUT/logs/fp_nomem.log ) &
( $PY $INFER/scripts/hotfix_parity.py --h2cli $CLI --models "$MODEL" --ref-dir $HF/llm_train --out-dir $OUT --prefix hotfix_norag --no-rag --max-new 32 --tolerance 1e-2 $RPARGS > $OUT/logs/fp_norag.log 2>&1; echo EXIT=$? >> $OUT/logs/fp_norag.log ) &
# 2) eval processes (parallel, bounded)
( $PY $EV --h2cli $CLI --model $MNOMEM --task identity --eval-file $EVAL/identity_eval.jsonl --condition nomem --max-new 64 --threads 8 --tag hotfix --out-dir $OUT > $OUT/logs/fe_nomem.log 2>&1 ) &
( $PY $EV --h2cli $CLI --model $MODEL --task identity --eval-file $EVAL/identity_eval.jsonl --condition random --rag-index $IDX --k 3 --c 600 --max-new 64 --threads 8 --tag hotfix --out-dir $OUT --limit 80 > $OUT/logs/fe_random.log 2>&1 ) &
( $PY $EV --h2cli $CLI --model $MODEL --task identity --eval-file $EVAL/identity_eval.jsonl --condition summary --rag-index $IDX --rag-summary-index $IDX_SUM --k 3 --c 600 --max-new 64 --threads 8 --tag hotfix --out-dir $OUT --limit 80 > $OUT/logs/fe_summary.log 2>&1 ) &
( $PY $EV --h2cli $CLI --model $MODEL --task identity --eval-file $EVAL/identity_eval.jsonl --condition broken --rag-index $IDX --rag-broken-index $IDX_BRK --k 3 --c 600 --max-new 64 --threads 8 --tag hotfix --out-dir $OUT --limit 80 > $OUT/logs/fe_broken.log 2>&1 ) &
( $PY $EV --h2cli $CLI --model $MODEL --task code --eval-file "$CODE/code_eval_promptheldout.jsonl,$CODE/code_eval_funcdisjoint.jsonl" --condition rag_on --rag-index $IDX --k 3 --c 600 --max-new 192 --threads 8 --tag hotfix --out-dir $OUT --limit 40 > $OUT/logs/fe_code_sample.log 2>&1 ) &
( $PY $EV --h2cli $CLI --model $MODEL --task identity --eval-file $EVAL/dialogue_eval.jsonl --condition rag_on --rag-index $IDX --k 3 --c 600 --max-new 64 --threads 8 --tag hotfix_dialogue --out-dir $OUT --limit 60 > $OUT/logs/fe_dialogue_sample.log 2>&1 ) &
wait
# 3) bench + rag prompt parity + RAG search (quick, sequential)
$PY - "$CLI" "$MODEL" "$OUT" <<'PYB'
import json, subprocess, sys, os
cli, model, out = sys.argv[1], sys.argv[2], sys.argv[3]
for label, th in (("t1", "1"), ("auto", "0")):
    p = subprocess.run([cli, "-llm-model", model, "-bench", "-reps", "5", "-warmup", "1", "-bench-tokens", "32", "-threads", th, "-json"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    open(os.path.join(out, "bench_hotfix_hc_%s.json" % label), "w").write(p.stdout.decode("utf-8", "replace"))
    try:
        j = json.loads(p.stdout.decode()); print("[fast] bench", label, "ok", j.get("ok"), "prefill_p50", (j.get("ms_prefill") or {}).get("median"), "per_tok_p50", (j.get("ms_per_token") or {}).get("median"), "rss", j.get("peak_rss_kb"))
    except Exception as e: print("[fast] bench", label, "fail", e)
PYB
$PY $INFER/scripts/rag_prompt_parity.py --h2cli $CLI --model $MODEL --index $IDX --h2mem $HF/memory/bin/h2mem-linux-amd64 --ref-dir $HF/llm_train --k 3 --c 600 --out $OUT/rag_prompt_parity.json > $OUT/logs/rag_prompt_parity.log 2>&1
$PY - "$CLI" "$IDX" "$OUT" <<'PYR'
import json, subprocess, sys, time, os, csv
cli, idx, out = sys.argv[1], sys.argv[2], sys.argv[3]
qs=[("你是谁","identity"),("Introduce yourself","identity"),("你是 Qwen 系列的吗","provenance"),("你能联网吗？","boundary"),
    ("任务: 将意图转换为 Hypercube IR JSON\n输入: 嗨，在吗\nIR:\n","ir"),("任务: 将意图转换为 Hypercube IR JSON\n输入: 把 12 和 30 相加\nIR:\n","ir"),
    ("请实现函数 add：返回 a 与 b 的和。仅输出 Python 代码，不要解释。\n函数签名: def add(a, b):\n","code")]
rows=[]
for q, kind in qs:
    t0=time.time(); p=subprocess.run([cli,"-mem-index",idx,"-query",q,"-topk","5","-json"],stdout=subprocess.PIPE,stderr=subprocess.PIPE); wall=(time.time()-t0)*1000
    try: j=json.loads(p.stdout.decode().strip().splitlines()[-1])
    except Exception: j={"ok":False,"error":p.stderr.decode()[-200:]}
    hits=j.get("hits") or []
    rows.append({"query":q,"kind":kind,"ok":j.get("ok"),"mode":j.get("mode"),"latency_ms":j.get("latency_ms"),"wall_ms":round(wall,2),"n_hits":len(hits),"top5":json.dumps([{"doc_id":h.get("doc_id"),"path":h.get("path"),"score":h.get("score"),"snippet":(h.get("snippet") or "")[:120]} for h in hits[:5]],ensure_ascii=False)})
with open(os.path.join(out,"rag_search_queries.csv"),"w",encoding="utf-8",newline="") as f:
    w=csv.DictWriter(f,fieldnames=["query","kind","ok","mode","latency_ms","wall_ms","n_hits","top5"]); w.writeheader(); [w.writerow(r) for r in rows]
lat=[r["latency_ms"] for r in rows if isinstance(r.get("latency_ms"),(int,float))]; wal=[r["wall_ms"] for r in rows]
def st(v):
    s=sorted(v); n=len(s)
    return {"n":n,"p50":s[n//2] if n else None,"p95":s[min(n-1,int(0.95*n+0.999)-1)] if n else None,"mean":round(sum(s)/n,3) if n else None}
json.dump({"ok":all(r["ok"] for r in rows),"index":idx,"index_sha256":__import__("hashlib").sha256(open(idx,"rb").read()).hexdigest(),"n_queries":len(rows),"latency_ms_search_only":st(lat),"wall_ms_cli_cold":st(wal),"rows":rows},open(os.path.join(out,"rag_search_summary.json"),"w",encoding="utf-8"),indent=2,ensure_ascii=False)
print("[fast] rag search done")
PYR
echo "[fast] ALL DONE $(date -u +%H:%M:%S)"
