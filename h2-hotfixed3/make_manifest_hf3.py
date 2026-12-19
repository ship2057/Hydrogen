#!/usr/bin/env python3
import hashlib, json, os, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20), b''): h.update(b)
    return h.hexdigest()
def add(rel):
    p=ROOT/rel
    if not p.exists(): return None
    if p.is_dir():
        out=[]
        for f in sorted(p.rglob('*')):
            if f.is_file() and '__pycache__' not in f.parts:
                out.append({'path':str(f.relative_to(ROOT)),'bytes':f.stat().st_size,'sha256':sha(f)})
        return out
    return [{'path':rel,'bytes':p.stat().st_size,'sha256':sha(p)}]
sections={
 'docs':['README.md','DESIGN_HOTFIX3.md','LICENSE','env/REPORT.md'],
 'data':['data/README.md','data/stats.json','data/verify_report.json','data/containment_report.json','data/teacher/train.jsonl','data/teacher/val.jsonl','data/teacher/test.jsonl','data/teacher/all.jsonl','data/lead_identity/train_identity.jsonl','data/code_fd_train.jsonl','data/code_train_synth.jsonl','data/eval','data/code_eval','data/teacher_baseline_hotfixed2'],
 'memory':['memory/index','memory/bin/h2mem-linux-amd64','memory/corpus/hotfixed3/train_docs.jsonl','memory/corpus/hotfixed3/doc_source_map.csv','memory/corpus/hotfixed3/guard_report.json','memory/README.md','results/memory/README.md','results/memory/retrieval_accuracy.csv','results/memory/ablations_rag.csv','results/memory/compression_retrieval.csv','results/memory/memory_eval_retrieval_coverage.csv','results/memory/leakage_audit.json','results/memory/guard_report.json'],
 'models':['models/tinyllm_hotfix3_base.h2m','models/tinyllm_hotfix3_hc.h2m','models/tinyllm_hotfix3_hc_rand.h2m','models/tinyllm_hotfix3_nomem.h2m','models/tinyllm_hotfix3_balanced.h2m','models/tinyllm_hotfix_hc_rand.h2m','models/tinyllm_hotfix2_hc_rand.h2m'],
 'eval':['results/eval/README.md','results/eval/main.csv','results/eval/balanced_scorecard.json','results/eval/balanced_scorecard.csv','results/eval/code_by_set.csv','results/eval/identity_rows.csv','results/eval/ir.csv','results/eval/memory.csv','results/eval/audit_no_hardcode.json','results/eval/frozen_manifest.json','results/eval/check_final.log','results/eval/fallback_router.json','results/eval/README.md'],
 'trials':['results/trials/trials.csv','results/trials/README.md','results/trials/best_config.json','results/trials/summary.json','results/trials/data_version.json','trial_runner/README.md','trial_runner/worker_train_trial_r3.py','trial_runner/r3_bucket_proxy.py'],
 'llm':['llm_train/README_v5.md','llm_train/RAG_SPEC_v5.md','llm_train/postprocess.py','results/llm/h3_models_sha256.txt','results/llm/h3_checkpoints_sha256.txt','results/llm/h3_index_sha256.txt','results/llm/h3_data_stats.json','results/llm/h3_llm_manifest.json','results/llm/balanced_scorecard.json','results/llm/exec/exec_summary.csv'],
 'runtime':['results/runtime/README.md','results/runtime/runtime_summary.csv','results/runtime/parity_summary.csv','results/arm64/README.md','results/arm64/runtime_summary.csv','results/arm64/orange_pi_evidence.json','results/arm64/npu_check.txt','infer/bin','android/dist/hydrogen-h2-hotfix3-debug.apk','android/README.md'],
 'verify':['verify/REPORT.md','verify/out/final_hashes_hotfixed3.txt'],
}
out={'schema':'hydrogen_h2_hotfixed3_manifest_v1','generated_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'root':'/ship-ai/Hydrogen/h2-hotfixed3','note':'H2-hotfixed3 deliverables; excludes h2_base, runs/worker_out/preds/snapshots/ref/work/scratch.','sections':{}}
for sec,rels in sections.items():
    files=[]
    for rel in rels:
        x=add(rel)
        if x: files.extend(x)
        else: print('MISSING',rel)
    out['sections'][sec]=sorted({f['path']:f for f in files}.values(), key=lambda x:x['path'])
with open(ROOT/'MANIFEST.json','w',encoding='utf-8') as f: json.dump(out,f,ensure_ascii=False,indent=1)
print('wrote MANIFEST.json files',sum(len(v) for v in out['sections'].values()),'bytes',os.path.getsize(ROOT/'MANIFEST.json'))
