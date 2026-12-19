#!/usr/bin/env python3
# Build h2-hotfixed MANIFEST.json (docs/data/models/trials/memory/eval/runtime/verify).
import hashlib, json, os, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20), b''): h.update(b)
    return h.hexdigest()
def add(rel, base=''):
    p=ROOT/rel
    if not p.exists(): return None
    if p.is_dir():
        out=[]
        for f in sorted(p.rglob('*')):
            if f.is_file() and '__pycache__' not in f.parts:
                r=str(f.relative_to(ROOT)); out.append({'path':r,'bytes':f.stat().st_size,'sha256':sha(f)})
        return out
    return [{'path':rel,'bytes':p.stat().st_size,'sha256':sha(p)}]
sections={
 'docs':['README.md','DESIGN_HOTFIX.md','LICENSE','env/REPORT.md'],
 'data':['data/README.md','data/stats.json','data/teacher/train.jsonl','data/teacher/val.jsonl','data/teacher/test.jsonl','data/teacher/all.jsonl','data/eval','data/code_eval','data/code_train_synth.jsonl','data/lead_identity/train_identity.jsonl','compliance'],
 'models':['models/tinyllm_hotfix_base.h2m','models/tinyllm_hotfix_hc.h2m','models/tinyllm_hotfix_hc_rand.h2m','models/tinyllm_hotfix_nomem.h2m'],
 'memory':['memory/README.md','memory/index','memory/corpus/snapshot_final','memory/bin/h2mem-linux-amd64','results/memory/README.md','results/memory/retrieval_accuracy.csv','results/memory/ablations_rag.csv','results/memory/compression_retrieval.csv','results/memory/leakage_audit.json','results/memory/guard_report.json'],
 'trial_runner':['trial_runner/README.md','trial_runner/main.go','trial_runner/go.mod','trial_runner/bin/trial_runner','trial_runner/image_trial.py','results/trials/trials.csv','results/trials/best_config.json','results/trials/best_llm_config.json','results/trials/best_image_config.json','results/trials/summary.json','results/trials/attempts_oom'],
 'llm':['llm_train/README.md','llm_train/RAG_SPEC.md','results/llm/final_models_sha256.txt','results/llm/final_data_sha256.txt','results/llm/final_checkpoints_sha256.txt','results/llm/eval/summary.csv','results/llm/results_table.csv','results/llm/results_table.md','results/llm/final_models_sha256.txt','results/llm/final_data_stats.json','results/llm/eval/summary.csv'],
 'eval':['results/eval/README.md','results/eval/main.csv','results/eval/identity.csv','results/eval/identity_rows.csv','results/eval/ir.csv','results/eval/ir_rows.csv','results/eval/code.csv','results/eval/code_rows.csv','results/eval/code_by_kind.csv','results/eval/memory.csv','results/eval/memory_rows.csv','results/eval/identity_by_set.csv','results/eval/code_by_set.csv','results/eval/ir_fields.csv','results/eval/retrieval_manifest.json','results/eval/manifest.json','results/eval/audit_no_hardcode.json'],
 'runtime':['results/runtime/README.md','results/runtime/runtime_summary.csv','results/runtime/eval_summary.json','results/runtime/emulator_summary.json','results/runtime/offline_evidence.txt','infer/bin','android/dist/hydrogen-h2-hotfixed-debug.apk','android/README.md','results/arm64/runtime_summary.csv','results/arm64/README.md','results/arm64/orange_pi_evidence.json','results/arm64/device_info.json','results/arm64/latency_rss.csv'],
 'verify':['verify/REPORT.md','verify/out/final_hashes.txt'],
}
out={'schema':'hydrogen_h2_hotfixed_manifest_v1','generated_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'root':'/ship-ai/Hydrogen/h2-hotfixed','note':'H2-hotfixed deliverable hash index; excludes qwen/base, training runs/preds, verify snapshots/ref/work, scratch.','sections':{}}
for sec,rels in sections.items():
    files=[]
    for rel in rels:
        x=add(rel)
        if x: files.extend(x)
        else: print('MISSING',rel)
    out['sections'][sec]=sorted({f['path']:f for f in files}.values(), key=lambda x:x['path'])
with open(ROOT/'MANIFEST.json','w',encoding='utf-8') as f: json.dump(out,f,ensure_ascii=False,indent=1)
n=sum(len(v) for v in out['sections'].values()); print('wrote MANIFEST.json files',n,'bytes',os.path.getsize(ROOT/'MANIFEST.json'))
