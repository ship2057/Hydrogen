#!/usr/bin/env python3
# H2-hotfixed2 MANIFEST.json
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
 'docs':['README.md','DESIGN_HOTFIX2.md','LICENSE','env/REPORT.md'],
 'data':['data/README.md','data/stats.json','data/verify_report.json','data/containment_report.json','data/teacher/train.jsonl','data/teacher/val.jsonl','data/teacher/test.jsonl','data/teacher/all.jsonl','data/lead_identity/train_identity.jsonl','data/code_fd_train.jsonl','data/code_train_synth.jsonl','data/eval','data/code_eval','data/teacher_baseline','compliance'],
 'memory':['memory/index','memory/bin/h2mem-linux-amd64','memory/corpus/hotfixed2/train_docs.jsonl','memory/corpus/hotfixed2/doc_source_map.csv','memory/corpus/hotfixed2/guard_report.json','memory/README.md','results/memory/README.md','results/memory/retrieval_accuracy.csv','results/memory/ablations_rag.csv','results/memory/compression_retrieval.csv','results/memory/memory_eval_retrieval_coverage.csv','results/memory/leakage_audit.json','results/memory/guard_report.json'],
 'models':['models/tinyllm_hotfix2_base.h2m','models/tinyllm_hotfix2_hc.h2m','models/tinyllm_hotfix2_hc_rand.h2m','models/tinyllm_hotfix2_nomem.h2m','models/tinyllm_hotfix_base.h2m','models/tinyllm_hotfix_hc.h2m','models/tinyllm_hotfix_hc_rand.h2m','models/tinyllm_hotfix_nomem.h2m'],
 'trials':['trial_runner/README.md','trial_runner/main.go','trial_runner/go.mod','trial_runner/image_trial.py','results/trials/trials.csv','results/trials/README.md','results/trials/best_config.json','results/trials/best_llm_config.json','results/trials/best_image_config.json','results/trials/trials_report.md','results/trials/leaderboard_llm.csv','results/trials/leaderboard_image.csv','results/trials/summary.json','results/trials/data_version.json'],
 'llm':['llm_train/README_v4.md','llm_train/RAG_SPEC_v4.md','llm_train/README.md','llm_train/configs_v4_base.json','llm_train/configs_v4_hc.json','llm_train/configs_v4_hc_rand.json','llm_train/configs_v4_nomem.json','results/llm/v4_results_table.csv','results/llm/v4_results_table.md','results/llm/v4_models_sha256.txt','results/llm/v4_checkpoints_sha256.txt','results/llm/v4_index_sha256.txt','results/llm/v4_data_stats.json','results/llm/eval/summary.csv','results/llm/eval/v4_base_quick_id_metrics.json','results/llm/eval/v4_hc_quick_id_metrics.json','results/llm/eval/v4_hc_rand_quick_id_metrics.json'],
 'p0':['results/eval/p0_strict_maxnew.csv','results/eval/p0_strict_maxnew.json','results/eval/p0_strict_sweep.csv','results/eval/p0_strict_sweep.json','results/runtime/p1_summary.json','results/runtime/p1_identity_strict.csv','results/runtime/p1_hcrand_m96_identity_rag_on_summary.json','results/runtime/p1_base_m96_identity_rag_on_summary.json'],
 'eval':['results/eval/README.md','results/eval/main.csv','results/eval/identity.csv','results/eval/identity_by_set.csv','results/eval/ir.csv','results/eval/ir_fields.csv','results/eval/code.csv','results/eval/code_by_kind.csv','results/eval/code_by_set.csv','results/eval/memory.csv','results/eval/manifest.json','results/eval/audit_no_hardcode.json','results/eval/check_final.log'],
 'runtime':['results/runtime/README.md','results/runtime/runtime_summary.csv','results/runtime/parity_summary.csv','results/runtime/parity_summary.json','results/runtime/emulator_summary.json','results/runtime/offline_evidence.txt','results/arm64/README.md','results/arm64/runtime_summary.csv','results/arm64/orange_pi_evidence.json','results/arm64/npu_check.txt','infer/bin','android/dist/hydrogen-h2-hotfix2-debug.apk','android/README.md'],
 'verify':['verify/REPORT.md','verify/out/final_hashes_hotfixed2.txt'],
}
out={'schema':'hydrogen_h2_hotfixed2_manifest_v1','generated_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'root':'/ship-ai/Hydrogen/h2-hotfixed2','note':'H2-hotfixed2 deliverable hash index; excludes h2_base, data_raw/runs/worker_out/preds/snapshots/ref/work and scratch.','sections':{}}
for sec,rels in sections.items():
    files=[]
    for rel in rels:
        x=add(rel)
        if x: files.extend(x)
        else: print('MISSING',rel)
    out['sections'][sec]=sorted({f['path']:f for f in files}.values(), key=lambda x:x['path'])
with open(ROOT/'MANIFEST.json','w',encoding='utf-8') as f: json.dump(out,f,ensure_ascii=False,indent=1)
print('wrote MANIFEST.json files',sum(len(v) for v in out['sections'].values()),'bytes',os.path.getsize(ROOT/'MANIFEST.json'))
