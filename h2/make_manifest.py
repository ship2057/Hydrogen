#!/usr/bin/env python3
import hashlib, json, os, subprocess, datetime
ROOT='/ship-ai/Hydrogen/h2'
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20), b''): h.update(b)
    return h.hexdigest()
def info(rel):
    p=os.path.join(ROOT,rel)
    if not os.path.exists(p): return {'path':rel,'exists':False}
    return {'path':rel,'bytes':os.path.getsize(p),'sha256':sha(p)}
def nlines(rel):
    p=os.path.join(ROOT,rel)
    with open(p,encoding='utf-8') as f: return sum(1 for _ in f)
m={'schema':'hydrogen_h2_manifest_v1','generated_utc':datetime.datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ'),'root':ROOT,'license':'AGPL-3.0-or-later (new code); teacher rows teacher-qwen4-35b-a3b-apache2','protected':'H1 (hydrogen_h1/), tesseract_img/, remote h1_ref/, teacher model, llama.cpp untouched','docs':{k:info(k) for k in ['README.md','DESIGN_H2.md','LICENSE','verify/REPORT.md']}}
m['data']={'counts':{'all_plus_fallback':nlines('data/all_plus_fallback.jsonl'),'all':nlines('data/all.jsonl'),'teacher_train':nlines('data/teacher_train.jsonl'),'teacher_val':nlines('data/teacher_val.jsonl'),'teacher_test':nlines('data/teacher_test.jsonl'),'identity_eval':nlines('data/eval/identity_eval.jsonl'),'ir_eval':nlines('data/eval/ir_eval.jsonl'),'code_eval_tasks':nlines('data/code_eval_tasks.jsonl'),'code_train_synth':nlines('data/code_train_synth.jsonl'),'retrieval_queries':nlines('data/retrieval_queries.jsonl')},'files':{k:info(k) for k in ['data/all_plus_fallback.jsonl','data/all.jsonl','data/teacher_train.jsonl','data/teacher_val.jsonl','data/teacher_test.jsonl','data/eval/identity_eval.jsonl','data/eval/ir_eval.jsonl','data/code_eval_tasks.jsonl','data/code_train_synth.jsonl','data/retrieval_queries.jsonl','data/stats.json','data/README.md','data/IR_SPEC.md','compliance/TEACHER_LICENSE.md','compliance/SOURCES.jsonl','data/corpus_1m/docs.jsonl','data/corpus_1m/manifest.json','data/lead_fallback/lead_fallback.jsonl']}}
m['models']={k:info(k) for k in ['models/tinyllm_base.h2m','models/tinyllm_hc.h2m','models/tinyllm_hc_rand.h2m','models/hypercube/h2_128_full_r2_best.pt','models/hypercube/h2_128_no_mem_r2_best.pt','models/hypercube/h2_128_no_comp_r2_best.pt','h1_ref/h1_128.h1m']}
m['memory']={k:info(k) for k in ['memory/bin/h2mem-linux-amd64','memory/index/h2_index_raw.h2mi','memory/index/h2_index_summary.h2mi','memory/corpus/corpus.jsonl','results/memory/memory_audit_summary.json','results/memory/README.md']}
m['runtime']={k:info(k) for k in ['runtime/bin/h2cli-linux-amd64','runtime/bin/h2cli-android-x86_64','runtime/bin/h2cli-android-arm64','runtime/bin/h1cli-linux-amd64','android/dist/hydrogen-h2-debug.apk','results/runtime/runtime_summary.csv','results/runtime/README.md','android/README.md']}
m['results']={k:info(k) for k in ['results/eval/README.md','results/eval/main.csv','results/eval/image.csv','results/eval/code.csv','results/eval/identity.csv','results/eval/ir.csv','results/llm/results_table.csv','results/hypercube/tables/metrics_summary.csv','results/hypercube/tables/ablation_vs_full.csv','results/hypercube/tables/routing_summary.csv','results/hypercube/README.md','results/llm/README.md']}
m['verification']={'verdict':'PASS-with-qualifiers; no blocking FAIL; 11 gates; UNRUN in verify/REPORT.md','report':info('verify/REPORT.md'),'hashes':info('verify/out/final_hashes.txt')}
m['unrun']=['350 t/s / MTP / >2048 ctx','real Android device / arm64 runtime / API26-33 / release','NPU/GPU / mobile energy','human blind eval','H2 image FID','256 hypercube / tiny SR','on-device 1M memory','non-greedy sampling bit parity','teacher QA memory','multi-seed']
open(os.path.join(ROOT,'MANIFEST.json'),'w').write(json.dumps(m,ensure_ascii=False,indent=1))
print('wrote MANIFEST.json', os.path.getsize(os.path.join(ROOT,'MANIFEST.json')))
