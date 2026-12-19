import json, re, sys
from pathlib import Path
sys.path.insert(0, '/ship-ai/Hydrogen/h2-hotfixed/eval/scripts')
import eval_common as C
ev = {}
for k, p in [('identity', C.EVAL_DATA_DIR/'identity_eval.jsonl'), ('dialogue', C.EVAL_DATA_DIR/'dialogue_eval.jsonl'), ('ir', C.EVAL_DATA_DIR/'ir_eval.jsonl'), ('memory', C.EVAL_DATA_DIR/'memory_eval.jsonl'), ('code_promptheldout', C.CODE_EVAL_DIR/'code_eval_promptheldout.jsonl'), ('code_funcdisjoint', C.CODE_EVAL_DIR/'code_eval_funcdisjoint.jsonl'), ('identity_paraphrase', C.HF_EVAL_DATA/'identity_paraphrase_eval.jsonl'), ('dialogue_paraphrase', C.HF_EVAL_DATA/'dialogue_paraphrase_eval.jsonl'), ('ir_paraphrase', C.HF_EVAL_DATA/'ir_paraphrase_eval.jsonl'), ('code_paraphrase', C.HF_EVAL_DATA/'code_paraphrase.jsonl')]:
    if p.exists(): ev[k] = C.read_jsonl(p)
for idxn in ('h2_hotfix_rag_raw.h2mi', 'h2_hotfix_rag_summary.h2mi', 'h2_hotfix_rag_broken_compress.h2mi'):
    raw = (C.HOTFIX_ROOT/'memory/index'/idxn).read_bytes()
    print('==', idxn)
    for setn, rows in ev.items():
        for r in rows:
            p = (r.get('prompt') or '').strip()
            core = p
            m = re.search(r'输入: (.*?)\nIR:', p, flags=re.S)
            if m: core = m.group(1).strip()
            full_hit = len(p) >= 10 and p.encode('utf-8') in raw
            core_hit = len(core) >= 10 and core.encode('utf-8') in raw
            if full_hit or core_hit:
                print('  ', setn, r.get('id'), 'full_hit=', full_hit, 'core_hit=', core_hit, '| prompt:', p[:70].replace(chr(10),' | '), '| core:', core[:60])