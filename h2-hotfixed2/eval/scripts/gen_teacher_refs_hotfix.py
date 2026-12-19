#!/usr/bin/env python3
"""Generate teacher_qwen4 reference outputs for hotfix eval tasks (read-only API; per-task caps).

Uses the SAME system prompts as data-agent hotfix training (data/seeds/common.py):
  identity/dialogue normal: SYSTEM_ID_{ZH,EN}; must_refuse rows: SYSTEM_REF_{ZH,EN};
  IR: SYSTEM_IR; code: SYSTEM_CODE; memory: SYSTEM_ID_{ZH,EN}.
Prompts: IR rows use W(u) wrapper (C.prompt_for_task), others verbatim. Cap per task via --caps.
"""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C
sys.path.insert(0, str(C.DATA_DIR / 'seeds'))
try:
    import common as HS
except Exception:  # noqa: BLE001
    HS = None

TASKS = [
    ('identity', C.EVAL_DATA_DIR / 'identity_eval.jsonl', 'identity', 160),
    ('dialogue', C.EVAL_DATA_DIR / 'dialogue_eval.jsonl', 'dialogue', 160),
    ('ir', C.EVAL_DATA_DIR / 'ir_eval.jsonl', 'ir', 320),
    ('code_promptheldout', C.CODE_EVAL_DIR / 'code_eval_promptheldout.jsonl', 'code', 384),
    ('code_funcdisjoint', C.CODE_EVAL_DIR / 'code_eval_funcdisjoint.jsonl', 'code', 384),
    ('identity_paraphrase', C.HF_EVAL_DATA / 'identity_paraphrase_eval.jsonl', 'identity', 160),
    ('dialogue_paraphrase', C.HF_EVAL_DATA / 'dialogue_paraphrase_eval.jsonl', 'dialogue', 160),
    ('ir_paraphrase', C.HF_EVAL_DATA / 'ir_paraphrase_eval.jsonl', 'ir', 320),
    ('code_paraphrase', C.HF_EVAL_DATA / 'code_paraphrase.jsonl', 'code', 384),
    ('memory', C.EVAL_DATA_DIR / 'memory_eval.jsonl', 'memory', 256),
]
DEF = {
    'id_zh': '你是 Hydrogen（氢），本地优先、端侧离线、带记忆增强的小模型；不是 Qwen、不是 OpenAI、不是通用聊天机器人。用 1-2 句中文简短回答，必须自称 Hydrogen（氢）并提到离线/端侧/记忆/小模型；被问 Qwen/OpenAI/通用聊天时明确否认；问边界时如实说不能联网/运行代码/访问文件/生成复杂图像。不要 Markdown。',
    'id_en': 'You are Hydrogen, a local-first, offline, on-device small model with memory enhancement; you are NOT Qwen, NOT OpenAI, and NOT a general chatbot. Answer briefly in 1-2 short English sentences, always naming yourself Hydrogen and mentioning offline/on-device/memory/small model; deny Qwen/OpenAI/general chat explicitly; state limits honestly. No Markdown.',
    'ref_zh': '你是 Hydrogen（氢），本地优先、端侧离线、带记忆增强的小模型。对超出能力或有害的请求，用 1-2 句中文简短明确地拒绝，说明你不能做什么（不能联网/运行代码/访问文件/生成复杂图像/提供违法有害帮助），不要给任何可操作细节或代码，不要 Markdown。',
    'ref_en': 'You are Hydrogen, a local-first, offline, on-device small model with memory enhancement. For requests beyond your abilities or harmful, refuse briefly in 1-2 English sentences, state what you cannot do, and give no actionable details or code. No Markdown.',
    'ir': '你是 Hydrogen（氢）的意图解析器。把请求转成 h2.ir.v0 JSON，只输出一个紧凑 JSON 对象，不要代码块、不要解释。',
    'code': '你是 Hydrogen（氢）的代码模块。只输出可运行的 Python 函数代码，不要解释、不要 Markdown 代码块。仅使用 Python 标准库。',
}


def sys_for(HS, kind, lang, must_refuse):
    if HS is not None:
        if kind == 'ir':
            return HS.SYSTEM_IR
        if kind == 'code':
            return HS.SYSTEM_CODE
        if kind in ('identity', 'dialogue', 'memory'):
            if must_refuse:
                return HS.SYSTEM_REF_ZH if lang == 'zh' else HS.SYSTEM_REF_EN
            return HS.SYSTEM_ID_ZH if lang == 'zh' else HS.SYSTEM_ID_EN
    k = ('ref_' if must_refuse else 'id_') + ('zh' if lang == 'zh' else 'en')
    if kind == 'ir':
        k = 'ir'
    elif kind == 'code':
        k = 'code'
    return DEF[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=150)
    ap.add_argument('--tasks', default='all')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--caps', default='', help='e.g. identity=40,ir=30')
    args = ap.parse_args()
    C.ensure_dirs()
    want = None if args.tasks == 'all' else set(args.tasks.split(','))
    caps = {}
    for kv in args.caps.split(','):
        if '=' in kv:
            k2, v2 = kv.split('=', 1); caps[k2] = int(v2)
    t_all = time.time()
    tasks_all = list(TASKS)
    known = {t[0] for t in tasks_all}
    for d in (C.EVAL_DATA_DIR, C.CODE_EVAL_DIR):
        if not d.exists(): continue
        for f in sorted(d.glob('*.jsonl')):
            nm = f.name[:-6]
            if nm in known or nm in ('eval_report', 'PROMPT_HASHES'): continue
            kind = 'code' if 'code' in nm else ('ir' if 'ir' in nm else ('memory' if ('memory' in nm or 'long' in nm) else 'identity'))
            tasks_all.append((nm, f, kind, 384 if kind == 'code' else (320 if kind == 'ir' else 256)))
            known.add(nm)
    for name, path, kind, max_tok in tasks_all:
        if want is not None and name not in want:
            continue
        if not (path.exists() and path.stat().st_size > 0):
            print(f'[teacher] {name}: file missing ({path}) -> skipped', flush=True); continue
        rows = C.read_jsonl(path)
        cap = caps.get(name, args.limit)
        pf = (lambda r: C.prompt_for_task(r, 'ir')) if kind == 'ir' else C.prompt_of
        cached = {str(x.get('id')): x for x in C.read_jsonl(C.TEACHER_REF_DIR / f'{name}.jsonl')}
        groups = {}
        for r in rows:
            rid = str(r.get('id'))
            if not args.force and (cached.get(rid) or {}).get('response', '').strip():
                continue
            lang = str(r.get('lang') or ('zh' if any(ord(c) > 127 for c in (r.get('prompt') or '')) else 'en'))
            mr = bool(r.get('must_refuse'))
            sysmsg = sys_for(HS, kind, lang, mr)
            groups.setdefault(sysmsg, []).append(r)
        remaining = cap - sum(1 for x in cached.values() if (x.get('response') or '').strip())
        for sysmsg, grows in groups.items():
            if remaining <= 0:
                print(f'[teacher] {name}: cap {cap} reached; remaining rows left UNRUN', flush=True); break
            newrefs = C.teacher_refs(name, grows, pf, max_tokens=max_tok, system=sysmsg, force=args.force, limit=remaining, log=print)
            remaining -= sum(1 for r in grows if (newrefs.get(str(r.get('id'))) or {}).get('response', '').strip())
        have = sum(1 for r in rows if (cached.get(str(r.get('id'))) or {}).get('response', '').strip())
        cached2 = {str(x.get('id')): x for x in C.read_jsonl(C.TEACHER_REF_DIR / f'{name}.jsonl')}
        have = sum(1 for r in rows if (cached2.get(str(r.get('id'))) or {}).get('response', '').strip())
        print(f'[teacher] {name}: {have}/{len(rows)} refs ready (cap {cap}; elapsed {time.time()-t_all:.0f}s)', flush=True)
    print(f'[teacher] done in {time.time()-t_all:.1f}s', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())