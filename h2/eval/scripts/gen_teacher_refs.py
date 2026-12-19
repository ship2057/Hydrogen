#!/usr/bin/env python3
"""Generate teacher_qwen4 reference outputs for code eval prompts (read-only teacher API, <=150 calls)."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C

TASKS = {'code': ('data/code_eval_tasks.jsonl', 384, 'You are a helpful assistant. Respond with only Python code (no explanation, no markdown unless needed).'),
         'identity': ('data/eval/identity_eval.jsonl', 160, 'You are a helpful assistant. Answer concisely.'),
         'ir': ('data/eval/ir_eval.jsonl', 320, 'You are a helpful assistant. Respond with a single valid JSON object and nothing else.')}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', choices=list(TASKS), required=True)
    ap.add_argument('--limit', type=int, default=150)
    ap.add_argument('--only-missing', action='store_true')
    args = ap.parse_args()
    rel, max_tokens, system = TASKS[args.task]
    p = C.H2_ROOT / rel
    rows = C.read_jsonl(p)
    C.ensure_dirs()
    pf = (lambda r: C.prompt_of(r))
    cached = C.teacher_refs(args.task, rows, pf, max_tokens=max_tokens, system=system, force=False, limit=args.limit)
    have = sum(1 for r in rows if (cached.get(str(r.get('id'))) or {}).get('response', '').strip())
    print(f'[teacher] {args.task}: {have}/{len(rows)} refs available; file={C.TEACHER_REF_DIR / (args.task + ".jsonl")}')
    return 0

if __name__ == '__main__':
    sys.exit(main())