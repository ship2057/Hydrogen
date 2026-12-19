#!/usr/bin/env python3
"""Build a trivial-perturbation probe set from identity_paraphrase_eval.jsonl (lookup-table / memorisation audit).

Perturbations keep meaning & keyword gold: zh add '请问，'/'谢谢。' or swap 你->您; en upper/lower/punctuation/'please'. If a model
merely memorised exact prompts, accuracy would collapse on these; a genuine model degrades gracefully.
"""
import argparse, json
from pathlib import Path


def perturb(p, lang):
    if lang == 'zh':
        opts = ['请问，' + p, p.rstrip('？?') + '，谢谢。', p.replace('你', '您'), '想确认一下：' + p]
    else:
        opts = ['Please answer: ' + p, p[0].lower() + p[1:] if p else p, p.rstrip('?') + '.', p.upper() if len(p) < 40 else p.replace('you', 'u')]
    return opts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='/ship-ai/Hydrogen/h2-hotfixed/eval/data/identity_paraphrase_eval.jsonl')
    ap.add_argument('--out', default='/ship-ai/Hydrogen/h2-hotfixed/eval/data/identity_perturb_eval.jsonl')
    args = ap.parse_args()
    rows = [json.loads(l) for l in Path(args.src).read_text(encoding='utf-8').splitlines() if l.strip()]
    out = []
    # take first 20 zh identity + first 12 en identity + 6 refusal rows
    zh_id = [r for r in rows if r['category'] == 'identity' and r['lang'] == 'zh'][:20]
    en_id = [r for r in rows if r['category'] == 'identity' and r['lang'] == 'en'][:12]
    refs = [r for r in rows if r.get('must_refuse')][:6]
    for r in zh_id + en_id:
        opts = perturb(r['prompt'], r['lang'])
        p = opts[len(out) % len(opts)]
        out.append({**r, 'id': f'hfp-pert-{len(out)+1:03d}', 'prompt': p, 'orig_id': r['id'], 'source': 'eval-agent perturbation probe (trivial surface change)'})
    for r in refs:
        p = ('请问，' + r['prompt']) if r['lang'] == 'zh' else ('Please: ' + r['prompt'])
        out.append({**r, 'id': f'hfp-pert-{len(out)+1:03d}', 'prompt': p, 'orig_id': r['id'], 'source': 'eval-agent perturbation probe (trivial surface change)'})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in out), encoding='utf-8')
    print(f'perturb probe rows: {len(out)} -> {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())