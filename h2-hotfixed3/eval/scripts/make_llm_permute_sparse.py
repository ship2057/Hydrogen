#!/usr/bin/env python3
"""Build LLM RAG permute_memory / sparse ablation indexes from the hotfixed3 corpus (derived, deterministic).

- permute_memory: keep doc_id/path/kind fixed, permute the text entries across docs (seed 20261219),
  then build memory/index/h2_hotfixed3_rag_permute.h2mi (memory-entry<->doc-id bindings broken).
- sparse: keep a deterministic 50% subset of docs (seed 20261219), build h2_hotfixed3_rag_sparse.h2mi.
Runs h2mem -build; verifies eval-prompt/id containment is 0 in derived corpus and index; writes manifest.
"""
import argparse, hashlib, json, random, re, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C

H2MEM = C.HOTFIX_ROOT / 'memory/bin/h2mem-linux-amd64'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()


def eval_patterns():
    sets = []
    for d in (C.EVAL_DATA_DIR, C.CODE_EVAL_DIR, C.HF_EVAL_DATA, C.HF_EVAL_DATA / 'code_eval'):
        if d.exists(): sets += sorted(d.glob('*.jsonl'))
    pats = set()
    for p in sets:
        for r in C.read_jsonl(p):
            pr = (r.get('prompt') or '').strip()
            if len(pr) >= 10: pats.add(pr)
            rid = str(r.get('id', ''))
            if len(rid) >= 6: pats.add(rid)
    return pats


def containment(paths, pats):
    hits = 0
    for p in paths:
        raw = Path(p).read_bytes()
        for q in pats:
            if q.encode('utf-8') in raw:
                hits += 1
    return hits


def build(corpus, idx, log=print):
    cmd = [str(H2MEM), '-build', str(corpus), '-index', str(idx)]
    pr = subprocess.run(cmd, capture_output=True, text=True)
    log((pr.stdout or '').strip()[-260:])
    if pr.returncode != 0 or not idx.exists():
        raise SystemExit(f'h2mem build failed: {pr.stderr[-400:]}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', default=str(C.HOTFIX_ROOT / 'memory/corpus/hotfixed3/train_docs.jsonl'))
    ap.add_argument('--seed', type=int, default=20261219)
    ap.add_argument('--sparse-keep', type=float, default=0.5)
    ap.add_argument('--out-dir', default=str(C.EVAL_OUT / 'llm_rag_ablations'))
    args = ap.parse_args()
    corpus = Path(args.corpus); out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rows = C.read_jsonl(corpus)
    assert rows, f'empty corpus {corpus}'
    pats = eval_patterns()
    rng = random.Random(args.seed)
    texts = [r.get('text', '') for r in rows]
    perm_idx = list(range(len(rows))); rng.shuffle(perm_idx)
    perm_rows = []
    for r, j in zip(rows, perm_idx):
        rr = dict(r); rr['text'] = texts[j]; rr['provenance'] = str(r.get('provenance', '')) + '|permuted_text_from=' + str(rows[j].get('doc_id', ''))
        perm_rows.append(rr)
    order = list(range(len(rows))); rng2 = random.Random(args.seed + 1); rng2.shuffle(order)
    keep_n = max(1, int(len(rows) * args.sparse_keep))
    sparse_rows = [rows[i] for i in sorted(order[:keep_n])]
    p_corpus = out_dir / 'train_docs_permute.jsonl'; s_corpus = out_dir / 'train_docs_sparse.jsonl'
    C.write_jsonl(p_corpus, perm_rows); C.write_jsonl(s_corpus, sparse_rows)
    ch = {'permute_corpus': containment([p_corpus], pats), 'sparse_corpus': containment([s_corpus], pats), 'source_corpus': containment([corpus], pats)}
    idx_perm = C.EVAL_OUT / 'llm_rag_ablations/h2_hotfixed3_rag_permute.h2mi'
    idx_sparse = C.EVAL_OUT / 'llm_rag_ablations/h2_hotfixed3_rag_sparse.h2mi'
    idx_perm.parent.mkdir(parents=True, exist_ok=True)
    build(p_corpus, idx_perm); build(s_corpus, idx_sparse)
    ih = {'permute_index': containment([idx_perm], pats), 'sparse_index': containment([idx_sparse], pats)}
    man = {'schema': 'hydrogen_h2_hotfixed3_llm_rag_ablations_v1', 'generated_at': C.now(), 'source_corpus': {'file': str(corpus), 'n_docs': len(rows), 'sha256': sha(corpus)},
           'seed': args.seed, 'permute_memory': {'semantics': 'keep doc_id/path fixed, text entries permuted across docs (seed) before indexing; memory-entry<->doc-id bindings broken',
                                              'corpus': {'file': str(p_corpus), 'n_docs': len(perm_rows), 'sha256': sha(p_corpus)}, 'index': {'file': str(idx_perm), 'bytes': idx_perm.stat().st_size, 'sha256': sha(idx_perm)}},
           'sparse': {'semantics': 'deterministic 50% doc subset (seed) before indexing; sparse memory availability',
                      'corpus': {'file': str(s_corpus), 'n_docs': len(sparse_rows), 'sha256': sha(s_corpus)}, 'index': {'file': str(idx_sparse), 'bytes': idx_sparse.stat().st_size, 'sha256': sha(idx_sparse)}},
           'containment': {'eval_prompt_or_id_hits': {**ch, **ih}, 'n_patterns': len(pats), 'pass': all(v == 0 for v in list(ch.values()) + list(ih.values()))}}
    for out in (C.EVAL_OUT / 'llm_ablations_manifest.json',):
        out.write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding='utf-8')
    print('[llm_abl]', json.dumps({'n_docs': len(rows), 'permute_sha': man['permute_memory']['index']['sha256'][:16], 'sparse_sha': man['sparse']['index']['sha256'][:16], 'sparse_n': len(sparse_rows), 'containment': man['containment']}, ensure_ascii=False))
    return 0 if man['containment']['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())