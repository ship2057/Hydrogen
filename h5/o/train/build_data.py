#!/usr/bin/env python3
# Build H5-O clean-room training data: H3 identity/dialogue/IR rows as DATA + fresh H5-O chat rows.
# No H3/H4 weights are read. RAG hits for H5-O chat rows come from the read-only H3 train RAG index
# (same index the H3 eval uses, K=3/C=600); half of the chat rows are plain (hits=[]) for free chat.
import hashlib, json, os, subprocess, tempfile, random
H3 = '/ship-ai/Hydrogen/h3'
OH = '/ship-ai/Hydrogen/h5/o'
TRAIN = os.path.join(OH, 'data', 'train.jsonl')
VAL = os.path.join(OH, 'data', 'val.jsonl')
CHAT_TR = os.path.join(OH, 'data', 'chat_train.jsonl')
CHAT_VA = os.path.join(OH, 'data', 'chat_val.jsonl')
H2MEM = H3 + '/memory/bin/h2mem-linux-amd64'
IDX = H3 + '/memory/index/h2_hotfixed3_rag_raw.h2mi'
KEEP = {'identity', 'dialogue', 'ir'}

def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]

def write_jsonl(p, rows):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w', encoding='utf-8') as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def query_hits(prompts):
    out = {}
    if not prompts: return out
    with tempfile.TemporaryDirectory() as td:
        qp = os.path.join(td, 'q.jsonl'); op = os.path.join(td, 'o.jsonl')
        with open(qp, 'w', encoding='utf-8') as f:
            for i, q in enumerate(prompts): f.write(json.dumps({'qid': str(i), 'query': q}, ensure_ascii=False) + '\n')
        p = subprocess.run([H2MEM, '-index', IDX, '-queries', qp, '-out', op, '-topk', '3', '-mode', 'auto', '-json'], capture_output=True, text=True)
        if p.returncode != 0: raise RuntimeError('h2mem query failed: ' + p.stdout[-300:] + p.stderr[-300:])
        for l in open(op, encoding='utf-8'):
            o = json.loads(l); out[o['qid']] = o.get('hits') or []
    return out

def augment_chat(rows, label):
    # deterministic half RAG / half plain by id parity
    need = [r for r in rows if r['id'].endswith(tuple('02468'))]
    q = query_hits([r['prompt'] for r in need])
    qmap = {r['id']: q[str(i)] for i, r in enumerate(need)}
    n_rag = 0
    for r in rows:
        if r['id'] in qmap:
            r['hits'] = qmap[r['id']]; r['meta']['rag_aug'] = 'h3_train_index_k3_c600'; n_rag += 1
        else:
            r['hits'] = []; r['meta']['rag_aug'] = 'plain'
    print(label, 'rows', len(rows), 'rag_aug', n_rag, 'plain', len(rows) - n_rag)
    return rows

def main():
    tr = read_jsonl(os.path.join(H3, 'llm_train/data_raw/train.jsonl'))
    va = read_jsonl(os.path.join(H3, 'llm_train/data_raw/val.jsonl'))
    tr = [r for r in tr if r.get('task') in KEEP]
    va = [r for r in va if r.get('task') in KEEP]
    from collections import Counter
    print('H3 data used as data: train', len(tr), dict(Counter(r['task'] for r in tr)), 'val', len(va), dict(Counter(r['task'] for r in va)))
    ct = augment_chat(read_jsonl(CHAT_TR), 'chat_train')
    cv = augment_chat(read_jsonl(CHAT_VA), 'chat_val')
    all_tr = tr + ct; all_va = va + cv
    write_jsonl(TRAIN, all_tr); write_jsonl(VAL, all_va)
    stats = {'note': 'H5-O clean-room data; H3 identity/dialogue/IR rows used as DATA only; fresh H5-O chat rows from Qwen teachers',
             'train': len(all_tr), 'val': len(all_va),
             'train_by_task': dict(Counter(r['task'] for r in all_tr)), 'val_by_task': dict(Counter(r['task'] for r in all_va)),
             'train_by_origin': dict(Counter(r.get('origin', 'h3_data_raw') for r in all_tr)),
             'chat_train_by_cat': dict(Counter(r['meta']['category'] for r in ct)),
             'chat_train_rag_aug': dict(Counter(r['meta'].get('rag_aug') for r in ct)),
             'train_sha256': sha(TRAIN), 'val_sha256': sha(VAL),
             'chat_train_sha256': sha(CHAT_TR), 'chat_val_sha256': sha(CHAT_VA)}
    json.dump(stats, open(os.path.join(OH, 'data', 'build_stats.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(stats, ensure_ascii=False, indent=1))

if __name__ == '__main__':
    main()
