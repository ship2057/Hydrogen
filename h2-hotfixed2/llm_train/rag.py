# SPDX-License-Identifier: AGPL-3.0-or-later
"""H2-hotfix RAG utilities: train-only h2mem BM25 index, batch retrieval, and
Go-runtime-exact context/prompt formatting.

Matches h2cli (h2_base/runtime/cmd/h2cli/main.go buildAugmentedPrompt + mem.Result.Context):
  template = "Context:\n{context}\n\nQuestion: {prompt}\nAnswer:"
  per hit  = "[i] <path> — <snippet>"  (if Symbol: "<Symbol>: <snippet>"; path prefix if Path)
  used/truncation quirk: used += len(txt_bytes); if used+len(txt_bytes) > C: rem=C-used
  runes; txt=first rem runes; break if rem<=0. "[i] " prefix not counted.
"""
import json
import os
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
_H2MEM_CANDS = [os.path.join(HERE, "..", "memory", "bin", "h2mem-linux-amd64"),
                os.path.join(HERE, "bin", "h2mem-linux-amd64")]
DEFAULT_H2MEM = next((p for p in _H2MEM_CANDS if os.path.exists(p)), _H2MEM_CANDS[-1])
DEFAULT_TEMPLATE = "Context:\n{context}\n\nQuestion: {prompt}\nAnswer:"
DEFAULT_K = 3
DEFAULT_CHARS = 600


def build_doc(row, path_prefix="teacher/train"):
    """One index doc per training row. doc text = response (newlines flattened) + prompt,
    on ONE line so h2mem snippetFor returns the answer/response first (<=180 runes)."""
    resp = (row.get("response") or "").replace("\r", "").strip()
    resp_flat = " ⏎ ".join(ln.strip() for ln in resp.split("\n") if ln.strip())
    prompt_flat = " ".join((row.get("prompt") or "").replace("\n", " ").split())
    text = resp_flat + " ‖ " + prompt_flat
    rid = row.get("id") or ""
    task = row.get("task") or "misc"
    kind = (row.get("meta") or {}).get("kind") or ""
    path = "%s/%s/%s" % (path_prefix, task, rid)
    doc = {"doc_id": rid, "path": path, "text": text, "kind": task, "lang": (row.get("meta") or {}).get("lang", "")}
    if kind:
        doc["meta_kind"] = kind
    return doc


def build_index(corpus_jsonl, index_path, h2mem=DEFAULT_H2MEM, compressed=False):
    os.makedirs(os.path.dirname(os.path.abspath(index_path)), exist_ok=True)
    cmd = [h2mem, "-build", corpus_jsonl, "-index", index_path, "-json"]
    if compressed:
        cmd.append("-compressed")
    p = subprocess.run(cmd, capture_output=True, text=True)
    try:
        out = json.loads(p.stdout.strip().split("\n")[-1])
    except Exception:
        raise RuntimeError("h2mem build failed: %s %s" % (p.stdout[:300], p.stderr[:300]))
    if not out.get("ok"):
        raise RuntimeError("h2mem build failed: %s" % out)
    return out


def query_batch(index_path, queries, topk=9, mode="auto", h2mem=DEFAULT_H2MEM):
    """queries: list of (qid, query_text). Returns {qid: [hits]} preserving h2mem order."""
    if not queries:
        return {}
    with tempfile.TemporaryDirectory() as td:
        qp = os.path.join(td, "q.jsonl")
        op = os.path.join(td, "out.jsonl")
        with open(qp, "w", encoding="utf-8") as f:
            for qid, q in queries:
                f.write(json.dumps({"qid": qid, "query": q}, ensure_ascii=False) + "\n")
        cmd = [h2mem, "-index", index_path, "-queries", qp, "-out", op, "-topk", str(topk), "-mode", mode, "-json"]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0 or not os.path.exists(op):
            raise RuntimeError("h2mem query failed: %s %s" % (p.stdout[:300], p.stderr[:300]))
        out = {}
        with open(op, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                out[str(r.get("qid"))] = r.get("hits") or []
        return out


def format_context(hits, max_hits, max_chars):
    """Exact port of mem.Result.Context(maxHits, maxChars) from h2_base/runtime/internal/mem/mem.go."""
    if not hits:
        return ""
    if max_hits <= 0 or max_hits > len(hits):
        max_hits = len(hits)
    parts = []
    used = 0
    for i in range(max_hits):
        h = hits[i]
        txt = h.get("snippet") or ""
        sym = h.get("symbol") or ""
        if sym:
            txt = sym + ": " + txt
        path = h.get("path") or ""
        if path:
            txt = path + " — " + txt
        if max_chars > 0 and used + len(txt.encode("utf-8")) > max_chars:
            rem = max_chars - used
            if rem <= 0:
                break
            rr = list(txt)
            if len(rr) > rem:
                txt = "".join(rr[:rem])
        parts.append("[%d] %s\n" % (i + 1, txt))
        used += len(txt.encode("utf-8"))
        if max_chars > 0 and used >= max_chars:
            break
    return "".join(parts).rstrip("\n")


def build_aug_prompt(question, hits, k=DEFAULT_K, chars=DEFAULT_CHARS, template=DEFAULT_TEMPLATE):
    """Returns augmented prompt; plain question when k<=0 or no hits (matches h2cli)."""
    if k <= 0 or not hits:
        return question
    ctx = format_context(hits, k, chars)
    if not ctx:
        return question
    out = template.replace("{context}", ctx)
    out = out.replace("{prompt}", question)
    return out


def randomize_hits(rows, seed=20261219):
    """random_retrieval ablation: each row gets another row's hits (deterministic, same task
    group when possible). Input rows must have 'hits'; returns new list of hits per row."""
    import random
    rng = random.Random(seed)
    by_task = {}
    for i, r in enumerate(rows):
        by_task.setdefault(r.get("task", ""), []).append(i)
    out = [None] * len(rows)
    for task, idxs in by_task.items():
        if len(idxs) <= 1:
            for i in idxs:
                out[i] = rows[i].get("hits") or []
            continue
        perm = idxs[:]
        rng.shuffle(perm)
        # ensure no row gets its own hits when possible
        for a, b in zip(idxs, perm):
            if a == b:
                b = perm[(perm.index(b) + 1) % len(perm)]
            out[a] = rows[b].get("hits") or []
    return out


def prompt_for_row(row, retrieval_k=DEFAULT_K, retrieval_chars=DEFAULT_CHARS, hits_override=None):
    hits = hits_override if hits_override is not None else (row.get("hits") or [])
    return build_aug_prompt(row.get("prompt", ""), hits, retrieval_k, retrieval_chars)
