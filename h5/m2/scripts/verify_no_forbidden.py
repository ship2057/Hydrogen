#!/usr/bin/env python3
"""Independent verification: scan the built H5-M v2 corpus for identity/refusal/IR-JSON leaks.

Checks (stdlib only, reads the lazy store):
  1. every chunk in corpus/text_store.dat against h5m_filter.scan_text_forbidden;
  2. metadata fields for forbidden patterns and for H3 identity/ir tasks;
  3. H3 source file row counts (excluded vs kept) for the report.
Writes results/verify_no_forbidden.json; exit code 1 if any leak is found.
"""
import array
import collections
import json
import os
import re
import sys
import time

from h5m_filter import (scan_text_forbidden, h3_row_exclusion, match_forbidden,
                        FORBIDDEN_GROUPS, H3_EXCLUDED_TASKS)

ROOT = os.environ.get("H5M2_ROOT", "/ship-ai/Hydrogen/h5/m2")
HYDROGEN = "/ship-ai/Hydrogen"

# A slightly broader leak probe used only for reporting (not used to filter).
BROAD_LEAK = re.compile(
    r"我是\s*(?:小)?氢|我是\s*Hydrogen|Hydrogen\s+identity|无法联网|不能联网|无法改变环境|不能改变环境"
    r"|以\s*Hydrogen\s*的身份|你是\s*Hydrogen|自称\s*Hydrogen|h2\.ir\.v0|Hypercube\s+IR\s+JSON"
    r"|意图解析器|将意图转换为|\"expected_intent\"\s*:", re.IGNORECASE)
# Informational only: real code that merely uses an "intent" field in a dict.
# Not an identity/refusal/IR-JSON prompt, so it is NOT a leak.
INTENT_FIELD = re.compile(r'"intent"\s*:')


def main():
    t0 = time.time()
    cor = os.path.join(ROOT, "corpus")
    text_offsets = array.array("q")
    text_offsets.fromfile(open(cor + "/text_offsets.i64", "rb"), os.path.getsize(cor + "/text_offsets.i64") // 8)
    meta_offsets = array.array("q")
    meta_offsets.fromfile(open(cor + "/meta_offsets.i64", "rb"), os.path.getsize(cor + "/meta_offsets.i64") // 8)
    src_raw = open(cor + "/doc_source.bin", "rb").read()
    N = len(text_offsets) - 1
    assert len(meta_offsets) - 1 == N and len(src_raw) == N
    sjson = json.load(open(cor + "/sources.json", encoding="utf-8"))
    sources = sjson["sources"]

    hits = collections.Counter()
    hit_by_source = collections.Counter()
    broad_hits = 0
    broad_examples = []
    intent_field_chunks = 0
    meta_hits = 0
    meta_examples = []
    h3_tasks = collections.Counter()
    h3_bad_tasks = 0
    chunks_by_source = collections.Counter()
    chars = 0
    n_scanned = 0
    with open(cor + "/text_store.dat", "rb") as tf, open(cor + "/meta_store.jsonl", "rb") as mf:
        for i in range(N):
            a = text_offsets[i]; e = text_offsets[i + 1]
            tf.seek(a)
            text = tf.read(e - a).decode("utf-8", errors="replace")
            chars += len(text)
            src = sources[src_raw[i]]
            chunks_by_source[src] += 1
            found = scan_text_forbidden(text)
            if found:
                for g, p in found:
                    hits[(src, g, p)] += 1
                hit_by_source[src] += 1
                if len(broad_examples) < 10:
                    broad_examples.append({"chunk_id": i, "source": src, "text_head": text[:160]})
            if BROAD_LEAK.search(text):
                broad_hits += 1
                if len(broad_examples) < 10:
                    broad_examples.append({"chunk_id": i, "source": src, "text_head": text[:160]})
            if INTENT_FIELD.search(text):
                intent_field_chunks += 1
            ma = meta_offsets[i]; me = meta_offsets[i + 1]
            mf.seek(ma)
            mline = mf.read(me - ma).decode("utf-8", errors="replace")
            m = json.loads(mline)
            if m.get("source") == "h3_qa":
                task = m.get("task") or "unknown"
                h3_tasks[task] += 1
                if task in H3_EXCLUDED_TASKS:
                    h3_bad_tasks += 1
            mcheck = " ".join(str(m.get(k) or "") for k in ("path", "symbol", "title", "representation"))
            if match_forbidden(mcheck):
                meta_hits += 1
                if len(meta_examples) < 10:
                    meta_examples.append({"chunk_id": i, "meta": m})
            n_scanned += 1
            if (i + 1) % 250000 == 0:
                print(time.strftime("%H:%M:%S"), "scanned", i + 1, "/", N, flush=True)

    # reference: h3 rows excluded at source
    h3p = HYDROGEN + "/h3/data/all.jsonl"
    h3_rows_total = 0
    h3_excl_task = collections.Counter()
    h3_excl_content = collections.Counter()
    h3_kept_tasks = collections.Counter()
    with open(h3p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            h3_rows_total += 1
            reason = h3_row_exclusion(o)
            task = o.get("task") or "unknown"
            if reason is None:
                h3_kept_tasks[task] += 1
            elif reason.startswith("task:"):
                h3_excl_task[task] += 1
            elif reason.startswith("content:"):
                h3_excl_content[task] += 1

    result = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "root": ROOT,
        "chunks_scanned": n_scanned,
        "chars_scanned": chars,
        "chunks_by_source": dict(chunks_by_source),
        "forbidden_patterns": FORBIDDEN_GROUPS,
        "corpus_forbidden_chunk_hits": int(hit_by_source.total()),
        "corpus_forbidden_chunks_by_source": dict(hit_by_source),
        "corpus_forbidden_detail": [
            {"source": s, "group": g, "pattern": p, "chunks": n}
            for (s, g, p), n in sorted(hits.items())
        ],
        "broad_leak_regex_chunk_hits": broad_hits,
        "broad_leak_examples": broad_examples,
        "benign_intent_field_code_chunks_informational": intent_field_chunks,
        "meta_forbidden_hits": meta_hits,
        "meta_examples": meta_examples,
        "h3_indexed_tasks": dict(h3_tasks),
        "h3_indexed_identity_or_ir_chunks": h3_bad_tasks,
        "h3_source_file": {
            "rows_total": h3_rows_total,
            "rows_kept": int(sum(h3_kept_tasks.values())),
            "tasks_kept": dict(h3_kept_tasks),
            "excluded_by_task": dict(h3_excl_task),
            "excluded_by_content_pattern": dict(h3_excl_content),
        },
        "status": "pass" if (hit_by_source.total() == 0 and broad_hits == 0 and meta_hits == 0
                               and h3_bad_tasks == 0) else "fail",
        "elapsed_s": round(time.time() - t0, 1),
    }
    os.makedirs(ROOT + "/results", exist_ok=True)
    json.dump(result, open(ROOT + "/results/verify_no_forbidden.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps({k: result[k] for k in ("chunks_scanned", "corpus_forbidden_chunk_hits",
                                              "broad_leak_regex_chunk_hits", "meta_forbidden_hits",
                                              "h3_indexed_tasks", "h3_indexed_identity_or_ir_chunks",
                                              "status")}, ensure_ascii=False, indent=2))
    sys.exit(0 if result["status"] == "pass" else 1)


if __name__ == "__main__":
    main()
