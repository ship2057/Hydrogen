#!/usr/bin/env python3
"""Build index/symbols.sqlite from corpus/symbols.jsonl.gz (stdlib only).

SQLite keeps the million-scale symbol inventory out of RAM while allowing fast
exact-name lookup for hybrid search and symbol queries.
"""
import gzip
import json
import os
import sqlite3
import time

ROOT = os.environ.get("H5M2_ROOT", "/ship-ai/Hydrogen/h5/m2")


def main():
    t0 = time.time()
    src = ROOT + "/corpus/symbols.jsonl.gz"
    dst = ROOT + "/index/symbols.sqlite"
    tmp = dst + ".tmp"
    if os.path.exists(tmp):
        os.remove(tmp)
    con = sqlite3.connect(tmp)
    con.execute("PRAGMA journal_mode=OFF")
    con.execute("PRAGMA synchronous=OFF")
    con.execute("PRAGMA temp_store=MEMORY")
    con.execute("PRAGMA cache_size=-200000")
    con.execute("""CREATE TABLE symbols(
        id INTEGER PRIMARY KEY, name TEXT NOT NULL, name_lower TEXT NOT NULL,
        qualname TEXT, kind TEXT, lang TEXT, path TEXT,
        start_line INTEGER, end_line INTEGER, chunk_id INTEGER,
        ast INTEGER, signature TEXT, doc TEXT, args TEXT)""")
    batch = []
    n = 0
    sql = "INSERT INTO symbols(name,name_lower,qualname,kind,lang,path,start_line,end_line,chunk_id,ast,signature,doc,args) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)"
    with gzip.open(src, "rt", encoding="utf-8") as f:
        for line in f:
            s = json.loads(line)
            batch.append((s["name"], s["name"].lower(), s.get("qualname") or s["name"],
                          s.get("kind"), s.get("lang"), s.get("path"),
                          int(s.get("start_line", 0)), int(s.get("end_line", 0)),
                          s.get("chunk_id"), 1 if s.get("ast") else 0,
                          s.get("signature") or "", s.get("doc") or "", s.get("args") or ""))
            if len(batch) >= 5000:
                con.executemany(sql, batch)
                n += len(batch)
                batch = []
                if n % 100000 == 0:
                    print(time.strftime("%H:%M:%S"), "inserted", n, flush=True)
    if batch:
        con.executemany(sql, batch)
        n += len(batch)
    con.commit()
    print(time.strftime("%H:%M:%S"), "rows", n, "building name index ...", flush=True)
    con.execute("CREATE INDEX idx_name_lower ON symbols(name_lower)")
    con.execute("CREATE INDEX idx_chunk_id ON symbols(chunk_id)")
    con.commit()
    con.execute("ANALYZE")
    con.commit()
    con.close()
    os.replace(tmp, dst)
    print(time.strftime("%H:%M:%S"), "DONE symbols.sqlite rows", n,
          "bytes", os.path.getsize(dst), "elapsed_s", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()