#!/usr/bin/env python3
"""Build a small deduped byte corpus for H6-LM v0.1 from Hydrogen docs/source."""
import hashlib, json, os, random, re
from pathlib import Path

ROOT = Path("/home/ship-2057/项目-未知/Hydrogen")
OUT = ROOT / "H6" / "lm" / "data"
EXT = {".md", ".py", ".go", ".txt"}
EXCLUDE_PARTS = {".git", "archive", "win", "android", "android_v2", "results", "logs", "work", "dl", "tools", "dist", "node_modules", "__pycache__", "lm"}
MAX_FILE = 200_000

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    seen = {}; records = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        relparts = Path(dirpath).relative_to(ROOT).parts
        if any(p in EXCLUDE_PARTS for p in relparts):
            dirnames[:] = []; continue
        for fn in filenames:
            p = Path(dirpath) / fn
            if p.suffix.lower() not in EXT: continue
            try:
                if p.stat().st_size > MAX_FILE: continue
                b = p.read_bytes()
            except OSError: continue
            if len(b) < 200: continue
            try: b.decode("utf-8")
            except UnicodeDecodeError: continue
            h = hashlib.sha256(b).hexdigest()
            if h in seen: continue
            seen[h] = str(p.relative_to(ROOT))
            records.append((str(p.relative_to(ROOT)), b))
    random.Random(20261220).shuffle(records)
    n_val = max(1, len(records) // 10)
    val = records[:n_val]; train = records[n_val:]
    def write(split, recs):
        out = OUT / f"{split}.bin"; manifest = []
        with open(out, "wb") as f:
            for path, b in recs:
                f.write(b); f.write(b"\n"); manifest.append({"path": path, "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()})
        with open(OUT / f"{split}.manifest.json", "w") as f: json.dump({"split": split, "files": manifest, "total_bytes": out.stat().st_size}, f, ensure_ascii=False, indent=2)
        return out.stat().st_size
    tr = write("train", train); va = write("val", val)
    meta = {"root": str(ROOT), "exts": sorted(EXT), "max_file": MAX_FILE, "unique_files": len(records), "train_files": len(train), "val_files": len(val), "train_bytes": tr, "val_bytes": va, "seed": 20261220}
    with open(OUT / "corpus_manifest.json", "w") as f: json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False, indent=2))

if __name__ == "__main__": main()
