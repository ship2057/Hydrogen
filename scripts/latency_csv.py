#!/usr/bin/env python3
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "results" / "latency"
rows = []
for p in sorted(D.glob("host_*.json")):
    try:
        j = json.loads(p.read_text())
    except Exception:
        continue
    if not j.get("ok"):
        continue
    g = j["gen_ms"]; f = j["forward_ms"]; t = j["total_ms"]
    rows.append({
        "tag": p.stem.replace("host_", ""), "prompt": j.get("prompt"), "size": j.get("size"),
        "model": j.get("model_sha256", "")[:16], "ablate": j.get("ablate"),
        "gen_median_ms": g["median"], "gen_p95_ms": g["p95"], "gen_mean_ms": g["mean"],
        "forward_median_ms": f["median"], "total_median_ms": t["median"],
        "cold_first_ms": j.get("cold_first_ms"), "peak_rss_kb": j.get("peak_rss_kb"),
        "threads": j.get("threads"), "gomaxprocs": j.get("gomaxprocs"),
        "model_bytes": j.get("model_bytes"), "params": j.get("params"),
    })
fields = ["tag", "size", "ablate", "prompt", "gen_median_ms", "gen_p95_ms", "gen_mean_ms", "forward_median_ms", "total_median_ms", "cold_first_ms", "peak_rss_kb", "threads", "gomaxprocs", "model_bytes", "params", "model"]
with open(D / "host_latency.csv", "w", newline="") as f:
    import csv as _c
    w = _c.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
print("wrote", len(rows), "rows")
