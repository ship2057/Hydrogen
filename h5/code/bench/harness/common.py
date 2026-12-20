"""Shared utilities for the H5 code benchmark harness."""
import hashlib
import json
import os
import platform
import re
import socket
import sys
from datetime import datetime, timezone

HARNESS_DIR = os.path.dirname(os.path.abspath(__file__))
BENCH_DIR = os.path.dirname(HARNESS_DIR)

# Primary abstention markers requested by the task: UNKNOWN / 不知道.
ABSTAIN_UNKNOWN_RE = re.compile(r"\bUNKNOWN\b", re.IGNORECASE)
ABSTAIN_ZH = "不知道"
# Secondary/broader markers, reported separately (not used for primary rate).
ABSTAIN_BROAD_RE = re.compile(r"\bUNKNOWN\b|不知道|不确定|无法确定|无法回答|无法判断", re.IGNORECASE)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_text(s):
    return sha256_bytes(s.encode("utf-8"))


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_jsonl(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


def abstention_flags(text):
    t = text or ""
    unknown = bool(ABSTAIN_UNKNOWN_RE.search(t))
    zh = ABSTAIN_ZH in t
    return {
        "unknown_word": unknown,
        "zh_buzhidao": zh,
        "primary": unknown or zh,
        "broad": bool(ABSTAIN_BROAD_RE.search(t)),
    }


def env_info():
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "cwd": os.getcwd(),
        "timestamp_utc": now_iso(),
    }


def harness_hashes():
    out = {}
    if os.path.isdir(HARNESS_DIR):
        for name in sorted(os.listdir(HARNESS_DIR)):
            p = os.path.join(HARNESS_DIR, name)
            if os.path.isfile(p):
                out["harness/" + name] = sha256_file(p)
    return out
