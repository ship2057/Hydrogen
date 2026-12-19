#!/usr/bin/env python3
"""Independent H2 teacher-data + compliance verifier (stdlib only).
Checks: JSONL validity, required fields, task coverage, dedup, train/val/test leakage,
code_eval held-out tasks, IR JSON validity, license/provenance records, no teacher weights in H2 deliverables.
Writes verify/out/data_compliance.json; issues are blocking candidates."""
import collections, hashlib, json, os, re, sys, time
from pathlib import Path
H2 = Path("/ship-ai/Hydrogen/h2"); DATA = H2 / "data"; COMP = H2 / "compliance"; OUT = H2 / "verify/out"; OUT.mkdir(parents=True, exist_ok=True)
REQ = ["id", "task", "prompt", "teacher_response", "license_tag", "source", "split", "meta"]
TASKS_REQ = {"identity", "ir", "code", "image_condition", "memory"}
res = {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": {}, "issues": [], "observations": [], "summary": {}}
def norm(s):
    s = s.lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s
def ngrams(s, n=5):
    toks = re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", s.lower())
    return set(tuple(toks[i:i + n]) for i in range(max(0, len(toks) - n + 1)))
def jacc(a, b):
    if not a or not b: return 0.0
    return len(a & b) / len(a | b)
def parse_jsonl(p):
    rows = []; bad = []
    with open(p, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line: bad.append((i, "empty line")); continue
            try: o = json.loads(line)
            except Exception as e: bad.append((i, f"json error: {e}")); continue
            if not isinstance(o, dict): bad.append((i, "not dict")); continue
            rows.append(o)
    return rows, bad
# ---- discover jsonl ----
jsonls = sorted(DATA.glob("*.jsonl"))
res["jsonl_files"] = [p.name for p in jsonls]
if not jsonls:
    res["issues"].append("no *.jsonl under h2/data")
by_name = {}
for p in jsonls:
    rows, bad = parse_jsonl(p)
    by_name[p.name] = rows
    res["files"][p.name] = {"rows": len(rows), "invalid_lines": len(bad), "bad_sample": bad[:5], "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    if bad: res["issues"].append(f"{p.name}: {len(bad)} invalid JSONL lines")
# ---- teacher splits ----
splits = {}
for name, rows in by_name.items():
    m = re.match(r"teacher_(train|val|test)\.jsonl$", name)
    if m: splits[m.group(1)] = (name, rows)
    elif name.startswith("teacher_") and name not in ("teacher_meta.jsonl",):
        res["observations"].append(f"extra teacher jsonl: {name} ({len(rows)} rows)")
if not splits:
    res["issues"].append("missing teacher_{train,val,test}.jsonl")
all_rows = []
for sp, (name, rows) in sorted(splits.items()):
    ids = collections.Counter(); missing = collections.Counter(); wrong_split = 0; lic = collections.Counter(); src = collections.Counter(); tasks = collections.Counter()
    for r in rows:
        all_rows.append((sp, r))
        for k in REQ:
            if k not in r or r[k] in (None, ""): missing[k] += 1
        ids[r.get("id", "")] += 1
        if r.get("split") != sp: wrong_split += 1
        lic[r.get("license_tag", "")] += 1; src[r.get("source", "")] += 1; tasks[r.get("task", "")] += 1
    dup_ids = [k for k, c in ids.items() if c > 1 and k]
    res["files"][name].update({"rows": len(rows), "missing_fields": dict(missing), "dup_ids": dup_ids[:10], "dup_id_count": len(dup_ids),
        "wrong_split_field": wrong_split, "tasks": dict(tasks), "license_tags": dict(lic), "sources": dict(src),
        "prompt_len_med": sorted(len(str(r.get("prompt", ""))) for r in rows)[len(rows) // 2] if rows else 0,
        "response_len_med": sorted(len(str(r.get("teacher_response", ""))) for r in rows)[len(rows) // 2] if rows else 0})
    if missing: res["issues"].append(f"{name}: missing required fields {dict(missing)}")
    if dup_ids: res["issues"].append(f"{name}: duplicate ids {dup_ids[:5]}")
    if wrong_split: res["issues"].append(f"{name}: {wrong_split} rows split field != {sp}")
    for k in ("license_tag", "source"):
        if len(res["files"][name]["license_tags" if k == "license_tag" else "sources"]) > 1:
            res["issues"].append(f"{name}: multiple {k} values")
total = len(all_rows)
res["summary"]["total_rows"] = total
res["summary"]["row_target_ge_1000"] = total >= 1000
if total < 1000: res["issues"].append(f"teacher rows total {total} < 1000 requirement")
# ---- global id uniqueness across splits ----
gid = collections.Counter(r.get("id", "") for _, r in all_rows)
gdup = [k for k, c in gid.items() if c > 1]
if gdup: res["issues"].append(f"global duplicate ids across splits: {gdup[:8]}")
# ---- task coverage ----
tasks_all = collections.Counter(r.get("task", "") for _, r in all_rows)
res["summary"]["task_counts"] = dict(tasks_all)
missing_tasks = sorted(TASKS_REQ - set(tasks_all))
if missing_tasks: res["issues"].append(f"missing required tasks: {missing_tasks}")
for t in TASKS_REQ:
    if tasks_all.get(t, 0) < 10: res["issues"].append(f"task {t} has only {tasks_all.get(t,0)} rows (<10)")
# task/kinds
kinds = collections.Counter((r.get("task"), (r.get("meta") or {}).get("kind")) for _, r in all_rows)
res["summary"]["task_kinds"] = {f"{a}/{b}": c for (a, b), c in sorted(kinds.items(), key=lambda x: str(x[0]))}
# ---- exact & normalized dedup within train ----
tr = splits.get("train", (None, []))[1]
exact_p = collections.Counter(norm(r.get("prompt", "")) for r in tr)
dup_p = {k: c for k, c in exact_p.items() if c > 1 and k}
res["summary"]["train_exact_prompt_dups"] = len(dup_p)
res["summary"]["train_exact_prompt_dup_examples"] = [{"prompt": k[:80], "count": c} for k, c in list(dup_p.items())[:5]]
if dup_p: res["observations"].append(f"train has {len(dup_p)} exact-normalized duplicate prompt groups (n={sum(dup_p.values())} rows; may be intentional variants)")
tr_exact_r = collections.Counter(norm(r.get("teacher_response", "")) for r in tr)
resp_dup = {k: c for k, c in tr_exact_r.items() if c > 1 and k}
res["summary"]["train_exact_response_dups"] = len(resp_dup)
# ---- leakage: exact/normalized prompt or response shared across splits ----
leak = []
sets = {sp: [r for r in rows] for sp, (_, rows) in splits.items()}
for a in ("train", "val"):
    for b in ("val", "test"):
        if a == b: continue
        pa = {norm(r.get("prompt", "")) for r in sets.get(a, [])}
        pb = {norm(r.get("prompt", "")) for r in sets.get(b, [])}
        common = pa & pb
        ra = {norm(r.get("teacher_response", "")) for r in sets.get(a, [])}
        rb = {norm(r.get("teacher_response", "")) for r in sets.get(b, [])}
        common_r = ra & rb
        res["summary"][f"overlap_{a}_{b}"] = {"prompts": len(common), "responses": len(common_r), "prompt_examples": [x[:100] for x in list(common)[:5]]}
        if common: leak.append(f"{a}/{b}: {len(common)} identical normalized prompts")
        if common_r: res["observations"].append(f"{a}/{b}: {len(common_r)} identical normalized teacher responses (short canned answers may legitimately repeat)")
# near-dup prompts across train/test & val/test via 5-gram Jaccard on shorter prompts (<=250 chars)
def near_cross(a, b, thr=0.8, limit=4000):
    A = [(norm(r.get("prompt", "")), ngrams(r.get("prompt", ""))) for r in sets.get(a, [])[:limit]]
    B = [(norm(r.get("prompt", "")), ngrams(r.get("prompt", ""))) for r in sets.get(b, [])[:limit]]
    hits = []
    for x, gx in A:
        for y, gy in B:
            if min(len(x), len(y)) < 12: continue
            if abs(len(x) - len(y)) > 0.35 * max(len(x), len(y)): continue
            s = jacc(gx, gy)
            if s >= thr and x != y: hits.append((round(s, 3), x[:90], y[:90]))
    hits.sort(reverse=True); return hits[:20]
for a, b in (("train", "test"), ("val", "test"), ("train", "val")):
    if a in sets and b in sets:
        h = near_cross(a, b)
        res["summary"][f"near_dup_{a}_{b}"] = {"n": len(h), "examples": h[:8]}
        if h: leak.append(f"{a}/{b}: {len(h)} near-duplicate prompts (Jaccard>=0.8, 5-gram)")
if leak: res["issues"].extend(leak)
# ---- IR JSON validity/consistency ----
ir_rows = [r for _, r in all_rows if r.get("task") == "ir"]
ir_bad = 0; ir_schema_ok = 0; ir_intent_ok = 0; ir_steps_ok = 0; ir_examples = []
for r in ir_rows:
    try: o = json.loads(r.get("teacher_response", ""))
    except Exception: ir_bad += 1; ir_examples.append(str(r.get("id"))); continue
    if not isinstance(o, dict): ir_bad += 1; continue
    ok = o.get("ir") == "h2.ir.v0" and isinstance(o.get("intent"), str) and isinstance(o.get("steps"), list) and isinstance(o.get("output"), dict) and o["output"].get("type") in ("str", "int", "list", "dict")
    ir_schema_ok += bool(ok)
    meta = r.get("meta") or {}
    if "expected_intent" in meta: ir_intent_ok += (o.get("intent") == meta.get("expected_intent"))
    if "expected_steps" in meta:
        exp = meta.get("expected_steps"); got = o.get("steps") or []
        same = len(exp) == len(got) and all(g.get("op") == e.get("op") for g, e in zip(got, exp))
        ir_steps_ok += bool(same)
res["summary"]["ir"] = {"n": len(ir_rows), "json_invalid": ir_bad, "schema_ok": ir_schema_ok, "expected_intent_ok": ir_intent_ok, "expected_steps_ok": ir_steps_ok, "examples_bad": ir_examples[:5]}
if ir_rows and ir_bad: res["issues"].append(f"IR rows: {ir_bad}/{len(ir_rows)} teacher_response not valid JSON")
if ir_rows and ir_schema_ok < 0.98 * len(ir_rows): res["issues"].append(f"IR schema ok only {ir_schema_ok}/{len(ir_rows)}")
if ir_intent_ok < 0.95 * len(ir_rows): res["observations"].append(f"IR expected_intent match {ir_intent_ok}/{len(ir_rows)} (<95%)")
# ---- code_eval_tasks ----
ce = None
for cand in ("code_eval_tasks.jsonl", "code_eval.jsonl"):
    if (DATA / cand).exists(): ce = DATA / cand; break
if ce:
    rows, bad = parse_jsonl(ce)
    res["files"][ce.name] = {"rows": len(rows), "invalid_lines": len(bad), "bad_sample": bad[:5]}
    res["summary"]["code_eval"] = {"n": len(rows), "fields": sorted(rows[0].keys()) if rows else []}
    if len(rows) < 100: res["issues"].append(f"{ce.name}: {len(rows)} < 100 held-out tasks")
    # leakage vs train prompts
    trp = {norm(r.get("prompt", "")) for r in sets.get("train", [])}
    tr_id = {r.get("id") for r in sets.get("train", [])}
    overlap = 0
    for r in rows:
        p = r.get("prompt") or r.get("task_prompt") or ""
        if norm(p) in trp: overlap += 1
        if r.get("id") in tr_id: overlap += 1
    res["summary"]["code_eval"]["overlap_with_train"] = overlap
    if overlap: res["issues"].append(f"code_eval_tasks overlap with train prompts/ids: {overlap}")
else:
    res["issues"].append("missing code_eval_tasks.jsonl (>=100 held-out tasks)")
# ---- task minimums ----
for t, mn in (("identity", 10), ("ir", 10), ("code", 10), ("image_condition", 10), ("memory", 10), ("long_context", 10)):
    if tasks_all.get(t, 0) < mn: res["issues"].append(f"task {t} has only {tasks_all.get(t, 0)} rows (<{mn})")
# ---- fallback accounting (all_plus_fallback) ----
fbp = DATA / "all_plus_fallback.jsonl"
if fbp.exists():
    fbrows, fbbad = parse_jsonl(fbp)
    ids_all = {r.get("id") for _, r in all_rows}
    extra = [r for r in fbrows if r.get("id") not in ids_all]
    res["summary"]["fallback"] = {"all_plus_fallback_rows": len(fbrows), "extra_fallback_rows": len(extra), "invalid_lines": len(fbbad),
        "by_task": dict(collections.Counter(r.get("task") for r in extra)), "attributed_meta_fallback": sum(1 for r in extra if (r.get("meta") or {}).get("fallback")),
        "license_tags": dict(collections.Counter(r.get("license_tag") for r in extra)), "sources": dict(collections.Counter(r.get("source") for r in extra))}
    if any(r.get("license_tag") != "teacher-qwen4-35b-a3b-apache2" for r in extra): res["issues"].append("fallback rows with non-teacher license_tag")
    if any(not (r.get("meta") or {}).get("fallback") for r in extra): res["issues"].append("fallback rows missing meta.fallback attribution")
# ---- eval task sets vs training splits / data_llm ----
evald = DATA / "eval"
if evald.is_dir():
    dl_train = {}
    p_dl = H2 / "llm_from_scratch/data_llm/train.jsonl"
    if p_dl.exists():
        for l in open(p_dl, encoding="utf-8", errors="replace"):
            l = l.strip()
            if l:
                try:
                    r = json.loads(l); dl_train[r.get("id")] = r
                except Exception: pass
    dl_ids = set(dl_train.keys()); dl_pr = {norm(r.get("prompt", "")) for r in dl_train.values()}
    tr_ids = {r.get("id") for r in sets.get("train", [])}; tr_pr = {norm(r.get("prompt", "")) for r in sets.get("train", [])}
    te_ids = {r.get("id") for r in sets.get("test", [])}
    res["summary"]["eval_sets"] = {}
    for f in sorted(evald.glob("*.jsonl")):
        erows, ebad = parse_jsonl(f)
        ids = {r.get("id") for r in erows}; prs = {norm(r.get("prompt", "")) for r in erows}
        ov_tr_id = ids & tr_ids; ov_tr_pr = prs & tr_pr; ov_dl_id = ids & dl_ids; ov_dl_pr = prs & dl_pr
        # near dup eval prompts vs train prompts (>=0.8)
        nd = []
        if len(erows) <= 100:
            for er in erows:
                ge = ngrams(er.get("prompt", ""))
                for tr in sets.get("train", []):
                    gt = ngrams(tr.get("prompt", "")); sc = jacc(ge, gt)
                    if sc >= 0.8 and norm(er.get("prompt", "")) != norm(tr.get("prompt", "")): nd.append((round(sc, 2), er.get("id"), tr.get("id")))
        info = {"n": len(erows), "invalid_lines": len(ebad), "in_teacher_test_ids": len(ids & te_ids), "ids_in_train": len(ov_tr_id), "prompts_in_train": len(ov_tr_pr),
                "ids_in_data_llm_train": len(ov_dl_id), "prompts_in_data_llm_train": len(ov_dl_pr), "near_dup_vs_train": nd[:6], "near_dup_n": len(nd)}
        res["summary"]["eval_sets"][f.name] = info
        if ov_tr_id: res["issues"].append(f"eval {f.name}: {len(ov_tr_id)} ids also in teacher_train")
        if ov_tr_pr: res["issues"].append(f"eval {f.name}: {len(ov_tr_pr)} prompts also in teacher_train: {[x for x in tr_pr if x in prs][:3]}")
        if ov_dl_id or ov_dl_pr: res["issues"].append(f"eval {f.name}: ids/prompts in data_llm train ({len(ov_dl_id)}/{len(ov_dl_pr)})")
        if nd: res["observations"].append(f"eval {f.name}: {len(nd)} near-duplicate prompts vs teacher_train (>=0.8 Jaccard): {nd[:3]}")
# ---- compliance ----
comp = {"files": sorted(p.name for p in COMP.glob("*")) if COMP.exists() else []}
res["compliance"] = comp
try:
    tl = (COMP / "TEACHER_LICENSE.md").read_text(encoding="utf-8", errors="replace")
    comp["teacher_license_chars"] = len(tl)
    comp["mentions_apache"] = "apache-2.0" in tl.lower() or "apache 2.0" in tl.lower()
    comp["mentions_no_weights"] = any(k in tl for k in ("不打包", "not package", "not distributed", "不进入", "不交付", "weights do not", "no weights", "no model weights", "not packaged"))
    if not comp["mentions_apache"]: res["issues"].append("TEACHER_LICENSE.md does not clearly state Apache-2.0")
except Exception as e:
    res["issues"].append(f"TEACHER_LICENSE.md missing/unreadable: {e}")
try:
    src = [json.loads(l) for l in open(COMP / "SOURCES.jsonl", encoding="utf-8") if l.strip()]
    comp["sources_rows"] = len(src); comp["sources_fields"] = sorted(src[0].keys()) if src else []
    if not src: res["issues"].append("compliance/SOURCES.jsonl empty")
except Exception as e:
    res["issues"].append(f"compliance/SOURCES.jsonl missing/unreadable: {e}")
# teacher README license frontmatter (ground truth on disk, read-only teacher dir)
tread = Path("/ship-ai/Hydrogen/model/Qwen4-35B-A3B-GGUF/README.md")
if tread.exists():
    txt = tread.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"^license:\s*(\S+)", txt, re.M); comp["teacher_readme_license"] = m.group(1) if m else None
    comp["teacher_readme_has_base_model"] = "Qwen/Qwen4-35B-A3B" in txt
    comp["teacher_readme_sha256"] = hashlib.sha256(tread.read_bytes()).hexdigest()
# ---- no teacher weights inside h2 deliverables ----
hits = []; big = []
for dp, dns, fns in os.walk(H2):
    relp = str(Path(dp).relative_to(H2))
    if relp.startswith("h1_ref") or relp.startswith("verify"):
        dns[:] = []; continue
    for fn in fns:
        p = Path(dp) / fn; low = fn.lower(); rel = str(p.relative_to(H2))
        try: sz = p.stat().st_size
        except FileNotFoundError: continue
        if p.is_symlink():
            tgt = os.readlink(p)
            if "Hydrogen/model" in tgt or "qwen" in tgt.lower(): hits.append(rel + " -> " + tgt)
        if low.endswith((".gguf", ".safetensors", ".pt", ".pth", ".ckpt", ".onnx", ".bin")) and not rel.startswith(("verify/", "h1_ref/")):
            if "qwen" in low or sz > 100 * 1024 * 1024 or low.endswith(".gguf"): hits.append(f"{rel} ({sz} B)")
        if "qwen" in low and not rel.startswith("verify/"): hits.append(f"name contains qwen: {rel}")
        if sz > 150 * 1024 * 1024 and not rel.startswith(("verify/", "h1_ref/")): big.append(f"{rel} ({sz} B)")
res["no_teacher_weights"] = {"suspect_files": hits[:30], "files_gt_150MB": big[:20]}
if hits: res["issues"].append(f"possible teacher weights / Qwen artifacts in H2 deliverables: {hits[:10]}")
if big: res["observations"].append(f"files >150MB in H2 deliverables (inspect): {big[:10]}")
# models dir inventory
md = H2 / "models"
res["models_dir"] = [{"name": p.name, "bytes": p.stat().st_size} for p in sorted(md.glob("*"))] if md.exists() else []
# data README
for cand in ("README.md", "DATA_README.md"):
    if (DATA / cand).exists():
        t = (DATA / cand).read_text(encoding="utf-8", errors="replace")
        res["data_readme"] = {"file": cand, "chars": len(t), "mentions_seed": ("seed" in t.lower() or "种子" in t), "mentions_command": ("python" in t or "命令" in t or "curl" in t or "llama" in t.lower()), "mentions_split": ("train" in t and "val" in t and "test" in t)}
        if not (res["data_readme"]["mentions_seed"] and res["data_readme"]["mentions_command"]): res["observations"].append("data README lacks seed/command details")
json.dump(res, open(OUT / "data_compliance.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: res.get(k) for k in ("summary", "issues", "observations", "no_teacher_weights", "models_dir", "data_readme")}, indent=1, ensure_ascii=False)[:7000])
print("compliance:", {k: v for k, v in res["compliance"].items() if k != "files"})
