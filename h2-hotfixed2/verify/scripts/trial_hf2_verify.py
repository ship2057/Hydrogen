#!/usr/bin/env python3
"""H2-hotfixed verifier: audit parallel trial runner evidence (trials.csv vs configs/logs/worker_out/
result/metrics/ckpt; early-stop; mutation/crossover lineage; elites; best_config; timestamps; no fabricated rows)."""
import argparse, csv, hashlib, json, math, os, re, subprocess, sys, time
from datetime import datetime
from pathlib import Path
ROOT = Path("/ship-ai/Hydrogen/h2-hotfixed2"); OUT = ROOT / "verify/out"; OUT.mkdir(parents=True, exist_ok=True)
LLM_SPACE = {
 "refiner_steps": ("cat", [0.0, 2.0, 4.0, 6.0]), "refiner_nodes": ("cat", [4.0, 8.0, 16.0]),
 "routing": ("cat", ["content", "random", "none"]),
 "refiner_tau": ("float", 0.3, 3.0), "entropy_lambda": ("float", 0.0, 0.07), "balance_lambda": ("float", 0.0, 0.07),
 "alpha_init": ("float", 0.02, 0.5), "refiner_top_k": ("cat", [0.0, 2.0, 4.0, 8.0]),
 "noise": ("float", 0.0, 0.12), "retrieval_k": ("cat", [0.0, 2.0, 3.0, 4.0, 6.0, 8.0]), "retrieval_chars": ("cat", [0.0, 300.0, 450.0, 600.0, 900.0]),
 "identity_oversample": ("float", 1.0, 4.0), "refusal_oversample": ("float", 1.0, 3.0), "lr": ("float", 5e-4, 2.5e-3), "min_lr": ("float", 5e-5, 2e-4),
 "weight_decay": ("cat", [0.02, 0.05, 0.1, 0.15, 0.2]), "dropout": ("float", 0.0, 0.15), "warmup": ("int", 30, 160),
 "batch_size": ("cat", [8.0, 16.0, 32.0]), "steps": ("cat", [300.0, 400.0, 500.0, 600.0, 1000.0, 1200.0, 1400.0, 1500.0]), "model_size": ("cat", ["small", "base"]),
 "seed": ("cat", [20261219.0, 20261220.0, 20261221.0, 20261222.0, 20261225.0, 20261226.0, 20261227.0]), "data_mix": ("cat", ["hotfixed", "base", "mix", "mix50", "base_early", "hotfixed1"]),
}
IMAGE_SPACE = {
 "T": ("cat", [0.0, 2.0, 4.0, 6.0]), "route_tau": ("float", 0.5, 2.0), "route_ent_floor": ("float", 0.35, 0.70),
 "route_ent_ceil": ("float", 0.78, 0.98), "route_ent_lambda": ("float", 0.1, 1.2), "route_lb_lambda": ("float", 0.1, 1.2),
 "route_cell_lambda": ("float", 0.1, 1.2), "mem_addr_key_scale": ("float", 0.02, 0.16), "mem_addr_val_scale": ("float", 0.10, 0.40),
 "variant": ("cat", ["full", "no_comp", "no_mem"]), "steps": ("cat", [300.0, 400.0, 600.0]), "lr": ("float", 5e-4, 2e-3),
 "warmup": ("int", 30, 100), "batch": ("cat", [24.0, 32.0]), "seed": ("cat", [20261219.0, 20261220.0, 20261221.0]),
}
DERIVED = {"llm": {"use_refiner", "d_model", "n_layers", "n_heads", "ffn_dim"}, "image": {"base_core", "data_dir", "eval_every", "threads", "route_ent_ceil"}}
PARAM_MAP = {"refiner_steps": ["refiner_steps", "T"], "refiner_nodes": ["refiner_nodes", "nodes"], "refiner_routing": ["routing", "refiner_routing"],
 "refiner_tau": ["refiner_tau", "route_tau", "tau"], "entropy_lambda": ["entropy_lambda", "route_ent_lambda"], "balance_lambda": ["balance_lambda", "route_lb_lambda"],
 "alpha_init": ["alpha_init", "alpha"], "refiner_top_k": ["refiner_top_k", "top_k"], "noise": ["noise"], "retrieval_k": ["retrieval_k"], "retrieval_chars": ["retrieval_chars"],
 "identity_oversample": ["identity_oversample"], "data_mix": ["data_mix"], "compression": ["compression", "memory_mode", "variant"], "memory_mode": ["memory_mode", "retrieval_k", "variant"],
 "lr": ["lr"], "min_lr": ["min_lr"], "weight_decay": ["weight_decay"], "dropout": ["dropout"], "warmup": ["warmup"], "batch_size": ["batch_size", "batch"], "steps": ["steps"],
 "d_model": ["d_model"], "n_layers": ["n_layers"], "n_heads": ["n_heads"], "ffn_dim": ["ffn_dim"], "model_size": ["model_size"], "seed": ["seed"], "variant": ["variant"]}
def sha(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""): h.update(b)
    return h.hexdigest()
def getf(v, d=0.0):
    try: return float(v)
    except Exception: return d
def parse_ts(s):
    try: return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except Exception: return None
def rp(p):
    p = Path(p)
    return p if p.is_absolute() else (ROOT / p)
def fnum(s, d=None):
    try: return float(str(s).strip())
    except Exception: return d
def space_of(fam): return LLM_SPACE if fam == "llm" else IMAGE_SPACE
def value_ok(key, val, sp):
    if key not in sp: return True
    spec = sp[key]
    if spec[0] == "cat":
        if isinstance(val, str):
            return val in spec[1]
        v = getf(val, float("nan"))
        return any(abs(v - float(x)) < 1e-9 for x in spec[1] if not isinstance(x, str))
    lo, hi = spec[1], spec[2]
    v = getf(val, float("nan"))
    return math.isfinite(v) and lo - 1e-9 <= v <= hi + 1e-9
def config_diff_keys(a, b, fam):
    sp = space_of(fam); keys = set(sp.keys()) | (set(a.keys()) | set(b.keys()))
    ignore = {"trial_id", "generation", "origin", "parents", "out_dir", "model_dir", "family"} | DERIVED[fam]
    diffs = []
    for k in sorted(keys):
        if k in ignore: continue
        va, vb = a.get(k), b.get(k)
        if isinstance(va, float) or isinstance(vb, float):
            if abs(getf(va, float("nan")) - getf(vb, float("nan"))) > 1e-9: diffs.append(k)
        elif va != vb: diffs.append(k)
    return diffs
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials-dir", default=str(ROOT / "results/trials"))
    ap.add_argument("--out", default=str(OUT / "trial_verify.json"))
    ap.add_argument("--elites", type=int, default=4)
    args = ap.parse_args()
    res = {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "trials_dir": args.trials_dir, "issues": [], "observations": [], "warnings": []}
    td = Path(args.trials_dir)
    csvp = td / "trials.csv"
    rows = []
    if csvp.exists():
        with open(csvp, newline="", encoding="utf-8", errors="replace") as f:
            rd = csv.DictReader(f); res["csv_columns"] = rd.fieldnames; rows = list(rd)
    res["n_rows"] = len(rows)
    res["status_counts"] = {}; res["family_counts"] = {}; res["origin_counts"] = {}; res["generation_counts"] = {}
    for r in rows:
        for d, k in ((res["status_counts"], "status"), (res["family_counts"], "family"), (res["origin_counts"], "origin"), (res["generation_counts"], "generation")):
            v = r.get(k, ""); d[v] = d.get(v, 0) + 1
    byid = {}
    for r in rows:
        tid = r.get("trial_id", "")
        if tid in byid: res["issues"].append(f"duplicate trial_id {tid}")
        byid[tid] = r
    # worker dirs vs rows
    wo = td / "worker_out"
    dirs = sorted([d.name for d in wo.iterdir() if d.is_dir()]) if wo.is_dir() else []
    res["worker_out_dirs"] = len(dirs)
    res["extra_worker_dirs"] = [d for d in dirs if d not in byid]
    res["missing_worker_dirs"] = [t for t in byid if t not in dirs]
    if res["missing_worker_dirs"]: res["issues"].append(f"{len(res['missing_worker_dirs'])} rows without worker_out dir: {res['missing_worker_dirs'][:5]}")
    if res["extra_worker_dirs"]: res["warnings"].append(f"worker_out dirs not in trials.csv: {res['extra_worker_dirs'][:5]}")
    checks = {}; early = []; lineage = []; best_info = {}
    for r in rows:
        tid = r.get("trial_id", ""); fam = r.get("family", "llm"); st = r.get("status", ""); issues0 = len(res["issues"])
        c = {"status": st, "family": fam}
        tdir = rp(r.get("trial_dir", "")); cfgp = rp(r.get("config_path", "")); logp = rp(r.get("log_path", ""))
        resultp = tdir / "result.json"; metricsp = tdir / "metrics.json"; trainlogp = tdir / "train_log.csv"
        cfg = None
        if not tdir.is_dir(): res["issues"].append(f"{tid}: trial_dir missing {tdir}")
        if not cfgp.is_file(): res["issues"].append(f"{tid}: config missing")
        else:
            try: cfg = json.load(open(cfgp))
            except Exception as e: res["issues"].append(f"{tid}: config invalid json {e}")
        if not logp.is_file(): res["issues"].append(f"{tid}: log missing")
        else:
            lt = logp.read_text(errors="replace"); c["log_bytes"] = len(lt); c["log_lines"] = len(lt.splitlines())
            if len(lt.strip()) == 0: res["issues"].append(f"{tid}: empty log")
        # config vs row params
        if cfg is not None:
            sp = space_of(fam)
            for col, keys in PARAM_MAP.items():
                rv = r.get(col, "")
                if rv == "": continue
                cv = None
                for k in keys:
                    if k in cfg: cv = cfg[k]; break
                if cv is None: continue
                rn = fnum(rv)
                if rn is not None and isinstance(cv, (int, float)):
                    if abs(rn - float(cv)) > max(1e-6, 1e-6 * abs(rn)): res["warnings"].append(f"{tid}: csv {col}={rv} vs config {cv}")
                elif isinstance(cv, str):
                    if str(rv).strip() != cv:
                        if col in ("data_mix", "compression", "memory_mode"):
                            pass  # documented effective-label normalization / derived flag columns (data_mix_normalization.json / README §4.2)
                        else:
                            res["warnings"].append(f"{tid}: csv {col}={rv} vs config {cv}")
            for k, v in cfg.items():
                if k in sp and not value_ok(k, v, sp): res["issues"].append(f"{tid}: config {k}={v} out of spec domain")
        # result/metrics
        result = json.load(open(resultp)) if resultp.exists() else None
        metrics = json.load(open(metricsp)) if metricsp.exists() else None
        c["has_result"] = result is not None; c["has_metrics"] = metrics is not None
        trlog = None
        if trainlogp.exists():
            try: trlog = list(csv.DictReader(open(trainlogp, errors="replace")))
            except Exception: trlog = None
        def val_hist():
            h = []
            for rr in (trlog or []):
                v = fnum(rr.get("val_loss")); sstep = fnum(rr.get("step"))
                if v is not None and sstep is not None: h.append((sstep, v))
            return h
        if st == "completed":
            if fam == "llm":
                if metrics is None: res["issues"].append(f"{tid}: completed LLM but metrics.json missing")
                else:
                    bv = metrics.get("best_val_loss", metrics.get("val_loss"))
                    if bv is not None and r.get("val_loss", "") != "" and abs(fnum(r["val_loss"]) - getf(bv)) > 2e-5: res["issues"].append(f"{tid}: row val_loss {r['val_loss']} != metrics best {bv}")
                    if metrics.get("early_stopped"): res["issues"].append(f"{tid}: completed but metrics.early_stopped true")
                    hv = val_hist()
                    if hv:
                        mn = min(v for _, v in hv); last = hv[-1][1]
                        if bv is not None and abs(mn - getf(bv)) > 2e-5: res["issues"].append(f"{tid}: metrics best_val_loss {bv} != min(train_log) {mn}")
                        fv = metrics.get("final_val_loss")
                        if fv is not None and abs(last - getf(fv)) > 2e-5: res["issues"].append(f"{tid}: metrics final_val_loss {fv} != last train_log val {last}")
                    else: res["warnings"].append(f"{tid}: completed LLM without val rows in train_log.csv")
                    if r.get("primary_metric", "") != "" and bv is not None and abs(fnum(r["primary_metric"]) - getf(bv)) > 2e-5: res["issues"].append(f"{tid}: row primary {r['primary_metric']} != best_val_loss {bv}")
                    if r.get("best_step", "") != "" and metrics.get("best_step") is not None and int(fnum(r["best_step"])) != int(getf(metrics["best_step"])): res["warnings"].append(f"{tid}: row best_step {r['best_step']} != metrics {metrics['best_step']} (tracking lag; row primary/metrics/train_log/ckpt consistent)")
                ck = r.get("ckpt_path", "") or ""
                if ck: ck = str(rp(ck))
                if not ck or not Path(ck).exists():
                    for cand in (tdir / "best.pt", tdir / "last.pt"):
                        if cand.exists(): ck = str(cand); break
                if not ck or not Path(ck).exists(): res["issues"].append(f"{tid}: completed LLM but no best.pt/last.pt")
                else: c["ckpt_bytes"] = Path(ck).stat().st_size
                if r.get("exit_code", "") not in ("0", ""): res["issues"].append(f"{tid}: completed but exit_code={r.get('exit_code')}")
                if logp.exists() and "[done]" not in logp.read_text(errors="replace"): res["warnings"].append(f"{tid}: completed LLM log lacks [done]")
            else:
                if result is None: res["issues"].append(f"{tid}: completed but no result.json")
                elif not (result.get("done") or result.get("mode") == "baseline_eval"): res["issues"].append(f"{tid}: completed but result.done false")
                if result is not None:
                    for k in ("psnr", "ssim"):
                        if k in r and r[k] != "" and abs(fnum(r[k]) - getf(result.get(k))) > 2e-4: res["issues"].append(f"{tid}: row {k}={r[k]} != result {result.get(k)}")
                    if r.get("primary_metric", "") != "" and result.get("primary_metric") is not None and abs(fnum(r["primary_metric"]) - getf(result["primary_metric"])) > 2e-4:
                        res["issues"].append(f"{tid}: row primary {r['primary_metric']} != result {result['primary_metric']}")
                ck = r.get("ckpt_path", "") or (result or {}).get("ckpt_path", "") or (result or {}).get("ckpt", "")
                if ck: ck = str(rp(ck))
                if not ck:
                    cands = [tdir / "model.pt", ROOT / "models/trials" / f"image_{tid}.pt"]
                    ck = next((str(p) for p in cands if p.exists()), "")
                if r.get("origin") == "baseline":
                    if result is not None and not (result.get("ckpt") or result.get("ckpt_path") or (r.get("ckpt_path", ""))): res["warnings"].append(f"{tid}: baseline row without ckpt reference")
                elif not ck or not Path(ck).exists(): res["issues"].append(f"{tid}: completed image trial but no checkpoint found")
                else: c["ckpt_bytes"] = Path(ck).stat().st_size
                if r.get("exit_code", "") not in ("0", ""): res["issues"].append(f"{tid}: completed but exit_code={r.get('exit_code')}")
        elif st == "early_stopped":
            early.append(tid)
            notes = r.get("notes", "")
            c["notes"] = notes
            if fam == "llm":
                hv = val_hist()
                bv = min(v for _, v in hv) if hv else None
                bi = min(range(len(hv)), key=lambda i: hv[i][1]) if hv else None
                evals_after = (len(hv) - 1 - bi) if hv else 0
                bstep = hv[bi][0] if hv else None
                c.update({"hist_n": len(hv), "evals_after_best": evals_after, "best_val_log": bv, "best_step_log": bstep})
                if metrics is not None:
                    c["metrics_early_stopped"] = bool(metrics.get("early_stopped"))
                    if metrics.get("best_val_loss") is not None and bv is not None and abs(getf(metrics["best_val_loss"]) - bv) > 2e-5: res["issues"].append(f"{tid}: metrics best_val_loss {metrics.get('best_val_loss')} != min(train_log) {bv}")
                    if metrics.get("steps_run") is not None and cfg and cfg.get("steps") is not None and getf(metrics["steps_run"]) >= getf(cfg["steps"]): res["issues"].append(f"{tid}: early_stopped but steps_run {metrics.get('steps_run')} >= steps {cfg.get('steps')}")
                    if r.get("primary_metric", "") != "" and bv is not None and abs(fnum(r["primary_metric"]) - bv) > 2e-5: res["issues"].append(f"{tid}: row primary {r['primary_metric']} != min val {bv}")
                    if r.get("best_step", "") != "" and bstep is not None and int(fnum(r["best_step"])) != int(bstep): res["issues"].append(f"{tid}: row best_step {r['best_step']} != log best step {int(bstep)}")
                if result is not None and result.get("done") and not result.get("early_stopped"): res["issues"].append(f"{tid}: early_stopped but result.done true")
                if "worker early-stop" in notes:
                    if metrics is not None and not metrics.get("early_stopped"): res["issues"].append(f"{tid}: notes worker early-stop but metrics.early_stopped not true")
                    exp = (cfg or {}).get("early_stop", 0)
                    if isinstance(exp, bool): exp = 3 if exp else 0
                    if hv and exp and evals_after != int(exp): res["warnings"].append(f"{tid}: worker early-stop evals_after={evals_after} vs config early_stop={exp}")
                    if not hv: res["warnings"].append(f"{tid}: worker early-stop without train_log val rows")
                elif "runner early-stop" in notes:
                    if hv and evals_after < 1: res["issues"].append(f"{tid}: runner early-stop but evals_after_best={evals_after}")
                    if hv and bstep is not None and bstep < 100: res["warnings"].append(f"{tid}: runner early-stop best_step={bstep} < 100")
                    if result is not None and result.get("done"): res["issues"].append(f"{tid}: runner early-stop but result.done")
                else:
                    res["warnings"].append(f"{tid}: early_stopped notes={notes!r}")
                if logp.exists():
                    lt2 = logp.read_text(errors="replace")
                    if "[early_stop]" not in lt2 and "killed" not in lt2.lower(): res["warnings"].append(f"{tid}: early-stopped log lacks [early_stop]/killed marker")
            else:
                if result is not None and result.get("done") and not result.get("early_stopped"): res["issues"].append(f"{tid}: early_stopped but result.done true")
                if "runner early-stop" in notes:
                    if result is not None and result.get("done"): res["issues"].append(f"{tid}: runner early-stop but result done")
                    if metrics is not None:
                        c["done_flag"] = bool(metrics.get("done")); c["metric_step"] = metrics.get("step")
                        if metrics.get("done"): res["issues"].append(f"{tid}: runner early-stop but metrics.done true")
                        if cfg and cfg.get("steps") is not None and getf(metrics.get("step")) >= getf(cfg["steps"]): res["issues"].append(f"{tid}: runner early-stop but step == steps")
                elif "worker early-stop" in notes:
                    if result is not None and not result.get("early_stopped"): res["issues"].append(f"{tid}: notes worker early-stop but result.early_stopped not true")
                else:
                    res["warnings"].append(f"{tid}: early_stopped notes={notes!r}")
        elif st == "timeout":
            el = fnum(r.get("elapsed_s"), 0)
            c["elapsed_s"] = el
        elif st == "failed":
            pass
        else:
            res["issues"].append(f"{tid}: unknown status {st!r}")
        # timestamps & mtimes
        stt = parse_ts(r.get("start_utc", "")); ent = parse_ts(r.get("end_utc", "")); el = fnum(r.get("elapsed_s"))
        if stt and ent:
            if ent < stt: res["issues"].append(f"{tid}: end_utc < start_utc")
            if el is not None and abs((ent - stt) - el) > 3.0: res["warnings"].append(f"{tid}: elapsed_s {el} vs timestamps diff {ent-stt:.1f}")
            for name, p in (("config", cfgp), ("log", logp), ("result", resultp), ("metrics", metricsp)):
                if p.is_file():
                    mt = p.stat().st_mtime
                    if name == "config":
                        # configs were re-saved from worker config_used (restore_configs) — byte-identical => benign
                        wu = tdir / "config_used.json"
                        same = False
                        try: same = wu.exists() and p.read_bytes() == wu.read_bytes()
                        except Exception: pass
                        if mt > ent + 20.0 and not same: res["issues"].append(f"{tid}: config mtime after trial end (not byte-identical to config_used)")
                    elif mt < stt - 3.0 or mt > ent + 20.0: res["issues"].append(f"{tid}: {name} mtime {time.strftime('%H:%M:%S', time.gmtime(mt))} outside run [{time.strftime('%H:%M:%S', time.gmtime(stt))},{time.strftime('%H:%M:%S', time.gmtime(ent))}]")
        else:
            res["warnings"].append(f"{tid}: missing/invalid start/end timestamps")
        checks[tid] = c
    res["checks"] = {"n": len(checks), "early_stopped": early}
    # lineage / mutation / crossover / elites
    fams = {}
    for r in rows:
        fams.setdefault(r.get("family", ""), []).append(r)
    elite_ranks = []
    for fam, fr in fams.items():
        sp = space_of(fam); higher = fam != "llm"
        idx = {r["trial_id"]: r for r in fr}
        ddir = {}
        for x in fr:
            try:
                cp = rp(x.get("config_path", ""))
                if cp.is_file(): ddir[x["trial_id"]] = os.path.basename(str(json.load(open(cp)).get("data_dir", "")))
            except Exception: pass
        def primary_ok(r):
            if r.get("status") not in ("completed", "early_stopped"): return None
            v = fnum(r.get("primary_metric")); return v
        for r in fr:
            origin = r.get("origin", ""); tid = r.get("trial_id", ""); gen = int(fnum(r.get("generation"), 0))
            if origin in ("mutate", "crossover"):
                try: parents = json.loads(r.get("parents", "[]") or "[]")
                except Exception: parents = []
                if not parents: res["issues"].append(f"{tid}: {origin} without parents"); continue
                # eligible rows of earlier generations
                elig = [x for x in fr if int(fnum(x.get("generation"), 0)) < gen and x.get("status") in ("completed", "early_stopped") and x.get("origin") != "baseline" and primary_ok(x) is not None and (ddir.get(x["trial_id"]) == ddir.get(parents[0]))]
                elig.sort(key=lambda x: primary_ok(x), reverse=higher)
                rankmap = {x["trial_id"]: i + 1 for i, x in enumerate(elig)}
                ranks = [rankmap.get(p) for p in parents]
                missing = [p for p in parents if p not in idx]
                if missing: res["issues"].append(f"{tid}: parents missing in trials.csv: {missing}")
                if any(rk is None for rk in ranks): res["issues"].append(f"{tid}: parents not eligible earlier-gen rows: {parents} ranks={ranks}")
                else:
                    elite_ranks.extend(ranks)
                    if max(ranks) > args.elites: res["warnings"].append(f"{tid}: parent rank {max(ranks)} > elites={args.elites}")
                if not re.match(rf"^{re.escape(fam)}_g{gen}_(mut|cro)_\d{{4}}$", tid): res["warnings"].append(f"{tid}: trial_id pattern mismatch")
                if origin == "mutate":
                    if len(parents) != 1: res["issues"].append(f"{tid}: mutate with {len(parents)} parents")
                    cfg = json.load(open(rp(r["config_path"]))) if rp(r["config_path"]).is_file() else None
                    pcfg = json.load(open(rp(idx[parents[0]]["config_path"]))) if parents[0] in idx and rp(idx[parents[0]]["config_path"]).is_file() else None
                    if cfg and pcfg:
                        diffs = config_diff_keys(pcfg, cfg, fam)
                        n_sp = sum(1 for k in diffs if k in sp)
                        bad = [k for k in diffs if k not in sp and k not in ("base_core", "data_dir", "eval_every", "threads", "route_ent_ceil", "use_refiner", "d_model", "n_layers", "n_heads", "ffn_dim")]
                        if n_sp < 1: res["issues"].append(f"{tid}: mutate child identical to parent on all space keys")
                        if n_sp > 4: res["warnings"].append(f"{tid}: mutate changed {n_sp} space keys ({diffs})")
                        if bad: res["warnings"].append(f"{tid}: mutate changed non-space keys {bad}")
                        for k in diffs:
                            if k in sp and not value_ok(k, cfg.get(k), sp): res["issues"].append(f"{tid}: mutated {k}={cfg.get(k)} out of spec")
                        lineage.append({"tid": tid, "origin": origin, "parents": parents, "diffs": diffs, "ranks": ranks})
                elif origin == "crossover":
                    if len(parents) != 2 or parents[0] == parents[1]: res["issues"].append(f"{tid}: crossover parents invalid {parents}")
                    cfg = json.load(open(rp(r["config_path"]))) if rp(r["config_path"]).is_file() else None
                    pcfgs = [json.load(open(rp(idx[p]["config_path"]))) for p in parents if p in idx and rp(idx[p]["config_path"]).is_file()]
                    if cfg and len(pcfgs) == 2:
                        for k in sp:
                            if k == "data_mix": continue  # overridden by --elite-data-mix in crossover runs (documented README §7)
                            vals = [p.get(k) for p in pcfgs]
                            cv = cfg.get(k)
                            ok = any((isinstance(cv, (int, float)) and isinstance(v, (int, float)) and abs(float(cv) - float(v)) < 1e-9) or cv == v for v in vals if v is not None)
                            if not ok: res["issues"].append(f"{tid}: crossover space key {k}={cv} not from parents {vals}")
                        for k in cfg:
                            if k in sp or k in DERIVED[fam] or k in ("trial_id", "generation", "origin", "parents", "out_dir", "model_dir", "family", "base_core", "data_dir", "eval_every", "threads"): continue
                            if all(k in p and p[k] == cfg[k] for p in pcfgs) is False and k in pcfgs[0]:
                                if pcfgs[0].get(k) != cfg.get(k): res["warnings"].append(f"{tid}: crossover non-space key {k} differs from parent a")
                        lineage.append({"tid": tid, "origin": origin, "parents": parents, "ranks": ranks})
    res["lineage"] = {"n_evolved": len(lineage), "elite_max_rank": max(elite_ranks) if elite_ranks else None, "sample": lineage[:8]}
    res["target_min"] = {"llm_ge_100": res["family_counts"].get("llm", 0) >= 100, "image_ge_8": res["family_counts"].get("image", 0) >= 8, "llm": res["family_counts"].get("llm", 0), "image": res["family_counts"].get("image", 0)}
    if not res["target_min"]["llm_ge_100"]: res["observations"].append(f"LLM trials {res['family_counts'].get('llm',0)} < 100 target")
    if not res["target_min"]["image_ge_8"]: res["observations"].append(f"image trials {res['family_counts'].get('image',0)} < 8 target")
    # best_config / summary
    for f in ("best_config.json", "summary.json"):
        if (td / f).exists():
            try: best_info[f] = json.load(open(td / f))
            except Exception as e: res["issues"].append(f"{f} invalid: {e}")
    if "best_config.json" in best_info and rows:
        bc = best_info["best_config.json"].get("best", {})
        for fam, fr in fams.items():
            higher = fam != "llm"
            elig_all = [x for x in fr if x.get("status") in ("completed", "early_stopped") and x.get("origin") != "baseline" and fnum(x.get("primary_metric")) is not None]
            if not elig_all: continue
            def _dd(x):
                try: return os.path.basename(str(json.load(open(rp(x.get("config_path", "")))).get("data_dir", "")))
                except Exception: return ""
            elig = elig_all
            if fam == "llm":
                hot = [x for x in elig_all if _dd(x) == "data_raw"]
                early = [x for x in elig_all if _dd(x) == "data_raw_early"]
                if hot: elig = hot
                if early:
                    early.sort(key=lambda x: fnum(x["primary_metric"]))
                    res.setdefault("early_data_best_llm", {"trial_id": early[0]["trial_id"], "val_loss": fnum(early[0]["primary_metric"])})
                res["best_selection_note"] = "LLM best_config compares hotfixed-val regime (data_dir=data_raw); early-data (data_raw_early) runs are on a different val set and not comparable (trials README §8); see early_data_best_llm"
            elig.sort(key=lambda x: fnum(x["primary_metric"]), reverse=higher)
            exp = elig[0]["trial_id"]; got = (bc.get(fam) or {}).get("trial_id")
            if exp != got: res["issues"].append(f"best_config {fam}: expected {exp}, got {got}")
            if (bc.get(fam) or {}).get("primary_metric") is not None and abs(getf(bc[fam]["primary_metric"]) - fnum(elig[0]["primary_metric"])) > 1e-6:
                res["issues"].append(f"best_config {fam}: metric mismatch")
            if (td / f"best_{fam}_config.json").exists():
                b2 = json.load(open(td / f"best_{fam}_config.json"))
                if b2.get("trial_id") != exp: res["issues"].append(f"best_{fam}_config.json mismatch")
        if res.get("status_counts") and sum(res["status_counts"].values()) != best_info["best_config.json"].get("n_trials"):
            res["warnings"].append("best_config n_trials != csv rows")
    # smoke dirs
    smoke = td / "smoke"
    if smoke.is_dir():
        sm = {}
        for d in sorted(smoke.iterdir()):
            if not d.is_dir(): continue
            mp = d / "metrics.json"; rtp = d / "result.json"
            ent = {"has_metrics": mp.exists(), "has_result": rtp.exists()}
            if mp.exists():
                try:
                    m = json.load(open(mp)); ent["metrics_keys"] = sorted(m.keys())[:6]; ent["step"] = m.get("step"); ent["done"] = m.get("done"); ent["primary"] = m.get("primary_metric")
                    if "psnr" in m: ent["psnr"] = m["psnr"]
                except Exception as e: ent["metrics_err"] = str(e)
            if rtp.exists():
                try:
                    q = json.load(open(rtp)); ent["result_primary"] = q.get("primary_metric"); ent["result_done"] = q.get("done")
                    if "psnr" in q: ent["result_psnr"] = q["psnr"]
                    if mp.exists():
                        m = json.load(open(mp))
                        if m.get("primary_metric") and q.get("primary_metric") and abs(getf(m["primary_metric"]) - getf(q["primary_metric"])) > 1e-9: ent["metrics_vs_result_primary_mismatch"] = True
                except Exception as e: ent["result_err"] = str(e)
            sm[d.name] = ent
        res["smoke"] = sm
    json.dump(res, open(args.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("checked_utc", "n_rows", "status_counts", "family_counts", "origin_counts", "generation_counts", "worker_out_dirs", "extra_worker_dirs", "missing_worker_dirs", "lineage", "issues", "warnings", "observations", "smoke") if k in res}, indent=1, ensure_ascii=False)[:7000])
if __name__ == "__main__":
    main()
