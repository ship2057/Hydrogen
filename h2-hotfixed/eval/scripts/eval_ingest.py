#!/usr/bin/env python3
"""Ingest retrieval (memory-agent) and runtime (android-agent) artifacts into results/eval/.

Sources (read-only from other agents' scopes):
  * memory:  /ship-ai/Hydrogen/h2/results/memory/{eval_ingest_retrieval.csv, retrieval_accuracy.csv,
             latency.csv, compression_retrieval.csv, memory_audit_summary.json, README.md}
  * runtime: /ship-ai/Hydrogen/h2/results/runtime/** (android-agent; CSV/JSON artifacts)

Outputs under results/eval/:
  retrieval.csv (per-query rows; copied from eval_ingest_retrieval.csv),
  retrieval_accuracy.csv, retrieval_latency.csv, retrieval_compression.csv,
  retrieval_verified.csv (independent hit@k/MRR recomputed from per-query rows),
  retrieval_manifest.json (source paths + sha256 + consistency checks),
  runtime.csv (normalised runtime/latency/size rows or explicit UNRUN), runtime_manifest.json.

Nothing is fabricated: missing artifacts produce explicit UNRUN rows with expected paths.
"""
import argparse, csv, hashlib, json, shutil, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C

MEM_DIR = C.RESULTS_DIR / 'memory'
RT_DIR = C.RESULTS_DIR / 'runtime'


def sha(path):
    try:
        return C.sha256_file(path)
    except Exception:  # noqa: BLE001
        return None


def copy_if(path, dest, log):
    if path.exists() and path.stat().st_size > 0:
        shutil.copyfile(path, dest)
        log(f'[ingest] copied {path} -> {dest}')
        return True
    return False


def ingest_retrieval(out_dir, log=print):
    C.ensure_dirs()
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {'source_dir': str(MEM_DIR), 'files': {}, 'checks': {}, 'generated_at': C.now()}
    per_query = MEM_DIR / 'eval_ingest_retrieval.csv'
    have_pq = copy_if(per_query, out_dir / 'retrieval.csv', log)
    copy_if(MEM_DIR / 'retrieval_accuracy.csv', out_dir / 'retrieval_accuracy.csv', log)
    copy_if(MEM_DIR / 'latency.csv', out_dir / 'retrieval_latency.csv', log)
    copy_if(MEM_DIR / 'compression_retrieval.csv', out_dir / 'retrieval_compression.csv', log)
    copy_if(MEM_DIR / 'memory_audit_summary.json', out_dir / 'retrieval_audit_summary.json', log)
    mem_extras = {'symbol_hit.csv': 'retrieval_symbol_hit.csv', 'leakage_audit.json': 'retrieval_leakage_audit.json',
                  'leakage_audit.csv': 'retrieval_leakage_audit.csv', 'routing_accuracy.csv': 'retrieval_routing_accuracy.csv',
                  'parity_go_vs_python.csv': 'retrieval_parity_go_vs_python.csv', 'ablation_modes.csv': 'retrieval_ablation_modes.csv',
                  'compression_state.csv': 'retrieval_compression_state.csv', 'README.md': 'retrieval_memory_README.md',
                  'data_agent_memory_audit_summary.json': 'retrieval_data_agent_audit_summary.json',
                  'memory_audit_summary_all.json': 'retrieval_audit_summary_all.json',
                  'per_query_retrieval.csv': 'retrieval_per_query_memory.csv',
                  'teacher_qa.csv': 'retrieval_teacher_qa.csv', 'teacher_qa.json': 'retrieval_teacher_qa.json'}
    copied_mem = []
    for sn, dn in mem_extras.items():
        sp = MEM_DIR / sn
        if sp.exists() and sp.stat().st_size > 0:
            shutil.copyfile(sp, out_dir / dn)
            copied_mem.append(dn)
    manifest['extra_copied'] = copied_mem
    for p in [per_query, MEM_DIR / 'retrieval_accuracy.csv', MEM_DIR / 'latency.csv', MEM_DIR / 'compression_retrieval.csv', MEM_DIR / 'memory_audit_summary.json']:
        if p.exists():
            manifest['files'][p.name] = {'path': str(p), 'bytes': p.stat().st_size, 'sha256': sha(p)}
    if not have_pq:
        C.write_csv(out_dir / 'retrieval.csv', ['subset', 'qid', 'query', 'query_type', 'lang_hint', 'expected_doc_ids', 'retrieved_doc_ids', 'rank', 'hit1', 'hit3', 'hit5', 'mrr', 'latency_ms', 'runtime', 'index'],
                    [{'subset': '__unrun__', 'qid': '', 'runtime': '', 'index': '', 'note': f'UNRUN: {per_query} missing'}])
        manifest['status'] = 'UNRUN'
        manifest['note'] = f'memory-agent artifacts missing at {MEM_DIR}; expected eval_ingest_retrieval.csv'
        (out_dir / 'retrieval_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
        return manifest
    # independent verification from per-query rows
    rows = C.read_csv(out_dir / 'retrieval.csv')
    has_mode = any('mode' in r for r in rows)
    def key_of(r):
        return (r.get('subset', ''), r.get('runtime', ''), r.get('index', ''), (r.get('mode', '') if has_mode else ''))
    def agg(rs, subset, qtype, runtime, index, mode):
        ranks = []
        for r in rs:
            try:
                rank = int(float(r.get('rank', 0) or 0))
            except Exception:  # noqa: BLE001
                rank = 0
            ranks.append(rank)
        n = len(ranks)
        def hk(k):
            return round(sum(1 for x in ranks if 1 <= x <= k) / n, 4) if n else None
        mrr = round(sum((1.0 / x) for x in ranks if x >= 1) / n, 4) if n else None
        return {'subset': subset, 'query_type': qtype, 'runtime': runtime, 'index': index, 'mode': mode, 'n': n,
                'hit1': hk(1), 'hit3': hk(3), 'hit5': hk(5), 'hit10': hk(10), 'mrr': mrr,
                'source': 'recomputed_from_per_query_rows'}
    groups, allg = {}, {}
    for r in rows:
        groups.setdefault((r.get('subset', ''), r.get('query_type', ''), r.get('runtime', ''), r.get('index', ''), (r.get('mode', '') if has_mode else '')), []).append(r)
        allg.setdefault(key_of(r), []).append(r)
    ver = []
    for key, rs in sorted(groups.items()):
        ver.append(agg(rs, key[0], key[1], key[2], key[3], key[4]))
    for key, rs in sorted(allg.items()):
        ver.append(agg(rs, key[0], 'ALL', key[1], key[2], key[3]))
    C.write_csv(out_dir / 'retrieval_verified.csv', ['subset', 'query_type', 'runtime', 'index', 'mode', 'n', 'hit1', 'hit3', 'hit5', 'hit10', 'mrr', 'source'], ver)
    # consistency check vs memory-agent's retrieval_accuracy.csv (if present; supports hit@1/mrr@10 naming)
    acc_rows = C.read_csv(out_dir / 'retrieval_accuracy.csv')
    checks = []
    def afield(a, *names):
        for n in names:
            if a.get(n) not in (None, ''):
                return a.get(n)
            if a.get(n.replace('@', '')) not in (None, ''):
                return a.get(n.replace('@', ''))
            if a.get(n.replace('@', '') + '@10') not in (None, ''):
                return a.get(n.replace('@', '') + '@10')
        return None
    if acc_rows and ver:
        idx = {}
        for v in ver:
            idx.setdefault((v['subset'], v['query_type'], v['runtime'], v['index']), []).append(v)
        for a in acc_rows:
            k4 = (a.get('subset', ''), a.get('query_type', ''), a.get('runtime', ''), a.get('index', ''))
            mode_a = a.get('mode', '')
            cands = idx.get(k4, [])
            v = None; mode_note = ''
            if has_mode:
                v = next((x for x in cands if x.get('mode', '') == mode_a), None)
                mode_note = '' if v is not None else 'no row with matching mode'
            else:
                cands_auto = [x for x in cands if x.get('mode', '') in ('', 'auto')]
                if len(cands_auto) == 1:
                    v = cands_auto[0]
                elif len(cands) == 1:
                    v = cands[0]; mode_note = 'per-query rows lack mode; matched single candidate'
                elif cands:
                    mode_note = f'per-query rows lack mode and {len(cands)} mode candidates exist'
            if v is None:
                checks.append({'subset': k4[0], 'query_type': k4[1], 'runtime': k4[2], 'index': k4[3], 'mode': mode_a, 'status': 'unmatched', 'note': ('no matching per-query rows (runtime/index/mode absent from per-query ingest)' if not cands else (mode_note or 'no matching mode'))})
                continue
            diffs = {}; ok = True
            for f, names in (('hit1', ('hit@1', 'hit1')), ('hit3', ('hit@3', 'hit3')), ('hit5', ('hit@5', 'hit5')), ('hit10', ('hit@10', 'hit10')), ('mrr', ('mrr@10', 'mrr'))):
                av = afield(a, *names)
                if av not in (None, '') and v.get(f) is not None:
                    d = abs(float(av) - float(v[f]))
                    diffs[f] = round(d, 4)
                    if d > 5e-3:
                        ok = False
            checks.append({'subset': k4[0], 'query_type': k4[1], 'runtime': k4[2], 'index': k4[3], 'mode': mode_a, 'matched_mode': v.get('mode', ''), 'status': 'match' if ok else 'MISMATCH', 'diffs': diffs, 'note': mode_note})
    manifest['checks']['verified_vs_reported'] = checks
    manifest['checks']['n_queries'] = len(rows)
    manifest['checks']['has_mode'] = has_mode
    manifest['checks']['runtimes'] = sorted({r.get('runtime', '') for r in rows})
    manifest['checks']['subsets'] = sorted({r.get('subset', '') for r in rows})
    manifest['checks']['indexes'] = sorted({r.get('index', '') for r in rows})
    manifest['status'] = 'ok'
    (out_dir / 'retrieval_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    log(f'[ingest] retrieval: {len(rows)} per-query rows, {len(ver)} groups verified, {len(checks)} reported-row checks')
    return manifest


def ingest_runtime(out_dir, log=print):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {'source_dir': str(RT_DIR), 'files': {}, 'generated_at': C.now(), 'status': 'UNRUN'}
    if not RT_DIR.exists():
        C.write_csv(out_dir / 'runtime.csv', ['artifact', 'category', 'bytes', 'latency_ms_p50', 'latency_ms_p95', 'rss_kb', 'status', 'source', 'note'],
                    [{'artifact': '__unrun__', 'category': 'runtime', 'status': 'UNRUN', 'note': f'{RT_DIR} missing'}])
        (out_dir / 'runtime_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
        return manifest
    files = sorted([p for p in RT_DIR.rglob('*') if p.is_file()])
    for p in files:
        manifest['files'][str(p.relative_to(RT_DIR))] = {'bytes': p.stat().st_size, 'sha256': sha(p)}
    # look for a ready runtime summary CSV (android-agent artifact); adapt on inspection
    candidates = [RT_DIR / 'runtime_summary.csv', RT_DIR / 'summary.csv', RT_DIR / 'runtime.csv', RT_DIR / 'latency.csv']
    src = next((p for p in candidates if p.exists() and p.stat().st_size > 0), None)
    extras = {'parity_summary.csv': 'parity.csv', 'parity_summary.json': 'parity_summary.json', 'parity_tokens.jsonl': 'parity_tokens.jsonl',
              'search_summary.json': 'runtime_search_summary.json', 'search_queries.csv': 'runtime_search_queries.csv',
              'image_dispatch_summary.json': 'image_dispatch_summary.json'}
    copied_extra = []
    for srcname, dstname in extras.items():
        sp = RT_DIR / srcname
        if sp.exists() and sp.stat().st_size > 0:
            shutil.copyfile(sp, out_dir / dstname)
            copied_extra.append(dstname)
    manifest['extra_copied'] = copied_extra
    if (RT_DIR / 'parity_summary.csv').exists():
        manifest['parity_rows'] = len(C.read_csv(RT_DIR / 'parity_summary.csv'))
    if (RT_DIR / 'search_summary.json').exists():
        manifest['search_summary'] = str(out_dir / 'runtime_search_summary.json')
    if (RT_DIR / 'image_dispatch_summary.json').exists():
        manifest['image_dispatch_summary'] = str(out_dir / 'image_dispatch_summary.json')
    if src is not None:
        shutil.copyfile(src, out_dir / 'runtime.csv')
        manifest['status'] = 'ok'
        manifest['source_csv'] = str(src)
        manifest['note'] = 'copied android-agent runtime summary; parity/search/image-dispatch artifacts copied alongside; see runtime_manifest.json'
        log(f'[ingest] runtime: copied {src} ({src.stat().st_size} B); extras={copied_extra}')
    else:
        # no standard summary yet: list discovered files and emit explicit UNRUN summary row
        inv = [{'artifact': str(p.relative_to(RT_DIR)), 'category': 'raw_evidence', 'bytes': p.stat().st_size, 'status': 'raw_only', 'source': str(p), 'note': 'no runtime summary CSV found yet; raw artifact inventoried'} for p in files[:80]]
        inv.append({'artifact': '__unrun__', 'category': 'runtime_summary', 'status': 'UNRUN', 'source': str(RT_DIR), 'note': f'no runtime_summary.csv/summary.csv/latency.csv under {RT_DIR}; {len(files)} raw files inventoried'})
        C.write_csv(out_dir / 'runtime.csv', ['artifact', 'category', 'bytes', 'latency_ms_p50', 'latency_ms_p95', 'rss_kb', 'status', 'source', 'note'], inv)
        manifest['status'] = 'UNRUN'
        manifest['note'] = 'no runtime summary CSV under results/runtime/**; raw inventory recorded'
        log(f'[ingest] runtime: no summary CSV; {len(files)} raw files inventoried (UNRUN for runtime metrics)')
    (out_dir / 'runtime_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default=str(C.EVAL_OUT))
    args = ap.parse_args()
    C.ensure_dirs()
    ingest_retrieval(args.out_dir)
    ingest_runtime(args.out_dir)
    return 0


if __name__ == '__main__':
    sys.exit(main())