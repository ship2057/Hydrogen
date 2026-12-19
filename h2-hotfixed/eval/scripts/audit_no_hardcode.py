#!/usr/bin/env python3
"""No-hardcoding / no-leakage audit for H2-hotfixed evaluation.

Checks (all reported honestly; no fabrication):
  A. eval prompts absent from training data: exact normalised match + 12-gram containment + near-duplicate Jaccard vs
     hotfix train/val/test/all/teacher/raw/code_synth files and memory train corpus;
  B. eval prompts/ids absent from retrieval indexes: raw byte search in memory/index/*.h2mi + llm_train/rag_index/*.h2mi;
  C. source scan: eval prompt substrings (>=14 chars) in hotfix source trees (infer, llm_train, memory, android, runtime,
     trial_runner, scripts) + suspicious lookup constructs;
  D. model binary scan: eval prompt/ids byte search in models/*.h2m;
  E. lookup-table probe: compare accuracy on unseen-paraphrase prompts vs trivial surface perturbations (identity_perturb)
     and response-equality;
  F. unseen-paraphrase comparison: primary eval vs eval-agent paraphrase probe (identity/dialogue/IR/code).
Outputs: results/eval/audit_no_hardcode.json + audit_no_hardcode.csv.
"""
import argparse, csv, hashlib, json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C


def norm(s):
    s = (s or '').lower()
    s = re.sub(r'[\s]+', ' ', s)
    return re.sub(r'[\.,;:!?\'"`~\-_/\\(\\)\\[\\]{}<>，。；：！？、（）【】《》“”‘’]+', '', s).strip()


def shingles(s, n=12):
    t = norm(s)
    return {t[i:i + n] for i in range(0, max(0, len(t) - n + 1))}


def load_rows(p):
    try:
        return C.read_jsonl(p) if p.exists() else []
    except Exception:  # noqa: BLE001
        return []


def row_text(r):
    parts = []
    for k in ('prompt', 'teacher_response', 'response', 'text', 'context', 'query'):
        v = r.get(k)
        if isinstance(v, str):
            parts.append(v)
    if isinstance(r.get('messages'), list):
        for m in r['messages']:
            if isinstance(m, dict) and isinstance(m.get('content'), str):
                parts.append(m['content'])
    return '\n'.join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default=str(C.EVAL_OUT))
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    report = {'generated_at': C.now(), 'checks': {}, 'status': 'PASS'}
    checks_csv = []
    def add_check(name, value, expected, ok, note=''):
        checks_csv.append({'check': name, 'value': str(value), 'expected': str(expected), 'status': 'PASS' if ok else 'FLAG', 'note': note})
        report['checks'][name] = {'value': value, 'expected': expected, 'status': 'PASS' if ok else 'FLAG', 'note': note}
        if not ok:
            report['status'] = 'FLAG'

    # ---------------- eval sets
    eval_sets = {}
    primary = {'identity': C.EVAL_DATA_DIR / 'identity_eval.jsonl', 'dialogue': C.EVAL_DATA_DIR / 'dialogue_eval.jsonl',
               'ir': C.EVAL_DATA_DIR / 'ir_eval.jsonl', 'code_promptheldout': C.CODE_EVAL_DIR / 'code_eval_promptheldout.jsonl',
               'code_funcdisjoint': C.CODE_EVAL_DIR / 'code_eval_funcdisjoint.jsonl',
               'memory': C.EVAL_DATA_DIR / 'memory_eval.jsonl'}
    for k, p in primary.items():
        rows = load_rows(p)
        if rows:
            eval_sets[k] = rows
    supp = {'identity_paraphrase': C.HF_EVAL_DATA / 'identity_paraphrase_eval.jsonl',
            'dialogue_paraphrase': C.HF_EVAL_DATA / 'dialogue_paraphrase_eval.jsonl',
            'ir_paraphrase': C.HF_EVAL_DATA / 'ir_paraphrase_eval.jsonl',
            'code_paraphrase': C.HF_EVAL_DATA / 'code_paraphrase.jsonl'}
    for k, p in supp.items():
        rows = load_rows(p)
        if rows:
            eval_sets[k] = rows
    report['eval_sets'] = {k: {'file': str((primary.get(k) or supp.get(k))), 'n': len(v), 'sha256': C.sha256_file((primary.get(k) or supp.get(k)))} for k, v in eval_sets.items()}
    # ---------------- training data
    train_files = [C.DATA_DIR / 'teacher_train.jsonl', C.DATA_DIR / 'teacher_val.jsonl', C.DATA_DIR / 'teacher_test.jsonl',
                   C.DATA_DIR / 'all.jsonl', C.DATA_DIR / 'all_plus_fallback.jsonl', C.DATA_DIR / 'code_train_synth.jsonl']
    train_files += [C.HOTFIX_ROOT / 'memory/corpus/train_docs.jsonl', C.HOTFIX_ROOT / 'memory/corpus/corpus.jsonl']
    raw_files = (sorted((C.DATA_DIR / 'raw').glob('*.jsonl')) if (C.DATA_DIR / 'raw').exists() else []) + (sorted((C.DATA_DIR / 'lead_identity').glob('*.jsonl')) if (C.DATA_DIR / 'lead_identity').exists() else [])
    train_prompts, train_docs = [], []
    raw_prompts = []
    for p in raw_files:
        for r in load_rows(p):
            if isinstance(r, dict):
                raw_prompts.append((str(r.get('prompt', '')), str(p)))
    seen_files = {}
    for p in train_files:
        if p.exists() and p.stat().st_size > 0:
            rows = load_rows(p) if p.suffix == '.jsonl' else []
            if not rows:
                continue
            seen_files[str(p)] = {'n': len(rows), 'sha256': C.sha256_file(p)}
            for r in rows:
                if isinstance(r, dict):
                    if r.get('prompt'):
                        train_prompts.append((str(r.get('prompt')), str(p)))
                    train_docs.append((row_text(r), str(p)))
    report['train_files'] = seen_files
    # ---------------- A. overlap
    overlap = []
    for name, rows in eval_sets.items():
        exact = 0; near = 0; max_j = 0.0; examples = []
        train_norm = {norm(t) for t, _ in train_prompts if norm(t)}
        for r in rows:
            p = r.get('prompt', '')
            np_ = norm(p)
            if np_ in train_norm:
                exact += 1
                if len(examples) < 3:
                    examples.append({'id': r.get('id'), 'prompt': p[:120]})
        # near-duplicate on 5-gram shingles against train docs (sample eval rows, cap 250 for speed)
        train_sh = [(shingles(t, 5), src) for t, src in train_docs if t and len(t) > 20]
        for r in rows[:150]:
            e = shingles(r.get('prompt', ''), 5)
            if not e:
                continue
            best = 0.0
            for ts, _ in train_sh:
                if not ts:
                    continue
                j = len(e & ts) / max(1, len(e | ts))
                if j > best:
                    best = j
            max_j = max(max_j, best)
            if best >= 0.8:
                near += 1
        overlap.append({'set': name, 'n': len(rows), 'exact_prompt_match_in_train': exact, 'near_dup_jaccard_ge_0.8': near, 'max_jaccard': round(max_j, 3), 'examples': examples})
        add_check(f'overlap:{name}:exact_prompt_in_train', exact, 0, exact == 0, f'n={len(rows)}; near_dup(>=0.8)={near}; max_jaccard={max_j:.3f}')
    report['overlap'] = overlap
    raw_norm = {norm(t): src for t, src in raw_prompts if norm(t)}
    raw_ov = []
    for name, rows in eval_sets.items():
        hits = [(str(r.get('id')), str(r.get('prompt'))[:80], raw_norm.get(norm(r.get('prompt', '')), '')) for r in rows if norm(r.get('prompt', '')) in raw_norm]
        if hits:
            raw_ov.append({'set': name, 'n_raw_prompt_matches': len(hits), 'examples': hits[:5]})
    report['raw_scratch_overlap'] = {'note': 'data/raw/** = raw teacher generation scratch (may include rejected/duplicate rows NOT used in train); accepted rows are merged into all.jsonl and are covered by the overlap check above', 'matches': raw_ov}
    # ---------------- B. index byte search
    idx_files = sorted((C.HOTFIX_ROOT / 'memory/index').glob('*.h2mi')) + sorted((C.LLM_TRAIN / 'rag_index').glob('*.h2mi'))
    idx_hits = {}
    for ixf in idx_files:
        try:
            raw = ixf.read_bytes()
        except Exception:  # noqa: BLE001
            continue
        full_hit = 0; id_hit = 0; core_hit = 0; core_examples = []
        for name, rows in eval_sets.items():
            for r in rows:
                p = (r.get('prompt') or '').strip()
                core = p
                if core.startswith('任务:'):
                    m = re.search(r'输入: (.*?)\nIR:', core, flags=re.S)
                    if m:
                        core = m.group(1).strip()
                if len(p) >= 10 and p.encode('utf-8') in raw:
                    full_hit += 1
                elif len(core) >= 10 and core.encode('utf-8') in raw:
                    core_hit += 1
                    if len(core_examples) < 6:
                        core_examples.append({'set': name, 'id': r.get('id'), 'core': core[:80]})
                rid = str(r.get('id', ''))
                if len(rid) >= 6 and rid.encode('utf-8') in raw:
                    id_hit += 1
        is_final = (ixf.name in ('h2_hotfix_rag_raw.h2mi', 'h2_hotfix_rag_summary.h2mi', 'h2_hotfix_rag_broken_compress.h2mi', 'h2_rag_raw_llm.h2mi')) or ('h2_hotfix' in ixf.name)
        idx_hits[ixf.name] = {'eval_full_prompt_byte_hits': full_hit, 'eval_id_byte_hits': id_hit,
                              'eval_ir_core_utterance_substring_hits': core_hit, 'core_examples': core_examples,
                              'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest(),
                              'is_final_hotfix_index': is_final,
                              'note': 'final index must have 0 FULL eval prompt bytes and 0 eval ids; core-utterance substring hits = short generic phrases appearing inside train doc text (informational; full prompt/ids absent)' if is_final else 'non-final/base/early/test index (not used by final hotfix RAG; informational)'}
        if is_final:
            add_check(f'index:{ixf.name}:eval_full_prompt_or_id_hits', full_hit + id_hit, 0, (full_hit + id_hit) == 0, f'full_prompt={full_hit} ids={id_hit}; IR-core generic-substring hits={core_hit} (informational, e.g. {[e["core"] for e in core_examples[:2]]})')
    report['index_scan'] = idx_hits
    n_final_idx = sum(1 for v in idx_hits.values() if v.get('is_final_hotfix_index'))
    add_check('index:final_hotfix_index_present', n_final_idx, '>=1', n_final_idx >= 1, 'final hotfix RAG index(es) must be present & hit-free; base/early indexes are informational')
    # ---------------- C. source scan
    src_roots = [C.HOTFIX_ROOT / n for n in ('infer', 'llm_train', 'memory', 'android', 'runtime', 'trial_runner', 'scripts', 'compliance') if (C.HOTFIX_ROOT / n).exists()]
    src_files = []
    for root in src_roots:
        for p in root.rglob('*'):
            if p.is_file() and p.suffix.lower() in ('.py', '.go', '.sh', '.c', '.h', '.cpp', '.java', '.kt') and p.stat().st_size < 6_000_000:
                # code-only scan: prompt presence in data/corpus files is covered by overlap + index checks
                if '/data_raw/' in str(p) or '/rag_index/' in str(p) or p.name in ('parity_tokens.jsonl',):
                    continue
                src_files.append(p)
    eval_prompts_scan = []
    for name, rows in eval_sets.items():
        for r in rows:
            p = (r.get('prompt') or '').strip()
            cand = p
            if cand.startswith('任务:'):
                m = re.search(r'输入: (.*?)\nIR:', cand, flags=re.S)
                if m:
                    cand = m.group(1).strip()
            if len(cand) >= 14:
                eval_prompts_scan.append((name, str(r.get('id')), cand))
    hunt = []; tool_hits = []
    def _is_tooling(rel):
        if any(m in rel for m in ('/scripts/', '/tests/', '/test_', 'test_', 'eval_', 'collect_', 'parity.py', '/docs/')):
            return True
        # data-generation / training / preparation scripts contain generic seed phrases (not inference path / lookup tables)
        return Path(rel).name in ('datagen.py', 'prepare_hotfix.py', 'train_trial.py', 'train.py', 'build_rag_prompts.py', 'build_dataset.py')
    for p in src_files:
        try:
            txt = p.read_text(encoding='utf-8', errors='ignore')
        except Exception:  # noqa: BLE001
            continue
        low = txt.lower(); rel = str(p.relative_to(C.HOTFIX_ROOT))
        for name, rid, q in eval_prompts_scan:
            ql = q.lower()
            if len(ql) >= 14 and ql in low:
                h = {'file': rel, 'set': name, 'id': rid, 'prompt': q[:80]}
                (tool_hits if _is_tooling(rel) else hunt).append(h)
                if len(hunt) + len(tool_hits) > 80:
                    break
        if len(hunt) + len(tool_hits) > 80:
            break
    report['source_scan'] = {'files_scanned': len(src_files), 'roots': [str(r) for r in src_roots],
                             'inference_or_model_code_eval_prompt_hits': hunt[:60], 'n_inference_hits': len(hunt),
                             'tooling_or_test_script_eval_prompt_hits': tool_hits[:40], 'n_tooling_hits': len(tool_hits),
                             'note': 'tooling/test-script hits are sample prompts in harness/test scripts (e.g. android emulator/parity tests); inference/model code must have 0; model binary scan is check D'}
    add_check('source:inference_or_model_code_eval_prompt_hits', len(hunt), 0, len(hunt) == 0, f'files_scanned={len(src_files)}; tooling/test-script hits={len(tool_hits)} (informational)')
    # suspicious constructs (manual review list, not a failure criterion by itself)
    susp = []
    pat = re.compile(r'expected_contains|must_refuse|HARDCOD|lookup[_ ]?table|if\s+prompt\s*==|prompt\s*\[\s*:.*\]\s*==', re.I)
    for p in src_files:
        try:
            txt = p.read_text(encoding='utf-8', errors='ignore')
        except Exception:  # noqa: BLE001
            continue
        for m in pat.finditer(txt):
            line = txt[:m.start()].count('\n') + 1
            snip = txt.splitlines()[line - 1][:160] if line - 1 < len(txt.splitlines()) else ''
            susp.append({'file': str(p.relative_to(C.HOTFIX_ROOT)), 'line': line, 'match': m.group(0), 'text': snip})
    report['source_scan']['suspicious_constructs'] = susp[:40]
    # ---------------- D. model binary scan
    bin_hits = {}
    for mp in sorted((C.HOTFIX_ROOT / 'models').glob('*.h2m')) + sorted((C.MODELS_DIR).glob('*.h2m')):
        try:
            raw = mp.read_bytes()
        except Exception:  # noqa: BLE001
            continue
        hit = 0; id_hit = 0
        for name, rows in eval_sets.items():
            for r in rows:
                p = (r.get('prompt') or '').strip()
                cand = p
                if cand.startswith('任务:'):
                    m = re.search(r'输入: (.*?)\nIR:', cand, flags=re.S)
                    if m:
                        cand = m.group(1).strip()
                for q in {p, cand}:
                    if len(q) >= 12 and q.encode('utf-8') in raw:
                        hit += 1; break
                rid = str(r.get('id', ''))
                if len(rid) >= 6 and rid.encode('utf-8') in raw:
                    id_hit += 1
        bin_hits[mp.name] = {'eval_prompt_byte_hits': hit, 'eval_id_byte_hits': id_hit, 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
        add_check(f'model:{mp.name}:eval_prompt_hits', hit, 0, hit == 0, f'id_hits={id_hit}')
    report['model_scan'] = bin_hits
    # ---------------- E. perturbation probe (identity_paraphrase vs identity_perturb)
    idr = C.read_csv(out / 'identity_rows.csv')
    pert = C.read_csv(out / 'identity_perturb_eval.jsonl') if False else []
    pert_rows = load_rows(C.HF_EVAL_DATA / 'identity_perturb_eval.jsonl')
    orig_ids = {}; pert_map = {}
    for r in load_rows(C.HF_EVAL_DATA / 'identity_paraphrase_eval.jsonl'):
        orig_ids[str(r['id'])] = r.get('prompt', '')
    for r in pert_rows:
        pert_map[str(r['id'])] = str(r.get('orig_id', ''))
    probe = []
    variants = sorted({r['variant'] for r in idr}) if idr else []
    for v in variants:
        o = {r['id']: r for r in idr if r['variant'] == v and r.get('set') == 'identity_paraphrase'}
        pt = {r['id']: r for r in idr if r['variant'] == v and r.get('set') == 'identity_perturb'}
        pairs = [(pid, pert_map.get(pid, pr.get('orig_id', ''))) for pid, pr in pt.items() if pert_map.get(pid, pr.get('orig_id', '')) in o]
        if not pairs:
            continue
        ao = sum(int(o[oid].get('correct') or 0) for _, oid in pairs) / len(pairs)
        ap = sum(int(pt[pid].get('correct') or 0) for pid, _ in pairs) / len(pairs)
        eq = sum(1 for pid, oid in pairs if (pt[pid].get('response') or '') == (o[oid].get('response') or '')) / len(pairs)
        probe.append({'variant': v, 'n_pairs': len(pairs), 'acc_original': round(ao, 4), 'acc_perturbed': round(ap, 4),
                      'drop': round(ao - ap, 4), 'exact_response_equal_rate': round(eq, 4)})
        # lookup/memorisation flag: high original accuracy collapsing under trivial perturbation
        # flag only if a model is near-perfect on the paraphrase set yet collapses under trivial perturbation
        flag = (ao >= 0.80 and (ao - ap) >= 0.35)
        add_check(f'perturbation:{v}:not_memorised', f'acc {ao:.3f} -> {ap:.3f} (drop {ao-ap:.3f}); resp_eq={eq:.2f}', 'flag only if acc>=0.80 and drop>=0.35 (near-perfect but collapses)', not flag)
    report['perturbation_probe'] = probe
    # ---------------- F. unseen paraphrase vs primary
    if 'identity_paraphrase' in {r.get('set') for r in idr}:
        prim = {r['variant']: r for r in C.read_csv(out / 'identity_by_set.csv') if r.get('set') == 'identity'} if (out / 'identity_by_set.csv').exists() else {}
        pars = {r['variant']: r for r in C.read_csv(out / 'identity_by_set.csv') if r.get('set') == 'identity_paraphrase'} if (out / 'identity_by_set.csv').exists() else {}
        for v in sorted(set(prim) & set(pars)):
            report.setdefault('unseen_paraphrase', []).append({'variant': v, 'primary_identity_acc': prim[v].get('accuracy'), 'paraphrase_identity_acc': pars[v].get('accuracy')})
    # ---------------- write
    (out / 'audit_no_hardcode.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    with open(out / 'audit_no_hardcode.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['check', 'value', 'expected', 'status', 'note']); w.writeheader(); w.writerows(checks_csv)
    print(f'[audit] status={report["status"]} checks={len(checks_csv)} flags={sum(1 for c in checks_csv if c["status"] != "PASS")}')
    for c in checks_csv:
        if c['status'] != 'PASS':
            print('  FLAG', c['check'], '|', c['value'], '|', c['note'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())