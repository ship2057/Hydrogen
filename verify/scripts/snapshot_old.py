#!/usr/bin/env python3
# Snapshot all old workspace artifacts (everything except hydrogen_h1/) with sha256.
import hashlib, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
ROOT = '/home/ship-2057/dsh-space/tai'
OUT = os.path.join(ROOT, 'hydrogen_h1/verify/old_snapshot')
os.makedirs(OUT, exist_ok=True)
entries = []
for name in sorted(os.listdir(ROOT)):
    if name == 'hydrogen_h1':
        continue
    p = os.path.join(ROOT, name)
    if os.path.islink(p):
        entries.append((name, p, 'symlink', os.lstat(p).st_size, os.lstat(p).st_mtime, os.readlink(p)))
    elif os.path.isdir(p):
        for dp, dns, fns in os.walk(p):
            dns.sort(); fns.sort()
            for fn in fns:
                fp = os.path.join(dp, fn)
                rel = os.path.relpath(fp, ROOT)
                st = os.lstat(fp)
                if os.path.islink(fp):
                    entries.append((rel, fp, 'symlink', st.st_size, st.st_mtime, os.readlink(fp)))
                elif os.path.isfile(fp):
                    entries.append((rel, fp, 'file', st.st_size, st.st_mtime, ''))
                else:
                    entries.append((rel, fp, 'other', st.st_size, st.st_mtime, ''))
    else:
        st = os.lstat(p)
        entries.append((name, p, 'file', st.st_size, st.st_mtime, ''))
def sha(item):
    rel, fp, kind, size, mtime, extra = item
    if kind != 'file':
        return (rel, '', extra)
    h = hashlib.sha256()
    with open(fp, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return (rel, h.hexdigest(), '')
t0 = time.time()
with ThreadPoolExecutor(max_workers=8) as ex:
    hashes = list(ex.map(sha, entries))
rows = []
for (rel, fp, kind, size, mtime, extra), (_, digest, ex2) in zip(entries, hashes):
    rows.append((rel, kind, size, f'{mtime:.6f}', digest, ex2))
rows.sort(key=lambda r: r[0])
with open(os.path.join(OUT, 'pre.tsv'), 'w') as f:
    f.write('path\tkind\tsize\tmtime_epoch\tsha256\textra\n')
    for r in rows:
        f.write('\t'.join(str(x) for x in r) + '\n')
meta = {
    'root': ROOT,
    'captured_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t0)),
    'captured_epoch': t0,
    'elapsed_sec': round(time.time() - t0, 2),
    'file_count': sum(1 for r in rows if r[1] == 'file'),
    'symlink_count': sum(1 for r in rows if r[1] == 'symlink'),
    'other_count': sum(1 for r in rows if r[1] not in ('file','symlink')),
    'total_bytes': sum(r[2] for r in rows if r[1] == 'file'),
    'top_level_entries': sorted(n for n in os.listdir(ROOT) if n != 'hydrogen_h1'),
    'excluded': ['hydrogen_h1'],
    'note': 'Everything under workspace root except hydrogen_h1/ (includes tesseract_img/** and all old top-level files/dirs).',
}
with open(os.path.join(OUT, 'meta.json'), 'w') as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)
print(json.dumps(meta, indent=2, ensure_ascii=False))