#!/usr/bin/env python3
# End-of-run integrity check: compare current old workspace vs pre.tsv snapshot.
import hashlib, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
ROOT = '/home/ship-2057/dsh-space/tai'
SNAP = os.path.join(ROOT, 'hydrogen_h1/verify/old_snapshot/pre.tsv')
OUT = os.path.join(ROOT, 'hydrogen_h1/verify/out')
os.makedirs(OUT, exist_ok=True)
pre = {}
with open(SNAP) as f:
    hdr = f.readline().rstrip('\n').split('\t')
    for line in f:
        p = line.rstrip('\n').split('\t')
        pre[p[0]] = p
def sha(fp):
    h = hashlib.sha256()
    with open(fp, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()
cur = {}
for name in sorted(os.listdir(ROOT)):
    if name == 'hydrogen_h1':
        continue
    p = os.path.join(ROOT, name)
    if os.path.islink(p):
        cur[name] = ('symlink', os.lstat(p).st_size, '', os.readlink(p)); continue
    if os.path.isdir(p):
        for dp, dns, fns in os.walk(p):
            dns.sort(); fns.sort()
            for fn in fns:
                fp = os.path.join(dp, fn); rel = os.path.relpath(fp, ROOT)
                st = os.lstat(fp)
                if os.path.islink(fp): cur[rel] = ('symlink', st.st_size, '', os.readlink(fp))
                elif os.path.isfile(fp): cur[rel] = ('file', st.st_size, None, '')
    else:
        st = os.lstat(p); cur[name] = ('file', st.st_size, None, '')
files = [k for k, v in cur.items() if v[0] == 'file']
with ThreadPoolExecutor(max_workers=8) as ex:
    hs = list(ex.map(lambda k: sha(os.path.join(ROOT, k)), files))
for k, h in zip(files, hs):
    cur[k] = ('file', cur[k][1], h, '')
changed, removed, added = [], [], []
for k, pv in pre.items():
    if k not in cur:
        removed.append(k); continue
    cv = cur[k]
    if pv[1] != cv[0] or str(pv[2]) != str(cv[1]) or pv[4] != cv[2] or pv[5] != cv[3]:
        changed.append({'path': k, 'pre': {'kind': pv[1], 'size': pv[2], 'sha256': pv[4]}, 'now': {'kind': cv[0], 'size': cv[1], 'sha256': cv[2]}})
for k in cur:
    if k not in pre:
        added.append(k)
img_pre = [k for k in pre if k.startswith('tesseract_img/')]
img_changed = [c for c in changed if c['path'].startswith('tesseract_img/')]
img_removed = [r for r in removed if r.startswith('tesseract_img/')]
img_added = [a for a in added if a.startswith('tesseract_img/')]
res = {
    'checked_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    'pre_file_count': len(pre),
    'current_file_count': len(cur),
    'changed_count': len(changed),
    'removed_count': len(removed),
    'added_count': len(added),
    'tesseract_img_pre_count': len(img_pre),
    'tesseract_img_changed': len(img_changed),
    'tesseract_img_removed': len(img_removed),
    'tesseract_img_added': len(img_added),
    'changed': changed, 'removed': removed, 'added': added,
}
with open(os.path.join(OUT, 'old_integrity.json'), 'w') as f:
    json.dump(res, f, indent=2, ensure_ascii=False)
print(json.dumps({k: v for k, v in res.items() if isinstance(v, (int, str))}, indent=2))
if changed: print('CHANGED sample:', changed[:5])
if removed: print('REMOVED sample:', removed[:5])
if added: print('ADDED sample:', added[:10])