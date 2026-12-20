#!/usr/bin/env python3
"""Convert H5-R v2 official export (weights.bin + manifest.json) -> H5R2 bundle + itos.txt."""
import json, struct, sys, os
import numpy as np
man_path, bin_path, out_bin, out_itos = sys.argv[1:5]
man = json.load(open(man_path)); raw = open(bin_path, 'rb').read(); ts = man['tensors']
with open(out_bin, 'wb') as f:
    f.write(b'H5R2'); f.write(struct.pack('<iii', 1, len(ts), 0))
    for t in ts:
        nb = t['name'].encode(); f.write(struct.pack('<i', len(nb))); f.write(nb)
        shp = t['shape']; f.write(struct.pack('<i', len(shp)))
        for d in shp: f.write(struct.pack('<i', int(d)))
        cnt = int(np.prod(shp)); off = int(t.get('offset', t.get('offset_floats', 0)))
        if off + cnt * 4 > len(raw): off = int(t.get('offset_floats', off))
        arr = np.frombuffer(raw, dtype='<f4', count=cnt, offset=off)
        f.write(struct.pack('<i', cnt)); f.write(arr.tobytes())
itos = man.get('src_itos') or man.get('itos')
open(out_itos, 'w').write('\n'.join(itos))
print('wrote', out_bin, os.path.getsize(out_bin), 'tensors', len(ts), 'src_itos', len(itos))
