#!/usr/bin/env python3
"""Convert H5-S v2 official export (weights.bin + manifest.json) -> H5S2 bundle."""
import json, struct, sys, os
import numpy as np
man_path, bin_path, out_bin = sys.argv[1:4]
man = json.load(open(man_path)); raw = open(bin_path, 'rb').read(); ts = man['tensors']
with open(out_bin, 'wb') as f:
    f.write(b'H5S2'); f.write(struct.pack('<iii', 1, len(ts), 0))
    for t in ts:
        nb = t['name'].encode(); f.write(struct.pack('<i', len(nb))); f.write(nb)
        shp = t['shape']; f.write(struct.pack('<i', len(shp)))
        for d in shp: f.write(struct.pack('<i', int(d)))
        cnt = int(t.get('count', np.prod(shp))); off = int(t.get('offset_floats', 0)) * 4
        arr = np.frombuffer(raw, dtype='<f4', count=cnt, offset=off)
        f.write(struct.pack('<i', cnt)); f.write(arr.tobytes())
print('wrote', out_bin, os.path.getsize(out_bin), 'tensors', len(ts))
