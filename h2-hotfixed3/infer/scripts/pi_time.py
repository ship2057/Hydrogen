#!/usr/bin/env python3
# Measure wall time (ms) and peak RSS (KB) of a child command; prints child stdout, diagnostics to stderr.
import subprocess, sys, time, resource, json
cmd = sys.argv[1:]
t0 = time.time()
p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
wall = (time.time() - t0) * 1000.0
ru = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
sys.stdout.buffer.write(p.stdout)
if p.stderr:
    sys.stderr.buffer.write(p.stderr)
sys.stderr.write("\nPI_TIME_JSON " + json.dumps({"wall_ms": round(wall, 2), "maxrss_kb": int(ru), "exit": p.returncode}) + "\n")
sys.exit(p.returncode)
