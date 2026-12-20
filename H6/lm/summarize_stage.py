#!/usr/bin/env python3
import json, os, statistics, sys
BASE=os.environ.get("H6LM_DIR", "/home/ship-2057/项目-未知/Hydrogen/H6/lm")
def load(p):
    with open(p) as f: return json.load(f)
def meanstd(xs):
    return {"mean": statistics.mean(xs), "std": statistics.pstdev(xs), "n": len(xs), "values": xs}
def collect(pattern, key="bits_per_byte"):
    vals=[]; times=[]; params=[]
    for p in pattern:
        if not os.path.exists(p): continue
        x=load(p); v=x.get("val", x); vals.append(v.get(key)); times.append(x.get("elapsed_s")); params.append(x.get("params"))
    return {"bits_per_byte": meanstd(vals) if vals else None, "elapsed_s": meanstd(times) if times else None, "params": params}
def main():
    out={}
    # stage0 3 seeds
    h6=[f"{BASE}/stage0/h6_{s}/results/metrics.json" for s in (20261220,20261221,20261222)]
    tf=[f"{BASE}/stage0/tf_{s}/results/baseline_transformer.json" for s in (20261220,20261221,20261222)]
    gru=[f"{BASE}/stage0/gru_{s}/results/baseline_gru.json" for s in (20261220,20261221,20261222)]
    out["stage0"]={k: collect(v) for k,v in {"h6":h6,"transformer":tf,"gru":gru}.items()}
    # stage1 full and scale
    out["stage1"]={
      "full_h6_395k": collect([f"{BASE}/stage1/full_h6_395k/results/metrics.json"]),
      "full_tf_380k": collect([f"{BASE}/stage1/full_tf_380k/results/baseline_transformer.json"]),
      "d256_h6_1400k": collect([f"{BASE}/stage1/d256_h6_1400k/results/metrics.json"]),
      "d256_tf_1400k": collect([f"{BASE}/stage1/d256_tf_1400k/results/baseline_transformer.json"]),
      "full_gru_396k": collect([f"{BASE}/stage1/full_gru_396k/seed_{s}/results/baseline_gru.json" for s in ("20261220","20261221","20261222")]),
    }
    print(json.dumps(out, indent=2))
    with open(f"{BASE}/results/stage_summary.json","w") as f: json.dump(out,f,indent=2)
if __name__=="__main__": main()
