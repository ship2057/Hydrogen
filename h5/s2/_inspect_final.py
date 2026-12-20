import json
r=json.load(open("results/eval_h5s_v2_seed20261219.json"))["per_seed"][0]; c=r["char_count"]; g=r["register"]; i=r["ir"]
print("char in/len", c["in_dist_len4_20"], c["len_gen_21_32"])
print("char per_len", {k:round(v,3) for k,v in c["per_len_21_32"].items()})
print("char_abl", {k:round(v,3) for k,v in c["ablations"].items()})
print("char noise", round(c["route_noise_u_drop_0.05_noise_0.02"],4), round(c["route_noise_strong_u_drop_0.2"],4))
print("char curated wrong", [(x["text"],repr(x["target"]),x["answer"],x["expected"]) for x in c["curated"] if not x["verified"]])
print("reg perK", {k:round(v["exact_all8"],4) for k,v in g["per_K"].items()})
print("reg_abl K8", {k:round(v["exact_all8"],3) for k,v in g["ablations"]["K8"].items()})
print("reg_abl K16", {k:round(v["exact_all8"],3) for k,v in g["ablations"]["K16"].items()})
print("reg curated", [(x["task"],x["answer"],x["verified"]) for x in g["curated"]])
print("ir perK top", {k:round(v["top"],3) for k,v in i["per_K"].items()})
print("ir perK all4", {k:round(v["all4"],3) for k,v in i["per_K"].items()})
print("ir_abl K8", {k:round(v["top"],3) for k,v in i["ablations"]["K8"].items()})
print("ir_abl K16", {k:round(v["top"],3) for k,v in i["ablations"]["K16"].items()})
print("ir curated", [(x["program"],x["answer"],x["verified"]) for x in i["curated"]])
print("lat", {k:(round(v["mean_ms"],1),round(v["p50_ms"],1)) for k,v in r["latency_b1"].items()})
import glob
for f in sorted(glob.glob("results/tf_*_seed20261219.json")):
    t=json.load(open(f)); print(f.split("/")[-1], t.get("task"), "params", t.get("params"), "traj", t.get("traj"))
    if t.get("task")=="ir": print("  TF ir", {k:round(v["top"],3) for k,v in t.items() if k.startswith("K")})