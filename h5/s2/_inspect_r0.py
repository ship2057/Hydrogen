import json
r=json.load(open("results/eval_seed1_r0.json"))["per_seed"][0]; i=r["ir"]
print("ir top", {k:round(v["top"],3) for k,v in i["per_K"].items()})
print("ir all4", {k:round(v["all4"],3) for k,v in i["per_K"].items()})
print("ir curated stack", [(x["program"],x["stack"],x["answer"],x["verified"]) for x in i["curated"]])