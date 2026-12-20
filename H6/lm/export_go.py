import json, os, sys, torch
sys.path.insert(0, "/home/ship-2057/项目-未知/Hydrogen/H6/lm")
from h6lm_core import H6LM
torch.set_num_threads(1)
ck = torch.load("/home/ship-2057/项目-未知/Hydrogen/H6/lm/checkpoints/h6lm_v0_1.pt", map_location="cpu", weights_only=False)
m = H6LM(**ck["config"]); m.load_state_dict(ck["state_dict"]); m.eval()
sd = ck["state_dict"]
payload = {"arch": "h6lm-v0.1", "config": ck["config"], "weights": {k: v.float().tolist() for k, v in sd.items() if k != "adj"}, "adj": sd["adj"].tolist()}
# deterministic parity cases from the val split; no training data in cases
data = open("/home/ship-2057/项目-未知/Hydrogen/H6/lm/data/val.bin", "rb").read()
cases = []
for i, (start, L) in enumerate([(0, 8), (1000, 32), (5000, 64), (12000, 64)]):
    toks = list(data[start:start+L])
    with torch.no_grad(): logits = m(torch.tensor([toks], dtype=torch.long))[0].tolist()
    cases.append({"case": i, "tokens": toks, "length": L, "logits": logits, "argmax": [max(range(256), key=lambda j: row[j]) for row in logits]})
payload["cases"] = cases
out = "/home/ship-2057/项目-未知/Hydrogen/H6/go/lm/model_h6lm.json"
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w") as f: json.dump(payload, f, separators=(",", ":"))
print("wrote", out, os.path.getsize(out))
for c in cases: print(c["case"], c["length"], c["argmax"][:8])
