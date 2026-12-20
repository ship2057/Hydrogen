"""Fix ambiguous caesar descriptions in existing template JSONL without regenerating solutions."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import task_templates as ta
import task_templates_b as tb
import task_templates_c as tc
import task_templates_d as td
import task_templates_e as te
from gen_template_tasks import ALL_FAMS, task_id

pool = {}
rng = __import__("random").Random(20261220)
for fam in ALL_FAMS:
    for sp in fam(rng):
        sp = ta.finalize(sp)
        pool[sp["fn_name"]] = sp

changed = 0
for fn in ("template_train.jsonl", "template_eval.jsonl"):
    p = os.path.join("/ship-ai/Hydrogen/h5/code/data", fn)
    if not os.path.exists(p):
        continue
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    for r in rows:
        if r.get("family") != "caesar":
            continue
        sp = pool[r["function_name"]]
        assert sp["tests"] == r["tests"], ("tests changed for", r["function_name"])
        new_id = task_id(sp, r["split"])
        if r["description"] != sp["description"] or r["task_id"] != new_id:
            r["description"] = sp["description"]
            r["prompt"] = sp["prompt"]
            r["task_id"] = new_id
            changed += 1
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("caesar records updated:", changed)
