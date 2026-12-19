import csv
from pathlib import Path
OUT=Path('/ship-ai/Hydrogen/h2-hotfixed3/results/trials')
rows=list(csv.DictReader(open(OUT/'trials.csv'))); fields=list(rows[0].keys()); n=0
for r in rows:
    if r['family']=='llm' and r.get('data_mix')=='v5_balanced' and not r.get('ckpt_path'):
        ck=OUT/'worker_out'/r['trial_id']/'best.pt'
        if ck.exists(): r['ckpt_path']=str(ck); n+=1
w=csv.DictWriter(open(OUT/'trials.csv','w',newline=''),fieldnames=fields); w.writeheader(); w.writerows(rows)
print('populated R3 LLM ckpt_path', n)