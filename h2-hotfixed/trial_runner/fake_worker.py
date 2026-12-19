#!/usr/bin/env python3
"""Offline smoke-test fake worker (NOT a real trial; used only to test trial_runner mechanics on CPU)."""
import argparse, csv, json, os, random, time
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument('--config', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args()
cfg = json.load(open(a.config)); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
fam = cfg.get('family', 'llm'); seed = int(cfg.get('seed', 1) or 1)
rng = random.Random(seed + hash(str(cfg.get('refiner_steps', 0))) % 1000)
steps = int(cfg.get('steps', 300)); ev = int(cfg.get('eval_every', 100) or 100)
t0 = time.time()
if fam == 'llm':
    log = out / 'train_log.csv'
    with open(log, 'w', newline='') as f:
        csv.writer(f).writerow(['step','lr','train_loss','val_loss','tokens_seen','sup_tokens','elapsed_s','route_entropy','load_balance'])
    best = 9.0; bad = 0
    for st in range(ev, steps + 1, ev):
        time.sleep(0.15)
        vl = 4.0 + 1.5 * (1.0 - st / steps) + rng.random() * 0.05
        if vl > best - 1e-4:
            bad += 1
        else:
            best = vl; bad = 0
        with open(log, 'a', newline='') as f:
            csv.writer(f).writerow([st, 1e-3, 3.9, round(vl, 5), 1000, 500, round(time.time()-t0, 1), '', ''])
        if bad >= 2 and st < steps:
            break
    m = {'best_val_loss': best, 'final_val_loss': vl, 'steps_run': st, 'early_stopped': bad >= 2 and st < steps,
         'params': 1000, 'backbone_params': 900, 'refiner_params': 100, 'proxy_identity_acc': 0.5 + rng.random()*0.1}
    json.dump(m, open(out / 'metrics.json', 'w'))
    json.dump({'done': True, **m}, open(out / 'result.json', 'w'))
else:
    best = 0.0
    for st in range(0, steps + 1, ev):
        time.sleep(0.15)
        psnr = 15.0 + 3.0 * (1.0 - (st + 10) / (steps + 10)) + rng.random() * 0.05
        best = max(best, psnr)
        m = {'primary_metric': psnr, 'psnr': psnr, 'ssim': 0.6, 'step': st, 'done': st >= steps, 'params': 1000}
        tmp = out / 'metrics.json.tmp'; json.dump(m, open(tmp, 'w')); os.replace(tmp, out / 'metrics.json')
    res = {'primary_metric': best, 'psnr': best, 'ssim': 0.65, 'params': 1000, 'done': True,
           'permute_memory_psnr': best-3.0, 'sparse_psnr': best-0.1, 'sparse_identical': 46, 'ent_q': 0.7}
    json.dump(res, open(out / 'result.json', 'w'))
    json.dump({**res, 'step': steps, 'done': True}, open(out / 'metrics.json', 'w'))
