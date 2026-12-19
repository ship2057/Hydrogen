#!/usr/bin/env python3
"""Write results/trials/data_mix_normalization.json: raw launch-config data_mix label vs effective data source.
gen0 configs were generated before hotfixed data_raw existed; the generator left the fallback label
'hotfixed' (or 'mix' for t16) while data_dir pointed at data_raw_early. The CSV uses the effective label
'base'. configs/<tid>.json == worker_out/<tid>/config_used.json (raw, authoritative worker config)."""
import csv, json
from pathlib import Path
ROOT = Path('/ship-ai/Hydrogen/h2-hotfixed3')
OUT = ROOT / 'results' / 'trials'
rows = list(csv.DictReader(open(OUT / 'trials.csv', encoding='utf-8'))) if (OUT / 'trials.csv').exists() else []
recs = []
for r in rows:
    tid = r['trial_id']
    used_p = OUT / 'worker_out' / tid / 'config_used.json'
    if used_p.exists():
        used = json.load(open(used_p, encoding='utf-8'))
    else:
        used = {}
    data_dir = str(used.get('data_dir', ''))
    train_path = str(used.get('train_path', ''))
    raw_label = used.get('data_mix', '')
    if 'data_raw_early' in data_dir or 'data_raw_early' in train_path:
        effective = 'base'
        evidence = 'worker config_used data_dir/train_path = llm_train/data_raw_early'
    elif 'hotfixed3/llm_train/data_raw' in data_dir:
        effective = 'v5_balanced'; evidence = 'R3 worker config_used data_dir = h2-hotfixed3/llm_train/data_raw (v5 balanced pool)'
    elif 'h2-hotfixed/llm_train/data_raw' in data_dir:
        effective = 'hotfixed'; evidence = 'config_used data_dir = h2-hotfixed/llm_train/data_raw (hotfixed1 baseline 6108)'
    elif r['family'] == 'image':
        effective = 'h2_128_train'; evidence = 'image H2-MemHyper data (round-1 carried)'
    else:
        effective = raw_label
        evidence = 'config_used data_dir/train_path = ' + (data_dir or train_path)
    recs.append({'trial_id': tid, 'family': r['family'], 'csv_data_mix': r.get('data_mix', ''),
                 'raw_config_data_mix': raw_label, 'effective_data_source': effective,
                 'data_dir': data_dir, 'train_path': train_path, 'evidence': evidence})
with open(OUT / 'data_mix_normalization.json', 'w', encoding='utf-8') as f:
    json.dump({'note': 'gen0 raw launch configs carried fallback data_mix labels (hotfixed/mix) before hotfixed data existed; actual data_dir was llm_train/data_raw_early -> effective base. CSV data_mix columns use the effective label. configs/<tid>.json is byte-identical to worker_out/<tid>/config_used.json (raw worker config).',
               'rows': recs}, f, indent=2)
mis = [x for x in recs if x['csv_data_mix'] not in ('', x['effective_data_source'])]
diff = [x for x in recs if x['raw_config_data_mix'] != x['effective_data_source']]
print(f'[data_mix_norm] rows={len(recs)} raw_label!=effective={len(diff)} csv_vs_effective_mismatch={len(mis)}')
for x in diff[:25]:
    print('  ', x['trial_id'], 'raw', x['raw_config_data_mix'], '-> effective', x['effective_data_source'], '| csv', x['csv_data_mix'])
