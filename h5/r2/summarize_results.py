import json, sys
def load(p): return json.load(open(p))
r = load('results/h5r_v2_e2e_r2.json')
e1 = load('results/h5r_v2_e2e_r1.json')
print('CKPTS', list(r['ckpts'].keys()))
for name, c in r['ckpts'].items():
    print('===', name)
    for sp, x in c['splits'].items():
        rt = x['route']; er = x.get('e2e_routed', {}); eo = x.get('e2e_oracle', {}); ef = x.get('e2e_route_off', {}); ed = x.get('e2e_route_random', {})
        bf = ' '.join('%s=%.4f' % (k, v['exact']) for k, v in rt['by_family'].items())
        efam = ' '.join('%s=%.4f' % (k, v['answer_exact']) for k, v in er.get('by_family', {}).items())
        print('%-22s route=%.4f [%s] e2e=%.4f oracle=%.4f off=%.4f rand=%.4f allregs=%s oracle_allregs=%s [%s]' % (sp, rt['exact'], bf, er.get('answer_exact', -1), eo.get('answer_exact', -1), ef.get('answer_exact', -1), ed.get('answer_exact', -1), er.get('allregs_exact'), eo.get('allregs_exact'), efam))
    print('special', [(s['name'], s['route_exact'], s.get('e2e_exact')) for s in c['special']])
    print('by_k_route_seen', {k: (round(v['exact'],4), v['n']) for k, v in c['splits']['seen']['route']['by_k'].items()})
    print('by_k_e2e_seen', {k: (round(v['answer_exact'],4), round(v['allregs_exact'],4), v['n']) for k, v in c['splits']['seen']['e2e_routed']['by_k'].items()})
    print('by_k_route_k16', {k: (round(v['exact'],4), v['n']) for k, v in c['splits']['test_register_k16']['route']['by_k'].items()})
    print('by_k_e2e_k16', {k: (round(v['answer_exact'],4), round(v['allregs_exact'],4), v['n']) for k, v in c['splits']['test_register_k16']['e2e_routed']['by_k'].items()})
    print('fields_seen', {k: round(v,4) if v is not None else None for k,v in c['splits']['seen']['route']['field_acc'].items()})
print('--- r1 aggregate?', list(e1.get('aggregate', {}).keys())[:3])