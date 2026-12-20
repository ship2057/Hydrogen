#!/usr/bin/env python3
"""Run the narrow-task cases against a built H5Win package (Linux JRE8 or wine)."""
import argparse, json, os, subprocess, sys, time

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['linux', 'wine'], required=True)
    ap.add_argument('--root', default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument('--cases', default=None)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    cases = json.load(open(args.cases or os.path.join(root, 'test', 'cases_narrow.json'), encoding='utf-8'))
    env = dict(os.environ)
    if args.mode == 'wine':
        env.setdefault('WINEPREFIX', os.path.expanduser('~/.wine'))
        env['WINEDEBUG'] = '-all'
        env['WINEDLLOVERRIDES'] = 'mscoree,mshtml='
        cmd0 = ['wine', os.path.join(root, 'dist', 'H5Win', 'H5Win.exe')]
    else:
        javahome = '/usr/lib/jvm/java-8-openjdk-amd64/bin/java'
        home = os.path.join(root, 'work', 'testhome')
        cmd0 = [javahome, '-Dfile.encoding=UTF-8', '-jar', os.path.join(home, 'app', 'h5win.jar'), '--home', home]
    rows = []
    passed = 0
    for c in cases:
        t0 = time.time()
        p = subprocess.run(cmd0 + ['--prompt', c['prompt'], '--json'], env=env, capture_output=True, text=True, timeout=300)
        wall = round(time.time() - t0, 2)
        rec = {'id': c['id'], 'prompt': c['prompt'], 'kind': c['kind'], 'exit': p.returncode, 'wall_s': wall}
        try:
            d = json.loads(p.stdout.strip().splitlines()[-1])
        except Exception as e:
            rec.update({'ok': False, 'error': 'bad JSON: %s; stdout=%r stderr=%r' % (e, p.stdout[-300:], p.stderr[-300:])})
            rows.append(rec); print('FAIL', c['id'], rec['error']); continue
        rec['final_text'] = d.get('final_text')
        rec['on_domain'] = d.get('on_domain')
        rec['route'] = d.get('route')
        rec['gate'] = d.get('gate')
        rec['state_json'] = d.get('state_json')
        rec['verified'] = d.get('verified')
        rec['h5o_ran'] = d.get('h5o_ran')
        rec['h2cli_calls'] = d.get('h2cli_calls')
        rec['guard'] = d.get('guard')
        rec['h5o_text'] = (d.get('h5o') or {}).get('text')
        rec['h5o_finish_reason'] = (d.get('h5o') or {}).get('finish_reason')
        rec['h5o_model_file_sha256'] = (d.get('h5o') or {}).get('model_file_sha256')
        rec['timings_ms'] = d.get('timings_ms')
        if c['kind'] == 'answer':
            ok = (p.returncode == 0 and d.get('on_domain') is True and d.get('verified') is True
                  and d.get('h5o_ran') is True and d.get('h2cli_calls') == 1 and d.get('guard') == 'none'
                  and c['expect_contains'] in (d.get('final_text') or '') and d.get('final_text') != '不知道')
        else:
            ok = (p.returncode == 0 and d.get('on_domain') is False and d.get('h5o_ran') is False
                  and d.get('h2cli_calls') == 0 and d.get('final_text') == '不知道' and d.get('local_unknown') is True
                  and (d.get('h5o_prompt') or '') == '')
        rec['ok'] = ok; passed += 1 if ok else 0
        rows.append(rec)
        print('PASS' if ok else 'FAIL', c['id'], '|', repr(rec['final_text']), '| on_domain=', rec['on_domain'], '| h5o_ran=', rec['h5o_ran'], '| gate=', rec['gate'], '| wall=', wall)
    summary = {'mode': args.mode, 'total': len(rows), 'passed': passed, 'failed': len(rows) - passed, 'rows': rows}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(summary, open(args.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print('SUMMARY mode=%s passed=%d/%d -> %s' % (args.mode, passed, len(rows), args.out))
    return 0 if passed == len(rows) else 1

if __name__ == '__main__':
    sys.exit(main())
