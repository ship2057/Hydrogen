#!/usr/bin/env bash
# Wine smoke tests for the H5Win package. Wine is NOT real Windows.
# Requires wine on PATH and an initialized WINEPREFIX (default ~/.wine).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export WINEPREFIX="${WINEPREFIX:-$HOME/.wine}"
export WINEDEBUG=-all
export WINEDLLOVERRIDES='mscoree,mshtml='
EXE="$ROOT/dist/H5Win/H5Win.exe"
mkdir -p logs
wine --version | tee logs/test_wine_env.txt
uname -a | tee -a logs/test_wine_env.txt

echo "== version =="
wine "$EXE" --version | tee logs/version_wine.json

echo "== selfcheck =="
wine "$EXE" --selfcheck > logs/selfcheck_wine.json 2> logs/selfcheck_wine.err
python3 -c 'import json; d=json.load(open("logs/selfcheck_wine.json")); print("selfcheck ok=%s %d/%d" % (d["ok"], d["checks_passed"], d["checks_total"]))'

echo "== narrow cases (22) =="
python3 test/run_cases.py --mode wine --out logs/cases_wine.json

echo "== quoted prompt (batch JSONL path handles double quotes) =="
wine "$EXE" --prompt 'How many "r" are in strawberry?' --json > logs/quote_prompt_wine.json 2> logs/quote_prompt_wine.err
python3 -c 'import json; d=json.load(open("logs/quote_prompt_wine.json")); print(d["route"], "=>", d["final_text"])'

echo "== interactive (stdin from file; wine Java does not support pipe stdin) =="
printf 'How many r are in strawberry?\n你好\n:quit\n' > work/interactive_in.txt
wine "$EXE" < work/interactive_in.txt > logs/interactive_wine.txt 2> logs/interactive_wine.err
cat logs/interactive_wine.txt

echo "== parity Linux JRE8 vs wine (if logs/cases_linux_jre8.json exists) =="
if [ -f logs/cases_linux_jre8.json ]; then
  python3 - <<'PY'
import json
a={r['id']:r for r in json.load(open('logs/cases_linux_jre8.json'))['rows']}
b={r['id']:r for r in json.load(open('logs/cases_wine.json'))['rows']}
ids=sorted(set(a)&set(b))
diff=[i for i in ids if a[i].get('final_text')!=b[i].get('final_text') or a[i].get('state_json')!=b[i].get('state_json') or a[i].get('h5o_ran')!=b[i].get('h5o_ran') or a[i].get('route')!=b[i].get('route')]
out={'mode':'linux JRE8 + Linux h2cli vs wine H5Win.exe + Liberica JRE8 + h2cli.exe','cases':len(ids),'identical':len(diff)==0,'diff_ids':diff}
json.dump(out,open('logs/parity_linux_vs_wine.json','w'),ensure_ascii=False,indent=2)
print(out)
PY
fi
echo "== wine tests done =="
