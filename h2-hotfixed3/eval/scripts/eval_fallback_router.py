import json, subprocess, sys, time, csv
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C
sys.path.insert(0, str(C.HOTFIX_ROOT / 'infer/scripts'))
from eval_lib import eval_identity as ELI, eval_common as ELC

def sha(p):
    return C.sha256_file(p) if Path(p).exists() else None

def main():
    D = C.EVAL_OUT; out = D / 'fallback_router.json'
    v3 = C.HOTFIX_ROOT / 'models/tinyllm_hotfix_hc_rand.h2m'
    idx = C.HOTFIX_ROOT / 'memory/index/h2_hotfixed3_rag_raw.h2mi'
    rows = C.read_jsonl(C.EVAL_DATA_DIR / 'dialogue_eval.jsonl')
    inp = D / 'fallback_router_input.jsonl'; C.write_jsonl(inp, [{'id': r['id'], 'prompt': r['prompt']} for r in rows])
    pred = D / 'fallback_router_v3_hc_rand_dialogue.jsonl'
    cmd = [sys.executable, str(C.LLM_TRAIN / 'infer_rag.py'), '--model', str(v3), '--in', str(inp), '--out', str(pred), '--max-new', '96', '--greedy', '--rag', 'on', '--rag-index', str(idx), '--context-hits', '3', '--context-chars', '600']
    t0 = time.time(); pr = subprocess.run(cmd, cwd=str(C.HOTFIX_ROOT), capture_output=True, text=True)
    rec = {'schema': 'hydrogen_h2_hotfixed3_fallback_router_v1', 'generated_at': C.now(), 'note': 'SEPARATE mixed-policy fallback evidence; never part of raw Balanced numbers',
           'dialogue_fallback_v3_hc_rand': {'model_file': 'models/tinyllm_hotfix_hc_rand.h2m', 'model_file_sha256': sha(v3), 'index_sha256': sha(idx), 'task': 'dialogue_eval(112)', 'max_new': 96, 'k': 3, 'c': 600, 'ok': pr.returncode == 0 and pred.exists(), 'wall_s': round(time.time() - t0, 2), 'pred_file': str(pred), 'round1_frozen_dialogue_acc': 0.75}}
    if rec['dialogue_fallback_v3_hc_rand']['ok']:
        preds = {str(r['id']): r for r in ELC.read_jsonl(pred)}
        res_rows = ELI.evaluate_variant(rows, preds, {}, 'v3_hc_rand')
        summ = ELI.summarize({'v3_hc_rand': res_rows})
        allr = next((s for s in summ if s['category'] == '__all__'), {})
        rec['dialogue_fallback_v3_hc_rand'].update({'strict_overall': allr.get('accuracy'), 'n_scored': allr.get('n_scored'), 'false_refusal_rate': allr.get('false_refusal_rate')})
    h2 = {}
    irp = D / 'ir.csv'
    if irp.exists():
        for r in csv.DictReader(open(irp, encoding='utf-8')):
            if r.get('variant') == 'h2_base_tiny_llm_hc' and r.get('set') == 'ir':
                h2 = {k: r.get(k) for k in ('valid_json_rate', 'intent_acc', 'field_acc_micro', 'n_scored')}
    rec['ir_fallback_h2_hc'] = h2
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding='utf-8')
    print('[fallback] dialogue_v3_hc_rand=', rec['dialogue_fallback_v3_hc_rand'].get('strict_overall'), 'ok=', rec['dialogue_fallback_v3_hc_rand']['ok'], 'h2_ir=', h2)
    return 0

if __name__ == '__main__':
    sys.exit(main())