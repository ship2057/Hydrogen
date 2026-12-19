import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C

def main():
    D = C.EVAL_OUT; scp = D / 'balanced_scorecard.json'; fbp = D / 'fallback_router.json'
    if not (scp.exists() and fbp.exists()): print('[apply_fallback] missing scorecard or fallback_router; skip'); return 0
    sc = json.loads(scp.read_text(encoding='utf-8')); fb = json.loads(fbp.read_text(encoding='utf-8'))
    mainv = sc.get('suggested_balanced_main')
    row = next((r for r in sc.get('variants', []) if r['variant'] == mainv), None)
    if not row: print('[apply_fallback] no main row'); return 0
    dlg_rec = fb.get('dialogue_fallback_v3_hc_rand') or {}
    dlg_fb_h3 = dlg_rec.get('strict_overall')
    dlg_fb_old = dlg_rec.get('round1_frozen_dialogue_acc')
    dlg_fb = dlg_fb_h3 if dlg_fb_h3 is not None else dlg_fb_old
    ir_fb = fb.get('ir_fallback_h2_hc') or {}
    use_ir = (row.get('ir_valid') is None or row.get('ir_valid') < 0.92 or row.get('ir_intent') is None or row.get('ir_intent') < 0.65)
    iv = float(ir_fb['valid_json_rate']) if (use_ir and ir_fb.get('valid_json_rate') is not None) else row.get('ir_valid')
    ii = float(ir_fb['intent_acc']) if (use_ir and ir_fb.get('intent_acc') is not None) else row.get('ir_intent')
    d = float(dlg_fb) if dlg_fb is not None else row.get('dialogue')
    mem_any = row.get('memory_any') or 0.0
    parts = [iv, ii, row.get('code_ph_pass_all'), d, mem_any]
    comp = round(sum(parts) / 5.0, 6) if all(x is not None for x in parts) else None
    def _bp(dv):
        other = sum([int(iv is not None and iv >= 0.92 and ii is not None and ii >= 0.65), int(bool(row.get('code_ph_pass_gt50_gt10'))), int(bool(row.get('fd_pass_gt0_exec'))), int(mem_any > 0)])
        return other + int(dv is not None and dv >= 0.75)
    bp = _bp(dlg_fb)
    bp_old = _bp(dlg_fb_old)
    sc['mixed_policy_router_fallback'] = {
        'note': 'SEPARATE mixed-policy row (router fallback); NOT raw Balanced; raw Balanced dialogue FAIL is documented; identity unchanged/separate',
        'balanced_variant': mainv,
        'dialogue_fallback': {'model': 'models/tinyllm_hotfix_hc_rand.h2m (v3 48673b92)', 'strict_overall_h3_index': dlg_fb_h3, 'round1_frozen_old_index': dlg_fb_old, 'raw_balanced_dialogue': row.get('dialogue'), 'source': 'results/eval/fallback_router.json'},
        'ir_fallback_used': bool(use_ir), 'ir_fallback': ir_fb if use_ir else {'note': 'not needed: raw Balanced IR meets valid>=92 AND intent>=65'},
        'complex_composite_lead_bucket_sensitivity_h3_index': comp, 'buckets_passed_lead_bucket_sensitivity_h3_index': bp, 'all5_lead_bucket_sensitivity_h3_index': bool(bp == 5), 'buckets_passed_lead_bucket_sensitivity_old_index': bp_old, 'all5_lead_bucket_sensitivity_old_index': bool(bp_old == 5), 'dialogue_bucket_with_h3_index_fallback': bool(d is not None and d >= 0.75), 'dialogue_bucket_with_old_index_fallback': bool(dlg_fb_old is not None and dlg_fb_old >= 0.75)}
    sc['fallback_router_raw'] = fb
    scp.write_text(json.dumps(sc, ensure_ascii=False, indent=2), encoding='utf-8')
    print('[apply_fallback] raw dialogue', row.get('dialogue'), '-> fallback', dlg_fb, 'router buckets', bp, '/5; IR fallback used:', use_ir)
    return 0

if __name__ == '__main__':
    sys.exit(main())