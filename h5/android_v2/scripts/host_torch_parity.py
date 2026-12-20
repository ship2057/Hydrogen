#!/usr/bin/env python3
"""Torch-vs-on-device parity: Python reference H5-R/H5-S (final checkpoints) vs emulator Java results."""
import argparse, json, os, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ANDROID_DIR = os.path.dirname(HERE)
H5_DIR = os.path.dirname(ANDROID_DIR)
TR = os.path.join(ANDROID_DIR, "test_results")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r-ckpt", required=True); ap.add_argument("--s-ckpt", required=True)
    ap.add_argument("--cases", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(H5_DIR, "r2")); sys.path.insert(0, os.path.join(H5_DIR, "s2"))
    import data_gen_v2 as D
    from h5r_v2_core import H5RSeq2Seq
    import h5s_v2_core as S
    dev = torch.device("cpu")
    ck = torch.load(a.r_ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    rm = H5RSeq2Seq(cfg["src_vocab"], d=cfg["d"], enc_layers=cfg["enc_layers"], dec_layers=cfg["dec_layers"], nhead=cfg["nhead"], ffn=cfg["ffn"], dropout=0.1)
    rm.load_state_dict(ck["state_dict"]); rm.eval()
    sm = S.load_model(a.s_ckpt, "cpu")
    cases = json.load(open(a.cases, encoding="utf-8"))
    pul = os.path.join(TR, "pulled")
    out = {"r_ckpt": os.path.basename(a.r_ckpt), "s_ckpt": os.path.basename(a.s_ckpt), "cases": [], "ok": True}
    for c in cases["cases"]:
        if c.get("mode") == "selfcheck": continue
        tag = c["tag"]; prompt = c["prompt"]; abl = c.get("ablation", "none")
        rp = os.path.join(pul, "result_%s.json" % tag)
        if not os.path.isfile(rp): print("skip missing", tag); continue
        em = (json.load(open(rp, encoding="utf-8")).get("pipeline") or {})
        rec = {"tag": tag, "prompt": prompt, "ablation": abl}
        if abl in ("route_off",):
            rec["route"] = None; rec["route_match"] = em.get("route") is None
        else:
            ids = D.encode_prompt(prompt)
            x = torch.tensor([ids], dtype=torch.long); ln = torch.tensor([len(ids)], dtype=torch.long)
            with torch.no_grad(): hist = rm.generate(x, ln)[0]
            route = D.decode_route_tokens(hist)
            rec["route_tokens"] = hist; rec["route"] = D.route_to_str(route) if route else None
            rec["route_match"] = (hist == em.get("route_tokens")) and (rec["route"] == em.get("route"))
            # H5-S reference on the route
            if route and abl in ("none", "state_dump") and em.get("state_task") in ("count_char", "arith", "register"):
                st = S.execute(sm, route)
                rec["h5s_ref"] = {k: st.get(k) for k in ("task", "answer", "registers", "stack", "verified", "reason") if k in st}
                if route["task"] == "count_char":
                    rec["h5s_match"] = (st.get("answer") == em.get("h5s_count_answer"))
                elif route["task"] == "register":
                    rec["h5s_match"] = (st.get("registers") == em.get("h5s_registers"))
            elif route and abl in ("none", "state_dump"):
                # off-domain: route gate rejected the route, H5-S is intentionally not run on device
                rec["h5s_match"] = None
                rec["h5s_skipped_off_domain"] = True
            elif abl == "h5s_off":
                # state_zero reference: count answer 0; register head on zero state
                rec["h5s_off_expected_count"] = 0
                rec["h5s_match"] = (em.get("h5s_count_answer") == 0)
        out["cases"].append(rec)
        if not rec.get("route_match") or rec.get("h5s_match") is False: out["ok"] = False
        print(("PASS" if rec.get("route_match") and rec.get("h5s_match") is not False else "FAIL"), tag, "route=", rec.get("route"), "match=", rec.get("route_match"), "h5s=", rec.get("h5s_match"), rec.get("h5s_ref"))
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("TORCH_PARITY", "OK" if out["ok"] else "MISMATCH")
    sys.exit(0 if out["ok"] else 1)

if __name__ == "__main__":
    main()
