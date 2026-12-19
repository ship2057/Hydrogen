#!/usr/bin/env python3
"""Developmental cross-check: independent numpy H1Ref vs PyTorch spec model.py on random-init weights.
This validates the *reference implementation* before/independently of Go. Final oracle for Go is h1_ref.py."""
import json, os, sys, math
import numpy as np
import torch

ROOT = "/home/ship-2057/dsh-space/tai/hydrogen_h1"
sys.path.insert(0, os.path.join(ROOT, "verify/scripts"))
sys.path.insert(0, os.path.join(ROOT, "train_export"))
import h1_ref
from model import H1Model, default_config, N_QUERIES

vocab = json.load(open(os.path.join(ROOT, "data/vocab.json")))
tk = h1_ref.Tokenizer(vocab)

def build_batch(prompts):
    B = len(prompts)
    tok = np.zeros((B, 16), dtype=np.int64)
    cpos = np.zeros((B, N_QUERIES), dtype=np.int64)
    cmask = np.zeros((B, N_QUERIES), dtype=bool)
    qkind = np.full((B, N_QUERIES), -1, dtype=np.int64)
    for b, p in enumerate(prompts):
        ids = tk.tokenize(p)
        tok[b, :len(ids)] = ids
        cs = [i for i, t in enumerate(ids) if t in tk.content_ids][:N_QUERIES]
        for qi, pos in enumerate(cs):
            cpos[b, qi] = pos; cmask[b, qi] = True
            qkind[b, qi] = tk.id_kind[ids[pos]]
    return tok, cpos, cmask, qkind

def run_case(variant, ablate, prompts, random_slots=None):
    torch.manual_seed(123)
    cfg = default_config(128, variant)
    V = len(vocab["tokens"])
    m = H1Model(cfg, V)
    m.eval()
    sd = {k: v.detach().numpy().copy() for k, v in m.state_dict().items()}
    ref = h1_ref.H1Ref(sd, cfg, vocab, dtype=np.float64)
    tok, cpos, cmask, qkind = build_batch(prompts)
    batch = {"token_ids": torch.tensor(tok), "content_pos": torch.tensor(cpos), "content_mask": torch.tensor(cmask),
             "query_kind": torch.tensor(qkind), "target_slot": torch.full((len(prompts), N_QUERIES), -1),
             "target_obj": torch.full((len(prompts), N_QUERIES), -1), "target_is_bg": torch.full((len(prompts), N_QUERIES), -1)}
    with torch.no_grad():
        out = m(batch, ablate=ablate)
    maxd = {}
    for i, p in enumerate(prompts):
        rs = None
        if ablate == "random_retrieval" and random_slots is not None:
            rs = random_slots[i]
        r = ref.forward(p, ablate=ablate, random_slots=rs, token_ids=list(tok[i][:len(tk.tokenize(p))]), semantics="model")
        pi = out["image"][i].numpy()
        d = np.abs(pi - r["image"])
        maxd[p] = {"img_max": float(d.max()), "img_mean": float(d.mean()), "tok": r["token_ids"],
                   "layout_go": (int(out["layout"][i].item()) if "layout" in out else None), "layout_ref": int(r.get("layout", -1)),
                   "canvas_max": float(np.abs(out["canvas"][i].numpy() - r["canvas"]).max()),
                   "ctx_max": float(np.abs(out["ctx"][i].numpy() - r["ctx"]).max()),
                   "H_max": float(np.abs(out["H"][i].numpy()[:len(r["token_ids"])] - r["H"][:len(r["token_ids"])]).max()),
                   "c_max": float(np.abs(out["c"][i].numpy() - r["c"]).max()),
                   "eff_max": float(np.abs(out["eff"][i].numpy() - r["eff"]).max()),
                   "q_max": float(np.abs(out["q"][i].numpy() - r["qw"]).max()),
                   "r_max": float(np.abs(out["r"][i].numpy() - r["rw"]).max()),
                   "X_max": float(np.abs(out.get("X", torch.zeros(1))[i].numpy() - r["X"]).max()) if "X" in out else None}
        if out["ret"] is not None and "ret" in r:
            rs_in = r["ret"]["sinks"]
            ti = np.array([s["slot"] for s in rs_in], dtype=np.int64)
            tw = np.array([s["weight"] for s in rs_in], dtype=np.float64)
            maxd[p]["topidx_match"] = bool((out["ret"]["top_idx"][i].numpy() == ti).all())
            maxd[p]["topw_max"] = float(np.abs(out["ret"]["top_w"][i].numpy() - tw).max())
    return maxd

def main():
    prompts = ["红色圆形", "红色圆形和蓝色三角", "red circle", "a blue heart on a black background"]
    # random slots using the same torch generator as spec
    g = torch.Generator(device="cpu"); g.manual_seed(12345)
    rnd = torch.randint(0, 48, (len(prompts), N_QUERIES, 2), generator=g).numpy()
    cases = [("full", None), ("full", "no_exec"), ("full", "no_pair"), ("full", "shuffled_pair"), ("full", "fixed_pair"),
             ("full", "random_retrieval"), ("full", "no_memory"), ("full", "broken_compress"),
             ("no_mem", None), ("no_comp", None), ("mlp_only", None)]
    allres = {}
    worst = 0.0
    for variant, ablate in cases:
        rs = rnd if ablate == "random_retrieval" else None
        res = run_case(variant, ablate, prompts, rs)
        key = f"{variant}/{ablate}"
        allres[key] = res
        w = max(v["img_max"] for v in res.values())
        worst = max(worst, w)
        bad = {p: v for p, v in res.items() if v["img_max"] > 1e-4 or not v.get("topidx_match", True)}
        print(f"{key:32s} worst_img_max={w:.3e} bad={list(bad.keys())}")
        if bad:
            for p, v in list(bad.items())[:2]: print("   ", p, {k: v[k] for k in ("img_max", "canvas_max", "ctx_max", "H_max", "c_max", "eff_max", "topidx_match", "topw_max") if k in v})
    def conv(o):
        if isinstance(o, dict): return {k: conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [conv(v) for v in o]
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, np.bool_): return bool(o)
        return o
    json.dump(conv(allres), open(os.path.join(ROOT, "verify/out/selftest_ref.json"), "w"), indent=1, ensure_ascii=False)
    print("WORST", worst)

if __name__ == "__main__":
    main()
