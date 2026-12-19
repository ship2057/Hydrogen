#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Generate Python reference vectors for repetition_penalty / no_repeat_ngram / stop_strings.

Usage: python make_parity_vectors.py --model ../models/tinyllm_hotfix_hc.h2m --out parity_vectors_rp_stop.json
Go h2cli must reproduce exact generated token ids + decoded text for each case (greedy, same model/tokenizer).
Semantics: repetition_penalty on generated tokens only; no_repeat_ngram on generated tokens only;
stop_strings checked on decoded generated text, pop trailing tokens until stop absent, then finish.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from infer_ref import load_model, parse_stop_strings

PROMPTS = [
    "用一句话说明你是谁。",
    "早上好，今天怎么样？",
    "写一个 Python 函数 add(a, b)，返回两数之和。只输出函数代码。",
    "把下面的话重复三遍：你好",
    "你可以帮我打开网页链接吗？",
]
CASES = [
    {"name": "greedy_off", "repetition_penalty": 1.0, "no_repeat_ngram": 0, "stop_strings": []},
    {"name": "rp115", "repetition_penalty": 1.15, "no_repeat_ngram": 0, "stop_strings": []},
    {"name": "rp130_n4", "repetition_penalty": 1.3, "no_repeat_ngram": 4, "stop_strings": []},
    {"name": "rp115_n4_stop_nn", "repetition_penalty": 1.15, "no_repeat_ngram": 4, "stop_strings": ["\n\n"]},
    {"name": "rp100_n0_stop_period", "repetition_penalty": 1.0, "no_repeat_ngram": 0, "stop_strings": ["。"]},
    {"name": "rp120_n3_stop_nl_period", "repetition_penalty": 1.2, "no_repeat_ngram": 3, "stop_strings": ["\n", "。"]},
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="parity_vectors_rp_stop.json")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=20261219)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    manifest, tok, model = load_model(args.model, device=args.device)
    with open(args.model, "rb") as f:
        msha = hashlib.sha256(f.read()).hexdigest()
    budget = max(64, model.max_seq - 128)
    encs = []
    for pr in PROMPTS:
        e = [tok.bos_id] + tok.encode_ids(pr)
        if len(e) > budget:
            e = [tok.bos_id] + e[-(budget - 1):]
        encs.append(e)
    out = {"model": os.path.abspath(args.model), "model_sha256": msha,
           "weights_sha256": manifest.get("weights_sha256"), "variant": manifest.get("variant"),
           "max_seq": manifest["config"].get("max_seq"), "max_new": args.max_new, "seed": args.seed,
           "greedy": True, "semantics": {
               "repetition_penalty": "applied to generated tokens only (not prompt/BOS/pad/EOS); unique ids; logit/r if logit>0 else logit*r; raw logits before top-k/argmax",
               "no_repeat_ngram": "generated tokens only; ban next token completing any repeated N-gram; logit=-inf; applied after repetition penalty",
               "stop_strings": "checked on decoded generated text only after each appended token; pop trailing tokens until no stop substring remains; mark finished; EOS primary",
               "order": "raw logits -> repetition_penalty -> no_repeat_ngram -> argmax/top_k -> EOS check -> append -> stop check"},
           "cases": []}
    t0 = time.time()
    for c in CASES:
        for i, (pr, enc) in enumerate(zip(PROMPTS, encs)):
            outs = model.generate([enc], max_new=args.max_new, greedy=True, temperature=1.0, top_k=0, seed=args.seed,
                                  tok=tok, repetition_penalty=c["repetition_penalty"],
                                  no_repeat_ngram_size=c["no_repeat_ngram"], stop_strings=c["stop_strings"])
            ids = list(outs[0])
            out["cases"].append({"case": c["name"], "prompt": pr, "prompt_ids": list(enc),
                                 "repetition_penalty": c["repetition_penalty"],
                                 "no_repeat_ngram": c["no_repeat_ngram"], "stop_strings": c["stop_strings"],
                                 "generated_ids": ids, "n_tokens": len(ids), "text": tok.decode(ids)})
    out["elapsed_s"] = round(time.time() - t0, 2)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps({"out": args.out, "n_cases": len(out["cases"]), "elapsed_s": out["elapsed_s"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
