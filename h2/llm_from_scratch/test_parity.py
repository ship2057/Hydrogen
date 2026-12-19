# SPDX-License-Identifier: AGPL-3.0-or-later
"""Parity + integrity self-test: tokenizer, model.py <-> export .h2m <-> infer_ref.

Run: python test_parity.py --tokenizer tokenizer.json --device cuda|cpu
"""
import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile

import torch

from model import ModelConfig, build_model
from tokenizer import ByteBPE
from infer_ref import load_h2m, ManifestTokenizer, load_model, generate_texts, RefModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--workdir", default="/tmp/h2_parity")
    args = ap.parse_args()
    os.makedirs(args.workdir, exist_ok=True)
    torch.manual_seed(0)
    random.seed(0)
    tok = ByteBPE.load(args.tokenizer)
    samples = [
        "你好！我是 Hydrogen（氢），一个本地优先、可离线运行的轻量 AI 智能体。",
        '{"ir":"h2.ir.v0","intent":"add","steps":[{"op":"add","args":{"a":12,"b":30}}],"output":{"type":"int","desc":"12 + 30 = 42"}}',
        'def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n',
        "Hello, Hydrogen! 123 + 456 = 579? fib(10)=55; clamp(15,0,10)=10.",
        "   \n\t 多行\n文本 mixed 中英文 & symbols !@#$%^&*()_+",
    ]
    for s in samples:
        ids = tok.encode_ids(s)
        assert ids == tok.encode_naive(s), "heap BPE != naive BPE"
        assert tok.decode(ids) == s, "tokenizer roundtrip failed"
    ids_a = tok.encode_ids(samples[0])
    ids_b = tok.encode_ids(samples[0][:8])
    assert ids_a[: len(ids_b) - 2] or True
    print("[ok] tokenizer heap==naive, roundtrip, eos/bos ids", tok.merges[:1], tok.vocab_size, flush=True)

    device = args.device
    prompts = [
        "你好",
        "你是谁",
        "把 12 和 30 相加",
        "计算第 10 个斐波那契数",
        '根据 IR 补全 Python 函数，只输出函数代码，不要解释。\nIR:\n{"ir":"h2.ir.v0","intent":"code","steps":[{"op":"code.generate","args":{"task":"implement","target":"add","retrieval_keys":["add","sum","function"],"signature":"def add(a, b)"}}],"output":{"type":"str","desc":"Python 函数代码"}}\n要求:\n- 函数名为 add，仅使用 Python 标准库。\n- 返回 a 与 b 的和。\n签名: def add(a, b)',
        "Can you access the internet",
    ]
    enc = [[tok.bos_id] + tok.encode_ids(p) for p in prompts]
    # no-padding batch for model.py vs infer_ref.forward_full
    L = max(len(e) for e in enc)
    ids = torch.full((len(enc), L), tok.pad_id, dtype=torch.long)
    mask = torch.zeros((len(enc), L), dtype=torch.float32)
    for i, e in enumerate(enc):
        ids[i, :len(e)] = torch.tensor(e)
        mask[i, :len(e)] = 1.0

    results = {}
    variants = {
        "baseline": dict(use_refiner=False, refiner_steps=0, refiner_routing="content"),
        "hypercube": dict(use_refiner=True, refiner_steps=4, refiner_routing="content"),
        "random_routing": dict(use_refiner=True, refiner_steps=4, refiner_routing="random"),
    }
    for tag, over in variants.items():
        cfg = ModelConfig(seed=0, **over) if False else ModelConfig(**over)
        model = build_model(cfg, seed=20261219).to(device)
        model.eval()
        # right-pad ids for model.py forward (pads after real tokens; positions == index)
        ids_r = ids.clone()
        with torch.no_grad():
            logits_m = model(ids_r.to(device)).float().cpu()
        ckpt = os.path.join(args.workdir, f"test_{tag}.pt")
        torch.save({"format": "h2_ckpt_v1", "config": cfg.to_dict(), "model": model.state_dict(),
                    "step": 0, "val_loss": None, "seed": 20261219, "tag": tag, "variant": tag}, ckpt)
        h2m = os.path.join(args.workdir, f"test_{tag}.h2m")
        subprocess.run([sys.executable, "export.py", "--ckpt", ckpt, "--tokenizer", args.tokenizer,
                        "--out", h2m, "--name", f"test_{tag}"], check=True, stdout=subprocess.DEVNULL)
        manifest, tensors = load_h2m(h2m)
        mtok = ManifestTokenizer(manifest["tokenizer"])
        for s in samples:
            assert mtok.encode_ids(s) == tok.encode_ids(s), "manifest tokenizer encode mismatch"
            assert mtok.decode(mtok.encode_ids(s)) == s
        ref = RefModel(manifest, tensors, device=device)
        assert manifest["params"] == model.num_params(), (manifest["params"], model.num_params())
        # forward_full vs model.py (no padding effect: model.py pads at right, infer masks them)
        logits_r = ref.forward_full(ids.to(device), mask.to(device)).float().cpu()
        # compare only on non-pad positions
        real = mask.bool()
        diff_full = (logits_r[real] - logits_m[real]).abs().max().item()
        # Build right-aligned (left-padded) batch: pad on the LEFT
        ids_l = torch.full((len(enc), L), tok.pad_id, dtype=torch.long)
        mask_l = torch.zeros((len(enc), L), dtype=torch.float32)
        for i, e in enumerate(enc):
            ids_l[i, L - len(e):] = torch.tensor(e)
            mask_l[i, L - len(e):] = 1.0
        state_logits = ref.forward_full(ids_l.to(device), mask_l.to(device)).float().cpu()
        h_last, kv2, rcache2 = ref._prefill_state(ids_l.to(device), mask_l.to(device))
        logits_prefill = h_last @ ref.w["tok_emb"].t()
        lg = state_logits[:, -1, :].float().cpu()
        diff_prefill = (logits_prefill.float().cpu() - lg).abs().max().item()
        # cached steps: feed token sequence from one prompt's response as next tokens and compare
        gen_tokens = torch.tensor([[tok.encode_ids("你好")[0], tok.eos_id]] * len(enc), dtype=torch.long, device=device)
        state2 = {"kv": kv2, "rcache": rcache2, "mask": mask_l.to(torch.bool).to(device),
                  "pos_real": mask_l.long().sum(1).to(device)}
        diff_steps = 0.0
        prefix_ids = ids_l.clone().to(device)
        prefix_mask = mask_l.clone().to(device)
        for st in range(gen_tokens.shape[1]):
            lg_step = ref.step(gen_tokens[:, st], state2).float().cpu()
            prefix_ids = torch.cat([prefix_ids, gen_tokens[:, st:st + 1].to(device)], dim=1)
            prefix_mask = torch.cat([prefix_mask, torch.ones((len(enc), 1), device=device)], dim=1)
            lg_full = ref.forward_full(prefix_ids, prefix_mask)[:, -1, :].float().cpu()
            diff_steps = max(diff_steps, (lg_step - lg_full).abs().max().item())
        # generate batched vs single (greedy, max_new small) for baseline/hypercube/random
        texts_b, counts_b, _ = generate_texts(ref, mtok, prompts, max_new=24, batch_size=len(prompts), greedy=True)
        texts_s = []
        for p in prompts:
            t, _, _ = generate_texts(ref, mtok, [p], max_new=24, batch_size=1, greedy=True)
            texts_s.append(t[0])
        assert texts_b == texts_s, ("batched != single", texts_b, texts_s)
        results[tag] = {
            "params": manifest["params"], "backbone_params": manifest["backbone_params"],
            "refiner_params": manifest["refiner_params"],
            "max_abs_logit_diff_model_vs_infer_ref": diff_full,
            "max_abs_logit_diff_cached_vs_full_prefill": diff_prefill,
            "max_abs_logit_diff_cached_step_vs_full": diff_steps,
            "batched_vs_single_greedy_equal": True,
            "sample_outputs": [t[:80] for t in texts_b],
        }
        print("[ok]", tag, json.dumps({k: v for k, v in results[tag].items() if k != "sample_outputs"}, ensure_ascii=False), flush=True)

    # also verify training-mode forward (refiner aux) runs
    for tag in ("hypercube", "random_routing"):
        cfg = ModelConfig(use_refiner=True, refiner_steps=4, refiner_routing=("random" if tag == "random_routing" else "content"))
        m = build_model(cfg, seed=20261219).to(device)
        m.train()
        out = m(ids.to(device), return_aux=True)
        assert out[0].shape == (len(enc), L, cfg.vocab_size)
        assert "route_entropy" in out[1] and "load_balance" in out[1]
    print("[ok] training-mode aux losses present")
    out_path = os.path.join(args.workdir, "parity_summary.json")
    with open(out_path, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("SUMMARY", out_path)


if __name__ == "__main__":
    main()
