#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build trial_runner/worker_train_trial_r3.py from canonical llm_train/train_trial.py + R3 task-bucket proxy/ablation hooks.
Usage: python build_worker_r3.py <canonical_train_trial.py> <out_worker.py>
llm_train/train_trial.py is NOT modified.
"""
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src, encoding="utf-8").read()

# 1) provenance header + HERE + import bucket module
old = '"""H2-hotfix trial/final trainer with RAG-formatted prompts.'
new = '"""H2-hotfix3 R3 trial worker (trial_runner/worker_train_trial_r3.py).\n\nCOPY of canonical llm_train/train_trial.py with R3 additions only:\n  - task-bucket proxy + per-trial ablations (trial_runner/r3_bucket_proxy.py);\n  - primary_metric = proxy_task_composite (higher better), val_loss only for early stopping.\nllm_train/train_trial.py is untouched. Source sha256 recorded in data_version.json.\n\nOriginal docstring: H2-hotfix trial/final trainer with RAG-formatted prompts.'
assert old in s
s = s.replace(old, new, 1)
old = 'HERE = os.path.dirname(os.path.abspath(__file__))'
new = 'HERE = "/ship-ai/Hydrogen/h2-hotfixed3/llm_train"  # worker copy lives in trial_runner; import llm_train modules\nsys.path.insert(0, "/ship-ai/Hydrogen/h2-hotfixed3/trial_runner")\nimport r3_bucket_proxy as R3'
assert old in s
s = s.replace(old, new, 1)

# 2) greedy_ex with use_refiner / routing ablation support
old = '''def parse_json_obj(s):'''
new = '''def greedy_ex(model, tok, prompt, max_new, device, use_refiner=None):
    """Greedy decode with optional refiner disable (use_refiner=False) for ablations."""
    model.eval()
    p = tok.encode_ids(prompt)
    max_seq = int(getattr(model.cfg, "max_seq", 1024))
    budget = max(64, max_seq - 128)
    e = [BOS_ID] + p
    if len(e) > budget:
        e = [BOS_ID] + e[-(budget - 1):]
    ids = torch.tensor([e], dtype=torch.long, device=device)
    out = []
    max_new = min(max_new, max_seq - ids.shape[1])
    for _ in range(max_new):
        logits = model(ids, use_refiner=use_refiner) if use_refiner is not None else model(ids)
        nxt = int(torch.argmax(logits[0, -1]).item())
        if nxt == EOS_ID:
            break
        out.append(nxt)
        ids = torch.cat([ids, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
    model.train()
    return tok.decode(out)


def parse_json_obj(s):'''
assert old in s
s = s.replace(old, new, 1)

# 3) proxy call -> R3 buckets + ablations
old = '''    proxy = {}
    if cfg.get("proxy_eval", True):
        try:
            # proxy metrics: best-val checkpoint, or the FINAL checkpoint when early_stop is disabled
            best_path = os.path.join(args.out, "last.pt" if patience == 0 else "best.pt")
            if os.path.exists(best_path):
                bck = torch.load(best_path, map_location="cpu", weights_only=False)
                model.load_state_dict(bck["model"], strict=True)
                model.to(device)
                proxy["proxy_model"] = ("final@" if patience == 0 else "best@") + str(bck.get("step"))
            proxy = run_proxy(model, tok, cfg, device, data_dir)
            proxy["proxy_model"] = ("final@" if patience == 0 else "best@") + str(best_step)
        except Exception as e:
            proxy = {"proxy_error": "%s: %s" % (type(e).__name__, str(e)[:200])}'''
new = '''    proxy = {}
    if cfg.get("proxy_eval", True):
        try:
            # proxy metrics: best-val checkpoint, or the FINAL checkpoint when early_stop is disabled
            best_path = os.path.join(args.out, "last.pt" if patience == 0 else "best.pt")
            if os.path.exists(best_path):
                bck = torch.load(best_path, map_location="cpu", weights_only=False)
                model.load_state_dict(bck["model"], strict=True)
                model.to(device)
                proxy["proxy_model"] = ("final@" if patience == 0 else "best@") + str(bck.get("step"))
            proxy, proxy_rich = R3.run_proxy_r3(model, tok, cfg, device, data_dir, build_prompt, greedy, greedy_ex, args.out)
            proxy["proxy_model"] = ("final@" if patience == 0 else "best@") + str(best_step)
        except Exception as e:
            import traceback
            traceback.print_exc()
            proxy = {"proxy_error": "%s: %s" % (type(e).__name__, str(e)[:300])}'''
assert old in s
s = s.replace(old, new, 1)

# 4) primary metric declaration (task composite) after metrics.update(proxy)
old = '''    metrics.update(proxy)
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:'''
new = '''    metrics.update(proxy)
    if "proxy_task_composite" in metrics and metrics.get("proxy_task_composite") is not None:
        metrics["primary_metric"] = metrics["proxy_task_composite"]
        metrics["primary_metric_name"] = "task_composite"
        metrics["higher_is_better"] = True
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:'''
assert old in s
s = s.replace(old, new, 1)

# 5) done line includes task composite
old = '''    print("[done]", json.dumps({k: metrics[k] for k in ("tag", "variant", "params", "steps_run", "best_val_loss", "best_step", "final_val_loss", "elapsed_s", "early_stopped") if k in metrics}, ensure_ascii=False)'''
new = '''    print("[done]", json.dumps({k: metrics[k] for k in ("tag", "variant", "params", "steps_run", "best_val_loss", "best_step", "final_val_loss", "elapsed_s", "early_stopped", "proxy_task_composite", "primary_metric_name") if k in metrics}, ensure_ascii=False)'''
assert old in s
s = s.replace(old, new, 1)

open(dst, "w", encoding="utf-8").write(s)
print("[build_worker_r3] wrote", dst, "from", src, "len", len(s))
