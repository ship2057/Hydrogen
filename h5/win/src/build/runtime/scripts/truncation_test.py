#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""SPEC §7 truncation-policy check: long prompt (>512 tokens) is truncated to [BOS]+last 383 tokens
(max_seq-128-1), generation steps capped at min(max_new, max_seq-len); compares h2cli vs infer_ref.py."""
import argparse, json, subprocess, sys, torch
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--h2cli", default="bin/h2cli-linux-amd64")
ap.add_argument("--ref-dir", default="../llm_from_scratch")
ap.add_argument("--out", default="../results/runtime/truncation_test.txt")
a = ap.parse_args()
sys.path.insert(0, a.ref_dir)
import infer_ref
man, tok, model = infer_ref.load_model(a.model, device="cpu")
long_p = "hello world 你好，请把 12 和 30 相加。 " * 60
full = [tok.bos_id] + tok.encode_ids(long_p)
budget = model.max_seq - 128
ids = full
if len(ids) > budget:
    ids = [tok.bos_id] + ids[-(budget - 1):]
maxnew = min(256, model.max_seq - len(ids))
gen_ref = model.generate([ids], max_new=maxnew, greedy=True, tok=tok)[0]
import tempfile, os
with tempfile.TemporaryDirectory() as td:
    inp = os.path.join(td, "in.jsonl"); outp = os.path.join(td, "out.jsonl")
    open(inp, "w", encoding="utf-8").write(json.dumps({"id": "long", "prompt": long_p}, ensure_ascii=False) + "\n")
    r = subprocess.run([a.h2cli, "-llm-model", a.model, "-in", inp, "-jsonl-out", outp, "-max-new", "256", "-threads", "1"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0:
        print("h2cli failed", r.returncode, r.stderr.decode()[-300:]); sys.exit(1)
    row = json.loads(open(outp, encoding="utf-8").readline())
lines = []
lines.append("model: %s" % a.model)
lines.append("full_prompt_tokens=%d kept_tokens=%d (SPEC §7: [BOS]+last %d) max_new_arg=256 effective_max_new=%d" % (len(full), len(ids), budget - 1, maxnew))
lines.append("go n_prompt=%d n_gen=%d finish=%s | ref n_gen=%d" % (row["n_prompt"], len(row["tokens"]), row["finish_reason"], len(gen_ref)))
lines.append("prompt_ids_equal=%s gen_ids_equal=%s text_equal=%s" % (row["prompt_token_ids"] == ids, row["tokens"] == gen_ref, row["text"] == tok.decode(gen_ref)))
ok = row["prompt_token_ids"] == ids and row["tokens"] == gen_ref and row["n_prompt"] == len(ids)
lines.append("TRUNCATION_TEST=%s" % ("PASS" if ok else "FAIL"))
txt = "\n".join(lines) + "\n"
open(a.out, "w", encoding="utf-8").write(txt)
print(txt)
sys.exit(0 if ok else 1)
