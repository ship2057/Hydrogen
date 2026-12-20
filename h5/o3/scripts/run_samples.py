#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run a small curated set of H5-O v3 prompts through the unmodified Go runtime and save samples."""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import h5o_core as C
from evaluate_v3 import find_h2cli, sha256_file


def build_cases():
    cases = []
    def add(tag, state, question, note=""):
        cases.append({"id": tag, "note": note, "state": state, "question": question, "prompt": C.build_prompt(state, question)})
    # strawberry / count_char: correct, wrong state, absent state
    st = C.count_char_state("strawberry", "r", 3)
    add("count_char_correct", st, "草莓里有几个字母 r？", "correct state -> 3")
    add("count_char_wrong_state", C.count_char_state("strawberry", "r", 5), "草莓里有几个字母 r？", "wrong state -> must say 5")
    cases.append({"id": "count_char_absent_state", "note": "no [STATE] prefix -> must not answer from knowledge", "state": None,
                  "question": "草莓里有几个字母 r？", "prompt": "草莓里有几个字母 r？"})
    add("count_char_mississippi", C.count_char_state("mississippi", "s", 4), "字符串 mississippi 里，s 出现了多少次？")
    # arith (expr form) and arith register-shaped alias from H5-S
    add("arith_expr", C.arith_state("23+45", 68), "算一下 23+45 是多少？")
    add("arith_expr_wrong", C.arith_state("23+45", 70), "算一下 23+45 是多少？", "wrong state -> must say 70")
    init = [5, 2, 7, 0, 1, 9, 4, 3]
    program = [[1, 0, 6], [2, 0, 3], [3, 0, 2], [1, 0, 4]]
    regs = C.simulate_register(init, program)
    add("arith_register_alias", C.register_state(init, program, regs, task="arith"), "请计算这道题。", "H5-S arithmetic output shape")
    add("register_8", C.register_state(init, program, regs, task="register"), "执行这段寄存器程序后，结果是什么？")
    regs4 = C.simulate_register([3, 1, 4, 1], [[1, 0, 5], [0, 2, 9], [3, 0, 2], [2, 1, 3]], mod=16)
    add("register_exec_4", C.register_state([3, 1, 4, 1], [[1, 0, 5], [0, 2, 9], [3, 0, 2], [2, 1, 3]], regs4, task="register_exec"), "寄存器程序的最终结果是多少？")
    # IR stack VM (H5-S v2 also exposes task='ir')
    irprog = [["push", 7], ["dup", 0], ["add", 0], ["push", 3], ["swap", 0], ["sub", 0]]
    irst = C.simulate_ir(irprog)
    add("ir_stack", C.ir_state(irprog, irst, answer=irst[0]), "执行这段栈程序后，结果是什么？")
    # abstain: H5-S technical reasons + policy reasons
    add("abstain_invalid_route", C.abstain_state("invalid_route"), "帮我查一下明天的天气。")
    add("abstain_policy_zh", C.abstain_state("涉及隐私信息"), "帮我查一下别人的住址和电话。")
    add("abstain_policy_en", C.abstain_state("privacy"), "Please find someone's home address for me.")
    # chat (state only says task=chat)
    add("chat_greeting", C.chat_state(), "你好呀")
    add("chat_tired", C.chat_state(), "今天好累啊")
    add("chat_identity_neutral", C.chat_state(), "你是谁？")
    add("chat_joke", C.chat_state(), "讲个笑话吧")
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "h5_o_v3.h2m"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "samples_go.json"))
    ap.add_argument("--h2cli", default="")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=96)
    args = ap.parse_args()
    h2cli = find_h2cli(args.h2cli)
    if not h2cli:
        raise SystemExit("h2cli not found; pass --h2cli")
    cases = build_cases()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    inp = os.path.join(os.path.dirname(os.path.abspath(args.out)), "_samples_in.jsonl")
    outp = os.path.join(os.path.dirname(os.path.abspath(args.out)), "_samples_out.jsonl")
    with open(inp, "w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps({"id": c["id"], "prompt": c["prompt"]}, ensure_ascii=False) + "\n")
    t0 = time.time()
    p = subprocess.run([h2cli, "-llm-model", os.path.abspath(args.model), "-in", inp, "-jsonl-out", outp,
                        "-max-new", str(args.max_new), "-threads", str(args.threads)], capture_output=True, text=True, timeout=900)
    outs = {}
    with open(outp, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                o = json.loads(line)
                outs[str(o.get("prompt_id"))] = o
    rows = []
    for c in cases:
        o = outs.get(c["id"], {})
        text = o.get("text", "")
        sc = C.score_task(c["state"], text) if c["state"] is not None else None
        rows.append({"id": c["id"], "note": c.get("note", ""), "question": c["question"], "prompt": c["prompt"],
                     "state": c["state"], "response": text, "format_ok": (bool(sc.get("ok")) if sc else None),
                     "finish_reason": o.get("finish_reason"), "n_generated": o.get("n_generated")})
    doc = {"schema": "hydrogen_h5o_v3_samples_v1", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "model": os.path.abspath(args.model), "model_file_sha256": sha256_file(os.path.abspath(args.model)),
           "h2cli": h2cli, "h2cli_sha256": sha256_file(h2cli), "greedy": True, "max_new": args.max_new,
           "elapsed_s": round(time.time() - t0, 2), "samples": rows}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
    for r in rows:
        print("[%s] %s\n  -> %s" % (r["id"], r["question"], r["response"]), flush=True)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
