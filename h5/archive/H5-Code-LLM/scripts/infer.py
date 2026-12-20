"""HF transformers inference for Qwen2.5-Coder-1.5B (base or LoRA adapter) on ROCm."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import code_from_reply, run_tests
from prompts import NEUTRAL_SYSTEM_PROMPT, STUDENT_SYSTEM_PROMPT, build_eval_messages


def patch_qwen2_rotary(torch):
    """Work around torch 2.14+rocm broken triton bmm outer-product in Qwen2 RoPE."""
    try:
        import transformers.models.qwen2.modeling_qwen2 as mq
        cls = mq.Qwen2RotaryEmbedding
        if getattr(cls, "_h5code_rotary_patch", False):
            return True

        @torch.no_grad()
        def forward(self, x, position_ids):
            b = position_ids.shape[0]
            inv_freq = self.inv_freq[None, :, None].float().expand(b, -1, 1).to(x.device)
            pos = position_ids[:, None, :].float()
            device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
            with torch.autocast(device_type=device_type, enabled=False):
                freqs = (inv_freq * pos).transpose(1, 2)
                emb = torch.cat((freqs, freqs), dim=-1)
                cos = emb.cos() * self.attention_scaling
                sin = emb.sin() * self.attention_scaling
            return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

        cls.forward = forward
        cls._h5code_rotary_patch = True
        return True
    except Exception:
        return False


class HFGenerator:
    def __init__(self, model_path, adapter_path=None, device="cuda:0", dtype="bfloat16", trust_remote_code=True):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.patched = patch_qwen2_rotary(torch)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=getattr(torch, dtype),
                                                     trust_remote_code=trust_remote_code)
        if adapter_path:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter_path)
            model = model.merge_and_unload()
        model.to(device)
        model.eval()
        self.model = model
        self.device = device
        self.model_path = model_path
        self.adapter_path = adapter_path

    def generate(self, messages_list, max_new_tokens=512, batch_size=8, temperature=0.0, max_prompt_tokens=1280):
        torch = self.torch
        tok = self.tokenizer
        outs = []
        for i in range(0, len(messages_list), batch_size):
            batch = messages_list[i:i + batch_size]
            texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch]
            enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_prompt_tokens).to(self.device)
            with torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=(temperature > 0),
                                          temperature=temperature if temperature > 0 else None,
                                          top_p=0.95 if temperature > 0 else None,
                                          pad_token_id=tok.pad_token_id)
            for j, seq in enumerate(gen):
                new = seq[enc["input_ids"].shape[1]:]
                text = tok.decode(new, skip_special_tokens=True).strip()
                outs.append({"text": text, "n_new_tokens": int(new.shape[0])})
        return outs


def evaluate_record(reply, rec, timeout=8.0):
    """Evaluate one model reply against a task record (code task or unknown sample)."""
    is_unknown = reply.strip().upper().startswith("UNKNOWN")
    out = {"is_unknown": is_unknown, "label": rec.get("label", "CODE"),
           "code": "", "compiled": False, "passed": 0, "total": 0, "all_passed": False, "error": ""}
    if rec.get("label") == "UNKNOWN":
        out["correct"] = is_unknown
        return out
    code = code_from_reply(reply)
    out["code"] = code
    if is_unknown or not code.strip():
        out["correct"] = False
        out["error"] = "abstained" if is_unknown else "no_code"
        return out
    res = run_tests(code, rec["tests"], timeout=timeout)
    out["compiled"] = bool(res.get("compiled"))
    out["passed"] = int(res.get("passed", 0))
    out["total"] = int(res.get("total", 0))
    out["all_passed"] = bool(res.get("compiled")) and res.get("passed") == res.get("total") and res.get("total", 0) > 0
    out["correct"] = out["all_passed"]
    out["error"] = str(res.get("error", ""))[:200]
    if res.get("failed"):
        out["error"] = str(res["failed"][0])[:200]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/ship-ai/Hydrogen/h5/code/models/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--input", required=True, help="JSONL with prompt or request fields")
    ap.add_argument("--output", required=True)
    ap.add_argument("--mode", choices=["auto", "code", "unknown"], default="auto")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--system-style", choices=["student", "neutral"], default="student")
    args = ap.parse_args()
    recs = []
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    recs = recs[args.offset:]
    if args.limit:
        recs = recs[:args.limit]
    done = set()
    if args.resume and os.path.exists(args.output):
        for line in open(args.output, encoding="utf-8"):
            line = line.strip()
            if line:
                try:
                    done.add(json.loads(line)["task_id"])
                except Exception:
                    pass
    todo = [r for r in recs if r.get("task_id") not in done]
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    gen = HFGenerator(args.model, args.adapter or None, dtype=args.dtype)
    print("loaded model", args.model, "adapter", args.adapter or None, "rotary_patched", gen.patched, "todo", len(todo), flush=True)
    t0 = time.time()
    fout = open(args.output, "a", encoding="utf-8")
    n = 0
    for i in range(0, len(todo), args.batch_size):
        batch = todo[i:i + args.batch_size]
        msgs = []
        for r in batch:
            user = r.get("prompt") if r.get("prompt") else r.get("request")
            if args.system_style == "neutral":
                msgs.append([{"role": "system", "content": NEUTRAL_SYSTEM_PROMPT}, {"role": "user", "content": user}])
            else:
                msgs.append(build_eval_messages(user))
        t1 = time.time()
        outs = gen.generate(msgs, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size, temperature=args.temperature)
        dt = time.time() - t1
        for r, o in zip(batch, outs):
            ev = evaluate_record(o["text"], r)
            row = {"task_id": r.get("task_id"), "source": r.get("source"), "label": ev["label"],
                   "category": r.get("category", r.get("family", "")), "reply": o["text"],
                   "n_new_tokens": o["n_new_tokens"], "eval": ev, "batch_seconds": round(dt, 2),
                   "model": args.model, "adapter": args.adapter or None}
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
            n += 1
        if (i // args.batch_size) % 5 == 0:
            print("progress %d/%d elapsed %.0fs" % (n, len(todo), time.time() - t0), flush=True)
    fout.close()
    print("DONE", n, "elapsed", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
