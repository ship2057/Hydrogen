"""LoRA SFT for Qwen2.5-Coder-1.5B-Instruct on H5 code + UNKNOWN trajectories."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from infer import patch_qwen2_rotary


def load_examples(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="train SFT jsonl (messages)")
    ap.add_argument("--dev", default="", help="optional dev SFT jsonl")
    ap.add_argument("--model", default="/ship-ai/Hydrogen/h5/code/models/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--out", default="/ship-ai/Hydrogen/h5/code/models/student-lora-v1")
    ap.add_argument("--merged-out", default="/ship-ai/Hydrogen/h5/code/models/student-merged-v1")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=1152)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--logging-steps", type=int, default=5)
    ap.add_argument("--save-strategy", default="epoch")
    ap.add_argument("--no-merge", action="store_true")
    ap.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"])
    ap.add_argument("--gc", action="store_true", help="gradient checkpointing")
    args = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
    from peft import LoraConfig, get_peft_model

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.merged_out)), exist_ok=True)
    torch.manual_seed(args.seed)
    patched = patch_qwen2_rotary(torch)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    examples = load_examples(args.train)
    dev_examples = load_examples(args.dev) if args.dev else []

    def encode(ex):
        msgs = ex["messages"]
        full_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        prompt_text = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        full_ids = tok(full_text, add_special_tokens=False)["input_ids"]
        prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
        # keep only the longest common prefix to be robust to template whitespace differences
        k = 0
        while k < len(prompt_ids) and k < len(full_ids) and prompt_ids[k] == full_ids[k]:
            k += 1
        labels = [-100] * k + full_ids[k:]
        if len(full_ids) > args.max_len:
            full_ids = full_ids[:args.max_len]
            labels = labels[:args.max_len]
        return {"input_ids": full_ids, "labels": labels, "attention_mask": [1] * len(full_ids)}

    train_ds = [encode(e) for e in examples]
    dev_ds = [encode(e) for e in dev_examples] if dev_examples else []
    lens = [len(x["input_ids"]) for x in train_ds]
    sup = [sum(1 for y in x["labels"] if y != -100) for x in train_ds]
    print("examples", len(train_ds), "max_len", max(lens), "mean_len", round(sum(lens) / len(lens), 1),
          "mean_supervised_tokens", round(sum(sup) / len(sup), 1), "truncated", sum(1 for x in train_ds if len(x["input_ids"]) >= args.max_len), flush=True)

    from torch.utils.data import Dataset

    class DS(Dataset):
        def __init__(self, rows):
            self.rows = rows
        def __len__(self):
            return len(self.rows)
        def __getitem__(self, i):
            return self.rows[i]

    def collator(batch):
        maxlen = max(len(x["input_ids"]) for x in batch)
        input_ids, labels, attn = [], [], []
        for x in batch:
            pad = maxlen - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [tok.pad_token_id] * pad)
            labels.append(x["labels"] + [-100] * pad)
            attn.append(x["attention_mask"] + [0] * pad)
        return {"input_ids": torch.tensor(input_ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
                "attention_mask": torch.tensor(attn, dtype=torch.long)}

    print("loading model", args.model, "rotary_patched", patched, flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, attn_implementation=args.attn)
    model = model.to("cuda:0")
    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    lora_cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                          bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    targs = TrainingArguments(
        output_dir=os.path.join(args.out, "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=args.logging_steps,
        logging_first_step=True,
        save_strategy=args.save_strategy,
        save_total_limit=2,
        bf16=True,
        report_to=[],
        seed=args.seed,
        data_seed=args.seed,
        max_grad_norm=1.0,
        dataloader_num_workers=0,
        remove_unused_columns=False,
        gradient_checkpointing=args.gc,
        gradient_checkpointing_kwargs={"use_reentrant": False} if args.gc else None,
        optim="adamw_torch",
        ddp_find_unused_parameters=False,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=DS(train_ds),
                      eval_dataset=DS(dev_ds) if dev_ds else None, data_collator=collator)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    result = trainer.train()
    elapsed = time.time() - t0
    peak_alloc = torch.cuda.max_memory_allocated() / 1e9
    peak_reserved = torch.cuda.max_memory_reserved() / 1e9
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    info = {"base_model": args.model, "train_file": args.train, "n_train": len(train_ds),
            "n_dev": len(dev_ds), "epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size,
            "grad_accum": args.grad_accum, "effective_batch": args.batch_size * args.grad_accum,
            "max_len": args.max_len, "lora_r": args.lora_r, "lora_alpha": args.lora_alpha, "attn": args.attn, "gradient_checkpointing": args.gc,
            "trainable_params": trainable, "total_params": total, "trainable_ratio": round(trainable / total, 5),
            "elapsed_s": round(elapsed, 1), "peak_vram_alloc_gb": round(peak_alloc, 2),
            "peak_vram_reserved_gb": round(peak_reserved, 2), "rotary_patched": patched,
            "train_metrics": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in result.metrics.items()},
            "log_history": trainer.state.log_history}
    with open(os.path.join(args.out, "train_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print("TRAIN_DONE", json.dumps({k: v for k, v in info.items() if k != "log_history"}), flush=True)
    if not args.no_merge:
        merged = model.merge_and_unload()
        merged.save_pretrained(args.merged_out, safe_serialization=True)
        tok.save_pretrained(args.merged_out)
        print("MERGED_SAVED", args.merged_out, flush=True)


if __name__ == "__main__":
    main()
