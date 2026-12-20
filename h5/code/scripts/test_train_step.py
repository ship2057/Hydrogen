import os, sys, time, torch
sys.path.insert(0, "/ship-ai/Hydrogen/h5/code/scripts")
from infer import patch_qwen2_rotary
print("visible", torch.cuda.device_count(), torch.cuda.get_device_name(0))
patch_qwen2_rotary(torch)
from transformers import AutoModelForCausalLM, AutoTokenizer
name="/ship-ai/Hydrogen/h5/code/models/Qwen2.5-Coder-1.5B-Instruct"
for attn in ("eager", "sdpa"):
    try:
        tok=AutoTokenizer.from_pretrained(name)
        m=AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, attn_implementation=attn).to("cuda:0")
        m.train()
        ids=torch.randint(0, 1000, (2, 128)).to("cuda:0")
        t=time.time()
        out=m(input_ids=ids, labels=ids)
        out.loss.backward()
        torch.cuda.synchronize()
        print(attn, "OK loss", float(out.loss), "sec", round(time.time()-t,2))
        del m, out; torch.cuda.empty_cache()
    except Exception as e:
        print(attn, "FAIL", repr(e)[:300])
