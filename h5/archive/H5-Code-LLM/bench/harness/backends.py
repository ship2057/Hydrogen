"""Model backends: OpenAI-compatible server (teacher / llama.cpp / vLLM) and HF transformers."""
import json
import time

DEFAULT_SYSTEM_NOTE = "greedy (temperature=0, n=1, seed=0)"


class BackendError(RuntimeError):
    pass


class OpenAIChatBackend:
    kind = "openai"

    def __init__(self, base_url, model, api_key="none", temperature=0.0, top_p=1.0,
                 max_tokens=1024, seed=0, http_timeout=600.0, extra_body=None, max_retries=3):
        import requests
        self._requests = requests
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.seed = seed
        self.http_timeout = http_timeout
        self.extra_body = extra_body or {}
        self.max_retries = max_retries

    def describe(self):
        return {
            "backend": "openai_chat_completions",
            "base_url": self.base_url,
            "model": self.model,
            "extra_body": self.extra_body,
            "http_timeout_s": self.http_timeout,
        }

    def generate(self, messages):
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "n": 1,
            "seed": self.seed,
            "stream": False,
        }
        payload.update(self.extra_body)
        url = self.base_url + "/chat/completions"
        headers = {"Content-Type": "application/json", "Authorization": "Bearer " + self.api_key}
        last_err = None
        for attempt in range(self.max_retries):
            t0 = time.time()
            try:
                # requests.post (new connection per call) is thread-safe; allows concurrent generation workers.
                r = self._requests.post(url, headers=headers, data=json.dumps(payload), timeout=self.http_timeout)
                latency = round(time.time() - t0, 4)
                if r.status_code != 200:
                    body = r.text[:1000]
                    if r.status_code in (400, 401, 403, 404, 422):
                        raise BackendError("HTTP %d: %s" % (r.status_code, body))
                    last_err = BackendError("HTTP %d: %s" % (r.status_code, body))
                else:
                    d = r.json()
                    choice = d["choices"][0]
                    msg = choice.get("message") or {}
                    content = msg.get("content") or ""
                    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                    if content.strip():
                        raw = content
                        source = "content"
                    elif reasoning.strip():
                        raw = reasoning
                        source = "reasoning_content"
                    else:
                        raw = ""
                        source = "empty"
                    return {
                        "raw_output": raw,
                        "content_raw": content,
                        "reasoning_content": reasoning,
                        "output_source": source,
                        "finish_reason": choice.get("finish_reason"),
                        "usage": d.get("usage") or {},
                        "latency_s": latency,
                        "error": None,
                    }
            except BackendError:
                raise
            except Exception as e:  # network/timeout/parse
                latency = round(time.time() - t0, 4)
                last_err = e
            if attempt < self.max_retries - 1:
                time.sleep(2.0 * (attempt + 1))
        raise BackendError("request failed after %d attempts: %r" % (self.max_retries, last_err))


def _patch_qwen2_rotary(torch):
    """Avoid torch 2.14+rocm broken triton 'bmm outer-product' override in Qwen2 RoPE.

    The installed torch routes 3D bmm outer products (inv_freq[B,D,1] @ pos[B,1,T])
    into a broken triton kernel. Computing the same outer product with broadcasting
    is numerically identical and bypasses that kernel.
    """
    try:
        import transformers.models.qwen2.modeling_qwen2 as mq
        cls = mq.Qwen2RotaryEmbedding
        if getattr(cls, "_h5bench_rotary_patch", False):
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
        cls._h5bench_rotary_patch = True
        return True
    except Exception:
        return False


class HFBackend:
    kind = "hf"

    def __init__(self, model_path, adapter_path=None, device="cuda:0", dtype="bfloat16",
                 enable_thinking=False, max_new_tokens=1024, temperature=0.0, top_p=1.0,
                 seed=0, trust_remote_code=True):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.model_path = model_path
        self.adapter_path = adapter_path
        self.device = device
        self.dtype_name = dtype
        self.enable_thinking = enable_thinking
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.seed = seed
        torch.manual_seed(seed)
        self.rotary_patched = _patch_qwen2_rotary(torch)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        dtype = getattr(torch, dtype)
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype, trust_remote_code=trust_remote_code)
        if adapter_path:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter_path)
            try:
                model = model.merge_and_unload()
            except Exception:
                pass
        model.to(device)
        model.eval()
        self.model = model
        self.loaded_ok = True

    def describe(self):
        return {
            "backend": "hf_transformers",
            "model_path": self.model_path,
            "adapter_path": self.adapter_path,
            "device": self.device,
            "dtype": self.dtype_name,
            "enable_thinking": self.enable_thinking,
            "qwen2_rotary_patch": self.rotary_patched,
            "transformers_version": __import__("transformers").__version__,
            "torch_version": self.torch.__version__,
        }

    def _apply_template(self, messages):
        kw = {"tokenize": False, "add_generation_prompt": True}
        tpl = getattr(self.tokenizer, "chat_template", "") or ""
        if "enable_thinking" in tpl:
            kw["enable_thinking"] = self.enable_thinking
        try:
            return self.tokenizer.apply_chat_template(messages, **kw)
        except TypeError:
            kw.pop("enable_thinking", None)
            return self.tokenizer.apply_chat_template(messages, **kw)

    def generate(self, messages):
        torch = self.torch
        prompt = self._apply_template(messages)
        enc = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"].to(self.device)
        attn = enc.get("attention_mask")
        if attn is not None:
            attn = attn.to(self.device)
        t0 = time.time()
        with torch.no_grad():
            out = self.model.generate(
                input_ids=input_ids,
                attention_mask=attn,
                do_sample=False,
                num_beams=1,
                max_new_tokens=self.max_new_tokens,
                pad_token_id=(self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id),
            )
        latency = round(time.time() - t0, 4)
        gen_ids = out[0][input_ids.shape[1]:]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        return {
            "raw_output": text,
            "content_raw": text,
            "reasoning_content": "",
            "output_source": "content" if text.strip() else "empty",
            "finish_reason": "stop",
            "usage": {"prompt_tokens": int(input_ids.shape[1]), "completion_tokens": int(gen_ids.shape[0])},
            "latency_s": latency,
            "error": None,
        }


def build_backend(args, max_tokens=None):
    if args.backend == "openai":
        extra = {}
        if getattr(args, "extra_body", None):
            extra = json.loads(args.extra_body)
        if getattr(args, "disable_thinking", False):
            extra.setdefault("chat_template_kwargs", {})["enable_thinking"] = False
        return OpenAIChatBackend(
            base_url=args.base_url,
            model=args.model,
            api_key=getattr(args, "api_key", "none") or "none",
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=max_tokens or args.max_tokens,
            seed=args.seed,
            http_timeout=getattr(args, "http_timeout", 600.0),
            extra_body=extra,
        )
    if args.backend == "hf":
        return HFBackend(
            model_path=args.model_path,
            adapter_path=getattr(args, "adapter_path", None),
            device=getattr(args, "device", "cuda:0"),
            dtype=getattr(args, "dtype", "bfloat16"),
            enable_thinking=bool(getattr(args, "enable_thinking", False)),
            max_new_tokens=max_tokens or args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
        )
    raise ValueError("unknown backend " + str(args.backend))
