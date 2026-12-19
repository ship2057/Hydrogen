# Hydrogen H2 tiny-LLM .h2m (H2M1) Specification

Status: **final contract** for the H2 tiny LLM (from-scratch causal Transformer).
Authoritative implementation: `infer_ref.py` (Python reference) and `model.py` (training).
All multi-byte integers are **little-endian**. All tensor data is **float32** (dtype=0).
No PyTorch/Python is required at the end side; `.h2m` is self-describing.

## 1. Binary layout

```
offset 0    : 64-byte header
  [0:4]     magic  "H2M1"
  [4:8]     version u32 = 1
  [8:12]    manifest_len u32 (bytes, UTF-8 JSON)
  [12:16]   weights_len u32 (bytes, concatenated f32 tensors)
  [16:20]   total_len u32 = 64 + manifest_len + weights_len + 32
  [20:24]   dtype u32 = 0 (float32); other values reserved
  [24:64]   reserved, zero
offset 64   : manifest JSON (manifest_len bytes)
offset 64+manifest_len : weights blob (weights_len bytes)
trailer     : 32 bytes = sha256(header || manifest || weights blob)
```
Offsets of individual tensors in the manifest are **relative to the start of the weights blob**.
`weights_sha256` in the manifest is sha256 of the weights blob; each tensor also carries its own sha256.

## 2. Model config (manifest `config`)

```
vocab_size=4096, d_model=512, n_layers=6, n_heads=8, n_kv_heads=8 (MHA, no GQA),
head_dim=64, ffn_dim=1408, rope_theta=10000.0, max_seq=512, norm_eps=1e-5,
tie_embeddings=true (no lm_head tensor), qkv_bias=false,
rope_style="half", swiglu="gate_up", attention_scale="1/sqrt(head_dim)",
norm="rmsnorm"
```
Backbone: 21,371,392 params. Hypercube refiner (if `use_refiner`): +86,529 params.
`variant` values: `baseline` (no refiner = no_exec T=0), `hypercube` (T=4 content routing), `random_routing` (break-hypercube; fixed random routing, T=4).

## 3. Tensor names and layout

Every 2D weight is **row-major [out_features, in_features]**, applied as `y = W @ x`.

| name | shape | notes |
|---|---|---|
| `tok_emb` | [4096, 512] | token embedding; also LM head (tied): `logits = h @ tok_emb^T` |
| `layers.{i}.attn_norm` | [512] | RMSNorm weight |
| `layers.{i}.wq` | [512, 512] | Q projection (8 heads x 64) |
| `layers.{i}.wk` | [512, 512] | K projection |
| `layers.{i}.wv` | [512, 512] | V projection |
| `layers.{i}.wo` | [512, 512] | output projection |
| `layers.{i}.ffn_norm` | [512] | RMSNorm weight |
| `layers.{i}.w_gate` | [1408, 512] | SwiGLU gate |
| `layers.{i}.w_up` | [1408, 512] | SwiGLU up |
| `layers.{i}.w_down` | [512, 1408] | SwiGLU down |
| `norm` | [512] | final RMSNorm weight |
| `refiner.node_init` | [8, 64] | only if use_refiner |
| `refiner.w_v` | [64, 512] | token -> node value |
| `refiner.w_r` | [8, 512] | token -> routing logits |
| `refiner.w_a` | [64, 64] | aggregated value -> node state |
| `refiner.w_g` | [64, 64] | node self gate |
| `refiner.w_m` | [64, 64] | neighbor message |
| `refiner.w_up` | [64, 64] | node update |
| `refiner.w_o` | [512, 64] | node state -> hidden correction |
| `refiner.alpha` | [1] | residual scale (scalar) |
| `refiner.rand_route` | [512, 8] | fixed routing probabilities per position (used only if routing="random") |

Tensors appear in the weights blob in the order listed above (tok_emb; layers 0..5 each in the
order attn_norm, wq, wk, wv, wo, ffn_norm, w_gate, w_up, w_down; norm; refiner.* in the order above).

## 4. Forward semantics

Let x be [B, T, 512].

1. `x = tok_emb[input_ids]`.
2. Position ids: 0,1,...,T-1 for unpadded sequences. For batched left-padded inference, position of a
   real token = (# real tokens before it, including itself) - 1; pad tokens get position 0 and are masked.
3. For each layer i:
   - `h = RMSNorm(x, attn_norm)` where `RMSNorm(x,w) = w * x / sqrt(mean(x^2, dim=-1) + eps)` (no mean subtraction, no bias).
   - `q = h @ wq^T`, `k = h @ wk^T`, `v = h @ wv^T`; reshape to heads: [B, 8, T, 64].
   - RoPE (half-split): for head vector x with half d/2=32, `rotate_half(x) = concat(-x[..., 32:], x[..., :32])`; with
     `inv_freq[j] = theta^(-2j/64)` (j=0..31), `angle = pos * inv_freq`, `cos = cos(concat(angle, angle))`, `sin = sin(concat(angle, angle))`:
     `q = q*cos + rotate_half(q)*sin` (same for k). Apply to q and k only, before caching.
   - Causal attention: `scores = (q @ k^T) / sqrt(64)`; mask future keys and pad keys with `-1e9` (additive); softmax over keys; `o = attn @ v`. No bias, no dropout, no GQA.
   - `x = x + o @ wo^T`.
   - `h = RMSNorm(x, ffn_norm)`; `x = x + (silu(h @ w_gate^T) * (h @ w_up^T)) @ w_down^T` (gate_up order).
4. `h = RMSNorm(x, norm)` (final norm).
5. If `use_refiner`: `h = HypercubeRefiner(h)` (see section 5); else unchanged.
6. `logits = h @ tok_emb^T` [B, T, 4096]. For greedy decoding use logits at the last real position.

KV cache for decoding is exact: layer caches store post-RoPE k and v for all positions (including
masked pad positions with position 0); each new token is at position = number of real tokens so far.

## 5. Hypercube token refiner (Q3 cube, 8 nodes, dim 64, T=4)

Runs on the final normed hidden state h [B, T, 512]. Let N=8, Dn=64, T=4, tau=1.0.
Cube edges: node n has neighbors `n ^ (1<<b)` for b in {0,1,2} (3 neighbors, mean over 3).

**Content routing (routing="content")**: `p[t] = softmax((h[t] @ w_r^T) / tau)` in R^8.
**Random routing (routing="random")**: `p[t] = rand_route[pos(t)]` (a fixed [512, 8] probability table; pos = real-token position, pads get p=0).

The refiner is **causal** (prefix aggregation), so full-sequence forward == cached decode:
- `v[t] = h[t] @ w_v^T` in R^64; p[t] = 0 for pad tokens.
- Prefix sums: `CP[t] = sum_{u<=t} p[u]` in R^8; `CPV[t] = sum_{u<=t} p[u] (x) v[u]` in R^{8x64}.
- `agg[t][n] = CPV[t][n] / max(CP[t][n], 1e-6)` (R^64).
- `s[t][n] = node_init[n] + agg[t][n] @ w_a^T` (R^64), for n=0..7.
- Repeat T=4 times (synchronous over nodes, independently per token position t):
  `m[t][n] = mean_{j in N(n)} s[t][j]`; `s[t][n] = s[t][n] + (silu(s[t][n] @ w_g^T + m[t][n] @ w_m^T)) @ w_up^T`.
- `corr[t] = sum_n p[t][n] * s[t][n]` (R^64); `delta[t] = corr[t] @ w_o^T` (R^512).
- `h_ref[t] = h[t] + alpha * delta[t]`.
- Cached decode keeps CP and CPV up to the previous token and updates them with the new token's p, v; the T=4 node steps and readback use the updated prefix sums for that token only. This equals full-sequence forward at the last position (verified max|delta logit| ~2e-6 in `test_parity.py`).

Aux losses used **only during training** (not exported/needed for inference):
`L = CE + 0.01 * mean_t H(p[t]) + 0.01 * (8 * sum_n (mean_t p[t][n])^2 - 1)`.
(entropy encourages sharp routing; Switch-style load balance encourages all 8 nodes to be used).
w_o is zero-initialized and alpha starts at 0.1, so training starts from the baseline function and learns the correction.

## 6. Tokenizer (byte-level BPE, trained from scratch)

Manifest `tokenizer`:
```json
{"type":"byte_bpe","vocab_size":4096,"base":"bytes","byte_offset":4,
 "special":{"pad":0,"bos":1,"eos":2,"unk":3},
 "merges":[[a,b],...],"normalize":"none","pretokenize":"none",
 "encode_algorithm":"global_bpe_min_rank_leftmost_single_merge",
 "decode_algorithm":"expand_merges_then_utf8"}
```
- ids: 0=pad, 1=bos, 2=eos, 3=unk (unk unused); raw byte b -> id 4+b; merge i -> id 260+i.
- **Encode** (no normalization, no pretokenization): UTF-8 bytes -> ids+4; then repeat:
  find the adjacent pair (i, i+1) with the smallest merge rank (index in `merges`; tie-break: leftmost i); replace that single occurrence with id 260+rank; stop when no adjacent pair appears in `merges`. (The heap implementation in `infer_ref.py` is equivalent to this naive definition.)
- **Decode**: id 4..259 -> byte id-4; id>=260 -> recursively expand to its merge's two parts; specials -> empty; concatenate bytes and decode UTF-8 (replacement on invalid).
- `normalize` = "none".

## 7. Inference protocol and prompt conventions

Prompt conventions (task disambiguation, approved by lead/data-agent/eval-agent):
- identity / dialogue: plain utterance verbatim (e.g. "你是谁").
- IR: canonical wrapper W(u) = "任务: 将意图转换为 Hypercube IR JSON
输入: " + u + "
IR:
" (u = utterance).
  All IR training rows and data/eval/ir_eval.jsonl use W(u); apply idempotently (do not double-wrap).
- code: self-contained instruction + IR (code.generate / code.patch) verbatim, no wrapper change.

1. `prompt_ids = [BOS=1] + encode(utf8(prompt_text))`.
2. Prompt budget: `max_seq - 128 = 384` tokens. If `len(prompt_ids) > 384`, keep BOS + the last 383
   tokens (drop the head, so trailing IR/signature text survives). Then generate at most
   `min(max_new, 512 - Lmax)` tokens where `Lmax` is the longest prompt in the batch.
3. Prefill; then autoregressively pick the next token: greedy argmax (temperature=0) by default;
   optional sampling with temperature / top-k. Stop when EOS (id 2) is generated or max_new reached.
4. Output text = decode(generated ids before EOS); prompt is not echoed.
5. For batched inference, left-pad with pad_id=0; pad keys are masked; real-token RoPE positions and
   random-routing positions use the real-token index (0..n-1), so batched output equals single-sequence output.

## 8. Provenance / non-negotiables

- Random initialization only (seed 20261219 in `train.py`; no pretrained or vendor weights, no Qwen fine-tuning;
  teacher outputs are data only). Tensor set contains only the names in section 3.
- Manifest fields include `model_name, variant, family, license (AGPL-3.0-or-later), created_utc, seed, params, backbone_params, refiner_params, config, tokenizer, tensors, weights_len, weights_sha256, inference`.
- License: AGPL-3.0-or-later for all new code in `llm_from_scratch/`.
