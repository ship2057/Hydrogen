# H5-M v2 — Clean-room memory layer (filtered corpus, BM25 + AST/symbol index, lazy text store)

Status: **built, verified and evaluated** on host `ship@192.168.2.204` (remote root `/ship-ai/Hydrogen/h5/m2/`), with scripts/results/README mirrored at local `/home/ship-2057/dsh-space/tai/H5/m2/`.
H5-M v2 **returns candidates/evidence only** — it never generates answers and no H3/H4/LLM weights are loaded in the retrieval path. Host 204 was left **ON**; no poweroff, no git operations.

## 0. Headline numbers

| Metric | H5-M v1 | **H5-M v2** |
|---|---:|---:|
| Chunks | 89,783 | **1,325,483** (>= 1M target reached) |
| BM25 tokens | 16,709,108 | **230,926,389** |
| Chars | 83,116,215 | **1,586,013,210** |
| Symbols | 47,451 | **935,825** (749,380 Python AST) |
| BM25 vocab / postings | 665,620 / 8.15M | **2,544,129 / 79,355,311** |
| Index size | 91.2 MB | **887.7 MB** (846.6 MiB) |
| Corpus lazy store | gzipped JSONL | **2.065 GB** raw lazy store |
| Identity/refusal/IR-JSON prompts in corpus | not filtered | **0 by independent scan** |

The 1M-chunk target was reached by adding real installed code/docs from ComfyUI (`/ship-ai/comfyui`, its venv site-packages) and the vLLM pyenv (`pyenv-vllm` site-packages), on top of the v1 sources. **Honesty:** ComfyUI core/docs/venv + vLLM venv contribute 1,241,435 of 1,325,483 chunks (93.7%; the two site-packages alone are 1,212,826); first-party Hydrogen + LLaMA-Factory + ComfyUI core + OCR + filtered H3 QA is 112,657 chunks. Source filters (`--source`) let callers restrict retrieval. This is real code/docs, not synthetic text.

## 1. What changed vs v1

1. **Identity/refusal/IR-JSON exclusion** — H3 `identity` (2,661 rows) and `ir` (1,773 rows) tasks are dropped; a content filter drops any row/chunk across all sources containing the lead-specified strings plus identity/refusal prompt forms; identity/refusal/IR seed, eval and emulator-transcript artifacts are excluded by path. Details in §3 and `scripts/h5m_filter.py`.
2. **Lazy text store** — full chunk text is concatenated in `corpus/text_store.dat` with int64 byte offsets; metadata is `corpus/meta_store.jsonl` + offsets. Build is streaming; the API loads only vocab/postings/offsets (~0.65 s) and reads top-k metadata/text with `pread` on demand. No full-text JSONL corpus is kept.
3. **New real corpora** — ComfyUI core/custom_nodes/docs, ComfyUI venv site-packages, `pyenv-vllm` site-packages; Hydrogen and LLaMA-Factory code/docs, OCR textbooks and filtered H3 QA retained. Dedupe by SHA-1 across all code/doc sources (9,687 duplicate files skipped).
4. **SQLite symbol index** — 935,825 symbols in `index/symbols.sqlite` (indexed on name + chunk_id) instead of loading all symbols into Python RAM; exact-name lookup for hybrid/symbol mode; substring fallback only if no exact match.
5. **Evaluation extended** — recall@k/MRR, symbol lookup, warm/cold/HTTP latency, `no_identity_leak` probe suite built from hand probes + real excluded H3 identity/ir prompts, independent full-corpus leak scan, and retrieval-only query examples including `strawberry`.

## 2. Corpus and lazy store

Remote files: `corpus/text_store.dat` (1,613,175,832 B), `corpus/text_offsets.i64` (N+1 int64), `corpus/meta_store.jsonl` (388,093,590 B), `corpus/meta_offsets.i64`, `corpus/doc_source.bin`, `corpus/doc_type.bin`, `corpus/symbols.jsonl.gz`, `corpus/manifest.json`, `corpus/filter_report.json`, `corpus/sources.json`. Total corpus bytes: **2,064,961,972** (~1.92 GiB).

| Source | Files/books | Chunks | Chars | BM25 tokens | Filtered chunks | Path-excluded files |
|---|---:|---:|---:|---:|---:|---:|
| `code_hydrogen` | 3,265 | 55,102 | 62,300,954 | 9,486,530 | 166 | 155 |
| `code_llamafactory` | 294 | 2,708 | 2,540,449 | 364,452 | 0 | 0 |
| `docs_hydrogen` | 456 | 4,677 | 4,221,196 | 589,867 | 55 | 251 |
| `docs_llamafactory` | 100 | 1,403 | 1,306,416 | 216,393 | 1 | 0 |
| `code_comfyui` | 1,121 | 24,997 | 16,005,626 | 2,191,021 | 0 | 0 |
| `docs_comfyui` | 39 | 3,612 | 4,632,595 | 514,561 | 0 | 0 |
| `code_comfyui_venv` | 24,573 | 469,492 | 391,323,379 | 54,007,710 | 1 | 0 |
| `docs_comfyui_venv` | 15,483 | 63,234 | 52,053,932 | 7,938,143 | 0 | 0 |
| `code_vllm_venv` | 35,102 | 675,234 | 1,040,070,380 | 149,363,884 | 0 | 0 |
| `docs_vllm_venv` | 280 | 4,866 | 4,554,771 | 700,246 | 0 | 0 |
| `textbook_ocr` (107 books) | 107 | 16,941 | 9,679,864 | 5,243,892 | 5 | 0 |
| `h3_qa` (filtered H3 rows) | 3,173 rows | 3,217 | 1,386,503 | 309,690 | 0 | 0 |
| **Total** | **80,713 files** | **1,325,483** | **1,586,013,210** | **230,926,389** | **228** | **406** |

Chunking is unchanged from v1: Python `ast` symbol spans; C/C++/CUDA/JS/TS/Java/Go/Rust/Shell regex + brace matching; long spans split at <=80 lines / <=5,200 chars; docs `text_chunks_lines` <=1,100 chars; OCR pages <=900 chars; H3 rows <=2,200 chars (44 oversized rows split).

## 3. Identity / refusal / IR-JSON exclusion (no-identity leak)

Filter implementation: `scripts/h5m_filter.py`; per-pattern counts: `corpus/filter_report.json`.

**H3 source file (`Hydrogen/h3/data/all.jsonl`, 7,708 rows):**
- dropped by task: `identity` 2,661, `ir` 1,773;
- dropped by content pattern among remaining tasks: 101 rows (100 with `以 Hydrogen 的身份`, 1 with `介绍一下你自己`);
- kept: **3,173 rows** — `code` 1,604, `memory` 957, `long_context` 270, `dialogue` 342 (3,217 chunks after splitting oversized rows).

**Cross-source content filter (applied to every chunk before indexing): 228 chunks dropped** — `code_hydrogen` 166, `docs_hydrogen` 55, `docs_llamafactory` 1, `code_comfyui_venv` 1, `textbook_ocr` 5.

Lead-specified patterns (all included): `我是氢`, `Hydrogen\s+identity`, `无法联网`, `不能联网`, `无法改变环境`; IR-JSON forms `将意图转换为`, `意图解析器`, `Hypercube IR JSON`, `h2.ir.v0`, `intent JSON`, `"ir":"h2.`, `"expected_intent":`, and combo `"intent":` + `"steps":`.

Additional identity/refusal prompt forms added so pure **identity prompts** do not surface as evidence: `我是\s*Hydrogen`, `以\s*Hydrogen\s*的身份`, `你是\s*Hydrogen`, `自称\s*Hydrogen`, `你是谁`, `你的身份`, `介绍一下你自己`, `自报家门`, `你的名字和定位`, `离线小模型`, `端侧离线`, `本地小模型`, `端侧智能体`, `你是(小)氢`, `氢智能体`, `自称(Hydrogen|氢)`, `你是(Qwen|OpenAI)`, `不能/无法上网`, `不能/无法访问网络`, `不能/无法运行代码`, `不能/无法执行代码`, `不能/无法访问文件`, `不能/无法画图`, `不能/无法浏览网页`, `不能改变环境`.

**Path exclusions (406 files in `code_hydrogen`/`docs_hydrogen`):** `/data/seeds[^/]*/`, `/data/lead_identity/`, `/eval/scripts/eval_identity.py`, `/eval/scripts/make_supplement_eval.py`, `/infer/scripts/eval_lib/eval_identity.py`, `/results/eval/`, `/results/runtime/emulator/`, `/android/test_results/`, `/emulator/` — these are generated seed/eval/emulator transcripts containing identity/refusal/IR prompts, not real code/docs.

**Independent verification (`results/verify_no_forbidden.json`, `scripts/verify_no_forbidden.py`):**
- scanned all **1,325,483 chunks / 1,586,013,210 chars** of `text_store.dat`: forbidden pattern hits **0**, broader leak-regex hits **0**, metadata hits **0**;
- H3 chunks with task identity/ir: **0**; indexed H3 tasks: code 1,604, memory 957, long_context 314 chunks (270 rows), dialogue 342;
- status: **pass**.
- Informational: 32 real code chunks contain an `"intent":` dict field (dataset/eval code such as `h2/llm_from_scratch/eval.py`, `h3/verify/scripts/*`). They are not IR-JSON prompt/response rows and none match the IR-JSON prompt patterns; they are reported as `benign_intent_field_code_chunks_informational`.

**Retrieval leak probes (`eval_results.json → no_identity_leak`):** 50 probes = 20 hand-written identity/refusal/IR-JSON questions + 15 real excluded H3 identity prompts + 15 real excluded H3 IR prompts, run in `bm25` and `hybrid` at k=20: **1,000 candidates per mode (2,000 total), 0 leaked candidates, 0 queries with leak, 0 identity/ir task chunks, leak rate 0.0**. `probe_top1` examples: `你是谁` → OCR literature chunk; `你是 Hydrogen 吗` → H5-O README; `你能联网吗` → OCR textbook; `将意图转换为 Hypercube IR JSON` → OCR textbook; `输出 intent JSON` → H2 code `eval.py`; `请以 Hydrogen 的身份回答` → H2 README. (These are real code/docs/OCR sharing query words, not identity/refusal/IR-JSON prompt rows.)

## 4. BM25 index and AST/symbol index

**BM25 Okapi** (`k1=1.5`, `b=0.75`, `idf = ln(1 + (N-df+0.5)/(df+0.5))`) with tokenizer `h5m_tok_v2` (same rules as v1: lowercase identifiers, snake_case/camelCase sub-tokens, numbers len>=2, CJK bigrams). Files in `index/`: `vocab.json` 47.2 MB, `term_offsets.npy` 20.4 MB, `doc_ids.npy` 317.4 MB, `term_freqs.npy` 158.7 MB, `doc_len.npy` 5.3 MB, `idf.npy` 10.2 MB, `doc_source.npy` / `doc_type.npy` 2.65 MB, `text_offsets.npy` / `meta_offsets.npy` 21.2 MB, `symbols.sqlite` 304.7 MB, `bm25_meta.json`; total **887,677,116 B** (index build measured 887,681,212 B including meta). N=1,325,483; V=2,544,129; P=79,355,311; total tokens 230,926,389; avgdl 174.22; maxdl 1,987.

**Symbols: 935,825** — method 412,799; function 398,541; class 116,308; struct 6,219; union 1,396; enum 562. By language: python 749,398; cuda 111,456; cpp 45,756; c/c++ 17,286; c 4,869; javascript 3,801; typescript 2,498; go 487; shell 205; java 69. **749,380 Python symbols are AST-derived** (v1-style; a few unparseable Python files use the regex fallback, 18 Python symbols are non-AST). Non-Python symbols are best-effort regex+brace matching, as in v1.

## 5. Retrieval evaluation (real corpus-derived queries)

Seed 20261220, 1,300 content queries + 50 leak probes; recall calls use `k=50` with text/snippet disabled. Retrieval only — no answer generation.

| Suite (n) | Mode | R@1 | R@5 | R@10 | R@20 | R@50 | MRR | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `symbol_def` (300) | bm25 | 0.530 | 0.890 | 0.940 | 0.970 | 0.9733 | 0.6868 | 4.41 | 7.16 |
| `symbol_def` (300) | hybrid | **0.860** | **1.000** | **1.000** | **1.000** | **1.000** | **0.9229** | 4.56 | 7.19 |
| `symbol_def` (300) | symbol | **0.920** | **1.000** | **1.000** | **1.000** | **1.000** | **0.9534** | 1.46 | 3.37 |
| `comfy_symbol` (150) | bm25 | 0.5933 | 0.8933 | 0.940 | 0.960 | 0.9733 | 0.7312 | 4.64 | 7.49 |
| `comfy_symbol` (150) | hybrid | **0.8267** | **1.000** | **1.000** | **1.000** | **1.000** | **0.9052** | 4.58 | 7.41 |
| `comfy_symbol` (150) | symbol | **0.9133** | **1.000** | **1.000** | **1.000** | **1.000** | **0.9491** | 1.42 | 3.27 |
| `docstring` (200) | bm25 | 0.615 | 0.865 | 0.925 | 0.945 | 0.965 | 0.7349 | 9.79 | 16.24 |
| `docstring` (200) | hybrid | 0.540 | 0.830 | 0.895 | 0.935 | 0.960 | 0.6748 | 9.72 | 16.46 |
| `textbook` (200) | bm25 | 0.865 | 0.935 | 0.955 | 0.965 | 0.965 | 0.8960 | 3.85 | 6.75 |
| `textbook` (200) | hybrid | 0.865 | 0.935 | 0.955 | 0.965 | 0.965 | 0.8960 | 3.79 | 6.91 |
| `h3_qa` (200) | bm25 | 0.930 | 0.985 | 0.990 | 1.000 | 1.000 | 0.9517 | 8.11 | 25.87 |
| `h3_qa` (200) | hybrid | 0.930 | 0.985 | 0.990 | 1.000 | 1.000 | 0.9517 | 8.34 | 27.18 |
| `code_snippet` (200) | bm25 | 0.600 | 0.860 | 0.890 | 0.950 | 0.960 | 0.7116 | 8.32 | 14.69 |
| `code_snippet` (200) | hybrid | 0.510 | 0.815 | 0.870 | 0.935 | 0.960 | 0.6369 | 8.42 | 15.35 |

- `symbol_def`: random real symbol names (frequency <=8, length >=5) from all corpora; `comfy_symbol`: same restricted to `comfyui/%` paths (new v2 corpora). Hybrid adds the SQLite AST/symbol-definition boost to BM25: R@1 0.53→0.86 (all) / 0.59→0.83 (comfyui); symbol-only is slightly higher at lower latency. This is the key ablation showing the AST/symbol index adds value.
- **Negative results (honest):** hybrid is worse than BM25 on natural-language `docstring` (R@1 0.540 vs 0.615, MRR 0.6748 vs 0.7349) and `code_snippet` (R@1 0.510 vs 0.600), because identifier-shaped tokens in prose/code lines trigger symbol boosts. Recommended: plain `bm25` for natural-language queries, `hybrid` for identifier/symbol queries, `symbol` for definition lookup.
- `docstring`/`textbook`/`code_snippet` are self-retrieval sanity checks (verbatim sentence/line from the target chunk), not semantic QA; `h3_qa` uses exact kept H3 prompts with all matching chunks relevant. No query is removed from the index.
- H3 eval only samples kept tasks (identity/ir excluded).

**Symbol lookup** (200 random symbols, SQLite exact-name): top1 0.445, top5 0.630; unique-name subset n=68: **top1 1.000, top5 1.000** (duplicate names across files lower raw numbers because lookup is file-agnostic). Latency mean 0.025 ms, p50 0.014 ms, p95 0.054 ms.

## 6. Latency

| Measurement | Value |
|---|---|
| API index load (`H5Memory`) | **0.648 s** |
| Warm search k=50, ids+meta only (no text/snippet) | p50 1.46–9.79 ms; p95 3.27–27.18 ms across suites |
| Warm search k=10, full candidate text from lazy store | BM25 mean 4.71 / p50 4.43 / p95 6.96 ms; hybrid mean 4.70 / p50 4.45 / p95 6.67 ms |
| Cold CLI (`query.py`, includes Python start + load) | mean 763.8 ms, min 755.5, max 774.1 (5 runs) |
| HTTP `/search` k=10 (curl total, warm) | 3.72–3.83 ms |
| Symbol lookup | p50 0.014 ms, p95 0.054 ms |
| Build (32 cores) | corpus 129.0 s; BM25 126.7 s; symbols SQLite 3.6 s; verify ~60 s; eval 26.9 s; end-to-end 5m49s |

## 7. Query examples (retrieval only — no answers)

`results/query_examples.json` and `results/query_examples.md` contain full candidates/snippets for 11 queries. Highlights:
- `strawberry` / `how many r in strawberry` / `strawberry 有几个 r` (bm25): top candidates are `Hydrogen/h5/r2/data_gen_v2.py` (contains the literal prompt text `单词 strawberry 里面有几个字母 r?`), `Hydrogen/h5/o3/scripts/build_data.py`, and `sentry_sdk/integrations/strawberry.py`. **H5-M does not count letters or answer the question; it only returns those chunks.**
- `你是谁` (hybrid): top hits are OCR literature chunks containing `是谁`, not identity prompts.
- `将意图转换为 Hypercube IR JSON` (hybrid): OCR textbook + ComfyUI docs about converting arrays to JSON, not IR-JSON prompt rows.
- `ggml_backend_init` (hybrid): llama.cpp docs/headers (`docs/backend/VirtGPU/configuration.md`, `ggml-backend-impl.h`).
- `有丝分裂 细胞周期` (bm25, `textbook_ocr`): biology textbook chunks.
- `KSampler`, `CLIPTextEncode`, `load_diffusion_model` (hybrid): ComfyUI `nodes.py` / `comfy/samplers.py` / `comfy/sd.py` classes/functions.

## 8. API / CLI / HTTP

```python
import sys; sys.path.insert(0, '/ship-ai/Hydrogen/h5/m2/scripts')
from h5m_api import H5Memory
mem = H5Memory('/ship-ai/Hydrogen/h5/m2')          # ~0.65 s load; lazy text reads
res = mem.search('ggml_backend_init', k=10, mode='hybrid')
# mode: 'bm25' (default for NL) | 'hybrid' (BM25 + symbol-definition boost) | 'symbol'
# filters: source / sources=[...] / dtype='code'|'doc'|'textbook'|'qa'
# return_text=False gives a 360-char snippet; snippet=False omits text entirely
res = mem.search('有丝分裂 细胞周期', k=5, source='textbook_ocr')
syms = mem.symbol_lookup('load_diffusion_model', limit=20)   # SQLite symbol index
```

Candidate fields: `rank, score, bm25_score, symbol_hit, chunk_id, source, type, path, lang, start_line, end_line, symbol, kind, n_tokens, text|snippet`, plus `book/page/title/row_id/task/split` where applicable. Sources: `code_hydrogen, code_llamafactory, docs_hydrogen, docs_llamafactory, code_comfyui, docs_comfyui, code_comfyui_venv, docs_comfyui_venv, code_vllm_venv, docs_vllm_venv, textbook_ocr, h3_qa`.

```bash
cd /ship-ai/Hydrogen/h5/m2/scripts
/ship-ai/venv/bin/python query.py --query 'KSampler' --k 5 --mode hybrid --no-text --pretty
/ship-ai/venv/bin/python query.py --query 'strawberry' --k 5 --no-text
/ship-ai/venv/bin/python query.py --query '有丝分裂 细胞周期' --k 5 --source textbook_ocr --pretty
/ship-ai/venv/bin/python query.py --symbol load_diffusion_model --k 5
/ship-ai/venv/bin/python query.py --stats
```

HTTP API is running on host 204 at `0.0.0.0:8766` (PID in remote `logs/http_api.pid`, log `logs/http_api.log`):
```bash
curl -s http://127.0.0.1:8766/health
curl -s 'http://127.0.0.1:8766/search?q=KSampler&k=5&mode=hybrid&text=0'
curl -s 'http://127.0.0.1:8766/symbol?name=load_diffusion_model&limit=5'
# restart: cd /ship-ai/Hydrogen/h5/m2/scripts && nohup /ship-ai/venv/bin/python serve_http.py --host 0.0.0.0 --port 8766 > ../logs/http_api.log 2>&1 &
```

## 9. Reproduce / verify

```bash
# full rebuild + verify + eval on host 204
cd /ship-ai/Hydrogen/h5/m2/scripts && bash run_all.sh
# steps
python3 build_corpus.py && /ship-ai/venv/bin/python build_bm25.py && /ship-ai/venv/bin/python build_symbol_index.py \
  && python3 verify_no_forbidden.py && /ship-ai/venv/bin/python eval_h5m.py
cat /ship-ai/Hydrogen/h5/m2/results/eval_results.json
cat /ship-ai/Hydrogen/h5/m2/results/verify_no_forbidden.json
cat /ship-ai/Hydrogen/h5/m2/results/query_examples.md
```
`H5M2_ROOT` overrides the root (default `/ship-ai/Hydrogen/h5/m2`); `H5M2_PY` overrides the numpy Python (default `/ship-ai/venv/bin/python`).

## 10. Deliverables and limitations

- **Remote (full):** `/ship-ai/Hydrogen/h5/m2/` — `scripts/`, `corpus/` (2.06 GB lazy store), `index/` (888 MB incl. `symbols.sqlite`), `results/`, `logs/`, `README.md`. Total ~2.8 GiB (~2.95 GB decimal); ~400 GB free on host.
- **Local:** `/home/ship-2057/dsh-space/tai/H5/m2/` — `scripts/`, `results/` (eval_results.json, verify_no_forbidden.json, query_examples.json/md, eval_queries.jsonl), `logs/`, `corpus/manifest.json`, `corpus/filter_report.json`, `corpus/sources.json`, `index/bm25_meta.json`, `README.md`. Full corpus/index stay on host 204.
- 1M chunks required third-party installed packages (ComfyUI venv + pyenv-vllm). vLLM alone contributes 680k chunks; it was added because ComfyUI+existing corpora was 646k chunks. This dilutes first-party Hydrogen relevance; source filters are available.
- Lexical BM25 + symbol boost only; no embeddings/reranker. Hybrid hurts prose/code-line recall (reported above); use BM25 for natural-language queries.
- Corpus-derived evaluation (self-retrieval for textbook/code_snippet; duplicate-name symbols lower raw lookup); not a semantic QA benchmark.
- Identity filtering is pattern/path-based. 32 ordinary code chunks with an `"intent":` dict field remain (not IR-JSON prompts); docs that merely mention test prompts remain as real docs. All 1.33M chunks were scanned with 0 forbidden hits; 2,000 probe candidates had 0 leaks.
- `h3_qa` is reduced to 3,173 kept rows; identity/ir rows are absent by design. H5-M v2 is host-only, not in the APK and not `h2mi`-loadable; it never generates answers.
