# H5-M — Clean-room memory layer (BM25 + AST/code symbol index)

Status: **built and evaluated** on host `ship@192.168.2.201` (remote root `/ship-ai/Hydrogen/h5/m/`, mirrored locally at `/home/ship-2057/dsh-space/tai/H5/m/`).  
No H3/H4 weights are loaded or used. H5-M returns **candidates/evidence only**; it does not generate answers.

## 1. What is here

| Path | Contents |
|---|---|
| `scripts/h5m_tokenize.py` | Shared BM25 tokenizer (`h5m_tok_v1`) |
| `scripts/build_corpus.py` | Real-corpus reader, dedupe, AST/regex code chunking, text chunking, symbol extraction |
| `scripts/build_bm25.py` | BM25 inverted-index builder (numpy; uses `/ship-ai/venv/bin/python`) |
| `scripts/h5m_api.py` | Retrieval API: `H5Memory.search / symbol_lookup / get_chunk / stats` |
| `scripts/query.py` | CLI query/eval helper (JSON candidates) |
| `scripts/serve_http.py` | Optional stdlib HTTP API (`/health`, `/stats`, `/search`, `/symbol`) |
| `scripts/eval_h5m.py` | Recall@k / MRR / latency / symbol-lookup evaluation |
| `scripts/run_all.sh` | Rebuild corpus -> BM25 -> eval |
| `corpus/chunks.jsonl.gz` | Ground-truth chunks with full text (89,783 records) |
| `corpus/symbols.jsonl.gz` | Symbol index (47,451 records) |
| `corpus/manifest.json` | Corpus provenance + per-source counts |
| `index/*` | BM25 index (vocab, postings, doc lengths, idf, meta, doc metadata) |
| `results/eval_results.json` | Full evaluation output |
| `results/eval_queries.jsonl` | Reproducible eval queries + relevant chunk ids |
| `logs/*.log` | Build/eval/server logs |

## 2. Corpus (real content only, nothing invented)

Total: **89,783 chunks**, **16,709,108 BM25 tokens**, **83,116,215 chars** (~79.3 MiB text), **47,451 symbols**.

| Source | Real files | Duplicates skipped | Chars | Chunks | BM25 tokens |
|---|---:|---:|---:|---:|---:|
| `code_hydrogen` (llama.cpp, h2*, h3, h4, h5 code) | 3,273 | 1,152 | 62,410,280 | 55,204 | 9,593,662 |
| `code_llamafactory` (rongqing/shared/LLaMA-Factory code) | 294 | 1 | 2,540,449 | 2,708 | 364,452 |
| `docs_hydrogen` (md/txt/rst in Hydrogen trees) | 505 | 398 | 5,182,831 | 5,769 | 785,190 |
| `docs_llamafactory` (md/txt/rst in LLaMA-Factory) | 100 | 0 (1 bad skipped) | 1,306,416 | 1,404 | 216,713 |
| `textbook_ocr` (`/ship-ai/rongqing/data/ocr_json`, 107 books) | 107 books, 14,016 pages | 0 | 9,679,864 | 16,946 | 5,245,889 |
| `h3_qa` (`/ship-ai/Hydrogen/h3/data/all.jsonl`, 7,708 rows) | 7,708 rows | 0 | 2,123,022 | 7,752 | 503,202 |

- Code files are deduplicated by SHA-1 across the Hydrogen trees and LLaMA-Factory (copies in `h2-hotfixed*` / `h3` are not indexed twice).
- `h5/m` (this index and its scripts) is excluded from the corpus so H5-M does not retrieve itself.
- h3 row task mix: identity 2,661; ir 1,773; code 1,604; memory 957; dialogue 443; long_context 270.
- Chunking: Python uses `ast` symbol spans (functions/methods/classes; decorators included); C/C++/CUDA/JS/TS/Java/Go/Rust/Shell use regex headers + brace matching, then line windows for long spans (soft caps 80 lines / 5,200 chars); docs = paragraph/line windows (<=1,100 chars); textbook OCR pages = <=900-char windows; h3 rows = one chunk each (<=2,200 chars, 44 oversized rows split). Mean chunk = 926 chars.
- Text is only reflowed at chunk boundaries; no content is synthesized or paraphrased. OCR artifacts present in the source textbooks remain in the text (e.g., broken columns on some pages).

### 1M target — honest status
- **1M tokens: exceeded.** 16,709,108 BM25 tokens (16.7x the 1M-token scale); 89,783 chunks.
- **1M chunks: NOT reached.** With the listed real corpora there are only ~83.1M chars of unique content; 1M chunks would require an average of ~83 chars/chunk (vs 926 chars now), which would cut through functions/sentences and degrade evidence quality. We chose symbol/page-level evidence granularity instead.
- Reaching 1M chunks would require adding large extra real trees outside the listed corpora (measured: `/ship-ai/comfyui` ~15.3 MB code, `/ship-ai/rongqing/shared/pyenv-vllm/lib` ~1.29 GB site-packages) with a lazy text store; that was not done because third-party site-packages would dominate and dilute H5 relevance. Current index remains ~114 MB on disk total (26 MB corpus + 88 MB index).

## 3. BM25 index

- Model: BM25 Okapi, `k1=1.5`, `b=0.75`, `idf = ln(1 + (N - df + 0.5)/(df + 0.5))`, `score = idf * tf*(k1+1) / (tf + k1*(1 - b + b*dl/avgdl))`.
- Tokenizer `h5m_tok_v1`: lowercase ASCII identifiers + snake_case/camelCase sub-tokens (full identifier also kept), numbers (len>=2), CJK character bigrams (unigram for single-char runs); punctuation dropped.
- Scale: **N = 89,783 chunks**, **V = 665,620 terms**, **P = 8,154,043 postings**, total tokens 16,709,108, avgdl 186.1, maxdl 2,161.
- Index files (`index/`, 91,207,527 bytes = 87.0 MiB): `doc_ids.npy` 32.6 MB, `term_freqs.npy` 16.3 MB, `term_offsets.npy` 5.3 MB, `vocab.json` 8.6 MB, `idf.npy` 2.7 MB, `doc_len.npy` 0.36 MB, `doc_meta.jsonl` 25.4 MB, `bm25_meta.json` 0.75 KB.
- Build time: corpus 11-12 s + BM25 8.5 s on 32 cores (Python/numpy, single process).

## 4. AST / code symbol index

- **47,451 symbols**: function 37,034; method 5,742; struct 2,934; class 1,439; enum 300; union 2.
- By language: cpp 21,623; python 9,061; c/c++ headers 8,082; c 3,140; typescript 2,498; cuda 1,530; javascript 773; go 488; shell 139; java 117.
- **Python AST symbols: 9,061** from all **1,799 Python files**; `ast.parse` failed on **0** files. C/C++/CUDA/JS/TS/Java/Go/Rust/Shell symbols (38,390) come from a clean-room regex + brace-matching parser (no tree-sitter/clang dependency); C/C++ preprocessor macros are not included in the symbol index (lines starting with `#` are skipped).
- Every symbol stores `name, qualname, kind, lang, path, start_line, end_line, chunk_id, ast, signature, doc, args`.
- Quality checks: 99.75% of symbols have the symbol name visible within the 3 source lines starting at `start_line` (the 0.25% are Python decorators or multi-line signatures); 10 random spot checks matched source; Python AST parse failures 0. Non-Python parsing is best-effort: some lambdas/macros/false positives were removed (`__attribute__`, `__declspec`-like `__*`, type keywords such as `void`), but exotic C++ constructs may still be missed or mis-scoped.
- `symbol_lookup(name)` is name-only and returns exact (case-insensitive) matches, then substring matches only when no exact match exists. On 200 random symbols: top1 0.690, top5 0.825 (duplicate static/helper names across files); on the 119 symbols whose name is unique in the index: **top1 1.000, top5 1.000**; lookup latency mean 0.0021 ms, p95 0.0082 ms.

## 5. Retrieval evaluation (real queries derived from the corpus)

Queries are sampled with seed `20261220`; 850 queries total across 4 suites. No query or relevant chunk is removed from the index, and no query content is invented. `recall@k` = fraction of queries whose relevant chunk is in top-k (eval call uses k=50); MRR uses the rank of the first relevant chunk. Latency is warm in-process search time at k=50 (index already loaded).

| Suite (n) | Mode | R@1 | R@5 | R@10 | R@20 | R@50 | MRR | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `symbol_def` (250) | bm25 | 0.440 | 0.800 | 0.876 | 0.940 | 0.980 | 0.6038 | 0.285 | 0.401 |
| `symbol_def` (250) | hybrid | **0.864** | **0.996** | **1.000** | **1.000** | **1.000** | **0.9189** | 0.291 | 0.398 |
| `symbol_def` (250) | symbol | 0.864 | 0.996 | 1.000 | 1.000 | 1.000 | 0.9183 | 0.093 | 0.182 |
| `docstring` (200) | bm25 | 0.790 | 0.980 | 0.990 | 1.000 | 1.000 | 0.8740 | 0.453 | 0.633 |
| `docstring` (200) | hybrid | 0.775 | 0.980 | 0.990 | 0.995 | 1.000 | 0.8662 | 0.461 | 0.628 |
| `textbook` (200) | bm25 | 0.900 | 0.920 | 0.925 | 0.945 | 0.955 | 0.9115 | 0.500 | 0.992 |
| `textbook` (200) | hybrid | 0.900 | 0.920 | 0.925 | 0.945 | 0.955 | 0.9115 | 0.509 | 1.001 |
| `h3_qa` (200) | bm25 | 0.930 | 0.985 | 0.990 | 1.000 | 1.000 | 0.9565 | 0.433 | 1.004 |
| `h3_qa` (200) | hybrid | 0.930 | 0.985 | 0.990 | 1.000 | 1.000 | 0.9565 | 0.437 | 1.022 |

Suite definitions and caveats:
- `symbol_def`: query = a real function/method/class/struct name (names occurring <=8 times, length >=5); relevant = the chunk holding that definition. This is the key ablation for the symbol index: BM25 alone finds call sites/docs first (R@1 0.440); adding the AST/symbol boost (`hybrid`) lifts R@1 to 0.864 and R@10 to 1.000; symbol-only lookup is comparable at lower latency.
- `docstring`: query = first sentence of a real Python docstring (>=40 chars); relevant = defining chunk. **Negative result:** hybrid is slightly worse than BM25 here (R@1 0.775 vs 0.790, MRR 0.8662 vs 0.8740) because identifier-shaped tokens inside docstrings can trigger symbol boosts; BM25 is the better default for natural-language queries.
- `textbook`: query = a verbatim sentence from a real textbook chunk; relevant = that chunk. This is a self-retrieval sanity check (easier than semantic QA), not a comprehension score.
- `h3_qa`: query = a real h3 prompt; relevant = all chunks sharing that exact prompt (duplicate prompts exist in h3 rows).
- These are retrieval-grounding numbers only; they do **not** claim end-to-end QA accuracy and involve no answer generation.
- Warm latency: search p50 **0.28-0.51 ms**, p95 **0.40-1.02 ms** at k=50. Cold CLI end-to-end: mean **956.9 ms** (min 924.1, max 970.8; includes Python start + 0.82 s index load). HTTP `/search` observed 1.3 ms warm.

## 6. API / candidates for H5-R and the H5 system

Python module (`scripts/h5m_api.py`):

```python
import sys; sys.path.insert(0, '/ship-ai/Hydrogen/h5/m/scripts')
from h5m_api import H5Memory
mem = H5Memory('/ship-ai/Hydrogen/h5/m')          # ~0.8 s load, then warm
res = mem.search('ggml_backend_registry', k=10, mode='hybrid', source='code_hydrogen')
# mode: 'bm25' (default natural-language retrieval) | 'hybrid' (BM25 + symbol-definition boost) | 'symbol'
# filters: source / sources=[...] / dtype='code'|'doc'|'textbook'|'qa'; return_text=False gives snippet
res = mem.search('有丝分裂 细胞周期', k=5, source='textbook_ocr')
syms = mem.symbol_lookup('llama_model_load', limit=20)   # AST/symbol index lookup
```

Each candidate (JSON-serializable) contains: `rank, score, bm25_score, symbol_hit, chunk_id, source, type, path, lang, start_line, end_line, symbol, kind, n_tokens, text` (or `snippet`), plus `book/page/title/row_id/task/split` where applicable. The response is `{query, mode, k, latency_ms, n_terms, candidates:[...]}`.

Sources for filtering: `code_hydrogen`, `code_llamafactory`, `docs_hydrogen`, `docs_llamafactory`, `textbook_ocr`, `h3_qa`.

CLI:

```bash
cd /ship-ai/Hydrogen/h5/m/scripts
/ship-ai/venv/bin/python query.py --query 'ggml_backend_registry' --k 5 --mode hybrid --no-text --pretty
/ship-ai/venv/bin/python query.py --query '有丝分裂 细胞周期' --k 5 --source textbook_ocr --pretty
/ship-ai/venv/bin/python query.py --symbol llama_model_load --k 5
/ship-ai/venv/bin/python query.py --stats
```

HTTP API (currently running on the remote host, `0.0.0.0:8765`, PID in `logs/http_api.pid`, log `logs/http_api.log`):

```bash
curl -s 'http://127.0.0.1:8765/health'
curl -s 'http://127.0.0.1:8765/search?q=ggml_backend_registry&k=5&mode=hybrid&text=0'
curl -s 'http://127.0.0.1:8765/search?q=有丝分裂%20细胞周期&k=5&source=textbook_ocr'
curl -s 'http://127.0.0.1:8765/symbol?name=llama_model_load&limit=5'
# restart if needed:
cd /ship-ai/Hydrogen/h5/m/scripts && nohup /ship-ai/venv/bin/python serve_http.py --host 0.0.0.0 --port 8765 > ../logs/http_api.log 2>&1 &
```

Note for H5-APK: this index is custom (`vocab.json` + `.npy` postings + `chunks.jsonl.gz`), **not** `h2mi`/`h2mem`-loadable. The APK should keep using the H3 RAG index labelled `H5-M baseline = H3 RAG/BM25 index (not new H5-M)`; H5-M is available host-side for H5-R/H5 system evaluation.

## 7. Reproduce / verify

```bash
# full rebuild + eval on host (numpy venv required for BM25/eval)
cd /ship-ai/Hydrogen/h5/m/scripts && bash run_all.sh
# or step by step
python3 build_corpus.py && /ship-ai/venv/bin/python build_bm25.py && /ship-ai/venv/bin/python eval_h5m.py
# quick check
/ship-ai/venv/bin/python query.py --query 'ggml_backend_registry' --k 3 --mode hybrid --no-text --pretty
cat /ship-ai/Hydrogen/h5/m/results/eval_results.json
```

`eval_results.json` holds full numbers, per-suite miss examples, index file bytes, symbol counts and notes. `eval_queries.jsonl` holds the 850 queries and relevant chunk ids.

## 8. Known limitations / next steps

- 1M chunks not reached (see section 2); 1M tokens exceeded. If a literal 1M-chunk index is required, add `/ship-ai/comfyui` (15 MB code) and selected site-packages with a lazy text store, and re-run `build_corpus.py` + `build_bm25.py`; expect a multi-GB index and slower cold load.
- Non-Python symbol extraction is heuristic (no full C++ AST): false positives were reduced but not eliminated; Python symbols are AST-exact (0 parse failures).
- Evaluation is retrieval-grounding (real queries + corpus-derived ground truth), not semantic QA; the textbook and h3 suites are self-retrieval-style and duplicate-heavy.
- Retrieval is lexical (BM25 + identifier splitting + CJK bigrams); no embeddings/reranker. `hybrid` is recommended for symbol/code-identifier queries, plain `bm25` for natural-language queries.
