# H2-hotfixed memory/RAG results (`h2-hotfixed/results/memory/`)

Canonical snapshot evaluated with K=3/C=600, template `Context:\n{context}\n\nQuestion: {prompt}\nAnswer:` and `[i] <path> — <snippet>` (see `template.json`). Full design/guards/repro: `../memory/README.md` (relative to h2-hotfixed).

## Files

| File | Contents |
|---|---|
| `index_build.csv` / `index_build.json` | 3 indexes (raw/summary/broken_compress): bytes, sha256, docs/tokens/terms/postings, build ms, cmd, timestamp, deterministic rebuild runs |
| `corpus_manifest.json` / `guard_report.json` / `doc_source_map.csv` | corpus snapshot manifest, guards & doc→source mapping (copied from memory/corpus/hotfixed) |
| `eval_ingest_retrieval.csv` (~90 MB; full gold-id sets repeated per row/condition) | per query × condition: gold_doc_ids, retrieved_doc_ids top10, rank, hit1/3/5/10, mrr, latency, context_doc_ids, hits_included, context_bytes/chars/tokens, gold_doc_in_context, answer_in_context, keyword coverage, answer_snippet_included, compile_any, code_in_context, template_id |
| `per_query_retrieval.csv` | same rows (full column set) |
| `retrieval_accuracy.csv` | full condition × query_type: n, hit@1/3/5/10, mrr@10 |
| `ablations_rag.csv` | conditions full/summary/broken_compress/random_retrieval/no_memory/full_bm25 × query_type: hit@k, context/gold/answer coverage, compile, avg context |
| `rag_answer_coverage.csv` | per condition × query_type coverage & context stats (same as ablations without index/mode) |
| `compression_retrieval.csv` | raw/summary/broken × query_type: hit@k, answer_in_context, stored_token_ratio, index_bytes |
| `latency.csv` | warm in-process (3 runs per condition, p50/p95 + per-run), cold CLI incl. load, batch wall |
| `parity_go_vs_python.csv` | Go CLI vs Python reference per condition: doc/score/snippet/mode mismatches |
| `rag_prompts_{full,summary,broken_compress,random_retrieval,no_memory,full_bm25}.jsonl` | per query: query, hits/top_hits, context, augmented_prompt, context_doc_ids, bytes/chars/tokens, template, K/C |
| `rag_golden.jsonl` | probe queries (from train docs + first eval per type): top-5 hits, snippet, context, augmented_prompt (android/h2cli cross-check) |
| `template.json` | machine-readable RAG spec (template, line format, K/C, snippet spec, context builder, random seed/mapping, conditions) |
| `leakage_audit.csv` / `leakage_audit.json` | guards: train-only sources, eval id/prompt/qline/long-substring/answer/near-dup, index byte scan, CLI flags, query-only, source scan |
| `memory_audit_summary.json` | full summary: counts, index hashes, build, parity, determinism, ablations, latency, leakage, claims |
| `base_k3c600/` | retired base-data RAG reference run (base index NOT shipped; see memory README base finding) |
| `work/` | raw Go batch JSONL per condition, queries, build logs, golden probe files |

## Columns of `eval_ingest_retrieval.csv`

`dataset,subset,qid,query,query_type,subtype,condition,index,mode,runtime,has_gold,gold_doc_ids,gold_doc_ids_secondary,gold_match,retrieved_doc_ids,rank,rank_secondary,hit1,hit3,hit5,hit10,mrr,latency_ms,context_doc_ids,hits_included,context_bytes,context_chars,context_h2tok_tokens,gold_doc_in_context,answer_in_context,answer_in_topk_snippets,keyword_coverage_context,keyword_coverage_topk,answer_snippet_included,compile_any_topk,code_in_context,keywords,template_id`

- Primary retrieval row: `condition=full,index=raw,mode=auto,runtime=go_inprocess`. Ablations: condition summary/broken_compress/random_retrieval/no_memory/full_bm25. `no_memory`: rank/hit/latency blank (no retrieval), context empty, answer coverage 0.
- hit: rank = 1-based first gold_doc_id in top-10; hit@k = 0<rank<=k; mrr=1/rank; has_gold=false for out-of-family code / memory (no train-doc gold).
- Context fields describe the RAG prompt actually built at K=3/C=600 (context_doc_ids = hits injected after budget; context_bytes = base runtime used-bytes; answer_in_context = gold keyword (expected_contains / intent / retrieval-key or family) present in context).

## Headline numbers

- Retrieval full (raw, auto), per type:
| type | n_all | n_gold | hit@1 | hit@3 | hit@5 | hit@10 | answer_in_context | compile_any |
|---|---|---|---|---|---|---|---|---|
| identity | 412 | 412 | 0.570388 | 0.779126 | 0.854369 | 0.927184 | 0.927184 |  |
| dialogue | 152 | 152 | 0.565789 | 0.710526 | 0.763158 | 0.822368 | 0.835526 |  |
| ir | 213 | 203 | 0.610837 | 0.788177 | 0.871921 | 0.891626 | 0.784038 |  |
| code | 366 | 209 | 0.971292 | 0.971292 | 0.976077 | 0.980861 | 0.554645 | 1.0 |
| memory | 110 | 0 |  |  |  |  | 0.518182 |  |

- Conditions (ALL):
| condition | n_gold | hit@1 | hit@3 | hit@5 | hit@10 | gold_in_context | answer_in_context | avg_ctx_bytes | avg_hits_incl |
|---|---|---|---|---|---|---|---|---|---|
| full | 976 | 0.663934 | 0.811475 | 0.869877 | 0.914959 | 0.628093 | 0.747007 | 614.77 | 2.82 |
| summary | 976 | 0.691598 | 0.82582 | 0.883197 | 0.919057 | 0.640862 | 0.710295 | 577.25 | 2.89 |
| broken_compress | 976 | 0.446721 | 0.596311 | 0.652664 | 0.721311 | 0.464485 | 0.41261 | 214.04 | 2.95 |
| random_retrieval | 976 | 0.025615 | 0.070697 | 0.112705 | 0.204918 | 0.053472 | 0.276935 | 620.11 | 2.92 |
| no_memory | 0 |  |  |  |  | 0.0 | 0.0 | 0.0 | 0.0 |

- Latency:
| condition | runtime | n | runs | p50_ms | p95_ms | batch_wall_ms |
|---|---|---|---|---|---|---|
| full | go_inprocess | 3759 | 3 | 0.7878 | 1.5657 | 1040.34 |
| full_bm25 | go_inprocess | 3759 | 3 | 0.762 | 1.5051 | 984.5 |
| summary | go_inprocess | 3759 | 3 | 0.7887 | 1.6478 | 1034.9 |
| broken_compress | go_inprocess | 3759 | 3 | 0.2943 | 1.4146 | 676.94 |
| random_retrieval | go_inprocess | 3759 | 3 | 0.0589 | 0.2414 | 126.54 |
| full | go_cli_cold | 20 | 1 | 11.6084 | 12.6373 |  |

- Leakage audit: **PASS** (19 checks); guard: 0 eval ids / Q lines / long substrings / eval answer strings / near-dup remaining; short/common substrings reported: []; near-dup dropped by task: {'identity': 16, 'ir': 32, 'memory': 6}.
- Parity Go-vs-Python: all conditions 0 mismatches
- Base reference under `base_k3c600/` (retired early base index; K=3/C=600): overall hit@1/3/5/10 66.83/75.88/78.39/79.90 (identity 34.48/62.07/72.41/75.86, IR 50/56/56/56, code 81.67/87.5/89.17/90.83). Not shipped; base finding in memory README.

## UNRUN

- LLM answer-accuracy eval using these RAG prompts: owned by llm/eval agents (memory layer supplies retrieval/context/ablations + precomputed prompts).
- Device/Android/Orange Pi/thermal/energy; runtime RAG cross-check with android hotfixed binary (pending); base index retired.
- memory_eval and out-of-family code lack train-doc gold (reported as no-gold; context/compile metrics only).
