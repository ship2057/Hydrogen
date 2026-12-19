# H2-hotfixed2 memory/RAG results (`h2-hotfixed2/results/memory/`)

Canonical hotfixed2 snapshot evaluated K=3/C=600, template `Context:\n{context}\n\nQuestion: {prompt}\nAnswer:`; `[i] <path> — <snippet>`. Full design/guards/repro: `../memory/README.md`. Baseline hotfixed1 under `baseline_hotfixed1/`.

## Files
| File | Contents |
|---|---|
| `index_build.csv` / `index_build.json` | raw/summary/broken: bytes, sha256, docs/tokens/terms/postings, build ms, cmd, deterministic ×2 |
| `eval_ingest_retrieval.csv` / `per_query_retrieval.csv` | per query × condition full/summary/broken_compress/random_retrieval/no_memory/full_bm25: gold ids, ranks, hits, context fields, answer/compile coverage, latency |
| `retrieval_accuracy.csv` | full × query_type: n, hit@1/3/5/10, mrr@10 |
| `ablations_rag.csv` | conditions × query_type: hit@k, gold/answer coverage, avg context |
| `rag_answer_coverage.csv` | condition × query_type coverage (same schema as hotfixed1) |
| `memory_eval_retrieval_coverage.csv` | **new**: memory_eval 110 per query: kind, top-k memory doc ids, any/same-kind memory hit, memory doc in context, answer_contains/required_tokens coverage in context and in retrieved memory answers |
| `compression_retrieval.csv` | raw/summary/broken × type: hit@k, answer coverage, stored ratio, index bytes |
| `latency.csv` | warm 3 runs p50/p95, cold CLI incl. load, batch wall |
| `parity_go_vs_python.csv` | Go vs Python per condition: doc/score/snippet/mode mismatches |
| `rag_prompts_{full,summary,broken_compress,random_retrieval,no_memory,full_bm25}.jsonl` | hits/context/augmented_prompt per query |
| `rag_golden.jsonl` | probe queries (train probes incl `你是谁`/first eval per type) with top-5 hits/snippets/context |
| `template.json` | RAG spec (template, line format, K/C, snippet spec, context builder, random mapping, conditions) |
| `leakage_audit.csv` / `leakage_audit.json` | guards incl containment-0, union eval prompt scan, val/test, answers, ids, query-only, source scan |
| `corpus_manifest.json` / `guard_report.json` / `doc_source_map.csv` | copies for audit |
| `memory_audit_summary.json` | full summary incl memory_coverage |
| `baseline_hotfixed1/` | archived hotfixed1 results (reference, not canonical) |
| `work/` | raw Go batch JSONL per condition, queries, build logs |

## Headline numbers
- Retrieval full (raw, auto) by type:
| type | n_all | n_gold | hit@1 | hit@3 | hit@5 | hit@10 | answer_in_context | compile_any |
|---|---|---|---|---|---|---|---|---|
| identity | 412 | 412 | 0.65534 | 0.830097 | 0.866505 | 0.919903 | 0.92233 |  |
| dialogue | 152 | 152 | 0.585526 | 0.743421 | 0.802632 | 0.848684 | 0.875 |  |
| ir | 213 | 213 | 0.70892 | 0.816901 | 0.859155 | 0.887324 | 0.84507 |  |
| code | 366 | 210 | 0.961905 | 0.961905 | 0.961905 | 0.966667 | 0.551913 | 1.0 |
| memory | 110 | 0 |  |  |  |  | 0.536364 |  |

- Conditions (ALL):
| condition | n_gold | hit@1 | hit@3 | hit@5 | hit@10 | gold_in_context | answer_in_context | avg_ctx_bytes | avg_hits_incl |
|---|---|---|---|---|---|---|---|---|---|
| full | 987 | 0.721378 | 0.841945 | 0.87538 | 0.911854 | 0.663208 | 0.761373 | 595.33 | 2.86 |
| summary | 987 | 0.723404 | 0.848024 | 0.880446 | 0.915907 | 0.665603 | 0.735834 | 573.56 | 2.9 |
| broken_compress | 987 | 0.449848 | 0.601824 | 0.643364 | 0.707194 | 0.474062 | 0.418994 | 216.41 | 2.97 |
| random_retrieval | 987 | 0.011145 | 0.053698 | 0.085106 | 0.167173 | 0.039904 | 0.268955 | 621.86 | 2.88 |
| no_memory | 0 |  |  |  |  | 0.0 | 0.0 | 0.0 | 0.0 |

- memory_eval retrieval coverage (non-zero):
| kind | n | any_memory@3 | same_kind_memory@3 | memory_doc_in_context | ans_ctx_cov_mean | ans_ctx_any_rate | req_ctx_cov_mean | req_ctx_any_rate | ans_mem_answer_cov_mean | req_mem_answer_cov_mean |
|---|---|---|---|---|---|---|---|---|---|---|
| compression | 55 | 1.0 | 1.0 | 1.0 | 0.631818 | 1.0 | 0.631818 | 1.0 | 0.693182 | 0.693182 |
| retrieval | 55 | 1.0 | 1.0 | 1.0 | 0.045455 | 0.072727 |  |  | 0.009091 |  |
| overall | 110 | 1.0 | 1.0 | 1.0 | 0.338636 | 0.536364 | 0.631818 | 0.5 | 0.351136 | 0.693182 |

- Latency:
| condition | runtime | n | runs | p50_ms | p95_ms | batch_wall_ms |
|---|---|---|---|---|---|---|
| full | go_inprocess | 3759 | 3 | 1.608 | 3.15 | 2028.02 |
| full_bm25 | go_inprocess | 3759 | 3 | 1.5408 | 3.025 | 1950.2 |
| summary | go_inprocess | 3759 | 3 | 1.588 | 3.2257 | 2026.91 |
| broken_compress | go_inprocess | 3759 | 3 | 0.5357 | 2.0646 | 1097.49 |
| random_retrieval | go_inprocess | 3759 | 3 | 0.0635 | 0.2223 | 139.48 |
| full | go_cli_cold | 20 | 1 | 21.7619 | 23.2707 |  |

- Leakage audit: **PASS** (38 checks); eval containment remaining raw/norm/token3gram all 0; short prompts raw 0 (listed); val/test raw/norm/token3gram/ids 0; near-dup remaining 0; index raw byte hits for union eval prompts 0.
- Parity: 0 mismatches all conditions

## UNRUN
- No long_context eval set (long_context train rows indexed only; no long retrieval accuracy).
- LLM answer-accuracy eval with the new index, APK/runtime/Orange Pi, verifier sign-off: other owners.
- memory_eval/out-of-family code no train-doc gold (coverage/compile metrics only).
