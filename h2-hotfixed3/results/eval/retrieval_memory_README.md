# H2-hotfixed3 memory/RAG results (`h2-hotfixed3/results/memory/`)

Canonical hotfixed3 snapshot evaluated K=3/C=600, template `Context:\n{context}\n\nQuestion: {prompt}\nAnswer:`; `[i] <path> — <snippet>`. Full design/guards/repro: `../memory/README.md`. Baselines hotfixed2 under `baseline_hotfixed2/`, hotfixed1 under `baseline_hotfixed1/`.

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
| `baseline_hotfixed2/` / `baseline_hotfixed1/` | archived prior-round results (reference, not canonical) |
| `work/` | raw Go batch JSONL per condition, queries, build logs |

## Headline numbers
- Retrieval full (raw, auto) by type:
| type | n_all | n_gold | hit@1 | hit@3 | hit@5 | hit@10 | answer_in_context | compile_any |
|---|---|---|---|---|---|---|---|---|
| identity | 412 | 412 | 0.626214 | 0.798544 | 0.84466 | 0.907767 | 0.902913 |  |
| dialogue | 152 | 152 | 0.684211 | 0.835526 | 0.888158 | 0.907895 | 0.888158 |  |
| ir | 213 | 213 | 0.779343 | 0.86385 | 0.896714 | 0.915493 | 0.896714 |  |
| code | 716 | 412 | 0.980583 | 0.980583 | 0.980583 | 0.987864 | 0.589385 | 1.0 |
| memory | 110 | 0 |  |  |  |  | 0.536364 |  |

- Conditions (ALL):
| condition | n_gold | hit@1 | hit@3 | hit@5 | hit@10 | gold_in_context | answer_in_context | avg_ctx_bytes | avg_hits_incl |
|---|---|---|---|---|---|---|---|---|---|
| full | 1189 | 0.783852 | 0.878049 | 0.906644 | 0.936922 | 0.650031 | 0.735496 | 602.63 | 2.86 |
| summary | 1189 | 0.785534 | 0.888982 | 0.91169 | 0.937763 | 0.657517 | 0.714286 | 582.47 | 2.93 |
| broken_compress | 1189 | 0.402019 | 0.53995 | 0.59714 | 0.675357 | 0.400499 | 0.387399 | 224.53 | 2.99 |
| random_retrieval | 1189 | 0.011775 | 0.042893 | 0.073171 | 0.140454 | 0.02932 | 0.186525 | 625.65 | 2.83 |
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
| full | go_inprocess | 4809 | 3 | 2.3828 | 4.7393 | 4219.15 |
| full_bm25 | go_inprocess | 4809 | 3 | 2.2274 | 4.545 | 3963.69 |
| summary | go_inprocess | 4809 | 3 | 2.1844 | 4.4442 | 3752.2 |
| broken_compress | go_inprocess | 4809 | 3 | 1.015 | 2.6295 | 2056.15 |
| random_retrieval | go_inprocess | 4809 | 3 | 0.0766 | 0.2074 | 186.41 |
| full | go_cli_cold | 20 | 1 | 30.0002 | 33.455 |  |

- Leakage audit: **PASS** (38 checks); eval containment remaining raw/norm/token3gram all 0; short prompts raw 0 (listed); val/test raw/norm/token3gram/ids 0; near-dup remaining 0; index raw byte hits for union eval prompts 0.
- Parity: 0 mismatches all conditions

## UNRUN
- No long_context eval set (long_context train rows indexed only; no long retrieval accuracy).
- LLM answer-accuracy eval with the new index, APK/runtime/Orange Pi, verifier sign-off: other owners.
- memory_eval/out-of-family code no train-doc gold (coverage/compile metrics only).
