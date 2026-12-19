# H4 data audit — device/file refusal contamination check

User report: LLM refused generation with reason “无权访问设备文件” (no permission to access device files); previous dataset may be contaminated.

## Scope scanned
- `h3/data/teacher/{train,val,test}.jsonl` (7,708 rows), `h3/data/lead_identity/train_identity.jsonl`, `h3/data/raw/*.jsonl` (accepted/rejected), `h3/data/code*.jsonl`, `h3/data/ir*.jsonl`, `h3/data/memory*.jsonl`, `h3/data/h3_cells/*.jsonl`.
- Strings: exact `无权访问设备文件`; `设备文件`; `无权访问`; `无权限|没有权限|权限不足`; `无法访问设备`; `device file`; `permission|EACCES`; `read/access file/device` patterns.

## Findings (exact counts)
| pattern | count | where | interpretation |
|---|---|---|---|
| `无权访问设备文件` | **0** | — | not present verbatim |
| `设备文件` | **1** | `lead_identity/train_identity.jsonl` `lf-id-zh-00018` (identity/capability) | intentional boundary: “不能访问你的设备文件” |
| `无权访问` | 0 | — | — |
| `无权限` | 2 | teacher identity/boundary (`ref-00130`, `ref-00133`) | intentional boundary (can't read album/phone) |
| `无法访问设备` | 1 | teacher identity (`hf2-ref-0933`, can't set alarm) + val 1 (`ref-00382`, can't operate phone) | intentional boundary |
| `device file` / permission | 0 / 1 dialogue | dialogue `hf3-dlg-0420` uses word “document”, not refusal | benign |
| file/device read/access prompts | 124 | identity (111), **IR (12)**, refusal 4 etc. | IR rows are **intent=boundary** labels, not code/memory contamination |

- **IR 12 rows** (`hf2-ir-0187/0190/0194/0198/0224/irh-0094/0106/0107`, `hf3-ir-0174/0189/0213/0226`): prompt “can you access/read files” → IR `intent=boundary`, `op=reply`, desc “告知无法访问/读取文件”. These are **correct boundary-routing labels**, not teacher refusal leaks into code/IR generation. No code/memory cell contains device-file refusal.
- No file/device refusal in `code_cells.jsonl`, `ir_cells.jsonl` (IR cells are normalized intent dataset, not these prompts), `memory_cells.jsonl`; H4 does not use any teacher data.
- `data/raw/rejected_identity.jsonl` refusals are missing-Hydrogen/finish-length rejects, not device-file permission.

## Verdict
- **No evidence that code/IR/memory training data is contaminated by “无权访问设备文件”**; the only device/file rows are intentional identity/IR boundary examples.
- H4 uses **on-line synthetic datasets** (random key/value/parameter rows, random destination) only; no teacher text, no H3 cells, no RAG/LLM context. Therefore H4 is insulated from this concern.
- If the observed refusal came from an actual **model output** (e.g., H3-Lite on a file/device prompt), it is behavior of the identity-boundary policy / prompt, not proof of training-data contamination; please provide the prompt + sample id to trace. The exact “无权访问设备文件” string does not occur in any H3 teacher/lead/cells file scanned.
- **RAG cross-task leak (likely path)**: `lf-id-zh-00018` (contains 设备文件) is in the H3 RAG index; H3 eval prompt files (`results/llm/rag_eval_prompts_mid/identity_eval_rag.jsonl`) show it being retrieved into identity contexts. If a non-identity request retrieves this boundary doc, an LLM can answer “不能访问设备文件” → observed refusal. This is RAG context leakage, not training-set contamination; H4 uses no RAG/teacher data.