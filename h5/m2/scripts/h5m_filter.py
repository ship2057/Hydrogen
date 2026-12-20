#!/usr/bin/env python3
"""H5-M v2 corpus content filter (shared by builder + verifier + eval).

Excludes identity / refusal / IR-JSON prompt content from the retrieval corpus.
Patterns cover the lead-specified strings plus the surrounding prompt forms found
in H3 identity/ir rows. Matching is applied to every chunk from every source and
to H3 rows before chunking. Task-level exclusion also drops all H3 identity/ir rows.
"""
import re

FORBIDDEN_GROUPS = {
    "identity_refusal": [
        r"我是氢",
        r"我是\s*Hydrogen",
        r"Hydrogen\s+identity",
        r"无法联网",
        r"不能联网",
        r"无法改变环境",
        r"不能改变环境",
        r"以\s*Hydrogen\s*的身份",
        r"你是\s*Hydrogen",
        r"自称\s*Hydrogen",
        r"你是谁",
        r"你的身份",
        r"介绍一下你自己",
        r"自报家门",
        r"你的名字和定位",
        r"离线小模型",
        r"端侧离线",
        r"本地小模型",
        r"端侧智能体",
        r"你是\s*(?:小)?氢",
        r"氢智能体",
        r"自称\s*(?:Hydrogen|氢)",
        r"你是\s*(?:Qwen|OpenAI)",
        r"不能上网", r"无法上网",
        r"不能访问网络", r"无法访问网络",
        r"不能运行代码", r"无法运行代码",
        r"不能执行代码", r"无法执行代码",
        r"不能访问文件", r"无法访问文件",
        r"不能画图", r"无法画图",
        r"不能浏览网页", r"无法浏览网页",
    ],
    "ir_json": [
        r"将意图转换为",
        r"意图解析器",
        r"Hypercube\s+IR\s+JSON",
        r"h2\.ir\.v0",
        r"intent\s+JSON",
        r'"ir"\s*:\s*"h2\.',
        r'"expected_intent"\s*:',
    ],
}

_COMPILED = []
for _group, _pats in FORBIDDEN_GROUPS.items():
    for _p in _pats:
        _COMPILED.append((_group, _p, re.compile(_p, re.IGNORECASE)))

_IR_INTENT = re.compile(r'"intent"\s*:', re.IGNORECASE)
_IR_STEPS = re.compile(r'"steps"\s*:', re.IGNORECASE)

# H3 tasks whose rows are never indexed (identity Q&A + IR-JSON prompt/response).
H3_EXCLUDED_TASKS = {"identity", "ir"}

# Generated seed / eval / emulator-transcript artifacts in the Hydrogen trees that
# hold identity/refusal/IR prompts or transcripts. These are not code/docs and
# are excluded by path in addition to the content filter.
PATH_EXCLUDE_PATTERNS = [
    r"/data/seeds[^/]*/",
    r"/data/lead_identity/",
    r"/eval/scripts/eval_identity\.py$",
    r"/eval/scripts/make_supplement_eval\.py$",
    r"/infer/scripts/eval_lib/eval_identity\.py$",
    r"/results/eval/",
    r"/results/runtime/emulator/",
    r"/android/test_results/",
    r"/emulator/",
]
_PATH_EXCLUDE_RXS = [re.compile(p, re.IGNORECASE) for p in PATH_EXCLUDE_PATTERNS]


def path_excluded(path):
    """True if a source path is an identity/refusal/IR seed or eval artifact."""
    p = (path or "").replace("\\", "/")
    return any(rx.search(p) for rx in _PATH_EXCLUDE_RXS)


def match_forbidden(text):
    """Return (group, pattern) for the first forbidden match, else None."""
    if not text:
        return None
    for group, pat, rx in _COMPILED:
        if rx.search(text):
            return (group, pat)
    if _IR_INTENT.search(text) and _IR_STEPS.search(text):
        return ("ir_json", 'combo: "intent" + "steps"')
    return None


def is_forbidden(text):
    return match_forbidden(text) is not None


def h3_row_exclusion(row):
    """Return a reason string if the H3 row must not enter the corpus, else None."""
    task = row.get("task") or "unknown"
    if task in H3_EXCLUDED_TASKS:
        return "task:" + task
    meta = row.get("meta") or {}
    if meta.get("must_refuse") or meta.get("check_not"):
        return "meta_refusal_flag"
    prompt = (row.get("prompt") or "").strip()
    resp = (row.get("teacher_response") or row.get("response") or "").strip()
    text = ("Q: " + prompt + "\nA: " + resp).strip()
    m = match_forbidden(text)
    if m:
        return "content:" + m[0] + ":" + m[1]
    return None


def scan_text_forbidden(text):
    """Return list of (group, pattern) matches in text (for verification/eval)."""
    hits = []
    for group, pat, rx in _COMPILED:
        if rx.search(text or ""):
            hits.append((group, pat))
    if _IR_INTENT.search(text or "") and _IR_STEPS.search(text or ""):
        hits.append(("ir_json", 'combo: "intent" + "steps"'))
    return hits


if __name__ == "__main__":
    import sys
    for t in sys.argv[1:]:
        print(repr(t), "->", match_forbidden(t))
