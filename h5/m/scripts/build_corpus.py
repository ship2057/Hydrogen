#!/usr/bin/env python3
"""H5-M clean-room corpus builder.

Builds real-corpus chunks + symbol inventory for the H5-M memory layer.
Only existing real corpora are read; no text is invented or generated:
  - code under /ship-ai/Hydrogen (llama.cpp, h2*, h3, h4, h5), deduped by sha1
  - code + docs under /ship-ai/rongqing/shared/LLaMA-Factory, deduped by sha1
  - docs (md/txt/rst) in the same trees
  - /ship-ai/rongqing/data/ocr_json textbooks (107 books, real OCR text)
  - /ship-ai/Hydrogen/h3/data/all.jsonl (7708 real rows)
Chunking: AST-based for Python; regex + brace-matching symbol boundaries for
C/C++/CUDA/JS/TS/Java/Go/Rust/Shell (line windows for long spans); paragraph /
line-window chunking for text.
"""
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter

from h5m_tokenize import tokenize, TOK_VERSION

ROOT = "/ship-ai/Hydrogen/h5/m"
HYDROGEN = "/ship-ai/Hydrogen"
RONGQING = "/ship-ai/rongqing"
LSHARED = RONGQING + "/shared/LLaMA-Factory"

SKIP_DIRS = {".git", "build", "build-rocm", "build-vulkan", "__pycache__",
             "node_modules", "models", ".venv", "venv", "dist", "build-xcframework",
             ".pytest_cache", ".mypy_cache", ".ruff_cache", "site-packages"}
CODE_EXTS = {".py", ".cpp", ".cc", ".c", ".h", ".hpp", ".cu", ".cuh",
             ".js", ".ts", ".tsx", ".java", ".go", ".rs", ".sh"}
DOC_EXTS = {".md", ".txt", ".rst"}
LANG = {".py": "python", ".cpp": "cpp", ".cc": "cpp", ".c": "c", ".h": "c/c++",
        ".hpp": "cpp", ".cu": "cuda", ".cuh": "cuda", ".js": "javascript",
        ".ts": "typescript", ".tsx": "typescript", ".java": "java",
        ".go": "go", ".rs": "rust", ".sh": "shell"}

MAX_LINES = 80        # code chunk soft cap (lines)
MAX_CHARS = 5200      # code chunk char cap
TEXT_MAX = 1100       # text/doc chunk soft cap (chars)
TEXT_MIN = 180        # merge text blocks smaller than this
MAX_FILE_BYTES = 8 * 1024 * 1024

CONTROL = {"if", "for", "while", "switch", "return", "sizeof", "catch", "else",
           "do", "case", "try", "new", "delete", "throw", "using", "typedef",
           "namespace", "template", "operator", "assert", "defined", "elif",
           "elseif", "with", "match", "loop", "select", "go", "defer"}
CONTROL_T = tuple(sorted(CONTROL))
TYPE_WORDS = {"void", "int", "char", "bool", "float", "double", "auto", "long", "short",
              "unsigned", "signed", "const", "static", "struct", "class", "union", "enum",
              "template", "typename", "size_t", "ssize_t", "wchar_t", "uintptr_t", "intptr_t",
              "uint8_t", "uint16_t", "uint32_t", "uint64_t", "int8_t", "int16_t", "int32_t",
              "int64_t", "constexpr", "inline", "extern", "virtual", "override", "final"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sha1_bytes(b):
    return hashlib.sha1(b).hexdigest()


def read_text(path):
    try:
        raw = open(path, "rb").read()
    except OSError:
        return None
    if len(raw) < 10 or b"\x00" in raw[:4096]:
        return None
    return raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")


# ----------------------------------------------------------------------------
# symbol detection
# ----------------------------------------------------------------------------
def _strip_code(line):
    line = re.sub(r'"(?:\\.|[^"\\])*"', '""', line)
    line = re.sub(r"'(?:\\.|[^'\\])*'", "''", line)
    i = line.find("//")
    if i >= 0:
        line = line[:i]
    return line


def _find_brace_end(lines, open_idx):
    """Given 0-based line index containing an opening brace, return 1-based end line."""
    n = len(lines)
    depth = 0
    seen = False
    for j in range(open_idx, min(n, open_idx + 600)):
        s = _strip_code(lines[j])
        for ch in s:
            if ch == "{":
                depth += 1
                seen = True
            elif ch == "}":
                depth -= 1
        if seen and depth <= 0:
            return j + 1
    return min(n, open_idx + 601)


def _first_brace_from(lines, idx, lookahead=4):
    """Find first '{' at/after line idx (0-based) before any ';'. Returns idx or None."""
    n = len(lines)
    for k in range(idx, min(n, idx + lookahead + 1)):
        s = _strip_code(lines[k])
        bi = s.find("{")
        si = s.find(";")
        if bi >= 0 and (si < 0 or bi < si):
            return k
        if si >= 0:
            return None
    return None


def _clike_symbols(lines, lang):
    syms = []
    n = len(lines)
    for idx, raw in enumerate(lines):
        s = raw.rstrip("\n")
        st = s.lstrip()
        if not st or st.startswith(("//", "/*", "*", "#", "}", "]")):
            continue
        indent = len(s) - len(st)
        ln = idx + 1

        if lang in ("c", "cpp", "c/c++", "cuda"):
            m = re.match(r"^(?:template\s*<[^>]*>\s*)?(class|struct|union|enum(?:\s+class)?)\s+(?:[A-Z_][A-Z0-9_]*\s+)?([A-Za-z_]\w*)\b", st)
            if m and indent <= 8 and not st.rstrip().endswith(";"):
                rest = st[m.end():].strip()
                # a type definition's remainder is empty, '{', a base-clause ':' or 'final'
                if rest and not (rest.startswith("{") or rest.startswith(":") or rest.startswith("final")):
                    m = None
            if m and indent <= 8 and not st.rstrip().endswith(";"):
                oi = _first_brace_from(lines, idx, 3)
                if oi is not None:
                    kind = m.group(1).split()[0]
                    syms.append(dict(name=m.group(2), qualname=m.group(2), kind=kind,
                                     start=ln, end=_find_brace_end(lines, oi), indent=indent, signature=st[:160]))
                continue
            if indent <= 8 and "(" in st and not st.startswith(CONTROL_T):
                # function definition heuristic: name before first '(', then '{'
                p = st.find("(")
                pre = st[:p]
                if any(x in pre for x in ("=", ";", ".", "->")) or " return " in (" " + pre + " "):
                    continue
                mm = re.search(r"((?:[A-Za-z_]\w*::)*~?[A-Za-z_]\w*)\s*$", pre)
                if not mm:
                    continue
                full = mm.group(1)
                name = full.split("::")[-1].lstrip("~")
                if name.startswith("__") or name in TYPE_WORDS:
                    continue
                if name in CONTROL or len(name) < 2 or name.startswith("_"):
                    # keep _-prefixed functions only if they look like definitions; skip for noise
                    if name in CONTROL or len(name) < 2:
                        continue
                oi = _first_brace_from(lines, idx, 4)
                if oi is None:
                    continue
                syms.append(dict(name=name, qualname=full, kind="function", start=ln,
                                 end=_find_brace_end(lines, oi), indent=indent, signature=st[:160]))
                continue
        elif lang in ("javascript", "typescript"):
            m = re.match(r"^(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)", st)
            if m and indent == 0:
                oi = _first_brace_from(lines, idx, 4)
                if oi is not None:
                    syms.append(dict(name=m.group(1), qualname=m.group(1), kind="function", start=ln,
                                     end=_find_brace_end(lines, oi), indent=indent, signature=st[:160]))
                continue
            m = re.match(r"^(?:export\s+(?:default\s+)?)?(?:abstract\s+)?class\s+([A-Za-z_$][\w$]*)", st)
            if m and indent == 0:
                oi = _first_brace_from(lines, idx, 4)
                if oi is not None:
                    syms.append(dict(name=m.group(1), qualname=m.group(1), kind="class", start=ln,
                                     end=_find_brace_end(lines, oi), indent=indent, signature=st[:160]))
                continue
            m = re.match(r"^(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(?:function\b|\([^)]*\)\s*=>|[A-Za-z_$][\w$]*\s*=>)", st)
            if m and indent == 0:
                oi = _first_brace_from(lines, idx, 4)
                if oi is not None:
                    syms.append(dict(name=m.group(1), qualname=m.group(1), kind="function", start=ln,
                                     end=_find_brace_end(lines, oi), indent=indent, signature=st[:160]))
                continue
            if 0 < indent <= 8 and not st.startswith(CONTROL_T):
                m = re.match(r"(?:(?:public|private|protected|static|async|get|set|readonly|override)\s+)*([A-Za-z_$][\w$]*)\s*\([^)]*\)\s*(?::\s*[^={;]+)?\{", st)
                if m and m.group(1) not in CONTROL:
                    oi = _first_brace_from(lines, idx, 2)
                    if oi is not None:
                        syms.append(dict(name=m.group(1), qualname=m.group(1), kind="method", start=ln,
                                         end=_find_brace_end(lines, oi), indent=indent, signature=st[:160]))
                continue
        elif lang == "java":
            m = re.match(r"^(?:public\s+|private\s+|protected\s+|abstract\s+|final\s+|static\s+)*(class|interface|enum|record)\s+([A-Za-z_]\w*)", st)
            if m and indent == 0:
                oi = _first_brace_from(lines, idx, 4)
                if oi is not None:
                    syms.append(dict(name=m.group(2), qualname=m.group(2), kind=m.group(1), start=ln,
                                     end=_find_brace_end(lines, oi), indent=indent, signature=st[:160]))
                continue
            if 0 < indent <= 8 and not st.startswith(CONTROL_T) and "(" in st:
                p = st.find("(")
                pre = st[:p]
                if "=" not in pre and ";" not in pre and "." not in pre:
                    mm = re.search(r"([A-Za-z_]\w*)\s*$", pre)
                    if mm and mm.group(1) not in CONTROL and not st.rstrip().endswith(";"):
                        oi = _first_brace_from(lines, idx, 2)
                        if oi is not None:
                            syms.append(dict(name=mm.group(1), qualname=mm.group(1), kind="method", start=ln,
                                             end=_find_brace_end(lines, oi), indent=indent, signature=st[:160]))
                continue
        elif lang == "go":
            m = re.match(r"^func\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?\s*\(", st)
            if m and indent == 0:
                oi = _first_brace_from(lines, idx, 4)
                if oi is not None:
                    syms.append(dict(name=m.group(1), qualname=m.group(1), kind="function", start=ln,
                                     end=_find_brace_end(lines, oi), indent=indent, signature=st[:160]))
                continue
            m = re.match(r"^type\s+([A-Za-z_]\w*)\s+(struct|interface)\b", st)
            if m and indent == 0:
                oi = _first_brace_from(lines, idx, 2)
                if oi is not None:
                    syms.append(dict(name=m.group(1), qualname=m.group(1), kind=m.group(2), start=ln,
                                     end=_find_brace_end(lines, oi), indent=indent, signature=st[:160]))
                continue
        elif lang == "rust":
            m = re.match(r"^(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(?:extern\s+\"[^\"]*\"\s+)?fn\s+([A-Za-z_]\w*)", st)
            if m and indent <= 4:
                oi = _first_brace_from(lines, idx, 4)
                if oi is not None:
                    syms.append(dict(name=m.group(1), qualname=m.group(1), kind="function", start=ln,
                                     end=_find_brace_end(lines, oi), indent=indent, signature=st[:160]))
                continue
            m = re.match(r"^(?:pub(?:\([^)]*\))?\s+)?(struct|enum|trait)\s+([A-Za-z_]\w*)", st)
            if m and indent <= 4:
                oi = _first_brace_from(lines, idx, 2)
                if oi is not None:
                    syms.append(dict(name=m.group(2), qualname=m.group(2), kind=m.group(1), start=ln,
                                     end=_find_brace_end(lines, oi), indent=indent, signature=st[:160]))
                continue
        elif lang == "shell":
            m = re.match(r"^(?:function\s+)?([A-Za-z_]\w*)\s*\(\)\s*\{?", st)
            if m and indent == 0:
                oi = _first_brace_from(lines, idx, 2)
                if oi is not None:
                    syms.append(dict(name=m.group(1), qualname=m.group(1), kind="function", start=ln,
                                     end=_find_brace_end(lines, oi), indent=indent, signature=st[:160]))
                continue

        # C/C++ macros are recorded as symbols (not split points) for the symbol index
        if lang in ("c", "cpp", "c/c++", "cuda", "javascript", "typescript"):
            m = re.match(r"#\s*define\s+([A-Za-z_]\w*)", st)
            if m and indent == 0:
                end = ln
                while end < n and lines[end - 1].rstrip().endswith("\\"):
                    end += 1
                syms.append(dict(name=m.group(1), qualname=m.group(1), kind="macro", start=ln,
                                 end=end, indent=0, signature=st[:160]))
    return syms


def _py_symbols(tree):
    syms = []

    def add(node, prefix, kind):
        start = min([d.lineno for d in getattr(node, "decorator_list", [])] + [node.lineno])
        doc = ast.get_docstring(node) or ""
        args = ""
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            try:
                args = ast.unparse(node.args)[:200]
            except Exception:
                args = ""
        syms.append(dict(name=node.name, qualname=prefix + node.name, kind=kind,
                         start=start, end=node.end_lineno, indent=(node.col_offset or 0) // 4 if kind == "function" or kind == "method" else 0,
                         doc=doc[:300], args=args, top=(prefix == "")))

    def walk_class(node, prefix):
        add(node, prefix, "class")
        for child in node.body:
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                add(child, prefix + node.name + ".", "method")
            elif isinstance(child, ast.ClassDef):
                walk_class(child, prefix + node.name + ".")

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            add(node, "", "function")
        elif isinstance(node, ast.ClassDef):
            walk_class(node, "")
    return syms


def _truncate_chunk(lines, a, b, symbol, kind):
    """Return chunk dicts for lines[a-1:b] (1-based inclusive), splitting long spans."""
    out = []
    n = b - a + 1
    chunks_lines = []
    if n <= MAX_LINES:
        # still may exceed MAX_CHARS
        block = lines[a - 1:b]
        if sum(len(x) + 1 for x in block) <= MAX_CHARS:
            chunks_lines = [(a, b, block)]
        else:
            n = 10 ** 9  # force split loop
    if not chunks_lines:
        cur = []
        cs = a
        clen = 0
        for ln in range(a, b + 1):
            line = lines[ln - 1]
            if cur and (len(cur) >= MAX_LINES or clen + len(line) + 1 > MAX_CHARS):
                chunks_lines.append((cs, ln - 1, cur))
                cur = []
                cs = ln
                clen = 0
            cur.append(line)
            clen += len(line) + 1
        if cur:
            chunks_lines.append((cs, b, cur))
    for i, (s, e, block) in enumerate(chunks_lines):
        text = "\n".join(block)
        # handle single very long line (minified)
        if len(block) == 1 and len(text) > MAX_CHARS:
            t = text
            pos = 0
            piece = 0
            while pos < len(t):
                part = t[pos:pos + MAX_CHARS]
                pkind = kind if piece == 0 else (kind + "_part")
                out.append(dict(start_line=s, end_line=e, text=part,
                                symbol=symbol if piece == 0 else symbol, kind=pkind))
                pos += MAX_CHARS
                piece += 1
            continue
        lead = len(text) - len(text.lstrip("\n"))
        trail = len(text) - len(text.rstrip("\n"))
        text = text.strip("\n")
        if not text.strip():
            continue
        ns = s + lead
        ne = e - trail
        if text.strip():
            out.append(dict(start_line=ns, end_line=ne, text=text,
                            symbol=symbol, kind=kind if i == 0 else (kind + "_part")))
    return out


def code_chunks(text, path, lang, ext):
    lines = text.split("\n")
    n = len(lines)
    symbols = []
    split_points = {1}

    if lang == "python":
        try:
            tree = ast.parse(text)
            symbols = _py_symbols(tree)
            for s in symbols:
                split_points.add(max(1, s["start"]))
                if s.get("top"):
                    split_points.add(min(n + 1, s["end"] + 1))
            ast_ok = True
        except Exception:
            ast_ok = False
            # fallback: minimal def/class regex for unparseable Python files
            symbols = []
            for i, line in enumerate(lines, start=1):
                m = re.match(r"^(\s*)(?:async\s+)?def\s+([A-Za-z_]\w*)", line) or re.match(r"^(\s*)class\s+([A-Za-z_]\w*)", line)
                if m:
                    kind = "class" if "class" in line[:len(m.group(1)) + 8] else "function"
                    start = min(i, max(1, i - 1)) if line[:len(m.group(1))].strip() == "" and i > 1 and lines[i - 2].lstrip().startswith("@") else i
                    symbols.append(dict(name=m.group(2), qualname=m.group(2), kind=kind,
                                        start=start, end=min(len(lines), start + 60), indent=0, top=(len(m.group(1)) == 0)))
            for s in symbols:
                split_points.add(s["start"])
                if s.get("top"):
                    split_points.add(min(n + 1, s["end"] + 1))
    else:
        symbols = _clike_symbols(lines, lang)
        ast_ok = False
        for s in symbols:
            if s["indent"] == 0 and s["kind"] != "macro":
                split_points.add(max(1, s["start"]))
                split_points.add(min(n + 1, s["end"] + 1))

    pts = sorted(p for p in split_points if 1 <= p <= n + 1)
    if pts[0] != 1:
        pts.insert(0, 1)
    if pts[-1] != n + 1:
        pts.append(n + 1)

    raw_chunks = []
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1] - 1
        if a > n or a > b:
            continue
        # blank-only spans are skipped
        span = lines[a - 1:b]
        if not any(x.strip() for x in span):
            continue
        # which symbol starts here?
        sym = next((s for s in symbols if s["start"] == a), None)
        if sym is not None:
            symbol, kind = sym["qualname"], sym["kind"]
        elif a == 1:
            symbol, kind = None, "module"
        else:
            # if a is the line after a symbol end -> trailing code
            prev = next((s for s in symbols if s["end"] == a - 1 and s.get("indent", 0) == 0), None)
            symbol, kind = None, ("module" if prev is not None else "code")
        raw_chunks.extend(_truncate_chunk(lines, a, b, symbol, kind))

    # drop chunks with no indexable token content (e.g. lone braces / separator lines)
    raw_chunks = [c for c in raw_chunks if re.search(r"[A-Za-z0-9\u4e00-\u9fff]", c["text"])]

    # map symbols to chunks (by start line)
    for s in symbols:
        cid = None
        for ci, c in enumerate(raw_chunks):
            if c["start_line"] <= s["start"] <= c["end_line"]:
                cid = ci
                break
        s["chunk_local"] = cid
        s["ast_ok"] = ast_ok
    return raw_chunks, symbols


# ----------------------------------------------------------------------------
# text chunking
# ----------------------------------------------------------------------------
_SENT_SPLIT = re.compile(r"(?<=[。！？!?；;])|(?<=[.])\s+")


def _split_long_block(text, max_chars):
    if len(text) <= max_chars:
        return [text]
    out = []
    cur = ""
    for piece in re.split(r"(?<=[。！？!?；;])|(?<=\.)\s+", text):
        if not piece:
            continue
        if cur and len(cur) + len(piece) > max_chars:
            out.append(cur)
            cur = piece
        else:
            cur += piece
    if cur:
        out.append(cur)
    # hard split any remaining oversized piece
    final = []
    for p in out:
        while len(p) > max_chars * 1.5:
            final.append(p[:max_chars])
            p = p[max_chars:]
        if p.strip():
            final.append(p)
    return final


def text_chunks_lines(text, max_chars=TEXT_MAX, min_chars=TEXT_MIN):
    """Chunk text keeping line ranges. Blocks split on blank lines; long lines split by sentence."""
    lines = text.split("\n")
    blocks = []  # (start_line, end_line, text)
    cur_start = None
    cur = []
    for i, line in enumerate(lines, start=1):
        if line.strip() == "":
            if cur:
                blocks.append((cur_start, i - 1, "\n".join(cur)))
                cur = []
                cur_start = None
        else:
            if cur_start is None:
                cur_start = i
            cur.append(line)
    if cur:
        blocks.append((cur_start, len(lines), "\n".join(cur)))

    # split oversized blocks on sentence / line boundaries
    parts = []
    for s, e, b in blocks:
        if len(b) <= max_chars:
            parts.append((s, e, b))
        else:
            blines = b.split("\n")
            cs = s
            cur = []
            clen = 0
            for j, ln in enumerate(blines):
                if cur and clen + len(ln) + 1 > max_chars:
                    parts.append((cs, s + j - 1, "\n".join(cur)))
                    cur = []
                    cs = s + j
                    clen = 0
                cur.append(ln)
                clen += len(ln) + 1
            if cur:
                parts.append((cs, e, "\n".join(cur)))
    # hard-split remaining oversized parts with sentence splitter
    parts2 = []
    for s, e, b in parts:
        if len(b) <= max_chars * 1.5:
            parts2.append((s, e, b))
        else:
            for piece in _split_long_block(b, max_chars):
                parts2.append((s, e, piece))

    # greedy merge small consecutive blocks
    chunks = []
    cur = None
    for s, e, b in parts2:
        if cur is None:
            cur = [s, e, [b]]
        elif len("\n\n".join(cur[2])) + len(b) + 2 <= max_chars and (cur[1] == s - 1 or cur[1] < s):
            # only merge blocks without a large line gap
            if s - cur[1] <= 3:
                cur[1] = e
                cur[2].append(b)
            else:
                chunks.append((cur[0], cur[1], "\n\n".join(cur[2])))
                cur = [s, e, [b]]
        else:
            chunks.append((cur[0], cur[1], "\n\n".join(cur[2])))
            cur = [s, e, [b]]
    if cur is not None:
        chunks.append((cur[0], cur[1], "\n\n".join(cur[2])))
    out = []
    for s, e, b in chunks:
        b = b.strip("\n")
        if len(b.strip()) < 20 or not re.search(r"[A-Za-z0-9\u4e00-\u9fff]", b):
            continue
        out.append(dict(start_line=s, end_line=e, text=b, symbol=None, kind="section"))
    return out


# ----------------------------------------------------------------------------
# corpus assembly
# ----------------------------------------------------------------------------
def iter_files(root, exts):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        for f in sorted(filenames):
            ext = os.path.splitext(f)[1].lower()
            if ext not in exts:
                continue
            p = os.path.join(dirpath, f)
            if os.path.islink(p) or not os.path.isfile(p):
                continue
            # never index the H5-M index/scripts themselves
            if os.path.abspath(p).startswith(ROOT + os.sep):
                continue
            try:
                sz = os.path.getsize(p)
            except OSError:
                continue
            if sz < 10 or sz > MAX_FILE_BYTES:
                continue
            yield p, ext


def relpath_for(p):
    if p.startswith(HYDROGEN + "/"):
        return "Hydrogen/" + p[len(HYDROGEN) + 1:]
    if p.startswith(RONGQING + "/"):
        return "rongqing/" + p[len(RONGQING) + 1:]
    return p


def build(args):
    t0 = time.time()
    corpora = [
        ("code_hydrogen", "code",
         [(HYDROGEN + "/" + d) for d in ["llama.cpp", "h2", "h2-hotfixed", "h2-hotfixed2", "h2-hotfixed3", "h3", "h4", "h5"]]),
        ("code_llamafactory", "code", [LSHARED]),
        ("docs_hydrogen", "doc",
         [(HYDROGEN + "/" + d) for d in ["llama.cpp", "h2", "h2-hotfixed", "h2-hotfixed2", "h2-hotfixed3", "h3", "h4", "h5"]]),
        ("docs_llamafactory", "doc", [LSHARED]),
    ]

    seen_hash = {}
    chunks = []
    symbols = []
    manifest_sources = {}
    cid = 0

    def emit(source, stype, path, lang, chunk, extra=None):
        nonlocal cid
        rec = {
            "id": cid, "source": source, "type": stype, "path": path, "lang": lang,
            "start_line": int(chunk["start_line"]), "end_line": int(chunk["end_line"]),
            "symbol": chunk.get("symbol"), "kind": chunk.get("kind") or "section",
            "text": chunk["text"],
        }
        if extra:
            rec.update(extra)
        cid += 1
        chunks.append(rec)

    # --- code + docs under Hydrogen and LLaMA-Factory ---
    for source, stype, roots in corpora:
        exts = CODE_EXTS if stype == "code" else DOC_EXTS
        files_ok = 0
        files_dup = 0
        files_skip = 0
        chars = 0
        ch_before = len(chunks)
        for root in roots:
            if not os.path.isdir(root):
                log("WARN missing root", root)
                continue
            for p, ext in iter_files(root, exts):
                raw = None
                try:
                    raw = open(p, "rb").read()
                except OSError:
                    files_skip += 1
                    continue
                if len(raw) < 10 or b"\x00" in raw[:4096]:
                    files_skip += 1
                    continue
                h = sha1_bytes(raw)
                if h in seen_hash:
                    files_dup += 1
                    continue
                seen_hash[h] = p
                text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
                text = text.replace("\x00", "")
                if len(text.strip()) < 10:
                    files_skip += 1
                    continue
                rp = relpath_for(p)
                files_ok += 1
                chars += len(text)
                if stype == "code":
                    lang = LANG.get(ext, "text")
                    cks, syms = code_chunks(text, rp, lang, ext)
                    file_chunk_base = len(chunks)
                    for c in cks:
                        emit(source, "code", rp, lang, c)
                    for s in syms:
                        loc = s.get("chunk_local")
                        symbols.append({
                            "name": s["name"], "qualname": s["qualname"], "kind": s["kind"],
                            "lang": lang, "path": rp, "start_line": int(s["start"]),
                            "end_line": int(s["end"]),
                            "chunk_id": (chunks[file_chunk_base + loc]["id"] if loc is not None and file_chunk_base + loc < len(chunks) else None),
                            "ast": bool(s.get("ast_ok", False)),
                            "signature": (s.get("signature") or "").strip()[:160],
                            "doc": (s.get("doc") or "").strip()[:300],
                            "args": (s.get("args") or "")[:200],
                        })
                else:
                    cks = text_chunks_lines(text)
                    for c in cks:
                        emit(source, "doc", rp, "text", c)
                if args.limit and files_ok >= args.limit:
                    break
        manifest_sources[source] = {"type": stype, "files": files_ok, "dup_skipped": files_dup,
                                    "bad_skipped": files_skip, "chars": chars,
                                    "chunks": len(chunks) - ch_before}
        log(source, "files", files_ok, "dup", files_dup, "skip", files_skip,
            "chunks", len(chunks) - ch_before, "chars", chars)

    # --- textbooks (OCR JSON) ---
    import glob
    ocr_dir = RONGQING + "/data/ocr_json"
    ch_before = len(chunks)
    files_ok = 0
    chars = 0
    for fp in sorted(glob.glob(ocr_dir + "/*.json")):
        try:
            o = json.load(open(fp, encoding="utf-8"))
        except Exception as e:
            log("WARN bad OCR json", fp, e)
            continue
        book = o.get("book_name") or os.path.splitext(os.path.basename(fp))[0]
        pages = o.get("pages") or []
        if not pages:
            continue
        files_ok += 1
        rp = relpath_for(fp)
        for pg in pages:
            pno = pg.get("page_num")
            t = (pg.get("text") or "").replace("\r\n", "\n").replace("\r", "\n").strip()
            if len(t) < 20:
                continue
            chars += len(t)
            for c in text_chunks_lines(t, max_chars=900, min_chars=120):
                c["kind"] = "page"
                emit("textbook_ocr", "textbook", rp, "zh", c,
                     extra={"book": book, "page": pno, "title": book})
    manifest_sources["textbook_ocr"] = {"type": "textbook", "files": files_ok,
                                        "chars": chars, "chunks": len(chunks) - ch_before}
    log("textbook_ocr", "books", files_ok, "chunks", len(chunks) - ch_before, "chars", chars)

    # --- h3 all.jsonl ---
    h3p = HYDROGEN + "/h3/data/all.jsonl"
    ch_before = len(chunks)
    rows = 0
    chars = 0
    task_counts = Counter()
    with open(h3p, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
            except Exception:
                continue
            prompt = (o.get("prompt") or "").strip()
            resp = (o.get("teacher_response") or o.get("response") or "").strip()
            if not prompt and not resp:
                continue
            rows += 1
            task = o.get("task") or "unknown"
            task_counts[task] += 1
            text = ("Q: " + prompt + "\nA: " + resp).strip()
            chars += len(text)
            base = {"book": None, "page": None, "title": None, "row_id": o.get("id"),
                    "task": task, "split": o.get("split")}
            # split oversized rows (rare)
            if len(text) <= 2200:
                emit("h3_qa", "qa", relpath_for(h3p), "text", {
                    "start_line": lineno, "end_line": lineno, "text": text,
                    "symbol": None, "kind": "qa"}, extra=base)
            else:
                parts = _split_long_block(text, 1800)
                for i, pt in enumerate(parts):
                    emit("h3_qa", "qa", relpath_for(h3p), "text", {
                        "start_line": lineno, "end_line": lineno, "text": pt,
                        "symbol": None, "kind": "qa"}, extra=base)
    manifest_sources["h3_qa"] = {"type": "qa", "rows": rows, "chars": chars,
                                 "chunks": len(chunks) - ch_before,
                                 "tasks": dict(task_counts)}
    log("h3_qa", "rows", rows, "chunks", len(chunks) - ch_before, "chars", chars)

    # --- token stats + write ---
    log("counting tokens for", len(chunks), "chunks ...")
    total_tokens = 0
    tok_per_source = Counter()
    chars_per_source = Counter()
    for c in chunks:
        n = len(tokenize(c["text"]))
        c["n_tokens"] = n
        total_tokens += n
        tok_per_source[c["source"]] += n
        chars_per_source[c["source"]] += len(c["text"])

    total_chars = sum(len(c["text"]) for c in chunks)
    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "tokenizer": TOK_VERSION,
        "chunks": len(chunks),
        "tokens": total_tokens,
        "chars": total_chars,
        "symbols": len(symbols),
        "sources": manifest_sources,
        "tokens_per_source": dict(tok_per_source),
        "chars_per_source": dict(chars_per_source),
        "notes": [
            "Real corpora only; content text is never synthesized or modified beyond chunk boundaries.",
            "Code files deduplicated by sha1 across Hydrogen dirs and LLaMA-Factory.",
            "Code chunks follow AST (Python) or regex+brace symbol boundaries; long spans split at <=80 lines / <=5200 chars.",
            "Text chunks are paragraph/line windows (<=1100 chars docs, <=900 chars textbook pages, <=2200 chars h3 rows).",
            "Textbook OCR text comes from rongqing/data/ocr_json; h3 rows from Hydrogen/h3/data/all.jsonl (7708 rows).",
        ],
    }

    out_dir = args.out or (ROOT + "/corpus")
    os.makedirs(out_dir, exist_ok=True)
    with gzip.open(out_dir + "/chunks.jsonl.gz", "wt", encoding="utf-8", compresslevel=6) as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with gzip.open(out_dir + "/symbols.jsonl.gz", "wt", encoding="utf-8", compresslevel=6) as f:
        for s in symbols:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    json.dump(manifest, open(out_dir + "/manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    if args.sample:
        import random
        rnd = random.Random(7)
        with open(out_dir + "/sample_chunks.jsonl", "w", encoding="utf-8") as f:
            for c in rnd.sample(chunks, min(args.sample, len(chunks))):
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
    log("DONE chunks", len(chunks), "tokens", total_tokens, "chars", total_chars,
        "symbols", len(symbols), "elapsed_s", round(time.time() - t0, 1))
    print(json.dumps({"chunks": len(chunks), "tokens": total_tokens, "chars": total_chars,
                      "symbols": len(symbols), "sources": manifest_sources}, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=0, help="limit files per code/doc source (debug)")
    ap.add_argument("--sample", type=int, default=0)
    args = ap.parse_args()
    build(args)


if __name__ == "__main__":
    main()
