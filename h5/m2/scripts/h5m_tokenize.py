#!/usr/bin/env python3
"""Shared tokenizer for H5-M v2 BM25 (pure stdlib, deterministic TOK_V2).

Tokenization rules (identical to H5-M v1 tokenizer so scores stay comparable):
  - ASCII identifiers are lowercased; snake_case/camelCase identifiers are
    ALSO split into sub-tokens (the full identifier is kept as a token).
  - numbers (len >= 2) are kept as tokens.
  - CJK runs become character bigrams (single-char run -> unigram).
  - punctuation/operators are dropped.
"""
import re

TOK_VERSION = 'h5m_tok_v2'
_ASCII = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')
_NUM = re.compile(r'\d+')
_CJK = re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+')
_CAMEL = re.compile(r'[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+')


def tokenize(text):
    out = []
    app = out.append
    for m in _ASCII.finditer(text):
        w = m.group(0)
        lw = w.lower()
        if len(lw) >= 2:
            app(lw)
        if '_' in w or any(c.isupper() for c in w[1:]):
            for p in w.split('_'):
                if not p:
                    continue
                parts = _CAMEL.findall(p)
                if len(parts) <= 1:
                    pl = p.lower()
                    if len(pl) >= 2 and pl != lw:
                        app(pl)
                else:
                    for q in parts:
                        pl = q.lower()
                        if len(pl) >= 2 and pl != lw:
                            app(pl)
    for m in _NUM.finditer(text):
        n = m.group(0)
        if len(n) >= 2:
            app(n)
    for m in _CJK.finditer(text):
        s = m.group(0)
        if len(s) == 1:
            app(s)
        else:
            for i in range(len(s) - 1):
                app(s[i:i + 2])
    return out


def count_tokens(text):
    return len(tokenize(text))