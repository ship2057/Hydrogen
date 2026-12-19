#!/usr/bin/env python3
"""Independent Python reference for the Hydrogen H1 memory / compression layer.

This module is re-implemented from DESIGN_H1.md (frozen v1.0, 2026-12-18) and
the frozen interface notes; it does not import or execute any lead code.  It
provides:

  * the deterministic hybrid tokenizer (vocab.json schema published with model),
  * content-token selection (first <=8 shape/color tokens),
  * cosine top-k retrieval (k=2, tau=0.1, <=16 retrievals) over the 48-slot bank,
  * fixed 48-slot bucket layout and consistent slot-permutation helpers,
  * pairing-driven memory-canvas fusion (8x8x11),
  * compression / raw-context state accounting,
  * a self-contained .h1m model-file reader (header/manifest/vocab/weights/trailer),
  * a high-level reference memory inference entry point that takes only prompt
    text (plus the model's own query/pairing heads), never labels or slot indices.

Canonical contract facts used below:
  - Bank: K=48 slots, key dim 64, value 4x8x8 (channels mask,R,G,B):
    shape slots 0..15 (13 used), obj-color 16..31 (10 used), bg-color 32..47
    (10 used); spare slots are zero.  48*(64+256)*4 = 61,440 bytes.
  - Retrieval: q_t (64-d) cosine vs all 48 keys; top-2; weights are softmax
    over the top-2 cosines with tau=0.1; <=8 content queries => <=16 retrievals.
  - Fusion: 8x8x11 canvas = [obj0 R,G,B, obj0 mask, obj1 R,G,B, obj1 mask,
    bg R,G,B].  Defaults: obj RGB (0.08,0.08,0.08), masks 0, bg RGB
    (0.90,0.90,0.90).  Shape tokens accumulate weighted mask; color tokens
    accumulate weighted RGB into object or bg; RGB is the mean over colors,
    masks are clipped to [0,1].
  - State: z 256*4 = 1024 B + canvas 704*4 = 2816 B => compressed 3840 B.
    Raw allocated (L=16 padded, Q=8 padded): 16*128*4 + 8*256*4 + 2816
    = 8192 + 8192 + 2816 = 19200 B.  Memory bank 61440 B.
  - FINAL architecture (lead, 2026-12-18): d_model=128 (4 layers), T=4,
    D=8 (128, cells 16x16, patch 8) / D=10 (256, cells 32x32, patch 8),
    d_h=48, dec_hidden=96, z_dim=256, raw_dim=4096.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Contract constants (DESIGN_H1.md)
# ---------------------------------------------------------------------------
K_SLOTS = 48
D_KEY = 64
VAL_CHANNELS = 4  # mask, R, G, B
VAL_HW = 8
VAL_FLOATS = VAL_CHANNELS * VAL_HW * VAL_HW  # 256
CANVAS_H = 8
CANVAS_W = 8
CANVAS_C = 11  # obj0 rgb3+mask, obj1 rgb3+mask, bg rgb3
CANVAS_FLOATS = CANVAS_H * CANVAS_W * CANVAS_C  # 704
Z_DIM = 256
Z_BYTES = Z_DIM * 4  # 1024
CANVAS_BYTES = CANVAS_FLOATS * 4  # 2816
D_MODEL = 128
L_MAX = 16
TOPK = 2
TAU = 0.1
MAX_QUERIES = 8
MAX_RETRIEVALS = 16
T_STEPS = 4
D_HYPER_128 = 8
D_HYPER_256 = 10
# Deterministic ablation seeds frozen in infer_go/h1/forward.go:
#   permute_memory  : SplitMix64(seed ^ 0x5EED1234), Fisher-Yates i=47..1, new[i]=old[perm[i]]
#   random_retrieval: SplitMix64(seed ^ 0xA11CE ^ (qi*131+7)), 2 draws per query, recompute cos/weights
PERMUTE_SEED_MASK = 0x5EED1234
RANDOM_RETRIEVAL_SEED_MASK = 0xA11CE
MEMORY_BYTES = K_SLOTS * (D_KEY + VAL_FLOATS) * 4  # 61440

# Bucket ranges (slot indices); content-addressed, order carries no answer
# semantics.  The bases are frozen in vocab.json and mirrored here.
SHAPE_SLOT_BASE = 0
OBJCOLOR_SLOT_BASE = 16
BGCOLOR_SLOT_BASE = 32
ROLE_BUCKETS = {
    "shape": (SHAPE_SLOT_BASE, OBJCOLOR_SLOT_BASE),
    "obj_color": (OBJCOLOR_SLOT_BASE, BGCOLOR_SLOT_BASE),
    "bg_color": (BGCOLOR_SLOT_BASE, K_SLOTS),
}
BUCKET_ROLES = ("shape", "obj_color", "bg_color")

# Canvas channel layout (last axis, 11 channels).
CANVAS_OBJ0_RGB = (0, 1, 2)
CANVAS_OBJ0_MASK = 3
CANVAS_OBJ1_RGB = (4, 5, 6)
CANVAS_OBJ1_MASK = 7
CANVAS_BG_RGB = (8, 9, 10)
OBJ_MASK_CHANNEL = (CANVAS_OBJ0_MASK, CANVAS_OBJ1_MASK)
DEFAULT_OBJ_RGB = (0.08, 0.08, 0.08)
DEFAULT_BG_RGB = (0.90, 0.90, 0.90)

# .h1m container constants
H1M_MAGIC = b"H1M1"
H1M_HEADER_SIZE = 64
H1M_TRAILER_SIZE = 32
# 0 magic[4], 4 version u32, 8 manifest_len u32, 12 vocab_len u32,
# 16 weights_len u64, 24 total_len u64, 32 flags u32, 36 reserved u32, 40..63 zero.
H1M_HEADER = struct.Struct("<4sIIIQQII")

# Content kinds in vocab.json
CONTENT_KINDS = ("shape", "color")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _cjk(ch: str) -> bool:
    o = ord(ch)
    return (0x3400 <= o <= 0x4DBF) or (0x4E00 <= o <= 0x9FFF) or (0xF900 <= o <= 0xFAFF)


def _is_ascii_word_char(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch == "'")


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Token:
    """One tokenizer output token."""
    id: int
    text: str
    kind: str
    concept: Optional[str] = None
    shape_id: Optional[int] = None
    color_id: Optional[int] = None
    lang: Optional[str] = None
    raw: str = ""

    def to_debug(self) -> dict:
        return {"id": self.id, "text": self.text, "kind": self.kind}


class Tokenizer:
    """Deterministic hybrid tokenizer matching DESIGN_H1.md section 1.1.

    * Input is normalised: full-width ASCII (U+FF01..U+FF5E) folded to ASCII,
      U+3000 to space, lowercased.
    * Chinese: greedy longest-match against vocab surface forms (incl. mixed
      words such as 左边是).
    * English: ASCII alnum runs; direct lookup, then plural normalisation
      (es->'', then s->''); unknown -> <unk>.
    * Punctuation/whitespace is skipped; unknown CJK char -> <unk>.
    * Max L=16 tokens, extra tokens are truncated.
    * Synonyms are separate token IDs in vocab.json; each carries its own
      concept / shape_id / color_id, so the emitted alias ID maps directly to
      the canonical concept.
    """

    def __init__(self, vocab: Mapping[str, Any], max_tokens: Optional[int] = None):
        if not isinstance(vocab, Mapping) or "tokens" not in vocab:
            raise ValueError("vocab must be a mapping with a tokens list")
        self.vocab = dict(vocab)
        self.entries = list(vocab["tokens"])
        self.max_tokens = int(max_tokens if max_tokens is not None else vocab.get("max_tokens", L_MAX))
        self.slot_bases = {
            "shape": int(vocab.get("shape_slot_base", SHAPE_SLOT_BASE)),
            "obj_color": int(vocab.get("objcolor_slot_base", OBJCOLOR_SLOT_BASE)),
            "bg_color": int(vocab.get("bgcolor_slot_base", BGCOLOR_SLOT_BASE)),
        }
        self.num_slots = int(vocab.get("num_slots", K_SLOTS))

        # Build lookup tables.  Token id is the index in vocab.tokens.
        self.by_text: dict[str, tuple[int, dict]] = {}
        self.zh_entries: list[tuple[str, int, dict]] = []
        self.en_entries: dict[str, tuple[int, dict]] = {}
        self.pad_id: Optional[int] = None
        self.unk_id: Optional[int] = None
        for idx, ent in enumerate(self.entries):
            txt = ent.get("text")
            if not isinstance(txt, str) or not txt:
                continue
            kind = ent.get("kind", "func")
            if kind == "pad" and self.pad_id is None:
                self.pad_id = idx
            if kind == "unk" and self.unk_id is None:
                self.unk_id = idx
            if txt not in self.by_text:
                self.by_text[txt] = (idx, ent)
            if any("\u4e00" <= c <= "\u9fff" for c in txt):
                self.zh_entries.append((txt, idx, ent))
            if txt.isascii() and txt.isalpha():
                self.en_entries.setdefault(txt.lower(), (idx, ent))
        # Longest surface first; equal lengths cannot both match at one position.
        self.zh_entries.sort(key=lambda e: (-len(e[0]), e[0]))
        self.zh_max_len = max((len(e[0]) for e in self.zh_entries), default=0)

    # ---- construction -----------------------------------------------------
    @classmethod
    def from_vocab_json(cls, path: str | Path) -> "Tokenizer":
        with open(path, "r", encoding="utf-8") as f:
            return cls(json.load(f))

    @classmethod
    def from_model(cls, model: "H1MModel") -> "Tokenizer":
        return cls(model.vocab)

    # ---- lookup -----------------------------------------------------------
    def _entry_to_token(self, idx: int, ent: Mapping[str, Any], raw: str) -> Token:
        return Token(
            id=idx,
            text=str(ent.get("text", raw)),
            kind=str(ent.get("kind", "func")),
            concept=ent.get("concept"),
            shape_id=ent.get("shape_id"),
            color_id=ent.get("color_id"),
            lang=ent.get("lang"),
            raw=raw,
        )

    @staticmethod
    def normalize(text: str) -> str:
        out = []
        for ch in text:
            o = ord(ch)
            if 0xFF01 <= o <= 0xFF5E:
                ch = chr(o - 0xFEE0)
            elif o == 0x3000:
                ch = " "
            out.append(ch)
        return "".join(out).lower()

    def _lookup_en(self, word: str) -> Optional[tuple[int, dict]]:
        hit = self.en_entries.get(word)
        if hit is not None:
            return hit
        if word.endswith("es"):
            hit = self.en_entries.get(word[:-2])
            if hit is not None:
                return hit
        if word.endswith("s"):
            hit = self.en_entries.get(word[:-1])
            if hit is not None:
                return hit
        return None

    def _unk_token(self, raw: str) -> Optional[Token]:
        if self.unk_id is None:
            return None
        return self._entry_to_token(self.unk_id, self.entries[self.unk_id], raw)

    # ---- tokenize ---------------------------------------------------------
    def tokenize(self, text: str, max_tokens: Optional[int] = None) -> list[Token]:
        if text is None:
            return []
        limit = self.max_tokens if max_tokens is None else int(max_tokens)
        s = self.normalize(text)
        out: list[Token] = []
        i = 0
        n = len(s)
        while i < n and len(out) < limit:
            ch = s[i]
            # ASCII alnum run -> English word (or number)
            if ch.isascii() and ch.isalnum():
                j = i
                while j < n and s[j].isascii() and s[j].isalnum():
                    j += 1
                raw = s[i:j]
                i = j
                if raw.isdigit():
                    ent = self.by_text.get(raw)
                    if ent is not None:
                        out.append(self._entry_to_token(ent[0], ent[1], raw))
                    else:
                        ut = self._unk_token(raw)
                        if ut is not None:
                            out.append(ut)
                else:
                    hit = self._lookup_en(raw)
                    if hit is not None:
                        out.append(self._entry_to_token(hit[0], hit[1], raw))
                    else:
                        ut = self._unk_token(raw)
                        if ut is not None:
                            out.append(ut)
                continue
            # CJK / mixed: greedy longest match against CJK surface forms
            matched: Optional[tuple[str, int, dict]] = None
            for surface, idx, ent in self.zh_entries:
                if s.startswith(surface, i):
                    matched = (surface, idx, ent)
                    break
            if matched is not None:
                surface, idx, ent = matched
                out.append(self._entry_to_token(idx, ent, surface))
                i += len(surface)
                continue
            # whitespace / punctuation / other symbols: skip
            if ch.isspace() or not ch.isalnum():
                i += 1
                continue
            if "\u4e00" <= ch <= "\u9fff":
                ut = self._unk_token(ch)
                if ut is not None:
                    out.append(ut)
            i += 1
        return out

    # ---- content selection ------------------------------------------------
    @staticmethod
    def is_content(token: Token) -> bool:
        return token.kind in CONTENT_KINDS

    def content_tokens(self, tokens: Sequence[Token], max_queries: int = MAX_QUERIES) -> list[Token]:
        """First <=8 content (shape/color) tokens in token order."""
        return [t for t in tokens if self.is_content(t)][:max_queries]

    # ---- slot layouts / labels --------------------------------------------
    def concept_slot(self, kind: str, concept: str, role: Optional[str] = None) -> Optional[int]:
        """Canonical target slot for a concept/role (used for audit labels only)."""
        if kind == "shape":
            base = self.slot_bases["shape"]
            for ent in self.entries:
                if ent.get("kind") == "shape" and ent.get("concept") == concept:
                    return base + int(ent["shape_id"])
            return None
        if kind == "color":
            if role == "bg_color":
                base = self.slot_bases["bg_color"]
            else:
                base = self.slot_bases["obj_color"]
            for ent in self.entries:
                if ent.get("kind") == "color" and ent.get("concept") == concept:
                    return base + int(ent["color_id"])
            return None
        return None

    def slot_layout(self) -> dict[str, Any]:
        """Derive slot roles / used / spare slots from vocab bases and ids."""
        used: dict[str, list[int]] = {"shape": [], "obj_color": [], "bg_color": []}
        shape_ids = sorted({int(e["shape_id"]) for e in self.entries if e.get("kind") == "shape" and e.get("shape_id") is not None})
        color_ids = sorted({int(e["color_id"]) for e in self.entries if e.get("kind") == "color" and e.get("color_id") is not None})
        used["shape"] = [self.slot_bases["shape"] + i for i in shape_ids]
        used["obj_color"] = [self.slot_bases["obj_color"] + i for i in color_ids]
        used["bg_color"] = [self.slot_bases["bg_color"] + i for i in color_ids]
        slot_role = ["spare"] * self.num_slots
        for role, slots in used.items():
            for s in slots:
                if 0 <= s < self.num_slots:
                    slot_role[s] = role
        spare = [s for s in range(self.num_slots) if slot_role[s] == "spare"]
        return {
            "slot_bases": dict(self.slot_bases),
            "num_slots": self.num_slots,
            "used_slots": used,
            "spare_slots": spare,
            "slot_role": slot_role,
            "role_buckets": {k: list(v) for k, v in ROLE_BUCKETS.items()},
            "shape_ids": shape_ids,
            "color_ids": color_ids,
        }

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Tokenizer(vocab_entries={len(self.entries)}, max_tokens={self.max_tokens})"


# ---------------------------------------------------------------------------
# Retrieval: cosine top-k over the 48-slot bank
# ---------------------------------------------------------------------------
@dataclass
class Retrieval:
    query_index: int
    token_index: Optional[int]
    token: Optional[str]
    kind: Optional[str]
    slots: list[int]
    cosines: list[float]
    weights: list[float]

    def to_debug(self) -> dict:
        return {
            "qi": self.query_index,
            "token_index": self.token_index,
            "token": self.token,
            "q_kind": self.kind,
            "top": [
                {"slot": s, "cosine": float(c), "weight": float(w)}
                for s, c, w in zip(self.slots, self.cosines, self.weights)
            ],
        }


def norm_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalise rows; zero rows stay zero (cosine contribution 0)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        n = float(np.linalg.norm(x))
        return x / n if n > eps else np.zeros_like(x)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    out = np.zeros_like(x)
    good = n[:, 0] > eps
    out[good] = x[good] / n[good]
    return out


def cosine_scores(keys: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Cosine(q, k_j) for j=0..K-1, computed independently of any lead code."""
    keys = np.asarray(keys, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    kn = np.linalg.norm(keys, axis=1)
    qn = float(np.linalg.norm(q))
    out = np.zeros(keys.shape[0], dtype=np.float64)
    if qn <= eps:
        return out
    good = kn > eps
    out[good] = (keys[good] @ q) / (kn[good] * qn)
    return out


def softmax_topk(cosines: Sequence[float], tau: float = TAU) -> list[float]:
    """Softmax over a list of top-k cosines with temperature tau."""
    c = np.asarray(cosines, dtype=np.float64)
    if c.size == 0:
        return []
    z = (c - float(np.max(c))) / float(tau)
    e = np.exp(z)
    return (e / float(np.sum(e))).tolist()


def cosine_topk(
    keys: np.ndarray,
    q: np.ndarray,
    k: int = TOPK,
    tau: float = TAU,
) -> dict[str, Any]:
    """Exact cosine top-k with deterministic tie-breaking.

    Tie-break: lower slot index wins (stable descending sort by cosine over
    slot order 0..47), matching a stable sorted slot list.
    """
    keys = np.asarray(keys, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    k = int(k)
    if k <= 0:
        raise ValueError("k must be >= 1")
    k_eff = min(k, keys.shape[0])
    scores = cosine_scores(keys, q)
    # lexsort: last key is primary => (-score, slot) ascending
    order = np.lexsort((np.arange(keys.shape[0]), -scores))
    top = order[:k_eff]
    top_cos = scores[top]
    weights = softmax_topk(top_cos, tau=tau)
    return {
        "slots": [int(s) for s in top],
        "cosines": [float(c) for c in top_cos],
        "weights": [float(w) for w in weights],
        "all_scores": scores,
        "ranking": [int(s) for s in order],
    }


def retrieve(
    queries: np.ndarray | Sequence[Sequence[float]],
    keys: np.ndarray,
    tokens: Optional[Sequence[Token]] = None,
    k: int = TOPK,
    tau: float = TAU,
    max_queries: int = MAX_QUERIES,
    max_total: int = MAX_RETRIEVALS
) -> list[Retrieval]:
    """Multi-query retrieval: top-k per content query, <=8 queries, <=16 total."""
    qs = np.asarray(queries, dtype=np.float64)
    if qs.ndim == 1:
        qs = qs.reshape(1, -1)
    if qs.size == 0:
        return []
    k = int(k)
    if k <= 0:
        raise ValueError("k must be >= 1")
    n_by_queries = min(qs.shape[0], int(max_queries))
    n_by_total = int(max_total) // k
    n = max(0, min(n_by_queries, n_by_total))
    out: list[Retrieval] = []
    for qi in range(n):
        res = cosine_topk(keys, qs[qi], k=k, tau=tau)
        tok = tokens[qi] if tokens is not None and qi < len(tokens) else None
        out.append(
            Retrieval(
                query_index=qi,
                token_index=getattr(tok, "index", None) if tok is not None else None,
                token=tok.text if tok is not None else None,
                kind=tok.kind if tok is not None else None,
                slots=res["slots"],
                cosines=res["cosines"],
                weights=res["weights"],
            )
        )
    return out


def random_retrieval_topk(
    keys: np.ndarray,
    q: np.ndarray,
    seed: int = 0,
    qi: int = 0,
    k: int = TOPK,
    tau: float = TAU,
) -> dict[str, Any]:
    """Reference for the deterministic random_retrieval ablation (frozen Go RNG).

    For query index qi, SplitMix64(seed ^ 0xA11CE ^ (qi*131+7)) draws k slot
    indices in 0..K-1 (with replacement); cosines are recomputed for the
    replaced slots and weights are softmax(cos/tau) over those k slots.
    """
    keys = np.asarray(keys, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    kk = min(int(k), keys.shape[0])
    state = (int(seed) ^ RANDOM_RETRIEVAL_SEED_MASK ^ (int(qi) * 131 + 7)) & _MASK64
    qn = norm_rows(q)
    kn = norm_rows(keys)
    slots: list[int] = []
    cosines: list[float] = []
    for _ in range(kk):
        state, r = splitmix64_next(state)
        s = int(r % keys.shape[0])
        slots.append(s)
        cosines.append(float(np.dot(qn, kn[s])))
    weights = softmax_topk(cosines, tau=tau)
    return {"slots": slots, "cosines": cosines, "weights": weights}


# ---------------------------------------------------------------------------
# Slot permutation: consistent relabelling of keys+values
# ---------------------------------------------------------------------------
_MASK64 = (1 << 64) - 1


def splitmix64_next(state: int) -> tuple[int, int]:
    """Standard SplitMix64 step; returns (new_state, output)."""
    state = (int(state) + 0x9E3779B97F4A7C15) & _MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    z = z ^ (z >> 31)
    return state, z & _MASK64


def permutation_splitmix(n: int = K_SLOTS, seed: int = 0) -> list[int]:
    """Fisher-Yates permutation seeded by SplitMix64 (reference for permute_memory).

    Returns new_to_old: new slot i contains old slot perm[i].  The exact Go RNG
    call order is cross-checked against CLI -debug output in audit_memory.py;
    if the Go order differs, the permutation audit falls back to verifying the
    content-addressing invariant (mapped slots/weights equal) rather than RNG
    bit-equality.
    """
    perm = list(range(int(n)))
    state = int(seed) & _MASK64
    for i in range(int(n) - 1, 0, -1):
        state, r = splitmix64_next(state)
        j = int(r % (i + 1))
        perm[i], perm[j] = perm[j], perm[i]
    return perm


def permute_memory_permutation(seed: int = 0, n: int = K_SLOTS) -> list[int]:
    """Reference permute_memory permutation: SplitMix64(seed ^ 0x5EED1234), new_to_old."""
    return permutation_splitmix(n, (int(seed) ^ PERMUTE_SEED_MASK) & _MASK64)


def permute_bank(keys: np.ndarray, values: np.ndarray, perm: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Apply a consistent permutation: new[i] = old[perm[i]] for keys and values."""
    p = np.asarray(perm, dtype=np.int64)
    return np.asarray(keys)[p], np.asarray(values)[p]


def unpermute_slots(new_slots: Sequence[int], perm: Sequence[int]) -> list[int]:
    """Map slots returned on a permuted bank back to original slot identities."""
    p = np.asarray(perm, dtype=np.int64)
    return [int(p[int(s)]) for s in new_slots]


# ---------------------------------------------------------------------------
# Pairing-driven memory canvas fusion
# ---------------------------------------------------------------------------
def empty_canvas(
    default_obj_rgb: Sequence[float] = DEFAULT_OBJ_RGB,
    default_bg_rgb: Sequence[float] = DEFAULT_BG_RGB,
) -> np.ndarray:
    """8x8x11 canvas initialised with default object color, zero masks, default bg."""
    canvas = np.zeros((CANVAS_H, CANVAS_W, CANVAS_C), dtype=np.float64)
    for obj in (0, 1):
        rgb_idx = CANVAS_OBJ0_RGB if obj == 0 else CANVAS_OBJ1_RGB
        canvas[:, :, list(rgb_idx)] = np.asarray(default_obj_rgb, dtype=np.float64)
    canvas[:, :, list(CANVAS_BG_RGB)] = np.asarray(default_bg_rgb, dtype=np.float64)
    return canvas


CANVAS_LAYOUT_NAMES = ("center", "left", "right", "pair", "two")


def apply_canvas_layout(mask_sum: np.ndarray, layout: int = 0) -> np.ndarray:
    """Layout-aware placement of 8x8 mask grids (mirrors build_canvas / Go shiftMask).

    layout: 0 center, 1 left (obj0 -1), 2 right (obj0 +2),
            3 pair (obj0 -1, obj1 +2), 4 count-two (dup obj0 left+right, obj1 zero).
    Input/return: raw mask sums (2,8,8), not yet clipped.
    """
    m0 = np.array(mask_sum[0], dtype=np.float64, copy=True)
    m1 = np.array(mask_sum[1], dtype=np.float64, copy=True)

    def shift(m: np.ndarray, dx: int) -> np.ndarray:
        out = np.zeros_like(m)
        if dx == 0:
            return m
        if dx > 0:
            out[:, dx:] = m[:, :m.shape[1] - dx]
        else:
            out[:, :m.shape[1] + dx] = m[:, -dx:]
        return out

    if layout == 1:
        m0 = shift(m0, -1)
    elif layout == 2:
        m0 = shift(m0, 2)
    elif layout == 3:
        m0 = shift(m0, -1)
        m1 = shift(m1, 2)
    elif layout == 4:
        m0 = shift(m0, -1) + shift(m0, 2)
        m1 = np.zeros_like(m1)
    return np.stack([m0, m1], axis=0)


def compose_canvas(
    entries: Sequence[Mapping[str, Any]],
    values: np.ndarray,
    default_obj_rgb: Sequence[float] = DEFAULT_OBJ_RGB,
    default_bg_rgb: Sequence[float] = DEFAULT_BG_RGB,
    clip_masks: bool = True,
    clip_rgb: bool = False,
    layout: int = 0,
    premultiply: bool = True,
) -> np.ndarray:
    """Fuse retrieval results + pairings into the 8x8x11 memory canvas.

    entries are in content-token order (<=8), each:
      kind: 'shape' | 'color' | 'bg_color' | 'obj_color'
      slots: [s0, s1], weights: [w0, w1]  (top-2 retrieval, weights sum to 1)
      obj_slot: 0|1  (used for shape; for color when not is_bg)
      is_bg: bool    (used for color)

    FINAL model spec (layout head + premultiplied canvas):
      v = sum_j w_j * values[slot_j]   (4x8x8; ch0=mask, ch1..3=rgb)
      shape: mask_sum[obj_slot] += v[0]             (RGB not written)
      color: if is_bg: bg_sum += v[1:4], bg_n += 1  (mask not written)
             else:    rgb_sum[obj_slot] += v[1:4], rgb_n[obj_slot] += 1
      masks: apply layout shift (layout class from layout_head(c)), then clip to [0,1]
      obj RGB: mean over colors (default 0.08) * mask (premultiplied)
      bg RGB: mean over bg colors (default 0.90); never premultiplied.
    """
    vals = np.asarray(values, dtype=np.float64)
    if vals.shape != (K_SLOTS, VAL_CHANNELS, VAL_HW, VAL_HW):
        raise ValueError(f"values shape {vals.shape} != ({K_SLOTS},{VAL_CHANNELS},{VAL_HW},{VAL_HW})")

    mask_sum = np.zeros((2, CANVAS_H, CANVAS_W), dtype=np.float64)
    rgb_sum = np.zeros((2, CANVAS_H, CANVAS_W, 3), dtype=np.float64)
    rgb_count = np.zeros((2,), dtype=np.int64)
    bg_sum = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.float64)
    bg_count = 0

    for ent in entries:
        kind = str(ent.get("kind", ""))
        slots = [int(s) for s in ent["slots"]]
        weights = [float(w) for w in ent["weights"]]
        if len(slots) != len(weights) or len(slots) == 0:
            raise ValueError("slots/weights length mismatch")
        if any(s < 0 or s >= vals.shape[0] for s in slots):
            raise ValueError("slot index out of range")
        v = np.zeros((VAL_CHANNELS, VAL_HW, VAL_HW), dtype=np.float64)
        for s, w in zip(slots, weights):
            v += w * vals[s]
        if kind == "shape":
            obj = int(ent.get("obj_slot", 0))
            if obj not in (0, 1):
                raise ValueError(f"obj_slot must be 0 or 1, got {obj}")
            mask_sum[obj] += v[0]
        elif kind in ("color", "obj_color", "bg_color"):
            rgb = np.moveaxis(v[1:4], 0, -1)  # (8,8,3), channel order R,G,B
            is_bg = bool(ent.get("is_bg", False)) or kind == "bg_color"
            obj = int(ent.get("obj_slot", 0))
            if is_bg:
                bg_sum += rgb
                bg_count += 1
            else:
                if obj not in (0, 1):
                    raise ValueError(f"obj_slot must be 0 or 1, got {obj}")
                rgb_sum[obj] += rgb
                rgb_count[obj] += 1
        else:
            raise ValueError(f"unknown content kind: {kind!r}")

    masks = apply_canvas_layout(mask_sum, int(layout))
    canvas = empty_canvas(default_obj_rgb, default_bg_rgb)
    default_obj = np.broadcast_to(np.asarray(default_obj_rgb, dtype=np.float64), (CANVAS_H, CANVAS_W, 3)).copy()
    for obj in (0, 1):
        rgb_idx = list(CANVAS_OBJ0_RGB if obj == 0 else CANVAS_OBJ1_RGB)
        rgb = rgb_sum[obj] / float(rgb_count[obj]) if rgb_count[obj] > 0 else default_obj.copy()
        if clip_rgb:
            rgb = np.clip(rgb, 0.0, 1.0)
        m = masks[obj]
        if clip_masks:
            m = np.clip(m, 0.0, 1.0)
        if premultiply:
            rgb = rgb * m[:, :, None]
        canvas[:, :, rgb_idx] = rgb
        canvas[:, :, OBJ_MASK_CHANNEL[obj]] = m
    if bg_count > 0:
        mean_bg = bg_sum / float(bg_count)
        if clip_rgb:
            mean_bg = np.clip(mean_bg, 0.0, 1.0)
        canvas[:, :, list(CANVAS_BG_RGB)] = mean_bg
    return canvas.astype(np.float32)


def canvas_to_h1m(canvas: np.ndarray) -> np.ndarray:
    """Convert internal (8,8,11) channel-last canvas to H1M/debug channel-first (11,8,8).

    Go debug exposes "canvas" as 704 floats: channels [obj0 R,G,B, mask,
    obj1 R,G,B, mask, bg R,G,B], each channel an 8x8 row-major block (i.e.
    C-order of the (11,8,8) tensor used by the PyTorch reference model).
    """
    arr = np.asarray(canvas, dtype=np.float32)
    if arr.shape == (CANVAS_H, CANVAS_W, CANVAS_C):
        return np.ascontiguousarray(np.transpose(arr, (2, 0, 1)))
    if arr.shape == (CANVAS_C, CANVAS_H, CANVAS_W):
        return np.ascontiguousarray(arr)
    raise ValueError(f"canvas shape {arr.shape} is neither (8,8,11) nor (11,8,8)")


def canvas_from_h1m(flat: Any) -> np.ndarray:
    """Convert 704 debug floats (channel-first 11x8x8 row-major) to internal (8,8,11)."""
    arr = np.asarray(flat, dtype=np.float32).reshape(CANVAS_C, CANVAS_H, CANVAS_W)
    return np.ascontiguousarray(np.transpose(arr, (1, 2, 0)))


def compose_canvas_go(
    entries: Sequence[Mapping[str, Any]],
    values: np.ndarray,
    default_obj_rgb: Sequence[float] = DEFAULT_OBJ_RGB,
    default_bg_rgb: Sequence[float] = DEFAULT_BG_RGB,
    layout: int = 0,
) -> np.ndarray:
    """Bit-faithful reimplementation of the Go canvas fusion (forward.go).

    Includes layout-aware mask shifts (layout 0..4) and premultiplied object RGB.
    Accumulation order: wv is float32 (float32(w_j) * val); mask sums accumulate
    in float32; layout shifts operate on raw float32 mask sums; clip to [0,1];
    color sums accumulate float32 wv slices in float64 then divide and cast to
    float32; object RGB is premultiplied by the (clipped) mask in float32.
    With debug weights/slots, layout and model values this reproduces the Go
    canvas and canvas_sha256 bit-for-bit.
    """
    vals = np.asarray(values, dtype=np.float32)
    if vals.shape != (K_SLOTS, VAL_CHANNELS, VAL_HW, VAL_HW):
        raise ValueError(f"values shape {vals.shape} != ({K_SLOTS},{VAL_CHANNELS},{VAL_HW},{VAL_HW})")
    mask_sum = np.zeros((2, 64), dtype=np.float32)
    col_sum: list[list[np.ndarray]] = [[], [], []]
    for ent in entries:
        kind = str(ent.get("kind", ""))
        slots = [int(s) for s in ent["slots"]]
        weights = [float(w) for w in ent["weights"]]
        wv = np.zeros(256, dtype=np.float32)
        for s, w in zip(slots, weights):
            wv += np.float32(w) * vals[s].reshape(256)
        if kind == "shape":
            obj = int(ent.get("obj_slot", 0))
            mask_sum[obj] += wv[:64]
        elif kind in ("color", "obj_color", "bg_color"):
            is_bg = bool(ent.get("is_bg", False)) or kind == "bg_color"
            obj = int(ent.get("obj_slot", 0))
            ch = 2 if is_bg else obj
            col_sum[ch].append(wv[64:256].copy())
        else:
            raise ValueError(f"unknown content kind: {kind!r}")

    def shift_mask(m: np.ndarray, dx: int) -> np.ndarray:
        out = np.zeros(64, dtype=np.float32)
        if dx == 0:
            return m.copy()
        for y in range(8):
            for x in range(8):
                sx = x - dx
                if 0 <= sx < 8:
                    out[y * 8 + x] = m[y * 8 + sx]
        return out

    m0 = mask_sum[0]
    m1 = mask_sum[1]
    if layout == 1:
        m0 = shift_mask(m0, -1)
    elif layout == 2:
        m0 = shift_mask(m0, 2)
    elif layout == 3:
        m0 = shift_mask(m0, -1)
        m1 = shift_mask(m1, 2)
    elif layout == 4:
        m0 = (shift_mask(m0, -1) + shift_mask(m0, 2)).astype(np.float32)
        m1 = np.zeros(64, dtype=np.float32)

    flat = np.zeros((CANVAS_C, 64), dtype=np.float32)
    for kc in range(3):
        flat[kc, :] = np.float32(default_obj_rgb[kc])
        flat[4 + kc, :] = np.float32(default_obj_rgb[kc])
        flat[8 + kc, :] = np.float32(default_bg_rgb[kc])
    flat[3, :] = np.clip(m0, 0.0, 1.0).astype(np.float32)
    flat[7, :] = np.clip(m1, 0.0, 1.0).astype(np.float32)
    for ch in range(3):
        base = (0, 4, 8)[ch]
        if not col_sum[ch]:
            continue
        total = np.zeros(192, dtype=np.float64)
        for c in col_sum[ch]:
            total += c.astype(np.float64)
        mean = (total / float(len(col_sum[ch]))).astype(np.float32)
        for kc in range(3):
            flat[base + kc, :] = mean[kc * 64:(kc + 1) * 64]
    # premultiplied object layers: object RGB only where its mask is present
    for kc in range(3):
        flat[kc, :] = (flat[kc, :] * flat[3, :]).astype(np.float32)
        flat[4 + kc, :] = (flat[4 + kc, :] * flat[7, :]).astype(np.float32)
    canvas = np.ascontiguousarray(np.transpose(flat.reshape(CANVAS_C, CANVAS_H, CANVAS_W), (1, 2, 0)))
    return canvas.astype(np.float32)


def canvas_sha256(canvas: np.ndarray) -> str:
    """SHA256 of little-endian float32 bytes of the channel-first (11,8,8) canvas."""
    arr = np.ascontiguousarray(canvas_to_h1m(canvas).astype("<f4"))
    return _sha256_hex(arr.tobytes())


def entries_from_debug(
    debug: Mapping[str, Any],
    token_kinds: Mapping[int, str]
) -> list[dict[str, Any]]:
    """Build fusion entries from a CLI -debug JSON object (retrieval + pairing)."""
    pairing_by_ti: dict[int, Mapping[str, Any]] = {}
    for p in debug.get("pairing", []) or []:
        ti = p.get("token_index")
        if ti is not None:
            pairing_by_ti[int(ti)] = p
    entries: list[dict[str, Any]] = []
    for q in (debug.get("retrieval", {}) or {}).get("queries", []) or []:
        ti = int(q.get("token_index", -1))
        kind = token_kinds.get(ti)
        top = q.get("top", []) or []
        slots = [int(t["slot"]) for t in top]
        weights = [float(t["weight"]) for t in top]
        pair = pairing_by_ti.get(ti, {})
        obj_slot = int(pair.get("obj_slot", 0))
        is_bg = bool(pair.get("is_bg", False))
        entries.append(
            {
                "token_index": ti,
                "kind": kind,
                "slots": slots,
                "weights": weights,
                "obj_slot": obj_slot,
                "is_bg": is_bg,
            }
        )
    return entries


# ---------------------------------------------------------------------------
# Compression / state byte accounting
# ---------------------------------------------------------------------------
def state_accounting(
    L: int = L_MAX,
    n_queries: int = MAX_QUERIES,
    *,
    D: int = D_HYPER_128,
    T: int = T_STEPS,
    d_model: int = D_MODEL,
    z_dim: int = Z_DIM,
    val_floats: int = VAL_FLOATS,
    padded_L: int = L_MAX,
    padded_Q: int = MAX_QUERIES,
) -> dict[str, Any]:
    """Byte accounting for compressed vs raw context states (DESIGN section 1.3).

    Allocated (state_bytes_* as reported by the CLI):
      compressed_bytes = z_bytes + canvas_bytes                     = 3840
      raw_bytes        = padded_L*d_model*4 + padded_Q*val_floats*4 + canvas_bytes
                       = 16*128*4 + 8*256*4 + 2816                  = 19200
      memory_bytes     = 48*(64+256)*4                              = 61440
    Logical (unpadded) sizes show how the raw context would grow with L/Q;
    the encoder truncates prompt tokens at L=16 and content queries at 8, so
    effective logical bytes saturate at the allocated values.
    Routing/pairing small tensors are informational and NOT part of the frozen
    state_bytes_* accounting (lead formula above).
    """
    L = int(L)
    n_queries = int(n_queries)
    L_eff = min(max(L, 0), int(padded_L))
    Q_eff = min(max(n_queries, 0), int(padded_Q))
    z_bytes = int(z_dim) * 4
    canvas_bytes = CANVAS_FLOATS * 4
    compressed_bytes = z_bytes + canvas_bytes
    raw_context_alloc = int(padded_L) * int(d_model) * 4
    raw_evidence_alloc = int(padded_Q) * int(val_floats) * 4
    raw_bytes = raw_context_alloc + raw_evidence_alloc + canvas_bytes
    logical_context = L_eff * int(d_model) * 4
    logical_evidence = Q_eff * int(val_floats) * 4
    logical_raw_no_canvas = logical_context + logical_evidence
    logical_raw = logical_raw_no_canvas + canvas_bytes
    logical_context_untruncated = max(L, 0) * int(d_model) * 4
    return {
        "L": L,
        "L_effective": L_eff,
        "n_queries": n_queries,
        "Q_effective": Q_eff,
        "z_dim": int(z_dim),
        "canvas_floats": CANVAS_FLOATS,
        "raw_floats": int(padded_L) * int(d_model) + int(padded_Q) * int(val_floats),
        "z_bytes": z_bytes,
        "canvas_bytes": canvas_bytes,
        "compressed_bytes": compressed_bytes,
        "raw_context_alloc_bytes": raw_context_alloc,
        "raw_evidence_alloc_bytes": raw_evidence_alloc,
        "raw_bytes": raw_bytes,
        "memory_bytes": int(K_SLOTS) * (int(D_KEY) + int(val_floats)) * 4,
        "logical_context_bytes": logical_context,
        "logical_evidence_bytes": logical_evidence,
        "logical_raw_no_canvas_bytes": logical_raw_no_canvas,
        "logical_raw_bytes": logical_raw,
        "logical_context_untruncated_bytes": logical_context_untruncated,
        "routing_bytes": int(T) * 2 * int(D) * 4,
        "pairing_logits_bytes": int(padded_Q) * 2 * 4,
        "notes": {
            "compressed": "z (256 f32) + canvas (8x8x11 f32)",
            "raw": "padded H (16x128 f32) + padded evidence (8x256 f32) + canvas",
            "finalized_arch": "d_model=128, T=4, D=8 (128, cells 16x16 patch 8)/D=10 (256, cells 32x32 patch 8), d_h=48, dec_hidden=96, z_dim=256, raw_dim=4096",
            "padded": True,
        },
    }


# ---------------------------------------------------------------------------
# .h1m model container reader
# ---------------------------------------------------------------------------
@dataclass
class H1MModel:
    """Parsed .h1m file: 64B header + manifest JSON + vocab JSON + f32 weights + trailer."""
    path: str
    header: dict[str, Any]
    manifest: dict[str, Any]
    vocab: dict[str, Any]
    weights: np.ndarray
    tensors: dict[str, np.ndarray]
    file_sha256: str
    content_sha256: str
    trailer_sha256: str
    manifest_bytes: bytes = field(repr=False, default=b"")
    vocab_bytes: bytes = field(repr=False, default=b"")
    weights_bytes: bytes = field(repr=False, default=b"")
    checks: dict[str, Any] = field(default_factory=dict)

    _tensor_aliases = {
        "mem.keys": ("memory.keys", "mem_key", "K_key", "memory_key", "mem.key"),
        "mem.values": ("memory.values", "mem_val", "K_val", "memory_value", "mem.value", "mem.vals"),
    }

    # ---- accessors --------------------------------------------------------
    def tensor(self, name: str) -> np.ndarray:
        if name in self.tensors:
            return self.tensors[name]
        for alt in self._tensor_aliases.get(name, ()):
            if alt in self.tensors:
                return self.tensors[alt]
        key = _norm_name(name)
        matches = [n for n in self.tensors if _norm_name(n) == key]
        if matches:
            return self.tensors[matches[0]]
        raise KeyError(f"tensor {name!r} not found in manifest; have: {sorted(self.tensors)[:20]}...")

    def bank(self) -> tuple[np.ndarray, np.ndarray]:
        keys = self.tensor("mem.keys").astype(np.float32)
        values = self.tensor("mem.values").astype(np.float32)
        if keys.shape != (K_SLOTS, D_KEY):
            raise ValueError(f"mem.keys shape {keys.shape} != ({K_SLOTS},{D_KEY})")
        if values.shape != (K_SLOTS, VAL_CHANNELS, VAL_HW, VAL_HW):
            raise ValueError(f"mem.values shape {values.shape} != ({K_SLOTS},{VAL_CHANNELS},{VAL_HW},{VAL_HW})")
        return keys, values

    def tokenizer(self) -> Tokenizer:
        return Tokenizer(self.vocab)

    # ---- construction -----------------------------------------------------
    @classmethod
    def from_file(cls, path: str | Path, verify: bool = True) -> "H1MModel":
        p = Path(path)
        raw = p.read_bytes()
        if len(raw) < H1M_HEADER_SIZE + H1M_TRAILER_SIZE:
            raise ValueError(f"{p}: file too short ({len(raw)} bytes)")
        hdr_bytes = raw[:H1M_HEADER_SIZE]
        (magic, version, manifest_len, vocab_len, weights_len, total_len, flags, reserved) = H1M_HEADER.unpack_from(hdr_bytes, 0)
        if magic != H1M_MAGIC:
            raise ValueError(f"{p}: bad magic {magic!r}, expected {H1M_MAGIC!r}")
        if total_len != len(raw):
            raise ValueError(f"{p}: total_len {total_len} != file size {len(raw)}")
        if H1M_HEADER_SIZE + manifest_len + vocab_len + weights_len + H1M_TRAILER_SIZE != len(raw):
            raise ValueError(f"{p}: section lengths do not sum to file size")
        off = H1M_HEADER_SIZE
        manifest_bytes = raw[off : off + manifest_len]
        off += manifest_len
        vocab_bytes = raw[off : off + vocab_len]
        off += vocab_len
        weights_bytes = raw[off : off + weights_len]
        off += weights_len
        trailer = raw[off : off + H1M_TRAILER_SIZE]
        if off + H1M_TRAILER_SIZE != len(raw):
            raise ValueError("trailer offset mismatch")
        if weights_len % 4 != 0:
            raise ValueError(f"weights_len {weights_len} not divisible by 4")
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        vocab = json.loads(vocab_bytes.decode("utf-8"))
        weights = np.frombuffer(weights_bytes, dtype="<f4").astype(np.float32, copy=True)
        content_digest = hashlib.sha256(hdr_bytes + manifest_bytes + vocab_bytes + weights_bytes).digest()
        file_digest = hashlib.sha256(raw).hexdigest()
        checks: dict[str, Any] = {
            "magic": magic.decode("ascii", "replace"),
            "version": int(version),
            "flags": int(flags),
            "reserved": int(reserved),
            "header_reserved_zero": all(b == 0 for b in hdr_bytes[40:64]),
            "total_len_matches": True,
            "trailer_matches_content_sha256": bool(content_digest == trailer),
            "trailer_sha256": trailer.hex(),
            "file_sha256": file_digest,
            "manifest_sha256": _sha256_hex(manifest_bytes),
            "vocab_sha256": _sha256_hex(vocab_bytes),
            "weights_sha256": _sha256_hex(weights_bytes),
        }
        if verify and not checks["trailer_matches_content_sha256"]:
            raise ValueError(f"{p}: trailer SHA256 mismatch (content tampered or layout mismatch)")
        if verify and not checks["header_reserved_zero"]:
            raise ValueError(f"{p}: header reserved bytes 40..63 are not zero")

        # Manifest hash fields, if present.
        for field_name, actual in (
            ("weights_sha256", checks["weights_sha256"]),
            ("vocab_sha256", checks["vocab_sha256"]),
        ):
            if field_name in manifest:
                checks[f"manifest_{field_name}_matches"] = bool(str(manifest[field_name]).lower() == actual.lower())
                if verify and not checks[f"manifest_{field_name}_matches"]:
                    raise ValueError(f"{p}: manifest {field_name} mismatch")
        for field_name, actual in (
            ("model_sha256", content_digest.hex()),
            ("file_sha256", file_digest),
        ):
            if field_name in manifest:
                checks[f"manifest_{field_name}_matches"] = bool(str(manifest[field_name]).lower() == actual.lower())
                if verify and not checks[f"manifest_{field_name}_matches"]:
                    raise ValueError(f"{p}: manifest {field_name} mismatch")

        # Tensors: canonical order, offset in float32 units from weights start.
        tensors: dict[str, np.ndarray] = {}
        tensor_meta = manifest.get("tensors", []) or []
        spans: list[tuple[int, int, str]] = []
        for t in tensor_meta:
            name = str(t["name"])
            shape = tuple(int(x) for x in t["shape"])
            offset = int(t["offset"])
            numel = int(t["numel"]) if "numel" in t else int(np.prod(shape)) if shape else 1
            if int(np.prod(shape)) != numel:
                raise ValueError(f"{p}: tensor {name} shape {shape} product != numel {numel}")
            if offset < 0 or offset + numel > weights.size:
                raise ValueError(f"{p}: tensor {name} out of range ({offset}+{numel} > {weights.size})")
            tensors[name] = weights[offset : offset + numel].reshape(shape)
            spans.append((offset, offset + numel, name))
        spans.sort()
        overlaps = []
        for (a0, a1, an), (b0, b1, bn) in zip(spans, spans[1:]):
            if b0 < a1:
                overlaps.append((an, bn))
        checks["tensor_count"] = len(tensors)
        checks["tensor_overlaps"] = overlaps
        checks["tensor_numel_sum"] = int(sum(b - a for a, b, _ in spans))
        checks["weights_numel"] = int(weights.size)
        checks["all_weights_finite"] = bool(np.isfinite(weights).all())
        if verify and overlaps:
            raise ValueError(f"{p}: overlapping tensor spans: {overlaps[:5]}")
        if verify and not checks["all_weights_finite"]:
            raise ValueError(f"{p}: non-finite weights in model")

        # Config sanity (when present).
        cfg = manifest.get("config", {}) or {}
        checks["config_bank_k"] = cfg.get("K", cfg.get("n_slots"))
        checks["config_d_key"] = cfg.get("d_key")
        checks["config_L"] = cfg.get("L", cfg.get("max_tokens"))
        checks["config_z_dim"] = cfg.get("z_dim")
        checks["config_d_model"] = cfg.get("d_model")
        checks["config_T"] = cfg.get("T")
        checks["config_D"] = cfg.get("D")
        checks["config_raw_dim"] = cfg.get("raw_dim")
        checks["config_variant"] = cfg.get("variant", manifest.get("variant"))
        checks["manifest_variant"] = manifest.get("variant")
        checks["manifest_num_params"] = manifest.get("num_params")
        checks["manifest_model_bytes"] = manifest.get("model_bytes")
        checks["manifest_source_checkpoint_sha256"] = manifest.get("source_checkpoint_sha256")

        return cls(
            path=str(p),
            header={
                "magic": magic.decode("ascii", "replace"),
                "version": int(version),
                "manifest_len": int(manifest_len),
                "vocab_len": int(vocab_len),
                "weights_len": int(weights_len),
                "total_len": int(total_len),
                "flags": int(flags),
                "reserved": int(reserved),
            },
            manifest=manifest,
            vocab=vocab,
            weights=weights,
            tensors=tensors,
            file_sha256=file_digest,
            content_sha256=content_digest.hex(),
            trailer_sha256=trailer.hex(),
            manifest_bytes=manifest_bytes,
            vocab_bytes=vocab_bytes,
            weights_bytes=weights_bytes,
            checks=checks,
        )


def _norm_name(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


# ---------------------------------------------------------------------------
# Reference memory-layer inference API (prompt/tokens only; no labels/targets)
# ---------------------------------------------------------------------------
@dataclass
class ReferenceMemoryOutput:
    tokens: list[Token]
    content_tokens: list[Token]
    retrieval: list[Retrieval]
    pairing: list[dict[str, Any]]
    canvas: np.ndarray
    canvas_sha256: str
    state: dict[str, Any]


def reference_memory_infer(
    prompt: str,
    bank: Mapping[str, np.ndarray] | tuple[np.ndarray, np.ndarray],
    tokenizer: Tokenizer,
    query_provider: Callable[[Token, str], Sequence[float]],
    pairing_provider: Callable[[Token, str], Mapping[str, Any]],
    *,
    k: int = TOPK,
    tau: float = TAU,
    max_queries: int = MAX_QUERIES,
    max_total: int = MAX_RETRIEVALS,
    D: int = D_HYPER_128,
    T: int = T_STEPS,
) -> ReferenceMemoryOutput:
    """Reference memory-layer forward pass from prompt text only.

    Inputs are the prompt string and the model's own query/pairing heads
    (query_provider(token, prompt) -> q in R^64; pairing_provider(token, prompt)
    -> {'obj_slot': 0|1, 'is_bg': bool}).  There is deliberately NO argument for
    target slots, labels, answer indices, or scene metadata: content addressing
    and pairing are functions of the prompt tokens only.
    """
    if isinstance(bank, Mapping):
        keys, values = bank["keys"], bank["values"]
    else:
        keys, values = bank
    tokens = tokenizer.tokenize(prompt)
    content = tokenizer.content_tokens(tokens, max_queries=max_queries)
    queries = [np.asarray(query_provider(tok, prompt), dtype=np.float64) for tok in content]
    retrievals = retrieve(queries, keys, tokens=content, k=k, tau=tau, max_queries=max_queries, max_total=max_total)
    pairing: list[dict[str, Any]] = []
    token_kinds: dict[int, str] = {}
    index_of = {id(t): i for i, t in enumerate(tokens)}
    for tok, ret in zip(content, retrievals):
        p = pairing_provider(tok, prompt)
        ti = index_of.get(id(tok), -1)
        token_kinds[ti] = tok.kind
        is_bg_eff = bool(p.get("is_bg", False)) and tok.kind == "color"
        pairing.append(
            {
                "token_index": ti,
                "token": tok.text,
                "kind": tok.kind,
                "obj_slot": int(p.get("obj_slot", 0)),
                "is_bg": is_bg_eff,
            }
        )
    entries: list[dict[str, Any]] = []
    pair_by_ti = {int(p["token_index"]): p for p in pairing}
    for ret in retrievals:
        tok = content[ret.query_index]
        ti = index_of.get(id(tok), -1)
        p = pair_by_ti.get(int(ti), {})
        entries.append(
            {
                "kind": tok.kind,
                "slots": ret.slots,
                "weights": ret.weights,
                "obj_slot": int(p.get("obj_slot", 0)),
                "is_bg": bool(p.get("is_bg", False)),
            }
        )
    canvas = compose_canvas(entries, values)
    state = state_accounting(L=len(tokens), n_queries=len(retrievals), D=D, T=T)
    return ReferenceMemoryOutput(
        tokens=tokens,
        content_tokens=content,
        retrieval=retrievals,
        pairing=pairing,
        canvas=canvas,
        canvas_sha256=canvas_sha256(canvas),
        state=state,
    )


# ---------------------------------------------------------------------------
# Independent L2 text encoder / query / pairing heads from exported weights
# ---------------------------------------------------------------------------
try:  # scipy is available in the dev env; fall back to math.erf if not
    from scipy.special import erf as _erf_vec
except Exception:  # pragma: no cover
    _erf_vec = np.vectorize(math.erf)


def _gelu(x: np.ndarray) -> np.ndarray:
    """Exact GELU (PyTorch F.gelu default, approximate='none')."""
    x = np.asarray(x, dtype=np.float64)
    return 0.5 * x * (1.0 + _erf_vec(x / math.sqrt(2.0)))


def _softmax_rows(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    mx = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - mx)
    return e / np.sum(e, axis=axis, keepdims=True)


def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = x.mean(axis=-1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def _tensor_any(model: "H1MModel", *names: str) -> np.ndarray:
    last_err: Optional[Exception] = None
    for n in names:
        try:
            return model.tensor(n)
        except Exception as e:  # try next alias
            last_err = e
    raise KeyError(f"none of tensors {names} found ({last_err})")


def reference_text_forward(
    model: "H1MModel",
    token_ids: Sequence[int],
    content_positions: Optional[Sequence[int]] = None,
) -> dict[str, Any]:
    """Independent NumPy forward of the L2 text encoder, q_proj and pairing heads.

    Re-implemented from DESIGN_H1.md section 1.1 (and the frozen export tensor
    names).  Inputs: token ids (<=16, padded with <pad>=0) and content token
    positions.  Returns per-content-token queries q (Q,64), pairing logits/probs
    and argmaxes, plus H/c for cross-checking.
    """
    cfg = model.manifest.get("config", {}) or {}
    d = int(cfg.get("d_model", 128))
    n_layers = int(cfg.get("n_layers", 4))
    n_heads = int(cfg.get("n_heads", 4))
    max_len = int(cfg.get("max_tokens", cfg.get("L", L_MAX)))
    hd = d // n_heads

    ids = [int(x) for x in token_ids][:max_len]
    n_real = len(ids)
    ids = ids + [0] * (max_len - len(ids))
    ids_arr = np.asarray(ids, dtype=np.int64)
    pad = (ids_arr == 0)

    emb = _tensor_any(model, "text.emb", "token_emb", "emb").astype(np.float64)
    pos = _tensor_any(model, "text.pos", "pos").astype(np.float64)
    x = emb[ids_arr] + pos[:max_len]  # (L,d)

    for i in range(n_layers):
        w1 = _tensor_any(model, f"text.layers.{i}.ln1.w").astype(np.float64)
        b1 = _tensor_any(model, f"text.layers.{i}.ln1.b").astype(np.float64)
        wqkv = _tensor_any(model, f"text.layers.{i}.qkv").astype(np.float64)
        bqkv = _tensor_any(model, f"text.layers.{i}.qkv.bias").astype(np.float64)
        wproj = _tensor_any(model, f"text.layers.{i}.proj").astype(np.float64)
        bproj = _tensor_any(model, f"text.layers.{i}.proj.bias").astype(np.float64)
        w2 = _tensor_any(model, f"text.layers.{i}.ln2.w").astype(np.float64)
        b2 = _tensor_any(model, f"text.layers.{i}.ln2.b").astype(np.float64)
        wfc1 = _tensor_any(model, f"text.layers.{i}.fc1").astype(np.float64)
        bfc1 = _tensor_any(model, f"text.layers.{i}.fc1.bias").astype(np.float64)
        wfc2 = _tensor_any(model, f"text.layers.{i}.fc2").astype(np.float64)
        bfc2 = _tensor_any(model, f"text.layers.{i}.fc2.bias").astype(np.float64)

        h = _layer_norm(x, w1, b1)
        qkv = h @ wqkv.T + bqkv  # (L,3d)
        qkv = qkv.reshape(max_len, 3, n_heads, hd)
        q = qkv[:, 0].transpose(1, 0, 2)  # (H,L,hd)
        k = qkv[:, 1].transpose(1, 0, 2)
        v = qkv[:, 2].transpose(1, 0, 2)
        scores = (q @ k.transpose(0, 2, 1)) / math.sqrt(hd)  # (H,L,L)
        scores[:, :, pad] = -1e9
        p = _softmax_rows(scores, axis=-1)
        o = (p @ v).transpose(1, 0, 2).reshape(max_len, d)
        x = x + (o @ wproj.T + bproj)
        h2 = _layer_norm(x, w2, b2)
        x = x + (_gelu(h2 @ wfc1.T + bfc1) @ wfc2.T + bfc2)
    H = _layer_norm(
        x,
        _tensor_any(model, "text.ln_f.w").astype(np.float64),
        _tensor_any(model, "text.ln_f.b").astype(np.float64),
    )
    pq = _tensor_any(model, "text.pool_query").astype(np.float64)
    sc = (H @ pq) / math.sqrt(d)
    sc[pad] = -1e9
    pw = _softmax_rows(sc, axis=-1)
    c = (pw[:, None] * H).sum(axis=0)

    # layout head: layout_logits = layout_head(c) over 5 classes (center/left/right/pair/two)
    try:
        wl = _tensor_any(model, "layout", "layout_head", "layout_head.weight").astype(np.float64)
        bl = _tensor_any(model, "layout.bias", "layout_head.bias").astype(np.float64)
        layout_logits = c @ wl.T + bl
        layout_probs = _softmax_rows(layout_logits)
        layout_class = int(np.argmax(layout_logits))
    except Exception:
        layout_logits = np.zeros(5, dtype=np.float64)
        layout_probs = np.full(5, 0.2, dtype=np.float64)
        layout_class = 0

    positions = [int(p) for p in (content_positions or [])][:MAX_QUERIES]
    out: dict[str, Any] = {
        "H": H, "c": c, "content_positions": positions,
        "token_ids": ids_arr, "pad": pad, "n_real": n_real,
        "layout_logits": layout_logits, "layout_probs": layout_probs, "layout_class": layout_class,
        "layout_name": CANVAS_LAYOUT_NAMES[layout_class],
    }
    if positions:
        Hq = H[np.asarray(positions, dtype=np.int64)]
        wq = _tensor_any(model, "text.q_proj").astype(np.float64)
        bq = _tensor_any(model, "text.q_proj.bias").astype(np.float64)
        q = Hq @ wq.T + bq
        wo = _tensor_any(model, "pair.obj").astype(np.float64)
        bo = _tensor_any(model, "pair.obj.bias").astype(np.float64)
        wb = _tensor_any(model, "pair.bg").astype(np.float64)
        bb = _tensor_any(model, "pair.bg.bias").astype(np.float64)
        obj_logits = Hq @ wo.T + bo
        bg_logits = Hq @ wb.T + bb
        obj_prob = _softmax_rows(obj_logits, axis=-1)
        bg_prob = _softmax_rows(bg_logits, axis=-1)
        out.update({
            "q": q,
            "obj_logits": obj_logits, "bg_logits": bg_logits,
            "obj_prob": obj_prob, "bg_prob": bg_prob,
            "obj_slot": np.argmax(obj_prob, axis=-1).astype(np.int64),
            "is_bg": (np.argmax(bg_prob, axis=-1) == 1),
        })
    else:
        out.update({
            "q": np.zeros((0, D_KEY)), "obj_logits": np.zeros((0, 2)), "bg_logits": np.zeros((0, 2)),
            "obj_prob": np.zeros((0, 2)), "bg_prob": np.zeros((0, 2)),
            "obj_slot": np.zeros((0,), dtype=np.int64), "is_bg": np.zeros((0,), dtype=bool),
        })
    return out


def reference_memory_from_prompt(
    model: "H1MModel",
    prompt: str,
    *,
    k: int = TOPK,
    tau: float = TAU,
    max_queries: int = MAX_QUERIES,
    max_total: int = MAX_RETRIEVALS,
) -> dict[str, Any]:
    """Fully independent memory-layer pass from prompt text + exported weights.

    Steps: tokenizer -> L2 encoder (NumPy) -> q_t / pairing head -> cosine top-k
    against parsed mem.keys/mem.values -> pairing-driven canvas fusion -> state
    accounting.  Only the prompt string is an input; no labels, target slots or
    scene metadata are accepted.
    """
    tz = Tokenizer(model.vocab)
    keys, values = model.bank()
    toks = tz.tokenize(prompt)
    content_positions = [i for i, t in enumerate(toks) if t.kind in CONTENT_KINDS][:max_queries]
    enc = reference_text_forward(model, [t.id for t in toks], content_positions=content_positions)
    qs = enc["q"]
    content = [toks[i] for i in content_positions]
    rets = retrieve(qs, keys, tokens=content, k=k, tau=tau, max_queries=max_queries, max_total=max_total)
    entries: list[dict[str, Any]] = []
    pairing: list[dict[str, Any]] = []
    for qi, pos in enumerate(content_positions[: len(rets)]):
        tok = toks[pos]
        obj = int(enc["obj_slot"][qi])
        is_bg = bool(enc["is_bg"][qi]) and tok.kind == "color"  # shape tokens ignore bg head
        entries.append({
            "kind": tok.kind, "slots": rets[qi].slots, "weights": rets[qi].weights,
            "obj_slot": obj, "is_bg": is_bg,
        })
        pairing.append({
            "token_index": pos, "token": tok.text, "kind": tok.kind,
            "obj_slot": obj, "obj_prob": [float(x) for x in enc["obj_prob"][qi]],
            "is_bg": is_bg, "bg_prob": [float(x) for x in enc["bg_prob"][qi]],
        })
    layout_class = int(enc["layout_class"])
    canvas = compose_canvas(entries, values, layout=layout_class)
    state = state_accounting(L=len(toks), n_queries=len(rets))
    return {
        "tokens": toks,
        "layout": {"class": layout_class, "name": CANVAS_LAYOUT_NAMES[layout_class],
                   "probs": [float(x) for x in enc["layout_probs"]]},
        "content_tokens": content,
        "content_positions": content_positions,
        "q": qs,
        "obj_prob": enc["obj_prob"], "bg_prob": enc["bg_prob"],
        "obj_slot": enc["obj_slot"], "is_bg": enc["is_bg"],
        "retrieval": rets,
        "entries": entries,
        "pairing": pairing,
        "canvas": canvas,
        "canvas_sha256": canvas_sha256(canvas),
        "state": state,
        "H": enc["H"], "c": enc["c"],
    }


# ---------------------------------------------------------------------------
# Routing helpers matching the frozen Go conventions (local sparse wiring)
# ---------------------------------------------------------------------------
ROUTING_RANDOM_SEED_MASK = 0xBADF00D


def local_dims_for(cells: int) -> list[int]:
    """FINAL sparse local wiring: 128 (cells 16) -> {0,1,4,5}; 256 (cells 32) -> {0,1,5,6}."""
    return [0, 1, 4, 5] if int(cells) == 16 else [0, 1, 5, 6]


def routing_effective(q: Sequence[float], r: Sequence[float]) -> np.ndarray:
    """effective[e] = sum_{d+s = e mod D} q[d] * r[s] (circular convolution)."""
    q = np.asarray(q, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    D = q.size
    eff = np.zeros(D, dtype=np.float64)
    for d in range(D):
        for s in range(D):
            eff[(d + s) % D] += q[d] * r[s]
    return eff


def top2_idx(x: Sequence[float]) -> list[int]:
    """Go top2Idx: top-2 indices in descending value; ties keep the lower index first."""
    arr = [float(v) for v in x]
    a = b = -1
    for i, v in enumerate(arr):
        if a < 0 or v > arr[a]:
            b = a
            a = i
        elif b < 0 or v > arr[b]:
            b = i
    return [i for i in (a, b) if i >= 0]


def fixed_routing_probs(local_dims: Sequence[int], D: int, t: int) -> tuple[np.ndarray, np.ndarray]:
    """FINAL fixed_routing: global cyclic hypercube dims; q one-hot at t % D, r one-hot at dim 0.

    (local_dims is accepted for API symmetry but the frozen Go ablation is global cyclic.)
    """
    ql = np.full(D, -1e9, dtype=np.float64)
    rl = np.full(D, -1e9, dtype=np.float64)
    ql[int(t) % int(D)] = 0.0
    rl[0] = 0.0
    return _softmax_rows(ql), _softmax_rows(rl)


def random_routing_probs(local_dims: Sequence[int], D: int, seed: int = 0, t: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """FINAL random_routing q/r: SplitMix64(seed ^ 0xBADF00D ^ (t*7919+17)) draws -log(u+1e-12)
    for ALL D dims (per dim: q draw then r draw); effective = conv(q,r); cell mapping is a
    separate random permutation per step (not exposed in routing debug)."""
    state = (int(seed) ^ ROUTING_RANDOM_SEED_MASK ^ (int(t) * 7919 + 17)) & _MASK64
    ql = np.zeros(D, dtype=np.float64)
    rl = np.zeros(D, dtype=np.float64)
    for d in range(int(D)):
        state, r = splitmix64_next(state)
        u = float(r >> 11) / float(1 << 53)
        ql[d] = -math.log(u + 1e-12)
        state, r = splitmix64_next(state)
        u = float(r >> 11) / float(1 << 53)
        rl[d] = -math.log(u + 1e-12)
    return _softmax_rows(ql), _softmax_rows(rl)


def layout_routing_dims(layout_class: int, local_dims: Sequence[int], cells: int = 16) -> tuple[list[int], list[int]]:
    """FINAL default routing wiring: pair/two layouts use vertical local dims and r={0}; else local_dims."""
    ld = [int(x) for x in local_dims]
    if int(layout_class) in (3, 4):
        return ([4, 5] if int(cells) == 16 else [5, 6]), [0]
    return ld, ld


def sparse_effective(eff: Sequence[float]) -> np.ndarray:
    """sparse ablation: keep top-2 effective dims, zero others, renormalise to sum 1."""
    arr = np.asarray(eff, dtype=np.float64)
    idx = top2_idx(arr)
    nw = np.zeros_like(arr)
    total = float(sum(arr[j] for j in idx))
    if total == 0.0:
        total = 1.0
    for j in idx:
        nw[j] = arr[j] / total
    return nw


# ---------------------------------------------------------------------------
# DESIGN-derived fallback vocab (used only for self-contained tests when the
# exported data/vocab.json is not available; never used to override shipped vocab)
# ---------------------------------------------------------------------------
_DESIGN_SHAPES = [
    ("circle", ["圆", "圆形", "圆圈"], "circle"),
    ("ring", ["圆环", "环", "环形"], "ring"),
    ("square", ["方块", "方形", "正方形", "圆角方块"], "square"),
    ("triangle", ["三角", "三角形"], "triangle"),
    ("diamond", ["菱形", "钻石"], "diamond"),
    ("star", ["星形", "星星", "五角星", "星"], "star"),
    ("heart", ["爱心", "心形", "心"], "heart"),
    ("cross", ["十字", "叉号", "叉"], "cross"),
    ("plus", ["加号", "加"], "plus"),
    ("hexagon", ["六边形", "六角形"], "hexagon"),
    ("stripes", ["条纹", "条带"], "stripes"),
    ("checker", ["网格", "棋盘", "格子"], "checker"),
    ("dots", ["圆点", "波点", "点"], "dots"),
]
_DESIGN_COLORS = [
    ("red", ["红", "红色"], "red"),
    ("blue", ["蓝", "蓝色"], "blue"),
    ("green", ["绿", "绿色"], "green"),
    ("yellow", ["黄", "黄色"], "yellow"),
    ("purple", ["紫", "紫色"], "purple"),
    ("orange", ["橙", "橙色", "橘色"], "orange"),
    ("cyan", ["青", "青色", "天蓝"], "cyan"),
    ("pink", ["粉", "粉色", "粉红"], "pink"),
    ("white", ["白", "白色"], "white"),
    ("black", ["黑", "黑色"], "black"),
]
_DESIGN_FUNC_ZH = ["在", "上", "的", "和", "与", "跟", "背景", "左", "右", "中间", "左边", "右边", "中心", "大", "小", "一个", "两个", "有", "是", "图案", "颜色"]
_DESIGN_FUNC_EN = ["a", "an", "the", "on", "in", "with", "and", "background", "left", "right", "center", "middle", "big", "large", "small", "two", "one", "of", "at", "to", "is", "are"]


def design_vocab() -> dict[str, Any]:
    """Build a vocab dict in the frozen schema from DESIGN section 2 (test/fallback only)."""
    toks: list[dict[str, Any]] = [{"text": "<pad>", "kind": "pad"}, {"text": "<unk>", "kind": "unk"}]
    for sid, (concept, zh, en) in enumerate(_DESIGN_SHAPES):
        for s in zh:
            toks.append({"text": s, "kind": "shape", "concept": concept, "shape_id": sid, "lang": "zh"})
        toks.append({"text": en, "kind": "shape", "concept": concept, "shape_id": sid, "lang": "en"})
    for cid, (concept, zh, en) in enumerate(_DESIGN_COLORS):
        for s in zh:
            toks.append({"text": s, "kind": "color", "concept": concept, "color_id": cid, "lang": "zh"})
        toks.append({"text": en, "kind": "color", "concept": concept, "color_id": cid, "lang": "en"})
    for s in _DESIGN_FUNC_ZH:
        toks.append({"text": s, "kind": "func", "lang": "zh"})
    for s in _DESIGN_FUNC_EN:
        toks.append({"text": s, "kind": "func", "lang": "en"})
    return {
        "version": 1,
        "max_tokens": L_MAX,
        "tokens": toks,
        "shape_slot_base": SHAPE_SLOT_BASE,
        "objcolor_slot_base": OBJCOLOR_SLOT_BASE,
        "bgcolor_slot_base": BGCOLOR_SLOT_BASE,
        "num_slots": K_SLOTS,
    }


__all__ = [
    "K_SLOTS", "D_KEY", "VAL_CHANNELS", "VAL_HW", "VAL_FLOATS", "CANVAS_H",
    "CANVAS_W", "CANVAS_C", "CANVAS_FLOATS", "Z_DIM", "Z_BYTES", "CANVAS_BYTES",
    "D_MODEL", "L_MAX", "TOPK", "TAU", "MAX_QUERIES", "MAX_RETRIEVALS",
    "MEMORY_BYTES", "ROLE_BUCKETS", "BUCKET_ROLES", "DEFAULT_OBJ_RGB",
    "DEFAULT_BG_RGB", "Token", "Tokenizer", "Retrieval", "cosine_scores",
    "cosine_topk", "softmax_topk", "retrieve", "norm_rows", "splitmix64_next",
    "permutation_splitmix", "permute_memory_permutation", "permute_bank", "unpermute_slots", "empty_canvas",
    "random_retrieval_topk", "PERMUTE_SEED_MASK", "RANDOM_RETRIEVAL_SEED_MASK",
    "CANVAS_LAYOUT_NAMES", "apply_canvas_layout", "ROUTING_RANDOM_SEED_MASK", "local_dims_for",
    "routing_effective", "top2_idx", "fixed_routing_probs", "random_routing_probs",
    "layout_routing_dims", "sparse_effective",
    "compose_canvas", "compose_canvas_go", "canvas_sha256", "canvas_to_h1m", "canvas_from_h1m", "entries_from_debug", "state_accounting",
    "H1MModel", "ReferenceMemoryOutput", "reference_memory_infer", "design_vocab",
    "reference_text_forward", "reference_memory_from_prompt",
]
