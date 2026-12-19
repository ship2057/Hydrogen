# SPDX-License-Identifier: AGPL-3.0-or-later
"""Byte-level BPE tokenizer trained from scratch for Hydrogen H2 tiny LLM.

Layout (matches SPEC.md):
  id 0 = <pad>, 1 = <bos>, 2 = <eos>, 3 = <unk>
  id 4..259 = raw bytes 0..255 (UTF-8)
  id 260+i = merge i, merges[i] = [a, b]
Training uses regex pieces; INFERENCE ENCODING IS GLOBAL (no pretokenization):
  UTF-8 bytes -> ids+4, then repeatedly merge the adjacent pair with the smallest
  merge rank (tie-break: leftmost) until no adjacent pair has a merge rule.
"""
import argparse
import json
import re
import time
from collections import Counter, defaultdict
import heapq

PAD_ID, BOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3
BYTE_OFFSET = 4
N_SPECIAL = 4
N_BYTES = 256
FIRST_MERGE_ID = BYTE_OFFSET + N_BYTES  # 260
DEFAULT_VOCAB = 4096

# Regex used only to collect word frequencies during BPE training.
_PIECE_RE = re.compile(r"[A-Za-z_]+|[0-9]+|[^\sA-Za-z0-9_]+|\s+")


def pretokenize_for_training(text):
    return _PIECE_RE.findall(text)


class ByteBPE:
    def __init__(self, merges=None, vocab_size=DEFAULT_VOCAB):
        self.merges = [list(m) for m in (merges or [])]
        self.vocab_size = vocab_size
        self.pad_id, self.bos_id, self.eos_id, self.unk_id = PAD_ID, BOS_ID, EOS_ID, UNK_ID
        self.ranks = {(a, b): i for i, (a, b) in enumerate(self.merges)}
        self._id_bytes = None

    # ---------- encoding (global BPE, deterministic, heap version) ----------
    def encode_ids(self, text):
        """Encode text to token ids (no specials), globally applying merges."""
        if not text:
            return []
        ids = [BYTE_OFFSET + b for b in text.encode("utf-8")]
        n = len(ids)
        prev = list(range(-1, n - 1))
        nxt = list(range(1, n + 1))
        nxt[n - 1] = -1
        alive = [True] * n
        val = list(ids)
        heap = []
        ranks = self.ranks

        def push(i):
            j = nxt[i]
            if i >= 0 and j != -1 and alive[i] and alive[j]:
                r = ranks.get((val[i], val[j]))
                if r is not None:
                    heapq.heappush(heap, (r, i))

        for i in range(n - 1):
            push(i)
        while heap:
            r, i = heapq.heappop(heap)
            if not alive[i]:
                continue
            j = nxt[i]
            if j == -1 or not alive[j]:
                continue
            cur = ranks.get((val[i], val[j]))
            if cur != r:
                continue
            # merge j into i
            val[i] = FIRST_MERGE_ID + r
            alive[j] = False
            k = nxt[j]
            nxt[i] = k
            if k != -1:
                prev[k] = i
            push(prev[i])
            push(i)
        out = []
        i = 0
        while i != -1:
            if alive[i]:
                out.append(val[i])
            i = nxt[i]
        return out

    def encode(self, text, bos=False, eos=False):
        ids = self.encode_ids(text)
        if bos:
            ids = [BOS_ID] + ids
        if eos:
            ids = ids + [EOS_ID]
        return ids

    # naive reference for tests
    def encode_naive(self, text):
        ids = [BYTE_OFFSET + b for b in text.encode("utf-8")]
        while len(ids) >= 2:
            best = None
            bi = -1
            for i in range(len(ids) - 1):
                r = self.ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best is None or r < best):
                    best = r
                    bi = i
            if bi < 0:
                break
            ids = ids[:bi] + [FIRST_MERGE_ID + best] + ids[bi + 2:]
        return ids

    # ---------- decoding ----------
    def _build_id_bytes(self):
        if self._id_bytes is not None:
            return
        tbl = [b""] * (FIRST_MERGE_ID + len(self.merges))
        for b in range(N_BYTES):
            tbl[BYTE_OFFSET + b] = bytes([b])
        tbl[PAD_ID] = tbl[BOS_ID] = tbl[EOS_ID] = tbl[UNK_ID] = b""
        for i, (a, b) in enumerate(self.merges):
            tbl[FIRST_MERGE_ID + i] = tbl[a] + tbl[b]
        self._id_bytes = tbl

    def decode(self, ids):
        self._build_id_bytes()
        tbl = self._id_bytes
        return b"".join(tbl[t] if 0 <= t < len(tbl) else b"" for t in ids).decode("utf-8", errors="replace")

    # ---------- (de)serialization ----------
    def to_dict(self):
        return {
            "type": "byte_bpe",
            "vocab_size": self.vocab_size,
            "base": "bytes",
            "byte_offset": BYTE_OFFSET,
            "special": {"pad": PAD_ID, "bos": BOS_ID, "eos": EOS_ID, "unk": UNK_ID},
            "merges": self.merges,
            "normalize": "none",
            "pretokenize": "none",
            "encode_algorithm": "global_bpe_min_rank_leftmost_single_merge",
            "decode_algorithm": "expand_merges_then_utf8",
        }

    @classmethod
    def from_dict(cls, d):
        return cls(d["merges"], d.get("vocab_size", len(d["merges"]) + FIRST_MERGE_ID))

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def train_bpe(texts, vocab_size=DEFAULT_VOCAB, verbose=True):
    """Train byte-level BPE from scratch on an iterable of text strings."""
    t0 = time.time()
    n_merges = vocab_size - FIRST_MERGE_ID
    assert n_merges > 0
    word_counts = Counter()
    n_chars = 0
    for text in texts:
        n_chars += len(text)
        for piece in pretokenize_for_training(text):
            raw = piece.encode("utf-8")
            if raw:
                word_counts[tuple(BYTE_OFFSET + b for b in raw)] += 1
    if verbose:
        print(f"[bpe] {n_chars} chars, {len(word_counts)} unique pieces, {sum(word_counts.values())} tokens, {time.time()-t0:.1f}s", flush=True)

    words = [list(w) for w in word_counts.keys()]
    counts = list(word_counts.values())
    pair_counts = Counter()
    pair_words = defaultdict(set)
    for wi, w in enumerate(words):
        c = counts[wi]
        for i in range(len(w) - 1):
            p = (w[i], w[i + 1])
            pair_counts[p] += c
            pair_words[p].add(wi)

    merges = []
    for mi in range(n_merges):
        if not pair_counts:
            break
        # deterministic: highest count, then lexicographically smallest pair
        best = None
        best_c = -1
        for p, c in pair_counts.items():
            if c > best_c or (c == best_c and (best is None or p < best)):
                best = p
                best_c = c
        if best_c <= 0:
            break
        a, b = best
        new_id = FIRST_MERGE_ID + mi
        merges.append([a, b])
        affected = list(pair_words.get(best, ()))
        for wi in affected:
            w = words[wi]
            if len(w) < 2:
                continue
            c = counts[wi]
            # remove old pair contributions
            for i in range(len(w) - 1):
                p = (w[i], w[i + 1])
                pair_counts[p] -= c
                if pair_counts[p] <= 0:
                    del pair_counts[p]
                pair_words[p].discard(wi)
            # merge non-overlapping left-to-right
            nw = []
            i = 0
            L = len(w)
            while i < L:
                if i + 1 < L and w[i] == a and w[i + 1] == b:
                    nw.append(new_id)
                    i += 2
                else:
                    nw.append(w[i])
                    i += 1
            words[wi] = nw
            for i in range(len(nw) - 1):
                p = (nw[i], nw[i + 1])
                pair_counts[p] += c
                pair_words[p].add(wi)
        pair_counts.pop(best, None)
        pair_words.pop(best, None)
        if verbose and (mi + 1) % 500 == 0:
            print(f"[bpe] merge {mi+1}/{n_merges} best={best} count={best_c} vocab={new_id+1} {time.time()-t0:.1f}s", flush=True)
    if verbose:
        print(f"[bpe] done: {len(merges)} merges, vocab={FIRST_MERGE_ID+len(merges)}, {time.time()-t0:.1f}s", flush=True)
    return ByteBPE(merges, vocab_size=FIRST_MERGE_ID + len(merges))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True, help="train JSONL files (response/prompt text used)")
    ap.add_argument("--out", required=True, help="tokenizer.json output path")
    ap.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB)
    ap.add_argument("--max-chars", type=int, default=12_000_000)
    args = ap.parse_args()

    def texts():
        n = 0
        for path in args.data:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    ex = json.loads(line)
                    p = ex.get("prompt", "")
                    r = ex.get("response", ex.get("teacher_response", ""))
                    t = p + "\n" + r + "\n"
                    yield t
                    n += len(t)
                    if n >= args.max_chars:
                        return

    tok = train_bpe(texts(), vocab_size=args.vocab_size)
    tok.save(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
