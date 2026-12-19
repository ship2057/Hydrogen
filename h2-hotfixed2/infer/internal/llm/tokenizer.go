package llm

import (
	"fmt"
	"sort"
	"strings"

	"hydrogen_h2/runtime/internal/h2m"
)

// Tokenizer implements the H2 tokenizers. Primary: byte_bpe (0=pad,1=bos,2=eos,3=unk,
// byte b -> byteOffset+b, merges [[a,b],...] -> id mergeBase+i in order; BPE encode with
// smallest-merge-rank, leftmost tie-break, single occurrence per step; decode recursively).
type Tokenizer struct {
	Kind       string
	ByteOffset int
	MergeBase  int
	Merges     [][2]int
	rank       map[[2]int]int
	expanded   map[int][]byte
	Vocab      []string
	vocabByLen []string
	vocabID    map[string]int
	ByteToID   [256]int
	BosID      int
	EosID      int
	PadID      int
	UnkID      int
	AddBOS     bool
}

func NewTokenizer(cfg h2m.Config, ts h2m.TokenizerSpec) (*Tokenizer, error) {
	t := &Tokenizer{Kind: ts.Type, BosID: cfg.BosID, EosID: cfg.EosID, PadID: cfg.PadID, UnkID: cfg.UnkID, AddBOS: true, expanded: make(map[int][]byte)}
	if t.Kind == "" {
		t.Kind = "byte_bpe"
	}
	if ts.Special != nil {
		if v, ok := ts.Special["bos"]; ok {
			t.BosID = v
		}
		if v, ok := ts.Special["eos"]; ok {
			t.EosID = v
		}
		if v, ok := ts.Special["pad"]; ok {
			t.PadID = v
		}
		if v, ok := ts.Special["unk"]; ok {
			t.UnkID = v
		}
	}
	switch t.Kind {
	case "byte_bpe":
		t.ByteOffset = ts.ByteOffset
		if t.ByteOffset == 0 {
			t.ByteOffset = 4
		}
		t.MergeBase = ts.MergeBase
		if t.MergeBase == 0 {
			t.MergeBase = t.ByteOffset + 256
		}
		if len(ts.Merges) == 0 {
			return nil, fmt.Errorf("byte_bpe tokenizer: merges missing")
		}
		t.Merges = make([][2]int, 0, len(ts.Merges))
		t.rank = make(map[[2]int]int, len(ts.Merges))
		for i, m := range ts.Merges {
			if len(m) != 2 {
				return nil, fmt.Errorf("byte_bpe merge %d: want [a,b], got %v", i, m)
			}
			p := [2]int{m[0], m[1]}
			t.Merges = append(t.Merges, p)
			t.rank[p] = i
		}
		for b := 0; b < 256; b++ {
			t.ByteToID[b] = t.ByteOffset + b
		}
		t.VocabSizeCheck(ts)
	case "byte":
		t.ByteOffset = ts.ByteOffset
		if t.ByteOffset == 0 {
			t.ByteOffset = 4
		}
		for b := 0; b < 256; b++ {
			t.ByteToID[b] = t.ByteOffset + b
		}
	case "char":
		if len(ts.Vocab) == 0 {
			return nil, fmt.Errorf("char tokenizer: vocab missing")
		}
		t.Vocab = append([]string{}, ts.Vocab...)
		t.vocabByLen = append([]string{}, ts.Vocab...)
		sort.SliceStable(t.vocabByLen, func(i, j int) bool {
			if len(t.vocabByLen[i]) != len(t.vocabByLen[j]) {
				return len(t.vocabByLen[i]) > len(t.vocabByLen[j])
			}
			return t.vocabByLen[i] < t.vocabByLen[j]
		})
		t.vocabID = make(map[string]int, len(ts.Vocab))
		for i, v := range ts.Vocab {
			if _, ok := t.vocabID[v]; !ok {
				t.vocabID[v] = i
			}
		}
	default:
		return nil, fmt.Errorf("unsupported tokenizer type %q", t.Kind)
	}
	return t, nil
}

func (t *Tokenizer) VocabSizeCheck(ts h2m.TokenizerSpec) {
	// no-op hook for future validation; vocab size is taken from model config.
}

// Encode converts text to token ids WITHOUT special tokens (BOS is added by the engine).
func (t *Tokenizer) Encode(text string) []int {
	switch t.Kind {
	case "byte_bpe":
		bytes := []byte(text)
		ids := make([]int, len(bytes))
		for i, b := range bytes {
			ids[i] = t.ByteToID[b]
		}
		for len(ids) >= 2 {
			bestRank := -1
			bestPos := -1
			for i := 0; i+1 < len(ids); i++ {
				if r, ok := t.rank[[2]int{ids[i], ids[i+1]}]; ok {
					if bestRank < 0 || r < bestRank {
						bestRank = r
						bestPos = i
					}
				}
			}
			if bestPos < 0 {
				break
			}
			newID := t.MergeBase + bestRank
			out := make([]int, 0, len(ids)-1)
			out = append(out, ids[:bestPos]...)
			out = append(out, newID)
			out = append(out, ids[bestPos+2:]...)
			ids = out
		}
		return ids
	case "byte":
		bytes := []byte(text)
		ids := make([]int, len(bytes))
		for i, b := range bytes {
			ids[i] = t.ByteToID[b]
		}
		return ids
	case "char":
		var ids []int
		s := text
		for len(s) > 0 {
			found := false
			for _, k := range t.vocabByLen {
				if k != "" && strings.HasPrefix(s, k) {
					ids = append(ids, t.vocabID[k])
					s = s[len(k):]
					found = true
					break
				}
			}
			if !found {
				_, size := decodeRune(s)
				if t.UnkID >= 0 {
					ids = append(ids, t.UnkID)
				}
				s = s[size:]
			}
		}
		return ids
	}
	return nil
}

func decodeRune(s string) (rune, int) {
	for _, r := range s {
		return r, len(string(r))
	}
	return 0, 1
}

func (t *Tokenizer) expand(id int) []byte {
	if t.Kind != "byte_bpe" {
		return nil
	}
	if b, ok := t.expanded[id]; ok {
		return b
	}
	if id >= t.ByteOffset && id < t.MergeBase {
		b := []byte{byte(id - t.ByteOffset)}
		t.expanded[id] = b
		return b
	}
	mi := id - t.MergeBase
	if mi >= 0 && mi < len(t.Merges) {
		p := t.Merges[mi]
		a := t.expand(p[0])
		b := t.expand(p[1])
		out := make([]byte, 0, len(a)+len(b))
		out = append(out, a...)
		out = append(out, b...)
		t.expanded[id] = out
		return out
	}
	return nil
}

// DecodeBytes maps token ids to raw output bytes (EOS/BOS/PAD/UNK emit nothing except UNK -> replacement).
func (t *Tokenizer) DecodeBytes(ids []int) []byte {
	var out []byte
	switch t.Kind {
	case "byte_bpe":
		for _, id := range ids {
			if id == t.EosID || id == t.BosID || id == t.PadID {
				continue
			}
			if id == t.UnkID {
				continue
			}
			out = append(out, t.expand(id)...)
		}
	case "byte":
		for _, id := range ids {
			if id >= t.ByteOffset && id < t.ByteOffset+256 {
				out = append(out, byte(id-t.ByteOffset))
			}
		}
	case "char":
		for _, id := range ids {
			if id == t.EosID || id == t.BosID || id == t.PadID {
				continue
			}
			if id >= 0 && id < len(t.Vocab) {
				out = append(out, []byte(t.Vocab[id])...)
			}
		}
	}
	return out
}

// Decode returns the text for ids (strings.ToValidUTF8 with U+FFFD as lossy fallback).
func (t *Tokenizer) Decode(ids []int) string {
	b := t.DecodeBytes(ids)
	if isASCIIOrValidUTF8(b) {
		return string(b)
	}
	return strings.ToValidUTF8(string(b), "\uFFFD")
}

func isASCIIOrValidUTF8(b []byte) bool {
	for i := 0; i < len(b); {
		c := b[i]
		if c < 0x80 {
			i++
			continue
		}
		// rely on strings.ToValidUTF8 for exact validity check below
		return false
	}
	return true
}
