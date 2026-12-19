package mem

import (
	"encoding/json"
	"fmt"
	"sync"

	h2mem "hydrogen_h2/mem"
)

// In-process integration with memory-agent's hydrogen_h2/mem package (pure Go stdlib).
// h2mem.Open/Search are used for .h2mi indexes; the local BM25/AST implementation in mem.go
// remains for raw JSONL corpora and .h2local indexes (and as an independent cross-check).

var (
	h2mu    sync.Mutex
	h2cache = map[string]*h2mem.Index{}
)

// OpenH2MEM opens (and caches) an h2mem index.
func OpenH2MEM(path string) (*h2mem.Index, error) {
	h2mu.Lock()
	defer h2mu.Unlock()
	if ix, ok := h2cache[path]; ok {
		return ix, nil
	}
	ix, err := h2mem.Open(path)
	if err != nil {
		return nil, err
	}
	h2cache[path] = ix
	return ix, nil
}

// H2MEMStats returns index stats via h2mem.
func H2MEMStats(path string) (h2mem.IndexStats, error) {
	var st h2mem.IndexStats
	ix, err := OpenH2MEM(path)
	if err != nil {
		return st, err
	}
	return ix.Stats(), nil
}

// SearchH2MEMIndex runs h2mem search in-process and converts to the runtime Result struct.
func SearchH2MEMIndex(path, query string, topk int, mode string, summarize bool) (*Result, error) {
	ix, err := OpenH2MEM(path)
	if err != nil {
		return nil, err
	}
	if topk <= 0 {
		topk = 5
	}
	r, err := ix.Search(query, h2mem.SearchOptions{TopK: topk, Mode: mode, Summarize: summarize})
	if err != nil {
		return nil, err
	}
	out := &Result{OK: r.OK, Query: r.Query, TopK: r.TopK, Mode: r.Mode, LatencyMS: r.LatencyMS,
		IndexBytes: r.IndexBytes, IndexSHA256: r.IndexSHA256, Error: r.Error, Engine: "h2mem_inprocess"}
	if r.Routing != nil {
		out.Routing = &Routing{Mode: r.Routing.Mode, Signals: r.Routing.Signals}
	}
	out.Hits = make([]Hit, 0, len(r.Hits))
	for _, h := range r.Hits {
		out.Hits = append(out.Hits, Hit{DocID: h.DocID, Path: h.Path, Lang: h.Lang, Kind: h.Kind, Symbol: h.Symbol, Symbols: h.Symbols, Snippet: h.Snippet, Score: h.Score})
	}
	out.Symbols = make([]SymbolHit, 0, len(r.Symbols))
	for _, s := range r.Symbols {
		out.Symbols = append(out.Symbols, SymbolHit{Name: s.Name, Kind: s.Kind, DocID: s.DocID, Path: s.Path, Line: s.Line, Score: s.Score})
	}
	return out, nil
}

// BuildH2MEM builds an h2mem .h2mi index from a corpus directory.
func BuildH2MEM(corpusDir, outPath string, compressed bool) (map[string]any, error) {
	opt := h2mem.DefaultBuildOptions()
	opt.Compressed = compressed
	st, err := h2mem.Build(corpusDir, outPath, opt)
	if err != nil {
		return nil, err
	}
	// BuildStats has JSON tags; re-marshal through a map for uniform output.
	b, err := json.Marshal(st)
	if err != nil {
		return nil, err
	}
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		return nil, fmt.Errorf("stats decode: %w", err)
	}
	return m, nil
}
