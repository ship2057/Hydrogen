// Command h2mem is the H2 memory CLI: BM25 inverted index + AST/symbol index + routing +
// extractive summary retrieval. Pure Go stdlib, offline, no network.
//
// Build:  h2mem -build <corpus_dir> -index <path> -json [-compressed]
// Search: h2mem -index <path> -query "<text>" -topk 5 -json [-mode auto|bm25|ast|hybrid]
// Batch:  h2mem -index <path> -queries eval_queries.jsonl -out results.jsonl [-topk 10]
// Extras: -stats | -symbols "<q>" | -summarize -doc <doc_id>
package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"sort"
	"strings"

	h2mem "hydrogen_h2/mem"
)

const version = "h2mem 1.0.0 (h2tok-v1, H2M1)"

type batchOut struct {
	QID         string             `json:"qid"`
	Query       string             `json:"query"`
	TopK        int                `json:"topk"`
	Mode        string             `json:"mode"`
	Routing     *h2mem.Routing     `json:"routing,omitempty"`
	Hits        []h2mem.Hit        `json:"hits"`
	Symbols     []h2mem.SymbolHit  `json:"symbols"`
	LatencyMS   float64            `json:"latency_ms"`
	IndexBytes  int64              `json:"index_bytes"`
	IndexSHA256 string             `json:"index_sha256,omitempty"`
	Error       string             `json:"error,omitempty"`
}

func emitJSON(v any) {
	b, err := json.Marshal(v)
	if err != nil {
		fmt.Fprintf(os.Stderr, "json: %v\n", err)
		os.Exit(1)
	}
	fmt.Println(string(b))
}

func fail(msg string) {
	emitJSON(map[string]any{"ok": false, "error": msg})
	os.Exit(1)
}

func main() {
	buildPath := flag.String("build", "", "corpus dir (corpus.jsonl or docs.jsonl) or JSONL file to index")
	indexPath := flag.String("index", "", "index file/dir: output for -build, input for search")
	memIndex := flag.String("mem-index", "", "alias for -index (h2cli compatibility)")
	query := flag.String("query", "", "query text")
	topk := flag.Int("topk", h2mem.TopKDefault, "number of hits")
	mode := flag.String("mode", "auto", "routing mode: auto|bm25|ast|hybrid")
	compressed := flag.Bool("compressed", false, "build extractive-summary index instead of raw index")
	summaryTokens := flag.Int("summary-tokens", h2mem.SummaryBudget, "token budget per summary")
	jsonOut := flag.Bool("json", false, "emit one-line JSON")
	statsFlag := flag.Bool("stats", false, "print index stats JSON")
	symbolsQuery := flag.String("symbols", "", "AST/symbol search for this query")
	summarize := flag.Bool("summarize", false, "print summary for -doc")
	docID := flag.String("doc", "", "doc id for -summarize")
	queriesFile := flag.String("queries", "", "JSONL batch queries file (fields qid,query)")
	outFile := flag.String("out", "", "output path for -queries batch or -summarize")
	showVersion := flag.Bool("version", false, "print version")
	flag.Parse()

	if *showVersion {
		fmt.Println(version)
		return
	}
	idx := *indexPath
	if idx == "" {
		idx = *memIndex
	}

	// ---- build ----
	if *buildPath != "" {
		if idx == "" {
			fail("missing -index <path> for -build")
		}
		opts := h2mem.DefaultBuildOptions()
		opts.Compressed = *compressed
		opts.SummaryTokens = *summaryTokens
		st, err := h2mem.Build(*buildPath, idx, opts)
		if err != nil {
			fail(err.Error())
		}
		if *jsonOut {
			emitJSON(st)
		} else {
			fmt.Printf("built %s: docs=%d terms=%d postings=%d raw_tokens=%d stored_tokens=%d (ratio %.3f) bytes=%d sha256=%s build_ms=%.1f\n",
				st.Index, st.DocCount, st.TermCount, st.PostingCount, st.RawTokens, st.StoredTokens,
				float64(st.StoredTokens)/float64(max(1, st.RawTokens)), st.IndexBytes, st.IndexSHA256, st.BuildMS)
		}
		return
	}

	if idx == "" {
		fail("missing -index <path> (or use -build)")
	}
	ix, err := h2mem.Open(idx)
	if err != nil {
		fail(err.Error())
	}
	defer ix.Close()

	// ---- stats ----
	if *statsFlag {
		emitJSON(ix.Stats())
		return
	}
	// ---- summarize ----
	if *summarize {
		if *docID == "" {
			fail("missing -doc <doc_id> for -summarize")
		}
		sum, err := ix.Summarize(*docID)
		if err != nil {
			fail(err.Error())
		}
		res := map[string]any{"ok": true, "doc_id": *docID, "summary": sum, "summary_tokens": len(h2mem.Tokenize(sum))}
		if *outFile != "" {
			b, _ := json.MarshalIndent(res, "", " ")
			if err := os.WriteFile(*outFile, append(b, '\n'), 0o644); err != nil {
				fail(err.Error())
			}
		} else {
			emitJSON(res)
		}
		return
	}
	// ---- symbol search ----
	if *symbolsQuery != "" {
		syms := ix.SymbolSearch(*symbolsQuery)
		emitJSON(map[string]any{"ok": true, "query": *symbolsQuery, "symbols": syms, "index_bytes": ix.FileBytes, "index_sha256": ix.SHA256})
		return
	}
	// ---- batch eval ----
	if *queriesFile != "" {
		f, err := os.Open(*queriesFile)
		if err != nil {
			fail(err.Error())
		}
		defer f.Close()
		sc := bufio.NewScanner(f)
		sc.Buffer(make([]byte, 0, 1024*1024), 64*1024*1024)
		var outs []string
		var lat []float64
		var outW *bufio.Writer
		var outF *os.File
		if *outFile != "" {
			outF, err = os.Create(*outFile)
			if err != nil {
				fail(err.Error())
			}
			defer outF.Close()
			outW = bufio.NewWriter(outF)
		}
		modeCount := map[string]int{}
		refusedTargets := 0
		for sc.Scan() {
			line := strings.TrimSpace(sc.Text())
			if line == "" {
				continue
			}
			var q struct {
				QID   string `json:"qid"`
				Query string `json:"query"`
			}
			var anyMap map[string]any
			if err := json.Unmarshal([]byte(line), &anyMap); err == nil {
				_ = anyMap
			}
			if err := json.Unmarshal([]byte(line), &q); err != nil {
				if outW != nil {
					fmt.Fprintln(outW, `{"qid":"","error":"bad query json","ok":false}`)
				}
				continue
			}
			res, err := ix.Search(q.Query, h2mem.SearchOptions{TopK: *topk, Mode: *mode})
			bo := batchOut{QID: q.QID, Query: q.Query, TopK: *topk, Mode: *mode, Hits: []h2mem.Hit{}, Symbols: []h2mem.SymbolHit{}}
			if err != nil {
				bo.Error = err.Error()
				refusedTargets++
			} else {
				bo.Mode = res.Mode
				bo.Routing = res.Routing
				bo.Hits = res.Hits
				bo.Symbols = res.Symbols
				bo.LatencyMS = res.LatencyMS
				bo.IndexBytes = res.IndexBytes
				bo.IndexSHA256 = res.IndexSHA256
				lat = append(lat, res.LatencyMS)
				modeCount[res.Mode]++
			}
			b, _ := json.Marshal(bo)
			if outW != nil {
				outW.Write(b)
				outW.WriteByte('\n')
			} else {
				outs = append(outs, string(b))
			}
		}
		if outW != nil {
			outW.Flush()
		} else {
			for _, o := range outs {
				fmt.Println(o)
			}
		}
		sort.Float64s(lat)
		summary := map[string]any{"ok": true, "queries": len(lat), "mode_counts": modeCount,
			"index_bytes": ix.FileBytes, "index_sha256": ix.SHA256, "topk": *topk}
		if len(lat) > 0 {
			summary["latency_ms"] = map[string]any{"p50": round4(percentile(lat, 50)), "p95": round4(percentile(lat, 95)),
				"mean": round4(mean(lat)), "max": round4(lat[len(lat)-1]), "min": round4(lat[0])}
		}
		if *outFile != "" {
			emitJSON(summary)
		}
		return
	}
	// ---- single query ----
	if *query == "" {
		fail("missing -query (or -build/-stats/-queries/-summarize/-symbols) ")
	}
	res, err := ix.Search(*query, h2mem.SearchOptions{TopK: *topk, Mode: *mode})
	if err != nil {
		fail(err.Error())
	}
	if *jsonOut {
		emitJSON(res)
		return
	}
	fmt.Printf("ok: mode=%s routing=%s hits=%d latency_ms=%.4f index_bytes=%d\n", res.Mode, res.Routing.Mode, len(res.Hits), res.LatencyMS, res.IndexBytes)
	for i, h := range res.Hits {
		fmt.Printf("%2d. %s score=%.6f symbol=%q path=%s\n    %s\n", i+1, h.DocID, h.Score, h.Symbol, h.Path, h.Snippet)
	}
}

func percentile(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	if len(sorted) == 1 {
		return sorted[0]
	}
	pos := (p / 100.0) * float64(len(sorted)-1)
	lo := int(pos)
	hi := lo + 1
	if hi >= len(sorted) {
		hi = len(sorted) - 1
	}
	frac := pos - float64(lo)
	return sorted[lo]*(1-frac) + sorted[hi]*frac
}

func mean(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	s := 0.0
	for _, x := range xs {
		s += x
	}
	return s / float64(len(xs))
}

func round4(x float64) float64 { return float64(int64(x*1e4+0.5)) / 1e4 }

func max(a, b int) int {
	if a > b {
		return a
	}
	return b
}

var _ = flag.Parse
