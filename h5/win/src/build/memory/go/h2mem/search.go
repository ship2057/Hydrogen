package h2mem

import (
	"fmt"
	"math"
	"sort"
	"strings"
	"time"
	"unicode"
)

// SearchOptions controls a query. Mode: auto|bm25|ast|hybrid (default auto).
type SearchOptions struct {
	TopK      int
	Mode      string
	Summarize bool
}

// Routing is the query routing decision produced by RouteQuery.
type Routing struct {
	Mode    string   `json:"mode"`
	Signals []string `json:"signals"`
}

// Hit is one ranking hit. JSON fields match the lead/CLI contract (plus extras).
type Hit struct {
	DocID   string   `json:"doc_id"`
	Path    string   `json:"path"`
	Lang    string   `json:"lang,omitempty"`
	Kind    string   `json:"kind,omitempty"`
	Score   float64  `json:"score"`
	Symbol  string   `json:"symbol"`
	Symbols []string `json:"symbols"`
	Snippet string   `json:"snippet"`
	Source  string   `json:"source,omitempty"`
}

// SymbolHit is one symbol-index match.
type SymbolHit struct {
	Name  string  `json:"name"`
	Kind  string  `json:"kind"`
	DocID string  `json:"doc_id"`
	Path  string  `json:"path"`
	Line  int     `json:"line"`
	Score float64 `json:"score"`
}

// Result is the JSON result of Search (query text in, ranked docs/symbols out).
type Result struct {
	OK          bool        `json:"ok"`
	Query       string      `json:"query"`
	TopK        int         `json:"topk"`
	Mode        string      `json:"mode"`
	Routing     *Routing    `json:"routing,omitempty"`
	Hits        []Hit       `json:"hits"`
	Symbols     []SymbolHit `json:"symbols"`
	LatencyMS   float64     `json:"latency_ms"`
	IndexBytes  int64       `json:"index_bytes"`
	IndexSHA256 string      `json:"index_sha256,omitempty"`
	Error       string      `json:"error,omitempty"`
}

type docScore struct {
	doc   int
	score float64
}

type astResult struct {
	symbols   []SymbolHit
	docScores map[int]float64
	docSym    map[int]symEntry
}

func (ix *Index) snippetFor(text, query string, maxChars int) string {
	qset := map[string]bool{}
	for _, t := range Tokenize(query) {
		qset[t] = true
	}
	lines := []string{}
	for _, ln := range strings.Split(text, "\n") {
		ln = strings.TrimSpace(ln)
		if ln != "" {
			lines = append(lines, ln)
		}
	}
	best := ""
	bestCnt := 0
	if len(lines) > 300 {
		lines = lines[:300]
	}
	qlist := make([]string, 0, len(qset))
	for t := range qset {
		if len(t) >= 2 {
			qlist = append(qlist, t)
		}
	}
	sort.Slice(qlist, func(i, j int) bool {
		if len(qlist[i]) != len(qlist[j]) {
			return len(qlist[i]) > len(qlist[j])
		}
		return qlist[i] < qlist[j]
	})
	if len(qlist) > 12 {
		qlist = qlist[:12]
	}
	for _, ln := range lines {
		low := strings.ToLower(ln)
		cnt := 0
		for _, t := range qlist {
			if strings.Contains(low, t) {
				cnt++
			}
		}
		if cnt > bestCnt {
			bestCnt = cnt
			best = ln
		}
		if bestCnt >= 4 {
			break
		}
	}
	if best == "" {
		if len(lines) > 0 {
			best = lines[0]
		} else {
			best = text
		}
	}
	best = strings.Join(strings.Fields(best), " ")
	rs := []rune(best)
	if len(rs) > maxChars {
		rs = rs[:maxChars-1]
		best = strings.TrimRight(string(rs), " ") + "…"
	}
	return best
}

func (ix *Index) bm25Search(query string, limit int) []docScore {
	qset := map[string]bool{}
	for _, t := range Tokenize(query) {
		qset[t] = true
	}
	if len(qset) == 0 {
		return nil
	}
	qToks := make([]string, 0, len(qset))
	for t := range qset {
		qToks = append(qToks, t)
	}
	sort.Strings(qToks)
	n := len(ix.Docs)
	avgdl := ix.AvgDL
	if avgdl <= 0 {
		avgdl = 1.0
	}
	scores := map[int]float64{}
	for _, t := range qToks {
		plist := ix.Postings[t]
		if len(plist) == 0 {
			continue
		}
		idf := bm25IDF(n, len(plist))
		for _, p := range plist {
			tf := ix.BodyW*float64(p.body) + ix.PathW*float64(p.path) + ix.SymW*float64(p.sym)
			if tf <= 0 {
				continue
			}
			scores[p.doc] += bm25TermScore(tf, ix.DocDL[p.doc], avgdl, idf, ix.K1, ix.B)
		}
	}
	out := make([]docScore, 0, len(scores))
	for di, sc := range scores {
		if sc > 0 {
			out = append(out, docScore{di, sc})
		}
	}
	sort.SliceStable(out, func(i, j int) bool {
		if out[i].score != out[j].score {
			return out[i].score > out[j].score
		}
		return ix.Docs[out[i].doc].DocID < ix.Docs[out[j].doc].DocID
	})
	if len(out) > limit {
		out = out[:limit]
	}
	return out
}

func (ix *Index) astSearch(query string, limit int) astResult {
	qRaw := rawIdentifiers(query)
	qRawSet := map[string]bool{}
	for _, r := range qRaw {
		qRawSet[r] = true
	}
	qKeys := map[string]bool{}
	for _, r := range qRaw {
		if r != "" {
			qKeys[SymbolKey(r)] = true
		}
	}
	qToks := map[string]bool{}
	for _, t := range Tokenize(query) {
		qToks[t] = true
	}
	var identLike []string
	identKeys := map[string]bool{}
	for _, r := range qRaw {
		if identifierLike(r) {
			identLike = append(identLike, r)
			identKeys[SymbolKey(r)] = true
		}
	}
	type scoredEnt struct {
		score float64
		ent   symEntry
	}
	var scored []scoredEnt
	seen := map[string]bool{}
	candSet := map[int]bool{}
	for k := range qKeys {
		for _, idx := range ix.SymFull[k] {
			candSet[idx] = true
		}
	}
	// Candidate generation: exact symbol keys + subword postings with df <= 128 (common
	// subwords such as package qualifiers would otherwise dominate query time and add noise).
	for t := range qToks {
		lst := ix.SymSub[t]
		if len(lst) <= 128 {
			for _, idx := range lst {
				candSet[idx] = true
			}
		}
	}
	cands := make([]int, 0, len(candSet))
	for idx := range candSet {
		cands = append(cands, idx)
	}
	sort.Ints(cands)
	for _, ci := range cands {
		ent := ix.SymEntries[ci]
		if ent.kind == "package" || ent.kind == "import" {
			continue
		}
		score := 0.0
		if qRawSet[ent.name] {
			score = 1.0
		} else if qKeys[ent.key] {
			score = 0.90
		} else if len(ent.subwords) >= 2 && subsetOf(ent.subwords, qToks) {
			score = 0.8
		} else if len(ent.subwords) == 1 && qToks[ent.subwords[0]] && identKeys[ent.subwords[0]] {
			score = 0.6
		} else {
			matched := 0
			for _, s := range ent.subwords {
				if qToks[s] {
					matched++
				}
			}
			if matched > 0 && len(identLike) > 0 {
				frac := float64(matched) / float64(len(ent.subwords))
				score = 0.25 + 0.35*frac
			} else if matched > 0 && len(qToks) <= 8 {
				frac := float64(matched) / float64(len(ent.subwords))
				score = 0.20 * frac
			}
		}
		if score > 0 {
			k := fmt.Sprintf("%d|%s|%s|%d", ent.doc, ent.name, ent.kind, ent.line)
			if !seen[k] {
				seen[k] = true
				scored = append(scored, scoredEnt{score, ent})
			}
		}
	}
	sort.SliceStable(scored, func(i, j int) bool {
		if scored[i].score != scored[j].score {
			return scored[i].score > scored[j].score
		}
		di := ix.Docs[scored[i].ent.doc].DocID
		dj := ix.Docs[scored[j].ent.doc].DocID
		if di != dj {
			return di < dj
		}
		if scored[i].ent.line != scored[j].ent.line {
			return scored[i].ent.line < scored[j].ent.line
		}
		return scored[i].ent.name < scored[j].ent.name
	})
	out := astResult{symbols: []SymbolHit{}, docScores: map[int]float64{}, docSym: map[int]symEntry{}}
	for _, se := range scored {
		di := se.ent.doc
		d := ix.Docs[di]
		out.symbols = append(out.symbols, SymbolHit{Name: se.ent.name, Kind: se.ent.kind, DocID: d.DocID,
			Path: d.Path, Line: se.ent.line, Score: round6(se.score)})
		if cur, ok := out.docScores[di]; !ok || se.score > cur {
			out.docScores[di] = se.score
			out.docSym[di] = se.ent
		}
	}
	if len(out.symbols) > limit {
		out.symbols = out.symbols[:limit]
	}
	return out
}

func subsetOf(subs []string, set map[string]bool) bool {
	for _, s := range subs {
		if !set[s] {
			return false
		}
	}
	return true
}

func roundMS(x float64) float64 { return math.Round(x*1e4) / 1e4 }

// Search runs BM25/AST/hybrid retrieval for query text only (no document ids or scoring metadata).
func (ix *Index) Search(query string, opts SearchOptions) (*Result, error) {
	t0 := time.Now()
	topk := opts.TopK
	if topk <= 0 {
		topk = TopKDefault
	}
	mode := opts.Mode
	if mode == "" {
		mode = "auto"
	}
	rt := RouteQuery(query)
	useMode := rt.Mode
	if mode != "auto" {
		useMode = mode
	}
	needBM := useMode == "bm25" || useMode == "hybrid"
	needAST := useMode == "ast" || useMode == "hybrid"
	var bm []docScore
	var ast astResult
	if needBM {
		bm = ix.bm25Search(query, maxInt(topk*4, 20))
	}
	if needAST {
		ast = ix.astSearch(query, maxInt(topk, 20))
	}
	if useMode == "ast" && len(ast.docScores) == 0 && !needBM {
		bm = ix.bm25Search(query, maxInt(topk*4, 20))
	}
	hits := []Hit{}
	chosen := map[int]bool{}
	if useMode == "ast" && len(ast.docScores) > 0 {
		ids := make([]int, 0, len(ast.docScores))
		for di := range ast.docScores {
			ids = append(ids, di)
		}
		sort.SliceStable(ids, func(i, j int) bool {
			if ast.docScores[ids[i]] != ast.docScores[ids[j]] {
				return ast.docScores[ids[i]] > ast.docScores[ids[j]]
			}
			return ix.Docs[ids[i]].DocID < ix.Docs[ids[j]].DocID
		})
		for _, di := range ids {
			if len(hits) >= topk {
				break
			}
			ent := ast.docSym[di]
			d := ix.Docs[di]
			symName := ent.name
			hits = append(hits, Hit{DocID: d.DocID, Path: d.Path, Lang: d.Lang, Kind: d.Kind,
				Score: round6(ast.docScores[di]), Symbol: symName, Symbols: []string{symName},
				Snippet: ix.snippetFor(ix.Texts[di], firstNonEmpty(symName, query), 180), Source: "ast"})
			chosen[di] = true
		}
		for _, b := range bm {
			if len(hits) >= topk {
				break
			}
			if chosen[b.doc] {
				continue
			}
			d := ix.Docs[b.doc]
			hits = append(hits, Hit{DocID: d.DocID, Path: d.Path, Lang: d.Lang, Kind: d.Kind,
				Score: round6(b.score), Symbol: "", Symbols: []string{},
				Snippet: ix.snippetFor(ix.Texts[b.doc], query, 180), Source: "bm25"})
			chosen[b.doc] = true
		}
	} else if (useMode == "hybrid" || useMode == "ast") && len(ast.docScores) > 0 {
		qToks := map[string]bool{}
		for _, t := range Tokenize(query) {
			qToks[t] = true
		}
		combined := map[int]float64{}
		for _, b := range bm {
			combined[b.doc] += b.score
		}
		for di, sc := range ast.docScores {
			boost := 6.0 * sc
			pathToks := map[string]bool{}
			for _, t := range Tokenize(ix.Docs[di].Path) {
				pathToks[t] = true
			}
			for t := range qToks {
				if pathToks[t] {
					boost += 1.0
					break
				}
			}
			combined[di] += boost
		}
		ids := make([]int, 0, len(combined))
		for di := range combined {
			ids = append(ids, di)
		}
		sort.SliceStable(ids, func(i, j int) bool {
			if combined[ids[i]] != combined[ids[j]] {
				return combined[ids[i]] > combined[ids[j]]
			}
			return ix.Docs[ids[i]].DocID < ix.Docs[ids[j]].DocID
		})
		if len(ids) > topk {
			ids = ids[:topk]
		}
		for _, di := range ids {
			d := ix.Docs[di]
			symName := ""
			if ent, ok := ast.docSym[di]; ok {
				symName = ent.name
			}
			syms := []string{}
			if symName != "" {
				syms = []string{symName}
			}
			hits = append(hits, Hit{DocID: d.DocID, Path: d.Path, Lang: d.Lang, Kind: d.Kind,
				Score: round6(combined[di]), Symbol: symName, Symbols: syms,
				Snippet: ix.snippetFor(ix.Texts[di], query, 180), Source: "hybrid"})
		}
	} else {
		for _, b := range bm {
			if len(hits) >= topk {
				break
			}
			d := ix.Docs[b.doc]
			hits = append(hits, Hit{DocID: d.DocID, Path: d.Path, Lang: d.Lang, Kind: d.Kind,
				Score: round6(b.score), Symbol: "", Symbols: []string{},
				Snippet: ix.snippetFor(ix.Texts[b.doc], query, 180), Source: "bm25"})
		}
	}
	lat := (time.Since(t0)).Seconds() * 1000.0
	symbols := []SymbolHit{}
	if needAST {
		symbols = ast.symbols
	}
	if len(symbols) > maxInt(topk, 5) {
		symbols = symbols[:maxInt(topk, 5)]
	}
	return &Result{OK: true, Query: query, TopK: topk, Mode: useMode,
		Routing: &Routing{Mode: rt.Mode, Signals: nonNilStrings(rt.Signals)},
		Hits: hits, Symbols: symbols, LatencyMS: roundMS(lat),
		IndexBytes: ix.FileBytes, IndexSHA256: ix.SHA256}, nil
}

// Summarize returns the stored summary for a doc (compressed index) or computes one from the raw doc.
func (ix *Index) Summarize(docID string) (string, error) {
	for i, d := range ix.Docs {
		if d.DocID == docID {
			if ix.Manifest.Compressed {
				return ix.Texts[i], nil
			}
			idf := ix.bodyIDF()
			return SummarizeDoc(ix.Texts[i], d.Lang, d.Kind, d.Symbols, idf, SummaryBudget), nil
		}
	}
	return "", fmt.Errorf("doc not found: %s", docID)
}

func (ix *Index) bodyIDF() map[string]float64 {
	n := len(ix.Docs)
	idf := make(map[string]float64, len(ix.Postings))
	for t, pl := range ix.Postings {
		df := 0
		for _, p := range pl {
			if p.body > 0 {
				df++
			}
		}
		if df > 0 {
			idf[t] = bm25IDF(n, df)
		}
	}
	return idf
}

// SymbolSearch returns symbol-index matches for a query (AST only).
func (ix *Index) SymbolSearch(query string) []SymbolHit {
	return ix.astSearch(query, 20).symbols
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func firstNonEmpty(a, b string) string {
	if a != "" {
		return a
	}
	return b
}

func nonNilStrings(s []string) []string {
	if s == nil {
		return []string{}
	}
	return s
}

var _ = unicode.IsSpace
