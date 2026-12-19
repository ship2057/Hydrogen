// Package mem provides H2 runtime retrieval: local BM25 + symbol/AST-aware search over a
// JSONL corpus or a compact local index (.h2local), plus an adapter that can delegate to
// memory-agent's h2mem engine (in-process package hydrogen_h2/mem when built with
// the h2mem tag, or the h2mem CLI binary) for .h2mi indexes.
package mem

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"time"
	"unicode"
)

type Doc struct {
	DocID   string   `json:"doc_id"`
	Path    string   `json:"path,omitempty"`
	Lang    string   `json:"lang,omitempty"`
	Kind    string   `json:"kind,omitempty"`
	Symbol  string   `json:"symbol,omitempty"`
	Symbols []string `json:"symbols,omitempty"`
	Text    string   `json:"text"`
	Snippet string   `json:"snippet,omitempty"`
	Line    int      `json:"line,omitempty"`
}

type Hit struct {
	DocID   string   `json:"doc_id"`
	Path    string   `json:"path"`
	Lang    string   `json:"lang"`
	Kind    string   `json:"kind"`
	Symbol  string   `json:"symbol"`
	Snippet string   `json:"snippet"`
	Score   float64  `json:"score"`
	Symbols []string `json:"symbols,omitempty"`
}

type SymbolHit struct {
	Name  string  `json:"name"`
	Kind  string  `json:"kind"`
	DocID string  `json:"doc_id"`
	Path  string  `json:"path"`
	Line  int     `json:"line"`
	Score float64 `json:"score"`
}

type Routing struct {
	Mode    string   `json:"mode"`
	Signals []string `json:"signals"`
}

type Result struct {
	OK          bool        `json:"ok"`
	Query       string      `json:"query"`
	TopK        int         `json:"topk"`
	Mode        string      `json:"mode"`
	Routing     *Routing    `json:"routing,omitempty"`
	Hits        []Hit       `json:"hits"`
	Symbols     []SymbolHit `json:"symbols,omitempty"`
	LatencyMS   float64     `json:"latency_ms"`
	IndexBytes  int64       `json:"index_bytes"`
	IndexSHA256 string      `json:"index_sha256"`
	Engine      string      `json:"engine,omitempty"`
	Error       string      `json:"error,omitempty"`
}

type BuildOptions struct {
	K1, B        float64
	PathWeight   float64
	SymbolWeight float64
}

type Index struct {
	Format     string         `json:"format"`
	Docs       []Doc          `json:"docs"`
	DF         map[string]int `json:"df"`
	AvgDL      float64        `json:"avgdl"`
	N          int            `json:"n"`
	K1         float64        `json:"k1"`
	B          float64        `json:"b"`
	PathW      float64        `json:"path_w"`
	SymbolW    float64        `json:"symbol_w"`
	IndexBytes int64          `json:"-"`
	IndexSHA   string         `json:"-"`
	// runtime-only
	tf     []map[string]int
	dl     []int
	byPath string
	src    string
}

func NewIndex() *Index {
	return &Index{Format: "h2local_v1", DF: map[string]int{}, K1: 1.2, B: 0.75, PathW: 0.5, SymbolW: 1.0}
}

// tokenize: lowercase; ASCII alnum/_ runs; CJK chars (unigrams + adjacent bigrams).
func Tokenize(s string) []string {
	s = strings.ToLower(s)
	var out []string
	var cjk []rune
	flushCJK := func() {
		for i, r := range cjk {
			out = append(out, string(r))
			if i+1 < len(cjk) {
				out = append(out, string([]rune{r, cjk[i+1]}))
			}
		}
		cjk = cjk[:0]
	}
	var word []rune
	flushWord := func() {
		if len(word) > 0 {
			out = append(out, string(word))
			word = word[:0]
		}
	}
	for _, r := range s {
		switch {
		case r >= 0x4e00 && r <= 0x9fff:
			flushWord()
			cjk = append(cjk, r)
		case (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') || r == '_':
			flushCJK()
			word = append(word, r)
		default:
			flushWord()
			flushCJK()
		}
	}
	flushWord()
	flushCJK()
	return out
}

func (ix *Index) addDoc(d Doc) {
	if d.Text == "" {
		d.Text = d.Snippet
	}
	if d.Snippet == "" {
		d.Snippet = snippet(d.Text, 160)
	}
	if d.Symbol == "" && len(d.Symbols) > 0 {
		d.Symbol = d.Symbols[0]
	}
	ix.Docs = append(ix.Docs, d)
}

func snippet(s string, n int) string {
	s = strings.Join(strings.Fields(s), " ")
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[:n]) + "…"
}

func (ix *Index) finalize() {
	ix.N = len(ix.Docs)
	ix.tf = make([]map[string]int, ix.N)
	ix.dl = make([]int, ix.N)
	ix.DF = map[string]int{}
	total := 0
	for i, d := range ix.Docs {
		fields := []string{d.Text, d.Symbol, d.Path}
		if len(d.Symbols) > 0 {
			fields = append(fields, strings.Join(d.Symbols, " "))
		}
		toks := Tokenize(strings.Join(fields, " "))
		m := map[string]int{}
		for _, t := range toks {
			m[t]++
		}
		ix.tf[i] = m
		ix.dl[i] = len(toks)
		total += len(toks)
		for t := range m {
			ix.DF[t]++
		}
	}
	if ix.N > 0 {
		ix.AvgDL = float64(total) / float64(ix.N)
	}
	if ix.K1 <= 0 {
		ix.K1 = 1.2
	}
	if ix.B <= 0 {
		ix.B = 0.75
	}
}

// BuildFromCorpusDir reads <dir>/corpus.jsonl (or <path> if it is a .jsonl file).
func BuildFromCorpusDir(path string, opt BuildOptions) (*Index, error) {
	file := path
	if st, err := os.Stat(path); err == nil && st.IsDir() {
		for _, cand := range []string{"corpus.jsonl", "docs.jsonl", "corpus.json"} {
			p := filepath.Join(path, cand)
			if _, err := os.Stat(p); err == nil {
				file = p
				break
			}
		}
	}
	f, err := os.Open(file)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	ix := NewIndex()
	if opt.K1 > 0 {
		ix.K1 = opt.K1
	}
	if opt.B > 0 {
		ix.B = opt.B
	}
	if opt.PathWeight > 0 {
		ix.PathW = opt.PathWeight
	}
	if opt.SymbolWeight > 0 {
		ix.SymbolW = opt.SymbolWeight
	}
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1024*1024), 16*1024*1024)
	lineNo := 0
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		lineNo++
		var raw map[string]any
		if err := json.Unmarshal([]byte(line), &raw); err != nil {
			return nil, fmt.Errorf("corpus line %d: %w", lineNo, err)
		}
		d := docFromMap(raw, lineNo)
		ix.addDoc(d)
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	if ix.N == 0 {
		return nil, errors.New("empty corpus")
	}
	ix.finalize()
	ix.src = file
	return ix, nil
}

func docFromMap(raw map[string]any, lineNo int) Doc {
	ds := func(keys ...string) string {
		for _, k := range keys {
			if v, ok := raw[k]; ok {
				switch t := v.(type) {
				case string:
					if t != "" {
						return t
					}
				case float64:
					return fmt.Sprintf("%v", t)
				}
			}
		}
		return ""
	}
	d := Doc{
		DocID:   ds("doc_id", "id", "docid"),
		Path:    ds("path", "file", "filename"),
		Lang:    ds("lang", "language"),
		Kind:    ds("kind", "type"),
		Symbol:  ds("symbol", "name"),
		Text:    ds("text", "content", "code", "body", "snippet"),
		Snippet: ds("snippet", "summary"),
	}
	if v, ok := raw["symbols"]; ok {
		switch t := v.(type) {
		case []any:
			for _, x := range t {
				if s, ok := x.(string); ok {
					d.Symbols = append(d.Symbols, s)
				}
			}
		}
	}
	if d.DocID == "" {
		if d.Path != "" {
			d.DocID = d.Path
		} else {
			d.DocID = fmt.Sprintf("doc_%d", lineNo)
		}
	}
	return d
}

// Save writes a compact local index file.
func (ix *Index) Save(path string) error {
	b, err := json.Marshal(ix)
	if err != nil {
		return err
	}
	return os.WriteFile(path, b, 0644)
}

// Open loads an index: .h2local JSON, corpus .jsonl / dir, or delegates .h2mi to h2mem.
func Open(path string, opt BuildOptions) (*Index, error) {
	st, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if st.IsDir() {
		if _, err := os.Stat(filepath.Join(path, "index.h2mi")); err == nil {
			return nil, errNeedH2MEM
		}
		return BuildFromCorpusDir(path, opt)
	}
	ext := strings.ToLower(filepath.Ext(path))
	if ext == ".h2mi" {
		return nil, errNeedH2MEM
	}
	if ext == ".jsonl" {
		return BuildFromCorpusDir(path, opt)
	}
	if ext == ".json" {
		b, err := os.ReadFile(path)
		if err != nil {
			return nil, err
		}
		ix := NewIndex()
		if err := json.Unmarshal(b, ix); err != nil {
			return nil, err
		}
		if ix.Format != "h2local_v1" {
			return nil, fmt.Errorf("unsupported index format %q", ix.Format)
		}
		ix.finalize()
		ix.IndexBytes = int64(len(b))
		h := sha256.Sum256(b)
		ix.IndexSHA = hex.EncodeToString(h[:])
		return ix, nil
	}
	return BuildFromCorpusDir(path, opt)
}

var errNeedH2MEM = errors.New("h2mi index requires h2mem engine delegation")

// IsH2MEMIndex reports whether path should be delegated to memory-agent's h2mem engine.
func IsH2MEMIndex(path string) bool {
	st, err := os.Stat(path)
	if err != nil {
		return strings.HasSuffix(strings.ToLower(path), ".h2mi")
	}
	if st.IsDir() {
		_, err := os.Stat(filepath.Join(path, "index.h2mi"))
		return err == nil
	}
	return strings.HasSuffix(strings.ToLower(path), ".h2mi")
}

func codeSignals(q string) []string {
	var sig []string
	ql := strings.ToLower(q)
	for _, kw := range []string{"func ", "def ", "class ", "package ", "import ", "struct ", "interface ", "type ", "return ", "func(", "def("} {
		if strings.Contains(ql, kw) {
			sig = append(sig, "keyword:"+strings.TrimSpace(kw))
		}
	}
	if strings.ContainsAny(q, "(){}[];=") {
		sig = append(sig, "code_punct")
	}
	if strings.Contains(q, "::") || strings.Contains(q, "->") {
		sig = append(sig, "qualified_symbol")
	}
	for _, f := range strings.Fields(q) {
		f = strings.Trim(f, ".,:;()[]{}\"'")
		if len(f) == 0 {
			continue
		}
		hasUnderscore := strings.Contains(f, "_")
		hasCamel := false
		for i, r := range f {
			if i > 0 && unicode.IsUpper(r) {
				hasCamel = true
			}
		}
		if hasUnderscore || hasCamel {
			sig = append(sig, "identifier:"+f)
		}
	}
	return sig
}

// Search runs BM25 (optionally symbol/AST-boosted) search.
func (ix *Index) Search(query string, topk int, mode string) *Result {
	return ix.SearchOpts(query, SearchOptions{TopK: topk, Mode: mode})
}

type SearchOptions struct {
	TopK      int
	Mode      string // auto | bm25 | ast | hybrid
	Summarize bool
}

func (ix *Index) SearchOpts(query string, opt SearchOptions) *Result {
	t0 := time.Now()
	if opt.TopK <= 0 {
		opt.TopK = 5
	}
	mode := strings.ToLower(opt.Mode)
	if mode == "" {
		mode = "auto"
	}
	res := &Result{OK: true, Query: query, TopK: opt.TopK, Mode: opt.Mode, Hits: []Hit{}, Engine: "h2local_bm25_ast"}
	if res.Mode == "" {
		res.Mode = "auto"
	}
	if ix.IndexBytes == 0 {
		if st, err := os.Stat(ix.src); err == nil {
			ix.IndexBytes = st.Size()
		}
	}
	res.IndexBytes = ix.IndexBytes
	res.IndexSHA256 = ix.IndexSHA
	sigs := codeSignals(query)
	eff := mode
	switch mode {
	case "auto":
		if len(sigs) > 0 {
			eff = "hybrid"
		} else {
			eff = "bm25"
		}
	case "ast":
		eff = "hybrid"
	}
	res.Routing = &Routing{Mode: eff, Signals: sigs}
	qtoks := Tokenize(query)
	if len(qtoks) == 0 {
		res.LatencyMS = float64(time.Since(t0).Microseconds()) / 1000.0
		return res
	}
	// query term frequencies
	qtf := map[string]int{}
	for _, t := range qtoks {
		qtf[t]++
	}
	scores := make([]float64, ix.N)
	for i := range ix.Docs {
		var s float64
		dl := float64(ix.dl[i])
		for t, qn := range qtf {
			tf := ix.tf[i][t]
			if tf == 0 {
				continue
			}
			df := ix.DF[t]
			idf := math.Log(1 + (float64(ix.N)-float64(df)+0.5)/(float64(df)+0.5))
			bm := idf * (float64(tf) * (ix.K1 + 1)) / (float64(tf) + ix.K1*(1-ix.B+ix.B*dl/ix.AvgDL))
			s += bm * (1 + 0.2*math.Log1p(float64(qn)))
		}
		if s == 0 {
			continue
		}
		// path/symbol boosts
		if ix.PathW > 0 && ix.Docs[i].Path != "" {
			for t := range qtf {
				if strings.Contains(strings.ToLower(ix.Docs[i].Path), t) {
					s += ix.PathW * 0.5
				}
			}
		}
		if eff != "bm25" && ix.SymbolW > 0 {
			sym := strings.ToLower(ix.Docs[i].Symbol + " " + strings.Join(ix.Docs[i].Symbols, " "))
			for t := range qtf {
				if strings.Contains(sym, t) {
					s += ix.SymbolW * 0.8
				}
			}
		}
		scores[i] = s
	}
	// symbol hits (AST-like): match query terms / identifier against symbol names & paths
	if eff != "bm25" {
		seen := map[string]bool{}
		for i, d := range ix.Docs {
			names := append([]string{}, d.Symbols...)
			if d.Symbol != "" {
				names = append(names, d.Symbol)
			}
			for _, nm := range names {
				if nm == "" {
					continue
				}
				nl := strings.ToLower(nm)
				matched := false
				best := 0.0
				for t := range qtf {
					if len(t) >= 2 && strings.Contains(nl, t) {
						matched = true
						best = math.Max(best, 1.0)
					}
				}
				if matched {
					key := nm + "|" + d.DocID
					if seen[key] {
						continue
					}
					seen[key] = true
					res.Symbols = append(res.Symbols, SymbolHit{Name: nm, Kind: firstNonEmpty(d.Kind, "symbol"), DocID: d.DocID, Path: d.Path, Line: d.Line, Score: best})
					scores[i] += ix.SymbolW
				}
			}
		}
		sort.Slice(res.Symbols, func(a, b int) bool {
			if res.Symbols[a].Score != res.Symbols[b].Score {
				return res.Symbols[a].Score > res.Symbols[b].Score
			}
			return res.Symbols[a].Name < res.Symbols[b].Name
		})
		if len(res.Symbols) > opt.TopK {
			res.Symbols = res.Symbols[:opt.TopK]
		}
	}
	idx := make([]int, 0, ix.N)
	for i, s := range scores {
		if s > 0 {
			idx = append(idx, i)
		}
	}
	sort.Slice(idx, func(a, b int) bool {
		if scores[idx[a]] != scores[idx[b]] {
			return scores[idx[a]] > scores[idx[b]]
		}
		return ix.Docs[idx[a]].DocID < ix.Docs[idx[b]].DocID
	})
	if len(idx) > opt.TopK {
		idx = idx[:opt.TopK]
	}
	for _, i := range idx {
		d := ix.Docs[i]
		res.Hits = append(res.Hits, Hit{DocID: d.DocID, Path: d.Path, Lang: d.Lang, Kind: d.Kind, Symbol: d.Symbol, Snippet: d.Snippet, Score: scores[i], Symbols: d.Symbols})
	}
	if res.Symbols == nil {
		res.Symbols = []SymbolHit{}
	}
	res.LatencyMS = float64(time.Since(t0).Microseconds()) / 1000.0
	return res
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if v != "" {
			return v
		}
	}
	return ""
}

// Context builds a compact retrieval context string from hits for LLM prompt injection.
func (r *Result) Context(maxHits int, maxChars int) string {
	if r == nil {
		return ""
	}
	if maxHits <= 0 || maxHits > len(r.Hits) {
		maxHits = len(r.Hits)
	}
	var sb strings.Builder
	used := 0
	for i := 0; i < maxHits; i++ {
		h := r.Hits[i]
		txt := h.Snippet
		if h.Symbol != "" {
			txt = h.Symbol + ": " + txt
		}
		if h.Path != "" {
			txt = h.Path + " — " + txt
		}
		if maxChars > 0 && used+len(txt) > maxChars {
			rem := maxChars - used
			if rem <= 0 {
				break
			}
			rr := []rune(txt)
			if len(rr) > rem {
				txt = string(rr[:rem])
			}
		}
		sb.WriteString(fmt.Sprintf("[%d] %s\n", i+1, txt))
		used += len(txt)
		if maxChars > 0 && used >= maxChars {
			break
		}
	}
	return strings.TrimRight(sb.String(), "\n")
}

// DelegateH2MEM runs memory-agent's h2mem CLI for an .h2mi index and returns its JSON as Result.
func DelegateH2MEM(bin, indexPath, query string, topk int, mode string, summarize bool) (*Result, error) {
	if bin == "" {
		for _, cand := range []string{os.Getenv("H2MEM"), "h2mem", "h2mem-linux-amd64"} {
			if cand == "" {
				continue
			}
			if p, err := exec.LookPath(cand); err == nil {
				bin = p
				break
			}
		}
	}
	if bin == "" {
		// common relative locations
		for _, cand := range []string{"../memory/bin/h2mem-linux-amd64", "../../memory/bin/h2mem-linux-amd64", "memory/bin/h2mem-linux-amd64"} {
			if _, err := os.Stat(cand); err == nil {
				bin = cand
				break
			}
		}
	}
	if bin == "" {
		return nil, errors.New("h2mem binary not found (set -h2mem or H2MEM)")
	}
	args := []string{"-index", indexPath, "-query", query, "-topk", fmt.Sprintf("%d", topk), "-json"}
	if mode != "" && mode != "auto" {
		args = append(args, "-mode", mode)
	}
	if summarize {
		args = append(args, "-summarize")
	}
	cmd := exec.Command(bin, args...)
	out, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("h2mem failed: %v", err)
	}
	// last JSON line
	lines := strings.Split(strings.TrimSpace(string(out)), "\n")
	var res Result
	for i := len(lines) - 1; i >= 0; i-- {
		if json.Unmarshal([]byte(lines[i]), &res) == nil {
			break
		}
	}
	if !res.OK && res.Error == "" {
		return nil, fmt.Errorf("h2mem returned no JSON: %s", truncate(string(out), 200))
	}
	res.Engine = "h2mem_cli"
	return &res, nil
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "…"
}
