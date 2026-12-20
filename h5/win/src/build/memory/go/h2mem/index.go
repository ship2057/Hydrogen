package h2mem

import (
	"bufio"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

const (
	Magic          = "H2M1"
	Version        = 1
	HeaderSize     = 64
	K1             = 1.5
	B              = 0.75
	PathWeight     = 2.0
	BodyWeight     = 1.0
	SymbolWeight   = 2.0
	SummaryBudget  = 96
	TopKDefault    = 5
	TokenizerName  = "h2tok-v1"
)

// BM25Config records the scoring configuration in the index manifest.
type BM25Config struct {
	K1           float64 `json:"k1"`
	B            float64 `json:"b"`
	PathWeight   float64 `json:"path_weight"`
	SymbolWeight float64 `json:"symbol_weight"`
	BodyWeight   float64 `json:"body_weight"`
	IDF          string  `json:"idf"`
}

// DocMeta is one doc row in the manifest.
type DocMeta struct {
	DocID        string   `json:"doc_id"`
	Path         string   `json:"path"`
	Lang         string   `json:"lang"`
	Kind         string   `json:"kind"`
	SHA256       string   `json:"sha256"`
	Bytes        int      `json:"bytes"`
	RawTokens    int      `json:"raw_tokens"`
	StoredTokens int      `json:"stored_tokens"`
	BodyLen      int      `json:"body_len"`
	PathLen      int      `json:"path_len"`
	SymLen       int      `json:"sym_len"`
	DL           float64  `json:"dl"`
	Symbols      []Symbol `json:"symbols,omitempty"`
}

// Manifest is the JSON section of an H2M1 index file.
type Manifest struct {
	Format       string         `json:"format"`
	Version      int            `json:"version"`
	Compressed   bool           `json:"compressed"`
	Tokenizer    string         `json:"tokenizer"`
	BM25         BM25Config     `json:"bm25"`
	DocCount     int            `json:"doc_count"`
	TermCount    int            `json:"term_count"`
	RawTokens    int            `json:"raw_tokens"`
	StoredTokens int            `json:"stored_tokens"`
	AvgDL        float64        `json:"avgdl"`
	Docs         []DocMeta      `json:"docs"`
	Source       map[string]any `json:"source,omitempty"`
}

type posting struct {
	doc  int
	body int
	path int
	sym  int
}

type symEntry struct {
	doc      int
	name     string
	kind     string
	line     int
	key      string
	subwords []string
}

// BuildOptions controls index construction.
type BuildOptions struct {
	Compressed  bool
	SummaryTokens int
	K1            float64
	B             float64
	PathWeight    float64
	SymbolWeight  float64
	BodyWeight    float64
}

// DefaultBuildOptions returns the frozen H2 memory defaults.
func DefaultBuildOptions() BuildOptions {
	return BuildOptions{Compressed: false, SummaryTokens: SummaryBudget, K1: K1, B: B,
		PathWeight: PathWeight, SymbolWeight: SymbolWeight, BodyWeight: BodyWeight}
}

// BuildStats reports build time, size and corpus statistics.
type BuildStats struct {
	OK               bool           `json:"ok"`
	Index            string         `json:"index"`
	IndexBytes       int64          `json:"index_bytes"`
	IndexSHA256      string         `json:"index_sha256"`
	Compressed       bool           `json:"compressed"`
	DocCount         int            `json:"doc_count"`
	TermCount        int            `json:"term_count"`
	PostingCount     int            `json:"posting_count"`
	RawTokens        int            `json:"raw_tokens"`
	StoredTokens     int            `json:"stored_tokens"`
	AvgDL            float64        `json:"avgdl"`
	CorpusFile       string         `json:"corpus_file"`
	CorpusSHA256     string         `json:"corpus_sha256"`
	DocsByKind       map[string]int `json:"docs_by_kind"`
	DocsByLang       map[string]int `json:"docs_by_lang"`
	SymbolCount      int            `json:"symbol_count"`
	BuildMS          float64        `json:"build_ms"`
	ReadMS           float64        `json:"read_ms"`
	TokenizeSymbolMS float64        `json:"tokenize_symbols_ms"`
	SummaryMS        float64        `json:"summary_ms"`
	PostingsMS       float64        `json:"postings_ms"`
	WriteMS          float64        `json:"write_ms"`
}

type corpusDoc struct {
	DocID      string `json:"doc_id"`
	Path       string `json:"path"`
	Lang       string `json:"lang"`
	Kind       string `json:"kind"`
	Text       string `json:"text"`
	Provenance string `json:"provenance"`
	Split      string `json:"split"`
}

func bm25IDF(nDocs, df int) float64 {
	return math.Log(1.0 + (float64(nDocs)-float64(df)+0.5)/(float64(df)+0.5))
}

func bm25TermScore(tf, dl, avgdl, idf, k1, b float64) float64 {
	if tf <= 0 {
		return 0
	}
	denom := tf + k1*(1.0-b+b*dl/avgdl)
	return idf * tf * (k1 + 1.0) / denom
}

// Index is an opened H2M1 memory index (BM25 inverted index + symbol table + stored texts).
type Index struct {
	Path         string
	FileBytes    int64
	SHA256       string
	Flags        uint32
	Manifest     Manifest
	Docs         []DocMeta
	Texts        []string
	Postings     map[string][]posting
	Terms        []string
	DocDL        []float64
	AvgDL        float64
	SymEntries   []symEntry
	SymFull      map[string][]int
	SymSub       map[string][]int
	K1, B        float64
	PathW        float64
	BodyW        float64
	SymW         float64
}

func resolveCorpusFile(corpusDir string) (string, error) {
	st, err := os.Stat(corpusDir)
	if err != nil {
		return "", err
	}
	if !st.IsDir() {
		return corpusDir, nil
	}
	for _, name := range []string{"corpus.jsonl", "docs.jsonl"} {
		p := filepath.Join(corpusDir, name)
		if st2, err := os.Stat(p); err == nil && !st2.IsDir() {
			return p, nil
		}
	}
	return "", fmt.Errorf("no corpus.jsonl or docs.jsonl in %s", corpusDir)
}

// Build reads a JSONL corpus (corpus.jsonl or docs.jsonl in corpusDir, or a file path) and writes an H2M1 index.
func Build(corpusDir, outPath string, opts BuildOptions) (*BuildStats, error) {
	t0 := time.Now()
	if opts.K1 == 0 {
		opts.K1 = K1
	}
	if opts.B == 0 {
		opts.B = B
	}
	if opts.PathWeight == 0 {
		opts.PathWeight = PathWeight
	}
	if opts.SymbolWeight == 0 {
		opts.SymbolWeight = SymbolWeight
	}
	if opts.BodyWeight == 0 {
		opts.BodyWeight = BodyWeight
	}
	if opts.SummaryTokens == 0 {
		opts.SummaryTokens = SummaryBudget
	}
	corpusFile, err := resolveCorpusFile(corpusDir)
	if err != nil {
		return nil, err
	}
	rawCorpus, err := os.ReadFile(corpusFile)
	if err != nil {
		return nil, err
	}
	corpusSHA := sha256.Sum256(rawCorpus)
	var docs []corpusDoc
	sc := bufio.NewScanner(strings.NewReader(string(rawCorpus)))
	sc.Buffer(make([]byte, 0, 1024*1024), 64*1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var d corpusDoc
		if err := json.Unmarshal([]byte(line), &d); err != nil {
			return nil, fmt.Errorf("corpus json: %w", err)
		}
		if d.DocID == "" {
			return nil, errors.New("corpus doc missing doc_id")
		}
		docs = append(docs, d)
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	sort.SliceStable(docs, func(i, j int) bool { return docs[i].DocID < docs[j].DocID })
	n := len(docs)
	if n == 0 {
		return nil, errors.New("empty corpus")
	}
	readMS := msSince(t0)

	// Pass 1: raw token counts, symbols, and (if compressed) body document frequencies.
	t1 := time.Now()
	rawTokens := make([]int, n)
	symbols := make([][]Symbol, n)
	bodyDF := map[string]int{}
	if opts.Compressed {
		for i, d := range docs {
			rawTokens[i] = len(Tokenize(d.Text))
			symbols[i] = ExtractSymbols(d.Text, d.Lang, d.Kind)
			seen := map[string]bool{}
			for _, t := range Tokenize(d.Text) {
				if !seen[t] {
					seen[t] = true
					bodyDF[t]++
				}
			}
		}
	} else {
		for i, d := range docs {
			rawTokens[i] = len(Tokenize(d.Text))
			symbols[i] = ExtractSymbols(d.Text, d.Lang, d.Kind)
		}
	}
	idf := map[string]float64{}
	for t, df := range bodyDF {
		idf[t] = bm25IDF(n, df)
	}
	tokenizeSymMS := msSince(t1)

	// Pass 2: summaries (if compressed) + stored texts.
	t2 := time.Now()
	stored := make([]string, n)
	storedTokens := make([]int, n)
	for i, d := range docs {
		if opts.Compressed {
			stored[i] = SummarizeDoc(d.Text, d.Lang, d.Kind, symbols[i], idf, opts.SummaryTokens)
		} else {
			stored[i] = d.Text
		}
		storedTokens[i] = len(Tokenize(stored[i]))
	}
	summaryMS := msSince(t2)

	// Postings + doc metadata.
	t3 := time.Now()
	post := map[string][]posting{}
	docDL := make([]float64, n)
	metas := make([]DocMeta, n)
	totalRaw, totalStored := 0, 0
	postingCount := 0
	for i, d := range docs {
		bodyCounts := map[string]int{}
		for _, t := range Tokenize(stored[i]) {
			bodyCounts[t]++
		}
		pathCounts := map[string]int{}
		for _, t := range Tokenize(d.Path) {
			pathCounts[t]++
		}
		symCounts := map[string]int{}
		for _, s := range symbols[i] {
			for _, t := range SplitIdentifier(s.Name) {
				symCounts[t]++
			}
		}
		terms := map[string]bool{}
		for t := range bodyCounts {
			terms[t] = true
		}
		for t := range pathCounts {
			terms[t] = true
		}
		for t := range symCounts {
			terms[t] = true
		}
		keys := make([]string, 0, len(terms))
		for t := range terms {
			keys = append(keys, t)
		}
		sort.Strings(keys)
		dl := 0.0
		for _, t := range keys {
			bc := bodyCounts[t]
			pc := pathCounts[t]
			sc := symCounts[t]
			if bc == 0 && pc == 0 && sc == 0 {
				continue
			}
			post[t] = append(post[t], posting{doc: i, body: bc, path: pc, sym: sc})
			dl += opts.BodyWeight*float64(bc) + opts.PathWeight*float64(pc) + opts.SymbolWeight*float64(sc)
			postingCount++
		}
		docDL[i] = dl
		bodyLen, pathLen, symLen := 0, 0, 0
		for _, c := range bodyCounts {
			bodyLen += c
		}
		for _, c := range pathCounts {
			pathLen += c
		}
		for _, c := range symCounts {
			symLen += c
		}
		h := sha256.Sum256([]byte(d.Text))
		metas[i] = DocMeta{DocID: d.DocID, Path: d.Path, Lang: d.Lang, Kind: d.Kind,
			SHA256: hex.EncodeToString(h[:]), Bytes: len(d.Text), RawTokens: rawTokens[i],
			StoredTokens: storedTokens[i], BodyLen: bodyLen, PathLen: pathLen, SymLen: symLen,
			DL: dl, Symbols: symbols[i]}
		totalRaw += rawTokens[i]
		totalStored += storedTokens[i]
	}
	avgdl := 0.0
	for _, dl := range docDL {
		avgdl += dl
	}
	avgdl /= float64(n)
	terms := make([]string, 0, len(post))
	for t := range post {
		terms = append(terms, t)
	}
	sort.Strings(terms)
	postingsMS := msSince(t3)

	// Serialize.
	t4 := time.Now()
	var pbuf []byte
	for _, t := range terms {
		if len(t) > 65535 {
			return nil, errors.New("term too long")
		}
		var lb [2]byte
		binary.LittleEndian.PutUint16(lb[:], uint16(len(t)))
		pbuf = append(pbuf, lb[:]...)
		pbuf = append(pbuf, t...)
		var cb [4]byte
		binary.LittleEndian.PutUint32(cb[:], uint32(len(post[t])))
		pbuf = append(pbuf, cb[:]...)
		prev := 0
		for j, p := range post[t] {
			delta := p.doc
			if j > 0 {
				delta = p.doc - prev
			}
			prev = p.doc
			pbuf = appendUvarint(pbuf, uint64(delta))
			pbuf = appendUvarint(pbuf, uint64(p.body))
			pbuf = appendUvarint(pbuf, uint64(p.path))
			pbuf = appendUvarint(pbuf, uint64(p.sym))
		}
	}
	var dbuf []byte
	for i := range docs {
		var lb [4]byte
		binary.LittleEndian.PutUint32(lb[:], uint32(len(stored[i])))
		dbuf = append(dbuf, lb[:]...)
		dbuf = append(dbuf, stored[i]...)
	}
	flags := uint32(0)
	if opts.Compressed {
		flags = 1
	}
	manifest := Manifest{
		Format: "H2M1", Version: Version, Compressed: opts.Compressed, Tokenizer: TokenizerName,
		BM25: BM25Config{K1: opts.K1, B: opts.B, PathWeight: opts.PathWeight, SymbolWeight: opts.SymbolWeight,
			BodyWeight: opts.BodyWeight, IDF: "ln(1+(N-df+0.5)/(df+0.5))"},
		DocCount: n, TermCount: len(terms), RawTokens: totalRaw, StoredTokens: totalStored,
		AvgDL: avgdl, Docs: metas,
		Source: map[string]any{"corpus_file": filepath.Base(corpusFile), "corpus_sha256": hex.EncodeToString(corpusSHA[:]),
			"generator": "h2mem-go", "tokenizer": TokenizerName, "index_format": "H2M1"},
	}
	mbytes, err := json.Marshal(manifest)
	if err != nil {
		return nil, err
	}
	totalLen := uint64(HeaderSize + len(mbytes) + len(pbuf) + len(dbuf))
	hdr := make([]byte, HeaderSize)
	copy(hdr[0:4], []byte(Magic))
	binary.LittleEndian.PutUint32(hdr[4:8], Version)
	binary.LittleEndian.PutUint32(hdr[8:12], flags)
	binary.LittleEndian.PutUint32(hdr[12:16], uint32(len(mbytes)))
	binary.LittleEndian.PutUint64(hdr[16:24], uint64(len(pbuf)))
	binary.LittleEndian.PutUint64(hdr[24:32], uint64(len(dbuf)))
	binary.LittleEndian.PutUint64(hdr[32:40], totalLen)
	binary.LittleEndian.PutUint32(hdr[40:44], uint32(n))
	binary.LittleEndian.PutUint32(hdr[44:48], uint32(len(terms)))
	binary.LittleEndian.PutUint32(hdr[48:52], uint32(totalStored))
	binary.LittleEndian.PutUint32(hdr[52:56], uint32(totalRaw))
	blob := make([]byte, 0, int(totalLen))
	blob = append(blob, hdr...)
	blob = append(blob, mbytes...)
	blob = append(blob, pbuf...)
	blob = append(blob, dbuf...)
	sum := sha256.Sum256(blob)
	if err := os.MkdirAll(filepath.Dir(outPath), 0o755); err != nil && filepath.Dir(outPath) != "." {
		return nil, err
	}
	if err := os.WriteFile(outPath, blob, 0o644); err != nil {
		return nil, err
	}
	writeMS := msSince(t4)
	docsByKind := map[string]int{}
	docsByLang := map[string]int{}
	symCount := 0
	for _, m := range metas {
		docsByKind[m.Kind]++
		docsByLang[m.Lang]++
		symCount += len(m.Symbols)
	}
	return &BuildStats{OK: true, Index: outPath, IndexBytes: int64(len(blob)), IndexSHA256: hex.EncodeToString(sum[:]),
		Compressed: opts.Compressed, DocCount: n, TermCount: len(terms), PostingCount: postingCount,
		RawTokens: totalRaw, StoredTokens: totalStored, AvgDL: avgdl, CorpusFile: corpusFile,
		CorpusSHA256: hex.EncodeToString(corpusSHA[:]), DocsByKind: docsByKind, DocsByLang: docsByLang,
		SymbolCount: symCount, BuildMS: round4(msSince(t0)), ReadMS: round4(readMS),
		TokenizeSymbolMS: round4(tokenizeSymMS), SummaryMS: round4(summaryMS), PostingsMS: round4(postingsMS), WriteMS: round4(writeMS)}, nil
}

func msSince(t time.Time) float64 { return float64(time.Since(t).Microseconds()) / 1000.0 }

func round4(x float64) float64 { return math.Round(x*1e4) / 1e4 }

func appendUvarint(b []byte, v uint64) []byte {
	for v >= 0x80 {
		b = append(b, byte(v)|0x80)
		v >>= 7
	}
	return append(b, byte(v))
}

func readUvarint(b []byte, pos int) (uint64, int, error) {
	var v uint64
	var shift uint
	for {
		if pos >= len(b) {
			return 0, pos, errors.New("truncated varint")
		}
		c := b[pos]
		pos++
		v |= uint64(c&0x7F) << shift
		if c&0x80 == 0 {
			return v, pos, nil
		}
		shift += 7
		if shift > 63 {
			return 0, pos, errors.New("varint overflow")
		}
	}
}

// Open loads an H2M1 index from a file or from a directory (index.h2mi, or the unique *.h2mi).
func Open(path string) (*Index, error) {
	st, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if st.IsDir() {
		cand := filepath.Join(path, "index.h2mi")
		if st2, err := os.Stat(cand); err == nil && !st2.IsDir() {
			path = cand
		} else {
			matches, _ := filepath.Glob(filepath.Join(path, "*.h2mi"))
			sort.Strings(matches)
			if len(matches) == 0 {
				return nil, fmt.Errorf("no .h2mi index in %s", path)
			}
			path = matches[0]
		}
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(raw) < HeaderSize || string(raw[0:4]) != Magic {
		return nil, errors.New("bad H2M1 magic")
	}
	version := binary.LittleEndian.Uint32(raw[4:8])
	flags := binary.LittleEndian.Uint32(raw[8:12])
	manifestLen := int(binary.LittleEndian.Uint32(raw[12:16]))
	postingsLen := int(binary.LittleEndian.Uint64(raw[16:24]))
	docsLen := int(binary.LittleEndian.Uint64(raw[24:32]))
	totalLen := int(binary.LittleEndian.Uint64(raw[32:40]))
	docCount := int(binary.LittleEndian.Uint32(raw[40:44]))
	termCount := int(binary.LittleEndian.Uint32(raw[44:48]))
	if version != Version {
		return nil, fmt.Errorf("unsupported H2M1 version %d", version)
	}
	if totalLen != len(raw) {
		return nil, fmt.Errorf("total_len %d != file size %d", totalLen, len(raw))
	}
	if HeaderSize+manifestLen+postingsLen+docsLen != len(raw) {
		return nil, errors.New("section lengths do not sum to file size")
	}
	off := HeaderSize
	var mf Manifest
	if err := json.Unmarshal(raw[off:off+manifestLen], &mf); err != nil {
		return nil, fmt.Errorf("manifest json: %w", err)
	}
	off += manifestLen
	pblob := raw[off : off+postingsLen]
	off += postingsLen
	dblob := raw[off : off+docsLen]
	if mf.DocCount != docCount || mf.TermCount != termCount {
		return nil, errors.New("manifest/header count mismatch")
	}
	ix := &Index{Path: path, FileBytes: int64(len(raw)), SHA256: hex.EncodeToString(func() []byte { s := sha256.Sum256(raw); return s[:] }()),
		Flags: flags, Manifest: mf, Docs: mf.Docs, K1: mf.BM25.K1, B: mf.BM25.B,
		PathW: mf.BM25.PathWeight, BodyW: mf.BM25.BodyWeight, SymW: mf.BM25.SymbolWeight}
	if ix.K1 == 0 {
		ix.K1 = K1
	}
	if ix.B == 0 {
		ix.B = B
	}
	if ix.PathW == 0 {
		ix.PathW = PathWeight
	}
	if ix.BodyW == 0 {
		ix.BodyW = BodyWeight
	}
	if ix.SymW == 0 {
		ix.SymW = SymbolWeight
	}
	ix.AvgDL = mf.AvgDL
	// stored texts
	ix.Texts = make([]string, len(mf.Docs))
	pos := 0
	for i := range mf.Docs {
		if pos+4 > len(dblob) {
			return nil, errors.New("truncated docs blob")
		}
		ln := int(binary.LittleEndian.Uint32(dblob[pos : pos+4]))
		pos += 4
		if pos+ln > len(dblob) {
			return nil, errors.New("truncated doc text")
		}
		ix.Texts[i] = string(dblob[pos : pos+ln])
		pos += ln
	}
	if pos != len(dblob) {
		return nil, errors.New("docs blob trailing bytes")
	}
	// postings
	ix.Postings = make(map[string][]posting, termCount)
	ix.Terms = make([]string, 0, termCount)
	ix.DocDL = make([]float64, len(mf.Docs))
	pos = 0
	for ti := 0; ti < termCount; ti++ {
		if pos+2 > len(pblob) {
			return nil, errors.New("truncated postings (term len)")
		}
		tlen := int(binary.LittleEndian.Uint16(pblob[pos : pos+2]))
		pos += 2
		if pos+tlen+4 > len(pblob) {
			return nil, errors.New("truncated postings (term)")
		}
		term := string(pblob[pos : pos+tlen])
		pos += tlen
		pcount := int(binary.LittleEndian.Uint32(pblob[pos : pos+4]))
		pos += 4
		plist := make([]posting, 0, pcount)
		di := 0
		for j := 0; j < pcount; j++ {
			v, np, err := readUvarint(pblob, pos)
			if err != nil {
				return nil, err
			}
			pos = np
			if j == 0 {
				di = int(v)
			} else {
				di += int(v)
			}
			bc, np, err := readUvarint(pblob, pos)
			if err != nil {
				return nil, err
			}
			pos = np
			pc, np, err := readUvarint(pblob, pos)
			if err != nil {
				return nil, err
			}
			pos = np
			sc, np, err := readUvarint(pblob, pos)
			if err != nil {
				return nil, err
			}
			pos = np
			if di < 0 || di >= len(mf.Docs) {
				return nil, errors.New("posting doc out of range")
			}
			plist = append(plist, posting{doc: di, body: int(bc), path: int(pc), sym: int(sc)})
			ix.DocDL[di] += ix.BodyW*float64(bc) + ix.PathW*float64(pc) + ix.SymW*float64(sc)
		}
		ix.Postings[term] = plist
		ix.Terms = append(ix.Terms, term)
	}
	if pos != len(pblob) {
		return nil, errors.New("postings blob trailing bytes")
	}
	// symbol tables
	ix.SymFull = map[string][]int{}
	ix.SymSub = map[string][]int{}
	for di, dm := range mf.Docs {
		for _, s := range dm.Symbols {
			if s.Name == "" {
				continue
			}
			ent := symEntry{doc: di, name: s.Name, kind: s.Kind, line: s.Line, key: SymbolKey(s.Name), subwords: SymbolSubwords(s.Name)}
			idx := len(ix.SymEntries)
			ix.SymEntries = append(ix.SymEntries, ent)
			ix.SymFull[ent.key] = append(ix.SymFull[ent.key], idx)
			for _, t := range ent.subwords {
				ix.SymSub[t] = append(ix.SymSub[t], idx)
			}
		}
	}
	return ix, nil
}

// Close releases index resources (the index is fully loaded in memory; provided for API symmetry).
func (ix *Index) Close() error { return nil }

// IndexStats is the JSON stats payload for -stats.
type IndexStats struct {
	OK           bool           `json:"ok"`
	Path         string         `json:"path"`
	IndexBytes   int64          `json:"index_bytes"`
	IndexSHA256  string         `json:"index_sha256"`
	Compressed   bool           `json:"compressed"`
	DocCount     int            `json:"doc_count"`
	TermCount    int            `json:"term_count"`
	PostingCount int            `json:"posting_count"`
	RawTokens    int            `json:"raw_tokens"`
	StoredTokens int            `json:"stored_tokens"`
	StorageRatio float64        `json:"storage_token_ratio"`
	AvgDL        float64        `json:"avgdl"`
	SymbolCount  int            `json:"symbol_count"`
	DocsByKind   map[string]int `json:"docs_by_kind"`
	DocsByLang   map[string]int `json:"docs_by_lang"`
	BM25         BM25Config     `json:"bm25"`
	Source       map[string]any `json:"source"`
}

// Stats returns index-level statistics.
func (ix *Index) Stats() IndexStats {
	pc := 0
	for _, pl := range ix.Postings {
		pc += len(pl)
	}
	byKind := map[string]int{}
	byLang := map[string]int{}
	syms := 0
	for _, d := range ix.Docs {
		byKind[d.Kind]++
		byLang[d.Lang]++
		syms += len(d.Symbols)
	}
	ratio := 1.0
	if ix.Manifest.RawTokens > 0 {
		ratio = float64(ix.Manifest.StoredTokens) / float64(ix.Manifest.RawTokens)
	}
	return IndexStats{OK: true, Path: ix.Path, IndexBytes: ix.FileBytes, IndexSHA256: ix.SHA256,
		Compressed: ix.Manifest.Compressed, DocCount: len(ix.Docs), TermCount: len(ix.Postings),
		PostingCount: pc, RawTokens: ix.Manifest.RawTokens, StoredTokens: ix.Manifest.StoredTokens,
		StorageRatio: round6(ratio), AvgDL: ix.AvgDL, SymbolCount: syms, DocsByKind: byKind,
		DocsByLang: byLang, BM25: ix.Manifest.BM25, Source: ix.Manifest.Source}
}

func round6(x float64) float64 { return math.Round(x*1e6) / 1e6 }
