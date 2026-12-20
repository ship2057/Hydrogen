package h2mem

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func TestTokenizeGolden(t *testing.T) {
	got := Tokenize("Where is the Go function ValidateToken defined?")
	want := []string{"go", "function", "validate", "token", "validatetoken", "defined"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("tokenize got %v want %v", got, want)
	}
	if len(Tokenize("the and of")) != 0 {
		t.Fatal("stopwords not removed")
	}
	if !reflect.DeepEqual(SplitIdentifier("HTTPServer"), []string{"http", "server", "httpserver"}) {
		t.Fatalf("camel split: %v", SplitIdentifier("HTTPServer"))
	}
	if !reflect.DeepEqual(SplitIdentifier("validate_token"), []string{"validate", "token", "validatetoken"}) {
		t.Fatalf("snake split: %v", SplitIdentifier("validate_token"))
	}

	zh := Tokenize("用户登录")
	seen := map[string]bool{}
	for _, x := range zh { seen[x] = true }
	if !seen["用"] || !seen["用户"] || !seen["登录"] {
		t.Fatalf("cjk tokens: %v", zh)
	}
}

func TestBM25FormulaAndIDF(t *testing.T) {
	if idf := bm25IDF(10, 1); idf <= 0 {
		t.Fatalf("bad idf %v", idf)
	}
	tf, dl, avgdl := 3.0, 10.0, 8.0
	got := bm25TermScore(tf, dl, avgdl, 2.0, 1.5, 0.75)
	want := 2.0 * tf * 2.5 / (tf + 1.5*(1.0-0.75+0.75*dl/avgdl))
	if got != want {
		t.Fatalf("bm25 term score got %v want %v", got, want)
	}
}

func TestRoutingAndSymbols(t *testing.T) {
	cases := map[string]string{
		"Where is the Go function ValidateToken defined?": "ast",
		"ValidateToken": "ast",
		"validate_token": "ast",
		"Which files define FooBar and BazQux?": "hybrid",
		"Which Go function in vault will validate the token and report the entry?": "hybrid",
		"What is the default retry budget for the Vault token?": "bm25",
		"Explain how cache eviction policies and expiry handling work together.": "bm25",
	}
	for q, want := range cases {
		if got := RouteQuery(q).Mode; got != want {
			t.Errorf("route %q = %s want %s", q, got, want)
		}
	}
	gsrc := "package vault\n\ntype Ledger struct {}\n\nconst Limit = 4\n\nfunc (l *Ledger) Apply(x int) int { return x }\n\nfunc Validate(x int) bool { return x > 0 }\n"
	gsyms := ExtractSymbols(gsrc, "go", "code")
	gm := map[string]string{}
	for _, s := range gsyms { gm[s.Name] = s.Kind }
	if gm["Ledger"] != "type" || gm["Limit"] != "const" || gm["Apply"] != "method" || gm["Validate"] != "func" {
		t.Fatalf("go symbols: %v", gm)
	}
	psrc := "import json\n\nMAX_ITEMS = 10\n\nclass Box:\n    def put(self, x):\n        return x\n\ndef helper(y):\n    return y\n"
	psyms := ExtractSymbols(psrc, "py", "code")
	pm := map[string]string{}
	for _, s := range psyms { pm[s.Name] = s.Kind }
	if pm["Box"] != "class" || pm["put"] != "method" || pm["helper"] != "function" || pm["MAX_ITEMS"] != "constant" {
		t.Fatalf("py symbols: %v", pm)
	}
}

func writeCorpus(t *testing.T, dir string) string {
	t.Helper()
	docs := []map[string]any{
		{"doc_id": "g1", "path": "go/alpha.go", "lang": "go", "kind": "code", "text": "package alpha\n\n// ValidateToken checks the vault token.\nfunc ValidateToken() bool { return true }\n\nfunc OtherThing() { ValidateToken() }\n"},
		{"doc_id": "p1", "path": "py/beta.py", "lang": "py", "kind": "code", "text": "def validate_token(x):\n    \"\"\"Validate the vault token and report the session.\"\"\"\n    return x\n"},
		{"doc_id": "t1", "path": "text/note.md", "lang": "en", "kind": "text", "text": "The default retry budget for the vault ledger is 42 attempts before the batch is quarantined. " + strings.Repeat("Cache eviction uses TTL and LRU policies and operators review the retry budget weekly. ", 8)},
	}
	p := filepath.Join(dir, "corpus.jsonl")
	f, err := os.Create(p)
	if err != nil { t.Fatal(err) }
	defer f.Close()
	for _, d := range docs {
		b, _ := json.Marshal(d)
		f.Write(append(b, '\n'))
	}
	return p
}

func TestBuildOpenSearchDeterminism(t *testing.T) {
	dir := t.TempDir()
	cp := writeCorpus(t, dir)
	rawPath := filepath.Join(dir, "raw.h2mi")
	sumPath := filepath.Join(dir, "sum.h2mi")
	opts := DefaultBuildOptions()
	st1, err := Build(cp, rawPath, opts)
	if err != nil { t.Fatal(err) }
	st2, err := Build(cp, rawPath, opts)
	if err != nil { t.Fatal(err) }
	if st1.IndexSHA256 != st2.IndexSHA256 || st1.IndexBytes != st2.IndexBytes {
		t.Fatalf("build not deterministic: %s vs %s", st1.IndexSHA256, st2.IndexSHA256)
	}
	if st1.DocCount != 3 { t.Fatalf("docs %d", st1.DocCount) }
	ix, err := Open(rawPath)
	if err != nil { t.Fatal(err) }
	r, err := ix.Search("Where is the Go function ValidateToken defined?", SearchOptions{TopK: 5})
	if err != nil { t.Fatal(err) }
	if r.Mode != "ast" || len(r.Hits) == 0 || r.Hits[0].DocID != "g1" || r.Hits[0].Symbol != "ValidateToken" {
		t.Fatalf("ast search: %+v", r)
	}
	if r.IndexBytes != int64(st1.IndexBytes) || r.IndexSHA256 != st1.IndexSHA256 {
		t.Fatalf("index metadata mismatch")
	}
	rt, err := ix.Search("What is the default retry budget for the vault ledger?", SearchOptions{TopK: 3})
	if err != nil { t.Fatal(err) }
	if rt.Mode != "bm25" || len(rt.Hits) == 0 || rt.Hits[0].DocID != "t1" {
		t.Fatalf("bm25 search: %+v", rt)
	}
	// compressed build + summary
	copts := opts; copts.Compressed = true
	cs, err := Build(cp, sumPath, copts)
	if err != nil { t.Fatal(err) }
	if cs.StoredTokens >= cs.RawTokens { t.Fatalf("summary did not compress: %d/%d", cs.StoredTokens, cs.RawTokens) }
	six, err := Open(sumPath)
	if err != nil { t.Fatal(err) }
	if !six.Manifest.Compressed { t.Fatal("compressed flag lost") }
	sum, err := six.Summarize("t1")
	if err != nil || len(sum) == 0 { t.Fatalf("summarize: %v %q", err, sum) }
	if _, err := ix.Summarize("t1"); err != nil { t.Fatalf("raw on-the-fly summarize: %v", err) }
	_ = ix.Stats()
}

func TestExactCaseTieBreak(t *testing.T) {
	dir := t.TempDir()
	docs := []map[string]any{
		{"doc_id": "py1", "path": "py/a.py", "lang": "py", "kind": "code", "text": "def verifier_alpha_score(x):\n    return x\n"},
		{"doc_id": "go1", "path": "go/b.go", "lang": "go", "kind": "code", "text": "package b\nfunc VerifierAlphaScore(x int) int { return x }\n"},
	}
	cp := filepath.Join(dir, "corpus.jsonl")
	f, _ := os.Create(cp)
	for _, d := range docs { b, _ := json.Marshal(d); f.Write(append(b, '\n')) }
	f.Close()
	idx := filepath.Join(dir, "i.h2mi")
	if _, err := Build(cp, idx, DefaultBuildOptions()); err != nil { t.Fatal(err) }
	ix, err := Open(idx)
	if err != nil { t.Fatal(err) }
	r, _ := ix.Search("Where is VerifierAlphaScore defined?", SearchOptions{TopK: 5, Mode: "ast"})
	if len(r.Hits) == 0 || r.Hits[0].DocID != "go1" || r.Hits[0].Score != 1.0 {
		t.Fatalf("exact case tie-break failed: %+v", r.Hits)
	}
	r2, _ := ix.Search("def verifier_alpha_score", SearchOptions{TopK: 5, Mode: "ast"})
	if len(r2.Hits) == 0 || r2.Hits[0].DocID != "py1" {
		t.Fatalf("snake exact tie-break failed: %+v", r2.Hits)
	}
}

func TestSearchOptionsQueryOnly(t *testing.T) {
	typ := reflect.TypeOf(SearchOptions{})
	if typ.NumField() != 3 { t.Fatalf("SearchOptions fields=%d", typ.NumField()) }
	for i := 0; i < typ.NumField(); i++ {
		n := typ.Field(i).Name
		if n != "TopK" && n != "Mode" && n != "Summarize" { t.Fatalf("unexpected SearchOptions field %s", n) }
	}
	st := reflect.TypeOf((*Index)(nil).Search)
	if st.NumIn() != 2 || st.In(0).Kind().String() != "string" {
		t.Fatalf("Search signature: NumIn=%d first=%v", st.NumIn(), st.In(0))
	}
}
