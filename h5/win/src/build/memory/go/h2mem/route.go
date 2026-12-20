package h2mem

import (
	"regexp"
	"strings"
)

var (
	rawIdentRe   = regexp.MustCompile(`[A-Za-z_][A-Za-z0-9_]*`)
	fileExtRe    = regexp.MustCompile(`\.(go|py|md|txt|json|yaml|yml|toml)\b`)
	multiRe      = regexp.MustCompile(`\b(which files|both|two symbols|and where|files define|defines? .* and )\b`)
	letterDigitRe = regexp.MustCompile(`[A-Za-z]\d`)
)

var codeCues = []string{
	"function", "func", "def", "class", "method", "struct", "interface", "package",
	"module", "import", "symbol", "defined", "definition", "implement", "implementation",
	"const", "variable", "type", "signature", "endpoint", "handler", "go file", "python",
	"which files", "file", "filename", "path", "call", "calls", "returns", "argument",
	"parameter", "field", "enum", "api", "source code", "code",
}

var cueRes = func() map[string]*regexp.Regexp {
	m := map[string]*regexp.Regexp{}
	for _, w := range codeCues {
		m[w] = regexp.MustCompile(`(?:^|[^a-z0-9_])` + regexp.QuoteMeta(w) + `(?:$|[^a-z0-9_])`)
	}
	return m
}()

// Route is the query routing decision (computed from query text only).
type Route struct {
	Mode        string   `json:"mode"`
	Signals     []string `json:"signals"`
	Identifiers []string `json:"-"`
	Cues        []string `json:"-"`
}

func identifierLike(r string) bool {
	if strings.Contains(r, "_") && len(r) > 2 {
		return true
	}
	for i, ch := range r {
		if i > 0 && ch >= 'A' && ch <= 'Z' {
			return true
		}
	}
	return letterDigitRe.MatchString(r)
}

func rawIdentifiers(query string) []string {
	return rawIdentRe.FindAllString(query, -1)
}

// RouteQuery routes a query to ast / hybrid / bm25 using code and identifier cues only.
func RouteQuery(query string) Route {
	q := strings.TrimSpace(query)
	rawIDs := rawIdentifiers(q)
	var ident []string
	for _, r := range rawIDs {
		if identifierLike(r) {
			ident = append(ident, r)
		}
	}
	lowered := strings.ToLower(q)
	var cues []string
	for _, w := range codeCues {
		if cueRes[w].MatchString(lowered) {
			cues = append(cues, w)
		}
	}
	hasExt := fileExtRe.MatchString(lowered)
	hasPath := strings.Contains(q, "/") || strings.Contains(q, "\\")
	signals := []string{}
	for i, r := range ident {
		if i >= 3 {
			break
		}
		signals = append(signals, "identifier:"+r)
	}
	for i, c := range cues {
		if i >= 4 {
			break
		}
		signals = append(signals, "code_cue:"+c)
	}
	if hasExt {
		signals = append(signals, "file_ext")
	}
	if hasPath {
		signals = append(signals, "path")
	}
	multi := multiRe.MatchString(lowered)
	mode := "bm25"
	if len(ident) > 0 {
		if multi || len(ident) >= 2 {
			mode = "hybrid"
		} else if len(cues) > 0 || len(Tokenize(q)) <= 5 {
			mode = "ast"
		} else {
			mode = "hybrid"
		}
	} else if len(cues) > 0 || hasExt || hasPath {
		mode = "hybrid"
	}
	return Route{Mode: mode, Signals: signals, Identifiers: ident, Cues: cues}
}
