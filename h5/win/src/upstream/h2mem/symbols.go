package h2mem

import (
	"go/ast"
	"go/parser"
	"go/token"
	"regexp"
	"sort"
	"strings"
	"unicode"
)

// Symbol is one extracted code symbol (name, kind, 1-based line).
type Symbol struct {
	Name string `json:"name"`
	Kind string `json:"kind"`
	Line int    `json:"line"`
}

var (
	goPkgRe   = regexp.MustCompile(`(?m)^package\s+([A-Za-z_]\w*)`)
	goFuncRe  = regexp.MustCompile(`(?m)^func\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)\s*\(`)
	goTypeRe  = regexp.MustCompile(`(?m)^type\s+([A-Za-z_]\w*)\s+`)
	goVarRe   = regexp.MustCompile(`(?m)^(?:const|var)\s+([A-Za-z_]\w*)`)
	pyClassRe = regexp.MustCompile(`(?m)^([ \t]*)class[ \t]+([A-Za-z_]\w*)`)
	pyDefRe   = regexp.MustCompile(`(?m)^([ \t]*)(?:async[ \t]+)?def[ \t]+([A-Za-z_]\w*)\s*\(`)
	pyAssignRe = regexp.MustCompile(`(?m)^([A-Za-z_]\w*)\s*=`)
	pyImportRe = regexp.MustCompile(`(?m)^(?:from\s+([A-Za-z_]\w*)|import\s+([A-Za-z_]\w*))`)
	jsFuncRe  = regexp.MustCompile(`(?m)^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_$][\w$]*)`)
	jsClassRe = regexp.MustCompile(`(?m)^\s*(?:export\s+)?class\s+([A-Za-z_$][\w$]*)`)
	jsVarRe   = regexp.MustCompile(`(?m)^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=`)
	cFuncRe   = regexp.MustCompile(`(?m)^[A-Za-z_][\w\s\*]*?\b([A-Za-z_]\w*)\s*\([^;{}]*\)\s*\{`)
	cStructRe = regexp.MustCompile(`(?m)^\s*(?:typedef\s+)?struct\s+([A-Za-z_]\w*)`)
	cDefineRe = regexp.MustCompile(`(?m)^\s*#define\s+([A-Za-z_]\w*)`)
)

func lineOf(text string, idx int) int {
	return strings.Count(text[:idx], "\n") + 1
}

func sortDedupeSymbols(in []Symbol) []Symbol {
	sort.SliceStable(in, func(i, j int) bool {
		if in[i].Line != in[j].Line {
			return in[i].Line < in[j].Line
		}
		return in[i].Name < in[j].Name
	})
	seen := map[Symbol]bool{}
	out := make([]Symbol, 0, len(in))
	for _, s := range in {
		if s.Name == "" {
			continue
		}
		k := Symbol{Name: s.Name, Kind: s.Kind, Line: s.Line}
		if !seen[k] {
			seen[k] = true
			out = append(out, s)
		}
	}
	return out
}

// ExtractSymbols extracts symbols for a document. Go files use go/parser (authoritative);
// Python uses the regex extractor mirrored by the Python reference; js/c use light regexes.
func ExtractSymbols(text, lang, kind string) []Symbol {
	switch lang {
	case "go":
		return extractGoSymbols(text)
	case "py":
		return extractPySymbolsRegex(text)
	case "js":
		return extractJSSymbols(text)
	case "c":
		return extractCSymbols(text)
	default:
		return nil
	}
}

func extractGoSymbols(text string) []Symbol {
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "x.go", text, parser.ParseComments)
	if err != nil {
		return extractGoSymbolsRegex(text)
	}
	var out []Symbol
	if f.Name != nil {
		out = append(out, Symbol{Name: f.Name.Name, Kind: "package", Line: fset.Position(f.Name.Pos()).Line})
	}
	for _, decl := range f.Decls {
		switch d := decl.(type) {
		case *ast.FuncDecl:
			if d.Name == nil {
				continue
			}
			k := "func"
			if d.Recv != nil {
				k = "method"
			}
			out = append(out, Symbol{Name: d.Name.Name, Kind: k, Line: fset.Position(d.Name.Pos()).Line})
		case *ast.GenDecl:
			for _, spec := range d.Specs {
				switch s := spec.(type) {
				case *ast.TypeSpec:
					out = append(out, Symbol{Name: s.Name.Name, Kind: "type", Line: fset.Position(s.Name.Pos()).Line})
				case *ast.ValueSpec:
					k := "var"
					if d.Tok == token.CONST {
						k = "const"
					}
					for _, n := range s.Names {
						if n.Name == "_" {
							continue
						}
						out = append(out, Symbol{Name: n.Name, Kind: k, Line: fset.Position(n.Pos()).Line})
					}
				}
			}
		}
	}
	return sortDedupeSymbols(out)
}

func extractGoSymbolsRegex(text string) []Symbol {
	var out []Symbol
	for _, m := range goPkgRe.FindAllStringSubmatchIndex(text, -1) {
		out = append(out, Symbol{Name: text[m[2]:m[3]], Kind: "package", Line: lineOf(text, m[0])})
	}
	for _, m := range goFuncRe.FindAllStringSubmatchIndex(text, -1) {
		out = append(out, Symbol{Name: text[m[2]:m[3]], Kind: "func", Line: lineOf(text, m[0])})
	}
	for _, m := range goTypeRe.FindAllStringSubmatchIndex(text, -1) {
		out = append(out, Symbol{Name: text[m[2]:m[3]], Kind: "type", Line: lineOf(text, m[0])})
	}
	for _, m := range goVarRe.FindAllStringSubmatchIndex(text, -1) {
		out = append(out, Symbol{Name: text[m[2]:m[3]], Kind: "var", Line: lineOf(text, m[0])})
	}
	return sortDedupeSymbols(out)
}

func extractPySymbolsRegex(text string) []Symbol {
	var out []Symbol
	for _, m := range pyClassRe.FindAllStringSubmatchIndex(text, -1) {
		out = append(out, Symbol{Name: text[m[4]:m[5]], Kind: "class", Line: lineOf(text, m[0])})
	}
	for _, m := range pyDefRe.FindAllStringSubmatchIndex(text, -1) {
		indent := text[m[2]:m[3]]
		k := "function"
		if len(indent) > 0 {
			k = "method"
		}
		out = append(out, Symbol{Name: text[m[4]:m[5]], Kind: k, Line: lineOf(text, m[0])})
	}
	for _, m := range pyAssignRe.FindAllStringSubmatchIndex(text, -1) {
		name := text[m[2]:m[3]]
		k := "variable"
		if strings.ToUpper(name) == name && strings.ToLower(name) != name {
			k = "constant"
		}
		out = append(out, Symbol{Name: name, Kind: k, Line: lineOf(text, m[0])})
	}
	for _, m := range pyImportRe.FindAllStringSubmatchIndex(text, -1) {
		name := ""
		if m[2] >= 0 {
			name = text[m[2]:m[3]]
		} else if m[4] >= 0 {
			name = text[m[4]:m[5]]
		}
		if name != "" {
			out = append(out, Symbol{Name: name, Kind: "import", Line: lineOf(text, m[0])})
		}
	}
	return sortDedupeSymbols(out)
}

func extractJSSymbols(text string) []Symbol {
	var out []Symbol
	for _, m := range jsFuncRe.FindAllStringSubmatchIndex(text, -1) {
		out = append(out, Symbol{Name: text[m[2]:m[3]], Kind: "function", Line: lineOf(text, m[0])})
	}
	for _, m := range jsClassRe.FindAllStringSubmatchIndex(text, -1) {
		out = append(out, Symbol{Name: text[m[2]:m[3]], Kind: "class", Line: lineOf(text, m[0])})
	}
	for _, m := range jsVarRe.FindAllStringSubmatchIndex(text, -1) {
		name := text[m[2]:m[3]]
		k := "variable"
		if strings.ToUpper(name) == name && strings.ToLower(name) != name {
			k = "constant"
		}
		out = append(out, Symbol{Name: name, Kind: k, Line: lineOf(text, m[0])})
	}
	return sortDedupeSymbols(out)
}

func extractCSymbols(text string) []Symbol {
	var out []Symbol
	for _, m := range cFuncRe.FindAllStringSubmatchIndex(text, -1) {
		out = append(out, Symbol{Name: text[m[2]:m[3]], Kind: "func", Line: lineOf(text, m[0])})
	}
	for _, m := range cStructRe.FindAllStringSubmatchIndex(text, -1) {
		out = append(out, Symbol{Name: text[m[2]:m[3]], Kind: "type", Line: lineOf(text, m[0])})
	}
	for _, m := range cDefineRe.FindAllStringSubmatchIndex(text, -1) {
		out = append(out, Symbol{Name: text[m[2]:m[3]], Kind: "const", Line: lineOf(text, m[0])})
	}
	return sortDedupeSymbols(out)
}

// SymbolKey normalises a symbol name to lowercase alphanumerics (matches Python symbol_key).
func SymbolKey(name string) string {
	var b strings.Builder
	for _, r := range name {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			b.WriteRune(unicode.ToLower(r))
		}
	}
	return b.String()
}

// SymbolSubwords returns sorted unique split tokens of a symbol name (incl. joined form).
func SymbolSubwords(name string) []string {
	m := map[string]bool{}
	for _, t := range SplitIdentifier(name) {
		m[t] = true
	}
	out := make([]string, 0, len(m))
	for t := range m {
		out = append(out, t)
	}
	sort.Strings(out)
	return out
}
