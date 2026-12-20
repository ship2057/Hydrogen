package h2mem

import (
	"strings"
	"unicode"
)

// h2tok-v1 stopword list (shared with the Python reference).
var stopwords = func() map[string]bool {
	m := map[string]bool{}
	for _, w := range strings.Fields("a an the and or but if then else of to in on at by for with from as is are was were be been being it its this that these those into over under than so such not no nor do does did done have has had having will would could should can may might must we you they he she i our your their there here when where which who whom what why how all any both each few more most other some only own same too very just also") {
		m[w] = true
	}
	return m
}()

func isCJK(r rune) bool {
	return (r >= 0x3400 && r <= 0x4DBF) || (r >= 0x4E00 && r <= 0x9FFF) || (r >= 0xF900 && r <= 0xFAFF)
}

func isASCIIWord(r rune) bool {
	return r < 128 && (unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_')
}

func allDigits(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if r < '0' || r > '9' {
			return false
		}
	}
	return true
}

// SplitIdentifier splits an ASCII identifier into lowercase subwords (camelCase,
// snake_case) and appends the joined lowercase form when it has >1 subword.
func SplitIdentifier(run string) []string {
	parts := strings.FieldsFunc(run, func(r rune) bool { return r == '_' })
	var subs []string
	for _, p := range parts {
		if p == "" {
			continue
		}
		rs := []rune(p)
		cur := ""
		for k, ch := range rs {
			if k > 0 {
				prev := rs[k-1]
				if unicode.IsUpper(ch) && (unicode.IsLower(prev) || unicode.IsDigit(prev)) {
					if cur != "" {
						subs = append(subs, cur)
					}
					cur = string(ch)
					continue
				}
				if unicode.IsUpper(ch) && unicode.IsUpper(prev) && k+1 < len(rs) && unicode.IsLower(rs[k+1]) {
					if cur != "" {
						subs = append(subs, cur)
					}
					cur = string(ch)
					continue
				}
			}
			cur += string(ch)
		}
		if cur != "" {
			subs = append(subs, cur)
		}
	}
	low := make([]string, 0, len(subs))
	for _, s := range subs {
		low = append(low, strings.ToLower(s))
	}
	var toks []string
	for _, s := range low {
		if (len([]rune(s)) >= 2 || allDigits(s)) && !stopwords[s] {
			toks = append(toks, s)
		}
	}
	if len(low) > 1 {
		joined := strings.Join(low, "")
		found := false
		for _, t := range toks {
			if t == joined {
				found = true
				break
			}
		}
		if !found && !stopwords[joined] {
			toks = append(toks, joined)
		}
	}
	return toks
}

// Tokenize implements h2tok-v1 exactly as the Python reference.
func Tokenize(text string) []string {
	var out []string
	rs := []rune(text)
	n := len(rs)
	for i := 0; i < n; {
		ch := rs[i]
		if isASCIIWord(ch) {
			j := i
			for j < n && isASCIIWord(rs[j]) {
				j++
			}
			out = append(out, SplitIdentifier(string(rs[i:j]))...)
			i = j
		} else if isCJK(ch) {
			j := i
			for j < n && isCJK(rs[j]) {
				j++
			}
			run := rs[i:j]
			i = j
			for _, c := range run {
				out = append(out, string(c))
			}
			for k := 0; k+1 < len(run); k++ {
				out = append(out, string(run[k:k+2]))
			}
		} else if unicode.IsLetter(ch) {
			j := i
			for j < n && unicode.IsLetter(rs[j]) && rs[j] >= 128 && !isCJK(rs[j]) {
				j++
			}
			tok := strings.ToLower(string(rs[i:j]))
			i = j
			if tok != "" && !stopwords[tok] {
				out = append(out, tok)
			}
		} else {
			i++
		}
	}
	return out
}
