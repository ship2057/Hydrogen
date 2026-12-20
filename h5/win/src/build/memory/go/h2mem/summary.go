package h2mem

import (
	"regexp"
	"sort"
	"strings"
	"unicode"
)

var declRe = regexp.MustCompile(`^\s*(func|type|class|def|const|var|package|import|struct|interface)\b`)

func splitSentences(body string) []string {
	rs := []rune(body)
	var out []string
	start := 0
	for i := 0; i < len(rs); i++ {
		r := rs[i]
		if r == '.' || r == '!' || r == '?' || r == '。' || r == '！' || r == '？' {
			j := i + 1
			if j < len(rs) && unicode.IsSpace(rs[j]) {
				for j < len(rs) && unicode.IsSpace(rs[j]) {
					j++
				}
				s := strings.TrimSpace(string(rs[start : i+1]))
				if s != "" {
					out = append(out, s)
				}
				start = j
				i = j - 1
			}
		}
	}
	s := strings.TrimSpace(string(rs[start:]))
	if s != "" {
		out = append(out, s)
	}
	return out
}

// SplitSummaryUnits splits a document into extractive units (code lines or sentences).
func SplitSummaryUnits(text, lang, kind string) ([]string, string) {
	if kind == "code" || lang == "go" || lang == "py" {
		var units []string
		for _, ln := range strings.Split(text, "\n") {
			ln = strings.TrimRightFunc(ln, unicode.IsSpace)
			if strings.TrimSpace(ln) != "" {
				units = append(units, ln)
			}
		}
		return units, "\n"
	}
	body := strings.Join(strings.Fields(text), " ")
	return splitSentences(body), " "
}

// SummarizeDoc builds an extractive summary (<= budget tokens) keyed by BM25 idf, symbols and declarations.
// Mirrors summarize_doc() in memlib_h2.py exactly (sorted unique terms for deterministic sums).
func SummarizeDoc(text, lang, kind string, symbols []Symbol, idf map[string]float64, budget int) string {
	if budget <= 0 {
		budget = SummaryBudget
	}
	units, sep := SplitSummaryUnits(text, lang, kind)
	if len(units) == 0 {
		return ""
	}
	unitToks := make([][]string, len(units))
	total := 0
	for i, u := range units {
		unitToks[i] = Tokenize(u)
		total += len(unitToks[i])
	}
	if total <= budget {
		return strings.TrimSpace(text)
	}
	symSubs := map[string]bool{}
	for _, s := range symbols {
		for _, t := range SplitIdentifier(s.Name) {
			symSubs[t] = true
		}
	}
	type scoredUnit struct {
		score float64
		idx   int
	}
	scored := make([]scoredUnit, 0, len(units))
	for idx, u := range units {
		toks := unitToks[idx]
		if len(toks) == 0 {
			scored = append(scored, scoredUnit{0, idx})
			continue
		}
		uniq := map[string]bool{}
		for _, t := range toks {
			uniq[t] = true
		}
		keys := make([]string, 0, len(uniq))
		for t := range uniq {
			keys = append(keys, t)
		}
		sort.Strings(keys)
		base := 0.0
		for _, t := range keys {
			if v, ok := idf[t]; ok {
				base += v
			} else {
				base += 1.0
			}
		}
		bonus := 1.0
		if idx == 0 {
			bonus += 0.25
		}
		if kind == "code" {
			hasSym := false
			for _, t := range keys {
				if symSubs[t] {
					hasSym = true
					break
				}
			}
			if hasSym {
				bonus += 0.5
			}
			if declRe.MatchString(u) {
				bonus += 0.5
			}
		}
		scored = append(scored, scoredUnit{base * bonus, idx})
	}
	chosen := map[int]bool{}
	var chosenList []int
	used := 0
	if len(unitToks[0]) <= budget {
		chosen[0] = true
		chosenList = append(chosenList, 0)
		used = len(unitToks[0])
	}
	sort.SliceStable(scored, func(i, j int) bool {
		if scored[i].score != scored[j].score {
			return scored[i].score > scored[j].score
		}
		return scored[i].idx < scored[j].idx
	})
	for _, su := range scored {
		if chosen[su.idx] {
			continue
		}
		nt := len(unitToks[su.idx])
		if used+nt <= budget {
			chosen[su.idx] = true
			chosenList = append(chosenList, su.idx)
			used += nt
		}
		if used >= budget {
			break
		}
	}
	if len(chosenList) == 0 {
		if kind == "code" {
			rs := []rune(units[0])
			if len(rs) > budget*8 {
				rs = rs[:budget*8]
			}
			return string(rs)
		}
		lim := budget
		if lim > len(unitToks[0]) {
			lim = len(unitToks[0])
		}
		return strings.Join(unitToks[0][:lim], " ")
	}
	sort.Ints(chosenList)
	parts := make([]string, 0, len(chosenList))
	for _, i := range chosenList {
		parts = append(parts, units[i])
	}
	return strings.Join(parts, sep)
}
