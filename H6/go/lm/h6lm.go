// Package lm is the pure-Go H6-LM v0.1 inference runtime.
// Fixed Q7 state, local neighbour messages, no attention, no KV cache.
package lm

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sync"
)

type Model struct {
	Vocab    int
	NCells   int
	D        int
	Hid      int
	Steps    int
	Adj      [][]int
	TokenEmb [][]float64
	CellPos  [][]float64
	Fc1W     [][]float64
	Fc1B     []float64
	Fc2W     [][]float64
	Fc2B     []float64
	LnW      []float64
	LnB      []float64
	CandW    [][]float64
	CandB    []float64
	GateW    [][]float64
	GateB    []float64
	SkipHW   [][]float64
	SkipHB   []float64
	SkipMW   [][]float64
	SkipMB   []float64
	SkipUW   [][]float64
	SkipUB   []float64
	HeadLnW  []float64
	HeadLnB  []float64
	HeadW    [][]float64
	HeadB    []float64
}

type Case struct {
	Case   int         `json:"case"`
	Tokens []int       `json:"tokens"`
	Length int         `json:"length"`
	Logits [][]float64 `json:"logits"`
	Argmax []int       `json:"argmax"`
}

type lmJSON struct {
	Arch    string                     `json:"arch"`
	Config  map[string]any             `json:"config"`
	Weights map[string]json.RawMessage `json:"weights"`
	Adj     [][]int                    `json:"adj"`
	Cases   []Case                     `json:"cases"`
}

func dec(raw json.RawMessage, dst any, name string) error {
	if err := json.Unmarshal(raw, dst); err != nil {
		return fmt.Errorf("weight %s: %w", name, err)
	}
	return nil
}

func LoadModel(path string) (*Model, []Case, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, err
	}
	var raw lmJSON
	if err := json.Unmarshal(b, &raw); err != nil {
		return nil, nil, err
	}
	if raw.Arch != "h6lm-v0.1" {
		return nil, nil, fmt.Errorf("unsupported arch %q", raw.Arch)
	}
	m := &Model{Adj: raw.Adj}
	for k, dst := range map[string]any{"token_emb.weight": &m.TokenEmb, "cell_pos": &m.CellPos, "fc1.weight": &m.Fc1W, "fc1.bias": &m.Fc1B, "fc2.weight": &m.Fc2W, "fc2.bias": &m.Fc2B, "ln.weight": &m.LnW, "ln.bias": &m.LnB, "cand.weight": &m.CandW, "cand.bias": &m.CandB, "gate.weight": &m.GateW, "gate.bias": &m.GateB, "skip_h.weight": &m.SkipHW, "skip_h.bias": &m.SkipHB, "skip_m.weight": &m.SkipMW, "skip_m.bias": &m.SkipMB, "skip_u.weight": &m.SkipUW, "skip_u.bias": &m.SkipUB, "head_ln.weight": &m.HeadLnW, "head_ln.bias": &m.HeadLnB, "head.weight": &m.HeadW, "head.bias": &m.HeadB} {
		if err := dec(raw.Weights[k], dst, k); err != nil {
			return nil, nil, err
		}
	}
	m.Vocab = len(m.TokenEmb)
	m.NCells = len(m.CellPos)
	m.D = len(m.CellPos[0])
	m.Hid = len(m.Fc1B)
	m.Steps = 2
	if v, ok := raw.Config["steps"].(float64); ok {
		m.Steps = int(v)
	}
	if m.NCells != 128 || m.D != 128 {
		return nil, nil, fmt.Errorf("expected 128x128 state")
	}
	return m, raw.Cases, nil
}

func linear(x []float64, W [][]float64, b []float64) []float64 {
	out := make([]float64, len(W))
	for o := range W {
		s := b[o]
		for i := range x {
			s += W[o][i] * x[i]
		}
		out[o] = s
	}
	return out
}
func gelu(x float64) float64 { return 0.5 * x * (1 + math.Erf(x/math.Sqrt2)) }
func geluVec(x []float64) []float64 {
	out := make([]float64, len(x))
	for i, v := range x {
		out[i] = gelu(v)
	}
	return out
}
func sigmoid(x float64) float64 { return 1 / (1 + math.Exp(-x)) }
func layerNorm(x, w, b []float64) []float64 {
	n := float64(len(x))
	mean := 0.0
	for _, v := range x {
		mean += v
	}
	mean /= n
	varv := 0.0
	for _, v := range x {
		d := v - mean
		varv += d * d
	}
	varv /= n
	out := make([]float64, len(x))
	for i := range x {
		out[i] = (x[i]-mean)/math.Sqrt(varv+1e-5)*w[i] + b[i]
	}
	return out
}

func (m *Model) zeroState() [][]float64 {
	h := make([][]float64, m.NCells)
	for i := range h {
		h[i] = make([]float64, m.D)
	}
	return h
}

// ForwardWithState continues from an explicit fixed state; no KV/history is stored in the model.
func (m *Model) ForwardWithState(tokens []int, state [][]float64) ([][]float64, [][]float64, error) {
	if state == nil {
		state = m.zeroState()
	}
	if len(state) != m.NCells {
		return nil, nil, fmt.Errorf("bad state")
	}
	logits := make([][]float64, len(tokens))
	for t, tok := range tokens {
		if tok < 0 || tok >= m.Vocab {
			return nil, nil, fmt.Errorf("token out of range")
		}
		u := m.TokenEmb[tok]
		for s := 0; s < m.Steps; s++ {
			newH := make([][]float64, m.NCells)
			var wg sync.WaitGroup
			for i := 0; i < m.NCells; i++ {
				wg.Add(1)
				go func(i int) {
					defer wg.Done()
					msg := make([]float64, m.D)
					for _, j := range m.Adj[i] {
						for d := 0; d < m.D; d++ {
							msg[d] += state[j][d] / 7.0
						}
					}
					x := make([]float64, 0, 4*m.D)
					x = append(x, state[i]...)
					x = append(x, msg...)
					x = append(x, u...)
					x = append(x, m.CellPos[i]...)
					hidden := geluVec(linear(x, m.Fc1W, m.Fc1B))
					hidden = geluVec(linear(layerNorm(hidden, m.LnW, m.LnB), m.Fc2W, m.Fc2B))
					pre := linear(hidden, m.CandW, m.CandB)
					sh := linear(state[i], m.SkipHW, m.SkipHB)
					sm := linear(msg, m.SkipMW, m.SkipMB)
					su := linear(u, m.SkipUW, m.SkipUB)
					gate := linear(hidden, m.GateW, m.GateB)
					row := make([]float64, m.D)
					for d := 0; d < m.D; d++ {
						pre[d] += sh[d] + sm[d] + su[d]
						c := math.Tanh(pre[d])
						g := sigmoid(gate[d])
						row[d] = (1-g)*state[i][d] + g*c
					}
					newH[i] = row
				}(i)
			}
			wg.Wait()
			state = newH
		}
		pooled := make([]float64, m.D)
		for i := range state {
			for d := 0; d < m.D; d++ {
				pooled[d] += state[i][d] / float64(m.NCells)
			}
		}
		logits[t] = linear(layerNorm(pooled, m.HeadLnW, m.HeadLnB), m.HeadW, m.HeadB)
	}
	return logits, state, nil
}

func (m *Model) Forward(tokens []int) ([][]float64, [][]float64, error) {
	return m.ForwardWithState(tokens, nil)
}

func argmax(v []float64) int {
	best := 0
	for i := 1; i < len(v); i++ {
		if v[i] > v[best] {
			best = i
		}
	}
	return best
}

func (m *Model) Generate(prompt []byte, n int) ([]byte, error) {
	if len(prompt) == 0 {
		return nil, fmt.Errorf("empty prompt")
	}
	toks := make([]int, len(prompt))
	for i, b := range prompt {
		toks[i] = int(b)
	}
	logits, state, err := m.Forward(toks)
	if err != nil {
		return nil, err
	}
	out := append([]byte(nil), prompt...)
	for i := 0; i < n; i++ {
		nxt := argmax(logits[len(logits)-1])
		out = append(out, byte(nxt))
		logits, state, err = m.ForwardWithState([]int{nxt}, state)
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}
