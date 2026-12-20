package h6s

// RegModel is the pure-Go inference path for the H6-S register task.
// It mirrors h6s_core.H6S.forward_reg with no torch/attention/KV.
// Weights are exported by H6/s/export_h6s_go.py from a trained checkpoint.

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
)

type RegModel struct {
	Arch     string
	Config   map[string]any
	RNbr     [][]int
	RegAddrs []int
	CellType [][]float64
	Task     [][]float64
	Rop      [][]float64
	Reg      [][]float64
	Arg      [][]float64
	RegVal   [][]float64
	InstW    [][]float64
	InstB    []float64
	Inst2W   [][]float64
	Inst2B   []float64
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
	RegHeadW [][]float64
	RegHeadB []float64
}

type regModelJSON struct {
	Arch     string                     `json:"arch"`
	Config   map[string]any             `json:"config"`
	Weights  map[string]json.RawMessage `json:"weights"`
	RNbr     [][]int                    `json:"r_nbr"`
	RegAddrs []int                      `json:"reg_addrs"`
	Cases    []RegCase                  `json:"cases"`
}

type RegCase struct {
	Case         int              `json:"case"`
	Init         []int            `json:"init"`
	Program      [][3]int         `json:"program"`
	Length       int              `json:"length"`
	Logits       [][]float64      `json:"logits"`
	Argmax       []int            `json:"argmax"`
	State        [][]float64      `json:"state"`
	Continuation *RegContinuation `json:"continuation"`
}

type RegContinuation struct {
	Program [][3]int    `json:"program"`
	Logits  [][]float64 `json:"logits"`
	Argmax  []int       `json:"argmax"`
	State   [][]float64 `json:"state"`
}

func decodeWeight(raw json.RawMessage, dst any, name string) error {
	if err := json.Unmarshal(raw, dst); err != nil {
		return fmt.Errorf("weight %s: %w", name, err)
	}
	return nil
}

func LoadRegModel(path string) (*RegModel, []RegCase, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, err
	}
	var raw regModelJSON
	if err := json.Unmarshal(b, &raw); err != nil {
		return nil, nil, err
	}
	m := &RegModel{Arch: raw.Arch, Config: raw.Config, RNbr: raw.RNbr, RegAddrs: raw.RegAddrs}
	w := raw.Weights
	if err := decodeWeight(w["cell_type_emb"], &m.CellType, "cell_type_emb"); err != nil {
		return nil, nil, err
	}
	if err := decodeWeight(w["task_emb.weight"], &m.Task, "task_emb"); err != nil {
		return nil, nil, err
	}
	if err := decodeWeight(w["rop_emb.weight"], &m.Rop, "rop_emb"); err != nil {
		return nil, nil, err
	}
	if err := decodeWeight(w["reg_emb.weight"], &m.Reg, "reg_emb"); err != nil {
		return nil, nil, err
	}
	if err := decodeWeight(w["arg_emb.weight"], &m.Arg, "arg_emb"); err != nil {
		return nil, nil, err
	}
	if err := decodeWeight(w["reg_val_emb.weight"], &m.RegVal, "reg_val_emb"); err != nil {
		return nil, nil, err
	}
	if err := decodeWeight(w["inst_in.0.weight"], &m.InstW, "inst_in.0.weight"); err != nil {
		return nil, nil, err
	}
	if err := decodeWeight(w["inst_in.0.bias"], &m.InstB, "inst_in.0.bias"); err != nil {
		return nil, nil, err
	}
	if err := decodeWeight(w["inst_in.2.weight"], &m.Inst2W, "inst_in.2.weight"); err != nil {
		return nil, nil, err
	}
	if err := decodeWeight(w["inst_in.2.bias"], &m.Inst2B, "inst_in.2.bias"); err != nil {
		return nil, nil, err
	}
	if err := decodeWeight(w["fc1.weight"], &m.Fc1W, "fc1.weight"); err != nil {
		return nil, nil, err
	}
	if err := decodeWeight(w["fc1.bias"], &m.Fc1B, "fc1.bias"); err != nil {
		return nil, nil, err
	}
	if err := decodeWeight(w["fc2.weight"], &m.Fc2W, "fc2.weight"); err != nil {
		return nil, nil, err
	}
	if err := decodeWeight(w["fc2.bias"], &m.Fc2B, "fc2.bias"); err != nil {
		return nil, nil, err
	}
	if err := decodeWeight(w["ln.weight"], &m.LnW, "ln.weight"); err != nil {
		return nil, nil, err
	}
	if err := decodeWeight(w["ln.bias"], &m.LnB, "ln.bias"); err != nil {
		return nil, nil, err
	}
	if err := decodeWeight(w["cand.weight"], &m.CandW, "cand.weight"); err != nil {
		return nil, nil, err
	}
	if err := decodeWeight(w["cand.bias"], &m.CandB, "cand.bias"); err != nil {
		return nil, nil, err
	}
	if err := decodeWeight(w["gate.weight"], &m.GateW, "gate.weight"); err != nil {
		return nil, nil, err
	}
	if err := decodeWeight(w["gate.bias"], &m.GateB, "gate.bias"); err != nil {
		return nil, nil, err
	}
	if err := decodeWeight(w["skip_h.weight"], &m.SkipHW, "skip_h.weight"); err != nil {
		return nil, nil, err
	}
	if err := decodeWeight(w["skip_h.bias"], &m.SkipHB, "skip_h.bias"); err != nil {
		return nil, nil, err
	}
	if err := decodeWeight(w["skip_m.weight"], &m.SkipMW, "skip_m.weight"); err != nil {
		return nil, nil, err
	}
	if err := decodeWeight(w["skip_m.bias"], &m.SkipMB, "skip_m.bias"); err != nil {
		return nil, nil, err
	}
	if err := decodeWeight(w["skip_u.weight"], &m.SkipUW, "skip_u.weight"); err != nil {
		return nil, nil, err
	}
	if err := decodeWeight(w["skip_u.bias"], &m.SkipUB, "skip_u.bias"); err != nil {
		return nil, nil, err
	}
	if err := decodeWeight(w["reg_head.weight"], &m.RegHeadW, "reg_head.weight"); err != nil {
		return nil, nil, err
	}
	if err := decodeWeight(w["reg_head.bias"], &m.RegHeadB, "reg_head.bias"); err != nil {
		return nil, nil, err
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
	y := make([]float64, len(x))
	for i, v := range x {
		y[i] = gelu(v)
	}
	return y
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
func argmax(v []float64) int {
	best := 0
	for i := 1; i < len(v); i++ {
		if v[i] > v[best] {
			best = i
		}
	}
	return best
}

// ForwardReg returns logits [8][16] and argmax per register for one program.
func (m *RegModel) ForwardReg(init []int, prog [][3]int) ([][]float64, []int, error) {
	logits, arg, _, err := m.ForwardRegState(init, prog)
	return logits, arg, err
}

func (m *RegModel) ForwardRegState(init []int, prog [][3]int) ([][]float64, []int, [][]float64, error) {
	if len(m.RNbr) != 8 {
		return nil, nil, nil, fmt.Errorf("r_nbr shape")
	}
	if len(init) != 8 {
		return nil, nil, nil, fmt.Errorf("init must be 8 values")
	}
	h := make([][]float64, 8)
	for i := 0; i < 8; i++ {
		if init[i] < 0 || init[i] >= len(m.RegVal) {
			return nil, nil, nil, fmt.Errorf("init[%d] out of range", i)
		}
		h[i] = append([]float64(nil), m.RegVal[init[i]]...)
	}
	return m.forwardRegH(h, prog)
}

func (m *RegModel) ForwardRegStateFrom(state [][]float64, prog [][3]int) ([][]float64, []int, [][]float64, error) {
	if len(state) != 8 {
		return nil, nil, nil, fmt.Errorf("state must be 8x128")
	}
	h := make([][]float64, 8)
	for i := range state {
		if len(state[i]) != 128 {
			return nil, nil, nil, fmt.Errorf("state[%d] must be 128", i)
		}
		h[i] = append([]float64(nil), state[i]...)
	}
	return m.forwardRegH(h, prog)
}

func (m *RegModel) forwardRegH(h [][]float64, prog [][3]int) ([][]float64, []int, [][]float64, error) {
	e := append([]float64(nil), m.CellType[2]...)
	for t, ins := range prog {
		op, target, arg := ins[0], ins[1], ins[2]
		if op < 0 || op >= len(m.Rop) || target < 0 || target >= 8 || arg < 0 || arg >= len(m.Arg) {
			return nil, nil, nil, fmt.Errorf("bad instruction %d", t)
		}
		emb := make([]float64, 0, 384)
		emb = append(emb, m.Rop[op]...)
		emb = append(emb, m.Reg[target]...)
		emb = append(emb, m.Arg[arg]...)
		u := linear(geluVec(linear(emb, m.InstW, m.InstB)), m.Inst2W, m.Inst2B)
		for i := range u {
			u[i] += m.Task[1][i]
		}
		flags := make([][]float64, 8)
		for i := range flags {
			flags[i] = make([]float64, 4)
		}
		flags[target][0] = 1
		h = m.step(h, u, e, flags)
	}
	logits := make([][]float64, 8)
	for i := 0; i < 8; i++ {
		logits[i] = linear(h[i], m.RegHeadW, m.RegHeadB)
	}
	arg := make([]int, 8)
	for i := range logits {
		arg[i] = argmax(logits[i])
	}
	return logits, arg, h, nil
}

func (m *RegModel) step(h [][]float64, u, e []float64, flags [][]float64) [][]float64 {
	n := 8
	msg := make([][]float64, n)
	for i := 0; i < n; i++ {
		msg[i] = make([]float64, 128)
	}
	for i := 0; i < n; i++ {
		for _, j := range m.RNbr[i] {
			if j >= 0 && j < n {
				for d := 0; d < 128; d++ {
					msg[i][d] += h[j][d] / 7.0
				}
			}
		}
	}
	newH := make([][]float64, n)
	for i := 0; i < n; i++ {
		x := make([]float64, 0, 516)
		x = append(x, h[i]...)
		x = append(x, msg[i]...)
		x = append(x, u...)
		x = append(x, e...)
		x = append(x, flags[i]...)
		hidden := geluVec(linear(x, m.Fc1W, m.Fc1B))
		hidden = geluVec(linear(layerNorm(hidden, m.LnW, m.LnB), m.Fc2W, m.Fc2B))
		pre := linear(hidden, m.CandW, m.CandB)
		sh := linear(h[i], m.SkipHW, m.SkipHB)
		sm := linear(msg[i], m.SkipMW, m.SkipMB)
		su := linear(u, m.SkipUW, m.SkipUB)
		gate := linear(hidden, m.GateW, m.GateB)
		row := make([]float64, 128)
		for d := 0; d < 128; d++ {
			pre[d] = pre[d] + sh[d] + sm[d] + su[d]
			cand := math.Tanh(pre[d])
			g := sigmoid(gate[d])
			row[d] = (1-g)*h[i][d] + g*cand
		}
		newH[i] = row
	}
	return newH
}
