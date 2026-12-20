package h6s

// StackModel is the pure-Go inference path for the H6-S IR stack task.
// It mirrors h6s_core.H6S.forward_ir: 4 stack cells at Q7 addresses
// 104,105,107,111 (induced P4 in Q3; local 0 = top), 7-neighbour mean over
// the true hypercube, no attention / no KV / no Python at runtime.
// Weights are exported by H6/s/export_h6s_stack.py from a trained checkpoint.

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
)

// IR op ids, matching h6s_core.IR_OPS.
const (
	IROpPush = 0
	IROpPop  = 1
	IROpAdd  = 2
	IROpSub  = 3
	IROpXor  = 4
	IROpDup  = 5
	IROpSwap = 6
)

const (
	stackCells = 4
	stackDim   = 128
	stackVocab = 16
	irTaskID   = 2
)

type StackModel struct {
	Arch       string
	Config     map[string]any
	INbr       [][]int
	IRAddrs    []int
	IROps      []string
	IrOpEmb    [][]float64
	IrArgEmb   [][]float64
	Task       [][]float64
	CellType   [][]float64
	StackPos   [][]float64
	IrInW      [][]float64
	IrInB      []float64
	IrIn2W     [][]float64
	IrIn2B     []float64
	Fc1W       [][]float64
	Fc1B       []float64
	Fc2W       [][]float64
	Fc2B       []float64
	LnW        []float64
	LnB        []float64
	CandW      [][]float64
	CandB      []float64
	GateW      [][]float64
	GateB      []float64
	SkipHW     [][]float64
	SkipHB     []float64
	SkipMW     [][]float64
	SkipMB     []float64
	SkipUW     [][]float64
	SkipUB     []float64
	StackHeadW [][]float64
	StackHeadB []float64
}

type stackModelJSON struct {
	Arch    string                     `json:"arch"`
	Config  map[string]any             `json:"config"`
	Weights map[string]json.RawMessage `json:"weights"`
	INbr    [][]int                    `json:"i_nbr"`
	IRAddrs []int                      `json:"ir_addrs"`
	IROps   []string                   `json:"ir_ops"`
	Cases   []StackCase                `json:"cases"`
}

// StackCase is one PyTorch forward_ir parity case.
type StackCase struct {
	Case      int         `json:"case"`
	Name      string      `json:"name"`
	Program   [][]any     `json:"program"`
	OpNames   []string    `json:"op_names"`
	Ops       []int       `json:"ops"`
	Args      []int       `json:"args"`
	Length    int         `json:"length"`
	Logits    [][]float64 `json:"logits"`
	Argmax    []int       `json:"argmax"`
	State     [][]float64 `json:"state"`
	Reference []int       `json:"reference"`
	Verified  bool        `json:"verified"`
}

func stackDecodeWeight(raw json.RawMessage, dst any, name string) error {
	if err := json.Unmarshal(raw, dst); err != nil {
		return fmt.Errorf("weight %s: %w", name, err)
	}
	return nil
}

func LoadStackModel(path string) (*StackModel, []StackCase, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, err
	}
	var raw stackModelJSON
	if err := json.Unmarshal(b, &raw); err != nil {
		return nil, nil, err
	}
	m := &StackModel{
		Arch: raw.Arch, Config: raw.Config, INbr: raw.INbr,
		IRAddrs: raw.IRAddrs, IROps: raw.IROps,
	}
	w := raw.Weights
	load := func(key string, dst any) error {
		msg, ok := w[key]
		if !ok {
			return fmt.Errorf("missing weight %s", key)
		}
		return stackDecodeWeight(msg, dst, key)
	}
	loaders := []struct {
		key string
		dst any
	}{
		{"ir_op_emb.weight", &m.IrOpEmb},
		{"ir_arg_emb.weight", &m.IrArgEmb},
		{"ir_in.0.weight", &m.IrInW},
		{"ir_in.0.bias", &m.IrInB},
		{"ir_in.2.weight", &m.IrIn2W},
		{"ir_in.2.bias", &m.IrIn2B},
		{"task_emb.weight", &m.Task},
		{"cell_type_emb", &m.CellType},
		{"stack_pos", &m.StackPos},
		{"stack_head.weight", &m.StackHeadW},
		{"stack_head.bias", &m.StackHeadB},
		{"fc1.weight", &m.Fc1W},
		{"fc1.bias", &m.Fc1B},
		{"fc2.weight", &m.Fc2W},
		{"fc2.bias", &m.Fc2B},
		{"ln.weight", &m.LnW},
		{"ln.bias", &m.LnB},
		{"cand.weight", &m.CandW},
		{"cand.bias", &m.CandB},
		{"gate.weight", &m.GateW},
		{"gate.bias", &m.GateB},
		{"skip_h.weight", &m.SkipHW},
		{"skip_h.bias", &m.SkipHB},
		{"skip_m.weight", &m.SkipMW},
		{"skip_m.bias", &m.SkipMB},
		{"skip_u.weight", &m.SkipUW},
		{"skip_u.bias", &m.SkipUB},
	}
	for _, l := range loaders {
		if err := load(l.key, l.dst); err != nil {
			return nil, nil, err
		}
	}
	return m, raw.Cases, nil
}

func stackLinear(x []float64, W [][]float64, b []float64) []float64 {
	out := make([]float64, len(W))
	for o := range W {
		s := b[o]
		row := W[o]
		for i := range x {
			s += row[i] * x[i]
		}
		out[o] = s
	}
	return out
}

func stackGelu(x float64) float64 {
	return 0.5 * x * (1 + math.Erf(x/math.Sqrt2))
}

func stackGeluVec(x []float64) []float64 {
	y := make([]float64, len(x))
	for i, v := range x {
		y[i] = stackGelu(v)
	}
	return y
}

func stackSigmoid(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

func stackLayerNorm(x, w, b []float64) []float64 {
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

func stackArgmax(v []float64) int {
	best := 0
	for i := 1; i < len(v); i++ {
		if v[i] > v[best] {
			best = i
		}
	}
	return best
}

// ForwardIR returns stack logits [4][16] and per-cell argmax for one IR program.
// ops uses h6s_core.IR_OPS ids (push=0, pop=1, add=2, sub=3, xor=4, dup=5, swap=6);
// args is the immediate operand per instruction.
func (m *StackModel) ForwardIR(ops, args []int) ([][]float64, []int, error) {
	logits, arg, _, err := m.ForwardIRState(ops, args)
	return logits, arg, err
}

// ForwardIRState runs forward_ir from the zero stack state and also returns the
// 4x128 final cell state (local 0 = top of stack).
func (m *StackModel) ForwardIRState(ops, args []int) ([][]float64, []int, [][]float64, error) {
	if len(ops) != len(args) {
		return nil, nil, nil, fmt.Errorf("ops/args length mismatch: %d vs %d", len(ops), len(args))
	}
	if len(m.INbr) != stackCells {
		return nil, nil, nil, fmt.Errorf("i_nbr shape: got %d rows, want %d", len(m.INbr), stackCells)
	}
	if len(m.CellType) <= 3 || len(m.StackPos) != stackCells {
		return nil, nil, nil, fmt.Errorf("cell_type_emb/stack_pos shape mismatch")
	}
	if len(m.Task) <= irTaskID {
		return nil, nil, nil, fmt.Errorf("task_emb missing ir task row")
	}
	h := make([][]float64, stackCells)
	e := make([][]float64, stackCells)
	for i := 0; i < stackCells; i++ {
		h[i] = make([]float64, stackDim)
		e[i] = make([]float64, stackDim)
		for d := 0; d < stackDim; d++ {
			e[i][d] = m.CellType[3][d] + m.StackPos[i][d]
		}
	}
	for t := range ops {
		o, a := ops[t], args[t]
		if o < 0 || o >= len(m.IrOpEmb) {
			return nil, nil, nil, fmt.Errorf("instruction %d: op %d out of range", t, o)
		}
		if a < 0 || a >= len(m.IrArgEmb) {
			return nil, nil, nil, fmt.Errorf("instruction %d: arg %d out of range", t, a)
		}
		emb := make([]float64, 0, 2*stackDim)
		emb = append(emb, m.IrOpEmb[o]...)
		emb = append(emb, m.IrArgEmb[a]...)
		u := stackLinear(stackGeluVec(stackLinear(emb, m.IrInW, m.IrInB)), m.IrIn2W, m.IrIn2B)
		for d := 0; d < stackDim; d++ {
			u[d] += m.Task[irTaskID][d]
		}
		h = m.stepIR(h, u, e)
	}
	logits := make([][]float64, stackCells)
	arg := make([]int, stackCells)
	for i := 0; i < stackCells; i++ {
		logits[i] = stackLinear(h[i], m.StackHeadW, m.StackHeadB)
		arg[i] = stackArgmax(logits[i])
	}
	return logits, arg, h, nil
}

func (m *StackModel) stepIR(h [][]float64, u []float64, e [][]float64) [][]float64 {
	n := stackCells
	// Mean over the 7 true Q7 neighbours; inactive neighbours contribute zero
	// state but still count in the denominator (i_nbr entry == n means zero row).
	msg := make([][]float64, n)
	for i := 0; i < n; i++ {
		msg[i] = make([]float64, stackDim)
		for _, j := range m.INbr[i] {
			if j < 0 || j >= n {
				continue
			}
			for d := 0; d < stackDim; d++ {
				msg[i][d] += h[j][d] / 7.0
			}
		}
	}
	newH := make([][]float64, n)
	for i := 0; i < n; i++ {
		x := make([]float64, 0, 4*stackDim+4)
		x = append(x, h[i]...)
		x = append(x, msg[i]...)
		x = append(x, u...)
		x = append(x, e[i]...)
		x = append(x, 0, 0, 0, 0) // IR flags are always zero
		hidden := stackGeluVec(stackLinear(x, m.Fc1W, m.Fc1B))
		hidden = stackGeluVec(stackLinear(stackLayerNorm(hidden, m.LnW, m.LnB), m.Fc2W, m.Fc2B))
		pre := stackLinear(hidden, m.CandW, m.CandB)
		sh := stackLinear(h[i], m.SkipHW, m.SkipHB)
		sm := stackLinear(msg[i], m.SkipMW, m.SkipMB)
		su := stackLinear(u, m.SkipUW, m.SkipUB)
		gate := stackLinear(hidden, m.GateW, m.GateB)
		row := make([]float64, stackDim)
		for d := 0; d < stackDim; d++ {
			pre[d] += sh[d] + sm[d] + su[d]
			cand := math.Tanh(pre[d])
			g := stackSigmoid(gate[d])
			row[d] = (1-g)*h[i][d] + g*cand
		}
		newH[i] = row
	}
	return newH
}
