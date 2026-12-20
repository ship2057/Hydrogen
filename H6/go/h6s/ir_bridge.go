package h6s

// Minimal bridge from a constrained H6-IR register subset to the H6-S reg task.
// H6-S native arithmetic is mod 16 and immediate; this bridge only accepts H6-IR
// programs whose intermediate values stay in 0..15, so H6-IR semantics and H6-S
// native semantics coincide. Unsupported/overflow programs abstain (error).
import (
	"fmt"
	h6ir "hydrogen/h6/ir"
)

type nativeInstr struct{ op, target, arg int }
type irInstr struct {
	op, a, b int
	value    int
}

type IRExecResult struct {
	Predicted int
	Reference int
	Match     bool
	Registers []int
	NativeOps int
	OutReg    int
}

var nativeOp = map[string]int{"set": 0, "add": 1, "xor": 2, "sub": 3}

func regIndex(name string) (int, bool) {
	if len(name) != 2 || name[0] != 'r' || name[1] < '0' || name[1] > '7' {
		return 0, false
	}
	return int(name[1] - '0'), true
}

func compileRegIR(p *h6ir.Program) (initNames []string, native []nativeInstr, irs []irInstr, out int, err error) {
	if len(p.Inputs) != 8 {
		return nil, nil, nil, 0, fmt.Errorf("H6-S reg subset requires exactly r0..r7 inputs")
	}
	for i, n := range p.Inputs {
		idx, ok := regIndex(n)
		if !ok || idx != i {
			return nil, nil, nil, 0, fmt.Errorf("inputs must be r0..r7 in order")
		}
	}
	initNames = append(initNames, p.Inputs...)
	consts := map[string]int{}
	haltSeen := false
	out = -1
	for i, ins := range p.Code {
		if haltSeen {
			return nil, nil, nil, 0, fmt.Errorf("instruction after halt at %d", i)
		}
		op, _ := ins["op"].(string)
		sw := func(k string) string { s, _ := ins[k].(string); return s }
		iv := func(k string) (int, bool) { v, ok := ins[k].(int64); return int(v), ok }
		switch op {
		case "const":
			dst, ok := regIndex(sw("dst"))
			if !ok {
				return nil, nil, nil, 0, fmt.Errorf("bad dst")
			}
			v, ok := iv("value")
			if !ok || v < 0 || v > 15 {
				return nil, nil, nil, 0, fmt.Errorf("const out of 0..15")
			}
			native = append(native, nativeInstr{0, dst, v})
			irs = append(irs, irInstr{op: 0, a: dst, value: v})
			consts[sw("dst")] = v
		case "copy":
			dstS, srcS := sw("dst"), sw("src")
			dst, ok := regIndex(dstS)
			if !ok {
				return nil, nil, nil, 0, fmt.Errorf("bad dst")
			}
			src, ok := regIndex(srcS)
			if !ok {
				return nil, nil, nil, 0, fmt.Errorf("bad src")
			}
			if dst == src {
				continue
			}
			v, ok := consts[srcS]
			if !ok {
				return nil, nil, nil, 0, fmt.Errorf("copy from non-constant register unsupported")
			}
			native = append(native, nativeInstr{0, dst, v})
			irs = append(irs, irInstr{op: 4, a: dst, b: src})
			consts[dstS] = v
		case "add", "sub", "xor":
			dstS, aS, bS := sw("dst"), sw("a"), sw("b")
			dst, ok := regIndex(dstS)
			if !ok {
				return nil, nil, nil, 0, fmt.Errorf("bad dst")
			}
			aidx, ok := regIndex(aS)
			if !ok {
				return nil, nil, nil, 0, fmt.Errorf("bad a")
			}
			bidx, ok := regIndex(bS)
			if !ok {
				return nil, nil, nil, 0, fmt.Errorf("bad b")
			}
			bv, bConst := consts[bS]
			av, aConst := consts[aS]
			var code int
			switch op {
			case "add":
				code = 1
			case "sub":
				code = 3
			case "xor":
				code = 2
			}
			if aConst && bConst {
				var r int
				switch op {
				case "add":
					r = av + bv
				case "sub":
					r = av - bv
				case "xor":
					r = av ^ bv
				}
				if r < 0 || r > 15 {
					return nil, nil, nil, 0, fmt.Errorf("overflow in constant fold")
				}
				native = append(native, nativeInstr{0, dst, r})
				irs = append(irs, irInstr{op: 0, a: dst, value: r})
				consts[dstS] = r
			} else if dst == aidx && bConst {
				delete(consts, dstS)
				native = append(native, nativeInstr{code, dst, bv})
				irs = append(irs, irInstr{op: code, a: dst, b: bidx})
			} else {
				return nil, nil, nil, 0, fmt.Errorf("H6-S reg subset supports only const, const-copy, and dst=dst op const")
			}
		case "halt":
			idx, ok := regIndex(sw("reg"))
			if !ok {
				return nil, nil, nil, 0, fmt.Errorf("bad halt reg")
			}
			out = idx
			haltSeen = true
		default:
			return nil, nil, nil, 0, fmt.Errorf("op %s not in H6-S reg subset", op)
		}
	}
	if out < 0 {
		return nil, nil, nil, 0, fmt.Errorf("program must end with halt")
	}
	return initNames, native, irs, out, nil
}

// reference executes H6-IR integer semantics and rejects values outside 0..15.
func referenceRegIR(init []int, irs []irInstr, out int) ([]int, error) {
	reg := append([]int(nil), init...)
	for _, in := range irs {
		switch in.op {
		case 0:
			reg[in.a] = in.value
		case 4:
			reg[in.a] = reg[in.b]
		case 1:
			reg[in.a] = reg[in.a] + reg[in.b]
		case 3:
			reg[in.a] = reg[in.a] - reg[in.b]
		case 2:
			reg[in.a] = reg[in.a] ^ reg[in.b]
		default:
			return nil, fmt.Errorf("bad ref op")
		}
		if reg[in.a] < 0 || reg[in.a] > 15 {
			return nil, fmt.Errorf("H6-IR value outside 0..15; H6-S mod-16 semantics would differ")
		}
	}
	return reg, nil
}

func (m *RegModel) ExecuteRegIR(p *h6ir.Program, inputs map[string]int) (*IRExecResult, error) {
	_, native, irs, out, err := compileRegIR(p)
	if err != nil {
		return nil, err
	}
	init := make([]int, 8)
	for i, n := range p.Inputs {
		v, ok := inputs[n]
		if !ok {
			return nil, fmt.Errorf("missing input %s", n)
		}
		if v < 0 || v > 15 {
			return nil, fmt.Errorf("input out of 0..15")
		}
		init[i] = v
	}
	// exact H6-IR reference (integer semantics, no overflow allowed)
	ref, err := referenceRegIR(init, irs, out)
	if err != nil {
		return nil, err
	}
	// H6-S learned execution on the same program, lowered to native immediate ops.
	_, pred, _, err := m.ForwardRegState(init, func() [][3]int {
		r := make([][3]int, len(native))
		for i, n := range native {
			r[i] = [3]int{n.op, n.target, n.arg}
		}
		return r
	}())
	if err != nil {
		return nil, err
	}
	return &IRExecResult{Predicted: pred[out], Reference: ref[out], Match: pred[out] == ref[out], Registers: pred, NativeOps: len(native), OutReg: out}, nil
}
