package h6s

// H6-R static specializer for H6-IR loops with constant control.
// H6-R resolves control flow/constant indices; H6-S executes the data operations.
// Only H6-IR programs whose dynamic register values stay in 0..15 are accepted,
// because H6-S native arithmetic is mod 16. Unsupported/overflow -> error.
import (
	"fmt"
	h6ir "hydrogen/h6/ir"
)

func (m *RegModel) ExecuteRegIRLoop(p *h6ir.Program, inputs map[string]int) (*IRExecResult, error) {
	if len(p.Inputs) != 8 {
		return nil, fmt.Errorf("H6-S reg subset requires r0..r7")
	}
	for i, n := range p.Inputs {
		idx, ok := regIndex(n)
		if !ok || idx != i {
			return nil, fmt.Errorf("inputs must be r0..r7")
		}
	}
	init := make([]int, 8)
	consts := map[string]int{}
	refInit := map[string]any{}
	for i, n := range p.Inputs {
		v, ok := inputs[n]
		if !ok {
			return nil, fmt.Errorf("missing input %s", n)
		}
		if v < 0 || v > 15 {
			return nil, fmt.Errorf("input out of 0..15")
		}
		init[i] = v
		consts[n] = v
		refInit[n] = int64(v)
	}
	native := []nativeInstr{}
	pc := 0
	steps := 0
	out := -1
	controlOnly := 0
	addOp := func(dst int, a string, b string, code int, name string) error {
		bv, ok := consts[b]
		if !ok || a != fmt.Sprintf("r%d", dst) {
			return fmt.Errorf("%s requires dst=a and known constant b", name)
		}
		native = append(native, nativeInstr{code, dst, bv})
		if dv, known := consts[fmt.Sprintf("r%d", dst)]; known {
			var r int
			switch code {
			case 1:
				r = dv + bv
			case 3:
				r = dv - bv
			case 2:
				r = dv ^ bv
			}
			if r < 0 || r > 15 {
				return fmt.Errorf("overflow in %s", name)
			}
			consts[fmt.Sprintf("r%d", dst)] = r
		}
		return nil
	}
	for steps < 100000 {
		if pc < 0 || pc >= len(p.Code) {
			return nil, fmt.Errorf("pc out of range")
		}
		ins := p.Code[pc]
		pc++
		steps++
		op, _ := ins["op"].(string)
		sw := func(k string) string { s, _ := ins[k].(string); return s }
		iv := func(k string) (int, bool) { v, ok := ins[k].(int64); return int(v), ok }
		switch op {
		case "const":
			dst, ok := regIndex(sw("dst"))
			if !ok {
				return nil, fmt.Errorf("bad dst")
			}
			v, ok := iv("value")
			if !ok || v < 0 || v > 15 {
				return nil, fmt.Errorf("const out of 0..15")
			}
			native = append(native, nativeInstr{0, dst, v})
			consts[sw("dst")] = v
		case "copy":
			dstS, srcS := sw("dst"), sw("src")
			dst, ok := regIndex(dstS)
			if !ok {
				return nil, fmt.Errorf("bad dst")
			}
			src, ok := regIndex(srcS)
			if !ok {
				return nil, fmt.Errorf("bad src")
			}
			if dst == src {
				continue
			}
			v, ok := consts[srcS]
			if !ok {
				return nil, fmt.Errorf("copy from non-constant unsupported")
			}
			native = append(native, nativeInstr{0, dst, v})
			consts[dstS] = v
		case "add", "sub", "xor":
			dst, ok := regIndex(sw("dst"))
			if !ok {
				return nil, fmt.Errorf("bad dst")
			}
			code := 1
			if op == "sub" {
				code = 3
			} else if op == "xor" {
				code = 2
			}
			if err := addOp(dst, sw("a"), sw("b"), code, op); err != nil {
				return nil, err
			}
		case "lt", "le", "gt", "ge", "eq", "ne":
			a, oka := consts[sw("a")]
			b, okb := consts[sw("b")]
			if !oka || !okb {
				return nil, fmt.Errorf("%s requires constant operands for static control", op)
			}
			var r bool
			switch op {
			case "lt":
				r = a < b
			case "le":
				r = a <= b
			case "gt":
				r = a > b
			case "ge":
				r = a >= b
			case "eq":
				r = a == b
			case "ne":
				r = a != b
			}
			if r {
				consts[sw("dst")] = 1
			} else {
				consts[sw("dst")] = 0
			}
			controlOnly++
		case "jmp":
			t, _ := iv("target")
			pc = t
			controlOnly++
		case "jz", "jnz":
			c, ok := consts[sw("cond")]
			if !ok {
				return nil, fmt.Errorf("%s requires constant cond for static control", op)
			}
			cb := c != 0
			t, _ := iv("target")
			if (op == "jz" && !cb) || (op == "jnz" && cb) {
				pc = t
			}
			controlOnly++
		case "halt":
			idx, ok := regIndex(sw("reg"))
			if !ok {
				return nil, fmt.Errorf("bad halt reg")
			}
			out = idx
			goto done
		default:
			return nil, fmt.Errorf("H6-R loop bridge does not support op %s", op)
		}
	}
	return nil, fmt.Errorf("loop bridge step limit")
done:
	if out < 0 {
		return nil, fmt.Errorf("missing halt")
	}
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
	refMachine, err := h6ir.NewMachine(p, refInit, nil, 100000)
	if err != nil {
		return nil, err
	}
	refRes := refMachine.Run()
	if refRes.Status != "halted" {
		return nil, fmt.Errorf("reference did not halt: %s", refRes.Status)
	}
	refRegs := make([]int, 8)
	for i := 0; i < 8; i++ {
		raw, ok := refRes.Regs[fmt.Sprintf("r%d", i)]
		if !ok {
			return nil, fmt.Errorf("reference register missing")
		}
		v, isInt := raw.(int64)
		if !isInt {
			// Control booleans are compile-time only in the H6-S native program; they are not data registers.
			if _, isBool := raw.(bool); isBool {
				refRegs[i] = 0
				continue
			}
			return nil, fmt.Errorf("unsupported reference register type")
		}
		if v < 0 || v > 15 {
			return nil, fmt.Errorf("H6-IR value outside 0..15; H6-S mod-16 semantics differ")
		}
		refRegs[i] = int(v)
	}
	if _, isInt := refRes.Regs[fmt.Sprintf("r%d", out)].(int64); !isInt {
		return nil, fmt.Errorf("halt register must be int in 0..15")
	}
	return &IRExecResult{Predicted: pred[out], Reference: refRegs[out], Match: pred[out] == refRegs[out], Registers: pred, NativeOps: len(native), OutReg: out}, nil
}
