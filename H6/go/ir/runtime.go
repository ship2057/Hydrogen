package ir

import (
	"errors"
	"fmt"
	"reflect"
)

var ErrBlocked = errors.New("blocked on recv")

type Machine struct {
	Program  *Program
	Inputs   map[string]any
	Bus      Bus
	MaxSteps int
	Regs     map[string]any
	Stack    []any
	Heap     map[string]any
	PC       int
	Steps    int
	Status   string
	Output   any
	Emitted  []any
}

type Result struct {
	Status  string
	Output  any
	Emitted []any
	Regs    map[string]any
	Stack   []any
	Heap    map[string]any
	Steps   int
	PC      int
}

func NewMachine(p *Program, inputs map[string]any, bus Bus, maxSteps int) (*Machine, error) {
	if maxSteps <= 0 {
		maxSteps = 10000
	}
	m := &Machine{Program: p, Inputs: inputs, Bus: bus, MaxSteps: maxSteps, Regs: map[string]any{}, Heap: map[string]any{}, Status: "ready"}
	for _, name := range p.Inputs {
		v, ok := inputs[name]
		if !ok {
			return nil, fmt.Errorf("missing input %s", name)
		}
		if !isScalar(v) {
			return nil, fmt.Errorf("input %s must be scalar", name)
		}
		m.Regs[name] = v
	}
	for k := range inputs {
		found := false
		for _, n := range p.Inputs {
			if k == n {
				found = true
			}
		}
		if !found {
			return nil, fmt.Errorf("unexpected input %s", k)
		}
	}
	return m, nil
}

func (m *Machine) reg(name string) (any, error) {
	v, ok := m.Regs[name]
	if !ok {
		return nil, fmt.Errorf("undefined register %s", name)
	}
	return v, nil
}
func (m *Machine) set(name string, v any) error {
	if !isScalar(v) {
		return fmt.Errorf("register %s must be scalar", name)
	}
	m.Regs[name] = v
	return nil
}
func toInt(v any, who string) (int64, error) {
	i, ok := v.(int64)
	if !ok {
		return 0, fmt.Errorf("%s expects int, got %T", who, v)
	}
	return i, nil
}
func toBool(v any, who string) (bool, error) {
	b, ok := v.(bool)
	if !ok {
		return false, fmt.Errorf("%s expects bool, got %T", who, v)
	}
	return b, nil
}
func heapKey(base, idx any) (string, error) {
	b, err := toInt(base, "heap base")
	if err != nil {
		return "", err
	}
	i, err := toInt(idx, "heap index")
	if err != nil {
		return "", err
	}
	return fmt.Sprintf("%d:%d", b, i), nil
}
func scalarEqual(a, b any) bool {
	if reflect.TypeOf(a) != reflect.TypeOf(b) {
		return false
	}
	return a == b
}

func (m *Machine) Result() Result {
	return Result{Status: m.Status, Output: m.Output, Emitted: m.Emitted, Regs: m.Regs, Stack: m.Stack, Heap: m.Heap, Steps: m.Steps, PC: m.PC}
}

func (m *Machine) Run() Result {
	for m.Status == "ready" && m.Steps < m.MaxSteps {
		if err := m.Step(); err != nil {
			if errors.Is(err, ErrBlocked) {
				break
			}
			m.Status = "error"
			break
		}
	}
	if m.Status == "ready" && m.Steps >= m.MaxSteps {
		m.Status = "step_limit"
	}
	return m.Result()
}

func (m *Machine) Step() error {
	if m.Status != "ready" {
		return nil
	}
	if m.Steps >= m.MaxSteps {
		m.Status = "step_limit"
		return nil
	}
	if m.PC < 0 || m.PC >= len(m.Program.Code) {
		return fmt.Errorf("pc out of range")
	}
	ins := m.Program.Code[m.PC]
	op, _ := ins["op"].(string)
	before := m.PC
	m.PC++
	m.Steps++
	err := m.exec(ins, op)
	if errors.Is(err, ErrBlocked) {
		m.PC = before
		m.Steps--
		m.Status = "blocked"
		return err
	}
	if err != nil {
		m.Status = "error"
		return err
	}
	return nil
}

func (m *Machine) exec(ins map[string]any, op string) error {
	get := func(k string) (any, error) { s, _ := ins[k].(string); return m.reg(s) }
	regName := func(k string) string { s, _ := ins[k].(string); return s }
	switch op {
	case "const":
		return m.set(regName("dst"), ins["value"])
	case "copy":
		v, err := get("src")
		if err != nil {
			return err
		}
		return m.set(regName("dst"), v)
	case "load":
		b, err := get("base")
		if err != nil {
			return err
		}
		i, err := get("index")
		if err != nil {
			return err
		}
		k, err := heapKey(b, i)
		if err != nil {
			return err
		}
		v, ok := m.Heap[k]
		if !ok {
			v = int64(0)
		}
		return m.set(regName("dst"), v)
	case "store":
		b, err := get("base")
		if err != nil {
			return err
		}
		i, err := get("index")
		if err != nil {
			return err
		}
		k, err := heapKey(b, i)
		if err != nil {
			return err
		}
		v, err := get("src")
		if err != nil {
			return err
		}
		m.Heap[k] = v
		return nil
	case "add", "sub", "mul", "xor":
		a, err := get("a")
		if err != nil {
			return err
		}
		b, err := get("b")
		if err != nil {
			return err
		}
		ai, err := toInt(a, op)
		if err != nil {
			return err
		}
		bi, err := toInt(b, op)
		if err != nil {
			return err
		}
		var r int64
		switch op {
		case "add":
			r = ai + bi
		case "sub":
			r = ai - bi
		case "mul":
			r = ai * bi
		case "xor":
			r = ai ^ bi
		}
		return m.set(regName("dst"), r)
	case "eq", "ne":
		a, err := get("a")
		if err != nil {
			return err
		}
		b, err := get("b")
		if err != nil {
			return err
		}
		same := scalarEqual(a, b)
		if op == "ne" {
			same = !same
		}
		return m.set(regName("dst"), same)
	case "lt", "le", "gt", "ge":
		a, err := get("a")
		if err != nil {
			return err
		}
		b, err := get("b")
		if err != nil {
			return err
		}
		ai, err := toInt(a, op)
		if err != nil {
			return err
		}
		bi, err := toInt(b, op)
		if err != nil {
			return err
		}
		var r bool
		switch op {
		case "lt":
			r = ai < bi
		case "le":
			r = ai <= bi
		case "gt":
			r = ai > bi
		case "ge":
			r = ai >= bi
		}
		return m.set(regName("dst"), r)
	case "jmp":
		t, _ := asInt(ins["target"])
		m.PC = int(t)
		return nil
	case "jz", "jnz":
		c, err := get("cond")
		if err != nil {
			return err
		}
		cb, err := toBool(c, op)
		if err != nil {
			return err
		}
		t, _ := asInt(ins["target"])
		if (op == "jz" && !cb) || (op == "jnz" && cb) {
			m.PC = int(t)
		}
		return nil
	case "push":
		v, err := get("src")
		if err != nil {
			return err
		}
		m.Stack = append(m.Stack, v)
		return nil
	case "pop":
		if len(m.Stack) == 0 {
			return errors.New("pop on empty stack")
		}
		v := m.Stack[len(m.Stack)-1]
		m.Stack = m.Stack[:len(m.Stack)-1]
		return m.set(regName("dst"), v)
	case "send":
		if m.Bus == nil {
			return errors.New("send without bus")
		}
		v, err := get("src")
		if err != nil {
			return err
		}
		ch, _ := ins["channel"].(string)
		dst, _ := ins["dst"].(string)
		f, err := MakeFrame(StateSchema, m.Program.ModuleID, dst, ch, int64(m.Steps), map[string]any{"value": v}, "")
		if err != nil {
			return err
		}
		return m.Bus.Send(f)
	case "recv":
		if m.Bus == nil {
			return errors.New("recv without bus")
		}
		ch, _ := ins["channel"].(string)
		fp, ok := m.Bus.Recv(m.Program.ModuleID, ch)
		if !ok {
			return ErrBlocked
		}
		f := *fp
		p, ok := asMap(f["payload"])
		if !ok {
			return errors.New("recv payload must be object")
		}
		v, ok := p["value"]
		if !ok {
			return errors.New("recv payload missing value")
		}
		return m.set(regName("dst"), v)
	case "emit":
		v, err := get("src")
		if err != nil {
			return err
		}
		m.Emitted = append(m.Emitted, v)
		return nil
	case "halt":
		v, err := get("reg")
		if err != nil {
			return err
		}
		m.Output = v
		m.Status = "halted"
		return nil
	case "abstain":
		r, _ := ins["reason"].(string)
		m.Output = map[string]any{"abstain": r}
		m.Status = "abstained"
		return nil
	case "nop":
		return nil
	}
	return fmt.Errorf("unknown op %q", op)
}
