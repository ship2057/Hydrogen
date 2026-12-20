// Package stackir is the versioned H6-S native stack profile (h6-stack-ir/0.1).
// It is separate from H6-IR v0.1 (register machine); same no-LLM/no-attention/KV rule.
package stackir

import (
	"encoding/json"
	"fmt"
)

const Version = "h6-stack-ir/0.1"

type Instr struct {
	Op  string `json:"op"`
	Arg int    `json:"arg"`
}

type Program struct {
	Version   string  `json:"stack_ir_version"`
	ProgramID string  `json:"program_id"`
	ModuleID  string  `json:"module_id"`
	Ops       []Instr `json:"ops"`
	Halt      string  `json:"halt"`
}

var OpIDs = map[string]int{"push": 0, "pop": 1, "add": 2, "sub": 3, "xor": 4, "dup": 5, "swap": 6}

func Validate(p *Program) error {
	if p == nil {
		return fmt.Errorf("nil program")
	}
	if p.Version != Version {
		return fmt.Errorf("unsupported stack_ir_version %q", p.Version)
	}
	if p.ProgramID == "" || p.ModuleID == "" {
		return fmt.Errorf("program_id/module_id required")
	}
	if p.Halt != "top" {
		return fmt.Errorf("halt must be top")
	}
	if len(p.Ops) == 0 || len(p.Ops) > 1000 {
		return fmt.Errorf("ops count out of range")
	}
	for i, in := range p.Ops {
		if _, ok := OpIDs[in.Op]; !ok {
			return fmt.Errorf("op %d unknown %q", i, in.Op)
		}
		if in.Arg < 0 || in.Arg > 15 {
			return fmt.Errorf("op %d arg out of 0..15", i)
		}
	}
	return nil
}

func Parse(data []byte) (*Program, error) {
	var p Program
	if err := json.Unmarshal(data, &p); err != nil {
		return nil, err
	}
	if err := Validate(&p); err != nil {
		return nil, err
	}
	return &p, nil
}

func IDs(p *Program) ([]int, []int, error) {
	if err := Validate(p); err != nil {
		return nil, nil, err
	}
	ops := make([]int, len(p.Ops))
	args := make([]int, len(p.Ops))
	for i, in := range p.Ops {
		ops[i] = OpIDs[in.Op]
		args[i] = in.Arg
	}
	return ops, args, nil
}

// Simulate mirrors h6s_core.simulate_ir_ref exactly (mod 16, 4-cell stack, top first).
func Simulate(p *Program) ([]int, error) {
	if err := Validate(p); err != nil {
		return nil, err
	}
	st := []int{}
	for _, in := range p.Ops {
		a := in.Arg % 16
		switch in.Op {
		case "push":
			st = append([]int{a}, st...)
		case "pop":
			if len(st) > 0 {
				st = st[1:]
			}
		case "add", "sub", "xor":
			if len(st) < 2 {
				st = append([]int{a}, st...)
			} else {
				top, sec := st[0], st[1]
				st = st[2:]
				var v int
				if in.Op == "add" {
					v = (top + sec) % 16
				} else if in.Op == "sub" {
					v = (top - sec) % 16
					if v < 0 {
						v += 16
					}
				} else {
					v = top ^ sec
				}
				st = append([]int{v}, st...)
			}
		case "dup":
			if len(st) < 4 && len(st) > 0 {
				st = append([]int{st[0]}, st...)
			}
		case "swap":
			if len(st) >= 2 {
				st[0], st[1] = st[1], st[0]
			}
		}
	}
	for len(st) < 4 {
		st = append(st, 0)
	}
	return st[:4], nil
}
