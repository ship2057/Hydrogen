// H6-R symbolic compiler for the H6-S native stack profile. Compile only; no answer.
package router

import (
	"fmt"
	"hydrogen/h6/stackir"
	"strconv"
	"strings"
)

func CompileStackCode(src string) (*stackir.Program, error) {
	toks := strings.Fields(src)
	if len(toks) == 0 {
		return nil, fmt.Errorf("empty stack code")
	}
	ops := []stackir.Instr{}
	halted := false
	for _, t := range toks {
		if halted {
			return nil, fmt.Errorf("tokens after halt")
		}
		if t == "halt" {
			halted = true
			continue
		}
		if t == "+" {
			ops = append(ops, stackir.Instr{Op: "add"})
			continue
		}
		if t == "-" {
			ops = append(ops, stackir.Instr{Op: "sub"})
			continue
		}
		if t == "^" {
			ops = append(ops, stackir.Instr{Op: "xor"})
			continue
		}
		if t == "dup" {
			ops = append(ops, stackir.Instr{Op: "dup"})
			continue
		}
		if t == "swap" {
			ops = append(ops, stackir.Instr{Op: "swap"})
			continue
		}
		if t == "pop" {
			ops = append(ops, stackir.Instr{Op: "pop"})
			continue
		}
		v, err := strconv.Atoi(t)
		if err != nil || v < 0 || v > 15 {
			return nil, fmt.Errorf("bad stack token %q", t)
		}
		ops = append(ops, stackir.Instr{Op: "push", Arg: v})
	}
	if !halted {
		return nil, fmt.Errorf("missing halt")
	}
	p := &stackir.Program{Version: stackir.Version, ProgramID: "h6r.stack", ModuleID: "h6s", Ops: ops, Halt: "top"}
	if err := stackir.Validate(p); err != nil {
		return nil, err
	}
	return p, nil
}
