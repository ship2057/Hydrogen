// Package router: symbolic H6-R baseline. This compiler accepts a tiny register language
// with one bounded for-loop and emits validated H6-IR. It routes/compiles only; it never
// computes the answer. H6-S executes; H6-O decodes.
package router

import (
	"fmt"
	h6ir "hydrogen/h6/ir"
	"strconv"
	"strings"
)

func CompileTinyCode(src string) (*h6ir.Program, error) {
	lines := strings.Split(src, "\n")
	insNames := []string{"r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7"}
	code := []any{}
	seenLoop := false
	seenReturn := false
	loopDepth := 0
	activeLoop := ""
	for ln, raw := range lines {
		line := strings.TrimSpace(strings.SplitN(raw, "#", 2)[0])
		if line == "" {
			continue
		}
		if strings.HasPrefix(line, "return ") {
			if seenReturn {
				return nil, fmt.Errorf("line %d: multiple return", ln+1)
			}
			if loopDepth == 1 {
				code = append(code, map[string]any{"op": "add", "dst": activeLoop, "a": activeLoop, "b": "r7"}, map[string]any{"op": "jmp", "target": int64(-1)})
				loopDepth = 0
			}
			if loopDepth != 0 {
				return nil, fmt.Errorf("line %d: return inside loop", ln+1)
			}
			reg := strings.TrimSpace(strings.TrimPrefix(line, "return "))
			if _, ok := regIndex(reg); !ok {
				return nil, fmt.Errorf("line %d: bad return reg", ln+1)
			}
			code = append(code, map[string]any{"op": "halt", "reg": reg})
			seenReturn = true
			continue
		}
		if strings.HasPrefix(line, "for ") {
			if seenLoop || seenReturn {
				return nil, fmt.Errorf("line %d: only one for-loop allowed", ln+1)
			}
			if !strings.HasSuffix(line, ":") {
				return nil, fmt.Errorf("line %d: for syntax: for rI in 0..rN:", ln+1)
			}
			body := strings.TrimSuffix(strings.TrimPrefix(line, "for "), ":")
			parts := strings.Split(body, " in ")
			if len(parts) != 2 {
				return nil, fmt.Errorf("line %d: bad for header", ln+1)
			}
			loopReg := strings.TrimSpace(parts[0])
			if _, ok := regIndex(loopReg); !ok {
				return nil, fmt.Errorf("line %d: bad loop reg", ln+1)
			}
			bounds := strings.Split(strings.TrimSpace(parts[1]), "..")
			if len(bounds) != 2 || strings.TrimSpace(bounds[0]) != "0" {
				return nil, fmt.Errorf("line %d: for loop must be 0..rN", ln+1)
			}
			endReg := strings.TrimSpace(bounds[1])
			if _, ok := regIndex(endReg); !ok {
				return nil, fmt.Errorf("line %d: bad loop end reg", ln+1)
			}
			if endReg == loopReg {
				return nil, fmt.Errorf("line %d: loop end cannot equal loop reg", ln+1)
			}
			code = append(code, map[string]any{"op": "const", "dst": loopReg, "value": int64(0)}, map[string]any{"op": "const", "dst": "r7", "value": int64(1)}, map[string]any{"op": "lt", "dst": "r6", "a": loopReg, "b": endReg}, map[string]any{"op": "jz", "cond": "r6", "target": int64(-1)})
			activeLoop = loopReg
			seenLoop = true
			loopDepth = 1
			continue
		}
		if strings.Contains(line, "+=") {
			if !seenLoop || loopDepth != 1 {
				return nil, fmt.Errorf("line %d: += only supported in loop body", ln+1)
			}
			lhsRHS := strings.SplitN(line, "+=", 2)
			lhs := strings.TrimSpace(lhsRHS[0])
			rhs := strings.TrimSpace(lhsRHS[1])
			if _, ok := regIndex(lhs); !ok {
				return nil, fmt.Errorf("line %d: bad lhs", ln+1)
			}
			if _, ok := regIndex(rhs); !ok {
				return nil, fmt.Errorf("line %d: bad rhs reg", ln+1)
			}
			code = append(code, map[string]any{"op": "add", "dst": lhs, "a": lhs, "b": rhs})
			continue
		}
		if strings.Contains(line, "=") {
			if loopDepth != 0 {
				return nil, fmt.Errorf("line %d: assignment inside loop unsupported", ln+1)
			}
			parts := strings.SplitN(line, "=", 2)
			lhs := strings.TrimSpace(parts[0])
			rhs := strings.TrimSpace(parts[1])
			if _, ok := regIndex(lhs); !ok {
				return nil, fmt.Errorf("line %d: bad lhs", ln+1)
			}
			if _, ok := regIndex(rhs); ok {
				code = append(code, map[string]any{"op": "copy", "dst": lhs, "src": rhs})
				continue
			}
			v, err := strconv.Atoi(rhs)
			if err != nil || v < 0 || v > 15 {
				return nil, fmt.Errorf("line %d: rhs must be integer 0..15 or register", ln+1)
			}
			code = append(code, map[string]any{"op": "const", "dst": lhs, "value": int64(v)})
			continue
		}
		return nil, fmt.Errorf("line %d: unsupported tiny code", ln+1)
	}
	if !seenReturn {
		return nil, fmt.Errorf("missing return")
	}
	if !seenLoop {
		return nil, fmt.Errorf("missing for-loop")
	}
	ltIdx := -1
	jzIdx := -1
	jmpIdx := -1
	haltIdx := -1
	for i, raw := range code {
		m := raw.(map[string]any)
		switch m["op"] {
		case "lt":
			ltIdx = i
		case "jz":
			jzIdx = i
		case "jmp":
			jmpIdx = i
		case "halt":
			haltIdx = i
		}
	}
	if ltIdx < 0 || jzIdx < 0 || jmpIdx < 0 || haltIdx < 0 {
		return nil, fmt.Errorf("internal loop patch error")
	}
	code[jzIdx].(map[string]any)["target"] = int64(haltIdx)
	code[jmpIdx].(map[string]any)["target"] = int64(ltIdx)
	inputs := make([]any, 8)
	for i, n := range insNames {
		inputs[i] = n
	}
	p, err := h6ir.ParseProgramValue(map[string]any{"ir_version": h6ir.IRVersion, "program_id": "h6r.tiny", "module_id": "h6s", "inputs": inputs, "code": code, "metadata": map[string]any{"router": "tiny-code-v0.1"}})
	if err != nil {
		return nil, err
	}
	return p, nil
}

func regIndex(name string) (int, bool) {
	if len(name) != 2 || name[0] != 114 || name[1] < 48 || name[1] > 55 {
		return 0, false
	}
	return int(name[1] - 48), true
}
